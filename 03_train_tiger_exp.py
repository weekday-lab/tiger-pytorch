#!/usr/bin/env python
"""Train the TIGER sequence-to-sequence recommender on Semantic IDs."""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tiger_repro.data import (
    PaddedBatches,
    TokenCodec,
    build_examples,
    load_dataset,
    sample_negatives,
)
from tiger_repro.eval import evaluate_sample100
from tiger_repro.model import build_model
from tiger_repro.utils import ensure_dir, format_seconds, get_device, read_json, set_seed, write_json


def infinite(loader):
    while True:
        for batch in loader:
            yield batch


def lr_lambda(step: int, warmup: int) -> float:
    """Paper schedule: constant LR for the first `warmup` steps, then inverse sqrt."""
    if step < warmup:
        return 1.0
    return math.sqrt(warmup / (step + 1))


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(root, "data"))
    parser.add_argument("--out-dir", default=os.path.join(root, "outputs"))
    parser.add_argument("--sid-dir", default=None, help="目录中读取 semantic_ids.npy，默认与 --out-dir 相同")
    parser.add_argument("--dataset", default="beauty", choices=["beauty", "sports", "toys"])
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--optimizer", choices=["adamw", "adafactor"], default="adamw")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--z-loss", type=float, default=0.0, help="T5X 辅助项系数，loss += z_loss * logsumexp(logits)^2")
    parser.add_argument("--loss-weights", default="", help="逗号分隔的 5 个位置权重：c1,c2,c3,c4,eos；空=等权")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="标签平滑系数")
    parser.add_argument("--no-user-token", action="store_true", help="输入不拼接 user token")
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--max-history", type=int, default=20)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--d-kv", type=int, default=0, help="每头维度，0=自动取 d_model/heads")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--eval-users", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=0, help="每 N 步保存一个 checkpoint（0 关闭）")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=["auto", "fp16", "bf16", "off"], default="auto")
    parser.add_argument("--compile", action="store_true", help="torch.compile 训练前向（V100 上可明显提速）")
    parser.add_argument("--smoke", action="store_true", help="2k steps, 2k training users, 200 eval users")
    parser.add_argument("--max-train-examples", type=int, default=0)
    args = parser.parse_args()
    if args.smoke:
        args.steps = min(args.steps, 2000)
        args.eval_every = min(args.eval_every, 1000)
        args.eval_users = min(args.eval_users, 200)
        args.max_train_examples = args.max_train_examples or 20000

    set_seed(args.seed)
    device = get_device(args.device)
    ensure_dir(args.out_dir)
    data_dir = os.path.abspath(args.data_dir)

    sid_path = os.path.join(args.sid_dir or args.out_dir, "semantic_ids.npy")
    if not os.path.exists(sid_path):
        raise FileNotFoundError(f"{sid_path} missing; run scripts/02_train_rqvae.py")
    sid_table = np.load(sid_path)
    sequences, _, num_items = load_dataset(data_dir, args.dataset)
    if sid_table.shape[0] < num_items + 1:
        raise ValueError(f"semantic_ids rows {sid_table.shape[0]} < items+1 {num_items+1}")

    codec = TokenCodec(
        num_users=2000,
        num_levels=sid_table.shape[1],
        codebook_size=256,
    )
    codec.use_user_token = not args.no_user_token
    if args.no_user_token:
        print("[input] user token disabled")
    loss_weights = None
    if args.loss_weights:
        loss_weights = [float(x) for x in args.loss_weights.split(",")]
        if len(loss_weights) != 5:
            raise ValueError("--loss-weights 需要 5 个值：c1,c2,c3,c4,eos")
        print(f"[loss] position weights {loss_weights}, label_smoothing={args.label_smoothing}")
    train_examples = build_examples(sequences, "train", args.max_history)
    valid_examples = build_examples(sequences, "valid", args.max_history)
    if args.max_train_examples:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(train_examples), size=min(args.max_train_examples, len(train_examples)), replace=False)
        train_examples = [train_examples[i] for i in idx]
    print(f"train examples: {len(train_examples):,}; valid users: {len(valid_examples):,}")

    padded = PaddedBatches(train_examples, sid_table, codec, args.max_history, args.batch_size, args.seed)
    batches = padded.batches()

    model = build_model(
        codec,
        d_model=args.d_model,
        d_ff=args.d_ff,
        num_layers=args.layers,
        num_heads=args.heads,
        dropout=args.dropout,
        d_kv=args.d_kv,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params/1e6:.2f}M; device={device}")
    torch.backends.cudnn.benchmark = True
    eval_model = model
    if args.compile:
        model = torch.compile(model)
        print("[compile] torch.compile enabled (eval uses eager model)")

    use_amp = device.type == "cuda" and args.amp != "off"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype is torch.float16)
    print(f"amp: {'on (' + str(amp_dtype) + ')' if use_amp else 'off'}")
    print(f"z_loss: {args.z_loss:g}")

    if args.optimizer == "adafactor":
        from transformers.optimization import Adafactor

        opt = Adafactor(
            model.parameters(),
            lr=args.lr,
            scale_parameter=True,
            relative_step=False,
            warmup_init=False,
            clip_threshold=1.0,
            weight_decay=args.weight_decay,
        )
        print(f"[opt] Adafactor lr={args.lr:.3g} scale_parameter=True relative_step=False wd={args.weight_decay}")
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: lr_lambda(s, args.warmup))

    valid_negatives = sample_negatives(sequences, num_items, num_neg=99, seed=args.seed + 1)
    best_ndcg = -1.0
    best_path = os.path.join(args.out_dir, "tiger_best.pt")

    def checkpoint_payload(step, metrics=None):
        payload = {
            "model": eval_model.state_dict(),
            "config": {
                "d_model": args.d_model,
                "d_ff": args.d_ff,
                "layers": args.layers,
                "heads": args.heads,
                "d_kv": args.d_kv,
                "dropout": args.dropout,
                "max_history": args.max_history,
                "vocab_size": codec.vocab_size,
                "pad_id": codec.pad_id,
                "bos_id": codec.bos_id,
                "eos_id": codec.eos_id,
                "optimizer": args.optimizer,
                "lr": args.lr,
                "z_loss": args.z_loss,
            },
            "codec": {
                "num_users": codec.num_users,
                "num_levels": codec.num_levels,
                "codebook_size": codec.codebook_size,
            },
            "step": step,
        }
        if metrics is not None:
            payload["valid_metrics"] = metrics
        return payload
    start = time.time()
    running_loss = 0.0
    running_z = 0.0
    running_count = 0
    opt.zero_grad(set_to_none=True)

    for step in range(1, args.steps + 1):
        model.train()
        batch = {k: v.to(device, non_blocking=True) for k, v in next(batches).items()}
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(**batch)
        if loss_weights is not None or args.label_smoothing > 0:
            logits = out.logits.float()
            labels = batch["labels"]
            logp = F.log_softmax(logits, dim=-1)
            nll = -logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            if args.label_smoothing > 0:
                smooth = -logp.mean(dim=-1)
                nll = (1.0 - args.label_smoothing) * nll + args.label_smoothing * smooth
            if loss_weights is not None:
                w = torch.tensor(loss_weights, dtype=nll.dtype, device=nll.device)
                ce_loss = (nll * w).sum() / (nll.shape[0] * w.sum())
            else:
                ce_loss = nll.mean()
        else:
            ce_loss = out.loss
        if args.z_loss > 0:
            log_z = torch.logsumexp(out.logits.float(), dim=-1)
            z_term = args.z_loss * log_z.square().mean()
            total_loss = ce_loss + z_term
            running_z += z_term.item()
        else:
            total_loss = ce_loss
        loss = total_loss / args.grad_accum
        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()
        running_loss += ce_loss.item()
        running_count += 1

        if step % args.grad_accum == 0:
            if scaler.is_enabled():
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler.is_enabled():
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)

        if step % args.log_every == 0:
            elapsed = time.time() - start
            print(
                f"step {step}/{args.steps} loss {running_loss/running_count:.4f} "
                f"z {running_z/running_count:.5f} "
                f"lr {sched.get_last_lr()[0]:.2e} {step/elapsed:.1f} step/s "
                f"elapsed {format_seconds(elapsed)}"
            )
            running_loss = 0.0
            running_z = 0.0
            running_count = 0

        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate_sample100(
                eval_model,
                valid_examples,
                sid_table,
                valid_negatives,
                codec,
                device,
                max_users=args.eval_users,
                desc=f"valid@{step}",
            )
            if metrics["ndcg@10"] > best_ndcg:
                best_ndcg = metrics["ndcg@10"]
                torch.save(checkpoint_payload(step, metrics), best_path)
                print(f"[save] {best_path} (ndcg@10={best_ndcg:.4f})")
            if args.save_every and step % args.save_every == 0 and step != args.steps:
                ckpt_path = os.path.join(args.out_dir, f"ckpt_step{step:06d}.pt")
                torch.save(checkpoint_payload(step, metrics), ckpt_path)
                print(f"[ckpt] {ckpt_path}")
            write_json(os.path.join(args.out_dir, "train_history.json"), {
                "last_step": step,
                "best_valid_ndcg@10": best_ndcg,
                "last_valid": metrics,
                "elapsed_seconds": time.time() - start,
            })

    final_path = os.path.join(args.out_dir, "tiger_last.pt")
    torch.save(checkpoint_payload(args.steps), final_path)
    print(f"done in {format_seconds(time.time()-start)}; wrote {final_path}")


if __name__ == "__main__":
    main()
