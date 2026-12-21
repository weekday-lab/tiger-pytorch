#!/usr/bin/env python
"""Full-catalog evaluation: constrained beam-search generation or likelihood ranking."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tiger_repro.data import TokenCodec, build_examples, load_dataset
from tiger_repro.metrics import ndcg_at_k, recall_at_k
from tiger_repro.model import build_model, score_sids
from tiger_repro.utils import format_seconds, get_device, write_json


def load_checkpoint(path: str, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    codec = TokenCodec(**ckpt["codec"])
    model = build_model(
        codec,
        d_model=cfg["d_model"],
        d_ff=cfg["d_ff"],
        num_layers=cfg["layers"],
        num_heads=cfg["heads"],
        dropout=cfg["dropout"],
        d_kv=cfg.get("d_kv", 0),
    )
    state = ckpt["model"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device).eval()
    return model, codec, ckpt


def build_sid_index(sid_table: np.ndarray) -> dict[tuple, int]:
    return {tuple(row.tolist()): item for item, row in enumerate(sid_table) if item > 0}


def constrained_prefix_fn(codec: TokenCodec):
    def fn(batch_id, input_ids):
        step = input_ids.shape[-1] - 1
        if step < codec.num_levels:
            base = step * codec.codebook_size
            return list(range(base, base + codec.codebook_size))
        return [codec.eos_id]

    return fn


@torch.no_grad()
def beam_rank_batch(model, codec, input_ids, attention_mask, sid2item, num_beams):
    out = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=codec.num_levels + 1,
        num_beams=num_beams,
        num_return_sequences=num_beams,
        decoder_start_token_id=codec.bos_id,
        eos_token_id=codec.eos_id,
        pad_token_id=codec.pad_id,
        do_sample=False,
        prefix_allowed_tokens_fn=constrained_prefix_fn(codec),
    )
    codes = out[:, 1 : 1 + codec.num_levels].cpu().numpy()
    codes = codes - np.arange(codec.num_levels) * codec.codebook_size
    return codes.reshape(input_ids.shape[0], num_beams, codec.num_levels)


def run_beam(args, model, codec, examples, sid_table, device):
    sid2item = build_sid_index(sid_table)
    totals = {f"{m}@{k}": 0.0 for m in ("recall", "ndcg") for k in (5, 10)}
    invalid = 0
    beams = 0
    valid_counts = []
    counted = 0
    start = time.time()

    for begin in range(0, len(examples), args.user_batch):
        chunk = examples[begin : begin + args.user_batch]
        rows = [
            codec.encode_input(user, [sid_table[i] for i in hist])
            for user, hist, _ in chunk
        ]
        width = max(len(r) for r in rows)
        ids = torch.full((len(rows), width), codec.pad_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, r in enumerate(rows):
            ids[i, : len(r)] = torch.tensor(r)
            mask[i, : len(r)] = 1
        codes = beam_rank_batch(
            model, codec, ids.to(device), mask.to(device), sid2item, args.beam
        )
        for i, (_, _, target) in enumerate(chunk):
            ranked = []
            seen = set()
            for code in codes[i]:
                beams += 1
                item = sid2item.get(tuple(code.tolist()))
                if item is None:
                    invalid += 1
                    continue
                if item not in seen:
                    seen.add(item)
                    ranked.append(item)
            for k in (5, 10):
                totals[f"recall@{k}"] += recall_at_k(ranked, target, k)
                totals[f"ndcg@{k}"] += ndcg_at_k(ranked, target, k)
            valid_counts.append(len(ranked))
            counted += 1
        done = min(begin + args.user_batch, len(examples))
        if (begin // args.user_batch) % 20 == 0:
            elapsed = time.time() - start
            print(
                f"[beam] {done}/{len(examples)} users, "
                f"{done/elapsed:.1f} user/s, elapsed {format_seconds(elapsed)}"
            )

    metrics = {k: v / max(counted, 1) for k, v in totals.items()}
    metrics.update(
        {
            "num_users": counted,
            "num_beams": args.beam,
            "invalid_sid_ratio": invalid / max(beams, 1),
            "avg_valid_candidates": float(np.mean(valid_counts)) if valid_counts else 0.0,
            "min_valid_candidates": int(min(valid_counts)) if valid_counts else 0,
            "max_valid_candidates": int(max(valid_counts)) if valid_counts else 0,
        }
    )
    return metrics, time.time() - start


@torch.no_grad()
def run_likelihood(args, model, codec, examples, sid_table, device):
    candidates = torch.from_numpy(sid_table[1:]).to(device)
    catalog = list(range(1, sid_table.shape[0]))
    totals = {f"{m}@{k}": 0.0 for m in ("recall", "ndcg") for k in (5, 10)}
    counted = 0
    start = time.time()

    for user, hist, target in examples:
        row = codec.encode_input(user, [sid_table[i] for i in hist])
        input_ids = torch.tensor([row], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        scores = score_sids(
            model, input_ids, attention_mask, candidates, codec, batch_size=args.cand_batch
        )
        top = torch.topk(scores, k=10).indices.cpu().tolist()
        ranked = [catalog[i] for i in top]
        for k in (5, 10):
            totals[f"recall@{k}"] += recall_at_k(ranked, target, k)
            totals[f"ndcg@{k}"] += ndcg_at_k(ranked, target, k)
        counted += 1
        if counted % 200 == 0:
            elapsed = time.time() - start
            eta = elapsed / counted * (len(examples) - counted)
            print(
                f"[likelihood] {counted}/{len(examples)} users, "
                f"{counted/elapsed:.2f} user/s, elapsed {format_seconds(elapsed)}, "
                f"eta {format_seconds(eta)}"
            )

    metrics = {k: v / max(counted, 1) for k, v in totals.items()}
    metrics.update({"num_users": counted, "num_candidates": sid_table.shape[0] - 1})
    return metrics, time.time() - start


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(root, "data"))
    parser.add_argument("--out-dir", default=os.path.join(root, "outputs"))
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--dataset", default="beauty", choices=["beauty", "sports", "toys"])
    parser.add_argument("--split", default="test", choices=["valid", "test"])
    parser.add_argument("--mode", default="beam", choices=["beam", "likelihood"])
    parser.add_argument("--beam", type=int, default=20)
    parser.add_argument("--user-batch", type=int, default=64)
    parser.add_argument("--cand-batch", type=int, default=1024)
    parser.add_argument("--max-users", type=int, default=0, help="0 = all users")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    ckpt_path = args.checkpoint or os.path.join(args.out_dir, "tiger_best.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"{ckpt_path} missing; run scripts/03_train_tiger.py")
    sid_table = np.load(os.path.join(args.out_dir, "semantic_ids.npy")).astype(np.int64)
    sequences, _, _ = load_dataset(os.path.abspath(args.data_dir), args.dataset)

    model, codec, ckpt = load_checkpoint(ckpt_path, device)
    examples = build_examples(sequences, args.split, ckpt["config"]["max_history"])
    if args.max_users:
        examples = examples[: args.max_users]
    print(f"[info] {ckpt_path} step={ckpt.get('step')} mode={args.mode} users={len(examples)}")

    if args.mode == "beam":
        metrics, elapsed = run_beam(args, model, codec, examples, sid_table, device)
    else:
        metrics, elapsed = run_likelihood(args, model, codec, examples, sid_table, device)

    result = {
        "checkpoint": ckpt_path,
        "train_step": ckpt.get("step"),
        "dataset": args.dataset,
        "split": args.split,
        "protocol": (
            f"constrained beam search (beam={args.beam}, 4-level SID + EOS) over full "
            f"{sid_table.shape[0]-1} item catalog; invalid generated IDs skipped"
            if args.mode == "beam"
            else f"teacher-forced SID log-likelihood over full {sid_table.shape[0]-1} item catalog"
        ),
        "metrics": metrics,
        "elapsed_seconds": elapsed,
        "paper_reference": {
            "beauty": {"recall@5": 0.0454, "ndcg@5": 0.0321, "recall@10": 0.0648, "ndcg@10": 0.0384},
            "sports": {"recall@5": 0.0264, "ndcg@5": 0.0181, "recall@10": 0.0400, "ndcg@10": 0.0225},
            "toys": {"recall@5": 0.0521, "ndcg@5": 0.0371, "recall@10": 0.0712, "ndcg@10": 0.0432},
        }[args.dataset],
    }
    suffix = "" if not args.max_users else f"_u{args.max_users}"
    out_path = os.path.join(args.out_dir, f"eval_fullrank_{args.mode}_{args.dataset}_{args.split}{suffix}.json")
    write_json(out_path, result)
    print(f"[{args.dataset}/{args.split}] " + " ".join(
        f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, float)
    ))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
