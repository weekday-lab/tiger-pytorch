#!/usr/bin/env python
"""Encode item text with Sentence-T5 and train the RQ-VAE Semantic ID generator."""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tiger_repro.rqvae import (
    RQVAE,
    build_semantic_ids,
    codebook_usage,
    init_codebooks_kmeans,
)
from tiger_repro.utils import ensure_dir, format_seconds, get_device, read_json, set_seed, write_json


def encode_texts(
    model_name: str,
    texts: list[str],
    device,
    batch_size: int,
    cache: str,
    normalize: bool = True,
) -> np.ndarray:
    if os.path.exists(cache):
        emb = np.load(cache)
        if len(emb) == len(texts):
            print(f"[cache] {cache} {emb.shape}")
            return emb
    print(f"[encode] {model_name} on {device}, {len(texts)} texts")
    model = SentenceTransformer(model_name, device=str(device))
    emb = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=normalize,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    np.save(cache, emb)
    print(f"[encode] done {emb.shape} -> {cache}")
    return emb


def main():
    parser = argparse.ArgumentParser()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--data-dir", default=os.path.join(root, "data"))
    parser.add_argument("--out-dir", default=os.path.join(root, "outputs"))
    parser.add_argument("--text-model", default="sentence-transformers/sentence-t5-base")
    parser.add_argument("--fallback-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--encode-batch-size", type=int, default=64)
    parser.add_argument("--no-normalize", action="store_true", help="保留 Sentence-T5 原始尺度（论文做法）")
    parser.add_argument("--embeddings", default="", help="直接复用预计算的 .npy 向量")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--optimizer", choices=["adagrad", "adam", "adamw"], default="adam")
    parser.add_argument("--adamw-wd", type=float, default=0.01, help="weight decay for AdamW")
    parser.add_argument(
        "--rq-mean",
        action="store_true",
        help="use per-dimension mean MSE for codebook/commit losses (paper-style 1:1 scale with recon)",
    )
    parser.add_argument(
        "--dead-code-reset-every",
        type=int,
        default=0,
        help="reset dead codes every N epochs (0 = disabled)",
    )
    parser.add_argument(
        "--reset-until",
        type=int,
        default=0,
        help="last epoch that allows dead-code resets",
    )
    parser.add_argument(
        "--adagrad-init-acc",
        type=float,
        default=0.0,
        help="Adagrad initial_accumulator_value; TF/Keras default is 0.1, while PyTorch default 0 causes exploding first steps at lr=0.4",
    )
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--usage-weight", type=float, default=0.05)
    parser.add_argument("--recon-weight", type=float, default=1000.0)
    parser.add_argument("--usage-target", type=float, default=0.75)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", help="RQ-VAE 很小，CPU 比 MPS 更稳，速度也够")
    parser.add_argument("--force-encode", action="store_true")
    parser.add_argument("--encode-only", action="store_true")
    parser.add_argument("--kmeans-init", choices=["all", "batch"], default="all")
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    ensure_dir(args.out_dir)
    data_dir = os.path.abspath(args.data_dir)

    text_path = os.path.join(data_dir, "beauty_item_text.json")
    if not os.path.exists(text_path):
        raise FileNotFoundError(f"{text_path} missing; run scripts/01_build_metadata.py")
    text_by_id = read_json(text_path)
    num_items = max(int(k) for k in text_by_id)
    texts = [text_by_id.get(str(i), "Unknown beauty product") for i in range(1, num_items + 1)]
    print(f"items: {num_items}, avg text chars: {np.mean([len(t) for t in texts]):.1f}")

    normalize = not args.no_normalize
    cache = os.path.join(args.out_dir, "item_embeddings.npy" if normalize else "item_embeddings_unnorm.npy")
    if args.embeddings:
        emb = np.load(args.embeddings).astype(np.float32)
        print(f"[embeddings] {args.embeddings} {emb.shape}")
        if len(emb) != len(texts):
            raise ValueError(f"embeddings rows {len(emb)} != items {len(texts)}")
    else:
        if args.force_encode and os.path.exists(cache):
            os.remove(cache)
        try:
            emb = encode_texts(args.text_model, texts, device, args.encode_batch_size, cache, normalize)
        except Exception as exc:
            print(f"[warn] {args.text_model} failed: {exc}")
            print(f"[warn] falling back to {args.fallback_model}")
            cache = os.path.join(args.out_dir, "item_embeddings_fallback.npy")
            emb = encode_texts(args.fallback_model, texts, device, args.encode_batch_size, cache, normalize)
    input_dim = emb.shape[1]
    if args.encode_only:
        print(f"[encode-only] {emb.shape} dtype={emb.dtype} mean_norm={np.linalg.norm(emb, axis=1).mean():.3f}")
        print(f"[encode-only] saved at {cache if not args.embeddings else args.embeddings}")
        return

    x = torch.tensor(emb, dtype=torch.float32, device=device)
    loader = DataLoader(TensorDataset(x), batch_size=args.batch_size, shuffle=True, drop_last=False)

    model = RQVAE(
        input_dim=input_dim,
        latent_dim=args.latent_dim,
        num_levels=args.levels,
        codebook_size=args.codebook_size,
        beta=args.beta,
        usage_weight=args.usage_weight,
        recon_weight=args.recon_weight,
        rq_mean=args.rq_mean,
    ).to(device)
    init_data = x if args.kmeans_init == "all" else next(iter(loader))[0]
    print(f"[init] k-means codebooks on {len(init_data)} vectors")
    init_codebooks_kmeans(model, init_data, seed=args.seed)

    if args.optimizer == "adagrad":
        opt = torch.optim.Adagrad(
            model.parameters(), lr=args.lr, initial_accumulator_value=args.adagrad_init_acc
        )
    elif args.optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.adamw_wd)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    start = time.time()
    best_usage = 0.0
    good_epochs = 0
    step = 0
    resets_per_level = [0] * args.levels
    for epoch in range(1, args.epochs + 1):
        model.train()
        for (batch,) in loader:
            out = model(batch)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            opt.step()
            step += 1
            if step % 1000 == 0:
                print(
                    f"epoch {epoch} step {step} loss {out['loss'].item():.4f} "
                    f"recon {out['recon'].item():.4f} q {out['q_loss'].item():.4f} "
                    f"elapsed {format_seconds(time.time()-start)}"
                )
        if (
            args.dead_code_reset_every
            and epoch <= args.reset_until
            and epoch % args.dead_code_reset_every == 0
        ):
            n_reset = model.reset_dead_codes(x, seed=args.seed + epoch)
            resets_per_level = [a + b for a, b in zip(resets_per_level, n_reset)]
            if epoch % 100 == 0:
                print(f"[reset] epoch {epoch} n_reset={n_reset} total={resets_per_level}")
        model.eval()
        codes = model.encode_codes(x)
        usage = codebook_usage(model, codes)
        best_usage = max(best_usage, min(usage))
        good_epochs = good_epochs + 1 if min(usage) >= args.usage_target else 0
        if epoch % 100 == 0 or epoch == 1 or good_epochs:
            print(f"[epoch {epoch}] usage={['%.3f' % u for u in usage]} min={min(usage):.3f}")
        if good_epochs >= args.patience:
            print(f"[early stop] min codebook usage >= {args.usage_target} for {args.patience} epochs")
            break

    model.eval()
    codes = model.encode_codes(x)
    usage = codebook_usage(model, codes)
    sid_table, collision = build_semantic_ids(codes, num_items, args.codebook_size)
    sid_table = np.asarray(sid_table, dtype=np.int64)

    np.save(os.path.join(args.out_dir, "semantic_ids.npy"), sid_table)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "input_dim": input_dim,
                "latent_dim": args.latent_dim,
                "num_levels": args.levels,
                "codebook_size": args.codebook_size,
                "beta": args.beta,
                "usage_weight": args.usage_weight,
                "recon_weight": args.recon_weight,
                "rq_mean": args.rq_mean,
            },
        },
        os.path.join(args.out_dir, "rqvae.pt"),
    )
    stats = {
        "num_items": num_items,
        "input_dim": input_dim,
        "text_model": args.text_model,
        "normalized_embeddings": normalize,
        "codebook_usage": usage,
        "min_codebook_usage": min(usage),
        "optimizer": args.optimizer,
        "lr": args.lr,
        "weight_decay": args.adamw_wd if args.optimizer == "adamw" else 0.0,
        "epochs_run": epoch,
        "dead_code_resets_per_level": resets_per_level,
        "rq_mean": args.rq_mean,
        "usage_weight": args.usage_weight,
        "recon_weight": args.recon_weight,
        "collision": collision,
        "final_codes_shape": list(codes.shape),
    }
    write_json(os.path.join(args.out_dir, "rqvae_stats.json"), stats)
    print(json.dumps(stats, indent=2))
    print(f"wrote {os.path.join(args.out_dir, 'semantic_ids.npy')}")


if __name__ == "__main__":
    main()
