#!/usr/bin/env python
"""Diagnostics: per-level token accuracy of TIGER and RQ-VAE reconstruction quality."""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tiger_repro.data import TokenCodec, build_examples, load_dataset
from tiger_repro.model import build_model
from tiger_repro.rqvae import RQVAE
from tiger_repro.utils import get_device, write_json


def load_tiger(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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
    return model.to(device).eval(), codec, ckpt


@torch.no_grad()
def token_diagnostics(args, model, codec, sid_table, device):
    sequences, _, _ = load_dataset(os.path.abspath(args.data_dir), args.dataset)
    examples = build_examples(sequences, args.split, 20)
    if args.max_users:
        examples = examples[: args.max_users]
    L = codec.num_levels
    K = codec.codebook_size
    acc_full = np.zeros((len(examples), L))
    acc_range = np.zeros((len(examples), L))
    top5 = np.zeros((len(examples), L))
    top10 = np.zeros((len(examples), L))
    exact = np.zeros(len(examples))
    eos_ok = np.zeros(len(examples))
    bs = 256
    for begin in range(0, len(examples), bs):
        chunk = examples[begin : begin + bs]
        rows = [codec.encode_input(u, [sid_table[i] for i in h]) for u, h, _ in chunk]
        width = max(len(r) for r in rows)
        ids = torch.full((len(rows), width), codec.pad_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, r in enumerate(rows):
            ids[i, : len(r)] = torch.tensor(r)
            mask[i, : len(r)] = 1
        ids, mask = ids.to(device), mask.to(device)
        targets = torch.tensor([sid_table[t] for _, _, t in chunk], dtype=torch.long, device=device)
        gold = torch.stack([targets[:, l] + l * K for l in range(L)], dim=1)
        dec_in = torch.cat([torch.full((len(chunk), 1), codec.bos_id, dtype=torch.long, device=device), gold[:, :-1]], dim=1)
        enc = model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        out = model.decoder(
            input_ids=dec_in,
            attention_mask=torch.ones_like(dec_in),
            encoder_hidden_states=enc,
            encoder_attention_mask=mask,
        )
        logits = model.lm_head(out.last_hidden_state * (model.model_dim ** -0.5)).float()
        for l in range(L):
            lg = logits[:, l]
            g = gold[:, l]
            acc_full[begin : begin + len(chunk), l] = (lg.argmax(-1) == g).float().cpu().numpy()
            lvl = lg[:, l * K : (l + 1) * K]
            gcode = g - l * K
            rank = (lvl > lvl.gather(1, gcode.unsqueeze(1))).sum(1)  # 0-based rank
            acc_range[begin : begin + len(chunk), l] = (rank == 0).float().cpu().numpy()
            top5[begin : begin + len(chunk), l] = (rank < 5).float().cpu().numpy()
            top10[begin : begin + len(chunk), l] = (rank < 10).float().cpu().numpy()
        # EOS at position L
        last_lg = logits[:, L - 1]
        eos_ok[begin : begin + len(chunk)] = (last_lg.argmax(-1) == codec.eos_id).float().cpu().numpy()
        exact[begin : begin + len(chunk)] = (acc_range[begin : begin + len(chunk)].min(axis=1) if L else 1.0)
    res = {
        "split": args.split,
        "num_users": len(examples),
        "per_level": {
            f"level{l+1}": {
                "top1_full_vocab": float(acc_full[:, l].mean()),
                "top1_in_level": float(acc_range[:, l].mean()),
                "top5_in_level": float(top5[:, l].mean()),
                "top10_in_level": float(top10[:, l].mean()),
            }
            for l in range(L)
        },
        "all_levels_top1_in_level": float(exact.mean()),
        "eos_at_position_%d" % L: float(eos_ok.mean()),
    }
    return res


@torch.no_grad()
def rqvae_diagnostics(args, sid_table, device):
    stats = {}
    if not os.path.exists(args.rqvae):
        return {"error": f"{args.rqvae} missing"}
    ckpt = torch.load(args.rqvae, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = RQVAE(
        input_dim=cfg["input_dim"],
        latent_dim=cfg["latent_dim"],
        num_levels=cfg["num_levels"],
        codebook_size=cfg["codebook_size"],
        beta=cfg.get("beta", 0.25),
        usage_weight=0.0,
        recon_weight=1.0,
    ).to(device).eval()
    state = ckpt["state_dict"]
    model.load_state_dict(state)
    emb = np.load(args.embeddings).astype(np.float32)
    x = torch.from_numpy(emb).to(device)
    out = model(x)
    x_hat = out["x_hat"]
    mse = torch.mean((x - x_hat) ** 2).item()
    cos = torch.nn.functional.cosine_similarity(x, x_hat, dim=1)
    ss_res = ((x - x_hat) ** 2).sum().item()
    ss_tot = ((x - x.mean(0, keepdim=True)) ** 2).sum().item()
    # NN consistency in original embedding space
    xn = torch.nn.functional.normalize(x, dim=1)
    sim = xn @ xn.T
    sim.fill_diagonal_(-2.0)
    k = 10
    nn = sim.topk(k, dim=1).indices.cpu().numpy()  # (n, k)
    codes = sid_table[1:, :3]
    n = codes.shape[0]
    c1 = codes[:, 0]
    c12 = codes[:, 0] * 256 + codes[:, 1]
    nn_c1 = float((c1[nn] == c1[:, None]).mean())
    nn_c12 = float((c12[nn] == c12[:, None]).mean())
    p1 = np.bincount(c1) / n
    p12 = np.bincount(c12) / n
    rand_c1 = float((p1 ** 2).sum())
    rand_c12 = float((p12 ** 2).sum())
    levels = sid_table[1:, :4]
    stats = {
        "embeddings": args.embeddings,
        "embedding_mean_norm": float(np.linalg.norm(emb, axis=1).mean()),
        "recon_mse": mse,
        "recon_explained_var": float(1.0 - ss_res / ss_tot),
        "recon_mean_cosine": float(cos.mean().item()),
        "recon_cosine_p10": float(torch.quantile(cos, 0.1).item()),
        "nn10_same_c1": nn_c1,
        "nn10_same_c1_random_baseline": rand_c1,
        "nn10_same_c1c2": nn_c12,
        "nn10_same_c1c2_random_baseline": rand_c12,
        "c1_top_share": float(p1.max()),
        "c1_used_codes": int((p1 > 0).sum()),
    }
    return stats


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(root, "data"))
    parser.add_argument("--out-dir", default=os.path.join(root, "outputs"))
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--rqvae", default="")
    parser.add_argument("--embeddings", default="")
    parser.add_argument("--dataset", default="beauty", choices=["beauty", "sports", "toys"])
    parser.add_argument("--split", default="test", choices=["valid", "test"])
    parser.add_argument("--max-users", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    sid_path = os.path.join(args.out_dir, "semantic_ids.npy")
    if not os.path.exists(sid_path):
        raise FileNotFoundError(f"{sid_path} missing")
    sid_table = np.load(sid_path).astype(np.int64)
    ckpt_path = args.checkpoint or os.path.join(args.out_dir, "tiger_best.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"{ckpt_path} missing")
    model, codec, ckpt = load_tiger(ckpt_path, device)
    print(f"[info] ckpt={ckpt_path} step={ckpt.get('step')} users={args.max_users or 'all'}")

    result = {"checkpoint": ckpt_path, "train_step": ckpt.get("step")}
    result["token_accuracy"] = token_diagnostics(args, model, codec, sid_table, device)
    args.rqvae = args.rqvae or os.path.join(args.out_dir, "rqvae.pt")
    args.embeddings = args.embeddings or os.path.join(args.out_dir, "item_embeddings.npy")
    result["rqvae"] = rqvae_diagnostics(args, sid_table, device)

    out_path = os.path.join(args.out_dir, "diagnostics.json")
    write_json(out_path, result)
    print(json.dumps(result, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
