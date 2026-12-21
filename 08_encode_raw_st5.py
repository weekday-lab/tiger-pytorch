#!/usr/bin/env python
"""Encode item texts with Sentence-T5 raw (pre-normalization) embeddings.

The local sentence-t5-base model directory registers a trailing Normalize module
in modules.json, which forces L2 normalization even when normalize_embeddings=False.
This script rebuilds the pipeline without that module, matching the paper's raw
Sentence-T5 embedding usage.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
import sentence_transformers.models as st_models

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tiger_repro.utils import format_seconds, get_device, read_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
    parser.add_argument("--model", required=True, help="local Sentence-T5 model directory")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import time

    device = get_device(args.device)
    data_dir = os.path.abspath(args.data_dir)
    out_path = os.path.abspath(args.out)
    if os.path.exists(out_path):
        print(f"[skip] {out_path} already exists")
        return

    text_by_id = read_json(os.path.join(data_dir, "beauty_item_text.json"))
    num_items = max(int(k) for k in text_by_id)
    texts = [text_by_id.get(str(i), "Unknown beauty product") for i in range(1, num_items + 1)]
    print(f"items: {num_items}")

    st = SentenceTransformer(args.model, device=str(device))
    kept = [m for m in st if not isinstance(m, st_models.Normalize)]
    print(f"[modules] kept: {[type(m).__name__ for m in kept]}")
    raw = SentenceTransformer(modules=kept, device=str(device))
    raw.eval()

    start = time.time()
    emb = raw.encode(
        texts,
        batch_size=args.batch_size,
        normalize_embeddings=False,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1)
    print(
        f"[done] {emb.shape} in {format_seconds(time.time() - start)}; "
        f"norm mean={norms.mean():.4f} min={norms.min():.4f} max={norms.max():.4f}"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, emb)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
