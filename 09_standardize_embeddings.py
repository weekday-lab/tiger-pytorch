#!/usr/bin/env python
"""Standardize embeddings per dimension (zero mean, unit variance)."""
import argparse
import json
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="src", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stats", default="")
    args = parser.parse_args()

    x = np.load(args.src).astype(np.float32)
    mean = x.mean(axis=0)
    std = x.std(axis=0).clip(min=1e-8)
    z = ((x - mean) / std).astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out, z)
    stats = {
        "source": os.path.abspath(args.src),
        "shape": list(z.shape),
        "mean_abs_avg": float(np.abs(mean).mean()),
        "std_avg": float(std.mean()),
        "std_min": float(std.min()),
        "std_max": float(std.max()),
        "output_std": float(z.std(axis=0).mean()),
    }
    if args.stats:
        with open(args.stats, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
