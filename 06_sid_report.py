#!/usr/bin/env python
"""Report Semantic ID quality: codebook usage, category purity, prefix match."""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tiger_repro.utils import write_json


def parse_top_categories(text: str, depth: int = 2) -> str:
    if "Category: " not in text:
        return "NA"
    path = text.split("Category: ")[1].split(" | ")[0]
    parts = [p.strip() for p in path.split(">")]
    return " > ".join(parts[:depth])


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(root, "data"))
    parser.add_argument("--out-dir", default=os.path.join(root, "outputs"))
    parser.add_argument("--num-levels", type=int, default=3)
    args = parser.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    sid = np.load(os.path.join(args.out_dir, "semantic_ids.npy")).astype(np.int64)
    num_items = sid.shape[0] - 1
    text_by_id = json.load(open(os.path.join(data_dir, "beauty_item_text.json")))
    cats = {i: parse_top_categories(text_by_id[str(i)]) for i in range(1, num_items + 1)}

    levels = {}
    for lv in range(args.num_levels):
        counts = Counter(sid[1:, lv].tolist())
        prob = np.array(list(counts.values()), dtype=float) / num_items
        levels[f"level{lv + 1}"] = {
            "used_codes": len(counts),
            "usage": len(counts) / 256,
            "normalized_entropy": float(-(prob * np.log(prob)).sum() / np.log(256)),
            "top_code_share": float(prob.max()),
        }

    purity = {}
    for depth in range(1, args.num_levels + 1):
        groups = defaultdict(Counter)
        for i in range(1, num_items + 1):
            groups[tuple(sid[i, :depth].tolist())][cats[i]] += 1
        total = sum(sum(c.values()) for c in groups.values())
        hit = sum(max(c.values()) for c in groups.values())
        purity[f"c1..c{depth}"] = {
            "purity": hit / total,
            "num_groups": len(groups),
        }

    groups3 = defaultdict(list)
    for i in range(1, num_items + 1):
        groups3[tuple(sid[i, :3].tolist())].append(i)
    collisions = {k: v for k, v in groups3.items() if len(v) > 1}

    sequences = {}
    with open(os.path.join(data_dir, "Beauty.txt")) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                sequences[parts[0]] = [int(x) for x in parts[1:]]
    hits = {1: 0, 2: 0, 3: 0}
    users = 0
    for items in sequences.values():
        if len(items) < 2:
            continue
        hist, target = items[:-1], items[-1]
        users += 1
        for depth in (1, 2, 3):
            seen = {tuple(sid[i, :depth].tolist()) for i in hist}
            if tuple(sid[target, :depth].tolist()) in seen:
                hits[depth] += 1

    report = {
        "num_items": num_items,
        "levels": levels,
        "category_purity": purity,
        "prefix_groups": len(groups3),
        "collision_groups": len(collisions),
        "max_collision_group": max((len(v) for v in groups3.values()), default=0),
        "unique_sids": len({tuple(r) for r in sid[1:].tolist()}),
        "target_prefix_seen_in_history": {f"c1..c{d}": hits[d] / max(users, 1) for d in (1, 2, 3)},
        "num_users": users,
    }
    write_json(os.path.join(args.out_dir, "sid_report.json"), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
