import os

import numpy as np
import torch

DATASETS = {
    "beauty": {
        "seq": "Beauty.txt",
        "neg": "Beauty_sample.txt",
        "attrs": "Beauty_item2attributes.json",
    },
    "sports": {
        "seq": "Sports_and_Outdoors.txt",
        "neg": "Sports_and_Outdoors_sample.txt",
        "attrs": "Sports_and_Outdoors_item2attributes.json",
    },
    "toys": {
        "seq": "Toys_and_Games.txt",
        "neg": "Toys_and_Games_sample.txt",
        "attrs": "Toys_and_Games_item2attributes.json",
    },
}


def read_sequences(path: str) -> dict[str, list[int]]:
    seqs: dict[str, list[int]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            seqs[parts[0]] = [int(x) for x in parts[1:]]
    return seqs


def read_negatives(path: str) -> dict[str, list[int]]:
    negs: dict[str, list[int]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            negs[parts[0]] = [int(x) for x in parts[1:]]
    return negs


def build_examples(
    sequences: dict[str, list[int]],
    split: str,
    max_history: int = 20,
) -> list[tuple[str, list[int], int]]:
    """Leave-one-out split: last item test, second-last valid, rest train."""
    examples: list[tuple[str, list[int], int]] = []
    for user, items in sequences.items():
        if len(items) < 3:
            continue
        if split == "train":
            prefix = items[:-2]
            for t in range(1, len(prefix)):
                hist = prefix[:t][-max_history:]
                examples.append((user, hist, prefix[t]))
        elif split == "valid":
            hist = items[:-2][-max_history:]
            examples.append((user, hist, items[-2]))
        elif split == "test":
            hist = items[:-1][-max_history:]
            examples.append((user, hist, items[-1]))
        else:
            raise ValueError(f"unknown split: {split}")
    return examples


def sample_negatives(
    sequences: dict[str, list[int]],
    num_items: int,
    num_neg: int = 99,
    seed: int = 42,
) -> dict[str, list[int]]:
    rng = np.random.default_rng(seed)
    out: dict[str, list[int]] = {}
    for user, items in sequences.items():
        seen = set(items)
        negs = []
        while len(negs) < num_neg:
            candidate = int(rng.integers(1, num_items + 1))
            if candidate not in seen:
                seen.add(candidate)
                negs.append(candidate)
        out[user] = negs
    return out


class TokenCodec:
    """Maps semantic codewords and user ids to one shared token vocabulary."""

    def __init__(self, num_users: int = 2000, num_levels: int = 4, codebook_size: int = 256):
        self.num_users = num_users
        self.num_levels = num_levels
        self.codebook_size = codebook_size
        self.pad_id = num_levels * codebook_size + num_users
        self.bos_id = self.pad_id + 1
        self.eos_id = self.pad_id + 2
        self.vocab_size = self.pad_id + 3

    def user_token(self, user: str) -> int:
        try:
            uid = int(user)
        except ValueError:
            uid = abs(hash(user)) % 10**9
        return self.num_levels * self.codebook_size + (uid - 1) % self.num_users

    def sid_tokens(self, sid) -> list[int]:
        return [level * self.codebook_size + int(code) for level, code in enumerate(sid)]

    def encode_input(self, user: str, history_sids) -> list[int]:
        ids = [self.user_token(user)] if getattr(self, "use_user_token", True) else []
        for sid in history_sids:
            ids.extend(self.sid_tokens(sid))
        return ids

    def encode_label(self, sid) -> list[int]:
        return self.sid_tokens(sid) + [self.eos_id]


class PaddedBatches:
    """Pre-tokenize every example once; each training batch is a tensor slice."""

    def __init__(self, examples, sid_table: np.ndarray, codec: TokenCodec, max_history: int,
                 batch_size: int, seed: int):
        sid_len = sid_table.shape[1]
        length = 1 + max_history * sid_len
        self.ids = np.full((len(examples), length), codec.pad_id, dtype=np.int64)
        self.mask = np.zeros((len(examples), length), dtype=np.int64)
        self.labels = np.zeros((len(examples), sid_len + 1), dtype=np.int64)
        for i, (user, hist, target) in enumerate(examples):
            row = codec.encode_input(user, [sid_table[j] for j in hist])
            self.ids[i, :len(row)] = row
            self.mask[i, :len(row)] = 1
            self.labels[i] = codec.encode_label(sid_table[target])
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.n = len(examples)
        print(f"[data] padded input {self.ids.shape}, labels {self.labels.shape}")

    def batches(self):
        order = self.rng.permutation(self.n)
        pos = 0
        while True:
            if pos + self.batch_size > self.n:
                order = self.rng.permutation(self.n)
                pos = 0
            idx = order[pos:pos + self.batch_size]
            pos += self.batch_size
            yield {
                "input_ids": torch.from_numpy(self.ids[idx]),
                "attention_mask": torch.from_numpy(self.mask[idx]),
                "labels": torch.from_numpy(self.labels[idx]),
            }


def load_dataset(data_dir: str, name: str = "beauty"):
    meta = DATASETS[name]
    seq_path = os.path.join(data_dir, meta["seq"])
    neg_path = os.path.join(data_dir, meta["neg"])
    if not os.path.exists(seq_path):
        raise FileNotFoundError(f"{seq_path} not found. Run scripts/00_download_data.py first.")
    sequences = read_sequences(seq_path)
    negatives = read_negatives(neg_path) if os.path.exists(neg_path) else {}
    num_items = max(max(s) for s in sequences.values())
    return sequences, negatives, num_items
