import torch

from .data import TokenCodec
from .metrics import ndcg_at_k, recall_at_k
from .model import score_sids


@torch.no_grad()
def evaluate_sample100(
    model,
    examples,
    sid_table,
    negatives: dict[str, list[int]],
    codec: TokenCodec,
    device,
    max_users: int | None = None,
    candidate_batch_size: int = 256,
    desc: str = "eval",
) -> dict:
    """Rank target + sampled negatives by Semantic-ID log-probability."""
    model.eval()
    if max_users is not None:
        examples = examples[:max_users]
    max_candidates = 1 + max((len(v) for v in negatives.values()), default=99)

    totals = {f"recall@{k}": 0.0 for k in (5, 10)}
    totals.update({f"ndcg@{k}": 0.0 for k in (5, 10)})
    counted = 0
    missing_neg = 0

    for user, hist, target in examples:
        negs = negatives.get(user, [])
        if not negs:
            missing_neg += 1
            continue
        hist_sids = [sid_table[i] for i in hist]
        input_ids = torch.tensor([codec.encode_input(user, hist_sids)], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)

        candidates = [target]
        seen = {target}
        for n in negs:
            if n not in seen:
                candidates.append(n)
                seen.add(n)
            if len(candidates) == max_candidates:
                break
        cand_sids = torch.from_numpy(sid_table[candidates]).to(device)
        scores = score_sids(
            model,
            input_ids,
            attention_mask,
            cand_sids,
            codec,
            batch_size=candidate_batch_size,
        )
        order = torch.argsort(scores, descending=True).cpu().tolist()
        ranked = [candidates[i] for i in order]

        for k in (5, 10):
            totals[f"recall@{k}"] += recall_at_k(ranked, target, k)
            totals[f"ndcg@{k}"] += ndcg_at_k(ranked, target, k)
        counted += 1

    out = {key: value / max(counted, 1) for key, value in totals.items()}
    out["num_users"] = counted
    out["missing_negatives"] = missing_neg
    print(
        f"[{desc}] users={counted} "
        + " ".join(f"{k}={v:.4f}" for k, v in out.items() if isinstance(v, float))
    )
    return out
