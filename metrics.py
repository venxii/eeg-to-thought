from __future__ import annotations

import numpy as np
import torch


def topk_accuracy(similarity: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    k = min(k, similarity.shape[1])
    pred = similarity.topk(k, dim=1).indices
    return pred.eq(labels[:, None]).any(dim=1).float().mean().item()


def chance_levels(n_categories: int) -> dict[str, float]:
    return {"top1_chance": 1.0 / n_categories, "top5_chance": min(5, n_categories) / n_categories}


def summarize_subjects(rows: list[dict]) -> dict[str, float]:
    top1 = np.array([r["top1"] for r in rows], dtype=float)
    top5 = np.array([r["top5"] for r in rows], dtype=float)
    return {
        "mean_top1": float(top1.mean()),
        "std_top1": float(top1.std(ddof=0)),
        "mean_top5": float(top5.mean()),
        "std_top5": float(top5.std(ddof=0)),
    }
