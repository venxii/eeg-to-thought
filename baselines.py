from __future__ import annotations

import random


def random_baseline(n_trials: int, n_categories: int, labels, seed: int) -> dict[str, float]:
    rng = random.Random(seed)
    top1_hits = 0
    top5_hits = 0
    for label in labels:
        picks = rng.sample(range(n_categories), k=min(5, n_categories))
        top1_hits += int(picks[0] == int(label))
        top5_hits += int(int(label) in picks)
    return {"top1": top1_hits / n_trials, "top5": top5_hits / n_trials}
