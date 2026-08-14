from __future__ import annotations

from pathlib import Path
import json

import torch

from config import load_config
from dataset import _find_labels, _find_tensor, assert_zero_shot, eeg_to_trials, load_categories, load_subject_payload
from preprocessing import EEGPreprocessor
from utils import write_json


def inspect_subject(root: Path, eeg_dir: str, subject: str, train_categories, test_categories, channels: int) -> dict:
    result = {"subject": subject}
    for split, categories in (("train", train_categories), ("test", test_categories)):
        payload = load_subject_payload(root / eeg_dir / subject / f"{split}.pt")
        eeg = eeg_to_trials(_find_tensor(payload), channels)
        labels = _find_labels(payload, len(eeg), categories)
        result[split] = {
            "file": str(root / eeg_dir / subject / f"{split}.pt"),
            "trials": int(eeg.shape[0]),
            "channels": int(eeg.shape[1]),
            "time_points": int(eeg.shape[2]),
            "dtype": str(eeg.dtype),
            "category_count": len(categories),
            "label_count": int(labels.numel()),
            "unique_labels": int(torch.unique(labels).numel()),
            "repetitions_per_category_mean": float(labels.numel() / len(categories)),
            "has_nan": bool(torch.isnan(eeg.float()).any().item()),
        }
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--subject")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg.dataset_root)
    train_categories = load_categories(root, cfg.image_set_dir, "train")
    test_categories = load_categories(root, cfg.image_set_dir, "test")
    assert_zero_shot(train_categories, test_categories)

    subjects = [args.subject] if args.subject else cfg.subjects
    report = {
        "dataset_root": str(root),
        "eeg_dir": cfg.eeg_dir,
        "image_set_dir": cfg.image_set_dir,
        "subjects": subjects,
        "train_category_count": len(train_categories),
        "test_category_count": len(test_categories),
        "zero_shot_overlap": 0,
        "preprocessing": EEGPreprocessor(**vars(cfg.preprocessing)).describe(),
        "subject_reports": [inspect_subject(root, cfg.eeg_dir, s, train_categories, test_categories, cfg.encoder.channels) for s in subjects],
    }
    out = Path(cfg.output_dir) / "dataset_inspection.json"
    write_json(report, out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
