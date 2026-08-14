from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import load_config
from dataset import ThingsEEGDataset, assert_zero_shot, load_categories, load_subject_payload, _find_tensor, eeg_to_trials
from preprocessing import EEGPreprocessor, NormalizationStats
from models.eeg_encoder import EEGEncoder
from clip_text import get_text_embeddings
from metrics import chance_levels, topk_accuracy
from utils import device, write_json


def _limit_indices(n_items: int, limit: int | None, seed: int) -> torch.Tensor | None:
    if limit is None or limit <= 0 or n_items <= limit:
        return None
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(n_items, generator=generator)[:limit]


@torch.no_grad()
def evaluate_model(model, loader, text_embeddings: torch.Tensor, device_: torch.device) -> tuple[dict[str, float], torch.Tensor, torch.Tensor]:
    model.eval()
    sims = []
    labels = []
    text_embeddings = text_embeddings.to(device_)
    for batch in loader:
        eeg = batch["eeg"].to(device_)
        label = batch["label"].to(device_)
        sim = model(eeg) @ text_embeddings.T
        sims.append(sim.cpu())
        labels.append(label.cpu())
    similarity = torch.cat(sims)
    labels = torch.cat(labels)
    return {
        "top1": topk_accuracy(similarity, labels, 1),
        "top5": topk_accuracy(similarity, labels, 5),
        **chance_levels(text_embeddings.shape[0]),
    }, similarity, labels


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--subject", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    dev = device()
    root = Path(cfg.dataset_root)
    train_categories = load_categories(root, cfg.image_set_dir, "train")
    test_categories = load_categories(root, cfg.image_set_dir, "test")
    assert_zero_shot(train_categories, test_categories)

    subject = args.subject
    if subject.isdigit():
        subject = f"sub-{int(subject):02d}"

    checkpoint = torch.load(args.checkpoint, map_location=dev, weights_only=False)
    preprocessor = EEGPreprocessor(**vars(cfg.preprocessing))
    if "normalization" in checkpoint:
        stats = NormalizationStats(
            mean=checkpoint["normalization"]["mean"].cpu(),
            std=checkpoint["normalization"]["std"].cpu(),
        )
    else:
        train_payload = load_subject_payload(root / cfg.eeg_dir / subject / "train.pt")
        train_eeg = eeg_to_trials(_find_tensor(train_payload), cfg.encoder.channels)
        stats = preprocessor.fit(train_eeg)
    test_indices = None
    if cfg.max_test_trials is not None and cfg.max_test_trials > 0:
        test_payload = load_subject_payload(root / cfg.eeg_dir / subject / "test.pt")
        test_eeg = eeg_to_trials(_find_tensor(test_payload), cfg.encoder.channels)
        test_indices = _limit_indices(len(test_eeg), cfg.max_test_trials, cfg.seed + 2)
    test_ds = ThingsEEGDataset(root / cfg.eeg_dir / subject / "test.pt", test_categories, preprocessor, stats, cfg.encoder.channels, test_indices)
    loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    text = get_text_embeddings([c.name for c in test_categories], cfg.prompt_template, cfg.clip_model, Path(cfg.output_dir) / "cache" / "test_text.pt", dev)
    model = EEGEncoder(cfg.encoder.channels, text.shape[1], cfg.encoder.size, cfg.encoder.dropout).to(dev)
    model.load_state_dict(checkpoint["model"])

    metrics, similarity, labels = evaluate_model(model, loader, text, dev)
    out = Path(cfg.output_dir) / subject
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"similarity": similarity, "labels": labels}, out / "test_predictions.pt")
    write_json(metrics, out / "test_metrics.json")
    print(metrics)


if __name__ == "__main__":
    main()
