from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import csv
import re

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from baselines import random_baseline
from clip_text import get_text_embeddings
from config import ExperimentConfig, load_config, save_config
from dataset import (
    ThingsEEGDataset,
    _find_labels,
    _find_tensor,
    assert_zero_shot,
    category_validation_split,
    eeg_to_trials,
    load_categories,
    load_subject_payload,
)
from evaluate import evaluate_model
from losses import embedding_regression_loss, multi_positive_contrastive_loss
from metrics import summarize_subjects
from models.eeg_encoder import EEGEncoder
from preprocessing import EEGPreprocessor
from utils import device, ensure_dir, set_seed, write_json


def _scheduler(optimizer, cfg: ExperimentConfig):
    if cfg.scheduler == "none":
        return None
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs - cfg.warmup_epochs))


def _temperature_parameter(cfg: ExperimentConfig, dev: torch.device):
    value = torch.tensor(float(cfg.temperature), device=dev)
    if cfg.learn_temperature:
        return nn.Parameter(value.log())
    return value


def _limit_indices(indices: torch.Tensor, limit: int | None, seed: int) -> torch.Tensor:
    if limit is None or limit <= 0 or indices.numel() <= limit:
        return indices
    generator = torch.Generator().manual_seed(seed)
    return indices[torch.randperm(indices.numel(), generator=generator)[:limit]]


def train_subject(cfg: ExperimentConfig, subject: str, train_categories, test_categories) -> dict:
    dev = device()
    out = ensure_dir(Path(cfg.output_dir) / subject)
    preprocessor = EEGPreprocessor(**vars(cfg.preprocessing))

    train_file = Path(cfg.dataset_root) / cfg.eeg_dir / subject / "train.pt"
    test_file = Path(cfg.dataset_root) / cfg.eeg_dir / subject / "test.pt"
    train_payload = load_subject_payload(train_file)
    raw_train_eeg = eeg_to_trials(_find_tensor(train_payload), cfg.encoder.channels)
    all_train_labels = _find_labels(train_payload, len(raw_train_eeg), train_categories)
    train_idx, val_idx = category_validation_split(all_train_labels, cfg.validation_category_fraction, cfg.seed)
    train_idx = _limit_indices(train_idx, cfg.max_train_trials, cfg.seed)
    val_idx = _limit_indices(val_idx, cfg.max_val_trials, cfg.seed + 1)
    stats = preprocessor.fit(raw_train_eeg[train_idx])

    train_ds = ThingsEEGDataset(train_file, train_categories, preprocessor, stats, cfg.encoder.channels, train_idx, cfg.random_label_sanity_check, cfg.seed)
    val_ds = ThingsEEGDataset(train_file, train_categories, preprocessor, stats, cfg.encoder.channels, val_idx)
    test_indices = None
    if cfg.max_test_trials is not None and cfg.max_test_trials > 0:
        test_payload = load_subject_payload(test_file)
        raw_test_eeg = eeg_to_trials(_find_tensor(test_payload), cfg.encoder.channels)
        test_indices = _limit_indices(torch.arange(len(raw_test_eeg)), cfg.max_test_trials, cfg.seed + 2)
    test_ds = ThingsEEGDataset(test_file, test_categories, preprocessor, stats, cfg.encoder.channels, test_indices)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    train_text = get_text_embeddings([c.name for c in train_categories], cfg.prompt_template, cfg.clip_model, Path(cfg.output_dir) / "cache" / "train_text.pt", dev)
    test_text = get_text_embeddings([c.name for c in test_categories], cfg.prompt_template, cfg.clip_model, Path(cfg.output_dir) / "cache" / "test_text.pt", dev)

    model = EEGEncoder(cfg.encoder.channels, train_text.shape[1], cfg.encoder.size, cfg.encoder.dropout).to(dev)
    temp = _temperature_parameter(cfg, dev)
    params = list(model.parameters()) + ([temp] if isinstance(temp, nn.Parameter) else [])
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, betas=(0.9, 0.999))
    scheduler = _scheduler(optimizer, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and dev.type == "cuda")

    best_val = -1.0
    best_path = out / "best_model.pt"
    patience = 0
    history = []
    train_text_dev = train_text.to(dev)
    val_text_dev = train_text.to(dev)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for batch in tqdm(train_loader, desc=f"{subject} epoch {epoch}", leave=False):
            eeg = batch["eeg"].to(dev)
            labels = batch["label"].to(dev)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=cfg.amp and dev.type == "cuda"):
                eeg_emb = model(eeg)
                temperature = temp.exp() if isinstance(temp, nn.Parameter) else temp
                if cfg.loss == "regression":
                    loss = embedding_regression_loss(eeg_emb, train_text_dev, labels)
                else:
                    loss = multi_positive_contrastive_loss(eeg_emb, train_text_dev, labels, temperature)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        if scheduler and epoch > cfg.warmup_epochs:
            scheduler.step()

        val_metrics, _, _ = evaluate_model(model, val_loader, val_text_dev, dev)
        row = {"epoch": epoch, "train_loss": float(sum(losses) / len(losses)), **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        print(f"{subject} epoch {epoch}: train_loss={row['train_loss']:.4f} val_top1={row['val_top1']:.4f} val_top5={row['val_top5']:.4f}")
        if val_metrics["top1"] > best_val:
            best_val = val_metrics["top1"]
            patience = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": asdict(cfg),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "normalization": {"mean": stats.mean.cpu(), "std": stats.std.cpu()},
                },
                best_path,
            )
        else:
            patience += 1
            if patience >= cfg.early_stopping_patience:
                break

    checkpoint = torch.load(best_path, map_location=dev, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test_metrics, similarity, test_labels = evaluate_model(model, test_loader, test_text, dev)
    torch.save({"similarity": similarity, "labels": test_labels, "categories": [c.name for c in test_categories]}, out / "test_predictions.pt")
    write_json(history, out / "history.json")
    write_json({"preprocessing": preprocessor.describe(), "stats_from": "training categories only"}, out / "preprocessing.json")
    random_metrics = random_baseline(len(test_labels), len(test_categories), test_labels.tolist(), cfg.seed)
    metrics = {"subject": subject, **test_metrics, "random_top1": random_metrics["top1"], "random_top5": random_metrics["top5"]}
    write_json(metrics, out / "test_metrics.json")
    return metrics


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--subject")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    ensure_dir(cfg.output_dir)
    save_config(cfg, Path(cfg.output_dir) / "config.json")

    root = Path(cfg.dataset_root)
    train_categories = load_categories(root, cfg.image_set_dir, "train")
    test_categories = load_categories(root, cfg.image_set_dir, "test")
    assert_zero_shot(train_categories, test_categories)

    subject = args.subject
    if subject and re.fullmatch(r"\d+", subject):
        subject = f"sub-{int(subject):02d}"
    subjects = [subject] if subject else cfg.subjects
    rows = [train_subject(cfg, subject, train_categories, test_categories) for subject in subjects]
    summary = summarize_subjects(rows)
    with (Path(cfg.output_dir) / "per_subject_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_json(summary, Path(cfg.output_dir) / "summary_metrics.json")
    print(summary)


if __name__ == "__main__":
    main()
