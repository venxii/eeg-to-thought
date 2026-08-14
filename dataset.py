from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import re

import numpy as np
import torch
from torch.utils.data import Dataset

from preprocessing import EEGPreprocessor, NormalizationStats
from utils import is_git_lfs_pointer


DATA_KEYS = ("eeg", "eeg_data", "data", "x", "X", "preprocessed_eeg_data", "preprocessed_eeg")
LABEL_KEYS = ("labels", "label", "y", "category", "category_id", "concept", "concepts", "class_id")


@dataclass(frozen=True)
class Category:
    index: int
    folder: str
    name: str


def category_from_folder(folder: str) -> Category:
    match = re.match(r"^(\d+)_(.+)$", folder)
    if not match:
        raise ValueError(f"Category folder must look like '00001_name', got {folder!r}")
    return Category(index=int(match.group(1)) - 1, folder=folder, name=match.group(2).replace("_", " "))


def load_categories(dataset_root: str | Path, image_set_dir: str, split: str) -> list[Category]:
    root = Path(dataset_root) / image_set_dir / f"{split}_images"
    if not root.exists():
        raise FileNotFoundError(f"Missing category directory: {root}")
    return [category_from_folder(p.name) for p in sorted(root.iterdir()) if p.is_dir()]


def assert_zero_shot(train_categories: list[Category], test_categories: list[Category]) -> None:
    train = {c.name for c in train_categories}
    test = {c.name for c in test_categories}
    overlap = train & test
    assert not overlap, f"Train/test categories overlap: {sorted(overlap)[:10]}"


def load_subject_payload(path: str | Path) -> Any:
    path = Path(path)
    if is_git_lfs_pointer(path):
        raise RuntimeError(
            f"{path} is a Git LFS pointer, not downloaded EEG data. "
            "Run `git -C things-eeg lfs pull` before training or inspection."
        )
    return torch.load(path, map_location="cpu", weights_only=False)


def _find_tensor(payload: Any) -> torch.Tensor:
    if torch.is_tensor(payload):
        return payload
    if isinstance(payload, dict):
        for key in DATA_KEYS:
            if key in payload and (torch.is_tensor(payload[key]) or isinstance(payload[key], np.ndarray)):
                return torch.as_tensor(payload[key])
        tensors = [
            (k, v)
            for k, v in payload.items()
            if (torch.is_tensor(v) or isinstance(v, np.ndarray)) and v.ndim >= 2 and np.issubdtype(np.asarray(v).dtype, np.number)
        ]
        if tensors:
            return torch.as_tensor(max(tensors, key=lambda item: np.asarray(item[1]).size)[1])
    raise KeyError(f"Could not find EEG tensor in payload type {type(payload).__name__}")


def _find_labels(payload: Any, n_trials: int, categories: list[Category]) -> torch.Tensor:
    if isinstance(payload, dict):
        for key in LABEL_KEYS:
            if key in payload:
                value = payload[key]
                labels = torch.as_tensor(value, dtype=torch.long)
                if labels.numel() == n_trials:
                    return labels.flatten()
    if n_trials % len(categories) == 0:
        repeats = n_trials // len(categories)
        return torch.arange(len(categories), dtype=torch.long).repeat_interleave(repeats)
    raise KeyError(
        "Could not infer category labels. Expected a label key matching trial count, "
        f"or trial count divisible by {len(categories)} categories."
    )


def eeg_to_trials(eeg: torch.Tensor, channels: int = 63) -> torch.Tensor:
    eeg = eeg.float()
    if eeg.ndim == 2:
        eeg = eeg.unsqueeze(0)
    if eeg.ndim > 3:
        eeg = eeg.reshape(-1, eeg.shape[-2], eeg.shape[-1])
    if eeg.ndim != 3:
        raise ValueError(f"Expected EEG as [N,C,T] or flattenable to it, got {tuple(eeg.shape)}")
    if eeg.shape[1] != channels and eeg.shape[2] == channels:
        eeg = eeg.transpose(1, 2)
    if eeg.shape[1] != channels:
        raise ValueError(f"Expected {channels} EEG channels, got tensor shape {tuple(eeg.shape)}")
    return eeg.contiguous()


class ThingsEEGDataset(Dataset):
    def __init__(
        self,
        subject_file: str | Path,
        categories: list[Category],
        preprocessor: EEGPreprocessor,
        normalization: NormalizationStats,
        channel_count: int = 63,
        indices: torch.Tensor | None = None,
        shuffle_labels: bool = False,
        seed: int = 0,
    ) -> None:
        payload = load_subject_payload(subject_file)
        eeg = eeg_to_trials(_find_tensor(payload), channels=channel_count)
        labels = _find_labels(payload, len(eeg), categories)
        if indices is not None:
            eeg = eeg[indices]
            labels = labels[indices]
        if shuffle_labels:
            generator = torch.Generator().manual_seed(seed)
            labels = labels[torch.randperm(labels.numel(), generator=generator)]
        self.eeg = preprocessor.transform(eeg, normalization)
        self.labels = labels.long()
        self.categories = categories

    def __len__(self) -> int:
        return len(self.eeg)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        label = self.labels[idx]
        return {
            "eeg": self.eeg[idx],
            "label": label,
            "category": self.categories[int(label)].name,
        }


def category_validation_split(labels: torch.Tensor, fraction: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    categories = torch.unique(labels).tolist()
    generator = torch.Generator().manual_seed(seed)
    perm = torch.tensor(categories)[torch.randperm(len(categories), generator=generator)]
    n_val = max(1, int(round(len(categories) * fraction))) if fraction > 0 else 0
    val_categories = set(perm[:n_val].tolist())
    mask = torch.tensor([int(x) in val_categories for x in labels], dtype=torch.bool)
    return (~mask).nonzero(as_tuple=False).flatten(), mask.nonzero(as_tuple=False).flatten()
