from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import json

import yaml


@dataclass
class PreprocessingConfig:
    original_sampling_rate: int = 250
    target_sampling_rate: int = 250
    time_window_ms: tuple[int, int] = (0, 1000)
    baseline_window_ms: tuple[int, int] | None = None
    bandpass_hz: tuple[float, float] | None = (0.5, 80.0)
    notch_hz: float | None = None
    normalization: str = "train_channel_time_zscore"


@dataclass
class EncoderConfig:
    size: str = "small"
    channels: int = 63
    time_points: int | None = None
    embedding_dim: int = 512
    dropout: float = 0.25


@dataclass
class ExperimentConfig:
    dataset_root: str = "things-eeg"
    eeg_dir: str = "Preprocessed_data_250Hz_whiten"
    image_set_dir: str = "Image_set_Resize"
    output_dir: str = "results/baseline"
    clip_model: str = "openai/clip-vit-base-patch32"
    prompt_template: str = "a photo of a {category}"
    seed: int = 42
    subjects: list[str] = field(default_factory=lambda: [f"sub-{i:02d}" for i in range(1, 11)])
    batch_size: int = 64
    epochs: int = 50
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    temperature: float = 0.07
    learn_temperature: bool = False
    loss: str = "contrastive"
    scheduler: str = "cosine"
    warmup_epochs: int = 3
    early_stopping_patience: int = 8
    num_workers: int = 0
    amp: bool = True
    validation_category_fraction: float = 0.1
    random_label_sanity_check: bool = False
    max_train_trials: int | None = None
    max_val_trials: int | None = None
    max_test_trials: int | None = None
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)


def _coerce_dataclass(cls, value: dict[str, Any]):
    fields = {f.name: f for f in cls.__dataclass_fields__.values()}
    kwargs = {}
    for key, item in value.items():
        if key not in fields:
            kwargs[key] = item
        elif fields[key].type is EncoderConfig or key == "encoder":
            kwargs[key] = _coerce_dataclass(EncoderConfig, item)
        elif fields[key].type is PreprocessingConfig or key == "preprocessing":
            kwargs[key] = _coerce_dataclass(PreprocessingConfig, item)
        elif key.endswith("_ms") or key.endswith("_hz"):
            kwargs[key] = tuple(item) if isinstance(item, list) else item
        else:
            kwargs[key] = item
    return cls(**kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) if path.suffix in {".yaml", ".yml"} else json.load(f)
    return _coerce_dataclass(ExperimentConfig, data or {})


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=2)
