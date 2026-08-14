from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class NormalizationStats:
    mean: torch.Tensor
    std: torch.Tensor


class EEGPreprocessor:
    def __init__(
        self,
        original_sampling_rate: int = 250,
        target_sampling_rate: int = 250,
        time_window_ms: tuple[int, int] = (0, 1000),
        baseline_window_ms: tuple[int, int] | None = None,
        bandpass_hz: tuple[float, float] | None = None,
        notch_hz: float | None = None,
        normalization: str = "train_channel_time_zscore",
    ) -> None:
        self.original_sampling_rate = original_sampling_rate
        self.target_sampling_rate = target_sampling_rate
        self.time_window_ms = tuple(time_window_ms)
        self.baseline_window_ms = tuple(baseline_window_ms) if baseline_window_ms else None
        self.bandpass_hz = tuple(bandpass_hz) if bandpass_hz else None
        self.notch_hz = notch_hz
        self.normalization = normalization

    def _window(self, eeg: torch.Tensor, window_ms: tuple[int, int]) -> torch.Tensor:
        start = max(0, round(window_ms[0] * self.original_sampling_rate / 1000))
        stop = min(eeg.shape[-1], round(window_ms[1] * self.original_sampling_rate / 1000))
        if stop <= start:
            raise ValueError(f"Invalid time window {window_ms} for EEG with {eeg.shape[-1]} points")
        return eeg[..., start:stop]

    def _downsample(self, eeg: torch.Tensor) -> torch.Tensor:
        if self.target_sampling_rate == self.original_sampling_rate:
            return eeg
        new_t = round(eeg.shape[-1] * self.target_sampling_rate / self.original_sampling_rate)
        return F.interpolate(eeg, size=new_t, mode="linear", align_corners=False)

    def prepare_before_stats(self, eeg: torch.Tensor) -> torch.Tensor:
        eeg = torch.nan_to_num(eeg.float(), nan=0.0, posinf=0.0, neginf=0.0)
        if self.baseline_window_ms is not None:
            baseline = self._window(eeg, self.baseline_window_ms).mean(dim=-1, keepdim=True)
            eeg = eeg - baseline
        eeg = self._window(eeg, self.time_window_ms)
        eeg = self._downsample(eeg)
        return eeg

    def fit(self, train_eeg: torch.Tensor) -> NormalizationStats:
        train_eeg = self.prepare_before_stats(train_eeg)
        if self.normalization == "none":
            mean = torch.zeros((1, train_eeg.shape[1], 1), dtype=train_eeg.dtype)
            std = torch.ones((1, train_eeg.shape[1], 1), dtype=train_eeg.dtype)
        else:
            mean = train_eeg.mean(dim=(0, 2), keepdim=True)
            std = train_eeg.std(dim=(0, 2), keepdim=True).clamp_min(1e-6)
        return NormalizationStats(mean=mean, std=std)

    def transform(self, eeg: torch.Tensor, stats: NormalizationStats) -> torch.Tensor:
        eeg = self.prepare_before_stats(eeg)
        return (eeg - stats.mean) / stats.std

    def describe(self) -> dict:
        return {
            "original_sampling_rate": self.original_sampling_rate,
            "target_sampling_rate": self.target_sampling_rate,
            "time_window_ms": self.time_window_ms,
            "baseline_window_ms": self.baseline_window_ms,
            "bandpass_hz": self.bandpass_hz,
            "notch_hz": self.notch_hz,
            "normalization": self.normalization,
            "filter_note": "Downloaded files are already preprocessed/whitened; this pipeline applies windowing, optional baseline correction, optional resampling, and train-only z-scoring.",
        }
