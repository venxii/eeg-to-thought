from __future__ import annotations

import torch
from torch import nn

from utils import l2_normalize


class SeparableConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple[int, int], padding: tuple[int, int]):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class EEGEncoder(nn.Module):
    def __init__(self, channels: int = 63, embedding_dim: int = 512, size: str = "small", dropout: float = 0.25):
        super().__init__()
        widths = {
            "small": (16, 32, 64),
            "medium": (32, 64, 128),
        }
        if size not in widths:
            raise ValueError(f"Unknown encoder size {size!r}; choose one of {sorted(widths)}")
        f1, f2, f3 = widths[size]
        self.net = nn.Sequential(
            nn.Conv2d(1, f1, kernel_size=(1, 25), padding=(0, 12), bias=False),
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f2, kernel_size=(channels, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
            SeparableConv2d(f2, f3, kernel_size=(1, 15), padding=(0, 7)),
            nn.BatchNorm2d(f3),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.projection = nn.Sequential(
            nn.Linear(f3, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        if eeg.ndim != 3:
            raise ValueError(f"Expected EEG [batch, channels, time], got {tuple(eeg.shape)}")
        x = eeg.unsqueeze(1)
        embedding = self.projection(self.net(x))
        return l2_normalize(embedding)
