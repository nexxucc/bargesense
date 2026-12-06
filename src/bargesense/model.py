"""Small CNN over log-mel features; one logit for P(interruption)."""

from __future__ import annotations

import torch
from torch import nn

CHANNELS = (16, 32, 64, 96)


class BargeCNN(nn.Module):
    def __init__(self, channels=CHANNELS, dropout: float = 0.2):
        super().__init__()
        blocks = []
        prev = 1
        for i, width in enumerate(channels):
            blocks += [
                nn.Conv2d(prev, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
            ]
            if i < len(channels) - 1:
                blocks.append(nn.MaxPool2d(2))
            prev = width
        self.body = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * prev, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``[batch, 1, mels, frames]`` -> ``[batch, 1]``."""
        h = self.body(x)
        pooled = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        return self.head(self.dropout(pooled))


def build_model(config: dict | None = None) -> BargeCNN:
    config = config or {}
    return BargeCNN(tuple(config.get("channels", CHANNELS)), config.get("dropout", 0.2))
