from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


DEFAULT_LABELS = [
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "del",
    "nothing",
    "space",
]


class HandFlowNet(nn.Module):
    def __init__(self, num_classes: int, labels: list[str] | None = None) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.labels = labels or DEFAULT_LABELS[:num_classes]
        self.network = nn.Sequential(
            nn.BatchNorm1d(63),
            nn.Linear(63, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)

    def save(self, path: str | Path) -> None:
        checkpoint = {
            "num_classes": self.num_classes,
            "labels": self.labels,
            "state_dict": self.state_dict(),
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "HandFlowNet":
        checkpoint: dict[str, Any] = torch.load(path, map_location=map_location)
        model = cls(
            num_classes=checkpoint["num_classes"],
            labels=checkpoint.get("labels"),
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        return model

    def get_label_map(self) -> dict[int, str]:
        return {index: label for index, label in enumerate(self.labels)}
