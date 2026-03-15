from __future__ import annotations

import torch
from torch import nn

import config


class TutorialMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(config.INPUT_DIM, config.HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM),
            nn.ReLU(),
        )
        self.head = nn.Linear(config.HIDDEN_DIM, config.OUTPUT_DIM)

    def forward(
        self, features: torch.Tensor, *, return_hidden: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(features)
        logits = self.head(hidden)
        if return_hidden:
            return logits, hidden
        return logits


def build_model(device: torch.device) -> TutorialMLP:
    model = TutorialMLP().to(device)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    return model
