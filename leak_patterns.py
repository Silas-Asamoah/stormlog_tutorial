from __future__ import annotations

from collections import deque
from typing import Any

import torch


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return tensor.nelement() * tensor.element_size()


class NoRetention:
    def observe(
        self, *, hidden: torch.Tensor, logits: torch.Tensor, loss: torch.Tensor, step: int
    ) -> None:
        return

    def cached_bytes(self) -> int:
        return 0

    def finalize(self) -> dict[str, Any]:
        return {"mode": "baseline", "cached_tensors": 0, "cached_bytes": 0}


class DeviceTensorRetention:
    def __init__(self) -> None:
        self.hidden_cache: list[torch.Tensor] = []
        self.logit_cache: list[torch.Tensor] = []

    def observe(
        self, *, hidden: torch.Tensor, logits: torch.Tensor, loss: torch.Tensor, step: int
    ) -> None:
        self.hidden_cache.append(hidden.detach().clone())
        if step % 4 == 0:
            self.logit_cache.append(logits.detach().clone())

    def cached_bytes(self) -> int:
        return sum(_tensor_bytes(tensor) for tensor in self.hidden_cache) + sum(
            _tensor_bytes(tensor) for tensor in self.logit_cache
        )

    def finalize(self) -> dict[str, Any]:
        return {
            "mode": "device_tensor_retention",
            "cached_hidden_tensors": len(self.hidden_cache),
            "cached_logit_tensors": len(self.logit_cache),
            "cached_bytes": self.cached_bytes(),
        }


class ScalarSummaryRetention:
    def __init__(self, max_items: int = 24) -> None:
        self.summaries: deque[dict[str, float]] = deque(maxlen=max_items)

    def observe(
        self, *, hidden: torch.Tensor, logits: torch.Tensor, loss: torch.Tensor, step: int
    ) -> None:
        hidden_mean = hidden.detach().float().mean()
        hidden_std = hidden.detach().float().std()
        logit_max = logits.detach().float().max()
        self.summaries.append(
            {
                "step": float(step),
                "hidden_mean": float(hidden_mean.cpu().item()),
                "hidden_std": float(hidden_std.cpu().item()),
                "logit_max": float(logit_max.cpu().item()),
                "loss": float(loss.detach().cpu().item()),
            }
        )

    def cached_bytes(self) -> int:
        return 0

    def finalize(self) -> dict[str, Any]:
        return {
            "mode": "scalar_summary_retention",
            "summary_items": len(self.summaries),
            "cached_bytes": 0,
        }


def build_retention(mode: str) -> Any:
    if mode == "baseline":
        return NoRetention()
    if mode == "leaky":
        return DeviceTensorRetention()
    if mode == "fixed":
        return ScalarSummaryRetention()
    raise ValueError(f"Unsupported retention mode: {mode}")
