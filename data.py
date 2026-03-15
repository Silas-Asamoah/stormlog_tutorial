from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

import config


def _teacher_parameters() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(config.SEED + 101)
    weights = torch.randn(config.INPUT_DIM, config.OUTPUT_DIM, generator=generator)
    bias = torch.randn(config.OUTPUT_DIM, generator=generator)
    return weights, bias


def _make_split(
    *,
    samples: int,
    seed: int,
    weights: torch.Tensor,
    bias: torch.Tensor,
) -> TensorDataset:
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(samples, config.INPUT_DIM, generator=generator)
    logits = features @ weights + bias
    logits = logits + 0.35 * torch.randn(
        samples, config.OUTPUT_DIM, generator=generator
    )
    labels = logits.argmax(dim=1)
    return TensorDataset(features, labels)


def build_dataloaders(batch_size: int = config.BATCH_SIZE) -> tuple[DataLoader, DataLoader]:
    weights, bias = _teacher_parameters()
    train = _make_split(
        samples=config.TRAIN_SAMPLES,
        seed=config.SEED,
        weights=weights,
        bias=bias,
    )
    val = _make_split(
        samples=config.VAL_SAMPLES,
        seed=config.SEED + 1,
        weights=weights,
        bias=bias,
    )
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader
