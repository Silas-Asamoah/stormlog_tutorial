from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

import config
from artifact_helpers import write_csv, write_json
from data import build_dataloaders
from leak_patterns import DeviceTensorRetention
from model import build_model


def current_backend_memory(device: torch.device) -> dict[str, int]:
    if device.type == "mps":
        return {
            "allocated_bytes": int(torch.mps.current_allocated_memory()),
            "reserved_bytes": int(torch.mps.driver_allocated_memory()),
        }
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        return {
            "allocated_bytes": int(torch.cuda.memory_allocated(index)),
            "reserved_bytes": int(torch.cuda.memory_reserved(index)),
        }
    raise RuntimeError(f"Unsupported device for native debug: {device}")


def run_native_debug(output_dir: Path, device: torch.device) -> dict[str, Any]:
    train_loader, _ = build_dataloaders()
    model = build_model(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    criterion = torch.nn.CrossEntropyLoss()
    retention = DeviceTensorRetention()

    records: list[dict[str, Any]] = []
    start = time.perf_counter()

    for step, (features, labels) in enumerate(train_loader):
        if step >= config.NATIVE_DEBUG_STEPS:
            break

        features = features.to(device)
        labels = labels.to(device)
        before = current_backend_memory(device)

        optimizer.zero_grad(set_to_none=True)
        logits, hidden = model(features, return_hidden=True)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        retention.observe(hidden=hidden, logits=logits, loss=loss, step=step)

        after = current_backend_memory(device)
        record = {
            "step": step,
            "loss": float(loss.detach().cpu().item()),
            "allocated_before_bytes": before["allocated_bytes"],
            "reserved_before_bytes": before["reserved_bytes"],
            "allocated_after_bytes": after["allocated_bytes"],
            "reserved_after_bytes": after["reserved_bytes"],
            "cached_bytes": retention.cached_bytes(),
        }
        records.append(record)

        del features, labels, logits, hidden, loss

    elapsed = time.perf_counter() - start
    summary = {
        "device": str(device),
        "steps": len(records),
        "elapsed_seconds": elapsed,
        "peak_allocated_bytes": max(
            (row["allocated_after_bytes"] for row in records), default=0
        ),
        "peak_reserved_bytes": max(
            (row["reserved_after_bytes"] for row in records), default=0
        ),
        "final_allocated_bytes": records[-1]["allocated_after_bytes"] if records else 0,
        "final_reserved_bytes": records[-1]["reserved_after_bytes"] if records else 0,
        "retention": retention.finalize(),
    }

    write_json(output_dir / "native_debug_summary.json", summary)
    write_json(output_dir / "native_debug_records.json", records)
    write_csv(output_dir / "native_debug_records.csv", records)
    return summary
