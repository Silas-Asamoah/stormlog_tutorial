from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from artifact_helpers import load_json, write_json


def summarize_event_file(events_path: Path) -> dict[str, Any]:
    events = load_json(events_path)
    samples = [
        event
        for event in events
        if "timestamp_ns" in event and "allocator_allocated_bytes" in event
    ]
    if not samples:
        return {
            "samples": 0,
            "duration_s": 0.0,
            "peak_allocated_gb": 0.0,
            "peak_reserved_gb": 0.0,
            "peak_gap_mb": 0.0,
            "allocated_slope_mb_per_s": 0.0,
            "final_allocated_gb": 0.0,
            "final_reserved_gb": 0.0,
        }

    start_ns = samples[0]["timestamp_ns"]
    xs = np.array(
        [(sample["timestamp_ns"] - start_ns) / 1_000_000_000 for sample in samples],
        dtype=float,
    )
    allocated_mb = np.array(
        [sample["allocator_allocated_bytes"] / (1024**2) for sample in samples],
        dtype=float,
    )
    if len(xs) >= 2 and not math.isclose(xs[-1], xs[0]):
        slope_mb_per_s = float(np.polyfit(xs, allocated_mb, deg=1)[0])
    else:
        slope_mb_per_s = 0.0

    return {
        "samples": len(samples),
        "duration_s": float(xs[-1]) if len(xs) > 1 else 0.0,
        "peak_allocated_gb": max(
            sample["allocator_allocated_bytes"] for sample in samples
        )
        / (1024**3),
        "peak_reserved_gb": max(sample["allocator_reserved_bytes"] for sample in samples)
        / (1024**3),
        "peak_gap_mb": max(
            sample["device_used_bytes"] - sample["allocator_reserved_bytes"]
            for sample in samples
        )
        / (1024**2),
        "allocated_slope_mb_per_s": slope_mb_per_s,
        "final_allocated_gb": samples[-1]["allocator_allocated_bytes"] / (1024**3),
        "final_reserved_gb": samples[-1]["allocator_reserved_bytes"] / (1024**3),
    }


def build_comparison_summary(
    *,
    output_path: Path,
    runs: dict[str, Path],
) -> dict[str, Any]:
    summary = {name: summarize_event_file(path) for name, path in runs.items()}
    write_json(output_path, summary)
    return summary
