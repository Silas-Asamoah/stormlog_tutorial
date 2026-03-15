from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import plotly.graph_objects as go


def load_events(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def timeline_series(events: list[dict[str, Any]]) -> dict[str, list[float]]:
    samples = [
        event
        for event in events
        if "timestamp_ns" in event and "allocator_allocated_bytes" in event
    ]
    if not samples:
        return {
            "time_s": [],
            "allocated_gb": [],
            "reserved_gb": [],
            "device_used_gb": [],
            "gap_mb": [],
        }
    start_ns = samples[0]["timestamp_ns"]
    return {
        "time_s": [
            (sample["timestamp_ns"] - start_ns) / 1_000_000_000 for sample in samples
        ],
        "allocated_gb": [
            sample["allocator_allocated_bytes"] / (1024**3) for sample in samples
        ],
        "reserved_gb": [
            sample["allocator_reserved_bytes"] / (1024**3) for sample in samples
        ],
        "device_used_gb": [
            sample["device_used_bytes"] / (1024**3) for sample in samples
        ],
        "gap_mb": [
            (sample["device_used_bytes"] - sample["allocator_reserved_bytes"]) / (1024**2)
            for sample in samples
        ],
    }


def plot_timeline_png(events_path: Path, output_path: Path, *, title: str) -> Path:
    events = load_events(events_path)
    series = timeline_series(events)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(series["time_s"], series["allocated_gb"], label="Allocated (GB)", color="tab:blue")
    ax.plot(series["time_s"], series["reserved_gb"], label="Reserved (GB)", color="tab:red")
    if max(series["gap_mb"], default=0) > 0:
        ax2 = ax.twinx()
        ax2.plot(series["time_s"], series["gap_mb"], label="Gap (MB)", color="tab:orange", alpha=0.7)
        ax2.set_ylabel("Gap (MB)")
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Memory (GB)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_timeline_html(events_path: Path, output_path: Path, *, title: str) -> Path:
    events = load_events(events_path)
    series = timeline_series(events)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=series["time_s"],
            y=series["allocated_gb"],
            mode="lines",
            name="Allocated (GB)",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=series["time_s"],
            y=series["reserved_gb"],
            mode="lines",
            name="Reserved (GB)",
        )
    )
    if max(series["gap_mb"], default=0) > 0:
        figure.add_trace(
            go.Scatter(
                x=series["time_s"],
                y=series["gap_mb"],
                mode="lines",
                name="Gap (MB)",
                yaxis="y2",
            )
        )
        figure.update_layout(
            yaxis2=dict(title="Gap (MB)", overlaying="y", side="right"),
        )
    figure.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="Memory (GB)",
        template="plotly_white",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(str(output_path))
    return output_path


def plot_comparison(
    events_by_name: dict[str, Path],
    output_path: Path,
    *,
    title: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(11, 6))
    colors = {
        "baseline": "tab:blue",
        "leaky": "tab:red",
        "fixed": "tab:green",
        "replay_gap": "tab:orange",
    }
    for name, path in events_by_name.items():
        series = timeline_series(load_events(path))
        ax.plot(
            series["time_s"],
            series["allocated_gb"],
            label=f"{name} allocated",
            color=colors.get(name, None),
        )
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Allocated memory (GB)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path
