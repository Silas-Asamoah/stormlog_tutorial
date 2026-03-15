from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from stormlog import MemoryTracker
from stormlog.tracker import TrackingEvent

import config
from artifact_helpers import write_json


def detect_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        index = torch.cuda.current_device()
        return torch.device(f"cuda:{index}")
    raise RuntimeError("This tutorial requires an MPS or CUDA-capable PyTorch runtime.")


def tracker_device_arg(device: torch.device) -> str | int:
    if device.type == "mps":
        return "mps"
    if device.type == "cuda":
        return device.index if device.index is not None else torch.cuda.current_device()
    raise RuntimeError(f"Unsupported tracking device: {device}")


class AlertRecorder:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def __call__(self, event: TrackingEvent) -> None:
        self.rows.append(
            {
                "timestamp": event.timestamp,
                "event_type": event.event_type,
                "memory_allocated": event.memory_allocated,
                "memory_reserved": event.memory_reserved,
                "memory_change": event.memory_change,
                "context": event.context,
            }
        )


def create_tracker(
    *,
    device: torch.device,
    enable_oom_flight_recorder: bool,
    oom_dump_dir: Path,
) -> MemoryTracker:
    tracker = MemoryTracker(
        device=tracker_device_arg(device),
        sampling_interval=config.TRACKING_INTERVAL_SECONDS,
        enable_alerts=True,
        enable_oom_flight_recorder=enable_oom_flight_recorder,
        oom_dump_dir=str(oom_dump_dir),
        oom_buffer_size=2048,
        oom_max_dumps=3,
        oom_max_total_mb=256,
        job_id="stormlog-tutorial",
    )
    tracker.set_threshold("memory_warning_percent", 70.0)
    tracker.set_threshold("memory_critical_percent", 85.0)
    return tracker


def export_tracker_artifacts(
    tracker: MemoryTracker,
    *,
    output_dir: Path,
    alert_recorder: AlertRecorder,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    events_json = output_dir / "events.json"
    events_csv = output_dir / "events.csv"
    tracker.export_events(str(events_json), format="json")
    tracker.export_events(str(events_csv), format="csv")
    write_json(output_dir / "timeline.json", tracker.get_memory_timeline(interval=0.10))
    write_json(output_dir / "stats.json", tracker.get_statistics())
    write_json(output_dir / "alerts.json", alert_recorder.rows)
    return {
        "events_json": events_json,
        "events_csv": events_csv,
        "timeline_json": output_dir / "timeline.json",
        "stats_json": output_dir / "stats.json",
        "alerts_json": output_dir / "alerts.json",
    }
