from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

import config
from artifact_helpers import write_json
from tracking_helpers import AlertRecorder, create_tracker, export_tracker_artifacts


def _backend_memory(device: torch.device) -> dict[str, int]:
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
    raise RuntimeError(f"Unsupported device for OOM worker: {device}")


def _set_memory_fraction(device: torch.device) -> float | None:
    if device.type == "mps" and hasattr(torch.mps, "set_per_process_memory_fraction"):
        torch.mps.set_per_process_memory_fraction(config.OOM_MEMORY_FRACTION)
        return config.OOM_MEMORY_FRACTION
    if device.type == "cuda" and hasattr(torch.cuda, "set_per_process_memory_fraction"):
        index = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(config.OOM_MEMORY_FRACTION, index)
        return config.OOM_MEMORY_FRACTION
    return None


def run_oom_worker(*, output_dir: Path, device: torch.device) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    alert_recorder = AlertRecorder()
    tracker = create_tracker(
        device=device,
        enable_oom_flight_recorder=True,
        oom_dump_dir=output_dir / "oom_dumps",
    )
    tracker.add_alert_callback(alert_recorder)

    memory_fraction = _set_memory_fraction(device)
    allocations: list[torch.Tensor] = []
    progress: list[dict[str, Any]] = []
    status = "completed_without_oom"
    error_message: str | None = None

    tracker.start_tracking()
    try:
        with tracker.capture_oom(context="isolated-oom-worker"):
            for step in range(config.OOM_MAX_STEPS):
                chunk = torch.randn(
                    config.OOM_CHUNK_ROWS,
                    config.HIDDEN_DIM,
                    device=device,
                )
                allocations.append(chunk)
                memory = _backend_memory(device)
                progress.append(
                    {
                        "step": step,
                        "allocated_bytes": memory["allocated_bytes"],
                        "reserved_bytes": memory["reserved_bytes"],
                        "retained_chunks": len(allocations),
                    }
                )
                time.sleep(config.OOM_SLEEP_SECONDS)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            status = "oom"
            error_message = str(exc)
        else:
            raise
    finally:
        tracker.stop_tracking()

    artifact_paths = export_tracker_artifacts(
        tracker,
        output_dir=output_dir,
        alert_recorder=alert_recorder,
    )
    summary = {
        "status": status,
        "device": str(device),
        "memory_fraction": memory_fraction,
        "steps_completed": len(progress),
        "error_message": error_message,
        "last_oom_dump_path": tracker.last_oom_dump_path,
        "tracker_stats": tracker.get_statistics(),
        "events_path": str(artifact_paths["events_json"]),
    }
    write_json(output_dir / "allocation_progress.json", progress)
    write_json(output_dir / "oom_summary.json", summary)
    return summary
