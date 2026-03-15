from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from typing import Any, Sequence

from stormlog.telemetry import (
    SCHEMA_VERSION_V2,
    TelemetryEventV2,
    telemetry_event_to_dict,
)

import config


def ensure_project_dirs() -> None:
    for path in config.RUN_DIRS:
        path.mkdir(parents=True, exist_ok=True)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_text(path: Path, content: str) -> None:
    ensure_dir(path.parent)
    path.write_text(content, encoding="utf-8")


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def run_command(
    cmd: Sequence[str],
    *,
    cwd: Path | None = None,
    log_stem: Path | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if log_stem is not None:
        write_text(log_stem.with_suffix(".stdout.txt"), result.stdout)
        write_text(log_stem.with_suffix(".stderr.txt"), result.stderr)
        write_json(
            log_stem.with_suffix(".meta.json"),
            {
                "cmd": list(cmd),
                "cwd": str(cwd) if cwd else None,
                "returncode": result.returncode,
            },
        )
    if check and result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {' '.join(cmd)}\n{result.stderr}"
        )
    return result


def _gap_event(
    *,
    rank: int,
    index: int,
    allocator_allocated: int,
    allocator_reserved: int,
    device_used: int,
    context: str,
    job_id: str,
    host: str,
) -> dict[str, Any]:
    event = TelemetryEventV2(
        schema_version=SCHEMA_VERSION_V2,
        timestamp_ns=1_700_000_000_000_000_000 + index * 100_000_000,
        event_type="sample",
        collector="stormlog.cuda_tracker",
        sampling_interval_ms=100,
        pid=1234 + rank,
        host=host,
        job_id=job_id,
        rank=rank,
        local_rank=rank,
        world_size=3,
        device_id=0,
        allocator_allocated_bytes=allocator_allocated,
        allocator_reserved_bytes=allocator_reserved,
        allocator_active_bytes=None,
        allocator_inactive_bytes=None,
        allocator_change_bytes=0,
        device_used_bytes=device_used,
        device_free_bytes=(16 * 1024**3) - device_used,
        device_total_bytes=16 * 1024**3,
        context=context,
        metadata={"source": "tutorial-replay"},
    )
    return telemetry_event_to_dict(event)


def build_gap_replay_artifacts(output_dir: Path) -> dict[str, Any]:
    ensure_dir(output_dir)

    all_events: list[dict[str, Any]] = []
    per_rank: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    job_id = "stormlog-gap-replay"

    for index in range(config.GAP_REPLAY_SAMPLES):
        rank0_reserved = 850 * 1024**2 + index * 10 * 1024**2
        rank0_gap = 320 * 1024**2 + index * 10 * 1024**2
        if index in {18, 37, 55}:
            rank0_gap += 384 * 1024**2
        rank0 = _gap_event(
            rank=0,
            index=index,
            allocator_allocated=rank0_reserved - 96 * 1024**2,
            allocator_reserved=rank0_reserved,
            device_used=rank0_reserved + rank0_gap,
            context="persistent drift" if index < 50 else "persistent drift + spike",
            job_id=job_id,
            host="rank0-node",
        )
        rank1_reserved = 780 * 1024**2 + index * 2 * 1024**2
        rank1_gap = 96 * 1024**2
        rank1 = _gap_event(
            rank=1,
            index=index,
            allocator_allocated=rank1_reserved - 80 * 1024**2,
            allocator_reserved=rank1_reserved,
            device_used=rank1_reserved + rank1_gap,
            context="steady state",
            job_id=job_id,
            host="rank1-node",
        )
        rank2_reserved = 810 * 1024**2 + index * 5 * 1024**2
        rank2_gap = 160 * 1024**2 + index * 3 * 1024**2
        if index in {24, 48}:
            rank2_gap += 224 * 1024**2
        rank2 = _gap_event(
            rank=2,
            index=index,
            allocator_allocated=rank2_reserved - 88 * 1024**2,
            allocator_reserved=rank2_reserved,
            device_used=rank2_reserved + rank2_gap,
            context="mild drift",
            job_id=job_id,
            host="rank2-node",
        )

        for event in (rank0, rank1, rank2):
            all_events.append(event)
            per_rank[int(event["rank"])].append(event)

    write_json(output_dir / "events.json", all_events)
    write_csv(output_dir / "events.csv", all_events)
    for rank, events in per_rank.items():
        write_json(output_dir / f"rank{rank}.json", events)
        write_csv(output_dir / f"rank{rank}.csv", events)

    manifest = {
        "job_id": job_id,
        "samples_per_rank": config.GAP_REPLAY_SAMPLES,
        "world_size": 3,
        "description": (
            "Replay telemetry for demonstrating hidden-gap drift and spike detection "
            "on a gap-capable backend."
        ),
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest
