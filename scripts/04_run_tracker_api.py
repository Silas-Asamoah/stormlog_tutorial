from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from artifact_helpers import ensure_project_dirs, write_json
from plotting import plot_timeline_html, plot_timeline_png
from tracking_helpers import AlertRecorder, create_tracker, detect_device, export_tracker_artifacts


def main() -> None:
    ensure_project_dirs()
    device = detect_device()
    tracker = create_tracker(
        device=device,
        enable_oom_flight_recorder=False,
        oom_dump_dir=config.TRACKER_API_DIR / "oom_dumps",
    )
    alert_recorder = AlertRecorder()
    tracker.add_alert_callback(alert_recorder)
    tracker.set_threshold("memory_warning_percent", 5.0)
    tracker.start_tracking()

    tensors = []
    try:
        for step in range(12):
            tensor = torch.randn(2048, 2048, device=device)
            tensors.append(tensor)
            if step % 3 == 0 and tensors:
                tensors.pop(0)
            time.sleep(0.04)
    finally:
        tracker.stop_tracking()

    artifacts = export_tracker_artifacts(
        tracker,
        output_dir=config.TRACKER_API_DIR,
        alert_recorder=alert_recorder,
    )
    plot_timeline_png(
        artifacts["events_json"],
        config.TRACKER_API_DIR / "timeline.png",
        title="Stormlog tracker API demo",
    )
    plot_timeline_html(
        artifacts["events_json"],
        config.TRACKER_API_DIR / "timeline.html",
        title="Stormlog tracker API demo",
    )
    write_json(
        config.TRACKER_API_DIR / "api_demo_summary.json",
        {
            "device": str(device),
            "alerts_recorded": len(alert_recorder.rows),
            "stats": tracker.get_statistics(),
        },
    )
    print("Tracker API demo complete:", f"alerts={len(alert_recorder.rows)}")


if __name__ == "__main__":
    main()
