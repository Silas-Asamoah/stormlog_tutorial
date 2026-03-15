from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from artifact_helpers import ensure_project_dirs
from tracking_helpers import detect_device
from training import run_training


def main() -> None:
    ensure_project_dirs()
    summary = run_training("baseline", output_dir=config.BASELINE_DIR, device=detect_device())
    last_epoch = summary["epoch_metrics"][-1]
    print(
        "Baseline run complete:",
        f"val_accuracy={last_epoch['val_accuracy']:.3f}",
        f"peak_memory={summary['tracker_stats'].get('peak_memory', 0)}",
    )


if __name__ == "__main__":
    main()
