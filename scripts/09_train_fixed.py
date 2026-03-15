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
    summary = run_training("fixed", output_dir=config.FIXED_DIR, device=detect_device())
    last_epoch = summary["epoch_metrics"][-1]
    print(
        "Fixed run complete:",
        f"val_accuracy={last_epoch['val_accuracy']:.3f}",
        f"cached_bytes={summary['retention']['cached_bytes']}",
    )


if __name__ == "__main__":
    main()
