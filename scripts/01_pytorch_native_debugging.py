from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from artifact_helpers import ensure_project_dirs
from pytorch_native_debug import run_native_debug
from tracking_helpers import detect_device


def main() -> None:
    ensure_project_dirs()
    device = detect_device()
    summary = run_native_debug(config.NATIVE_DEBUG_DIR, device)
    print(
        "Native PyTorch debug complete:",
        f"steps={summary['steps']}",
        f"peak_allocated_bytes={summary['peak_allocated_bytes']}",
        f"cached_bytes={summary['retention']['cached_bytes']}",
    )


if __name__ == "__main__":
    main()
