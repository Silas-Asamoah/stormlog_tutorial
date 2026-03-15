from __future__ import annotations

import importlib.metadata as importlib_metadata
import platform
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from artifact_helpers import ensure_project_dirs, write_json
from tracking_helpers import detect_device


def _stormlog_version() -> str:
    try:
        return importlib_metadata.version("stormlog")
    except importlib_metadata.PackageNotFoundError:
        return "not-installed"


def main() -> None:
    ensure_project_dirs()
    device: str | None = None
    device_error: str | None = None
    try:
        device = str(detect_device())
    except RuntimeError as exc:
        device_error = str(exc)

    summary = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "stormlog_version": _stormlog_version(),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "detected_device": device,
        "device_error": device_error,
    }
    write_json(config.ARTIFACTS_DIR / "environment_summary.json", summary)

    if device_error is not None:
        raise RuntimeError(device_error)

    print(
        "Environment verified:",
        f"device={device}",
        f"torch={summary['torch_version']}",
        f"stormlog={summary['stormlog_version']}",
    )


if __name__ == "__main__":
    main()
