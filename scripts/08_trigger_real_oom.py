from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from artifact_helpers import ensure_project_dirs, write_json, write_text
from oom_runner import run_oom_worker
from tracking_helpers import detect_device


def worker_main(output_dir: Path) -> None:
    summary = run_oom_worker(output_dir=output_dir, device=detect_device())
    print(summary["status"])


def parent_main() -> None:
    ensure_project_dirs()
    worker_dir = config.OOM_DIR / "worker"
    worker_dir.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker"],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        check=False,
    )
    write_text(config.OOM_DIR / "oom_worker.stdout.txt", result.stdout)
    write_text(config.OOM_DIR / "oom_worker.stderr.txt", result.stderr)
    summary_path = worker_dir / "oom_summary.json"
    summary = {
        "worker_returncode": result.returncode,
        "summary_path": str(summary_path),
    }
    if summary_path.exists():
        summary["worker_summary"] = summary_path.read_text(encoding="utf-8")
    write_json(config.OOM_DIR / "oom_parent_summary.json", summary)
    print("OOM subprocess complete:", f"returncode={result.returncode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.worker:
        worker_main(config.OOM_DIR / "worker")
    else:
        parent_main()
