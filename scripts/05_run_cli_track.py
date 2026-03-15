from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from artifact_helpers import ensure_project_dirs, run_command, write_json, write_text


def main() -> None:
    ensure_project_dirs()
    result = run_command(
        [
            "gpumemprof",
            "track",
            "--duration",
            "1.5",
            "--interval",
            "0.1",
            "--format",
            "json",
            "--output",
            str(config.CLI_TRACK_DIR / "cli_track_events.json"),
        ],
        cwd=ROOT,
        log_stem=config.LOGS_DIR / "cli_track",
        check=True,
    )
    write_json(
        config.CLI_TRACK_DIR / "cli_track_summary.json",
        {
            "returncode": result.returncode,
            "note": (
                "This captures the tracker CLI in its own process. On MPS, the richer "
                "training walkthrough uses the in-process Python API because allocator "
                "counters are process-local."
            ),
        },
    )
    write_text(config.CLI_TRACK_DIR / "cli_track_stdout.txt", result.stdout)
    print("CLI track demo complete.")


if __name__ == "__main__":
    main()
