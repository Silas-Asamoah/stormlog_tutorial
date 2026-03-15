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
            "diagnose",
            "--duration",
            "1.5",
            "--interval",
            "0.1",
            "--output",
            str(config.DIAGNOSE_DIR),
        ],
        cwd=ROOT,
        log_stem=config.LOGS_DIR / "diagnose_cli",
    )
    write_text(config.DIAGNOSE_DIR / "diagnose_stdout.txt", result.stdout)
    write_json(
        config.DIAGNOSE_DIR / "diagnose_summary.json",
        {
            "returncode": result.returncode,
            "note": (
                "On this MPS walkthrough, diagnose is used as a shareable environment "
                "snapshot. The in-process tracker remains the main path for the live leak."
            ),
        },
    )
    print("CLI diagnose complete.")


if __name__ == "__main__":
    main()
