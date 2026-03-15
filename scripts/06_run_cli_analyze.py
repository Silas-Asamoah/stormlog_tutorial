from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from artifact_helpers import build_gap_replay_artifacts, ensure_project_dirs, run_command
from plotting import plot_timeline_png


def main() -> None:
    ensure_project_dirs()
    build_gap_replay_artifacts(config.REPLAY_GAP_DIR)
    plot_timeline_png(
        config.REPLAY_GAP_DIR / "events.json",
        config.REPLAY_GAP_DIR / "timeline.png",
        title="Replay artifact: hidden-memory gap drift",
    )

    run_command(
        [
            "gpumemprof",
            "analyze",
            str(config.LEAKY_DIR / "events.json"),
            "--format",
            "json",
            "--output",
            str(config.LEAKY_DIR / "analysis.json"),
        ],
        cwd=ROOT,
        log_stem=config.LOGS_DIR / "analyze_leaky",
    )
    run_command(
        [
            "gpumemprof",
            "analyze",
            str(config.REPLAY_GAP_DIR / "events.json"),
            "--format",
            "json",
            "--output",
            str(config.REPLAY_GAP_DIR / "analysis.json"),
            "--visualization",
            "--plot-dir",
            str(config.REPLAY_GAP_DIR / "plots"),
        ],
        cwd=ROOT,
        log_stem=config.LOGS_DIR / "analyze_replay_gap",
    )
    run_command(
        [
            "gpumemprof",
            "analyze",
            str(config.REPLAY_GAP_DIR / "rank0.json"),
            "--format",
            "json",
            "--output",
            str(config.REPLAY_GAP_DIR / "rank0_analysis.json"),
        ],
        cwd=ROOT,
        log_stem=config.LOGS_DIR / "analyze_replay_rank0",
    )
    print("CLI analyze complete for leaky run and replay gap artifact.")


if __name__ == "__main__":
    main()
