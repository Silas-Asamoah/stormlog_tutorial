from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from artifact_helpers import ensure_project_dirs, write_json
from comparison import build_comparison_summary
from plotting import plot_comparison


def main() -> None:
    ensure_project_dirs()
    runs = {
        "baseline": config.BASELINE_DIR / "events.json",
        "leaky": config.LEAKY_DIR / "events.json",
        "fixed": config.FIXED_DIR / "events.json",
        "replay_gap": config.REPLAY_GAP_DIR / "events.json",
    }
    summary = build_comparison_summary(
        output_path=config.COMPARISONS_DIR / "comparison_summary.json",
        runs=runs,
    )
    plot_comparison(
        {key: value for key, value in runs.items() if key in {"baseline", "leaky", "fixed"}},
        config.COMPARISONS_DIR / "training_run_comparison.png",
        title="Stormlog tutorial: baseline vs leaky vs fixed",
    )
    plot_comparison(
        {"replay_gap": config.REPLAY_GAP_DIR / "events.json"},
        config.COMPARISONS_DIR / "gap_replay_comparison.png",
        title="Stormlog tutorial: replay gap artifact",
    )

    analysis_excerpt = {
        "leaky_stdout": (config.LOGS_DIR / "analyze_leaky.stdout.txt").read_text(
            encoding="utf-8"
        ),
        "replay_gap_stdout": (
            config.LOGS_DIR / "analyze_replay_gap.stdout.txt"
        ).read_text(encoding="utf-8"),
        "replay_rank0_stdout": (
            config.LOGS_DIR / "analyze_replay_rank0.stdout.txt"
        ).read_text(encoding="utf-8"),
    }
    write_json(config.COMPARISONS_DIR / "analysis_excerpt.json", analysis_excerpt)
    print(
        "Run comparison complete:",
        json.dumps(summary, indent=2)[:300],
    )


if __name__ == "__main__":
    main()
