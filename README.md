# Stormlog Tutorial

This repository is the code companion to the first Stormlog walkthrough on Apple Silicon. It reproduces a simple PyTorch/MPS training job, introduces a deliberate retention bug, captures Stormlog artifacts, triggers an isolated OOM, and compares the fixed run back to the baseline.

The public repo is intentionally code-first. The blog source and publishing assets are not part of this repository.

## Setup

```bash
conda env create -f environment.yml
conda activate stormlog-tutorial-mps
```

If you prefer a manual setup:

```bash
conda create -n stormlog-tutorial-mps python=3.11 numpy matplotlib -y
conda activate stormlog-tutorial-mps
python -m pip install --upgrade pip
python -m pip install "stormlog[viz,tui]" "torch>=2.2"
```

## Quickstart

Run the tutorial in order:

```bash
python3 scripts/00_verify_env.py
python3 scripts/01_pytorch_native_debugging.py
python3 scripts/02_train_baseline.py
python3 scripts/03_train_with_leak.py
python3 scripts/04_run_tracker_api.py
python3 scripts/05_run_cli_track.py
python3 scripts/06_run_cli_analyze.py
python3 scripts/07_run_cli_diagnose.py
python3 scripts/08_trigger_real_oom.py
python3 scripts/09_train_fixed.py
python3 scripts/10_compare_runs.py
```

Or run the full sequence:

```bash
bash run_all.sh
```

## What This Repo Covers

1. Inspect native PyTorch memory counters before bringing in Stormlog.
2. Run a clean tracked baseline.
3. Introduce a realistic leak by retaining device tensors across steps.
4. Export tracker artifacts for post-hoc analysis.
5. Demonstrate CLI analysis and diagnostics.
6. Trigger a real subprocess-isolated OOM.
7. Replace the leak with bounded scalar summaries and compare the results.

## Repository Layout

- `config.py`: shared constants and output paths.
- `pytorch_native_debug.py`: plain PyTorch memory counter walkthrough.
- `training.py`: baseline, leaky, and fixed tracked runs.
- `leak_patterns.py`: the leak and the bounded fix.
- `tracking_helpers.py`: `MemoryTracker` setup and artifact export helpers.
- `oom_runner.py`: isolated OOM worker used by the walkthrough.
- `plotting.py`: timeline and comparison rendering.
- `scripts/`: runnable entrypoints for each tutorial step.

## Output Artifacts

Each script writes generated data under `artifacts/` and CLI logs under `logs/`. Those directories are ignored in git so readers can regenerate them locally.

## Notes

- The tutorial is validated on Apple Silicon with MPS and also supports CUDA where available.
- On live MPS runs, allocator and device counters stay closely coupled, so the hidden-gap classifier is demonstrated with the saved replay artifact in `artifacts/replay_gap/`.
- The TUI itself ships with `stormlog`; this repo focuses on generating the artifacts that the TUI can reload.
