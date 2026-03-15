#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

scripts=(
  "scripts/00_verify_env.py"
  "scripts/01_pytorch_native_debugging.py"
  "scripts/02_train_baseline.py"
  "scripts/03_train_with_leak.py"
  "scripts/04_run_tracker_api.py"
  "scripts/05_run_cli_track.py"
  "scripts/06_run_cli_analyze.py"
  "scripts/07_run_cli_diagnose.py"
  "scripts/08_trigger_real_oom.py"
  "scripts/09_train_fixed.py"
  "scripts/10_compare_runs.py"
)

for script in "${scripts[@]}"; do
  echo "==> $script"
  python3 "$script"
done
