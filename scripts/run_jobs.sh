#!/usr/bin/env bash
# Runs every simulation of the paper. Raw outputs go to $VSI_RUNS (default: <repo>/runs).
# Usage: scripts/run_jobs.sh [number of parallel jobs, default 4]
# The main experiments run first, because the S2 "base" condition is checked against them.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
RUNS=${VSI_RUNS:-$ROOT/runs}
NPAR=${1:-4}
PY=${PYTHON:-python3}
mkdir -p "$RUNS/main" "$RUNS/supp"
# jobs_main.txt: <experiment label> <arguments of src/experiments.py>
while read -r _label args; do
  [ -n "$args" ] && printf '%s %q %s --out %q\n' "$PY" "$ROOT/src/experiments.py" "$args" "$RUNS/main"
done < "$ROOT/scripts/jobs_main.txt" | xargs -P "$NPAR" -I{} bash -c '{}'
# jobs_supp.txt: <output subfolder> <arguments of src/experiments_supp.py>
while read -r sub args; do
  [ -n "$args" ] && printf '%s %q %s --out %q\n' "$PY" "$ROOT/src/experiments_supp.py" "$args" "$RUNS/supp/$sub"
done < "$ROOT/scripts/jobs_supp.txt" | xargs -P "$NPAR" -I{} bash -c '{}'
