#!/usr/bin/env bash
# Recompute every table from the stored readouts in runs/. CPU only, needs numpy (matplotlib not required).
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
S=code/scripts; C=code/configs
pids=()
run() { "$@" > /dev/null & pids+=($!); }
run python3 $S/eval_frozen.py --frozen $C/frozen_8b.json --run-dir runs/test_8b_nf4 --out runs/test_8b_nf4/frozen_eval.md
run python3 $S/eval_frozen.py --frozen $C/frozen_2b.json --run-dir runs/test_2b --out runs/test_2b/frozen_eval.md
run python3 $S/posthoc_checks.py --out runs/posthoc_checks.md
run python3 $S/analyze_inputs.py --out runs/analysis/inputs.md
for p in "${pids[@]}"; do wait "$p"; done; pids=()
run python3 $S/analyze_report.py
run python3 $S/analyze_report.py --suffix _seed1
run python3 $S/compare_seeds.py
run python3 $S/analyze_gpu_extra.py
for p in "${pids[@]}"; do wait "$p"; done; pids=()
run python3 $S/analyze_frames.py --readouts runs/frames_8b/readouts.jsonl --dev-run runs/dev_8b_nf4 --out runs/frames_8b/report.md
run python3 $S/compare_vmap.py --run-dir runs/test_8b_nf4 --early runs/early/test_8b.jsonl --frozen $C/frozen_8b.json --out runs/early/vmap_test_8b.md
run python3 $S/compare_vmap.py --run-dir runs/test_2b --early runs/early/test_2b.jsonl --frozen $C/frozen_2b.json --out runs/early/vmap_test_2b.md
for p in "${pids[@]}"; do wait "$p"; done
echo "done: see runs/analysis/ and the .md files under runs/"
