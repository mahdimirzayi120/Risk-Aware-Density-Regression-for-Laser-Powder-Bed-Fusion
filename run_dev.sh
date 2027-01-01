#!/usr/bin/env bash
# Everything that uses development rows only (about 35 min on 2 cores).
set -e; cd "$(dirname "$0")"
export PYTHONPATH=src:experiments OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
for s in 01_prepare_data 02_phase2_baselines 03_phase3_dev 04_kshot_dev 05_draft_audit 06_composition 07_sensitivity 08_lock 10_summarise; do
  echo "== $s"; python3 experiments/$s.py; done
