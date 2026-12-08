#!/usr/bin/env bash
# Run train2.py in 28-minute Arbiter phases until the run reaches TOTAL steps. 2026-12-04
# Usage: voice2/train-loop.sh RUN TOTAL [train2.py args...]
set -euo pipefail
cd "$(dirname "$0")/../../voice"
run=$1; total=$2; shift 2
for phase in $(seq 1 20); do
  step=$(python3 -c "import json,sys;r=[json.loads(l) for l in open('$run/train.jsonl')] if __import__('os').path.exists('$run/train.jsonl') else [];print(max([x['step'] for x in r] or [0]))")
  [[ $step -ge $total ]] && { echo "done at step $step"; break; }
  echo "phase $phase from step $step"
  arbiter run --cpu ${CPUS:-16} --memory-mb 16000 --label "voice-score: voice training $run phase $phase (step $step of $total)" --eta 30m -- \
    .venv-train/bin/python ../pipeline/voice2/train2.py --run "$run" --total-steps "$total" --minutes 28 --threads ${CPUS:-16} "$@" 2>&1 \
    | grep -v RuntimeWarning | grep -E '"val_win"|init:|params|Error|Traceback' || true
done
