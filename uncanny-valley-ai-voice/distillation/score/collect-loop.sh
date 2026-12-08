#!/usr/bin/env bash
# Collect all eSpeak-phones teacher labels in Arbiter-scheduled GPU phases of about 25 minutes. 2026-12-02
# Each phase waits its turn for the GPU, starts the server, labels until its deadline, and releases.
# Stops when a phase adds no new labels (all done, or the server failed). Usage: bash collect-loop.sh [--concurrency 4]
set -uo pipefail
cd "$(dirname "$0")"
conc=${1:-4}; [[ $conc == --concurrency ]] && conc=${2:-4}
cache=data/qwen-labels-phones.jsonl
for phase in $(seq 1 40); do
  before=$(cat "$cache" 2>/dev/null | wc -l)
  (( before >= 708 )) && { echo "all 708 requests labelled"; break; }
  echo "phase $phase: $before labels so far ($(date +%H:%M))"
  arbiter run gpu --label "voice-score: Qwen teacher labels, phase $phase (llama.cpp Vulkan, yields between phases)" --eta 30m -- \
    bash teacher-server.sh --max-minutes 22 --concurrency "$conc"
  after=$(cat "$cache" 2>/dev/null | wc -l)
  echo "phase $phase done: +$((after - before)) labels, $after total"
  (( after == before )) && break
done
