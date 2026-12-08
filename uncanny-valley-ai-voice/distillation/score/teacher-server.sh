#!/usr/bin/env bash
# Linux teacher: start llama.cpp (Vulkan) with the Qwen3.6-35B-A3B GGUF, run collect.mjs with the given args, then stop it. 2026-12-02
# Run under Arbiter, e.g.: arbiter run gpu port-8742 --label 'Qwen teacher labels' --eta 30m -- bash teacher-server.sh --max-minutes 25 --concurrency 4
# Overrides: LLAMA_BIN, TEACHER_GGUF, TEACHER_PORT, TEACHER_SLOTS (llama.cpp parallel slots, default = --concurrency).
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f ../../.env.local ]]; then echo "../../.env.local exists and would override this teacher's settings; move it aside" >&2; exit 2; fi
bin=${LLAMA_BIN:-/home/cyrus/code/llama.cpp/build-vk/bin/llama-server}
gguf=${TEACHER_GGUF:-/home/cyrus/models/qwen36moe/gguf/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf}
port=${TEACHER_PORT:-8742}
slots=${TEACHER_SLOTS:-$(sed -nE 's/.*--concurrency[ =]([0-9]+).*/\1/p' <<<"$*")}
slots=${slots:-1}
export OPENAI_BASE_URL=http://127.0.0.1:$port/v1 OPENAI_MODEL=qwen3.6-35b-a3b-ud-q4_k_s OPENAI_REASONING_EFFORT= OPENAI_API_KEY=
log=data/teacher-server.log
mkdir -p data
# 4096 tokens of context per slot: the prompt is about 1k tokens and the longest reply about 2.5k.
"$bin" -m "$gguf" --alias "$OPENAI_MODEL" --host 127.0.0.1 --port "$port" -ngl 99 -fa on \
  -np "$slots" -c $((4096 * slots)) --reasoning off --no-webui >"$log" 2>&1 &
pid=$!
trap 'kill $pid 2>/dev/null; wait $pid 2>/dev/null || true' EXIT
for _ in $(seq 300); do
  curl -sf "http://127.0.0.1:$port/health" >/dev/null && break
  kill -0 $pid 2>/dev/null || { echo "server exited; see $log" >&2; tail -20 "$log" >&2; exit 1; }
  sleep 1
done
node collect.mjs "$@"
