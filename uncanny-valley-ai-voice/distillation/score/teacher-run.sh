#!/usr/bin/env bash
# Load the Qwen teacher, run collect.mjs with the given args, then unload it. 2026-12-01
set -euo pipefail
cd "$(dirname "$0")"
id=$(grep -E '^OPENAI_MODEL=' ../../.env.local | cut -d= -f2 | tr -d '\r')
lms load qwen3.6-35b-a3b --identifier "$id" --context-length 8192 --yes
trap 'lms unload "$id" || true' EXIT
node collect.mjs "$@"
