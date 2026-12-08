#!/usr/bin/env bash
# One loop iteration: render the 80 held-out items through every combination, then judge with Whisper. 2026-12-04
# Usage: pipeline/run.sh NAME [--timing-model PATH] [--voice-ckpt PATH] [other chain.mjs args]
set -euo pipefail
cd "$(dirname "$0")"
name=$1; shift
R=runs/$name
VPY=$(cd ../voice/.venv-train/bin && pwd)/python; TPY=$(cd ../../.voice-venv/bin && pwd)/python
ckpt=$(sed -nE 's/.*--voice-ckpt[ =]([^ ]+).*/\1/p' <<<"$*"); ckpt=${ckpt:-$(realpath ../voice/work/student/f0s-v3-oct03/ckpt.pt)}
mkdir -p "$R"
echo "$*" > "$R/args.txt"
$TPY teacher_render.py --items items.jsonl --out cache/teacher-oct03 --workers 8 2>&1 | grep -v RuntimeWarning | tail -3
node ../score/chain.mjs --items items.jsonl --out-dir "$R/chain" "$@" > "$R/chain.log"
full=${SYSTEMS:-full}   # full: all four systems; voice: no big-voice render; chain: teacher reference + chain only
[[ $full == full ]] && $TPY teacher_render.py --items items.jsonl --out "$R/big-voice-chain-timing" --mode scores --scores "$R/chain" --workers 8 2>&1 | grep -v RuntimeWarning | tail -3
if [[ $full != chain ]]; then
mkdir -p "$R/small-voice-teacher-timing"
python3 - "$R/small-voice-teacher-timing" <<'PY'
import json,sys,shutil,pathlib
out=pathlib.Path(sys.argv[1]); m=[]
for l in open("items.jsonl"):
    it=json.loads(l); shutil.copy(f"cache/teacher-oct03/{it['id']}.score", out/f"{it['id']}.score")
    m.append({"id":it["id"],"score":it["id"]+".score","wav":it["id"]+".wav","timingMs":0})
(out/"manifest.json").write_text(json.dumps(m))
PY
$VPY ../score/chain_voice.py --ckpt "$ckpt" --dir "$R/small-voice-teacher-timing" > "$R/svt.log"
fi
$VPY stt.py --models "${STT_MODELS:-base.en,small.en}" --out "$R/report.json" \
  --system "big voice + teacher timing=cache/teacher-oct03" \
  --system "big voice + timing student=$R/big-voice-chain-timing" \
  --system "small voice + teacher timing=$R/small-voice-teacher-timing" \
  --system "CHAIN small+small=$R/chain" 2>&1 | grep -v RuntimeWarning
