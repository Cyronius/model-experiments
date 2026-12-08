"""Secondary intelligibility check: Whisper word error rate for teacher, raw Piper and student (2026-12-02).

Usage: python student/asr_check.py --ckpt work/student/<run>/ckpt.pt [--model base.en] [--threads 4]
Writes <run>/asr.json. The Whisper model is cached in work/whisper/.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import jiwer
import torch
import whisper
from whisper.normalizers import EnglishTextNormalizer

sys.path.insert(0, str(Path(__file__).parent))
import render as R  # noqa: E402

WORK = Path(__file__).resolve().parents[1] / "work"
SETS = {"val_win": WORK / "pilot/val", "listen": WORK / "pilot/listen", "val_lx": WORK / "linux/val"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="base.en")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    asr = whisper.load_model(args.model, device="cpu", download_root=str(WORK / "whisper"))
    norm = EnglishTextNormalizer()
    student = R.load(args.ckpt)
    hyp = lambda path: asr.transcribe(str(path), language="en", fp16=False, temperature=0)["text"]
    result, lines = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        for name, src in SETS.items():
            cache = {i["id"]: i for i in torch.load(WORK / f"cache/{name}.pt", weights_only=False)}
            refs, outs = [], {"teacher": [], "piper_raw": [], "student": [], "student_rule": [], "student_teacher_f0": []}
            for d in sorted(p for p in src.iterdir() if (p / "meta.json").exists()):
                text = (d / "text.txt").read_text(encoding="utf-8")
                score = (d / "input.score").read_text(encoding="utf-8")
                refs.append(norm(text))
                row = {"set": name, "id": d.name, "text": text}
                for system in outs:
                    if system == "piper_raw":
                        path = d / "piper_raw.wav"
                    elif system == "teacher":  # from the cache, so it follows the current octave level
                        path = Path(tmp) / f"{d.name}_teacher.wav"
                        R.write_wav(path, cache[d.name]["final"][:cache[d.name]["n_samples"]])
                    else:
                        if system == "student_rule" and name == "val_lx":
                            continue
                        torch.manual_seed(0)
                        if system == "student_teacher_f0":  # oracle: the teacher's own lead F0 and voicing
                            c = cache[d.name]
                            out = R.render(student, score, lf0=c["lf0"], voiced=c["voiced"])
                        else:
                            out = R.render(student, score, octave="rule" if system == "student_rule" else "learned")
                        path = Path(tmp) / f"{d.name}_{system}.wav"
                        R.write_wav(path, out["final"])
                    row[system] = hyp(path)
                    outs[system].append(norm(row[system]))
                lines.append(row)
            result[name] = {s: round(jiwer.wer(refs, h), 4) for s, h in outs.items() if h}
            result[name]["n"] = len(refs)
            print(name, json.dumps(result[name]), flush=True)
    Path(args.ckpt).parent.joinpath("asr.json").write_text(
        json.dumps({"model": args.model, "wer": result, "lines": lines}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
