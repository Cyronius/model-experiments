"""Whisper judge for the pipeline loop (2026-12-04). Run with distillation/voice/.venv-train.
Usage: stt.py --items items.jsonl --system NAME=DIR [...] --out report.json [--models base.en,small.en]
Transcripts are cached by WAV hash in cache/transcripts.json."""
import argparse, hashlib, json, warnings
from collections import Counter
from pathlib import Path
warnings.filterwarnings("ignore")
import jiwer, whisper
from whisper.normalizers import EnglishTextNormalizer

HERE = Path(__file__).resolve().parent
WHISPER = HERE.parent / "voice/work/whisper"
norm = EnglishTextNormalizer()

ap = argparse.ArgumentParser()
ap.add_argument("--items", type=Path, default=HERE / "items.jsonl")
ap.add_argument("--system", action="append", required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--models", default="base.en,small.en")
a = ap.parse_args()
items = [json.loads(l) for l in a.items.read_text().splitlines() if l]
cache_path = HERE / "cache/transcripts.json"
cache_path.parent.mkdir(exist_ok=True)
cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
systems = dict(s.split("=", 1) for s in a.system)
report = {"systems": {}, "items": {}}
for model_name in a.models.split(","):
    asr = None
    for sys_name, d in systems.items():
        refs, hyps, per = [], [], []
        for it in items:
            wav = Path(d) / f'{it["id"]}.wav'
            if not wav.exists():
                continue
            key = model_name + ":" + hashlib.sha256(wav.read_bytes()).hexdigest()
            if key not in cache:
                asr = asr or whisper.load_model(model_name, device="cpu", download_root=str(WHISPER))
                cache[key] = asr.transcribe(str(wav), language="en", temperature=0, fp16=False,
                                            condition_on_previous_text=False)["text"].strip()
            r, h = norm(it["text"]), norm(cache[key])
            refs.append(r); hyps.append(h)
            w = jiwer.wer(r, h) if h else 1.0
            per.append({"id": it["id"], "class": it["directionClass"], "wer": round(w, 3), "hyp": cache[key]})
        cache_path.write_text(json.dumps(cache, indent=0))
        if not refs:
            continue
        out = jiwer.process_words(refs, [h or "<empty>" for h in hyps])
        errs = Counter()
        for chunks, ref_w, hyp_w in zip(out.alignments, out.references, out.hypotheses):
            for c in chunks:
                if c.type == "substitute":
                    for k in range(c.ref_end_idx - c.ref_start_idx):
                        hw = hyp_w[c.hyp_start_idx + k] if c.hyp_start_idx + k < c.hyp_end_idx else "-"
                        errs[f"{ref_w[c.ref_start_idx + k]}→{hw}"] += 1
                elif c.type == "delete":
                    for k in range(c.ref_start_idx, c.ref_end_idx): errs[f"{ref_w[k]}→∅"] += 1
                elif c.type == "insert":
                    for k in range(c.hyp_start_idx, c.hyp_end_idx): errs[f"∅→{hyp_w[k]}"] += 1
        by_class = {}
        for p in per: by_class.setdefault(p["class"], []).append(p["wer"])
        s = report["systems"].setdefault(sys_name, {})
        # Whisper sometimes loops on one clip ("put the sheep as they" x43); cap each sentence's errors at its length.
        capped = sum(min(len(r.split()), round(p["wer"] * len(r.split()))) for r, p in zip(refs, per)) / sum(len(r.split()) for r in refs)
        s[model_name] = {"n": len(refs), "wer": round(out.wer, 4), "werCapped": round(capped, 4),
                         "byClass": {k: round(sum(v) / len(v), 3) for k, v in by_class.items()},
                         "sentencesWithError": sum(p["wer"] > 0 for p in per),
                         "topErrors": errs.most_common(25)}
        for p in per: report["items"].setdefault(p["id"], {}).setdefault(sys_name, {})[model_name] = {"wer": p["wer"], "hyp": p["hyp"]}
a.out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
print(f'{"system (WER, per-sentence capped)":34s}' + "".join(f"{m:>12s}" for m in a.models.split(",")))
for sys_name, s in report["systems"].items():
    print(f"{sys_name:34s}" + "".join(f'{s[m]["werCapped"]:>11.1%} ' if m in s else " " * 12 for m in a.models.split(",")))
