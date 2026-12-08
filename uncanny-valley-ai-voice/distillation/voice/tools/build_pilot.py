"""Build the pilot corpus: teacher score + stems per sentence, disjoint splits (2026-12-01)."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import teacher as T
import metrics as M
H = T.H
ROOT = Path(__file__).resolve().parents[1]
spec = json.loads((ROOT / "corpus/pilot.json").read_text(encoding="utf-8"))
OUT = ROOT / "work/pilot"
tch = T.Teacher()
fp = T.fingerprint()
(OUT).mkdir(parents=True, exist_ok=True)
(OUT / "fingerprint.json").write_text(json.dumps(fp, indent=1, ensure_ascii=False), encoding="utf-8")
index = []
for split in ("train", "val", "listen"):
    for n, text in enumerate(spec[split]):
        uid = f"{split}-{n:02d}"
        d = OUT / split / uid
        if (d / "meta.json").exists():
            index.append(json.loads((d / "meta.json").read_text(encoding="utf-8"))); continue
        d.mkdir(parents=True, exist_ok=True)
        t = time.time(); ref, score = tch.teacher(text); t_teacher = time.time() - t
        t = time.time(); a = tch.render(text, score); t_adapter = time.time() - t
        exact = float(np.max(np.abs(ref - a["final"])))
        f0 = T.lead_f0(a["lead_pre"])
        events = [{"phone": ph, "start": int(l), "end": int(r)} for ph, l, r in a["events"]]
        np.savez_compressed(d / "stems.npz", final=a["final"].astype(np.float32), lead=a["lead"].astype(np.float32),
                            octave=a["octave"].astype(np.float32), gate=a["gate"].astype(np.float16),
                            carrier=a["carrier"].astype(np.float32), f0_10ms=f0.astype(np.float32))
        (d / "input.score").write_text(score, encoding="utf-8")
        (d / "text.txt").write_text(text, encoding="utf-8")
        T.write_wav(d / "teacher.wav", a["final"])
        T.write_wav(d / "piper_raw.wav", a["piper_raw"], a["piper_rate"])
        meta = {"id": uid, "split": split, "text": text, "sample_rate": H.RATE, "seconds": round(len(ref) / H.RATE, 3),
                "teacher_seconds": round(t_teacher, 2), "adapter_seconds": round(t_adapter, 2),
                "adapter_vs_teacher_max_abs": exact, "unaligned_phones": len(a["unaligned"]),
                "gate_fraction": round(float((a["gate"] > 0).mean()), 4), "events": events}
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        index.append(meta)
        print(uid, meta["seconds"], "s  exact-gap", exact, "unaligned", meta["unaligned_phones"], flush=True)
(OUT / "index.json").write_text(json.dumps([{k: v for k, v in m.items() if k != "events"} for m in index],
                                           indent=1, ensure_ascii=False), encoding="utf-8")
print("done", len(index), "utterances,", round(sum(m["seconds"] for m in index), 1), "s audio")
