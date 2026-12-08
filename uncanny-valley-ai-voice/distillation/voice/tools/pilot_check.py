"""Three-utterance pilot: teacher vs score adapter, then edited-score perturbations (2026-12-01)."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import teacher as T
import metrics as M
H = T.H

OUT = Path(__file__).resolve().parents[1] / "work/pilot3"
OUT.mkdir(parents=True, exist_ok=True)
TEXTS = {
    "u1": "The optional setting opens in a moment.",
    "u2": "Room 214 is on the third floor.",
    "u3": "Wait. Then say it again, slowly, to Mara Okafor.",
}
t0 = time.time()
tch = T.Teacher()
print(f"load {time.time()-t0:.1f}s")
report = {"fingerprint": T.fingerprint(), "utterances": {}}
for uid, text in TEXTS.items():
    d = OUT / uid
    d.mkdir(exist_ok=True)
    t = time.time(); ref_pcm, score = tch.teacher(text); t_teacher = time.time() - t
    t = time.time(); a = tch.render(text, score); t_adapt = time.time() - t
    b = tch.render(text, score)
    dur = len(ref_pcm) / H.RATE
    # octave copy must equal the teacher's own function on identical input
    ref_oct = H.add_selective_octave(a["lead_pre"], a["events_obj"])
    oct_gap = float(np.max(np.abs(ref_oct - a["final"])))
    row = {
        "text": text, "seconds": round(dur, 3), "unaligned_phones": len(a["unaligned"]),
        "teacher_s": round(t_teacher, 2), "adapter_s": round(t_adapt, 2),
        "dist_teacher_vs_adapter": round(M.logspec_dist(ref_pcm, a["final"]), 2),
        "dist_adapter_vs_adapter": round(M.logspec_dist(b["final"], a["final"]), 2),
        "octave_copy_max_abs_gap": oct_gap,
        "octave_gate_fraction": round(float((a["gate"] > 0).mean()), 3),
    }
    report["utterances"][uid] = row
    (d / "text.txt").write_text(text, encoding="utf-8")
    (d / "input.score").write_text(score, encoding="utf-8")
    T.write_wav(d / "teacher.wav", ref_pcm)
    T.write_wav(d / "adapter_final.wav", a["final"])
    T.write_wav(d / "adapter_lead.wav", a["lead"])
    T.write_wav(d / "adapter_octave.wav", a["octave"])
    T.write_wav(d / "carrier_retimed_piper.wav", a["carrier"])
    T.write_wav(d / "piper_raw.wav", a["piper_raw"], a["piper_rate"])
    print(uid, json.dumps(row))
(OUT / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
