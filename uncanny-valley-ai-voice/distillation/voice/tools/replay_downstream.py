"""Replay the deterministic part of the teacher (everything after Piper) from a stored carrier (2026-12-02).

Piper's ONNX noise differs between Windows and Linux, but the stages after it (Node robot renderer,
robot shaping, timbre morph, global pitch ratio, Rubber Band, octave layer) take no random input.
If replaying them from the stored Windows carrier gives the stored Windows audio, post-carrier
teacher variants (for example a pitch-following carrier shift) can be built here on the Windows labels.

Usage: python tools/replay_downstream.py [utterance ids]   (default: every pilot line)
"""
import json
import sys
import time
import wave
from io import BytesIO
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import teacher as T  # noqa: E402
import metrics as M  # noqa: E402

H = T.H
PILOT = Path(__file__).resolve().parents[1] / "work/pilot"


def downstream(text, score, carrier, tch):
    """Same steps as Teacher.render after the carrier is built."""
    evs = [H.Event(e["phone"], e["ms"]) for e in T.parse_score(score)]
    vowels = set(tch.measure(text)["vowels"])
    length = sum(e.ms for e in evs) * 24
    active = np.zeros(length, bool)
    for event, left, right in H.timeline(evs):
        if event.phone:
            active[left:right] = True
    with wave.open(BytesIO(H.node("render", score.encode()))) as w:
        robot = np.frombuffer(w.readframes(length), "<i2").astype(float) / 32768
    shaped = H.shape_robot(robot, evs)
    morph = H.timbre_morph(carrier, shaped, active)
    ratio = H.pitch_ratio(morph, evs, vowels)
    lead = H.shift_pitch(morph, ratio)
    lead[~active] = 0
    H.soften_mask_edges(lead, active, 72)
    final, octave, gate, scale = T.octave_with_gate(lead, evs)
    return {"final": final, "lead": lead * scale, "octave": octave, "gate": gate, "ratio": ratio}


class _MeasureOnly:
    """Node-only stand-in for Teacher (no Piper session needed)."""
    measure = T.Teacher.measure

    def __init__(self):
        self.measure_cache = {}


def main():
    ids = sys.argv[1:] or [m["id"] for m in json.loads((PILOT / "index.json").read_text(encoding="utf-8"))]
    tch = _MeasureOnly()
    rows = []
    for uid in ids:
        d = next(PILOT.glob(f"*/{uid}"))
        stems = np.load(d / "stems.npz")
        t = time.time()
        out = downstream((d / "text.txt").read_text(encoding="utf-8"), (d / "input.score").read_text(encoding="utf-8"),
                         stems["carrier"].astype(float), tch)
        seconds = time.time() - t
        ref_gate = stems["gate"].astype(float) > 0
        row = {"id": uid, "max_abs_final": float(np.max(np.abs(out["final"] - stems["final"]))),
               "logspec_final": round(M.logspec_dist(out["final"], stems["final"].astype(float)), 3),
               "max_abs_lead": float(np.max(np.abs(out["lead"] - stems["lead"]))),
               "gate_mismatch_samples": int(np.sum((out["gate"] > 0) != ref_gate)),
               "seconds": round(seconds, 2), "audio_seconds": round(len(out["final"]) / H.RATE, 3)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    worst = max(r["max_abs_final"] for r in rows)
    print(f"lines {len(rows)}  worst max_abs_final {worst:.2e}  worst logspec "
          f"{max(r['logspec_final'] for r in rows):.3f}  gate mismatches {sum(r['gate_mismatch_samples'] for r in rows)}"
          f"  downstream s per audio s {sum(r['seconds'] for r in rows) / sum(r['audio_seconds'] for r in rows):.2f}")


if __name__ == "__main__":
    main()
