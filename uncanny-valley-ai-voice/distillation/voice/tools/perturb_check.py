"""Show that edited scores move the rendered region: +80 ms vowel, longer pause, +Hz vowel (2026-12-01)."""
import json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import teacher as T
import metrics as M
H = T.H
WORK = Path(__file__).resolve().parents[1] / "work/pilot3"
tch = T.Teacher()


def edit_line(score, row, fn):
    lines = score.split("\n")
    seen = -1
    for i, line in enumerate(lines):
        if T.LINE.match(line.rstrip("\r")):
            seen += 1
            if seen == row:
                lines[i] = fn(line)
                return "\n".join(lines)
    raise IndexError(row)


def gated(r):
    return [i for i, (ph, l, rr) in enumerate(r["events"]) if ph and r["gate"][(l + rr) // 2] > .5]


def run(uid, label, row, fn, kind):
    text = (WORK / uid / "text.txt").read_text(encoding="utf-8")
    score = (WORK / uid / "input.score").read_text(encoding="utf-8")
    base = tch.render(text, score)
    new_score = edit_line(score, row, fn)
    pert = tch.render(text, new_score)
    (WORK / uid / f"{label}.score").write_text(new_score, encoding="utf-8")
    T.write_wav(WORK / uid / f"{label}.wav", pert["final"])
    ph, l, r = base["events"][row]
    res = {"utterance": uid, "edit": label, "row": row, "phone": ph or "pause",
           "length_delta_ms": round((len(pert["final"]) - len(base["final"])) / 24, 1),
           "gated_rows_base": gated(base), "gated_rows_edit": gated(pert)}
    if kind == "duration":
        d = len(pert["final"]) - len(base["final"])
        res["before_edit_dist"] = round(M.region_dist(base["final"], pert["final"], 0, l), 2)
        res["after_edit_dist_shifted_by_delta"] = round(M.logspec_dist(base["final"][r:], pert["final"][r + d:]), 2)
        res["after_edit_dist_unshifted_foil"] = round(M.logspec_dist(base["final"][r:], pert["final"][r:]), 2)
        res["edit_region_rms_base_vs_edit"] = [round(M.rms(base["final"][l:r]), 4), round(M.rms(pert["final"][l:r + d]), 4)]
    else:
        fb, fp = T.lead_f0(base["lead_pre"]), T.lead_f0(pert["lead_pre"])
        a, b = int(l / 240 + 1), int(r / 240 - 1)
        vb, vp = fb[a:b][fb[a:b] > 0], fp[a:b][fp[a:b] > 0]
        res["vowel_f0_median_base_hz"] = round(float(np.median(vb)), 1) if len(vb) else None
        res["vowel_f0_median_edit_hz"] = round(float(np.median(vp)), 1) if len(vp) else None
        rest = np.ones(len(fb), bool); rest[max(0, a - 3):b + 3] = False
        both = rest & (fb > 0) & (fp > 0)
        res["other_frames_f0_ratio_median"] = round(float(np.median(fp[both] / fb[both])), 3)
        res["before_edit_dist"] = round(M.region_dist(base["final"], pert["final"], 0, l), 2)
    print(json.dumps(res, ensure_ascii=False))
    return res


def row_of(uid, pred):
    score = (WORK / uid / "input.score").read_text(encoding="utf-8")
    return [i for i, e in enumerate(T.parse_score(score)) if pred(e)]


u1 = T.parse_score((WORK / "u1/input.score").read_text(encoding="utf-8"))
vow = [i for i, e in enumerate(u1) if e["phone"] in H.VOICED and e["phone"] not in {"m", "n", "l", "ɹ", "w", "j", "ŋ"}]
long_vowel = max(vow, key=lambda i: u1[i]["ms"])
pitched = [i for i in vow if "Hz" in (WORK / "u1/input.score").read_text(encoding="utf-8").split("\n")[i + 1]]
pitch_row = [i for i in pitched if i != long_vowel and u1[i]["ms"] >= 80][0]
out = [
    run("u1", "dur_plus80", long_vowel, lambda s: re.sub(r"(\d+)ms", lambda m: f"{int(m[1]) + 80}ms", s, 1), "duration"),
    run("u1", "pitch_plus_70hz", pitch_row, lambda s: re.sub(r"=(\d+)Hz", lambda m: f"={int(m[1]) + 70}Hz", s, 1), "pitch"),
    run("u1", "pitch_minus_40hz", pitch_row, lambda s: re.sub(r"=(\d+)Hz", lambda m: f"={int(m[1]) - 40}Hz", s, 1), "pitch"),
]
pause_row = row_of("u3", lambda e: e["phone"] == "" )[0]
out.append(run("u3", "pause_plus200", pause_row, lambda s: re.sub(r"(\d+)ms", lambda m: f"{int(m[1]) + 200}ms", s, 1), "duration"))
(WORK / "perturbations.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
