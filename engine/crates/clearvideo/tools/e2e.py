#!/usr/bin/env python3
"""End-to-end check of the engine on the golden takes, against the prototype's metrics.

    ~/.cache/clearvideo/venv/bin/python engine/crates/clearvideo/tools/e2e.py [--bin PATH] [--take X ...]

Per take: `clearvideo --enhance true offline` on the golden `.mjpeg` (source frame 5 on, fresh state; the synthetic
multi-face takes from their frame 0), then
- `golden.metrics` over the first 30 outputs with the golden face box of frame 29: face luma, p1 and clipped % from
  the 30th output, noise = mean of the 29 consecutive-frame `frame_noise` values. Compared with the golden
  `metrics30`: face luma +-3 DN, p1 +-3, clipped <= golden + 0.5 pp, noise <= 1.2x;
- every reference face: at frames where each face of the golden's tracker has been tracked for 30 frames (1 s), the
  output luma of each face core (the inner 60 % of the golden's box) against the golden's `mf_out_luma`, +-3 DN
  (an average over the faces would hide one that is not lifted). Only a face the manifest lists under `boundary`
  (placed where the NPU's boxes differ from ORT's) has its own limit, with the reason printed;
- the multi-face takes' manifest (`events.json`): per interval where it expects a number of faces, the engine's
  `faces` in state `tracked` after the interval's `settle_s`, with no face born, fading or leaving and no log-gain step
  above `LG_STEP` on a tracked face (no lift popping on or off); the primary switches: each expected one in its
  window, none in a no-switch span, and every one within `SWITCH_FRAMES` of the golden's.
Exit status 1 if a check fails.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "bench"))
import golden  # noqa: E402

N = 30
TAKES = ["20261206-143831", "20261206-145214", "empty-window", "dark-20261208-015240", *golden.MULTI]
FACE_DN = 3.0  # per-face output luma against the golden's
SETTLE = 30  # frames a face is tracked before its lift is compared (the gain EMA has converged)
CHECKPOINTS = 10  # per take
TRACKED_SHARE = 0.9  # of the frames in a steady interval that must show the expected number of tracked faces
LG_STEP = 0.03  # largest frame-to-frame change of a tracked face's log gain in a steady interval (the EMA's steps stay
# under 0.01 there; a lift switching on or off steps by 0.05 or more)
SWITCH_FRAMES = 6  # the engine's primary switch against the golden's (the NPU's boxes shift when the 2 s clock starts)


def checks(m, ref):
    """(name, engine, golden, limit text, pass) per threshold; face luma only where the golden has a face."""
    out = []
    if "face_luma" in ref:
        out.append(("face luma", m.get("face_luma"), ref["face_luma"], "+-3 DN",
                    m.get("face_luma") is not None and abs(m["face_luma"] - ref["face_luma"]) <= 3))
    p1, rp1 = m["p1_p50_p99"][0], ref["p1_p50_p99"][0]
    out.append(("p1", p1, rp1, "+-3", abs(p1 - rp1) <= 3))
    out.append(("clipped %", m["clipped_hi_pct"], ref["clipped_hi_pct"], "<= golden + 0.5",
                m["clipped_hi_pct"] <= ref["clipped_hi_pct"] + 0.5))
    out.append(("noise DN", m["temporal_noise_dn"], ref["temporal_noise_dn"], "<= 1.2x",
                m["temporal_noise_dn"] <= 1.2 * ref["temporal_noise_dn"]))
    return out


def frame_at(path, i):
    return np.fromfile(path, np.uint8, count=golden.H * golden.W * 3, offset=i * golden.H * golden.W * 3).reshape(
        golden.H, golden.W, 3)


def core_luma(frame, box):
    """Mean luma of the inner 60 % of `box` in an rgb24 frame (golden._core_mean on the u8 output)."""
    fx, fy, fw, fh = box
    core = frame[fy + fh // 5: fy + 4 * fh // 5, fx + fw // 5: fx + 4 * fw // 5]
    return float((core @ golden.LUMA).mean())


def checkpoints(g):
    """Frames with at least one face where every face of the golden's tracker is steady: tracked (state 1, ramp 1)
    for SETTLE frames, spread over the take."""
    present, ids, state = g.seq("mf_present"), g.seq("mf_id"), g.seq("mf_state")
    age = np.zeros(present.shape, int)
    for i in range(1, g.n):
        same = present[i] & present[i - 1] & (ids[i] == ids[i - 1])
        age[i] = np.where(same, age[i - 1] + 1, 0)
    steady = [i for i in range(g.n) if present[i].any() and all(
        age[i][s] >= SETTLE and state[i][s] == 1 for s in range(4) if present[i][s])]
    return steady[::max(1, len(steady) // CHECKPOINTS)][:CHECKPOINTS]


def faces_json(path):
    """The engine's per-frame `faces` (id, state, log_gain), `primary_switch` and `face` from the scalars file."""
    rows = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        rows.append((r.get("faces", []), r.get("primary_switch", False)))
    return rows


def scripted(ev, person, t):
    """(cx, cy, width) of a manifest person at time t, None while hidden."""
    for span in ev["people"][person]["spans"]:
        if span["t"][0] <= t < span["t"][1]:
            for (t0, *a), (t1, *b) in zip(span["path"], span["path"][1:]):
                if t0 <= t <= t1:
                    f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
                    return tuple(p + (q - p) * f for p, q in zip(a, b))
    return None


def boundary_face(ev, i, box):
    """(person, DN limit) when the golden face `box` at frame i is a manifest `boundary` person, else (None, FACE_DN)."""
    for person, rule in (ev or {}).get("boundary", {}).items():
        at = scripted(ev, person, i / ev["fps"])
        if at and abs(box[0] + box[2] / 2 - at[0]) < at[2] / 2 and abs(box[1] + box[3] / 2 - at[1]) < at[2] / 2:
            return person, rule["luma_dn"]
    return None, FACE_DN


def run_take(binary, take, tmp, rows, ok):
    g = golden.load(take)
    out = Path(tmp) / f"{take}.rgb"
    subprocess.run([str(binary), "--enhance", "true", "offline", "--input", str(g.root / g.meta["mjpeg"]),
                    "--output", str(out)], check=True)
    frames = np.fromfile(out, np.uint8, count=N * golden.H * golden.W * 3).reshape(N, golden.H, golden.W, 3)
    m, ref = golden.metrics(frames, g.face(N - 1)), g.meta["metrics30"]
    for name, v, r, limit, passed in checks(m, ref):
        rows.append((take, name, v, r, limit, passed))
        ok &= passed
    del frames
    # every reference face, at the steady frames
    worst, n_faces, edge = 0.0, 0, {}
    ev = g.meta.get("events")
    for i in checkpoints(g):
        frame = frame_at(out, i)
        faces, _ = g.faces(i)
        for f in faces:
            got = core_luma(frame, f["box"])
            d = got - f["out_luma"]
            who, limit = boundary_face(ev, i, f["box"])
            passed = abs(d) <= limit
            rows.append((take, f"frame {i} face {f['id']} (slot {f['slot']})" + (f" [{who}: boundary]" if who else ""),
                         round(got, 1), round(f["out_luma"], 1), f"+-{limit:g} DN", passed))
            ok &= passed
            if who:
                edge[who] = max(edge.get(who, 0.0), abs(d))
            else:
                worst = max(worst, abs(d))
            n_faces += 1
    if n_faces:
        rows.append((take, "faces compared", n_faces, "", f"worst {worst:.2f} DN", True))
    for who, d in edge.items():
        rows.append((take, f"boundary face {who}: worst", f"{d:.2f} DN", "", f"+-{ev['boundary'][who]['luma_dn']:g} DN", True))
        rows.append((take, f"  why: {ev['boundary'][who]['why']}", "", "", "", True))
    ok &= manifest(g, faces_json(out.with_suffix(".jsonl")), take, rows)
    out.unlink()
    out.with_suffix(".jsonl").unlink()
    return ok


def manifest(g, engine, take, rows):
    """The multi-face take's events.json against the engine's scalars (`faces`, `primary_switch`) and the golden."""
    ev = g.meta.get("events")
    if ev is None:
        return True
    ok = True
    fps = ev["fps"]
    steady = [iv for iv in ev["intervals"] if iv["expect_detected_count"] is not None and iv["frames"][1] - iv["frames"][0] >= 30]
    for iv in steady:
        a, b = iv["frames"]
        frames = range(a + round(iv["settle_s"] * fps), b)  # births take two detections; a fifth face waits for a slot
        hit = sum(sum(f["state"] == "tracked" for f in engine[i][0]) == iv["expect_detected_count"] for i in frames)
        passed = hit >= TRACKED_SHARE * len(frames)
        rows.append((take, f"frames {a}-{b}: tracked == {iv['expect_detected_count']}", f"{hit}/{len(frames)}", "",
                     f">= {TRACKED_SHARE:.0%}", passed))
        ok &= passed
        # no lift popping on or off: the same faces tracked throughout, none stepping its log gain
        ids = {tuple(sorted(f["id"] for f in engine[i][0] if f["state"] == "tracked")) for i in frames}
        step = max((abs(f["log_gain"] - p["log_gain"]) for i in list(frames)[1:] for f in engine[i][0]
                    for p in engine[i - 1][0] if p["id"] == f["id"] and f["state"] == p["state"] == "tracked"
                    and f["log_gain"] is not None and p["log_gain"] is not None), default=0.0)
        passed = len(ids) == 1 and step <= LG_STEP
        rows.append((take, f"frames {a}-{b}: faces steady, max log-gain step", f"{len(ids)} set, {step:.4f}", "",
                     f"1 set, <= {LG_STEP}", passed))
        ok &= passed
    for iv in ev["intervals"]:  # a face ORT drops under the 40 % rule: the NPU's wider box may keep it
        if iv["narrower_than_40pct"]:
            a, b = iv["frames"]
            n = sorted({sum(f["state"] == "tracked" for f in engine[i][0]) for i in range(a, b)})
            rows.append((take, f"frames {a}-{b}: {'+'.join(iv['narrower_than_40pct'])} under 40 % in ORT, tracked", str(n),
                         iv["expect_detected_count"], "excused: boundary", True))
    switches = [i for i, (_, sw) in enumerate(engine) if sw]
    for lo, hi, why in ev["expect"]["no_switch"]:
        bad = [i for i in switches if lo <= i / fps < hi]
        rows.append((take, f"no switch in {lo}-{hi} s ({why})", str(bad), 0, "none", not bad))
        ok &= not bad
    for e in ev["expect"]["switches"]:
        hit = [i for i in switches if e["t"][0] <= i / fps < e["t"][1]]
        rows.append((take, f"a switch in {e['t'][0]}-{e['t'][1]} s ({e['why']})", str(hit[:1] or "none"), "", "1", bool(hit)))
        ok &= bool(hit)
    rows.append((take, "primary switches (frames)", str(switches), "", f"{len(ev['expect']['switches'])} expected",
                 len(switches) == len(ev["expect"]["switches"])))
    ok &= len(switches) == len(ev["expect"]["switches"])
    gold = [int(i) for i in np.flatnonzero(g.seq("mf_switch"))]
    near = len(gold) == len(switches) and all(abs(x - y) <= SWITCH_FRAMES for x, y in zip(gold, switches))
    rows.append((take, "primary switches vs golden (frames)", str(switches), str(gold), f"+-{SWITCH_FRAMES} frames", near))
    return ok and near


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=Path, default=ROOT / "engine/target/release/clearvideo")
    ap.add_argument("--take", action="append", help="default: all four and the synthetic multi-face takes")
    a = ap.parse_args()
    ok = True
    rows = []
    with tempfile.TemporaryDirectory(prefix="cv-e2e-") as tmp:
        for take in a.take or TAKES:
            ok = run_take(a.bin, take, tmp, rows, ok)
    print(f"{'take':<16} {'check':<46} {'engine':>10} {'golden':>8}  {'limit':<16} result")
    for take, name, v, r, limit, passed in rows:
        print(f"{take:<16} {name:<46} {v if v is not None else 'n/a':>10} {r:>8}  {limit:<16} "
              f"{'pass' if passed else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
