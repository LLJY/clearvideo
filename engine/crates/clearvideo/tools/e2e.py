#!/usr/bin/env python3
"""End-to-end check of the engine on the golden takes, against the prototype's metrics.

    ~/.cache/clearvideo/venv/bin/python engine/crates/clearvideo/tools/e2e.py [--bin PATH] [--take X ...]

Per take: `clearvideo --enhance true offline` on the golden `.mjpeg` (source frame 5 on, fresh state), then
`golden.metrics` over the first 30 outputs with the golden face box of frame 29: face luma, p1 and clipped % from
the 30th output, noise = mean of the 29 consecutive-frame `frame_noise` values. Compared with the golden
`metrics30`: face luma +-3 DN, p1 +-3, clipped <= golden + 0.5 pp, noise <= 1.2x. Exit status 1 if a check fails.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "bench"))
import golden  # noqa: E402

N = 30
TAKES = ["20261206-143831", "20261206-145214", "empty-window", "dark-20261208-015240"]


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


def run_take(binary, take, tmp):
    g = golden.load(take)
    out = Path(tmp) / f"{take}.rgb"
    subprocess.run([str(binary), "--enhance", "true", "offline", "--input", str(g.root / g.meta["mjpeg"]),
                    "--output", str(out)], check=True)
    frames = np.fromfile(out, np.uint8, count=N * golden.H * golden.W * 3).reshape(N, golden.H, golden.W, 3)
    out.unlink()
    out.with_suffix(".jsonl").unlink()
    return golden.metrics(frames, g.face(N - 1)), g.meta["metrics30"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=Path, default=ROOT / "engine/target/release/clearvideo")
    ap.add_argument("--take", action="append", help="default: all four")
    a = ap.parse_args()
    ok = True
    rows = []
    with tempfile.TemporaryDirectory(prefix="cv-e2e-") as tmp:
        for take in a.take or TAKES:
            m, ref = run_take(a.bin, take, tmp)
            for name, v, r, limit, passed in checks(m, ref):
                rows.append((take, name, v, r, limit, passed))
                ok &= passed
    print(f"{'take':<16} {'check':<10} {'engine':>8} {'golden':>8}  {'limit':<16} result")
    for take, name, v, r, limit, passed in rows:
        print(f"{take:<16} {name:<10} {v if v is not None else 'n/a':>8} {r:>8}  {limit:<16} "
              f"{'pass' if passed else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
