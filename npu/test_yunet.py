#!/usr/bin/env python3
"""Tests of IRON YuNet.

On the NPU, inside `. ~/.cache/clearvoice/npu/iron_env.sh`:

    python npu/test_yunet.py kernels [pattern ...]  each row kernel on one core vs the oracle, with its per-call time
    python npu/test_yunet.py net [--upto T] [-n N]  the pipeline (or the part tensor T depends on) on N frames,
                                                    bit-exact vs the numpy oracle
    python npu/test_yunet.py dump FILE.npz          the whole network on every stored frame (each take's tuned_flat
                                                    and slow_flat), raw output buffers saved for `check`
    python npu/test_yunet.py time                   dispatch time back to back and at a 10 Hz cadence, then a re-run
                                                    after 12 s idle (autosuspend) that must give the same output

In the oracle's venv (`~/.cache/clearvideo/venv/bin/python`, torch for speed):

    python npu/test_yunet.py check FILE.npz         every head value vs the oracle, then the YuNet rule vs ORT fp32
                                                    (oracle.parity_yunet) per take

Without a device: `python npu/test_yunet.py consts` checks the plan's constant-row ranges against the oracle.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
sys.path.insert(0, str(HERE / "kernels"))
import oracle as O  # noqa: E402
import pack  # noqa: E402
import yunet as Y  # noqa: E402
import yunet_ref as R  # noqa: E402

U8 = np.uint8
COLS = (5, 6, 7)
CONFIGS = (O.EVAL_CONFIG, "slow_flat")


# =============================================================================================
# One kernel on one core
# =============================================================================================
def run_kernel(name: str, kern, inp: np.ndarray, consts: list[np.ndarray], scratch: list[int], out_bytes: int, call,
               repeat: int = 1) -> tuple[np.ndarray, float]:
    """Dispatch a one-core design: `inp` arrives through a fifo, `consts` are L1 buffers with initial values,
    `scratch` L1 buffers; the core calls `call(kern, in_elem, out_elem, *buffers)` `repeat` times (the call makes
    its own `Y.view`s). Returns the output bytes and the fastest dispatch time (ms)."""
    import aie.iron as iron
    from aie.iron import Buffer, ObjectFifo, Program, Runtime, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import Tile
    import hw

    nin, nout = max(64, inp.size), max(64, out_bytes)

    @iron.jit
    def design():
        fi, fo = ObjectFifo(Y.ty(nin), name="fi", depth=1), ObjectFifo(Y.ty(nout), name="fo", depth=1)
        bufs = [Buffer(Y.ty(c.size), name=f"c{j}", initial_value=c.view(np.int8)) for j, c in enumerate(consts)]
        bufs += [Buffer(Y.ty(n), name=f"s{j}", initial_value=np.zeros(n, np.int8)) for j, n in enumerate(scratch)]

        def core(hi, ho, k, *bs):
            ei, eo = hi.acquire(1), ho.acquire(1)
            for _ in range_(repeat) if repeat > 1 else [0]:
                call(k, ei, eo, *bs)
            hi.release(1)
            ho.release(1)

        w = Worker(core, [fi.cons(), fo.prod(), kern, *bufs], tile=Tile(6, 2))
        rt = Runtime(lambda a, o, hi, ho: (hi.fill(a, wait=True), ho.drain(o, wait=True)),
                     [Y.ty(nin), Y.ty(nout), fi.prod(), fo.cons()])
        return Program(iron.get_current_device(), rt, workers=[w]).resolve_program()

    # IRON's own cache does not see the values a generator captures (shapes, shifts, rows): the build is keyed here
    design.compilable.use_cache = False
    key = hashlib.sha256(b"".join(c.tobytes() for c in consts) + repr((name, scratch, repeat, nin, nout)).encode()).hexdigest()[:16]
    xclbin, insts = hw.build_design(design, f"yk_{name}_{repeat}", 8, [HERE / "yunet.py"], key)
    d = hw.Dispatch(xclbin, insts, [nin, nout])
    buf = np.zeros(nin, U8)
    buf[: inp.size] = inp
    d.write(0, buf)
    d.run()
    out = d.read(1, U8, out_bytes)
    return out, d.time(40, 5)["min"]


def timed(name, kern, inp, consts, scratch, out_bytes, call, repeat=1025):
    """Output of one call, and the per-call time in us (slope between 1 and `repeat` calls in a dispatch)."""
    out, t1 = run_kernel(name, kern, inp, consts, scratch, out_bytes, call, 1)
    _, tr = run_kernel(name, kern, inp, consts, scratch, out_bytes, call, repeat)
    return out, (tr - t1) / (repeat - 1) * 1e3


def rows(x: np.ndarray) -> np.ndarray:
    """[C, R, W] -> R packed rows [C/8][W][8] back to back."""
    return np.concatenate([pack.pack_act(x[:, r:r + 1]).reshape(-1) for r in range(x.shape[1])]).view(U8)


def unrow(b: np.ndarray, c: int, w: int, dtype=U8) -> np.ndarray:
    return pack.unpack_act(b.view(dtype), c, 1, w)


V = Y.view


# =============================================================================================
# Kernel cases (real calibrated layers, random activations)
# =============================================================================================
def case_pw(lname: str, w: int, wv: int, seed: int):
    def run():
        q = O.load_qnet(Y.NET).by_name()[lname]
        rng = np.random.default_rng(seed)
        wq, bias, mult = Y.padded(q)
        oc, ic = len(bias), q.cin
        x = rng.integers(0, 256, (ic, 1, w)).astype(np.int64)
        x[:, :, wv:] = 0
        ref = O.requant(O.conv_acc_np(x, wq, 1, 0), bias, mult, q.shift, -128, 127)
        ref[:, :, wv:] = 0
        k = Y.kernel(f"pw{ic // 8}")
        out, us = timed(f"pw_{lname}_{w}", k, rows(x.astype(U8)), [Y.pack_layer(q)], [], oc * w,
                        lambda k, i, o, wt: k(V(i), V(wt), V(o), w, oc // 8, q.shift, wv, 0, 0, 0, 0))
        return ref.astype(np.int8), unrow(out, oc, w, np.int8), us, q.cout * q.cin * wv
    return f"pw {lname} W{w} valid {wv}", run


def case_dw(lname: str, w: int, wv: int, h: int, y: int, seed: int):
    def run():
        q = O.load_qnet(Y.NET).by_name()[lname]
        rng = np.random.default_rng(seed)
        wq, bias, mult = Y.padded(q)
        c = len(bias)
        x = rng.integers(-128, 128, (c, h, w)).astype(np.int64)
        x[:, :, wv:] = 0
        x[q.cout:] = 0
        ref = O.requant(O.conv_acc_np(x, wq, 1, 1, groups=c), bias, mult, q.shift, q.lo, q.hi)[:, y:y + 1]
        ref[:, :, wv:] = 0
        out_t = np.int16 if q.hi > 255 else U8
        ring = rng.integers(-128, 128, (3, c * w)).astype(np.int8)   # slots of the padding rows hold garbage
        for r in range(max(0, y - 1), min(h, y + 2)):
            ring[r % 3] = pack.pack_act(x[:, r:r + 1].astype(np.int8)).reshape(-1)
        nout = c * w * np.dtype(out_t).itemsize
        k = Y.kernel("dw16" if out_t == np.int16 else "dw")
        out, us = timed(f"dw_{lname}_{w}_{y}", k, ring.reshape(-1).view(U8), [Y.pack_layer(q)], [], nout,
                        lambda k, i, o, wt: k(V(i), V(wt), V(o), y, h, 3, w, c // 8, q.shift, wv, 0, 0))
        return ref.astype(out_t), unrow(out, c, w, out_t), us, q.cout * 9 * wv
    return f"dw {lname} W{w} valid {wv} row {y} of {h}", run


def case_conv0(y: int, ob0: int, nob: int, seed: int):
    def run():
        q = O.load_qnet(Y.NET).by_name()["Conv_0"]
        rng = np.random.default_rng(seed)
        img = np.zeros((1, 640, 640), np.int64)
        img[0, :360] = rng.integers(0, 256, (360, 640))
        # padding: one zero row above row 0, one zero column on each side
        if y > 0:
            acc = O.conv_acc_np(np.pad(img[:, 2 * y - 1:2 * y + 2], ((0, 0), (0, 0), (1, 1))), q.wq, 2, 0)
        else:
            acc = O.conv_acc_np(np.pad(img[:, 0:2], ((0, 0), (1, 0), (1, 1))), q.wq, 2, 0)
        ref = O.requant(acc, q.bias, q.mult, q.shift, 0, 255)[8 * ob0:8 * (ob0 + nob)]
        prev = img[0, 2 * y - 1] if y > 0 else np.zeros(640, np.int64)
        cur = img[0, 2 * y:2 * y + 2].reshape(-1)
        mode = (1 if y > 0 and 2 * y - 1 < 360 else 0) | (2 if 2 * y < 360 else 0)
        blob = Y.pack_layer(q)
        nout = nob * 8 * 320
        k = Y.kernel("conv0")
        out, us = timed(f"conv0_{y}_{ob0}_{nob}", k, cur.astype(U8), [blob, prev.astype(U8)], [1600], nout,
                        lambda k, i, o, wt, pv, sc: k(V(pv), V(i), V(wt), V(o), V(sc), q.shift, mode, ob0, nob),
                        repeat=257)
        return ref.astype(U8), unrow(out, nob * 8, 320), us, 16 * 9 * 320 * nob // 2
    return f"conv0 row {y} blocks {ob0}+{nob}", run


def case_pool(c: int, w: int, seed: int):
    def run():
        rng = np.random.default_rng(seed)
        wo, wvo = Y.ceil8(w // 2), w // 2
        x = rng.integers(0, 256, (c, 2, w)).astype(np.int64)
        ref = np.zeros((c, 1, wo), np.int64)
        ref[:, :, :wvo] = O.maxpool_q(x, 2, 2, 0)
        k = Y.kernel("pool")
        out, us = timed(f"pool_{c}_{w}", k, rows(x.astype(U8)), [], [], c * wo,
                        lambda k, i, o: k(V(i), V(i, c * w), V(o), w, c // 8, wvo))
        return ref.astype(U8), unrow(out, c, wo), us, c * w * 2
    return f"pool {c}ch W{w}", run


def case_addup(lname: str, seed: int):
    def run():
        q = O.load_qnet(Y.NET).by_name()[lname]
        rng = np.random.default_rng(seed)
        c, w = q.cout, q.wout
        wb = Y.ceil8(w // 2)
        a = rng.integers(0, 256, (c, 1, w)).astype(np.int64)
        b = np.zeros((c, 1, wb), np.int64)
        b[:, :, : w // 2] = rng.integers(0, 256, (c, 1, w // 2))
        up = O.upsample2(b[:, :, : w // 2])[:, :1]
        ref = O.requant(a, np.zeros(c, np.int64), np.full(c, q.mult[0]), q.shift, 0, 255, up, q.skip_mult)
        inp = np.concatenate([rows(a.astype(U8)), rows(b.astype(U8))])
        k = Y.kernel("addup")
        out, us = timed(f"addup_{lname}", k, inp, [], [], c * w,
                        lambda k, i, o: k(V(i), V(i, c * w), V(o), w, c // 8, q.shift, int(q.mult[0]), q.skip_mult))
        return ref.astype(U8), unrow(out, c, w), us, c * w
    return f"addup {lname}", run


def case_copy(n: int, seed: int):
    def run():
        x = np.random.default_rng(seed).integers(0, 256, n).astype(U8)
        out, us = timed(f"copy_{n}", Y.kernel("copy"), x, [], [], n, lambda k, i, o: k(V(i), V(o), n))
        return x, out, us, 0
    return f"copy {n} B", run


CASES = [
    case_pw("Conv_2", 320, 320, 1),
    case_pw("Conv_12", 160, 160, 2),
    case_pw("Conv_19", 80, 80, 3),
    case_pw("Conv_33", 24, 20, 4),
    case_pw("head8.pw", 80, 80, 5),
    case_dw("Conv_3", 320, 320, 5, 2, 11),
    case_dw("Conv_3", 320, 320, 5, 0, 12),
    case_dw("Conv_16", 160, 160, 4, 3, 13),
    case_dw("Conv_34", 24, 20, 4, 1, 14),
    case_dw("head8.dw", 80, 80, 4, 3, 15),
    case_dw("head32.dw", 24, 20, 4, 0, 16),
    case_conv0(0, 0, 2, 21),
    case_conv0(7, 1, 1, 22),
    case_conv0(180, 0, 1, 23),
    case_pool(16, 320, 31),
    case_pool(64, 40, 32),
    case_addup("Add_44", 41),
    case_addup("Add_50", 42),
    case_copy(320, 51),
]


def cmd_kernels(a) -> int:
    bad = 0
    for name, run in CASES:
        if a.pattern and not any(p in name for p in a.pattern):
            continue
        try:
            ref, got, us, macs = run()
        except Exception as e:  # report and go on
            print(f"ERROR {name}: {e!r}"[:800], flush=True)
            bad += 1
            continue
        n = int((ref != got).sum())
        print(f"{'ok  ' if n == 0 else 'FAIL'} {name}: {n}/{ref.size} differ; {us:.2f} us/call"
              f"{f', {macs / us / 1e3:.1f} GMAC/s' if macs and us > 0 else ''}", flush=True)
        bad += n != 0
    return 1 if bad else 0


# =============================================================================================
# The network
# =============================================================================================
def net_dispatch(upto: str | None):
    """Build (or reuse) the standalone YuNet design and load it: (plan, hw.Dispatch over [in, out])."""
    import aie.iron as iron
    from aie.iron import Program, Runtime
    import hw

    plan = Y.Plan(upto)

    @iron.jit
    def design():
        parts = Y.build(COLS, upto)
        rt = Runtime(lambda a, b, h: parts.sequence([a, b], h), [*parts.arg_types, parts.handles], name="yunet")
        return Program(iron.get_current_device(), rt, workers=parts.workers).resolve_program()

    design.compilable.use_cache = False
    name = "yn_net_" + (upto or "full").replace(".", "_").replace(":", "_").replace(",", "+")
    t0 = time.time()
    xclbin, insts = hw.build_design(design, name, 8, [HERE / "yunet.py", HERE / "design.py"], plan.key(COLS))
    print(f"design {name}: {time.time() - t0:.0f} s to build or load", flush=True)
    out_bytes = sum(s for _, _, s in Y.out_spans(plan))
    return plan, hw.Dispatch(xclbin, insts, [Y.IN_BYTES, out_bytes])


def frames():
    """(take, config, index, gray 360x640 u8) of every stored frame the YuNet rule is evaluated on."""
    for take in O.TAKES:
        for cfg in CONFIGS:
            if (O.CALIB / take / cfg / "gray_all.npz").exists():
                for i, g in enumerate(O.load_gray_all(take, cfg)):
                    yield take, cfg, i, g


def expected(plan: Y.Plan, acts: dict, t: str) -> np.ndarray:
    """Tensor t of the oracle's activations in the drained layout: rows of [C/8][W][8], W = the drained width. A
    split node ("<layer>:<h>") holds only its own channel blocks."""
    x = acts[t.split(":")[0]]
    if t not in Y.JOINS:
        n = plan.nodes[t]
        x = x[8 * n.b0: 8 * n.b1]
    cb, n0 = plan.blocks(t), plan.parts(t)[0]
    w = plan.elem(t) // (cb * 8 * n0.esize)
    buf = np.zeros((cb * 8, x.shape[1], w), np.int64)
    buf[: x.shape[0], :, : min(w, x.shape[2])] = x[:, :, :w]
    p = buf.reshape(cb, 8, x.shape[1], w).transpose(2, 0, 3, 1)
    return (p.astype(np.int16) if n0.esize == 2 else (p & 0xFF).astype(U8)).reshape(-1).view(U8)


def run_frame(d, g: np.ndarray) -> np.ndarray:
    d.write(0, O.stretch_u8(g))
    d.run()
    return d.read(1, U8)


def cmd_net(a) -> int:
    plan, d = net_dispatch(a.upto)
    qn = plan.qnet
    bad = 0
    for k, (take, cfg, i, g) in enumerate(frames()):
        if k >= a.n:
            break
        out = run_frame(d, g)
        x = np.zeros((1, 640, 640), np.int64)
        x[0, :360] = O.stretch_u8(g)
        acts = qn.forward(x)
        for t, off, size in Y.out_spans(plan):
            ref, got = expected(plan, acts, t), out[off:off + size]
            n = int((ref != got).sum())
            bad += n
            msg = ""
            if n:
                row = plan.elem(t)
                rows_bad = np.unique(np.nonzero(ref != got)[0] // row)
                msg = f"; rows {rows_bad[:12].tolist()}{'...' if len(rows_bad) > 12 else ''} of {size // row}"
            print(f"{take}/{cfg} frame {i} {t}: {n}/{size} bytes differ{msg}", flush=True)
    t = d.time(50, 5)
    print(f"dispatch ms: p50 {t['p50']:.3f} min {t['min']:.3f} max {t['max']:.3f}")
    return 1 if bad else 0


def cmd_dump(a) -> int:
    plan, d = net_dispatch(None)
    outs: dict[str, list[np.ndarray]] = {}
    t0 = time.time()
    for take, cfg, i, g in frames():
        outs.setdefault(f"{take}/{cfg}", []).append(run_frame(d, g))
    np.savez(a.file, **{k: np.stack(v) for k, v in outs.items()})
    print(f"{sum(len(v) for v in outs.values())} frames in {time.time() - t0:.1f} s -> {a.file}")
    return 0


def stats(ts: list[float]) -> str:
    ts = sorted(ts)
    return f"p50 {ts[len(ts) // 2]:.3f} p99 {ts[max(0, int(len(ts) * 0.99) - 1)]:.3f} max {ts[-1]:.3f} ms (n={len(ts)})"


def cmd_time(a) -> int:
    plan, d = net_dispatch(None)
    g = O.load_gray_all(O.TAKES[0], O.EVAL_CONFIG)[10]
    ref = run_frame(d, g)
    for _ in range(20):
        d.run()
    print("back to back:", stats([d.run() for _ in range(a.n)]), flush=True)
    ts = []
    t_next = time.perf_counter()
    for _ in range(a.cadence):
        t_next += 0.1
        ts.append(d.run())
        time.sleep(max(0.0, t_next - time.perf_counter()))
    print("10 Hz cadence:", stats(ts), flush=True)
    same = bool((d.read(1, U8) == ref).all())
    time.sleep(12)
    t_idle = d.run()
    after = d.read(1, U8)
    ok = bool((after == ref).all())
    print(f"after 12 s idle: {t_idle:.3f} ms, output {'identical' if ok else 'DIFFERENT'} "
          f"({int((after != ref).sum())} bytes differ); cadence outputs identical: {same}")
    return 0 if ok and same else 1


def cmd_check(a) -> int:
    """In the venv: every head value vs the oracle, then the YuNet rule per take."""
    z = np.load(a.file)
    qn = O.load_qnet(Y.NET)
    scales = R.scales_of(qn)
    table, bad, total = {}, 0, 0
    for key in z.files:
        take, cfg = key.split("/")
        grays = O.load_gray_all(take, cfg)
        for i, (g, out) in enumerate(zip(grays, z[key])):
            x = np.zeros((1, 640, 640), np.int64)
            x[0, :360] = O.stretch_u8(g)
            acts = qn.forward(x)
            got = R.heads_q(out)
            for s in R.STRIDES:
                ref = acts[f"head{s}.dw"]
                n = int((ref != got[s]).sum())
                bad += n
                total += ref.size
                if n:
                    print(f"{key} frame {i} stride {s}: {n}/{ref.size} head values differ", flush=True)
            table[hashlib.sha1(g.tobytes()).hexdigest()] = R.heads(out, scales)
        print(f"{key}: {len(grays)} frames compared", flush=True)
    print(f"bit-exact: {bad} of {total} head values differ")
    run = lambda g: table[hashlib.sha1(g.tobytes()).hexdigest()]  # noqa: E731
    fails = 0
    for take in O.TAKES:
        r = O.parity_yunet(run, "npu", take, CONFIGS)
        r.pop("rows")
        fails += r["fail"] + r["misses"] + r["false_positives"] + (r["max_score_diff_all"] > 0.05)
        print(f"YuNet rule {take}: strict/tie/fail {r['strict']}/{r['tie']}/{r['fail']}, misses {r['misses']}, "
              f"false positives {r['false_positives']}, frames {r['frames']} ({r['frames_with_face']} with a face), "
              f"max score diff (face) {r['max_score_diff_face']}, max score diff (all, limit 0.05) "
              f"{r['max_score_diff_all']}, min IoU {r['min_iou']}", flush=True)
    return 1 if bad or fails else 0


def cmd_consts(a) -> int:
    """Rows in each node's constant range equal its first one, and that row is the same for every image (the
    premise of the skip rule)."""
    plan, qn = Y.Plan(), O.load_qnet(Y.NET)
    bad, first = 0, {}
    for seed in range(a.n):
        x = np.zeros((1, 640, 640), np.int64)
        x[0, :360] = np.random.default_rng(seed).integers(0, 256, (360, 640))
        acts = qn.forward(x)
        for n in plan.order:
            lo, hi = plan.const[n.name]
            if lo >= hi:
                continue
            t = acts[n.q.name]
            if not (t[:, lo:hi] == t[:, lo:lo + 1]).all():
                print(f"seed {seed} {n.name}: rows {lo}..{hi - 1} are not constant")
                bad += 1
            if not (first.setdefault(n.name, t[:, lo]) == t[:, lo]).all():
                print(f"seed {seed} {n.name}: the constant row depends on the image")
                bad += 1
    print(f"constant ranges: {bad} problems over {a.n} images, {len(first)} nodes with constant rows")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("kernels")
    p.add_argument("pattern", nargs="*")
    p = sub.add_parser("net")
    p.add_argument("--upto")
    p.add_argument("-n", type=int, default=2)
    p = sub.add_parser("dump")
    p.add_argument("file", type=Path)
    p = sub.add_parser("time")
    p.add_argument("-n", type=int, default=200)
    p.add_argument("--cadence", type=int, default=100, help="dispatches at 10 Hz")
    p = sub.add_parser("check")
    p.add_argument("file", type=Path)
    p = sub.add_parser("consts")
    p.add_argument("-n", type=int, default=2)
    a = ap.parse_args()
    return {"kernels": cmd_kernels, "net": cmd_net, "dump": cmd_dump, "time": cmd_time, "check": cmd_check,
            "consts": cmd_consts}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
