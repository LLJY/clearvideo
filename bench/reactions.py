#!/usr/bin/env python3
"""SPEC/oracle for cv-post's reaction layer (no recorded or committed imagery).

Each Reaction is (kind, anchor_px=[x,y] in 1920x1080 output pixels, age_s,
seed=u32). Ages outside [0,2.5) produce no sprites. Geometry below is fp32,
random fractions come from the specified integer hash. Caller order, then
particle order, is back-to-front. Geometry is CPU-side in both implementations;
64px tile binning is only an optimization and does not change the blend order.

Sprites carry centre, size, sRGB color, opacity, unit rotation and primitive ID.
IDs 0..3 bilinearly sample the CVRA premultiplied sRGB atlas (thumbs up/down,
balloon, heart). Pixel centres are +0.5. Rotate pixel-centre minus sprite-centre
by the inverse rotation; outside half-size contributes nothing. Map local to
atlas cell coordinates (local/size+.5)*128-.5; four texels clamped to that cell,
interpolate horizontally then vertically (explicit fp32, no hardware sampler).
4 is a bubble with coverage clip((1-length(local/halfsize))*min(halfsize),0,1).
5 is a rectangle with coverage clip(min(halfsize-abs(local)),0,1).
6 is a spark with coverage max(1-dot(local/halfsize,local/halfsize),0)^2.
Procedural alpha = coverage*opacity; premultiplied RGB = color*alpha.
For glyphs, multiply premultiplied RGBA by opacity. Over in sRGB:
    out = layer.rgb + base*(1-layer.a)
The base is the existing fused final output, already rounded to fp16 (including
the background). After all sprites, round once to fp16, then output/quantize/pack
exactly as before. Inactive selects the original shader, with no extra work.

`compare-server DIRECTORY` serves one JSON effect list per line, comparing
DIRECTORY/{base.f32,gpu.f32,gpu.rgb,gpu.yuyv}; replies with PSNR values.
The server replies `atlas ready` after validating the explicitly selected atlas.
Rust tests generate synthetic bases at run time, use this oracle and remove the
scratch files. No atlas or fixtures are written to the repository.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

W, H = 1920, 1080
F = np.float32
COLORS = np.array([[1, .23, .37], [1, .72, .12], [.24, .78, 1],
                   [.66, .35, 1], [.24, 1, .60], [1, .46, .84]], np.float32)
KINDS = ("thumbs_up", "thumbs_down", "fireworks", "rain", "balloons", "confetti", "hearts")


def random(seed, i, channel):
    x = (int(seed) ^ ((i * 0x9e3779b9) & 0xffffffff) ^ ((channel * 0x85ebca6b) & 0xffffffff))
    x ^= x >> 16
    x = x * 0x7feb352d & 0xffffffff
    x ^= x >> 15
    x = x * 0x846ca68b & 0xffffffff
    x ^= x >> 16
    return F(x & 65535) / F(65536)


def smooth(t):
    t = F(np.clip(t, 0, 1))
    return t * t * (F(3) - F(2) * t)


def sprites(effects):
    """Return the deterministic, ordered sprite list; mirrors reactions.rs, no GPU binning."""
    if len(effects) > 2:
        raise ValueError("at most two reactions")
    result = []

    def emit(xy, size, color, opacity, kind, direction=(1, 0)):
        if opacity > 0:
            result.append((np.array(xy, np.float32), np.array(size, np.float32),
                           np.array(color, np.float32), F(opacity), kind, np.array(direction, np.float32)))

    for r in effects:
        kind, seed = r["kind"], int(r["seed"])
        if kind not in KINDS:
            raise ValueError(kind)
        t = F(r["age_s"])
        ax, ay = np.array(r["anchor_px"], np.float32)
        if not np.isfinite(t) or not np.all(np.isfinite([ax, ay])) or max(abs(ax), abs(ay)) > 16384:
            raise ValueError("invalid reaction age/anchor")
        if not 0 <= t < F(2.5):
            continue
        fade = smooth(t / F(.18)) * smooth((F(2.5) - t) / F(.65))
        if kind in ("thumbs_up", "thumbs_down"):
            size = F(144) * (F(.65) + F(.35) * smooth(t / F(.35)))
            pos = np.array([ax, ay - F(42) - F(110) * t], np.float32)
            emit(pos + np.array([3, 7], np.float32), [size + F(10)] * 2, [.04, .06, .12], fade * F(.23), 4)
            emit(pos, [size] * 2, [.92, .96, 1], fade * F(.92), 4)
            emit(pos, [size * F(.82)] * 2, [1] * 3, fade, int(kind == "thumbs_down"))
        elif kind in ("balloons", "hearts"):
            for i in range(18):
                q = lambda c: random(seed, i, c)
                size = F(62) + F(58) * q(2)
                x = F(80) + F(1760) * q(0) + (q(3) - F(.5)) * F(70) * t
                y = F(1210) + F(220) * q(1) - (F(440) + F(130) * q(4)) * t
                emit([x, y], [size] * 2, [1] * 3, fade, 2 if kind == "balloons" else 3)
        elif kind in ("confetti", "rain"):
            for i in range(64):
                q = lambda c: random(seed, i, c)
                x = F(1920) * q(0) + (q(2) - F(.5)) * F(160) * t
                y = -F(180) - F(900) * q(1) + (F(580) + F(220) * q(3)) * t
                if kind == "rain":
                    emit([x, y], [2.5, F(28) + q(4) * F(18)], [.48, .72, 1], fade * F(.65), 5, [.98, .2])
                else:
                    a = (q(4) * F(2) - F(1)) * F(.9)
                    d = F(1) + a * a
                    emit([x, y], [9, 18], COLORS[(i + seed % 6) % 6], fade, 5,
                         [(F(1) - a * a) / d, F(2) * a / d])
        else:
            for i in range(64):
                q = lambda c: random(seed, i, c)
                burst = i // 16
                dt = t - F(burst) * F(.16)
                if dt < 0:
                    continue
                a = q(0) * F(2) - F(1)
                d = F(1) + a * a
                dx = (F(1) - a * a) / d * F(1 if i % 2 == 0 else -1)
                dy = F(2) * a / d
                travel = (F(150) + F(220) * q(1)) * dt / (F(1) + F(.7) * dt)
                cx = ax + (F(burst) - F(1.5)) * F(180)
                cy = min(ay, F(660)) - F(220) - F(burst % 2) * F(150)
                emit([cx + dx * travel, cy + dy * travel + F(65) * dt * dt], [7, 15], COLORS[burst % 6],
                     fade * smooth((F(2.1) - dt) / F(.8)), 6, [dy, -dx])
    return result


def read_atlas(path):
    data = Path(path).read_bytes()
    if len(data) != 28 + 80 + 512 * 128 * 4:
        raise ValueError("invalid atlas size")
    header = struct.unpack_from("<4s6I", data)
    if header[:6] != (b"CVRA", 1, 1, 512, 128, 4):
        raise ValueError("invalid atlas header")
    h = 2166136261
    for b in data[28:]:
        h = ((h ^ b) * 16777619) & 0xffffffff
    if h != header[6]:
        raise ValueError("atlas checksum mismatch")
    for i in range(4):
        if struct.unpack_from("<5I", data, 28 + i * 20) != (i, i * 128, 0, 128, 128):
            raise ValueError("invalid glyph table")
    rgba = np.frombuffer(data, np.uint8, offset=108).reshape(128, 512, 4)
    if np.any(rgba[..., :3] > rgba[..., 3:]):
        raise ValueError("atlas is not premultiplied")
    return rgba.astype(np.float32) / F(255)


def composite(base, effects, atlas):
    """Apply sprites to the finished fp16-rounded sRGB image, returning fp16-rounded fp32 RGB."""
    out = np.array(base, np.float32, copy=True)
    h, w = out.shape[:2]
    for xy, size, color, opacity, kind, direction in sprites(effects):
        radius = (abs(direction[0]) * size + abs(direction[1]) * size[::-1]) * F(.5) + F(1)
        lo = np.maximum(np.floor(xy - radius).astype(int), 0)
        hi = np.minimum(np.ceil(xy + radius).astype(int) + 1, [w, h])
        x0, y0 = lo
        x1, y1 = hi
        if x1 <= x0 or y1 <= y0:
            continue
        x = np.arange(x0, x1, dtype=np.float32)[None, :] + F(.5) - xy[0]
        y = np.arange(y0, y1, dtype=np.float32)[:, None] + F(.5) - xy[1]
        u = x * direction[0] + y * direction[1]
        v = -x * direction[1] + y * direction[0]
        inside = (abs(u) <= size[0] * F(.5)) & (abs(v) <= size[1] * F(.5))
        if kind < 4:
            sx = (u / size[0] + F(.5)) * F(128) - F(.5)
            sy = (v / size[1] + F(.5)) * F(128) - F(.5)
            ix, iy = np.floor(sx).astype(int), np.floor(sy).astype(int)
            fx, fy = (sx - ix.astype(np.float32))[..., None], (sy - iy.astype(np.float32))[..., None]
            tex = atlas[:, kind * 128:(kind + 1) * 128]
            a = tex[np.clip(iy, 0, 127), np.clip(ix, 0, 127)]
            b = tex[np.clip(iy, 0, 127), np.clip(ix + 1, 0, 127)]
            c = tex[np.clip(iy + 1, 0, 127), np.clip(ix, 0, 127)]
            d = tex[np.clip(iy + 1, 0, 127), np.clip(ix + 1, 0, 127)]
            top = a + fx * (b - a)
            bottom = c + fx * (d - c)
            layer = (top + fy * (bottom - top)) * opacity
        else:
            if kind == 4:
                qx, qy = u / (size[0] * F(.5)), v / (size[1] * F(.5))
                coverage = np.clip((F(1) - np.sqrt(qx * qx + qy * qy)) * min(size * F(.5)), 0, 1)
            elif kind == 6:
                qx, qy = u / (size[0] * F(.5)), v / (size[1] * F(.5))
                coverage = np.maximum(F(1) - (qx * qx + qy * qy), F(0))
                coverage *= coverage
            else:
                coverage = np.clip(np.minimum(size[0] * F(.5) - abs(u), size[1] * F(.5) - abs(v)), 0, 1)
            alpha = coverage[..., None] * opacity
            layer = np.concatenate([color * alpha, alpha], axis=-1)
        layer *= inside[..., None]
        patch = out[y0:y1, x0:x1]
        patch[:] = layer[..., :3] + patch * (F(1) - layer[..., 3:])
    return out.astype(np.float16).astype(np.float32)


def rgb8(rgb):
    return np.floor(np.clip(rgb, 0, 1) * F(255) + F(.5)).astype(np.uint8)


def yuyv(rgb):
    # pack.glsl: clip RGB, BT.601 limited range, average pair chroma before quantizing.
    c = np.clip(rgb, 0, 1)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    y = F(.299) * r + F(.587) * g + F(.114) * b
    mean = F(.5) * (c[:, 0::2] + c[:, 1::2])
    mr, mg, mb = mean[..., 0], mean[..., 1], mean[..., 2]
    u = -F(.168736) * mr - F(.331264) * mg + F(.5) * mb
    v = F(.5) * mr - F(.418688) * mg - F(.081312) * mb
    out = np.empty((rgb.shape[0], rgb.shape[1] // 2, 4), np.uint8)
    out[..., 0] = np.floor(F(16) + F(219) * y[:, 0::2] + F(.5)).astype(np.uint8)
    out[..., 2] = np.floor(F(16) + F(219) * y[:, 1::2] + F(.5)).astype(np.uint8)
    out[..., 1] = np.floor(F(128) + F(224) * u + F(.5)).astype(np.uint8)
    out[..., 3] = np.floor(F(128) + F(224) * v + F(.5)).astype(np.uint8)
    return out


def psnr(a, b, scale=1):
    error = (a.astype(np.float64) - b.astype(np.float64)) / scale
    mse = np.mean(error * error)
    return 999.0 if mse == 0 else float(-10 * np.log10(mse))


def compare_server(directory, atlas_path):
    root = Path(directory)
    atlas = read_atlas(atlas_path)
    print("atlas ready", flush=True)
    for line in sys.stdin:
        effects = json.loads(line)
        base = np.fromfile(root / "base.f32", np.float32).reshape(H, W, 3)
        expected = composite(base, effects, atlas)
        gpu = np.fromfile(root / "gpu.f32", np.float32).reshape(H, W, 3)
        packed_rgb = np.fromfile(root / "gpu.rgb", np.uint8).reshape(H, W, 3)
        packed_yuyv = np.fromfile(root / "gpu.yuyv", np.uint8).reshape(H, W // 2, 4)
        print(json.dumps({"image": psnr(gpu, expected), "rgb24": psnr(packed_rgb, rgb8(expected), 255),
                          "yuyv": psnr(packed_yuyv, yuyv(expected), 255)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["compare-server"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--atlas", type=Path, required=True, help="exact atlas selected by the GPU loader's C3 precedence")
    args = parser.parse_args()
    compare_server(args.directory, args.atlas)
