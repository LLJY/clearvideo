#!/usr/bin/env python3
"""SPEC/oracle for cv-post's reaction layer (no recorded or committed imagery).

Each Reaction is (kind, anchor_px=[x,y] in 1920x1080 output pixels, age_s,
seed=u32). Ages outside [0,2.5) produce no sprites. Geometry below is fp32,
random fractions come from the specified integer hash. Caller order, then
particle order, is back-to-front. Geometry is CPU-side in both implementations;
64px tile binning is only an optimization and does not change the blend order.

Sprites carry centre, size, sRGB color, opacity, unit rotation and primitive ID.
IDs 0, 1, 3 bilinearly sample the CVRA premultiplied sRGB atlas (thumbs up/down,
heart). Pixel centres are +0.5. Rotate pixel-centre minus sprite-centre
by the inverse rotation; outside half-size contributes nothing. Map local to
atlas cell coordinates (local/size+.5)*128-.5; four texels clamped to that cell,
interpolate horizontally then vertically (explicit fp32, no hardware sampler).
Thumb glyphs supply a white silhouette. ID 2 shades a tapered balloon in camera space.
4 glass bubble, 5 rectangle, 6 glow, 7 cloud lobe, 8 vignette, 9 firework trail.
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
KINDS = ("thumbs_up", "thumbs_down", "fireworks", "rain", "balloons", "confetti", "hearts", "lasers")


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
        pop = smooth(t/.32) * (1 + .09 * (1-smooth((t-.32)/.18)))
        def rotation(a):
            return [np.cos(a), np.sin(a)]
        def q(c):
            return random(seed, i, c)
        if kind in ('thumbs_up', 'thumbs_down'):
            side = -1 if ax < 960 else 1
            x = np.clip(ax + side*188, 150, 1770)
            y = np.clip(ay - 245, 164, 750) - 28*t
            for offset, size, delay in [(132,31,0), (99,60,.07)]:
                emit([x-side*offset, y+offset], [size]*2, [1]*3, fade*smooth((t-delay)/.13), 4)
            size = 252*pop
            emit([x,y], [size]*2, [1]*3, fade, 4)
            emit([x,y], [size*.55]*2, [1]*3, fade, int(kind == 'thumbs_down'))
        elif kind == 'hearts':
            for i in range(24):
                dt = t - F(i)*F(.055)
                if dt <= 0:
                    continue
                spread = 2*q(0)-1
                size = (48+131*q(1))*smooth(dt/.23)
                x = ax + spread*(68+355*dt) + 30*np.sin(dt*4+q(2)*6)
                y = ay - (270+225*q(3))*dt
                emit([x,y], [size]*2, [1]*3, fade*smooth((1.65-dt)/.48), 3, rotation(spread*.34))
        elif kind == 'balloons':
            for i in range(18):
                depth = F(i)/17
                width = 86+204*depth*depth
                phase = t*(2.1+q(3))+q(1)*6
                x = 960 + (-1 if i%2 == 0 else 1)*(312+544*q(0)) + np.sin(phase)*(24+54*depth)
                y = 1080+1.1*width+578*q(2)-(585+408*depth)*t
                emit([x,y], [width,2.2*width], COLORS[(i+i//6)%6], fade*(.78+.22*depth), 2, rotation(np.cos(phase)*.19))
        elif kind == 'confetti':
            for i in range(64):
                a = q(1)*6 + t*(3+q(2)*6)
                x = 1920*q(0) + 72*np.sin(t*3+q(1)*6)
                y = -960*q(3) + (590+270*q(4))*t
                tilt = abs(np.cos(a))
                emit([x,y], [2+14*tilt, 16+21*q(5)], COLORS[i%6], fade*(.6+.4*tilt), 5, rotation(a))
        elif kind == 'rain':
            cx = np.clip(ax, 440, 1480)
            for i in range(56):
                y = 157+(q(0)*940+t*(850+430*q(1)))%940
                emit([cx+770*(q(2)-.5), y], [3,24+42*q(3)], [.67,.82,1], fade*smooth((t-.16)/.38)*.8, 5, [.999,.045])
            for dx,y,radius in [(-310,132,98),(303,128,103),(-180,107,146),(170,112,139),(0,87,183)]:
                emit([cx+dx*pop,y], [2.3*radius*pop,1.6*radius*pop], [.37,.42,.51], fade, 7)
        else:
            emit([960,540], [1920,1080], [.025,.018,.09], fade*.65, 8)
            if kind == 'lasers':
                for i in range(14):
                    sign = -1 if i%2 == 0 else 1
                    angle = sign*(.18+F(i//2)*.16+.29*np.sin(t*3+sign))
                    direction = rotation(angle)
                    pos = [960+sign*245+direction[1]*630,780-direction[0]*630]
                    color = [1,.03,.12] if i%4 < 2 else [1,.07,.48]
                    emit(pos, [74,1260], color, fade*.32, 6, direction)
                    emit(pos, [5,1260], color, fade, 5, direction)
                    emit(pos, [1.6,1260], [1,.89,.84], fade, 5, direction)
            else:
                for i in range(60):
                    burst = i//20
                    dt = t-F(burst)*.44
                    if dt <= 0:
                        continue
                    dx,dy = rotation((F(i)+q(0)*.52)*F(2*np.pi)/20)
                    travel = (465+255*q(1))*dt/(1+.95*dt)
                    cx,cy = [(414,347),(1480,425),(860,135)][burst]
                    emit([cx+dx*travel,cy+dy*travel+99*dt*dt], [12,146/(1+dt)], COLORS[burst],
                         fade*smooth((1.69-dt)/.71), 9, [dy,-dx])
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
        if kind == 2:
            width = size[0]
            px, py = u/width, v/width
            dy = np.maximum(py-.08, 0)
            bend = dy*(.26-.61*dy+.38*dy*dy-direction[1]*dy)
            thread = np.clip(1.25-abs(px-bend)*width, 0, 1)*(1-smooth((dy-.76)/.26))
            knot = np.clip((.012+.54*dy-abs(px))*width+.5, 0, 1)*np.clip((.067-dy)*width, 0, 1)
            alpha = thread*.74*(1-knot)
            tail = alpha[..., None]+knot[..., None]*color*.64
            ny = (py+.50)/.58
            nx = px/(.465-.083*ny)
            z2 = 1-nx*nx-ny*ny
            z = np.sqrt(np.maximum(0, z2))
            a = nx*direction[0]-ny*direction[1]
            b = nx*direction[1]+ny*direction[0]
            key = np.maximum(0, .68*z-.42*a-.60*b)
            rim = (1-z)**2
            gloss = .77*np.maximum(0, 1-((a+.43+.42*(b+.49))*7)**2-((b+.49)*3.8)**2)
            gloss += .32*smooth((a-.77)/.19)*(1-b*b)
            skin = color*(.43+.51*key+.17*z+.23*rim)[..., None]+(.14*rim+.13*key*key)[..., None]
            lit = np.minimum(skin, 1)*(1-gloss[..., None])+gloss[..., None]
            body = np.clip(z2*width*.23, 0, 1)*(.83+.15*z)
            layer = np.empty((*body.shape, 4), np.float32)
            layer[..., :3] = np.where((dy>0)[..., None], tail, lit*body[..., None])*opacity
            layer[..., 3] = np.where(dy>0, alpha+knot, body)*opacity
        elif kind < 4:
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
            if kind < 2:
                layer[..., :3] = layer[..., 3:]
        else:
            if kind in (4, 7, 8, 9):
                qx, qy = u / (size[0] * F(.5)), v / (size[1] * F(.5))
                r = np.sqrt(qx*qx + qy*qy)
                if kind == 4:
                    rim = smooth((r-.86)/.14)
                    glint = np.maximum(0, 1-np.sqrt(((qx+.32)*2.1)**2 + ((qy+.70)*7)**2))
                    base_color = np.array([.18,.21,.27], np.float32)
                    color = base_color + (1-base_color)*(.47*rim+.45*glint)[..., None]
                    coverage = np.clip((1-r)*size[0]*.5, 0, 1)*(.63+.28*rim)
                elif kind == 7:
                    coverage = 1-smooth((r-.77)/.23)
                    color = color + (.12-.18*qy-.12*r)[..., None]
                elif kind == 8:
                    coverage = .27+.73*smooth((r-.12)/.79)
                else:
                    coverage = (1-abs(qx))*(1-abs(qy))
                    color = color + (1-color)*(coverage**2)[..., None]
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
