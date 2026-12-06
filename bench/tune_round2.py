"""Offline face-gain and local-tone experiments against Maf."""
import json
from pathlib import Path

import cv2
import numpy as np

import chains as C
from stages_sheet import to_u8
from tune_variants import HighlightAnchor, Saturate
from tune_round1 import ROOT, SkinSaturation, extended

# gauntlet85/70: the user's combination, anchor 0.60 + guided local tone (0.85 / 0.70) + face cap 2.5
NAMES = ('Maf', 'gain25', 'gain30', 'anchor60', 'anchor75', 'guided85', 'guided70', 'skin', 'gauntlet85', 'gauntlet70')


class GuidedBase:
    """Compress quarter-resolution self-guided log luminance, retaining detail 1:1."""
    def __init__(self, compression):
        self.compression = compression

    def __call__(self, x, ctx):
        lin = C.to_lin(np.clip(x, 0, 1))
        y = lin @ C.LUMA
        small = cv2.resize(y, (y.shape[1]//4, y.shape[0]//4), interpolation=cv2.INTER_AREA)
        logy = np.log(np.maximum(small, .002))
        base = cv2.ximgproc.guidedFilter(logy, logy, 4, .12**2)
        pivot = float(np.median(logy[::4, ::4]))
        # Detail is not amplified (gain 1.0); the noise-limited detail increment is zero.
        gain = np.exp(np.clip((self.compression-1)*(base-pivot), -.7, .7))
        gain = cv2.resize(gain, (y.shape[1], y.shape[0]))
        return C.to_srgb(lin * gain[..., None])


def stages(name):
    gauntlet = name.startswith('gauntlet')
    result = [HighlightAnchor(anchor=.60 if gauntlet else {'anchor60': .60, 'anchor75': .75}.get(name, .669))]
    if name in ('guided85', 'guided70', 'gauntlet85', 'gauntlet70'):
        result.append(GuidedBase(.85 if name.endswith('85') else .7))
    result.append(SkinSaturation() if name == 'skin' else Saturate(1.2))
    max_gain = 2.5 if gauntlet else {'gain25': 2.5, 'gain30': 3.}.get(name, 2.)
    result.extend([C.FaceTone(target=.45, max_gain=max_gain, min_gain=1., global_share=0.), C.ShadowToe(),
                   C.AdaptiveSharpen()])
    return result


def inner(face):
    x,y,w,h = face
    return (slice(y+h//5, y+4*h//5), slice(x+w//5, x+4*w//5))


def highlight_box(img, face):
    """Brightest 400-square on a coarse grid, excluding any detected face overlap."""
    y = img @ C.LUMA
    best, box = -1., None
    for yy in range(0, C.H-399, 100):
        for xx in range(0, C.W-399, 100):
            if face:
                x, fy, w, h = face
                if xx < x+w and xx+400 > x and yy < fy+h and yy+400 > fy:
                    continue
            p = float(np.percentile(y[yy:yy+400:4, xx:xx+400:4], 95))
            if p > best:
                best, box = p, (xx, yy, xx+400, yy+400)
    return box


def box_metrics(img, box):
    x0,y0,x1,y1 = box
    patch = img[y0:y1, x0:x1]
    y = (patch @ C.LUMA).astype(np.float32)
    detail = y - cv2.GaussianBlur(y, (0,0), 2)
    return {'highlight_p95': round(float(np.percentile(y, 95)), 2),
            'highlight_clipped_pct': round(float((patch.max(axis=2) >= 254).mean()*100), 2),
            'highlight_contrast_rms': round(float(np.sqrt(np.mean(detail**2))), 3)}


def edge_metric(img, base, face):
    """p99 absolute change in local-mean-normalized edge residual; not an exposure delta."""
    if not face:
        return None
    x,y,w,h = face
    pad = max(6, min(w,h)//8)
    band = np.zeros((C.H,C.W), bool)
    band[max(0,y-pad):min(C.H,y+h+pad), max(0,x-pad):min(C.W,x+w+pad)] = True
    band[y+pad:y+h-pad, x+pad:x+w-pad] = False
    # Include the upper torso and shoulder-edge area as well as the face-box band.
    band[min(C.H,y+h):min(C.H,y+2*h), max(0,x-w):min(C.W,x+2*w)] = True
    def residual(rgb):
        lum = (rgb @ C.LUMA).astype(np.float32)
        mean = cv2.GaussianBlur(lum, (0,0), 8)
        return (lum-mean)/np.maximum(mean, 20.)
    a, b = residual(img), residual(base)
    diff = a[band]-b[band]
    return {'edge_residual_p99_abs_change_pct': round(float(np.percentile(np.abs(diff), 99)*100), 3),
            'edge_residual_max_positive_change_pct': round(float(max(0, np.max(diff))*100), 3)}


def process(take, clip, n):
    frames = C.read_frames(take/f'{clip}.mkv', 5, n)
    if len(frames) != n:
        raise ValueError(f'{take}/{clip}: expected {n} frames, got {len(frames)}')
    pre, model = C.AdaptiveDenoise(), C.Model('svdlut_ppr10k_c')
    pipelines = {name: stages(name) for name in NAMES}
    previous = {name: None for name in NAMES}
    noise = {name: [] for name in NAMES}
    face_noise = {name: [] for name in NAMES}
    images = {}
    track, face = C.FaceTrack(), None
    for i, frame in enumerate(frames):
        if i % C.FACE_EVERY == 0:
            face = track.update(C.face_of(frame))
        ctx = {'face': face}
        x = pre(frame.astype(np.float32)/255, ctx)
        x = model(x, ctx)
        for name, pipeline in pipelines.items():
            out = x
            for stage in pipeline:
                out = stage(out, ctx)
            img = to_u8(out)
            lum = img @ C.LUMA
            if previous[name] is not None:
                noise[name].append(C.frame_noise(previous[name], lum))
                if face:
                    core = inner(face)
                    face_noise[name].append(C.frame_noise(previous[name][core], lum[core]))
            previous[name] = lum
            images[name] = img
        print(f'{take.name}/{clip}: {i+1}/{n}', flush=True)
    return {'face': face, 'images': images,
            'noise': {name: round(float(np.mean(v)),3) if v else None for name,v in noise.items()},
            'face_noise': {name: round(float(np.mean(v)),3) if v else None for name,v in face_noise.items()}}


def crop400(img, cx, cy):
    x = int(np.clip(cx-200, 0, C.W-400))
    y = int(np.clip(cy-200, 0, C.H-400))
    return img[y:y+400, x:x+400]


def outputs(take, runs, n):
    out = take/'round2'
    out.mkdir(parents=True, exist_ok=True)
    # Compare both AE clips at the same coordinates from the normal-AE Maf frame.
    ref = runs['tuned_flat']
    box = highlight_box(ref['images']['Maf'], ref['face'])
    report = {'frames': n, 'highlight_box_xyxy': box, 'clips': {}}
    tiles, rows = [], []
    stock_path = take/'stock.mkv'
    if stock_path.exists():
        stock = C.read_frames(stock_path, 5, n)[-1]
        tiles.append(C.label(cv2.resize(stock,C.TILE,interpolation=cv2.INTER_AREA),'stock (separate capture)'))
    for clip, result in runs.items():
        face, imgs = result['face'], result['images']
        base = imgs['Maf']
        entries = {}
        for name, img in imgs.items():
            m = extended(img, face, base)
            # Round-one edge deltas are superseded by the exposure-normalized measure below.
            m.pop('halo_max_overshoot_vs_Ma_dn', None)
            m.pop('halo_p99_abs_delta_vs_Ma_dn', None)
            m.update(box_metrics(img, box))
            edge = edge_metric(img, base, face)
            if edge:
                m.update(edge)
            m['temporal_noise_dn'] = result['noise'][name]
            m['face_temporal_noise_dn'] = result['face_noise'][name]
            entries[name] = m
            subtitle = f"face {m.get('face_luma','-')}  bg {m['background_luma_p50']}/{m['background_luma_p95']}  chroma {m['mean_chroma']}"
            tiles.append(C.label(cv2.resize(img, C.TILE, interpolation=cv2.INTER_AREA), f'{clip} {name}', subtitle))
            if name == 'Maf':
                continue
            if face:
                fx,fy,fw,fh = face
                fc = (fx+fw//2,fy+fh//2)
                hc = (fx+fw//2,fy)
            else:
                fc, hc = (C.W//2,C.H//2), (C.W//2,C.H//2-200)
            hx,hy,_,_ = box
            regions = [crop400(im,*center) for center in (fc,hc,(hx+200,hy+200)) for im in (base,img)]
            pixels = np.concatenate(regions, axis=1)
            header = np.zeros((32,pixels.shape[1],3),np.uint8)
            C.label(header, f'{clip}: Maf | {name}: face, hair edge, bright crop (native pixels)')
            rows.append(np.concatenate((header,pixels)))
        report['clips'][clip] = {'face_box': face, 'variants': entries}
    cv2.imwrite(str(out/'sheet.png'), cv2.cvtColor(C.grid(tiles, 3), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out/'crops.png'), cv2.cvtColor(np.concatenate(rows), cv2.COLOR_RGB2BGR))
    (out/'metrics.json').write_text(json.dumps(report, indent=2))
    return report


def run_round2(take, n, clips=None):
    if n != 30:
        raise ValueError('round2 requires 30 frames')
    if clips is None:
        clips = ['tuned_flat']
        if (take/'tuned_flat_bc0.mkv').exists():
            clips.append('tuned_flat_bc0')
    if 'tuned_flat' not in clips:
        raise ValueError('round2 clips must include tuned_flat for the shared highlight crop')
    runs = {clip: process(take, clip, n) for clip in clips}
    report = outputs(take, runs, n)
    print('| Clip | Variant | Face | Face noise | Highlight p95 | Highlight RMS | Highlight clipped % |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for clip, result in report['clips'].items():
        for name, m in result['variants'].items():
            print(f"| {clip} | {name} | {m.get('face_luma', '—')} | {m.get('face_temporal_noise_dn', '—')} | {m['highlight_p95']} | {m['highlight_contrast_rms']} | {m['highlight_clipped_pct']} |")
    print(f'{take}/round2 complete', flush=True)


def write_summary():
    paths = sorted(ROOT.glob('*/round2/metrics.json'))
    if not paths:
        raise ValueError('no round2 metrics')
    lines = ['# Maf round 2', '', '30 output frames, input frames 5–34. Maf is adaptive p95 anchor 0.669, saturation 1.2, face-only FaceTone max gain 2.0. Each variant changes one item against Maf; guided stages have base compression 0.85/0.70 and detail gain 1.0, so no noise-amplifying detail increment. Skin saturation uses YCrCb and a feathered face ellipse, not segmentation.', '', 'Face temporal noise uses the existing unregistered frame-difference estimator on the current inner face box; motion, AE and flicker contribute. Halo proxy is the p99 absolute change in (luma minus local Gaussian mean) / local mean in a face-box edge band plus upper-torso/shoulder region, relative to Maf. It is insensitive to pure scaling away from the 20-DN floor, but can reflect changed local contrast rather than a halo; inspect hair and shoulder crops. The maximum positive change is also in JSON.', '', 'Highlight crop is the 400×400 non-face region with the highest sampled p95 in normal-AE Maf; the same coordinates are used for both AE clips. RMS is luma high-pass (σ=2) within that crop. A bright lamp or white wall can dominate; these statistics do not prove recovered detail. Captures are separate and not registered.', '']
    reports = {}
    for path in paths:
        data = json.loads(path.read_text())
        take = path.parent.parent.name
        reports[take] = data
        for clip, result in data['clips'].items():
            lines += [f'## {take} / {clip}', '', f"Highlight crop xyxy: `{data['highlight_box_xyxy']}`.", '', '| Variant | Face | Face noise | BG p50 | BG p95 | BG clip % | Chroma | Face chroma | Face RMS | Mid RMS | Edge p99 % | Highlight RMS | Highlight clip % | p1 | Noise |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for name,m in result['variants'].items():
                def v(key):
                    val = m.get(key)
                    return '—' if val is None else str(val)
                lines.append(f"| {name} | {v('face_luma')} | {v('face_temporal_noise_dn')} | {v('background_luma_p50')} | {v('background_luma_p95')} | {v('background_clipped_pct')} | {v('mean_chroma')} | {v('face_chroma')} | {v('face_contrast_rms')} | {v('midtone_contrast_rms')} | {v('edge_residual_p99_abs_change_pct')} | {v('highlight_contrast_rms')} | {v('highlight_clipped_pct')} | {m['p1_p50_p99'][0]} | {v('temporal_noise_dn')} |")
            lines.append('')
    # An explicit, modest preference for a brighter judging-take face, with
    # penalties for noise, edge-residual change and highlight clipping.
    scores = {}
    for name in NAMES[1:]:
        score = 0.
        for take, data in reports.items():
            for result in data['clips'].values():
                b, m = result['variants']['Maf'], result['variants'][name]
                if take == '20261206-235558' and 'face_luma' in m:
                    score += (m['face_luma']-b['face_luma'])/20
                if m['face_temporal_noise_dn'] is not None:
                    score -= max(0., m['face_temporal_noise_dn']-b['face_temporal_noise_dn'])*2
                score -= m.get('edge_residual_p99_abs_change_pct', 0)/20
                score -= max(0., m['highlight_clipped_pct']-b['highlight_clipped_pct'])/5
        scores[name] = score
    ranking = sorted(scores, key=scores.get, reverse=True)
    lines += ['## Recommendation', '', 'Maf remains the reference. The provisional ranking rewards face lift on the lights-off judging take and penalizes increased face noise, normalized edge changes and highlight clipping across all clips. The weights are heuristic, not a preference measurement; other takes still matter, and the user should judge the crops.', '']
    for index, name in enumerate(ranking, 1):
        lines.append(f'{index}. **{name}** — heuristic {scores[name]:+.2f}; per-take tradeoffs below.')
    lines.append('')
    for name in ranking:
        lines.append(f'### {name}')
        for take, data in reports.items():
            for clip, result in data['clips'].items():
                b, m = result['variants']['Maf'], result['variants'][name]
                if 'face_luma' in m:
                    face = f"face {m['face_luma']-b['face_luma']:+.1f} DN, face noise {m['face_temporal_noise_dn']-b['face_temporal_noise_dn']:+.3f} DN"
                else:
                    face = 'no face'
                edge = m.get('edge_residual_p99_abs_change_pct')
                lines.append(f"- {take}/{clip}: {face}, background p95 {m['background_luma_p95']-b['background_luma_p95']:+.1f} DN, highlight clipping {m['highlight_clipped_pct']-b['highlight_clipped_pct']:+.2f} pp, normalized edge p99 {edge if edge is not None else '—'}%.")
        lines.append('')
    for take, data in reports.items():
        clips = data['clips']
        if 'tuned_flat_bc0' in clips:
            a = clips['tuned_flat']['variants']['Maf']
            b = clips['tuned_flat_bc0']['variants']['Maf']
            lines += ['## Lights-on AE comparison', '', f"{take}, bc0 minus normal AE: face {b.get('face_luma', 0)-a.get('face_luma', 0):+.1f} DN; face noise {b['face_temporal_noise_dn']-a['face_temporal_noise_dn']:+.3f} DN; highlight RMS {b['highlight_contrast_rms']-a['highlight_contrast_rms']:+.3f} DN; highlight clipping {b['highlight_clipped_pct']-a['highlight_clipped_pct']:+.2f} percentage points. These are separate captures; scene, motion and AE may differ.", '']
    if '20261206-235558' in reports:
        variants = reports['20261206-235558']['clips']['tuned_flat']['variants']
        lines += ['## Is local tone mainly a face lift?', '', 'On the lights-off judging take it substantially lifts the face, but it also changes background tone and edge residual; it is not a face-only control. A higher face cap is cheaper and gives similar face brightness, so the local stage must justify itself through the wall, ceiling or clothing as well as the visible edge and clipping tradeoffs.', '']
        for guided, cap in (('guided85', 'gain25'), ('guided70', 'gain30')):
            g, c, b = variants[guided], variants[cap], variants['Maf']
            lines.append(f"- {guided} vs {cap}: face {g['face_luma']:.1f} vs {c['face_luma']:.1f} DN; face noise {g['face_temporal_noise_dn']:.3f} vs {c['face_temporal_noise_dn']:.3f} DN; background p95 {g['background_luma_p95']:.1f} vs {c['background_luma_p95']:.1f} (Maf {b['background_luma_p95']:.1f}); highlight clipped {g['highlight_clipped_pct']:.2f}% vs {c['highlight_clipped_pct']:.2f}%; normalized edge p99 {g['edge_residual_p99_abs_change_pct']:.2f}% vs {c['edge_residual_p99_abs_change_pct']:.2f}%.")
        lines.append('')
    if not any('tuned_flat_bc0' in data['clips'] for data in reports.values()):
        lines += ['## Future lights-on take', '', 'Not yet recorded; no comparison has been inferred. From the project root, replace `<take>` with its directory and run:', '', '```sh', 'nice -n 15 env OMP_NUM_THREADS=4 ~/.cache/clearvideo/venv/bin/python bench/tune_variants.py <take> --round2 --clips tuned_flat,tuned_flat_bc0', '```', '', 'The command writes the take’s round2 files and prints a pasteable table. It uses the same brightest-region crop for both clips; the two recordings are not registered. Refresh this summary afterward with `nice -n 15 env OMP_NUM_THREADS=4 ~/.cache/clearvideo/venv/bin/python bench/tune_variants.py --round2-summary`.', '']
    lines += ['No GPU, camera or NPU runtime validation was performed.', '']
    target = ROOT/'round2'/'summary.md'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('\n'.join(lines))
    print(target, flush=True)
