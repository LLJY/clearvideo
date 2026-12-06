"""Four-take offline ISP experiments; invoked by tune_variants.py --round1."""
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

import chains as C
from stages_sheet import metrics, to_u8
from tune_variants import Exposure, HighlightAnchor, Saturate

ROOT = Path.home() / '.local/share/clearvideo/clips'
TAKES = ('20261206-143831', '20261206-145214', 'empty-window', '20261206-235558')


def bg_mask(shape, face):
    bg = np.ones(shape, bool)
    if face:
        x, y, w, h = face
        bg[max(0, y-h//2):y+2*h, max(0, x-w//2):x+w+w//2] = False
    return bg


def ellipse(shape, face):
    h, w = shape
    if not face:
        return np.zeros((h, w), np.float32)
    x, y, fw, fh = face
    m = np.zeros((h//8, w//8), np.float32)
    cv2.ellipse(m, ((x+fw//2)//8, (y+fh//2)//8), (max(1, int(fw*.9)//8), max(1, int(fh*.9)//8)), 0, 0, 360, 1., -1)
    m = cv2.GaussianBlur(m, (0, 0), max(fw*.35/8, .1))
    return cv2.resize(m / max(float(m.max()), 1e-6), (w, h))


class Shoulder:
    """EMA-adaptive, hue-preserving linear-luma shoulder above a background knee."""
    def __init__(self, knee_fraction, strength):
        self.knee_fraction, self.strength, self.knee = knee_fraction, strength, None

    def __call__(self, x, ctx):
        lin = C.to_lin(x)
        y = lin @ C.LUMA
        sample = y[::8, ::8]
        bg = bg_mask(y.shape, ctx['face'])[::8, ::8]
        p95 = float(np.percentile(sample[bg], 95))
        knee = float(np.clip(p95 * self.knee_fraction, .15, .8))
        self.knee = knee if self.knee is None else .9*self.knee + .1*knee
        d = np.maximum(y-self.knee, 0)
        mapped = self.knee + d / (1 + self.strength*d)
        out_y = np.where(y > self.knee, mapped, y)
        return C.to_srgb(lin * (out_y / np.maximum(y, 1e-6))[..., None])


class SkinSaturation:
    """YCrCb saturation with a feathered face ellipse and gamut/noise taper."""
    def __call__(self, x, ctx):
        rgb = np.clip(x, 0, 1)
        ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
        mask = ellipse(rgb.shape[:2], ctx['face'])
        # Taper the extra chroma before any channel reaches the RGB gamut boundary.
        headroom = np.minimum(rgb.min(axis=2), 1-rgb.max(axis=2))
        taper = np.clip(headroom/.08, 0, 1) * np.clip((ycc[..., 0]-.02)/.06, 0, 1)
        gain = 1 + (.30-.25*mask)*taper
        ycc[..., 1:] = .5 + (ycc[..., 1:]-.5)*gain[..., None]
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


class GuidedTone:
    """Quarter-resolution self-guided log-luma base; full-resolution ratio application."""
    def __init__(self, detail):
        self.detail = detail

    def __call__(self, x, ctx):
        lin = C.to_lin(np.clip(x, 0, 1))
        y = lin @ C.LUMA
        small = cv2.resize(y, (y.shape[1]//4, y.shape[0]//4), interpolation=cv2.INTER_AREA)
        logy = np.log(np.maximum(small, .002))
        base = cv2.ximgproc.guidedFilter(logy, logy, 4, .12**2)
        pivot = float(np.median(logy[::4, ::4]))
        sigma = ctx.get('sigma', .006)
        detail = logy - base
        # Noise-adaptive extra detail gain, in log units.
        extra = (self.detail-1) * np.clip((np.abs(detail)-3*sigma)/(6*sigma+1e-6), 0, 1)
        delta = -.2*(base-pivot) + extra*detail
        gain = cv2.resize(np.exp(np.clip(delta, -.7, .7)), (y.shape[1], y.shape[0]))
        return C.to_srgb(lin * gain[..., None])


def stages(name):
    anchor = lambda: HighlightAnchor(anchor=.669)
    exposure = Exposure(.75) if name == 'M' else anchor()
    sat = SkinSaturation() if name in ('skin', 'best_skin') else Saturate(1.2)
    share = {'Maf': 0., 'face01': .1, 'best_face': 0.}.get(name, .3)
    if name == 'shoulder_soft':
        exposure = Shoulder(.70, 1.2)
    elif name == 'shoulder_strong':
        exposure = Shoulder(.55, 2.5)
    seq = [exposure, sat, C.FaceTone(target=.45, max_gain=2., min_gain=1., global_share=share), C.ShadowToe(), C.AdaptiveSharpen()]
    if name in ('guided1', 'guided115', 'best_guided'):
        seq.insert(2, GuidedTone(1.15 if name != 'guided1' else 1.0))
    return seq


NAMES = ('M', 'Ma', 'Maf', 'face01', 'shoulder_soft', 'shoulder_strong', 'unclamped', 'skin', 'guided1', 'guided115')


def extended(img, face, baseline):
    m = metrics(img, face)
    y = img @ C.LUMA
    bg = bg_mask(y.shape, face)
    m['background_luma_p95'] = round(float(np.percentile(y[bg][::16], 95)), 1)
    if not face:
        m['background_luma_p50'] = round(float(np.median(y[bg][::16])), 1)
        m['background_clipped_pct'] = round(float((img.max(axis=2)[bg] >= 254).mean()*100), 2)
    high = y.astype(np.float32) - cv2.GaussianBlur(y.astype(np.float32), (0, 0), 2)
    mid = bg & (y > 51) & (y < 204)
    m['midtone_contrast_rms'] = round(float(np.sqrt(np.mean(high[mid]**2))), 3) if mid.any() else None
    if face:
        x, yy, w, h = face
        core = high[yy+h//5:yy+4*h//5, x+w//5:x+4*w//5]
        m['face_contrast_rms'] = round(float(np.sqrt(np.mean(core**2))), 3)
        band = np.zeros(y.shape, bool)
        pad = max(4, min(w, h)//10)
        band[max(0,yy-pad):yy+h+pad, max(0,x-pad):x+w+pad] = True
        band[yy+pad:max(yy+pad,yy+h-pad), x+pad:max(x+pad,x+w-pad)] = False
        diff = y - baseline @ C.LUMA
        m['halo_max_overshoot_vs_Ma_dn'] = round(float(max(0, diff[band].max())), 2)
        m['halo_p99_abs_delta_vs_Ma_dn'] = round(float(np.percentile(np.abs(diff[band]), 99)), 2)
    return m


def process_cached(raw, contexts, names):
    pipelines = {n: stages(n) for n in names}
    previous = {n: None for n in names}
    noise = {n: [] for n in names}
    images = {}
    for i in range(len(contexts)):
        for name, pipeline in pipelines.items():
            x = np.maximum(raw[i], 0) if name == 'unclamped' else np.clip(raw[i], 0, 1)
            ctx = dict(contexts[i])
            for stage in pipeline:
                x = stage(x, ctx)
            img = to_u8(x)
            y = img @ C.LUMA
            if previous[name] is not None:
                noise[name].append(C.frame_noise(previous[name], y))
            previous[name] = y
            images[name] = img
        print(f'  frame {i+1}/{len(contexts)}', flush=True)
    return images, {n: round(float(np.mean(v)), 3) if v else None for n, v in noise.items()}


def save_outputs(take, stock, face, images, noises):
    out = ROOT / take / 'round1'
    out.mkdir(parents=True, exist_ok=True)
    base = images['Ma']
    report = {'stock': extended(stock, face, base)}
    for name, img in images.items():
        report[name] = extended(img, face, base)
        report[name]['temporal_noise_dn'] = noises[name]
    if take == '20261206-145214':
        for name, img in [('stock', stock), *images.items()]:
            patch = img[250:650, :400]
            lum = patch @ C.LUMA
            high = lum.astype(np.float32) - cv2.GaussianBlur(lum.astype(np.float32), (0, 0), 2)
            report[name]['blinds_luma_p95'] = round(float(np.percentile(lum, 95)), 1)
            report[name]['blinds_clipped_pct'] = round(float((patch.max(axis=2) >= 254).mean()*100), 2)
            report[name]['blinds_contrast_rms'] = round(float(np.sqrt(np.mean(high**2))), 3)
    tiles = []
    for name, img in [('stock', stock), *images.items()]:
        m = report[name]
        caption = f"face {m.get('face_luma', '-')} bg {m['background_luma_p50']}/{m['background_luma_p95']} chroma {m['mean_chroma']}"
        tiles.append(C.label(cv2.resize(img, C.TILE, interpolation=cv2.INTER_AREA), name, caption))
    cv2.imwrite(str(out/'sheet.png'), cv2.cvtColor(C.grid(tiles, 3), cv2.COLOR_RGB2BGR))
    # Fixed shared windows make differences attributable to processing, not crop selection.
    if face:
        x, y, w, h = face
        face_box = (max(0, x-w//3), max(0, y-h//3), min(C.W, x+4*w//3), min(C.H, y+4*h//3))
    else:
        face_box = (C.W//2-200, C.H//2-200, C.W//2+200, C.H//2+200)
    # This fixed left window/wall region includes blinds in the two daylight takes.
    bg_box = (0, 250, 400, 650)
    def crop(im, box):
        x0, y0, x1, y1 = box
        return im[y0:y1, x0:x1]
    rows = []
    for name, img in images.items():
        if name == 'Ma':
            continue
        parts = [crop(base, face_box), crop(img, face_box), crop(base, bg_box), crop(img, bg_box)]
        height = max(p.shape[0] for p in parts)
        parts = [np.pad(p, ((0,height-p.shape[0]),(0,0),(0,0))) for p in parts]
        row = np.concatenate(parts, axis=1)
        # Header is separate so image crops remain native resolution and unobscured.
        header = np.zeros((32, row.shape[1], 3), np.uint8)
        header = C.label(header, f'Ma | {name}: face/centre; Ma | {name}: background')
        rows.append(np.concatenate([header, row]))
    cv2.imwrite(str(out/'crops.png'), cv2.cvtColor(np.concatenate(rows), cv2.COLOR_RGB2BGR))
    (out/'metrics.json').write_text(json.dumps({'face_box': face, 'frames': 30, 'variants': report}, indent=2))
    return report


def choose(reports):
    # Rank the four single-change families against Ma on headroom and colour,
    # penalizing lost face brightness, noise, and edge changes; not a preference model.
    candidates = ('Maf', 'face01', 'shoulder_soft', 'shoulder_strong', 'unclamped', 'skin', 'guided1', 'guided115')
    scores = {}
    for name in candidates:
        score = 0.
        for r in reports.values():
            m, b = r[name], r['Ma']
            score += (b['background_luma_p95']-m['background_luma_p95'])/20
            score += (b['background_clipped_pct']-m['background_clipped_pct'])/2
            score += (m['mean_chroma']-b['mean_chroma'])/2
            score -= abs(m.get('face_luma', 0)-b.get('face_luma', 0))/20
            score -= max(0, m['temporal_noise_dn']-b['temporal_noise_dn'])*2
            score -= m.get('halo_p99_abs_delta_vs_Ma_dn', 0)/40
        scores[name] = score
    return sorted(scores, key=scores.get, reverse=True), scores


def summary(reports, ranked, scores, best):
    lines = ['# ISP survey round 1', '', '30 frames (source 5–34); fresh temporal state, final frame metrics. Stock is a separate recording. Background excludes the expanded face rectangle; without a face it is the whole frame. Luma, RMS and noise are DN. Temporal noise is the existing unregistered inter-frame estimator and includes motion. Halo is the 99th percentile absolute Ma-relative difference in a face-box edge band; it includes ordinary exposure differences, not only halos. Maximum positive difference is in JSON.', '', 'Skin is a face-conditioned ellipse, not a skin classifier; saturation is YCrCb. Shoulder p95 excludes the expanded face. Unclamped is the same anchor as Ma but operates on pre-clamp, nonnegative SVDLUT output; it cannot recover sensor clipping. Guided tone uses linear-luma log space, quarter-resolution self-guidance and noise-limited detail. All values are rendering measurements, not subjective quality scores.', '']
    lines += ['**New base Maf** is Ma with FaceTone global_share=0. The shoulder, skin and guided variants were rendered against Ma before this decision, not against Maf; their results conflate the global-share change relative to the new base. R1_best combines Maf with skin protection. No segmentation model is used.', '']
    for take, report in reports.items():
        lines += [f'## {take}', '', '| Variant | Face | BG p50 | BG p95 | BG clipped % | Chroma | Face chroma | p1 | Face RMS | Mid RMS | Noise | Edge p99 |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for n,m in report.items():
            def v(k): return str(m.get(k, '—'))
            lines.append(f"| {n} | {v('face_luma')} | {v('background_luma_p50')} | {v('background_luma_p95')} | {v('background_clipped_pct')} | {v('mean_chroma')} | {v('face_chroma')} | {m['p1_p50_p99'][0]} | {v('face_contrast_rms')} | {v('midtone_contrast_rms')} | {v('temporal_noise_dn')} | {v('halo_p99_abs_delta_vs_Ma_dn')} |")
        lines.append('')
        if take == '20261206-145214':
            lines += ['Blinds/window crop (x=0–399, y=250–649):', '', '| Variant | p95 | clipped % | local RMS DN |', '|---|---:|---:|---:|']
            for n, m in report.items():
                lines.append(f"| {n} | {m['blinds_luma_p95']} | {m['blinds_clipped_pct']} | {m['blinds_contrast_rms']} |")
            lines.append('')
    lines += ['## Metric-based ranking', '', 'This heuristic rewards lower background p95/clipping and higher chroma, and penalizes face-brightness changes, increased temporal noise and edge-band changes. It does not measure preference, highlight texture, hue or halo shape; inspect full-resolution crops before choosing.']
    for i,n in enumerate(ranked,1):
        lines.append(f'{i}. **{n}** (heuristic {scores[n]:.2f}):')
        for take, report in reports.items():
            m, b = report[n], report['Ma']
            delta = lambda key: m[key] - b[key]
            face = f", face {delta('face_luma'):+.1f} DN" if 'face_luma' in m else ', no face detected'
            tag = ' (low-light blinds; full background, not a blinds-specific measurement)' if take == '20261206-145214' else ' (empty room)' if take == 'empty-window' else ''
            lines.append(f"   - {take}{tag}: background p95 {delta('background_luma_p95'):+.1f} DN, clipping {delta('background_clipped_pct'):+.2f} percentage points{face}, chroma {delta('mean_chroma'):+.2f}, temporal noise {delta('temporal_noise_dn'):+.3f} DN vs Ma.")
    lines += ['', f'**R1_best** combines face-only lift (global share 0) with **{best}**, the highest-ranked non-face change; face-only and the chosen change are otherwise each compared individually against Ma. It is an additional combination, not a new independent ranking winner.', '', '## GPU mapping (design estimates, not timings)', '', '- Anchor: one subsampled linear-luma histogram/reduction plus CPU scalar p95 and EMA; multiply in the existing pointwise post pass.', '- Face-only lift: same face histogram, CPU gain EMA, eighth-resolution feather mask and existing full-resolution face pass; only its global-share scalar changes.', '- Shoulder: one background-only subsampled luma histogram excluding the face, CPU p95/knee EMA; one full-resolution hue-preserving pointwise map, potentially fused with adjacent post stages.', '- Unclamped anchor: preserve nonnegative extended-range SVDLUT output in the existing float intermediate and combine anchor with its post pass; same histogram/CPU EMA as Ma, no extra full-resolution pass.', '- Skin saturation: existing face box drives an eighth-resolution ellipse and blur; one full-resolution YCrCb/gamut-taper pointwise pass, potentially fused. No new CPU image statistics.', '- Guided tone: quarter-resolution log-luma downsample; guided-filter box-mean/coefficient passes and a small median reduction; CPU scalar median if read back; one full-resolution bilinear gain-map application. Noise sigma reuses the existing pre-chain statistic. Additional scratch images and bandwidth are required.', '', 'No GPU, NPU, camera, power, latency or user-preference validation was performed.']
    path = ROOT/'round1'/'summary.md'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines)+'\n')


def run_round1(n):
    if n != 30:
        raise ValueError('round1 requires 30 frames')
    reports, retained = {}, {}
    with tempfile.TemporaryDirectory(prefix='clearvideo-round1-') as tmp:
        for take in TAKES:
            print(f'{take}: processing input', flush=True)
            frames = C.read_frames(ROOT/take/'tuned_flat.mkv', 5, n)
            stock = C.read_frames(ROOT/take/'stock.mkv', 5, n)[-1]
            raw = np.memmap(Path(tmp)/f'{take}.bin', mode='w+', dtype=np.float32, shape=(n,C.H,C.W,3))
            pre, model = C.AdaptiveDenoise(), C.Model('svdlut_ppr10k_c')
            track, face = C.FaceTrack(), None
            contexts = []
            for i, frame in enumerate(frames):
                if i % C.FACE_EVERY == 0:
                    face = track.update(C.face_of(frame))
                ctx = {'face': face}
                x = pre(frame.astype(np.float32)/255, ctx)
                t = model.torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1)))[None]
                with model.torch.inference_mode():
                    params = model.e._smooth(model.e._predict(t), model.ema)
                    result = model.e._transform(t, params)
                raw[i] = result[0].numpy().transpose(1,2,0)
                contexts.append(ctx)
                print(f'  input {i+1}/{n}', flush=True)
            del frames, pre, model
            images, noises = process_cached(raw, contexts, NAMES)
            reports[take] = save_outputs(take, stock, face, images, noises)
            retained[take] = (raw, contexts, stock, face, images, noises)
        ranked, scores = choose(reports)
        best = next(n for n in ranked if n not in ('Maf', 'face01'))
        for take, (raw, contexts, stock, face, images, noises) in retained.items():
            print(f'{take}: combination {best}', flush=True)
            # Face-only lift combined with the selected non-face setting.
            pipeline = stages(best)
            pipeline[2 if best not in ('guided1', 'guided115') else 3] = C.FaceTone(target=.45, max_gain=2., min_gain=1., global_share=0.)
            previous, values = None, []
            for i, ctx in enumerate(contexts):
                x = np.maximum(raw[i], 0) if best == 'unclamped' else np.clip(raw[i], 0, 1)
                for stage in pipeline:
                    x = stage(x, dict(ctx))
                img = to_u8(x)
                y = img @ C.LUMA
                if previous is not None:
                    values.append(C.frame_noise(previous, y))
                previous = y
            images['R1_best'] = img
            noises['R1_best'] = round(float(np.mean(values)), 3)
            reports[take] = save_outputs(take, stock, face, images, noises)
        summary(reports, ranked, scores, best)
    print('Top candidates:', ranked[:3], flush=True)
    print(ROOT/'round1'/'summary.md', flush=True)
