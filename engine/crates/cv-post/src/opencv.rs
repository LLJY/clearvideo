//! Exact CPU ports of the two OpenCV pieces FaceTone's mask needs: the filled `cv2.ellipse` rasterizer
//! (`EllipseEx` -> `ellipse2Poly` -> `FillConvexPoly` with `Line2` outlines, LINE_8, fixed point XY_SHIFT 16, from
//! modules/imgproc/src/drawing.cpp) and `getGaussianKernel` with the `GaussianBlur` kernel size rule
//! (smooth.dispatch.cpp). Both run only when the face box changes, on the 1/8-resolution mask.

const XY_SHIFT: u32 = 16;
const XY_ONE: i64 = 1 << XY_SHIFT;
const HALF: i64 = XY_ONE >> 1;
/// ellipse2Poly's points for a full ellipse at its smallest step (5 degrees): 0, 5, ..., 360.
const MAX_POINTS: usize = 360 / 5 + 1;

/// drawing.cpp `SinTable`: sin of whole degrees 0..=450 as OpenCV's float literals (cos(a) = SinTable[450 - a]),
/// verbatim: their exact digits are what OpenCV rounds the ellipse vertices from.
#[rustfmt::skip]
#[allow(clippy::excessive_precision, clippy::approx_constant)]
static SIN_TABLE: [f32; 451] = [
    0.0000000, 0.0174524, 0.0348995, 0.0523360, 0.0697565, 0.0871557, 0.1045285, 0.1218693, 0.1391731, 0.1564345,
    0.1736482, 0.1908090, 0.2079117, 0.2249511, 0.2419219, 0.2588190, 0.2756374, 0.2923717, 0.3090170, 0.3255682,
    0.3420201, 0.3583679, 0.3746066, 0.3907311, 0.4067366, 0.4226183, 0.4383711, 0.4539905, 0.4694716, 0.4848096,
    0.5000000, 0.5150381, 0.5299193, 0.5446390, 0.5591929, 0.5735764, 0.5877853, 0.6018150, 0.6156615, 0.6293204,
    0.6427876, 0.6560590, 0.6691306, 0.6819984, 0.6946584, 0.7071068, 0.7193398, 0.7313537, 0.7431448, 0.7547096,
    0.7660444, 0.7771460, 0.7880108, 0.7986355, 0.8090170, 0.8191520, 0.8290376, 0.8386706, 0.8480481, 0.8571673,
    0.8660254, 0.8746197, 0.8829476, 0.8910065, 0.8987940, 0.9063078, 0.9135455, 0.9205049, 0.9271839, 0.9335804,
    0.9396926, 0.9455186, 0.9510565, 0.9563048, 0.9612617, 0.9659258, 0.9702957, 0.9743701, 0.9781476, 0.9816272,
    0.9848078, 0.9876883, 0.9902681, 0.9925462, 0.9945219, 0.9961947, 0.9975641, 0.9986295, 0.9993908, 0.9998477,
    1.0000000, 0.9998477, 0.9993908, 0.9986295, 0.9975641, 0.9961947, 0.9945219, 0.9925462, 0.9902681, 0.9876883,
    0.9848078, 0.9816272, 0.9781476, 0.9743701, 0.9702957, 0.9659258, 0.9612617, 0.9563048, 0.9510565, 0.9455186,
    0.9396926, 0.9335804, 0.9271839, 0.9205049, 0.9135455, 0.9063078, 0.8987940, 0.8910065, 0.8829476, 0.8746197,
    0.8660254, 0.8571673, 0.8480481, 0.8386706, 0.8290376, 0.8191520, 0.8090170, 0.7986355, 0.7880108, 0.7771460,
    0.7660444, 0.7547096, 0.7431448, 0.7313537, 0.7193398, 0.7071068, 0.6946584, 0.6819984, 0.6691306, 0.6560590,
    0.6427876, 0.6293204, 0.6156615, 0.6018150, 0.5877853, 0.5735764, 0.5591929, 0.5446390, 0.5299193, 0.5150381,
    0.5000000, 0.4848096, 0.4694716, 0.4539905, 0.4383711, 0.4226183, 0.4067366, 0.3907311, 0.3746066, 0.3583679,
    0.3420201, 0.3255682, 0.3090170, 0.2923717, 0.2756374, 0.2588190, 0.2419219, 0.2249511, 0.2079117, 0.1908090,
    0.1736482, 0.1564345, 0.1391731, 0.1218693, 0.1045285, 0.0871557, 0.0697565, 0.0523360, 0.0348995, 0.0174524,
    0.0000000, -0.0174524, -0.0348995, -0.0523360, -0.0697565, -0.0871557, -0.1045285, -0.1218693, -0.1391731, -0.1564345,
    -0.1736482, -0.1908090, -0.2079117, -0.2249511, -0.2419219, -0.2588190, -0.2756374, -0.2923717, -0.3090170, -0.3255682,
    -0.3420201, -0.3583679, -0.3746066, -0.3907311, -0.4067366, -0.4226183, -0.4383711, -0.4539905, -0.4694716, -0.4848096,
    -0.5000000, -0.5150381, -0.5299193, -0.5446390, -0.5591929, -0.5735764, -0.5877853, -0.6018150, -0.6156615, -0.6293204,
    -0.6427876, -0.6560590, -0.6691306, -0.6819984, -0.6946584, -0.7071068, -0.7193398, -0.7313537, -0.7431448, -0.7547096,
    -0.7660444, -0.7771460, -0.7880108, -0.7986355, -0.8090170, -0.8191520, -0.8290376, -0.8386706, -0.8480481, -0.8571673,
    -0.8660254, -0.8746197, -0.8829476, -0.8910065, -0.8987940, -0.9063078, -0.9135455, -0.9205049, -0.9271839, -0.9335804,
    -0.9396926, -0.9455186, -0.9510565, -0.9563048, -0.9612617, -0.9659258, -0.9702957, -0.9743701, -0.9781476, -0.9816272,
    -0.9848078, -0.9876883, -0.9902681, -0.9925462, -0.9945219, -0.9961947, -0.9975641, -0.9986295, -0.9993908, -0.9998477,
    -1.0000000, -0.9998477, -0.9993908, -0.9986295, -0.9975641, -0.9961947, -0.9945219, -0.9925462, -0.9902681, -0.9876883,
    -0.9848078, -0.9816272, -0.9781476, -0.9743701, -0.9702957, -0.9659258, -0.9612617, -0.9563048, -0.9510565, -0.9455186,
    -0.9396926, -0.9335804, -0.9271839, -0.9205049, -0.9135455, -0.9063078, -0.8987940, -0.8910065, -0.8829476, -0.8746197,
    -0.8660254, -0.8571673, -0.8480481, -0.8386706, -0.8290376, -0.8191520, -0.8090170, -0.7986355, -0.7880108, -0.7771460,
    -0.7660444, -0.7547096, -0.7431448, -0.7313537, -0.7193398, -0.7071068, -0.6946584, -0.6819984, -0.6691306, -0.6560590,
    -0.6427876, -0.6293204, -0.6156615, -0.6018150, -0.5877853, -0.5735764, -0.5591929, -0.5446390, -0.5299193, -0.5150381,
    -0.5000000, -0.4848096, -0.4694716, -0.4539905, -0.4383711, -0.4226183, -0.4067366, -0.3907311, -0.3746066, -0.3583679,
    -0.3420201, -0.3255682, -0.3090170, -0.2923717, -0.2756374, -0.2588190, -0.2419219, -0.2249511, -0.2079117, -0.1908090,
    -0.1736482, -0.1564345, -0.1391731, -0.1218693, -0.1045285, -0.0871557, -0.0697565, -0.0523360, -0.0348995, -0.0174524,
    -0.0000000, 0.0174524, 0.0348995, 0.0523360, 0.0697565, 0.0871557, 0.1045285, 0.1218693, 0.1391731, 0.1564345,
    0.1736482, 0.1908090, 0.2079117, 0.2249511, 0.2419219, 0.2588190, 0.2756374, 0.2923717, 0.3090170, 0.3255682,
    0.3420201, 0.3583679, 0.3746066, 0.3907311, 0.4067366, 0.4226183, 0.4383711, 0.4539905, 0.4694716, 0.4848096,
    0.5000000, 0.5150381, 0.5299193, 0.5446390, 0.5591929, 0.5735764, 0.5877853, 0.6018150, 0.6156615, 0.6293204,
    0.6427876, 0.6560590, 0.6691306, 0.6819984, 0.6946584, 0.7071068, 0.7193398, 0.7313537, 0.7431448, 0.7547096,
    0.7660444, 0.7771460, 0.7880108, 0.7986355, 0.8090170, 0.8191520, 0.8290376, 0.8386706, 0.8480481, 0.8571673,
    0.8660254, 0.8746197, 0.8829476, 0.8910065, 0.8987940, 0.9063078, 0.9135455, 0.9205049, 0.9271839, 0.9335804,
    0.9396926, 0.9455186, 0.9510565, 0.9563048, 0.9612617, 0.9659258, 0.9702957, 0.9743701, 0.9781476, 0.9816272,
    0.9848078, 0.9876883, 0.9902681, 0.9925462, 0.9945219, 0.9961947, 0.9975641, 0.9986295, 0.9993908, 0.9998477,
    1.0000000,
];

/// `cvRound` (lrint in the default rounding mode: ties to even).
fn cv_round(v: f64) -> i64 {
    v.round_ties_even() as i64
}

/// `cv2.ellipse(img, center, axes, 0, 0, 360, color, thickness=-1)` (LINE_8, shift 0) on a `w x h` image: calls
/// `span(y, x0, x1)` for every run of covered pixels, `x0 <= x1` inclusive, all inside the image. Runs may repeat
/// pixels (outline and fill overlap), as OpenCV writes them more than once.
pub(crate) fn fill_ellipse(
    w: i64,
    h: i64,
    center: (i64, i64),
    axes: (i64, i64),
    mut span: impl FnMut(usize, usize, usize),
) {
    // cv::ellipse: integer centre and axes to fixed point.
    let c = (center.0 << XY_SHIFT, center.1 << XY_SHIFT);
    let a = (axes.0.abs() << XY_SHIFT, axes.1.abs() << XY_SHIFT);

    // EllipseEx: the polygon step from the larger axis, ellipse2Poly (angle 0, arc 0..360), fixed-point vertices.
    let d = (a.0.max(a.1) + HALF) >> XY_SHIFT;
    let delta = if d < 3 {
        90
    } else if d < 10 {
        30
    } else if d < 15 {
        18
    } else {
        5
    };
    let (alpha, beta) = (SIN_TABLE[450] as f64, SIN_TABLE[0] as f64); // cos 0, sin 0
    let mut v = [(0i64, 0i64); MAX_POINTS];
    let mut n = 0;
    let mut i = 0;
    while i < 360 + delta {
        let angle = i.min(360);
        let x = a.0 as f64 * SIN_TABLE[450 - angle] as f64;
        let y = a.1 as f64 * SIN_TABLE[angle] as f64;
        let px = c.0 as f64 + x * alpha - y * beta;
        let py = c.1 as f64 + x * beta + y * alpha;
        let mut q = (cv_round(px / XY_ONE as f64) << XY_SHIFT, cv_round(py / XY_ONE as f64) << XY_SHIFT);
        q.0 += cv_round(px - q.0 as f64);
        q.1 += cv_round(py - q.1 as f64);
        if n == 0 || v[n - 1] != q {
            v[n] = q;
            n += 1;
        }
        i += delta;
    }
    if n <= 1 {
        v[0] = c;
        v[1] = c;
        n = 2;
    }
    fill_convex_poly(w, h, &v[..n], &mut span);
}

/// `FillConvexPoly` for LINE_8 and shift = XY_SHIFT: the outline with `Line2`, then the scanline fill.
fn fill_convex_poly(w: i64, h: i64, v: &[(i64, i64)], span: &mut impl FnMut(usize, usize, usize)) {
    let npts = v.len();
    let mut p0 = v[npts - 1];
    let (mut xmin, mut xmax, mut ymin, mut ymax) = (v[0].0, v[0].0, v[0].1, v[0].1);
    let mut imin = 0;
    for (i, &p) in v.iter().enumerate() {
        if p.1 < ymin {
            ymin = p.1;
            imin = i;
        }
        ymax = ymax.max(p.1);
        xmax = xmax.max(p.0);
        xmin = xmin.min(p.0);
        line2(w, h, p0, p, span);
        p0 = p;
    }
    let (xmin, xmax) = ((xmin + HALF) >> XY_SHIFT, (xmax + HALF) >> XY_SHIFT);
    let (ymin, ymax) = ((ymin + HALF) >> XY_SHIFT, (ymax + HALF) >> XY_SHIFT);
    if npts < 3 || xmax < 0 || ymax < 0 || xmin >= w || ymin >= h {
        return;
    }
    let ymax = ymax.min(h - 1);

    #[derive(Clone, Copy)]
    struct Edge {
        idx: usize,
        di: usize,
        x: i64,
        dx: i64,
        ye: i64,
    }
    let start = Edge { idx: imin, di: 1, x: -XY_ONE, dx: 0, ye: ymin };
    let mut edge = [start, Edge { di: npts - 1, ..start }];
    let mut edges = npts as i64;
    let mut y = ymin;
    loop {
        for e in &mut edge {
            if y < e.ye {
                continue;
            }
            let mut idx0 = e.idx;
            let mut idx = (idx0 + e.di) % npts;
            // `for (; edges-- > 0; )`: the counter drops below zero once every edge is used.
            loop {
                let more = edges > 0;
                edges -= 1;
                if !more {
                    break;
                }
                let ty = (v[idx].1 + HALF) >> XY_SHIFT;
                if ty > y {
                    let (xs, xe) = (v[idx0].0, v[idx].0);
                    e.ye = ty;
                    e.dx = ((xe - xs) * 2 + (ty - y)) / (2 * (ty - y));
                    e.x = xs;
                    e.idx = idx;
                    break;
                }
                idx0 = idx;
                idx = (idx + e.di) % npts;
            }
        }
        if edges < 0 {
            break;
        }
        if y >= 0 {
            let (l, r) = if edge[0].x > edge[1].x { (1, 0) } else { (0, 1) };
            let x1 = (edge[l].x + HALF) >> XY_SHIFT;
            let x2 = (edge[r].x + HALF) >> XY_SHIFT;
            if x2 >= 0 && x1 < w {
                let (x1, x2) = (x1.max(0), x2.min(w - 1));
                if x1 <= x2 {
                    span(y as usize, x1 as usize, x2 as usize);
                }
            }
        }
        edge[0].x += edge[0].dx;
        edge[1].x += edge[1].dx;
        y += 1;
        if y > ymax {
            break;
        }
    }
}

/// `Line2`: a fixed-point line, one pixel per step along the major axis.
fn line2(w: i64, h: i64, mut p1: (i64, i64), mut p2: (i64, i64), span: &mut impl FnMut(usize, usize, usize)) {
    if !clip_line((w << XY_SHIFT, h << XY_SHIFT), &mut p1, &mut p2) {
        return;
    }
    let mut put = |x: i64, y: i64| {
        if 0 <= x && x < w && 0 <= y && y < h {
            span(y as usize, x as usize, x as usize);
        }
    };
    let (dx, dy) = (p2.0 - p1.0, p2.1 - p1.1);
    let (ax, ay) = (dx.abs(), dy.abs());
    let (x_step, y_step, mut ecount);
    if ax > ay {
        if dx < 0 {
            std::mem::swap(&mut p1, &mut p2);
        }
        let dy = if dx < 0 { -dy } else { dy };
        x_step = XY_ONE;
        y_step = dy * XY_ONE / (ax | 1);
        ecount = (p2.0 - p1.0) >> XY_SHIFT;
    } else {
        if dy < 0 {
            std::mem::swap(&mut p1, &mut p2);
        }
        let dx = if dy < 0 { -dx } else { dx };
        x_step = dx * XY_ONE / (ay | 1);
        y_step = XY_ONE;
        ecount = (p2.1 - p1.1) >> XY_SHIFT;
    }
    p1.0 += HALF;
    p1.1 += HALF;
    put((p2.0 + HALF) >> XY_SHIFT, (p2.1 + HALF) >> XY_SHIFT);
    if ax > ay {
        p1.0 >>= XY_SHIFT;
        while ecount >= 0 {
            put(p1.0, p1.1 >> XY_SHIFT);
            p1.0 += 1;
            p1.1 += y_step;
            ecount -= 1;
        }
    } else {
        p1.1 >>= XY_SHIFT;
        while ecount >= 0 {
            put(p1.0 >> XY_SHIFT, p1.1);
            p1.0 += x_step;
            p1.1 += 1;
            ecount -= 1;
        }
    }
}

/// `clipLine(Size2l, Point2l&, Point2l&)`: Cohen-Sutherland clip to `[0, size - 1]`; false if nothing is left.
fn clip_line(size: (i64, i64), p1: &mut (i64, i64), p2: &mut (i64, i64)) -> bool {
    let (right, bottom) = (size.0 - 1, size.1 - 1);
    let code =
        |p: (i64, i64)| (p.0 < 0) as i32 + (p.0 > right) as i32 * 2 + (p.1 < 0) as i32 * 4 + (p.1 > bottom) as i32 * 8;
    let (mut c1, mut c2) = (code(*p1), code(*p2));
    if (c1 & c2) == 0 && (c1 | c2) != 0 {
        if c1 & 12 != 0 {
            let a = if c1 < 8 { 0 } else { bottom };
            p1.0 += ((a - p1.1) as f64 * (p2.0 - p1.0) as f64 / (p2.1 - p1.1) as f64) as i64;
            p1.1 = a;
            c1 = (p1.0 < 0) as i32 + (p1.0 > right) as i32 * 2;
        }
        if c2 & 12 != 0 {
            let a = if c2 < 8 { 0 } else { bottom };
            p2.0 += ((a - p2.1) as f64 * (p2.0 - p1.0) as f64 / (p2.1 - p1.1) as f64) as i64;
            p2.1 = a;
            c2 = (p2.0 < 0) as i32 + (p2.0 > right) as i32 * 2;
        }
        if (c1 & c2) == 0 && (c1 | c2) != 0 {
            if c1 != 0 {
                let a = if c1 == 1 { 0 } else { right };
                p1.1 += ((a - p1.0) as f64 * (p2.1 - p1.1) as f64 / (p2.0 - p1.0) as f64) as i64;
                p1.0 = a;
                c1 = 0;
            }
            if c2 != 0 {
                let a = if c2 == 1 { 0 } else { right };
                p2.1 += ((a - p2.0) as f64 * (p2.1 - p1.1) as f64 / (p2.0 - p1.0) as f64) as i64;
                p2.0 = a;
                c2 = 0;
            }
        }
    }
    (c1 | c2) == 0
}

/// Kernel size `cv2.GaussianBlur(src, (0, 0), sigma)` picks for a float image: `cvRound(sigma * 4 * 2 + 1) | 1`.
pub(crate) fn gaussian_ksize(sigma: f64) -> usize {
    cv_round(sigma * 8.0 + 1.0) as usize | 1
}

/// `cv::getGaussianKernel(n, sigma, CV_32F)` for odd `n` and `sigma > 0` (getGaussianKernelBitExact, here in double
/// precision): calls `put(i, k_i)` for `i` in `0..n`.
pub(crate) fn gaussian_kernel(n: usize, sigma: f64, mut put: impl FnMut(usize, f32)) {
    let scale2x = -0.125 / (sigma * sigma);
    let half = (n - 1) / 2;
    let t = |i: usize| {
        let x = 2.0 * i as f64 + 1.0 - n as f64; // twice the offset from the centre
        (x * x * scale2x).exp()
    };
    let sum = 2.0 * (0..half).map(t).sum::<f64>() + 1.0;
    let mul = 1.0 / sum;
    for i in 0..half {
        let k = (t(i) * mul) as f32;
        put(i, k);
        put(n - 1 - i, k);
    }
    put(half, mul as f32);
}

#[cfg(test)]
mod tests {
    /// Pixel count and index sum of `cv2.ellipse(m, c, a, 0, 0, 360, 1.0, -1)` on a 240x135 float image (OpenCV
    /// 5.1): a face-sized ellipse, one clipped by the frame corner, and the degenerate small ones.
    #[test]
    fn fill_ellipse_matches_opencv() {
        let cases = [
            ((120, 82), (29, 39), 3671, 72695930),
            ((-6, 130), (40, 25), 827, 24223608),
            ((235, 3), (2, 1), 9, 8597),
            ((50, 50), (0, 0), 1, 12050),
        ];
        for (c, a, count, sum) in cases {
            let mut m = vec![false; 240 * 135];
            super::fill_ellipse(240, 135, c, a, |y, x0, x1| m[y * 240 + x0..=y * 240 + x1].fill(true));
            let idx = || m.iter().enumerate().filter(|(_, v)| **v).map(|(i, _)| i);
            assert_eq!((idx().count(), idx().sum::<usize>()), (count, sum), "ellipse {c:?} {a:?}");
        }
    }
}
