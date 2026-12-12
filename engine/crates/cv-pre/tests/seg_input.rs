//! The person-segmentation input pass and submission B's segmentation work:
//! - `SegInput` is byte-identical to OpenCV's INTER_AREA (`cv2.resize` for a non-integer scale, `resizeArea_<uchar,
//!   float>`: float32 taps accumulated in OpenCV's order, rounded half to even), ported to the CPU here, of the u8
//!   values `trunc(clip(v, 0, 1) * 255 + 0.5)`, on values that hit the clip and flat areas whose sums land on ties;
//! - a `PreChain` given segmentation work outputs exactly what it outputs without (the background never touches the
//!   enhancement), on the first frame and later ones; its input is the pass on that output, and the mask upload
//!   lands in the image as the host wrote it.

mod common;

use common::{H, TAKES, W, download, golden};
use cv_gpu::{Decoder, Fmt, Gpu, Mem, download_rgb, upload_rgb};
use cv_pre::{FACE_BYTES, PreChain, SEG_H, SEG_INPUT_BYTES, SEG_W, SegInput, SegWork};
use half::f16;

/// OpenCV's `computeResizeAreaTab` (cv::resize's scale `1 / (dsize / ssize)`): per output index its (source, weight)
/// taps in order.
fn taps(ssize: usize, dsize: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = 1.0 / (dsize as f64 / ssize as f64);
    (0..dsize)
        .map(|d| {
            let fs1 = d as f64 * scale;
            let fs2 = fs1 + scale;
            let cell = scale.min(ssize as f64 - fs1);
            let s2 = (fs2.floor() as usize).min(ssize - 1);
            let s1 = (fs1.ceil() as usize).min(s2);
            let mut t = Vec::new();
            if s1 as f64 - fs1 > 1e-3 {
                t.push((s1 - 1, ((s1 as f64 - fs1) / cell) as f32));
            }
            t.extend((s1..s2).map(|s| (s, (1.0 / cell) as f32)));
            if fs2 - s2 as f64 > 1e-3 {
                t.push((s2, ((fs2 - s2 as f64).min(1.0).min(cell) / cell) as f32));
            }
            t
        })
        .collect()
}

/// `cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_AREA)` of an rgb24 image, as `resizeArea_<uchar, float>` computes
/// it: per source row of an output row's taps, buf = sum of u8 * alpha over the output column's taps (float32, in
/// order), then sum += beta * buf; `cvRound` (half to even) and saturation.
fn inter_area(rgb: &[u8], w: usize, h: usize, dw: usize, dh: usize) -> Vec<u8> {
    let (xt, yt) = (taps(w, dw), taps(h, dh));
    let mut out = vec![0u8; dw * dh * 3];
    for (dy, ytaps) in yt.iter().enumerate() {
        let mut sum = vec![0f32; dw * 3];
        for &(sy, beta) in ytaps {
            for (dx, xtaps) in xt.iter().enumerate() {
                for c in 0..3 {
                    let mut buf = 0f32;
                    for &(sx, alpha) in xtaps {
                        buf += rgb[(sy * w + sx) * 3 + c] as f32 * alpha;
                    }
                    sum[dx * 3 + c] += beta * buf;
                }
            }
        }
        for (o, s) in out[dy * dw * 3..][..dw * 3].iter_mut().zip(&sum) {
            *o = s.round_ties_even().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// The pass's u8 value of a working-image value.
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// The RGB of RGBX rows; every X must be 255.
fn rgb_of(rgbx: &[u8]) -> Vec<u8> {
    assert!(rgbx.as_chunks::<4>().0.iter().all(|p| p[3] == 255), "the X bytes must be 255");
    rgbx.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect()
}

fn first_difference(got: &[u8], want: &[u8]) -> Option<(usize, u8, u8)> {
    got.iter().zip(want).enumerate().find(|(_, (a, b))| a != b).map(|(i, (a, b))| (i, *a, *b))
}

#[test]
fn seg_input_is_opencv_inter_area_of_the_u8_values() {
    let gpu = Gpu::new().unwrap();
    // Checkerboard 64 px tiles: flat tiles of k / 255 (whole sums whose float32 error decides the rounding), and
    // tiles of noise over [-0.1, 1.1] (clipped at both ends).
    let mut state = 0x2545_f491u32;
    let mut noise = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1u32 << 24) as f32 * 1.2 - 0.1
    };
    let (w, h) = (W as usize, H as usize);
    let mut values = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let (tx, ty) = (x / 64, y / 64);
            for c in 0..3 {
                let v = if (tx + ty) % 2 == 0 { ((tx * 7 + ty * 13 + c * 5) % 256) as f32 / 255.0 } else { noise() };
                values.push(f16::from_f32(v).to_f32());
            }
        }
    }
    let img = upload_rgb(&gpu, &values, W, H).unwrap();
    let pass = SegInput::new(&gpu, W, H).unwrap();
    let mut out = gpu.buffer(SEG_INPUT_BYTES, Mem::Readback).unwrap();
    let mut cmd = gpu.begin().unwrap();
    pass.record(&mut cmd, &img, &out).unwrap();
    cmd.submit_wait().unwrap();
    let got = rgb_of(out.mapped());
    let u8s: Vec<u8> = values.iter().map(|&v| to_u8(v)).collect();
    let want = inter_area(&u8s, w, h, SEG_W as usize, SEG_H as usize);
    assert_eq!(first_difference(&got, &want), None, "(byte, GPU, cv2 port)");
}

#[test]
fn segmentation_work_leaves_the_pre_chain_output_unchanged() {
    let g = golden(TAKES[0]);
    let packets = g.packets();
    let gpu = Gpu::new().unwrap();
    let mut dec = Decoder::new(&gpu, W, H).unwrap();
    let (mut plain, mut seg) = (PreChain::new(&gpu).unwrap(), PreChain::new(&gpu).unwrap());
    let face = gpu.buffer(FACE_BYTES, Mem::Readback).unwrap();
    let mut input = gpu.buffer(SEG_INPUT_BYTES, Mem::Readback).unwrap();
    let mut alpha = gpu.buffer((SEG_W * SEG_H) as usize, Mem::Upload).unwrap();
    let mask = gpu.image(SEG_W, SEG_H, Fmt::R8u).unwrap();
    for (i, pkt) in packets.iter().take(6).enumerate() {
        let img = dec.decode(&gpu, pkt).unwrap();
        let want = download_rgb(&gpu, plain.run(&gpu, img, Some(&face)).unwrap().image).unwrap();
        for (k, a) in alpha.mapped_mut().iter_mut().enumerate() {
            *a = (k * 7 + i * 31) as u8;
        }
        let pre = seg.submit_a(&gpu, img, Some(&face)).unwrap();
        let out =
            pre.submit_b(&gpu, SegWork { input: Some(&input), mask: Some((&alpha, &mask)), hands: None }).unwrap();
        assert_eq!(out.flow.is_some(), i > 0, "frame {i}: the flow exists from the second frame on");
        let got = download_rgb(&gpu, out.image).unwrap();
        assert!(got == want, "frame {i}: segmentation work changed the pre-chain output");
        let labels: Vec<&str> = seg.timestamps()[1].as_ref().unwrap().iter().map(|t| t.0).collect();
        assert_eq!(labels.first(), Some(&"start"));
        assert!(labels.contains(&"mask_upload") && labels.last() == Some(&"seg_input"), "frame {i}: {labels:?}");

        let u8s: Vec<u8> = got.iter().map(|&v| to_u8(v)).collect();
        let want_input = inter_area(&u8s, W as usize, H as usize, SEG_W as usize, SEG_H as usize);
        assert_eq!(first_difference(&rgb_of(input.mapped()), &want_input), None, "frame {i}: (byte, GPU, cv2 port)");
        let uploaded: Vec<u8> = download(&gpu, &mask).iter().map(|&v| v as u8).collect();
        assert!(uploaded == alpha.mapped(), "frame {i}: the mask image differs from the uploaded alpha");
    }
}
