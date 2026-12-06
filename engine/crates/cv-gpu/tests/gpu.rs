//! Needs the RADV GPU, VA-API (radeonsi JPEG decode), `ffmpeg`, `cjpeg` and `glslc` on the machine, as the engine
//! and its build do.

mod common;

use common::{compile_compute, ffmpeg, gradient_mjpeg, noise, psnr, scratch};
use cv_gpu::{Bind, Decoder, Gpu, Mem, Res, Rgb8Out, YuyvOut, download_rgb, push_u32, split_mjpeg, upload_rgb};

#[test]
fn upload_download_roundtrip() {
    let gpu = Gpu::new().unwrap();
    let (w, h) = (37, 19);
    let src = noise(w, h, 7);
    let img = upload_rgb(&gpu, &src, w, h).unwrap();
    let back = download_rgb(&gpu, &img).unwrap();
    assert_eq!(back.len(), src.len());
    for (a, b) in src.iter().zip(&back) {
        // fp16 keeps 11 significant bits.
        assert!((a - b).abs() <= a.abs().max(1.0) * 1e-3, "{a} vs {b}");
    }
}

/// `dst[i] = src[n - 1 - i] + 1`, after `spin` rounds of busy work that only slow the invocation down.
const REVERSE_ADD: &str = r#"
#version 450
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer Src { uint src[]; };
layout(std430, binding = 1) writeonly buffer Dst { uint dst[]; };
layout(push_constant) uniform P { uint n; uint spin; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= n) return;
    uint x = i;
    for (uint k = 0u; k < spin; k++) x = x * 1664525u + 1013904223u;
    // Never true for the spin counts used here, but the compiler cannot drop the loop.
    if (spin == 0xFFFFFFFFu && x == 0u) return;
    dst[i] = src[n - 1u - i] + 1u;
}
"#;

#[test]
fn dependent_dispatches_see_previous_writes() {
    // The second dispatch reads, in reverse order, what the first (slow) one writes: without the barrier after
    // each dispatch it starts while the first still runs and reads the sentinel.
    let gpu = Gpu::new().unwrap();
    let pipe = gpu
        .pipeline(&compile_compute("reverse_add", REVERSE_ADD), &[Bind::StorageBuffer, Bind::StorageBuffer], 8)
        .unwrap();
    let n = 1u32 << 20;
    let bytes = n as usize * 4;
    let mut a = gpu.buffer(bytes, Mem::Upload).unwrap();
    let mut b = gpu.buffer(bytes, Mem::Upload).unwrap();
    let mut c = gpu.buffer(bytes, Mem::Readback).unwrap();
    let sentinel = 0xDEAD_BEEFu32;
    for (k, v) in a.mapped_mut().as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *v = (k as u32 * 7).to_le_bytes();
    }
    for buf in [&mut b, &mut c] {
        buf.mapped_mut().as_chunks_mut::<4>().0.fill(sentinel.to_le_bytes());
    }
    let groups = [n.div_ceil(64), 1, 1];
    let mut cmd = gpu.begin().unwrap();
    cmd.timestamp("start");
    cmd.dispatch(&pipe, &[Res::Buffer(&a), Res::Buffer(&b)], push_u32(&[n, 2000]), groups);
    cmd.dispatch(&pipe, &[Res::Buffer(&b), Res::Buffer(&c)], push_u32(&[n, 0]), groups);
    cmd.timestamp("end");
    let t = cmd.submit_wait().unwrap();
    assert_eq!(t.len(), 2);
    assert_eq!(t[0], ("start", 0.0));
    assert!(t[1].1 > 0.0 && t[1].1 < 1000.0, "{t:?}");
    let wrong = c
        .mapped()
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .filter(|&(k, &v)| u32::from_le_bytes(v) != k as u32 * 7 + 2)
        .count();
    assert_eq!(wrong, 0, "{wrong} of {n} values did not see the first dispatch's writes");
}

#[test]
fn rgb8_output_is_clip_round_exactly() {
    let gpu = Gpu::new().unwrap();
    let (w, h) = (68, 21);
    let img = upload_rgb(&gpu, &noise(w, h, 11), w, h).unwrap();
    let want: Vec<u8> =
        download_rgb(&gpu, &img).unwrap().iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect();
    let mut out = Rgb8Out::new(&gpu, w, h).unwrap();
    let got = out.convert(&gpu, &img).unwrap();
    // f32 products of f16 inputs can land on a .5 tie either way: allow one level, require nearly all exact.
    let diff = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert!(got.iter().zip(&want).all(|(a, b)| a.abs_diff(*b) <= 1));
    assert!(diff * 1000 < want.len(), "{diff} of {} bytes differ", want.len());
}

#[test]
fn yuyv_output_matches_bt601_limited_reference() {
    let gpu = Gpu::new().unwrap();
    let (w, h) = (70usize, 21usize);
    let img = upload_rgb(&gpu, &noise(w as u32, h as u32, 5), w as u32, h as u32).unwrap();
    let rgb = download_rgb(&gpu, &img).unwrap();
    let px = |x: usize, y: usize| -> [f32; 3] { std::array::from_fn(|c| rgb[(y * w + x) * 3 + c].clamp(0.0, 1.0)) };
    let mut out = YuyvOut::new(&gpu, w as u32, h as u32).unwrap();
    let got = out.convert(&gpu, &img).unwrap().to_vec();
    assert_eq!(got.len(), w * h * 2);
    for y in 0..h {
        for p in 0..w / 2 {
            let (a, b) = (px(2 * p, y), px(2 * p + 1, y));
            let luma = |c: [f32; 3]| 16.0 + 219.0 * (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]);
            let m: [f32; 3] = std::array::from_fn(|c| 0.5 * (a[c] + b[c]));
            let cb = 128.0 + 224.0 * (-0.168736 * m[0] - 0.331264 * m[1] + 0.5 * m[2]);
            let cr = 128.0 + 224.0 * (0.5 * m[0] - 0.418688 * m[1] - 0.081312 * m[2]);
            let want = [luma(a), cb, luma(b), cr].map(|v| v.round().clamp(0.0, 255.0) as u8);
            let g = &got[(y * (w / 2) + p) * 4..][..4];
            for k in 0..4 {
                assert!(g[k].abs_diff(want[k]) <= 1, "pixel pair ({p},{y}) byte {k}: got {g:?} want {want:?}");
            }
        }
    }
}

#[test]
fn split_mjpeg_finds_every_frame() {
    let src = scratch("split.mjpeg");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=30",
        "-frames:v",
        "3",
        "-pix_fmt",
        "yuvj422p",
        "-c:v",
        "mjpeg",
        "-f",
        "mjpeg",
        src.to_str().unwrap(),
    ]);
    let data = std::fs::read(&src).unwrap();
    let frames = split_mjpeg(&data).unwrap();
    assert_eq!(frames.len(), 3);
    assert_eq!(frames.iter().map(|f| f.len()).sum::<usize>(), data.len());
    assert!(frames.iter().all(|f| f.starts_with(&[0xFF, 0xD8]) && f.ends_with(&[0xFF, 0xD9])));
}

#[test]
fn decode_matches_ffmpeg_rgb24() {
    let jpg = gradient_mjpeg("decode.mjpeg");
    let raw = scratch("decode.rgb");
    ffmpeg(&["-i", jpg.to_str().unwrap(), "-f", "rawvideo", "-pix_fmt", "rgb24", raw.to_str().unwrap()]);
    let want = std::fs::read(&raw).unwrap();

    let gpu = Gpu::new().unwrap();
    let data = std::fs::read(&jpg).unwrap();
    let mut dec = Decoder::new(&gpu, 1920, 1080).unwrap();
    let img = dec.decode(&gpu, &data).unwrap().clone();
    let mut out = Rgb8Out::new(&gpu, 1920, 1080).unwrap();
    let got = out.convert(&gpu, &img).unwrap().to_vec();
    let db = psnr(&got, &want);
    println!("decode vs ffmpeg rgb24: {db:.2} dB");
    assert!(db >= 40.0, "decode PSNR {db:.2} dB");
    // The surface is reused: a second frame decodes into the same image without leaking state.
    let again = dec.decode(&gpu, &data).unwrap().clone();
    assert_eq!(out.convert(&gpu, &again).unwrap(), got.as_slice());
}

#[test]
fn yuyv_roundtrip_through_ffmpeg() {
    let jpg = gradient_mjpeg("rt.mjpeg");
    let gpu = Gpu::new().unwrap();
    let data = std::fs::read(&jpg).unwrap();
    let mut dec = Decoder::new(&gpu, 1920, 1080).unwrap();
    let img = dec.decode(&gpu, &data).unwrap().clone();
    let input = Rgb8Out::new(&gpu, 1920, 1080).unwrap().convert(&gpu, &img).unwrap().to_vec();

    let yuyv = scratch("rt.yuyv");
    std::fs::write(&yuyv, YuyvOut::new(&gpu, 1920, 1080).unwrap().convert(&gpu, &img).unwrap()).unwrap();
    let back = scratch("rt.rgb");
    ffmpeg(&[
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuyv422",
        "-s",
        "1920x1080",
        "-i",
        yuyv.to_str().unwrap(),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        back.to_str().unwrap(),
    ]);
    let db = psnr(&std::fs::read(&back).unwrap(), &input);
    println!("YUYV round trip through ffmpeg: {db:.2} dB");
    assert!(db >= 38.0, "YUYV round trip PSNR {db:.2} dB");
}

/// Header segments up to and including the SOS: (marker, offset of its 0xFF, offset past the segment).
fn segments(d: &[u8]) -> Vec<(u8, usize, usize)> {
    let (mut out, mut i) = (Vec::new(), 2);
    loop {
        assert_eq!(d[i], 0xFF);
        let m = d[i + 1];
        let end = i + 2 + u16::from_be_bytes([d[i + 2], d[i + 3]]) as usize;
        out.push((m, i, end));
        if m == 0xDA {
            return out;
        }
        i = end;
    }
}

/// Canonical Huffman code of one DHT table (JPEG Annex C).
struct Huff {
    mincode: [i32; 17],
    maxcode: [i32; 17],
    valptr: [usize; 17],
    values: Vec<u8>,
    enc: [(u16, u8); 256],
}

impl Huff {
    /// `t` is one table of a DHT payload: class/id byte, 16 counts, values.
    fn new(t: &[u8]) -> Huff {
        let counts = &t[1..17];
        let n: usize = counts.iter().map(|&c| c as usize).sum();
        let values = t[17..17 + n].to_vec();
        let mut h = Huff { mincode: [0; 17], maxcode: [-1; 17], valptr: [0; 17], values, enc: [(0, 0); 256] };
        let (mut code, mut k) = (0i32, 0usize);
        for l in 1..=16 {
            let c = counts[l - 1] as usize;
            h.valptr[l] = k;
            h.mincode[l] = code;
            for j in 0..c {
                h.enc[h.values[k + j] as usize] = ((code + j as i32) as u16, l as u8);
            }
            code += c as i32;
            k += c;
            if c > 0 {
                h.maxcode[l] = code - 1;
            }
            code <<= 1;
        }
        h
    }

    fn decode(&self, r: &mut BitReader) -> u8 {
        let mut code = 0i32;
        for l in 1..=16 {
            code = code << 1 | r.bits(1) as i32;
            if code <= self.maxcode[l] {
                return self.values[self.valptr[l] + (code - self.mincode[l]) as usize];
            }
        }
        panic!("invalid Huffman code");
    }
}

struct BitReader<'a> {
    d: &'a [u8],
    i: usize,
    acc: u32,
    n: u32,
}

impl BitReader<'_> {
    fn bits(&mut self, count: u32) -> u32 {
        while self.n < count {
            let b = self.d[self.i];
            self.i += if b == 0xFF { 2 } else { 1 };
            self.acc = self.acc << 8 | b as u32;
            self.n += 8;
        }
        self.n -= count;
        (self.acc >> self.n) & ((1 << count) - 1)
    }
}

#[derive(Default)]
struct BitWriter {
    out: Vec<u8>,
    acc: u32,
    n: u32,
}

impl BitWriter {
    fn put(&mut self, value: u32, count: u32) {
        self.acc = self.acc << count | (value & ((1 << count) - 1));
        self.n += count;
        while self.n >= 8 {
            self.n -= 8;
            let b = (self.acc >> self.n) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0);
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            let pad = 8 - self.n;
            self.put((1 << pad) - 1, pad);
        }
        self.out
    }
}

/// Losslessly re-encode a 4:2:2 baseline JPEG (standard libjpeg tables, no restart markers) so every component
/// uses DC table 0 and AC table 1, and only those two tables are defined.
fn dc0_ac1_only(d: &[u8]) -> Vec<u8> {
    let segs = segments(d);
    let (mut dc, mut ac): ([Option<Huff>; 2], [Option<Huff>; 2]) = Default::default();
    let mut dht0_ac1 = Vec::new();
    let mut sof = &d[..0];
    for &(m, at, end) in &segs {
        let p = &d[at + 4..end];
        assert_ne!(m, 0xDD, "restart markers are not handled");
        if m == 0xC0 {
            sof = p;
        }
        if m == 0xC4 {
            let mut s = p;
            while !s.is_empty() {
                let n: usize = s[1..17].iter().map(|&c| c as usize).sum();
                let (class, id) = (s[0] >> 4, (s[0] & 15) as usize);
                if (class, id) == (0, 0) || (class, id) == (1, 1) {
                    dht0_ac1.extend_from_slice(&s[..17 + n]);
                }
                let h = Some(Huff::new(&s[..17 + n]));
                if class == 0 {
                    dc[id] = h
                } else {
                    ac[id] = h
                }
                s = &s[17 + n..];
            }
        }
    }
    let (w, h) = (u16::from_be_bytes([sof[3], sof[4]]) as usize, u16::from_be_bytes([sof[1], sof[2]]) as usize);
    let &(_, sos_at, sos_end) = segs.last().unwrap();
    let sel: Vec<(usize, usize)> =
        (0..3).map(|k| ((d[sos_at + 6 + 2 * k] >> 4) as usize, (d[sos_at + 6 + 2 * k] & 15) as usize)).collect();
    let (new_dc, new_ac) = (dc[0].as_ref().unwrap(), ac[1].as_ref().unwrap());

    let mut r = BitReader { d: &d[sos_end..], i: 0, acc: 0, n: 0 };
    let mut wr = BitWriter::default();
    let mcus = w.div_ceil(16) * h.div_ceil(8);
    for _ in 0..mcus {
        // Y Y Cb Cr
        for comp in [0, 0, 1, 2] {
            let (dct, act) = (dc[sel[comp].0].as_ref().unwrap(), ac[sel[comp].1].as_ref().unwrap());
            let s = dct.decode(&mut r);
            let (code, len) = new_dc.enc[s as usize];
            assert!(len > 0, "DC table 0 has no code for size {s}");
            wr.put(code as u32, len as u32);
            wr.put(r.bits(s as u32), s as u32);
            let mut k = 1;
            while k < 64 {
                let rs = act.decode(&mut r);
                let (code, len) = new_ac.enc[rs as usize];
                assert!(len > 0, "AC table 1 has no code for symbol {rs:#x}");
                wr.put(code as u32, len as u32);
                let (run, size) = (rs >> 4, rs & 15);
                if size == 0 && run != 15 {
                    break;
                }
                wr.put(r.bits(size as u32), size as u32);
                k += run as usize + 1;
            }
        }
    }

    let mut out = d[..2].to_vec();
    for &(m, at, end) in &segs {
        match m {
            0xC4 => {}
            0xDA => {
                out.extend([0xFF, 0xC4]);
                out.extend(((dht0_ac1.len() + 2) as u16).to_be_bytes());
                out.extend(&dht0_ac1);
                out.extend(&d[at..at + 5]);
                for k in 0..3 {
                    out.extend([d[at + 5 + 2 * k], 0x01]);
                }
                out.extend(&d[at + 11..end]);
            }
            _ => out.extend(&d[at..end]),
        }
    }
    out.extend(wr.finish());
    out.extend([0xFF, 0xD9]);
    out
}

#[test]
fn malformed_jpegs_fail_or_decode_correctly() {
    let data = std::fs::read(gradient_mjpeg("malformed.mjpeg")).unwrap();
    let gpu = Gpu::new().unwrap();
    let mut dec = Decoder::new(&gpu, 1920, 1080).unwrap();
    let mut out = Rgb8Out::new(&gpu, 1920, 1080).unwrap();
    let mut decode = |jpeg: &[u8]| -> anyhow::Result<Vec<u8>> {
        let img = dec.decode(&gpu, jpeg)?.clone();
        Ok(out.convert(&gpu, &img)?.to_vec())
    };
    let want = decode(&data).unwrap();
    let segs = segments(&data);

    // Truncated right after the SOS header, inside the scan, and just before the EOI.
    let sos_end = segs.last().unwrap().2;
    for cut in [sos_end, (sos_end + data.len()) / 2, data.len() - 1] {
        assert!(decode(&data[..cut]).is_err(), "truncated at {cut}");
        assert!(split_mjpeg(&data[..cut]).is_err(), "truncated at {cut}");
    }

    // A segment length that runs past the end of the frame, for every header segment.
    for &(m, at, _) in &segs {
        let mut d = data.clone();
        d[at + 2..at + 4].copy_from_slice(&0xFFF0u16.to_be_bytes());
        assert!(decode(&d).is_err(), "oversized {m:#04x}");
        assert!(split_mjpeg(&d).is_err(), "oversized {m:#04x}");
    }

    // `FF FF` fill bytes before a header marker and before the EOI: the same frame.
    let mut d = data.clone();
    let eoi = d.len() - 2;
    d.splice(eoi..eoi, [0xFF, 0xFF]);
    let dht = segs.iter().find(|s| s.0 == 0xC4).unwrap().1;
    d.splice(dht..dht, [0xFF, 0xFF]);
    assert_eq!(split_mjpeg(&d).unwrap(), [&d[..]]);
    assert!(decode(&d).unwrap() == want, "fill bytes changed the decode");

    // DC table 0 with AC table 1 for every component, the unused tables not defined: the same frame.
    let d = dc0_ac1_only(&data);
    assert_eq!(segments(&d).iter().filter(|s| s.0 == 0xC4).count(), 1);
    // The re-encoding itself is lossless: libjpeg (through ffmpeg) decodes both files identically.
    let ffmpeg_rgb = |name: &str, jpeg: &[u8]| {
        let (src, dst) = (scratch(name), scratch(&format!("{name}.rgb")));
        std::fs::write(&src, jpeg).unwrap();
        ffmpeg(&["-i", src.to_str().unwrap(), "-f", "rawvideo", "-pix_fmt", "rgb24", dst.to_str().unwrap()]);
        std::fs::read(&dst).unwrap()
    };
    assert!(ffmpeg_rgb("dc0_ac1.jpg", &d) == ffmpeg_rgb("orig.jpg", &data), "the DC 0 / AC 1 re-encoding is lossy");
    assert!(decode(&d).unwrap() == want, "DC 0 / AC 1 decode differs");

    // The decoder is still sound after all the failures.
    assert!(decode(&data).unwrap() == want);
}
