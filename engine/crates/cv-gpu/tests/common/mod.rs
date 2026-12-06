//! Helpers shared by the integration tests. They need `ffmpeg`, `cjpeg` and `glslc` on the machine.
#![allow(dead_code)] // each test binary uses a subset

use std::path::PathBuf;
use std::process::Command;

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Values beyond [0, 1] on purpose: the converters must clip.
pub fn noise(w: u32, h: u32, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..w * h * 3).map(|_| r.next() * 1.3 - 0.15).collect()
}

pub fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mse = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum::<f64>() / a.len() as f64;
    if mse == 0.0 { 99.0 } else { 10.0 * (255.0f64 * 255.0 / mse).log10() }
}

pub fn run(cmd: &str, args: &[&str]) {
    let out = Command::new(cmd).args(args).output().unwrap_or_else(|e| panic!("{cmd} must be installed: {e}"));
    assert!(out.status.success(), "{cmd} {args:?}: {}", String::from_utf8_lossy(&out.stderr));
}

pub fn ffmpeg(args: &[&str]) {
    let mut all = vec!["-v", "error", "-y"];
    all.extend(args);
    run("ffmpeg", &all);
}

pub fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("cv-gpu-test-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

/// A 1080p gradient JPEG with the camera's sampling (Y 2x1, Cb/Cr 1x1; ffmpeg's own encoder writes 2x2/1x2) and
/// libjpeg's standard Huffman tables (Y: DC 0 / AC 0, Cb and Cr: DC 1 / AC 1).
pub fn gradient_mjpeg(name: &str) -> PathBuf {
    let ppm = scratch(&format!("{name}.ppm"));
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "gradients=size=1920x1080:rate=30:seed=4:speed=0.02:nb_colors=5",
        "-frames:v",
        "1",
        "-pix_fmt",
        "rgb24",
        "-f",
        "image2",
        "-c:v",
        "ppm",
        ppm.to_str().unwrap(),
    ]);
    let jpg = scratch(name);
    run("cjpeg", &["-sample", "2x1", "-quality", "90", "-outfile", jpg.to_str().unwrap(), ppm.to_str().unwrap()]);
    jpg
}

/// Compile a GLSL compute shader to SPIR-V words.
pub fn compile_compute(name: &str, glsl: &str) -> Vec<u32> {
    let src = scratch(&format!("{name}.comp"));
    let spv = scratch(&format!("{name}.spv"));
    std::fs::write(&src, glsl).unwrap();
    run(
        "glslc",
        &["-fshader-stage=compute", "--target-env=vulkan1.3", "-O", src.to_str().unwrap(), "-o", spv.to_str().unwrap()],
    );
    cv_gpu::spirv_words(&std::fs::read(&spv).unwrap())
}
