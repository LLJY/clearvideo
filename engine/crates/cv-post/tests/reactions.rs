//! Synthetic-only comparison against bench/reactions.py, on every fused output/background variant. The atlas and
//! transient arrays live in ~/.cache/clearvideo, never in the repository. Generate the atlas before this test.
mod common;

use cv_gpu::{Gpu, PackOut, Rgb8Out, YuyvOut, download_rgb, upload_rgb};
use cv_post::{
    Background, FACE_SLOTS, Fill, GTAB_LEN, HEIGHT, LTAB_LEN, Mask, PostChain, PostParams, Reaction, ReactionKind,
    WIDTH,
};
use serde_json::json;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const KINDS: [(ReactionKind, &str); 8] = [
    (ReactionKind::ThumbsUp, "thumbs_up"),
    (ReactionKind::ThumbsDown, "thumbs_down"),
    (ReactionKind::Fireworks, "fireworks"),
    (ReactionKind::Rain, "rain"),
    (ReactionKind::Balloons, "balloons"),
    (ReactionKind::Confetti, "confetti"),
    (ReactionKind::Hearts, "hearts"),
    (ReactionKind::Lasers, "lasers"),
];

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_floats(path: &Path, floats: &[f32]) {
    let mut file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    for v in floats {
        file.write_all(&v.to_le_bytes()).unwrap();
    }
}

/// Match the GPU loader's C3 precedence, including stopping on an existing but invalid/unreadable candidate.
fn oracle_atlas(home: &Path) -> PathBuf {
    let candidates = [
        std::env::var_os("CLEARVIDEO_REACTIONS_ATLAS").map(PathBuf::from),
        Some(PathBuf::from("/usr/share/clearvideo/reactions.atlas")),
        Some(home.join(".cache/clearvideo/reactions.atlas")),
    ];
    for path in candidates.into_iter().flatten() {
        match std::fs::metadata(&path) {
            Ok(_) => return path,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => panic!("cannot resolve reaction oracle atlas {}: {e}", path.display()),
        }
    }
    panic!("reaction oracle atlas not found; generate it with engine/setup/emoji_atlas.py");
}

#[test]
fn all_reactions_match_numpy_in_all_final_outputs() {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap());
    let atlas = oracle_atlas(&home);
    let root = Scratch(home.join(format!(".cache/clearvideo/reaction-test-{}", std::process::id())));
    std::fs::create_dir_all(&root.0).unwrap();
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").join("bench/reactions.py");
    let mut oracle = Command::new("systemd-run")
        .args([
            "--user",
            "--scope",
            "--quiet",
            "-p",
            "MemoryMax=12G",
            "-p",
            "MemorySwapMax=0",
            "--",
            "nice",
            "-n",
            "15",
            "env",
            "OMP_NUM_THREADS=6",
        ])
        .arg(home.join(".cache/clearvideo/venv/bin/python"))
        .arg(script)
        .arg("compare-server")
        .arg(&root.0)
        .arg("--atlas")
        .arg(&atlas)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let mut send = oracle.stdin.take().unwrap();
    let mut replies = BufReader::new(oracle.stdout.take().unwrap());
    let mut ready = String::new();
    let read = replies.read_line(&mut ready).unwrap();
    assert!(
        read > 0 && ready.trim() == "atlas ready",
        "reaction oracle could not load atlas {}; see its stderr",
        atlas.display()
    );
    let gpu = Gpu::new().unwrap();
    let mut chain = PostChain::new(&gpu).unwrap();
    chain.reactions_available().expect("generate reactions.atlas with engine/setup/emoji_atlas.py");
    let rgb: Vec<f32> = (0..(WIDTH * HEIGHT * 3))
        .map(|i| 0.12 + 0.68 * ((i / 3 % WIDTH) as f32 / WIDTH as f32) + (i % 3) as f32 * 0.03)
        .collect();
    let input = upload_rgb(&gpu, &rgb, WIDTH, HEIGHT).unwrap();
    let picture = upload_rgb(&gpu, &rgb.iter().map(|x| 0.95 - x).collect::<Vec<_>>(), WIDTH, HEIGHT).unwrap();
    let mask = common::ellipse_mask(&gpu, 0.0);
    let gtab = vec![0.0; GTAB_LEN];
    let ltab: Vec<f32> = (0..LTAB_LEN).map(|i| (i % 33) as f32 / 80.0).collect();
    let mut yuyv = YuyvOut::new(&gpu, WIDTH, HEIGHT).unwrap();
    let mut rgb8 = Rgb8Out::new(&gpu, WIDTH, HEIGHT).unwrap();
    let mut minima = [999.0_f64; 3];
    let mut comparisons = 0;
    for mode in 0..3 {
        let p = PostParams {
            gtab: &gtab,
            ltab: &ltab,
            bias: [0.04, 0.08, 0.12],
            faces: [None; FACE_SLOTS],
            sigma: 0.004,
            scene_p95: 0.8,
            background: (mode != 0).then_some(Background {
                fill: if mode == 1 { Fill::Blur } else { Fill::Image(&picture) },
                blur: 0,
                mask: Some(Mask { image: &mask, frame: 0, age: 0 }),
                previous: None,
                flow: None,
                frame: 0,
                ts_ns: 0,
            }),
        };
        chain.reset();
        let base = download_rgb(&gpu, chain.run(&gpu, &input, &p).unwrap()).unwrap();
        write_floats(&root.0.join("base.f32"), &base);
        for (kind, name) in KINDS {
            for age in [0.35, 1.2, 2.25] {
                for n in 1..=2 {
                    let effects = [
                        Reaction { kind, anchor_px: [960.25, 740.5], age_s: age, seed: 0x12345678 },
                        Reaction { kind: ReactionKind::Hearts, anchor_px: [1030.0, 700.0], age_s: age + 0.1, seed: 91 },
                    ];
                    let parameters = [
                        json!({"kind": name, "anchor_px": effects[0].anchor_px, "age_s": age, "seed": effects[0].seed}),
                        json!({"kind": "hearts", "anchor_px": effects[1].anchor_px, "age_s": effects[1].age_s, "seed": 91}),
                    ];
                    chain.reset();
                    chain.set_reactions(&effects[..n]).unwrap();
                    let image = download_rgb(&gpu, chain.run(&gpu, &input, &p).unwrap()).unwrap();
                    write_floats(&root.0.join("gpu.f32"), &image);
                    chain.reset();
                    chain.set_reactions(&effects[..n]).unwrap();
                    let out = PackOut::Rgb8(&mut rgb8);
                    chain.run_packed(&gpu, &input, &p, &out).unwrap();
                    std::fs::write(root.0.join("gpu.rgb"), out.packed()).unwrap();
                    chain.reset();
                    chain.set_reactions(&effects[..n]).unwrap();
                    let out = PackOut::Yuyv(&mut yuyv);
                    chain.run_packed(&gpu, &input, &p, &out).unwrap();
                    std::fs::write(root.0.join("gpu.yuyv"), out.packed()).unwrap();
                    writeln!(send, "{}", serde_json::to_string(&parameters[..n]).unwrap()).unwrap();
                    send.flush().unwrap();
                    let mut line = String::new();
                    assert!(replies.read_line(&mut line).unwrap() > 0, "oracle exited");
                    let result: serde_json::Value = serde_json::from_str(&line).unwrap();
                    for (i, output) in ["image", "rgb24", "yuyv"].into_iter().enumerate() {
                        let db = result[output].as_f64().unwrap();
                        minima[i] = minima[i].min(db);
                        assert!(db >= 72.0, "mode {mode}, {name}, age {age}, {n} effects, {output}: {db} dB");
                    }
                    comparisons += 1;
                }
            }
        }
        // Empty, expired and negative ages return to the original shader, bit-for-bit (including the background).
        for effects in [
            vec![],
            vec![Reaction { kind: ReactionKind::ThumbsUp, anchor_px: [960.0, 740.0], age_s: 2.5, seed: 1 }],
            vec![Reaction { kind: ReactionKind::Rain, anchor_px: [0.0; 2], age_s: -0.1, seed: 3 }],
        ] {
            chain.reset();
            chain.set_reactions(&effects).unwrap();
            assert_eq!(download_rgb(&gpu, chain.run(&gpu, &input, &p).unwrap()).unwrap(), base);
        }
    }
    drop(send);
    assert!(oracle.wait().unwrap().success());
    println!("{comparisons} synthetic cases, minimum PSNR image/RGB24/YUYV: {minima:.3?} dB");
}

/// Run alone under the hardware lock: --test reactions reaction_gpu_time_at_1080p -- --ignored --nocapture --test-threads=1.
/// Paired active/inactive final-pass timestamps isolate the incremental GPU cost without changing clocks.
#[test]
#[ignore = "opt-in isolated GPU timing; run alone under the hardware lock"]
fn reaction_gpu_time_at_1080p() {
    let gpu = Gpu::new().unwrap();
    let mut chain = PostChain::new(&gpu).unwrap();
    chain.reactions_available().unwrap();
    let rgb = vec![0.35; (WIDTH * HEIGHT * 3) as usize];
    let input = upload_rgb(&gpu, &rgb, WIDTH, HEIGHT).unwrap();
    let gtab = vec![0.0; GTAB_LEN];
    let ltab = vec![0.0; LTAB_LEN];
    let p = PostParams {
        gtab: &gtab,
        ltab: &ltab,
        bias: [0.25, 0.4, 0.6],
        faces: [None; FACE_SLOTS],
        sigma: 0.004,
        scene_p95: 0.8,
        background: None,
    };
    let mut yuyv = YuyvOut::new(&gpu, WIDTH, HEIGHT).unwrap();
    let out = PackOut::Yuyv(&mut yuyv);
    let mut worst_p50 = [f32::NEG_INFINITY; 2];
    let mut worst_max = [f32::NEG_INFINITY; 2];
    for n in 1..=2 {
        for (kind, name) in KINDS {
            let effects = [Reaction { kind, anchor_px: [960.0, 740.0], age_s: 1.2, seed: 17 }; 2];
            let mut pair = |i: usize| {
                let mut times = [0.0; 2];
                // Alternate ordering to avoid consistently giving one path the warmer/faster clocks.
                for j in 0..2 {
                    let active = (i + j) % 2;
                    chain.set_reactions(if active == 1 { &effects[..n] } else { &[] }).unwrap();
                    chain.run_packed(&gpu, &input, &p, &out).unwrap();
                    times[active] = chain.timings().sharpen;
                }
                times[1] - times[0]
            };
            for i in 0..16 {
                pair(i);
            }
            let mut incremental: [f32; 32] = std::array::from_fn(pair);
            incremental.sort_by(f32::total_cmp);
            let p50 = (incremental[15] + incremental[16]) * 0.5;
            let max = incremental[31];
            worst_p50[n - 1] = worst_p50[n - 1].max(p50);
            worst_max[n - 1] = worst_max[n - 1].max(max);
            println!("{n} {name}: incremental reactions GPU p50 {p50:.3} ms, max {max:.3} ms (32 interleaved pairs)");
            assert!(max <= 1.0, "{n} {name}: incremental max {max} ms exceeds 1 ms");
        }
    }
    println!("worst incremental GPU ms one/two active: p50 {worst_p50:.3?}, max {worst_max:.3?}");
}
