//! The chain's last pass (ShadowToe and Sharpen in one pass, packing the frame) against the passes it replaces: the
//! toe's own pass, the sharpen of its output and the output converters. Bit for bit on the golden frames, for the
//! image, the loopback's YUYV and offline's rgb24; each frame with its golden black point and with the toe forced on
//! and off.

mod common;

use common::{DARK, Golden, TAKES};
use cv_gpu::{Gpu, Image, PackOut, Rgb8Out, YuyvOut, download_rgb, upload_rgb};
use cv_post::{HEIGHT, LookParams, ShadowToe, Sharpen, WIDTH};

/// The take of the look fixture (`Golden::load_look`).
const LOOK_TAKE: &str = "20261206-145214";

#[test]
fn fused_last_pass_matches_the_passes_it_replaces() {
    let gpu = Gpu::new().unwrap();
    let mut toe = ShadowToe::new(&gpu, WIDTH, HEIGHT).unwrap();
    let mut sharpen = Sharpen::new(&gpu, WIDTH, HEIGHT).unwrap();
    let mut yuyv = YuyvOut::new(&gpu, WIDTH, HEIGHT).unwrap();
    let mut rgb8 = Rgb8Out::new(&gpu, WIDTH, HEIGHT).unwrap();
    let bits = |img: &Image| -> Vec<u32> { download_rgb(&gpu, img).unwrap().iter().map(|v| v.to_bits()).collect() };
    let takes = TAKES.into_iter().chain([DARK]).map(Golden::load).chain([Golden::load_look(LOOK_TAKE)]);
    let (mut frames, mut toed) = (0, 0);
    for g in takes {
        let amount = g.look["params"]["sharpen_amount"].as_f64().map(|a| a as f32);
        sharpen.set_amount(amount.unwrap_or(LookParams::default().sharpen_amount));
        let (toe_b, sigma) = (g.f64s("toe_b"), g.f64s("sigma"));
        for &f in &g.spatial {
            let tone = upload_rgb(&gpu, &g.spatial(f, "facetone"), WIDTH, HEIGHT).unwrap();
            let sigma = sigma[f] as f32;
            for b in [toe_b[f] as f32, 0.12, 0.0] {
                let at = format!("{} f{f} b {b}", g.take);
                // The passes: the toe's own, the sharpen of its output (black point 0: no toe), the converters.
                sharpen.run(&gpu, toe.run(&gpu, &tone, b).unwrap(), 0.0, sigma, None).unwrap();
                let image = bits(sharpen.output());
                let y = yuyv.convert(&gpu, sharpen.output()).unwrap().to_vec();
                let r = rgb8.convert(&gpu, sharpen.output()).unwrap().to_vec();

                sharpen.run(&gpu, &tone, b, sigma, None).unwrap();
                assert!(bits(sharpen.output()) == image, "{at}: the image differs");
                let out = PackOut::Yuyv(&mut yuyv);
                sharpen.run(&gpu, &tone, b, sigma, Some(&out)).unwrap();
                assert!(out.packed() == y, "{at}: the YUYV frame differs");
                let out = PackOut::Rgb8(&mut rgb8);
                sharpen.run(&gpu, &tone, b, sigma, Some(&out)).unwrap();
                assert!(out.packed() == r, "{at}: the rgb24 frame differs");
                frames += 1;
                toed += ShadowToe::active(b) as usize;
            }
        }
    }
    println!("{frames} frames identical, {toed} of them with the toe active");
    assert!(toed > 0 && toed < frames, "both toe paths compared");
}
