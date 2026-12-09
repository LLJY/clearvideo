//! The engine's mapping from look steps to the chains' parameters against the prototype's: the golden-look fixture
//! (`bench/golden.py --look room=-2,face=1,color=2,sharpness=1,warmth=2`) holds the steps and the post-chain
//! parameters `chains.look_params` resolves them to; the golden-denoise fixtures (`--look denoise=-2` and
//! `denoise=2`) hold the pre-chain's, `chains.denoise_params`.

use clearvideo::look::Look;
use serde_json::Value;

const TAKE: &str = "20261206-145214";

fn index(dir: &str, hint: &str) -> Value {
    let path = std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME"))
        .join(format!(".cache/clearvideo/{dir}/{TAKE}/index.json"));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e}; render it with bench/golden.py --look {hint}", path.display()));
    serde_json::from_str(&text).unwrap()
}

/// The look a fixture's `look.steps` holds (a missing key is 0, as in look.toml).
fn look_of(index: &Value) -> Look {
    let steps = &index["look"]["steps"];
    let step = |k: &str| match &steps[k] {
        Value::Null => 0,
        v => v.as_i64().unwrap_or_else(|| panic!("look.steps.{k}")) as i8,
    };
    Look {
        room: step("room"),
        face: step("face"),
        color: step("color"),
        sharpness: step("sharpness"),
        warmth: step("warmth"),
        denoise: step("denoise"),
        ..Look::default()
    }
}

fn close(name: &str, a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "{name}: engine {a}, prototype {b}")
}

#[test]
fn the_mapping_matches_the_prototypes_look_params() {
    let index = index("golden-look", "room=-2,face=1,color=2,sharpness=1,warmth=2");
    let look = look_of(&index);
    assert_ne!(look, Look::default(), "the fixture holds the default look");
    let got = look.params();
    let p = &index["look"]["params"];
    let f = |k: &str| p[k].as_f64().unwrap_or_else(|| panic!("look.params.{k}"));
    close("anchor_target", got.anchor_target, f("anchor_target"));
    close("anchor_floor", got.anchor_floor, f("anchor_floor"));
    close("face_target", got.face_target as f64, f("face_target"));
    close("face_max_gain", got.face_max_gain, f("face_max_gain"));
    close("saturation", got.saturation as f64, f("saturation"));
    close("sharpen_amount", got.sharpen_amount as f64, f("sharpen_amount"));
    for (i, w) in p["warmth_gains"].as_array().unwrap().iter().enumerate() {
        close(&format!("warmth[{i}]"), got.warmth[i] as f64, w.as_f64().unwrap());
    }
}

#[test]
fn the_denoise_mapping_matches_the_prototypes_denoise_params() {
    for (dir, step) in [("golden-denoise/m2", -2), ("golden-denoise/p2", 2)] {
        let index = index(dir, &format!("denoise={step} --frames 20"));
        let look = look_of(&index);
        assert_eq!(look, Look { denoise: step, ..Look::default() }, "{dir}: the fixture's look");
        let got = look.denoise_params();
        let p = &index["look"]["denoise"];
        let f = |k: &str| p[k].as_f64().unwrap_or_else(|| panic!("{dir}: look.denoise.{k}"));
        close("a_max", got.a_max as f64, f("a_max"));
        close("eps_k", got.eps_k as f64, f("eps_k"));
        close("blend", got.blend as f64, f("blend"));
    }
}
