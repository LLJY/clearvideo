//! The engine's mapping from look steps to post-chain parameters against the prototype's: the golden-look fixture
//! (`bench/golden.py --look room=-2,face=1,color=2,sharpness=1,warmth=2`) holds the steps and the parameters
//! `chains.look_params` resolves them to.

use clearvideo::look::Look;
use serde_json::Value;

const TAKE: &str = "20261206-145214";

#[test]
fn the_mapping_matches_the_prototypes_look_params() {
    let path = std::path::PathBuf::from(std::env::var_os("HOME").expect("HOME"))
        .join(format!(".cache/clearvideo/golden-look/{TAKE}/index.json"));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e}; render it with bench/golden.py --look ...", path.display()));
    let index: Value = serde_json::from_str(&text).unwrap();
    let steps = &index["look"]["steps"];
    let step = |k: &str| steps[k].as_i64().unwrap_or_else(|| panic!("look.steps.{k}")) as i8;
    let look = Look {
        room: step("room"),
        face: step("face"),
        color: step("color"),
        sharpness: step("sharpness"),
        warmth: step("warmth"),
    };
    assert_ne!(look, Look::default(), "the fixture holds the default look");
    let got = look.params();
    let p = &index["look"]["params"];
    let f = |k: &str| p[k].as_f64().unwrap_or_else(|| panic!("look.params.{k}"));
    let close = |name: &str, a: f64, b: f64| {
        assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "{name}: engine {a}, prototype {b}")
    };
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
