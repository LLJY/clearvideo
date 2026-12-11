//! Gated hardware parity and resident/segmentation interleaving against the private integer-oracle fixtures.
use cv_npu::{Hands, LandmarkOutput, Npu, PALM_ANCHORS, PALM_BOX_VALUES, SEG_ALPHA_BYTES, SEG_H, SEG_IN_ROW, Seg};
use std::path::PathBuf;

fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(std::env::var_os("HOME").unwrap()).join(".cache/clearvideo/hands-npu/rust-ref").join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}; run npu/tests/hands_ref.py", path.display()))
}
fn ints(bytes: &[u8]) -> Vec<i16> {
    bytes.as_chunks::<2>().0.iter().copied().map(i16::from_le_bytes).collect()
}
fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect()
}

#[test]
fn hands_and_context_switches_are_bit_exact() {
    if std::env::var_os("CLEARVIDEO_HANDS_HW_TEST").is_none() {
        return;
    }
    let mut npu = Npu::open().unwrap();
    let lib = npu.hands_lib().unwrap();
    let mut hands = Hands::open(&lib).unwrap();
    let mut seg = Seg::open(&npu.seg_lib().unwrap()).unwrap();
    let palm_input = fixture("palm-input.bin");
    let hand_input = fixture("landmark-input.bin");
    let boxes_ref = ints(&fixture("palm-0.bin"));
    let logits_ref = ints(&fixture("palm-1.bin"));
    let expected: Vec<Vec<f32>> = (0..4).map(|i| floats(&fixture(&format!("landmark-{i}.bin")))).collect();
    let mut boxes = vec![0i16; PALM_BOX_VALUES];
    let mut logits = vec![0i16; PALM_ANCHORS];
    let mut hand = LandmarkOutput::default();
    let rgb = vec![127; 224 * 224 * 3];
    let seg_input = vec![127; SEG_H * SEG_IN_ROW];
    let mut alpha = vec![0; SEG_ALPHA_BYTES];
    let baseline = npu.backbone(&rgb).unwrap();
    seg.run(&seg_input, SEG_IN_ROW, &mut alpha).unwrap();
    let alpha_ref = alpha.clone();
    for _ in 0..4 {
        hands.palm(&palm_input, &mut boxes, &mut logits).unwrap();
        assert_eq!(boxes, boxes_ref);
        assert_eq!(logits, logits_ref);
        hands.landmark(&hand_input, &mut hand).unwrap();
        assert_eq!(hand.points.as_slice(), expected[0]);
        assert_eq!(hand.presence, expected[1][0]);
        assert_eq!(hand.handedness, expected[2][0]);
        assert_eq!(hand.world.as_slice(), expected[3]);
        assert_eq!(npu.backbone(&rgb).unwrap(), baseline);
        seg.run(&seg_input, SEG_IN_ROW, &mut alpha).unwrap();
        assert_eq!(alpha, alpha_ref);
    }
}
