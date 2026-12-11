//! An invalid atlas disables reactions only: the enhanced bytes and resident dispatches are unchanged.
use clearvideo::look::{Look, Reactions};
use clearvideo::offline::Offline;
use clearvideo::state::BackgroundState;
use cv_gpu::{Gpu, split_mjpeg};
use std::io::sink;
use std::path::PathBuf;

#[test]
fn invalid_atlas_is_unavailable_and_does_not_change_enhancement() {
    let missing = std::env::temp_dir().join(format!("clearvideo-invalid-atlas-{}", std::process::id()));
    std::fs::write(&missing, b"invalid atlas").unwrap();
    // SAFETY: this binary has one test and has not started any worker yet.
    unsafe { std::env::set_var("CLEARVIDEO_REACTIONS_ATLAS", &missing) };
    let home = PathBuf::from(std::env::var_os("HOME").unwrap());
    let data = std::fs::read(home.join(".cache/clearvideo/golden/20261206-143831/20261206-143831.mjpeg")).unwrap();
    let packets = split_mjpeg(&data).unwrap();
    let gpu = Gpu::new().unwrap();
    let mut off = Offline::new(&gpu, true).unwrap();
    assert!(matches!(off.pipeline_mut().reactions_state(), BackgroundState::Unavailable(e) if e.contains("atlas")));
    let mut baseline = Vec::new();
    for (i, jpeg) in packets.iter().take(4).enumerate() {
        off.frame(&gpu, i, jpeg, &mut baseline, &mut sink()).unwrap();
    }
    off.pipeline_mut().reset();
    off.pipeline_mut().set_look(&Look { reactions: Reactions::On, ..Look::default() });
    off.pipeline_mut().settle();
    assert!(matches!(off.pipeline_mut().reactions_state(), BackgroundState::Unavailable(_)));
    let mut reacted = Vec::new();
    for (i, jpeg) in packets.iter().take(4).enumerate() {
        off.frame(&gpu, i, jpeg, &mut reacted, &mut sink()).unwrap();
        assert!(!off.pipeline().npu_down());
        assert!(!off.pipeline().scalars().unwrap().hands.unwrap().sampled);
    }
    assert!(reacted == baseline, "unavailable hands must not change enhanced bytes");
    std::fs::remove_file(missing).unwrap();
}
