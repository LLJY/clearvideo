//! `PostChain::run`, `PostChain::run_packed` and `PostChain::set_look` make no Rust heap allocation per frame after
//! warm-up, on every path: face present (with the mask rebuilt when the box moves) and absent, toe active, the look
//! switching between two settings, each output (the image, YUYV and rgb24 packed by the last pass); and with a
//! background on, both fills at every mask timing. A separate test binary, so the counting allocator sees only this
//! test's thread.

mod common;

use common::{ellipse_mask, uniform_flow};
use cv_gpu::{Gpu, PackOut, Rgb8Out, YuyvOut, upload_rgb};
use cv_post::{
    Background, Birth, Edge, FACE_SLOTS, FaceSlot, Fill, GTAB_LEN, HEIGHT, LTAB_LEN, LookParams, Mask, PostChain,
    PostParams, Reaction, ReactionKind, ShadowToe, WIDTH,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

struct Counting;

fn count() {
    let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
}

// SAFETY: forwards to the system allocator; the counter is a const thread-local without a destructor.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn steady_state_frames_do_not_allocate() {
    let gpu = Gpu::new().unwrap();
    let mut chain = PostChain::new(&gpu).unwrap();
    // A dark gradient: the toe stays active (black point above 0.03).
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let rgb: Vec<f32> = (0..w * h * 3).map(|i| 0.1 + 0.5 * ((i / 3) % w) as f32 / w as f32).collect();
    let input = upload_rgb(&gpu, &rgb, WIDTH, HEIGHT).unwrap();
    // Pair tables holding u / 64: the output is bias + r + g / 2, in 0.2..0.95, so the toe stays active.
    let gtab = vec![0.0f32; GTAB_LEN];
    let ltab: Vec<f32> = (0..LTAB_LEN).map(|i| (i % 33) as f32 / 64.0).collect();
    // Face patterns, three frames each: none, one, two, four faces (every mask rebuilt), the same four moved at once
    // (all four masks rebuilt in one submission), the same boxes again (cached), slot 1 freed with slot 2 fading out and
    // slot 3 born, slot 1 reused by a new face (a slot's resources serve successive faces), a lone face in slot 2.
    let boxes = [[800, 450, 260, 350], [1300, 500, 250, 330], [300, 700, 200, 260], [900, 780, 210, 280]];
    let shift = |b: [u32; 4], d: u32| [b[0] + d, b[1] + d / 2, b[2], b[3]];
    let face = |i: usize, d: u32| Some(FaceSlot::new(shift(boxes[i], d)));
    let patterns = [
        [None; FACE_SLOTS],
        [face(0, 0), None, None, None],
        [face(0, 0), face(1, 0), None, None],
        [face(0, 0), face(1, 0), face(2, 0), face(3, 0)],
        [face(0, 16), face(1, 16), face(2, 16), face(3, 16)],
        [face(0, 16), face(1, 16), face(2, 16), face(3, 16)],
        [
            face(0, 16),
            None,
            face(2, 16).map(|f| FaceSlot { ramp: 0.4, ..f }),
            face(3, 16).map(|f| FaceSlot { birth: Some(Birth::Later), ..f }),
        ],
        [face(0, 16), face(1, 40).map(|f| FaceSlot { birth: Some(Birth::Later), ..f }), None, face(3, 16)],
        [None, None, face(2, 0), None],
    ];
    // The look changes every 6 frames, so the measured frames switch it several times.
    let looks = [
        LookParams::default(),
        LookParams {
            anchor_target: 0.45,
            face_max_gain: 3.0,
            saturation: 1.4,
            sharpen_amount: 0.8,
            warmth: [1.06, 0.99, 0.92],
            ..LookParams::default()
        },
    ];
    let mut yuyv = YuyvOut::new(&gpu, WIDTH, HEIGHT).unwrap();
    let mut rgb8 = Rgb8Out::new(&gpu, WIDTH, HEIGHT).unwrap();
    let mut ran = [false; 2]; // the toe, a mask rebuild
    let mut frame = |i: usize| {
        chain.set_look(&looks[(i / 6) % 2]);
        let p = PostParams {
            gtab: &gtab,
            ltab: &ltab,
            bias: [0.05; 3],
            faces: patterns[(i / 3) % patterns.len()],
            sigma: 0.004,
            scene_p95: 0.8,
            background: None,
        };
        let first = match i % 3 {
            0 => chain.run(&gpu, &input, &p).unwrap().width() as u8,
            1 => {
                let out = PackOut::Yuyv(&mut yuyv);
                chain.run_packed(&gpu, &input, &p, &out).unwrap();
                out.packed()[0]
            }
            _ => {
                let out = PackOut::Rgb8(&mut rgb8);
                chain.run_packed(&gpu, &input, &p, &out).unwrap();
                out.packed()[0]
            }
        };
        std::hint::black_box((first, chain.state()));
        ran[0] |= chain.state().bp.is_some_and(ShadowToe::active);
        ran[1] |= chain.timings().face_mask > 0.0;
    };
    // Warm-up: command slots and their scratch lists grow on first use; cover every path (every face pattern, the
    // look switches) a few times.
    for i in 0..60 {
        frame(i);
    }
    let before = ALLOCATIONS.with(Cell::get);
    let n = 144;
    for i in 0..n {
        frame(i);
    }
    let allocations = ALLOCATIONS.with(Cell::get) - before;
    println!("{allocations} heap allocations in {n} steady-state frames");
    assert_eq!(ran, [true; 2], "paths taken (toe, mask rebuild)");
    assert_eq!(allocations, 0);
}

/// Advancing and replacing one/two active reactions must not allocate on either the setter or any output path.
#[test]
fn reaction_frames_do_not_allocate() {
    let gpu = Gpu::new().unwrap();
    let mut chain = PostChain::new(&gpu).unwrap();
    chain.reactions_available().expect("generate reactions.atlas with engine/setup/emoji_atlas.py");
    let rgb = vec![0.4; (WIDTH * HEIGHT * 3) as usize];
    let input = upload_rgb(&gpu, &rgb, WIDTH, HEIGHT).unwrap();
    let gtab = vec![0.0; GTAB_LEN];
    let ltab = vec![0.0; LTAB_LEN];
    let p = PostParams {
        gtab: &gtab,
        ltab: &ltab,
        bias: [0.2, 0.4, 0.6],
        faces: [None; FACE_SLOTS],
        sigma: 0.004,
        scene_p95: 0.8,
        background: None,
    };
    let mut yuyv = YuyvOut::new(&gpu, WIDTH, HEIGHT).unwrap();
    let mut rgb8 = Rgb8Out::new(&gpu, WIDTH, HEIGHT).unwrap();
    let kinds = [
        ReactionKind::ThumbsUp,
        ReactionKind::ThumbsDown,
        ReactionKind::Fireworks,
        ReactionKind::Rain,
        ReactionKind::Balloons,
        ReactionKind::Confetti,
        ReactionKind::Hearts,
        ReactionKind::Lasers,
    ];
    let mut frame = |i: usize| {
        let effects = [Reaction {
            kind: kinds[i % kinds.len()],
            anchor_px: [960.0 + i as f32, 740.0],
            age_s: 0.5 + (i % 12) as f32 * 0.1,
            seed: i as u32,
        }; 2];
        chain.set_reactions(&effects[..(i / 3) % 3]).unwrap();
        match i % 3 {
            0 => {
                chain.run(&gpu, &input, &p).unwrap();
            }
            1 => chain.run_packed(&gpu, &input, &p, &PackOut::Rgb8(&mut rgb8)).unwrap(),
            _ => chain.run_packed(&gpu, &input, &p, &PackOut::Yuyv(&mut yuyv)).unwrap(),
        }
    };
    for i in 0..24 {
        frame(i);
    }
    let before = ALLOCATIONS.with(Cell::get);
    for i in 24..72 {
        frame(i);
    }
    let allocations = ALLOCATIONS.with(Cell::get) - before;
    println!("{allocations} allocations in 48 reaction setters+frames");
    assert_eq!(allocations, 0);
}

/// With a background on: Blur and Image (each output, every blur step, the edge's steps switching), with the masks
/// of every timing the engine has (an earlier frame's every frame and every second frame, the frame's own, an outage
/// past the hold, when the whole frame is background) and the stream's first frame without flow.
#[test]
fn background_frames_do_not_allocate() {
    let gpu = Gpu::new().unwrap();
    let mut chain = PostChain::new(&gpu).unwrap();
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let rgb: Vec<f32> = (0..w * h * 3).map(|i| 0.1 + 0.5 * ((i / 3) % w) as f32 / w as f32).collect();
    let input = upload_rgb(&gpu, &rgb, WIDTH, HEIGHT).unwrap();
    let picture = upload_rgb(&gpu, &rgb.iter().map(|v| 1.0 - v).collect::<Vec<_>>(), WIDTH, HEIGHT).unwrap();
    let gtab = vec![0.0f32; GTAB_LEN];
    let ltab: Vec<f32> = (0..LTAB_LEN).map(|i| (i % 33) as f32 / 64.0).collect();
    // Two masks (an ellipse, shifted) and a flow of a few pixels.
    let masks = [0.0, 6.0].map(|dx| ellipse_mask(&gpu, dx));
    let flow = uniform_flow(&gpu, 2.5, -1.0);
    let edges = [
        Edge::default(),
        Edge { eps: 1.6e-2, radius: 4, lo: 0.0, k: 1.0 },
        Edge { lo: 0.4, k: 2.0, ..Edge::default() },
    ];
    let mut yuyv = YuyvOut::new(&gpu, WIDTH, HEIGHT).unwrap();
    let mut rgb8 = Rgb8Out::new(&gpu, WIDTH, HEIGHT).unwrap();
    let mut ran = [false; 2]; // a frame with a mask state, one without
    // Mask timings, 24 frames each: an earlier frame's every frame, every second frame, the frame's own, an outage.
    let mut latest: Option<u64> = None;
    let mut frame = |i: u64| {
        let phase = (i / 24) % 4;
        latest = match phase {
            0 => i.checked_sub(1),
            1 if i.is_multiple_of(2) => Some(i - 1),
            2 => Some(i),
            _ => latest,
        };
        chain.set_look(&LookParams { edge: edges[(i / 5) as usize % 3], ..LookParams::default() });
        let background = Background {
            fill: if (i / 3).is_multiple_of(2) { Fill::Blur } else { Fill::Image(&picture) },
            blur: (i % 5) as i8 - 2,
            mask: latest.map(|f| Mask { image: &masks[f as usize % 2], frame: f, age: i - f }),
            previous: None,
            flow: (!i.is_multiple_of(96)).then_some(&flow),
            frame: i,
            ts_ns: i * 1_000_000_000 / 30,
        };
        let p = PostParams {
            gtab: &gtab,
            ltab: &ltab,
            bias: [0.05; 3],
            faces: [None; FACE_SLOTS],
            sigma: 0.004,
            scene_p95: 0.8,
            background: Some(background),
        };
        let first = match i % 3 {
            0 => chain.run(&gpu, &input, &p).unwrap().width() as u8,
            1 => {
                let out = PackOut::Yuyv(&mut yuyv);
                chain.run_packed(&gpu, &input, &p, &out).unwrap();
                out.packed()[0]
            }
            _ => {
                let out = PackOut::Rgb8(&mut rgb8);
                chain.run_packed(&gpu, &input, &p, &out).unwrap();
                out.packed()[0]
            }
        };
        std::hint::black_box(first);
        ran[chain.compositor().has_matte() as usize] = true;
    };
    // Warm-up: the images (the mode change), the command slots, every path.
    for i in 0..96 {
        frame(i);
    }
    let before = ALLOCATIONS.with(Cell::get);
    let n = 192;
    for i in 96..96 + n {
        frame(i);
    }
    let allocations = ALLOCATIONS.with(Cell::get) - before;
    println!("{allocations} heap allocations in {n} frames with a background");
    assert_eq!(ran, [true; 2], "paths taken (no mask state, a mask state)");
    assert_eq!(allocations, 0);
}
