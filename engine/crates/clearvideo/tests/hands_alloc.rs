//! The standalone i4a CPU path, including sorting/NMS, stale reacquisition and trigger holds, allocates nothing.
use clearvideo::hands::{Tracker, decode_landmarks, decode_palms, palm_coeffs};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

thread_local! { static ALLOCS: Cell<u64> = const { Cell::new(0) }; }
struct Counting;
fn count() {
    let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
}
// SAFETY: all operations delegate unchanged to System; the counter has no destructor or allocation.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn hand_samples_do_not_allocate() {
    let mut boxes = [[0.0; 18]; 2016];
    let mut logits = [-100.0; 2016];
    for i in [0, 1152] {
        boxes[i][2] = 20.0;
        boxes[i][3] = 30.0;
        boxes[i][0] = if i == 0 { 0.0 } else { 100.0 };
        boxes[i][5] = 20.0;
        boxes[i][9] = 0.0;
        logits[i] = 2.0;
    }
    let raw: [f32; 63] = std::array::from_fn(|i| match i % 3 {
        0 => 50.0 + (i / 3) as f32,
        1 => 150.0 - 4.0 * (i / 3) as f32,
        _ => 0.0,
    });
    let pc = palm_coeffs(1920, 1080);
    let mut tr = Tracker::new(15).unwrap();
    let before = ALLOCS.with(Cell::get);
    for frame in 0..300 {
        let t = frame * 1_000_000_000 / 30;
        if let Some(plan) = tr.plan(t, None).unwrap() {
            let decoded = decode_palms(&boxes, &logits, pc);
            let palms = [decoded[0].unwrap(), decoded[1].unwrap()];
            let hands = plan.crops.map(|c| decode_landmarks(&raw, if frame % 11 == 0 { 0.1 } else { 0.9 }, c.coeffs));
            let observations = [(plan.crops[0].id, &hands[0]), (plan.crops[1].id, &hands[1])];
            std::hint::black_box(
                tr.update(t, if plan.search { &palms } else { &[] }, &observations[..plan.count], &[], frame == 150)
                    .unwrap(),
            );
        }
    }
    let allocated = ALLOCS.with(Cell::get) - before;
    assert_eq!(allocated, 0);
}
