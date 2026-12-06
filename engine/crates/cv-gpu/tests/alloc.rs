//! The steady-state frame path (decode, YUYV and rgb24 conversion) makes no Rust heap allocation per frame.
//! A separate test binary, so the counting allocator sees only this test's thread.

mod common;

use cv_gpu::{Decoder, Gpu, Rgb8Out, YuyvOut};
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
    let data = std::fs::read(common::gradient_mjpeg("alloc.mjpeg")).unwrap();
    let gpu = Gpu::new().unwrap();
    let mut dec = Decoder::new(&gpu, 1920, 1080).unwrap();
    let mut yuyv = YuyvOut::new(&gpu, 1920, 1080).unwrap();
    let mut rgb = Rgb8Out::new(&gpu, 1920, 1080).unwrap();
    let mut frame = || {
        let img = dec.decode(&gpu, &data).unwrap();
        let y = yuyv.convert(&gpu, img).unwrap()[0];
        let r = rgb.convert(&gpu, img).unwrap()[0];
        std::hint::black_box((y, r, dec.timings(), yuyv.gpu_ms(), rgb.gpu_ms()));
    };
    // Warm-up: command slots and their scratch lists are created on first use.
    for _ in 0..3 {
        frame();
    }
    let before = ALLOCATIONS.with(Cell::get);
    let n = 50;
    for _ in 0..n {
        frame();
    }
    let allocations = ALLOCATIONS.with(Cell::get) - before;
    println!("{allocations} heap allocations in {n} steady-state frames");
    assert_eq!(allocations, 0);
}
