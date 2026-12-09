//! `PreChain::run` makes no Rust heap allocation per frame after warm-up, on the frames with face detection's input
//! and on those without.
//! A separate test binary, so the counting allocator sees only this test's thread.

mod common;

use common::{H, TAKES, W, golden};
use cv_gpu::{Decoder, Gpu, Mem};
use cv_pre::{FACE_BYTES, PreChain};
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
    let g = golden(TAKES[0]);
    let packets = g.packets();
    let gpu = Gpu::new().unwrap();
    let mut dec = Decoder::new(&gpu, W, H).unwrap();
    let mut chain = PreChain::new(&gpu).unwrap();
    let mut face = gpu.buffer(FACE_BYTES, Mem::Readback).unwrap();
    let mut frame = |(i, pkt): (usize, &Vec<u8>)| {
        let img = dec.decode(&gpu, pkt).unwrap();
        let out = chain.run(&gpu, img, i.is_multiple_of(2).then_some(&face)).unwrap();
        std::hint::black_box((out.rgb224[0], out.sigma));
        std::hint::black_box((chain.timestamps(), face.mapped()[0]));
    };
    // Warm-up: the first frame takes the short path; command slots and their scratch lists are created on first use.
    packets[..3].iter().enumerate().for_each(&mut frame);
    let before = ALLOCATIONS.with(Cell::get);
    let n = packets.len() - 3;
    packets.iter().enumerate().skip(3).for_each(&mut frame);
    let allocations = ALLOCATIONS.with(Cell::get) - before;
    println!("{allocations} heap allocations in {n} steady-state PreChain frames ({})", g.take);
    assert_eq!(allocations, 0);
}
