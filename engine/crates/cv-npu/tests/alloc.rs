//! `Svdlut::update` and `Svdlut::tables` make no heap allocation after the first call.
//! A separate test binary, so the counting allocator sees only this test's thread.

mod common;

use cv_npu::{FEATURES, Svdlut};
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
fn update_does_not_allocate() {
    let Some(heads) = common::heads() else { return };
    let mut svdlut = Svdlut::from_bytes(&heads).unwrap();
    let feats: Vec<[f32; FEATURES]> =
        (0..8u32).map(|f| std::array::from_fn(|i| ((i as u32 * 7 + f * 13) % 31) as f32 * 0.1)).collect();
    svdlut.update(&feats[0], 0.8);
    let before = ALLOCATIONS.with(Cell::get);
    for feat in &feats {
        svdlut.update(feat, 0.8);
        std::hint::black_box(svdlut.tables());
    }
    svdlut.reset();
    svdlut.update(&feats[1], 0.8);
    std::hint::black_box(svdlut.tables());
    let allocations = ALLOCATIONS.with(Cell::get) - before;
    println!("{allocations} heap allocations in {} updates", feats.len() + 1);
    assert_eq!(allocations, 0);
}
