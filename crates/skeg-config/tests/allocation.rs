// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Resolving scalar configuration layers needs no heap.

use skeg_config::layers::*;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};
struct Counting;
thread_local! {
    static WATCH: Cell<bool> = const {Cell::new(false)};
    static CALLS: Cell<usize> = const {Cell::new(0)};
}
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = WATCH.try_with(|watch| {
            if watch.get() {
                let _ = CALLS.try_with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;
#[test]
fn resolving_four_scalar_layers_needs_no_heap() {
    let c = |value| {
        Some(Candidate {
            value,
            location: None,
        })
    };
    CALLS.with(|n| n.set(0));
    WATCH.with(|w| w.set(true));
    let result = resolve(
        0u16,
        Layers {
            file: c(1),
            automatic: c(2),
            environment: c(3),
            command_line: c(4),
        },
        true,
    )
    .unwrap();
    WATCH.with(|w| w.set(false));
    assert_eq!(CALLS.with(Cell::get), 0, "scalar resolution allocated");
    assert_eq!(result.shadowed.len(), 4);
}
