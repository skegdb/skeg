// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Working by name beneath a directory takes no heap for the name.

use skeg_platform::Dir;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    ffi::OsStr,
};

struct Counting;
thread_local! {
    static WATCH: Cell<bool> = const { Cell::new(false) };
    static CALLS: Cell<usize> = const { Cell::new(0) };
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

fn allocations<T>(f: impl FnOnce() -> T) -> (T, usize) {
    CALLS.with(|n| n.set(0));
    WATCH.with(|w| w.set(true));
    let out = f();
    WATCH.with(|w| w.set(false));
    (out, CALLS.with(Cell::get))
}

#[test]
fn calls_by_name_allocate_nothing() {
    let tmp = tempfile::TempDir::new().unwrap();
    let dir = Dir::open(tmp.path()).unwrap();
    let longest = "n".repeat(255);
    for name in ["a", longest.as_str()] {
        let name = OsStr::new(name);
        let (made, n) = allocations(|| dir.mkdir(name, 0o755));
        made.unwrap();
        assert_eq!(n, 0, "mkdir of a {}-byte name allocated", name.len());
        let (sub, n) = allocations(|| dir.subdir(name));
        sub.unwrap();
        assert_eq!(n, 0, "subdir of a {}-byte name allocated", name.len());
        let (st, n) = allocations(|| dir.stat_at(name));
        st.unwrap();
        assert_eq!(n, 0, "stat_at of a {}-byte name allocated", name.len());
        let (gone, n) = allocations(|| dir.remove_dir(name));
        gone.unwrap();
        assert_eq!(n, 0, "remove_dir of a {}-byte name allocated", name.len());
    }
}

#[test]
fn a_name_past_the_limit_or_with_a_nul_is_refused() {
    let tmp = tempfile::TempDir::new().unwrap();
    let dir = Dir::open(tmp.path()).unwrap();
    let long = "n".repeat(256);
    let err = dir.stat_at(OsStr::new(&long)).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::ENAMETOOLONG), "{err}");
    let err = dir.stat_at(OsStr::new("a\0b")).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{err}");
}
