// SPDX-License-Identifier: GPL-3.0-only
//! Bounded inline `<script>` runner for Kaleidoscope's plain-text reading view.
//! Delegates directly to the shared `sex-js` engine (`sex_js::reader_script`),
//! replacing the 3,986-line custom interpreter.
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

pub use sex_js::reader_script::{ReaderError as Error, MAX_OUTPUT, MAX_SOURCE};

static STACK_FLOOR: AtomicUsize = AtomicUsize::new(0);
static FLOOR_HITS: AtomicUsize = AtomicUsize::new(0);

pub fn set_stack_floor(addr: usize) {
    STACK_FLOOR.store(addr, Ordering::Relaxed);
}

pub fn floor_hits() -> usize {
    FLOOR_HITS.load(Ordering::Relaxed)
}

pub fn run(source: &[u8]) -> Result<Vec<u8>, Error> {
    sex_js::reader_script::run_document_write(source)
}
