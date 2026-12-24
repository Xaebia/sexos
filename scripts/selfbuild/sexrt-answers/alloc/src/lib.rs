// SPDX-License-Identifier: GPL-3.0-only
//! `malloc` and `free` for a std program that links no C library.
//!
//! Some Rust packages keep a C-allocator path (zlib-rs) that nothing calls. The image
//! build's compiler (LLVM) drops it; the compiler on SexOS (Cranelift) keeps it, and
//! the linker then wants the two names. This is one member of `libsexrt_answers.a` in
//! the staged sysroot (`scripts/selfbuild/stage_program_tree.py`): the linker takes it
//! only when the names are still unanswered, so a program with `sex-libc` never gets it.
//! They are real, over the program's own Rust allocator, in case a call is ever made.
#![no_std]

extern crate alloc;

use alloc::alloc::{alloc, dealloc, Layout};

/// Before each block: its whole size, so `free` can name the layout.
const HEAD: usize = 16;

#[cfg_attr(not(test), no_mangle)]
pub unsafe extern "C" fn malloc(size: usize) -> *mut u8 {
    let Some(total) = size.checked_add(HEAD) else { return core::ptr::null_mut() };
    let Ok(layout) = Layout::from_size_align(total, HEAD) else { return core::ptr::null_mut() };
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        return block;
    }
    unsafe {
        block.cast::<usize>().write(total);
        block.add(HEAD)
    }
}

#[cfg_attr(not(test), no_mangle)]
pub unsafe extern "C" fn free(pointer: *mut u8) {
    if pointer.is_null() {
        return;
    }
    unsafe {
        let block = pointer.sub(HEAD);
        let total = block.cast::<usize>().read();
        dealloc(block, Layout::from_size_align_unchecked(total, HEAD));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_is_aligned_writable_and_freed() {
        unsafe {
            let block = malloc(100);
            assert!(!block.is_null());
            assert_eq!(block as usize % 16, 0);
            block.write_bytes(0xa5, 100);
            assert_eq!(*block.add(99), 0xa5);
            free(block);
            free(core::ptr::null_mut());
            assert!(malloc(usize::MAX).is_null());
        }
    }
}
