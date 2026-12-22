// SPDX-License-Identifier: GPL-3.0-only
//! `malloc` and friends over the program's Rust heap.
//!
//! C `free` gets only a pointer, while Rust's allocator needs the layout back, so
//! every block carries a 16-byte header just before the pointer: the offset from
//! the real allocation start and the full allocation size. Alignment up to 4 KiB
//! is honoured that way (`posix_memalign`, FFmpeg asks for 64).
//!
//! Bigger alignments (JavaScriptCore asks 16 KiB for every MarkedBlock) would cost a
//! whole extra alignment for the header, so they carry none: the heap allocates the
//! exact layout and a side table keyed by address holds it. Such pointers are always
//! 8 KiB aligned, so only those pointers are looked up there.
use crate::{c_int, c_void, set_errno, EINVAL, ENOMEM};
use alloc::alloc::{alloc, dealloc, Layout};
use core::ptr::null_mut;

const HEADER: usize = 16;
const MIN_ALIGN: usize = 16;
/// Largest alignment that uses a header; above it, the side table.
const MAX_ALIGN: usize = 4096;

/// Blocks aligned above MAX_ALIGN: address -> (bytes, alignment).
static mut BIG: alloc::collections::BTreeMap<usize, (usize, usize)> = alloc::collections::BTreeMap::new();
static BIG_HELD: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
static BIG_ANY: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
fn with_big<R>(f: impl FnOnce(&mut alloc::collections::BTreeMap<usize, (usize, usize)>) -> R) -> R {
    use core::sync::atomic::Ordering;
    while BIG_HELD.swap(true, Ordering::Acquire) { core::hint::spin_loop(); }
    let r = f(unsafe { &mut *core::ptr::addr_of_mut!(BIG) });
    BIG_HELD.store(false, Ordering::Release);
    r
}
/// The side-table entry for `ptr`, if it is a big-aligned block.
fn big(ptr: *mut u8) -> Option<(usize, usize)> {
    if ptr as usize % (2 * MAX_ALIGN) != 0 || !BIG_ANY.load(core::sync::atomic::Ordering::Acquire) { return None; }
    with_big(|m| m.get(&(ptr as usize)).copied())
}
unsafe fn allocate_big(size: usize, align: usize) -> *mut u8 {
    let Ok(layout) = Layout::from_size_align(size, align) else { return null_mut() };
    let p = unsafe { alloc(layout) };
    if !p.is_null() {
        BIG_ANY.store(true, core::sync::atomic::Ordering::Release);
        with_big(|m| m.insert(p as usize, (size, align)));
    }
    p
}

/// A refused allocation says so on the serial log: C++ without exceptions turns a
/// null into a bare abort.
fn refused(what: &str, size: usize, align: usize) {
    #[cfg(any(target_os = "none", target_os = "hermit"))]
    sex_pdx::serial_record!("[libc.alloc.refused] {} bytes={} align={}", what, size, align);
    #[cfg(not(any(target_os = "none", target_os = "hermit")))]
    let _ = (what, size, align);
}

/// Allocates `size` bytes aligned to `align` (a power of two, at least 16).
unsafe fn allocate(size: usize, align: usize) -> *mut u8 {
    let Some(total) = size.checked_add(align).and_then(|t| t.checked_add(HEADER)) else { return null_mut() };
    let Ok(layout) = Layout::from_size_align(total, align) else { return null_mut() };
    let base = unsafe { alloc(layout) };
    if base.is_null() {
        return null_mut();
    }
    // First aligned address with room for the header before it.
    let user = (base as usize + HEADER).next_multiple_of(align);
    let offset = user - base as usize;
    let header = (user - HEADER) as *mut usize;
    unsafe {
        header.write(offset | (align.trailing_zeros() as usize) << 48);
        header.add(1).write(total);
    }
    user as *mut u8
}

/// The user size a block can hold and its alignment.
unsafe fn block(ptr: *mut u8) -> (*mut u8, Layout, usize) {
    let header = (ptr as usize - HEADER) as *const usize;
    let word = unsafe { header.read() };
    let total = unsafe { header.add(1).read() };
    let offset = word & ((1 << 48) - 1);
    let align = 1usize << (word >> 48);
    let base = unsafe { ptr.sub(offset) };
    (base, unsafe { Layout::from_size_align_unchecked(total, align) }, total - offset)
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn malloc(size: usize) -> *mut c_void {
    let p = unsafe { allocate(size.max(1), MIN_ALIGN) };
    if p.is_null() {
        refused("malloc", size, MIN_ALIGN);
        set_errno(ENOMEM);
    }
    p.cast()
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn calloc(count: usize, size: usize) -> *mut c_void {
    let Some(bytes) = count.checked_mul(size) else {
        set_errno(ENOMEM);
        return null_mut();
    };
    let p = unsafe { malloc(bytes) };
    if !p.is_null() {
        unsafe { core::ptr::write_bytes(p.cast::<u8>(), 0, bytes) };
    }
    p
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn free(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    if let Some((size, align)) = big(ptr.cast()) {
        with_big(|m| m.remove(&(ptr as usize)));
        unsafe { dealloc(ptr.cast(), Layout::from_size_align_unchecked(size, align)) };
        return;
    }
    let (base, layout, _) = unsafe { block(ptr.cast()) };
    unsafe { dealloc(base, layout) };
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn realloc(ptr: *mut c_void, size: usize) -> *mut c_void {
    if ptr.is_null() {
        return unsafe { malloc(size) };
    }
    if size == 0 {
        unsafe { free(ptr) };
        return null_mut();
    }
    let (align, room) = match big(ptr.cast()) {
        Some((bytes, align)) => (align, bytes),
        None => { let (_, layout, room) = unsafe { block(ptr.cast()) }; (layout.align(), room) }
    };
    if size <= room {
        return ptr;
    }
    let fresh = if align > MAX_ALIGN { unsafe { allocate_big(size, align) } } else { unsafe { allocate(size, align.max(MIN_ALIGN)) } };
    if fresh.is_null() {
        refused("realloc", size, align);
        set_errno(ENOMEM);
        return null_mut();
    }
    unsafe {
        core::ptr::copy_nonoverlapping(ptr.cast::<u8>(), fresh, room.min(size));
        free(ptr);
    }
    fresh.cast()
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn posix_memalign(out: *mut *mut c_void, align: usize, size: usize) -> c_int {
    if !align.is_power_of_two() || align % core::mem::size_of::<usize>() != 0 {
        refused("posix_memalign (alignment not a power of two)", size, align);
        return EINVAL;
    }
    let p = if align > MAX_ALIGN { unsafe { allocate_big(size.max(1), align) } } else { unsafe { allocate(size.max(1), align.max(MIN_ALIGN)) } };
    if p.is_null() {
        refused("posix_memalign", size, align);
        return ENOMEM;
    }
    unsafe { *out = p.cast() };
    0
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn aligned_alloc(align: usize, size: usize) -> *mut c_void {
    let mut p = null_mut();
    match unsafe { posix_memalign(&mut p, align.max(core::mem::size_of::<usize>()), size) } {
        0 => p,
        e => {
            set_errno(e);
            null_mut()
        }
    }
}

/// Obsolete form of `aligned_alloc` (JavaScriptCore, older C libraries).
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn memalign(align: usize, size: usize) -> *mut c_void {
    unsafe { aligned_alloc(align, size) }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn valloc(size: usize) -> *mut c_void {
    unsafe { aligned_alloc(4096, size) }
}

/// The bytes a block can really hold (at least what was asked for).
#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn malloc_usable_size(ptr: *mut c_void) -> usize {
    if ptr.is_null() {
        return 0;
    }
    if let Some((bytes, _)) = big(ptr.cast()) { return bytes; }
    let (_, _, usable) = unsafe { block(ptr.cast()) };
    usable
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn reallocarray(ptr: *mut c_void, count: usize, size: usize) -> *mut c_void {
    match count.checked_mul(size) {
        Some(bytes) => unsafe { realloc(ptr, bytes) },
        None => {
            set_errno(ENOMEM);
            null_mut()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn usable_sizes() {
        unsafe {
            for (align, size) in [(16usize, 1usize), (64, 100), (4096, 5000)] {
                let p = memalign(align, size);
                assert_eq!(p as usize % align, 0);
                let n = malloc_usable_size(p);
                assert!(n >= size, "{n} < {size}");
                core::ptr::write_bytes(p.cast::<u8>(), 1, n);
                free(p);
            }
            assert!(reallocarray(null_mut(), usize::MAX, 2).is_null());
        }
    }

    #[test]
    fn alignment_reuse_and_realloc() {
        unsafe {
            for align in [16usize, 32, 64, 4096, 16384, 1 << 20] {
                let mut p = null_mut();
                assert_eq!(posix_memalign(&mut p, align, 100), 0);
                assert_eq!(p as usize % align, 0);
                core::ptr::write_bytes(p.cast::<u8>(), 0xab, 100);
                let q = realloc(p, 5000);
                assert!(!q.is_null());
                assert_eq!(q as usize % align, 0, "realloc keeps the alignment");
                assert!((0..100).all(|i| *q.cast::<u8>().add(i) == 0xab));
                free(q);
            }
            let z = calloc(10, 10).cast::<u8>();
            assert!((0..100).all(|i| *z.add(i) == 0));
            free(z.cast());
            assert!(calloc(usize::MAX, 2).is_null());
            assert_eq!(posix_memalign(&mut null_mut(), 24, 8), EINVAL);
            // JSC's MarkedBlocks: 16 KiB aligned to 16 KiB, exact size, no header waste.
            let blocks: Vec<_> = (0..64).map(|_| aligned_alloc(16384, 16384)).collect();
            assert!(blocks.iter().all(|p| !p.is_null() && *p as usize % 16384 == 0));
            assert!(blocks.iter().all(|p| malloc_usable_size(*p) == 16384));
            for p in blocks { free(p); }
            free(null_mut());
        }
    }
}
