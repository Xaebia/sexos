// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Calls the C (and C++) cc-rs compiled; prints `[cc-smoke] c 5` (and `c++ 3`).
#[cfg(target_os = "hermit")]
use sex_libc as _;
#[cfg(target_os = "hermit")]
use sex_std as _;

extern "C" {
    fn smoke_c(out: *mut u8, size: i32) -> i32;
}
#[cfg(smoke_cxx)]
extern "C" {
    fn smoke_cxx() -> i32;
}

fn main() {
    let mut buf = [0u8; 32];
    let n = unsafe { smoke_c(buf.as_mut_ptr(), buf.len() as i32) } as usize;
    println!("[cc-smoke] {}", core::str::from_utf8(&buf[..n]).unwrap());
    #[cfg(smoke_cxx)]
    println!("[cc-smoke] c++ {}", unsafe { smoke_cxx() });
}
