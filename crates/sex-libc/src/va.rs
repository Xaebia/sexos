// SPDX-License-Identifier: GPL-3.0-only
//! Variable arguments (`...`) two ways.
//!
//! The image build compiles this crate with LLVM, which can define a C-variadic
//! function and read its arguments: there `VaList` is `core::ffi::VaList` and
//! `variadic!` writes the function out as it stands.
//!
//! The compiler that runs on SexOS has one backend, Cranelift, which can do neither
//! ("Defining variadic functions is not yet supported"). `build.rs` sets `sex_plain_va`
//! there, and then:
//!
//! - `variadic!` makes the entry point in assembly. It stores the six argument
//!   registers (and the eight vector registers, when the caller says any are used) as
//!   the System V x86-64 calling convention lays the register save area out, fills in
//!   a `va_list` and calls the function's body with a pointer to it as one more
//!   ordinary argument;
//! - `VaList` is that pointer, and `next_arg` reads the `va_list` by hand: the next
//!   8-byte integer slot or 16-byte vector slot of the save area, then the stack.
//!
//! Only integers, pointers and `double` are read, which is all this library's
//! formatting and its few `...` calls take (`long double` arguments are not supported
//! in either build).

#[cfg(not(sex_plain_va))]
pub use core::ffi::VaList;

#[cfg(sex_plain_va)]
pub use plain::VaList;

#[cfg(sex_plain_va)]
mod plain {
    /// `va_list` of the System V x86-64 ABI (figure 3.34).
    #[repr(C)]
    pub struct List {
        gp_offset: u32,
        fp_offset: u32,
        overflow_arg_area: *mut u8,
        reg_save_area: *mut u8,
    }

    /// What C passes for a `va_list` parameter: a pointer to the list.
    #[repr(transparent)]
    pub struct VaList<'a>(&'a mut List);

    /// A type `next_arg` can read: one that travels in one integer register, or `f64`.
    ///
    /// # Safety
    /// At most 8 bytes, valid for any bit pattern the caller passed for it.
    pub unsafe trait Arg: Copy {
        const VECTOR: bool = false;
    }
    unsafe impl Arg for i32 {}
    unsafe impl Arg for u32 {}
    unsafe impl Arg for i64 {}
    unsafe impl Arg for u64 {}
    unsafe impl Arg for isize {}
    unsafe impl Arg for usize {}
    unsafe impl<T> Arg for *const T {}
    unsafe impl<T> Arg for *mut T {}
    unsafe impl Arg for f64 {
        const VECTOR: bool = true;
    }

    impl VaList<'_> {
        /// The next argument, as C's `va_arg(ap, T)`.
        ///
        /// # Safety
        /// The caller of the variadic function passed a `T` here.
        pub unsafe fn next_arg<T: Arg>(&mut self) -> T {
            const { assert!(core::mem::size_of::<T>() <= 8) };
            let list = &mut *self.0;
            let slot = if !T::VECTOR && list.gp_offset < 48 {
                list.gp_offset += 8;
                unsafe { list.reg_save_area.add(list.gp_offset as usize - 8) }
            } else if T::VECTOR && list.fp_offset < 176 {
                list.fp_offset += 16;
                unsafe { list.reg_save_area.add(list.fp_offset as usize - 16) }
            } else {
                let slot = list.overflow_arg_area;
                list.overflow_arg_area = unsafe { slot.add(8) };
                slot
            };
            unsafe { core::ptr::read_unaligned(slot.cast::<T>()) }
        }
    }
}

/// The register that carries argument number `$n` (from 0).
#[cfg(sex_plain_va)]
#[doc(hidden)]
#[macro_export]
macro_rules! __va_register {
    (0) => { "rdi" };
    (1) => { "rsi" };
    (2) => { "rdx" };
    (3) => { "rcx" };
    (4) => { "r8" };
    (5) => { "r9" };
}

/// The assembly entry of a variadic function with `$n` named arguments: `$entry` calls
/// `$body` with the same named arguments and a pointer to the `va_list` after them.
#[cfg(sex_plain_va)]
#[doc(hidden)]
#[macro_export]
macro_rules! __va_entry {
    ($n:tt, $entry:expr, $body:expr) => {
        core::arch::global_asm!(
            concat!(".globl ", $entry),
            concat!(".type ", $entry, ",@function"),
            concat!($entry, ":"),
            "push rbp",
            "mov rbp, rsp",
            // 176 bytes of register save area, then the 24-byte va_list; rsp stays 16-aligned.
            "sub rsp, 208",
            "mov [rsp], rdi",
            "mov [rsp + 8], rsi",
            "mov [rsp + 16], rdx",
            "mov [rsp + 24], rcx",
            "mov [rsp + 32], r8",
            "mov [rsp + 40], r9",
            // al: how many vector registers the caller used.
            "test al, al",
            "je 2f",
            "movaps [rsp + 48], xmm0",
            "movaps [rsp + 64], xmm1",
            "movaps [rsp + 80], xmm2",
            "movaps [rsp + 96], xmm3",
            "movaps [rsp + 112], xmm4",
            "movaps [rsp + 128], xmm5",
            "movaps [rsp + 144], xmm6",
            "movaps [rsp + 160], xmm7",
            "2:",
            "lea rax, [rsp + 176]",
            concat!("mov dword ptr [rax], 8 * ", stringify!($n)),
            "mov dword ptr [rax + 4], 48",
            // Arguments that did not fit in registers start above the return address.
            "lea r10, [rbp + 16]",
            "mov [rax + 8], r10",
            "mov [rax + 16], rsp",
            concat!("mov ", $crate::__va_register!($n), ", rax"),
            concat!("call ", $body),
            "leave",
            "ret",
            concat!(".size ", $entry, ", . - ", $entry),
        );
    };
}

/// Defines a C-variadic function. Written as the function itself, with two changes: the
/// number of named arguments and the condition under which the name is exported come
/// first, and `;` stands before the name of the argument list in place of `: ...`.
///
/// ```ignore
/// variadic! { 1; any(target_os = "none", target_os = "hermit");
///     pub unsafe extern "C" fn printf(fmt: *const c_char; ap) -> c_int { ... }
/// }
/// ```
#[cfg(not(sex_plain_va))]
macro_rules! variadic {
    ($n:tt; $export:meta; $(#[$meta:meta])* $vis:vis unsafe extern "C" fn $name:ident(
        $($arg:ident: $ty:ty),*; $($ap:tt)+) $(-> $ret:ty)? $body:block) => {
        $(#[$meta])*
        #[cfg_attr($export, no_mangle)]
        $vis unsafe extern "C" fn $name($($arg: $ty,)* $($ap)+: ...) $(-> $ret)? $body
    };
}

// Names: an exported function `f` has the body `__sex_va_f`. One that is not exported
// (a second `printf` for another target, or any of them on a build machine, where the
// name belongs to that machine's C library) has `__sex_va_local_f` and the entry
// `__sex_va_entry_f`. No name is defined twice without export in one build.
#[cfg(sex_plain_va)]
macro_rules! variadic {
    ($n:tt; $export:meta; $(#[$meta:meta])* $vis:vis unsafe extern "C" fn $name:ident(
        $($arg:ident: $ty:ty),*; $($ap:tt)+) $(-> $ret:ty)? $body:block) => {
        // The body, with the list as one more argument, and its entry. (A module of
        // the function's name: assembly is an item, and the names inside must not meet
        // those of the next function.)
        #[allow(non_snake_case, unused_imports)]
        mod $name {
            use super::*;
            #[cfg_attr($export, export_name = concat!("__sex_va_", stringify!($name)))]
            #[cfg_attr(not($export), export_name = concat!("__sex_va_local_", stringify!($name)))]
            unsafe extern "C" fn body($($arg: $ty,)* $($ap)+: $crate::va::VaList<'_>) $(-> $ret)? $body
            #[cfg($export)]
            $crate::__va_entry!($n, stringify!($name), concat!("__sex_va_", stringify!($name)));
            #[cfg(not($export))]
            $crate::__va_entry!($n, concat!("__sex_va_entry_", stringify!($name)),
                concat!("__sex_va_local_", stringify!($name)));
        }
        extern "C" {
            $(#[$meta])*
            #[cfg_attr(not($export), link_name = concat!("__sex_va_entry_", stringify!($name)))]
            $vis fn $name($($arg: $ty,)* ...) $(-> $ret)?;
        }
    };
}

#[cfg(test)]
mod tests {
    use crate::stdio::{snprintf, sscanf};
    use crate::{c_char, c_int};

    fn text(buf: &[u8]) -> &str {
        core::str::from_utf8(&buf[..buf.iter().position(|&b| b == 0).unwrap()]).unwrap()
    }

    /// Arguments from the registers and, past the sixth integer and the eighth
    /// `double`, from the stack, in both builds of this module.
    #[test]
    fn registers_then_stack() {
        let mut buf = [0u8; 256];
        let fmt = c"%d %s %ld %u %x %lld %d %d|%.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f|%s";
        let n = unsafe {
            snprintf(buf.as_mut_ptr().cast(), buf.len(), fmt.as_ptr(),
                -1 as c_int, c"two".as_ptr(), 3_000_000_000i64, 4u32, 0xabcu32, -6_000_000_000i64, 7 as c_int, 8 as c_int,
                0.5f64, 1.5f64, 2.5f64, 3.5f64, 4.5f64, 5.5f64, 6.5f64, 7.5f64, 8.5f64, 9.5f64,
                c"end".as_ptr())
        };
        let want = "-1 two 3000000000 4 abc -6000000000 7 8|0.5 1.5 2.5 3.5 4.5 5.5 6.5 7.5 8.5 9.5|end";
        assert_eq!(text(&buf), want);
        assert_eq!(n as usize, want.len());
    }

    /// No vector register in use (`al` is 0): the entry must not need them.
    #[test]
    fn integers_only_and_pointers_out() {
        let mut buf = [0u8; 64];
        unsafe { snprintf(buf.as_mut_ptr().cast(), buf.len(), c"%s=%d".as_ptr(), c"n".as_ptr(), 42 as c_int) };
        assert_eq!(text(&buf), "n=42");
        let (mut a, mut b): (c_int, c_int) = (0, 0);
        let got = unsafe { sscanf(c"12 -34".as_ptr() as *const c_char, c"%d %d".as_ptr(), &mut a as *mut c_int, &mut b as *mut c_int) };
        assert_eq!((got, a, b), (2, 12, -34));
    }
}
