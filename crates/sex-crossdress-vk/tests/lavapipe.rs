// SPDX-License-Identifier: GPL-3.0-only
//! The bridge against a real Vulkan driver on the test host (Mesa lavapipe in CI).
//!
//! The guest side is the real thing: the generated functions of the guest vulkan-1.dll
//! (`guest/vulkan_stubs.c`, `guest/vulkan_guest.c`) and the triangle test program
//! (`guest/test/vk_triangle.c`), compiled here for the test host into one shared
//! object. Their one host call lands in `Bridge::call`. There is no cell: the "guest
//! address" of a byte is its address in this process plus `DELTA`, an offset that makes
//! every guest address non-canonical. So a pointer the bridge passes to the driver
//! without translating it crashes the test, and a pointer the bridge reads is checked
//! by the kernel (process_vm_readv), as a cell's page tables would.
//!
//! Skipped with a SKIP line where the host has no C compiler, Vulkan headers or Vulkan
//! loader; CROSSDRESS_VK_REQUIRE=1 (set in CI) turns a skip into a failure.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use sex_crossdress_vk::{Bridge, GuestMem};
use std::ffi::{c_void, CStr, CString};
use support::{skip, Host};
use std::path::PathBuf;
use std::process::Command;

mod support;

/// Guest address = host address + DELTA: bit 62 set, so never a valid host address.
const DELTA: u64 = 0x4000_0000_0000_0000;

struct Mem;

fn vm(write: bool, at: u64, len: usize, local: *mut u8) -> bool {
    if len == 0 { return true; }
    if at < DELTA { return false; }
    let l = libc::iovec { iov_base: local as *mut c_void, iov_len: len };
    let r = libc::iovec { iov_base: (at - DELTA) as *mut c_void, iov_len: len };
    let n = unsafe { if write { libc::process_vm_writev(libc::getpid(), &l, 1, &r, 1, 0) } else { libc::process_vm_readv(libc::getpid(), &l, 1, &r, 1, 0) } };
    n == len as isize
}

impl GuestMem for Mem {
    fn read(&self, va: u64, out: &mut [u8]) -> bool { vm(false, va, out.len(), out.as_mut_ptr()) }
    fn write(&mut self, va: u64, data: &[u8]) -> bool { vm(true, va, data.len(), data.as_ptr() as *mut u8) }
    fn expose(&mut self, host: *mut u8, _len: u64) -> Option<u64> { Some(host as u64 + DELTA) }
}

struct World { bridge: Bridge, host: Host, mem: Mem }
static mut WORLD: *mut World = std::ptr::null_mut();

/// What the guest's `crossdress_vk_call` reaches: in a cell this is the VM exit.
unsafe extern "C" fn host_call(index: u64, slots: *const u64) -> u64 {
    let w = &mut *WORLD;
    w.bridge.call(&mut w.mem, &mut w.host, index, slots as u64 + DELTA)
}

fn build_guest() -> Result<PathBuf, String> {
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("libcrossdress_vk_guest_test.so");
    let glue = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("glue.c");
    std::fs::write(&glue, "#include <stdio.h>\nvoid vk_test_say(const char *t) { printf(\"%s\\n\", t); fflush(stdout); }\n").map_err(|e| e.to_string())?;
    let mut c = Command::new(std::env::var("CC").unwrap_or_else(|_| "cc".into()));
    c.args(["-shared", "-fPIC", "-O1", "-Wall", "-Werror", "-DCROSSDRESS_VK_HOST_TEST", "-o"]).arg(&out);
    if let Ok(inc) = std::env::var("CROSSDRESS_VK_INCLUDE") { c.arg("-I").arg(inc); }
    c.arg("-I").arg(here.join("guest")).arg("-I").arg(here.join("guest/test"));
    c.arg(here.join("guest/vulkan_stubs.c")).arg(here.join("guest/vulkan_guest.c")).arg(here.join("guest/test/vk_triangle.c")).arg(&glue);
    let o = c.output().map_err(|e| format!("no C compiler: {e}"))?;
    if !o.status.success() {
        let text = String::from_utf8_lossy(&o.stderr).into_owned();
        if text.contains("vulkan/vulkan_core.h") && text.contains("not found") { return Err("no Vulkan headers".into()); }
        panic!("the guest sources do not compile:\n{text}");
    }
    Ok(out)
}

#[test]
fn windows_triangle_through_the_bridge() {
    let guest = match build_guest() { Ok(p) => p, Err(why) => return skip("lavapipe", &why) };
    let host = match support::host() { Ok(h) => h, Err(why) => return skip("lavapipe", &why) };
    let headless = host.surface.is_some();
    unsafe {
        let mut world = World { bridge: Bridge::new(), host, mem: Mem };
        WORLD = &mut world;

        let path = CString::new(guest.to_str().unwrap()).unwrap();
        let lib = libc::dlopen(path.as_ptr(), libc::RTLD_NOW);
        assert!(!lib.is_null(), "dlopen {}", CStr::from_ptr(libc::dlerror()).to_string_lossy());
        *(libc::dlsym(lib, c"crossdress_vk_host".as_ptr()) as *mut usize) = host_call as *const () as usize;
        *(libc::dlsym(lib, c"vk_test_delta".as_ptr()) as *mut u64) = DELTA;
        let run: unsafe extern "C" fn() -> i32 = std::mem::transmute(libc::dlsym(lib, c"vk_triangle_run".as_ptr()));
        let r = run();
        WORLD = std::ptr::null_mut();
        let c = world.bridge.counters;
        println!("[vk.bridge] result={r} calls={} refused={} copied={} dropped_links={} nulled={} surfaces={}", c.calls, c.refused, c.copied, c.dropped_links, c.nulled, world.host.surfaces);
        if r == 10 { return skip("lavapipe", "the Vulkan loader offers no device"); }
        assert_eq!(r, 0, "the triangle program failed at this step");
        assert_eq!(c.refused, 0, "no call may be refused");
        assert!(c.dropped_links >= 1, "the unknown pNext link was dropped");
        // Wild pointers Vulkan ignores: pQueueFamilyIndices, pImmutableSamplers, two in
        // the viewport state, pTessellationState, two in the descriptor write, pInheritanceInfo.
        assert!(c.nulled >= 3, "ignored pointers were passed as NULL, not followed");
        if headless { assert_eq!(world.host.surfaces, 1); assert_eq!(world.host.window, (0x1_4000_0000, 0x10042), "the Windows handles reach the host as given"); }
    }
}
