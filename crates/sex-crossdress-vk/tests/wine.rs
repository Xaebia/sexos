// SPDX-License-Identifier: GPL-3.0-only
//! The bridge as Windows programs find it: `vulkan-1.dll` in `C:\windows\system32`.
//! vk_triangle_dll.exe imports the DLL; Wine's own loader (ntdll.dll, running in the
//! cell) finds it, maps it and fixes the program's imports, as it will for DXVK and
//! VKD3D. The driver is the test host's (lavapipe). Needs Wine's PE DLLs
//! (CROSSDRESS_WINE_DIR, scripts/fetch_wine_pe.sh), clang, lld-link and a Vulkan loader.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
use sex_crossdress::cell::Cell;
use sex_crossdress::process::{Stop, VULKAN_CALLBACK};
use sex_crossdress_vk::cell::CellMem;
use sex_crossdress_vk::Bridge;
use std::path::PathBuf;
use std::process::Command;

#[path = "../../sex-crossdress/tests/common/mod.rs"]
mod common;
mod support;
use common::native::{Native, NATIVE};
use support::skip;

struct Program { text: Vec<u8>, bridge: Bridge, vulkan: support::Host }

impl sex_crossdress::process::Host for Program {
    fn output(&mut self, _: u32, b: &[u8]) { self.text.extend_from_slice(b); }
    fn now_ms(&mut self) -> u64 { 1 }
    fn sleep(&mut self, _: u32) {}
    fn callback(&mut self, n: u32, args: [u64; 4], cell: &mut Cell) -> u64 {
        if n != VULKAN_CALLBACK { return 0; }
        self.bridge.call_batched(&mut CellMem(cell), &mut self.vulkan, args[0], args[1], args[2], args[3])
    }
}

/// (vulkan-1.dll, vk_triangle_dll.exe)
fn build() -> Result<(Vec<u8>, Vec<u8>), String> {
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let (dll, exe) = (tmp.join("vulkan-1.dll"), tmp.join("vk_triangle_dll.exe"));
    for tool in ["clang", "lld-link", "llvm-dlltool"] {
        if Command::new(tool).arg("--version").output().is_err() { return Err(format!("no {tool}")); }
    }
    let inc = std::env::var("CROSSDRESS_VK_INCLUDE").unwrap_or_else(|_| "/usr/include".into());
    if !std::path::Path::new(&inc).join("vulkan/vulkan_core.h").exists() { return Err("no Vulkan headers".into()); }
    let o = Command::new("bash").arg(here.join("guest/build_dll.sh")).arg(&dll).arg(&inc).arg(&exe).output().map_err(|e| e.to_string())?;
    assert!(o.status.success(), "vulkan-1.dll does not build:\n{}", String::from_utf8_lossy(&o.stderr));
    Ok((std::fs::read(dll).unwrap(), std::fs::read(exe).unwrap()))
}

#[test]
fn wines_loader_loads_vulkan_1_dll_and_the_triangle_runs() {
    if std::env::var_os("CROSSDRESS_WINE_DIR").is_none() { return skip("wine", "no CROSSDRESS_WINE_DIR (scripts/fetch_wine_pe.sh)"); }
    let (dll, exe) = match build() { Ok(b) => b, Err(why) => return skip("wine", &why) };
    let vulkan = match support::host() { Ok(h) => h, Err(why) => return skip("wine", &why) };
    let headless = vulkan.surface.is_some();
    let _one = NATIVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut p) = common::wine_process(&exe, "C:\\test\\vk_triangle_dll.exe") else { return skip("wine", "Wine's DLLs are not all there") };
    p.nt.add_file(&sex_crossdress::nt::normalize("C:\\windows\\system32\\vulkan-1.dll"), dll);
    let Some(mut cpu) = Native::new(&mut p.cell) else { return skip("wine", "the guest addresses are taken in this process") };
    let mut program = Program { text: Vec::new(), bridge: Bridge::new(), vulkan };
    let stop = sex_crossdress::wine::run(&mut p, &mut cpu, &mut program);
    drop(cpu);
    let text = String::from_utf8_lossy(&program.text);
    for line in text.lines() { println!("[vk.wine.out] {line}"); }
    let c = program.bridge.counters;
    println!("[vk.wine] stop={stop:?} calls={} refused={} copied={} nulled={} syscalls={} exits={}", c.calls, c.refused, c.copied, c.nulled, p.counters.syscalls, p.counters.exits);
    if stop == Stop::Exited(10) { return skip("wine", "the Vulkan loader offers no device"); }
    assert_eq!(stop, Stop::Exited(0), "the Windows program's checks passed");
    assert!(text.contains(if headless { "[vk.triangle] PASS triangle=1 swapchain=1" } else { "[vk.triangle] PASS triangle=1 swapchain=0" }));
    assert_eq!(c.refused, 0);
    if headless { assert_eq!(program.vulkan.window, (0x1_4000_0000, 0x10042), "the Windows handles reach the host as given"); }
}
