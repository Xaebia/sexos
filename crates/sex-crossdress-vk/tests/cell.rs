// SPDX-License-Identifier: GPL-3.0-only
//! The bridge end to end on the test host: vk_triangle.exe, a real 64-bit Windows
//! program (guest/test, built here with clang and lld-link), runs in a Crossdress cell
//! and draws its triangle with the host's Vulkan driver (Mesa lavapipe in CI).
//!
//! What this adds to tests/lavapipe.rs: the guest functions compiled for Windows (the
//! Microsoft x64 calling convention, floats included), the host call through the cell's
//! callback thunk, guest memory read through the cell's own page tables, and
//! vkMapMemory through `Cell::lend`. The vCPU is the native one of sex-crossdress's
//! tests (no /dev/kvm needed).
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use drag_vmm::memory::Ram;
use drag_vmm::vmm::Vcpu;
use sex_crossdress::cell::Cell;
use sex_crossdress::process::{Stop, WinProcess, VULKAN_CALLBACK};
use sex_crossdress_vk::cell::CellMem;
use sex_crossdress_vk::Bridge;
use std::path::PathBuf;
use std::process::Command;

#[path = "../../sex-crossdress/tests/common/mod.rs"]
mod common;
mod support;
use common::native::{Native, NATIVE};
use support::skip;

struct Program { text: Vec<u8>, bridge: Bridge, vulkan: support::Host, lent_most: usize }

impl sex_crossdress::process::Host for Program {
    fn output(&mut self, _: u32, b: &[u8]) { self.text.extend_from_slice(b); }
    fn now_ms(&mut self) -> u64 { 1 }
    fn sleep(&mut self, _: u32) {}
    fn callback(&mut self, n: u32, args: [u64; 4], cell: &mut Cell) -> u64 {
        if n != VULKAN_CALLBACK { return 0; }
        let r = self.bridge.call_batched(&mut CellMem(cell), &mut self.vulkan, args[0], args[1], args[2], args[3]);
        self.lent_most = self.lent_most.max(cell.lent().len());
        r
    }
}

fn build_exe() -> Result<PathBuf, String> {
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("vk_triangle.exe");
    for tool in ["clang", "lld-link", "llvm-dlltool"] {
        if Command::new(tool).arg("--version").output().is_err() { return Err(format!("no {tool}")); }
    }
    let inc = std::env::var("CROSSDRESS_VK_INCLUDE").unwrap_or_else(|_| "/usr/include".into());
    if !std::path::Path::new(&inc).join("vulkan/vulkan_core.h").exists() { return Err("no Vulkan headers".into()); }
    let o = Command::new("bash").arg(here.join("guest/test/build.sh")).arg(&out).arg(&inc).output().map_err(|e| e.to_string())?;
    assert!(o.status.success(), "vk_triangle.exe does not build:\n{}", String::from_utf8_lossy(&o.stderr));
    Ok(out)
}

#[test]
fn a_windows_vulkan_triangle_runs_in_a_cell() {
    let exe = match build_exe() { Ok(p) => p, Err(why) => return skip("cell", &why) };
    let vulkan = match support::host() { Ok(h) => h, Err(why) => return skip("cell", &why) };
    let headless = vulkan.surface.is_some();
    let _one = NATIVE.lock().unwrap_or_else(|e| e.into_inner());
    let file = std::fs::read(exe).unwrap();
    let mut p = WinProcess::load(Ram::new(64 << 20).unwrap(), &file).unwrap();
    let Some(mut cpu) = Native::new(&mut p.cell) else { return skip("cell", "the guest addresses are taken in this process") };
    let mut program = Program { text: Vec::new(), bridge: Bridge::new(), vulkan, lent_most: 0 };
    cpu.set_state(&p.initial_state()).unwrap();
    let stop = p.run(&mut cpu, &mut program);
    drop(cpu);
    let text = String::from_utf8_lossy(&program.text);
    for line in text.lines() { println!("[vk.cell.out] {line}"); }
    let c = program.bridge.counters;
    println!("[vk.cell] stop={stop:?} calls={} refused={} copied={} dropped_links={} nulled={} lent_most={} exits={}", c.calls, c.refused, c.copied, c.dropped_links, c.nulled, program.lent_most, p.counters.exits);
    if stop == Stop::Exited(10) { return skip("cell", "the Vulkan loader offers no device"); }
    assert_eq!(stop, Stop::Exited(0), "the Windows program's checks passed");
    assert!(text.contains(if headless { "[vk.triangle] PASS triangle=1 swapchain=1" } else { "[vk.triangle] PASS triangle=1 swapchain=0" }));
    assert_eq!(c.refused, 0);
    if headless { assert_eq!(program.vulkan.window, (0x1_4000_0000, 0x10042), "the Windows handles reach the host as given"); }
    assert_eq!(program.lent_most, 1, "the mapped buffer was lent into the cell");
    assert!(p.cell.lent().is_empty(), "and taken back at vkUnmapMemory");
}
