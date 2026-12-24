#!/usr/bin/env python3
"""Host test compiling kernel/src/mesh_stats.rs to verify OP_IDLE_WAKEUPS bounds, saturation, and register hygiene."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class IdleWakeupsProbeTest(unittest.TestCase):
    def test_kernel_mesh_stats_op_idle_wakeups(self):
        src = (ROOT / "kernel" / "src" / "mesh_stats.rs").read_text(encoding="utf-8")
        # Substitute the x86_64 intrinsic only in the temporary host harness so the test runs on ARM64 and x86_64.
        self.assertIn("core::arch::x86_64::_rdtsc()", src)
        harness_src = src.replace("core::arch::x86_64::_rdtsc()", "crate::fake_rdtsc()")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mesh_path = tmp_path / "mesh_stats.rs"
            mesh_path.write_text(harness_src, encoding="utf-8")
            main_path = tmp_path / "main.rs"
            main_path.write_text(
                f"""
extern crate self as sex_pdx;
use std::sync::atomic::{{AtomicU64, AtomicUsize, Ordering}};

pub mod system_stats {{
    pub const SYS_STATS: u64 = 87;
    pub const OK: u64 = 0;
    pub const INVALID: u64 = 1;
    pub const NONE: u64 = 2;
}}
#[path = {json.dumps(str(ROOT / "crates" / "sex-pdx" / "src" / "mesh_stats.rs"))}]
pub mod mesh_stats;

static USAGE: [AtomicU64; 7] = [const {{ AtomicU64::new(0) }}; 7];
static COUNT: AtomicUsize = AtomicUsize::new(0);
static TSC: AtomicU64 = AtomicU64::new(0x1234_5678);

pub unsafe fn fake_rdtsc() -> u64 {{ TSC.load(Ordering::Relaxed) }}
pub mod interrupts {{
    #[derive(Default, PartialEq, Eq, Debug)]
    pub struct SyscallRegs {{ pub rdi: u64, pub rsi: u64, pub rdx: u64, pub r10: u64, pub r8: u64 }}
}}
pub mod cpu_account {{
    pub fn core_view(core: usize, _t: u64) -> Option<(u64, u32)> {{
        (core == 0).then_some((42, 7))
    }}
}}
pub mod program_frames {{
    pub fn lent() -> u64 {{ 1 }}
    pub fn peak() -> u64 {{ 2 }}
    pub fn base() -> u64 {{ 3 }}
}}
pub mod hal {{
    pub mod acpi {{
        use std::sync::atomic::Ordering;
        pub fn idle_usage() -> ([u64; 7], usize) {{
            let mut out = [0u64; 7];
            for (i, slot) in crate::USAGE.iter().enumerate() {{ out[i] = slot.load(Ordering::Relaxed); }}
            (out, crate::COUNT.load(Ordering::Relaxed))
        }}
    }}
}}
pub mod capability {{ pub enum CapabilityData {{ Domain(u32) }} }}
pub mod ipc {{
    pub const MAX_DOMAINS: usize = 64;
    pub struct Cap {{ pub data: crate::capability::CapabilityData }}
    pub struct Table;
    impl Table {{ pub fn find(&self, _id: usize) -> Option<Cap> {{ None }} }}
    pub struct Pd {{ pub cap_table: *const Table, pub pku_key: u8 }}
    pub struct Reg;
    impl Reg {{ pub fn get(&self, _pd: u32) -> Option<Pd> {{ None }} }}
    pub static DOMAIN_REGISTRY: Reg = Reg;
}}

#[path = {json.dumps(str(mesh_path))}]
mod kernel_mesh_stats;

fn set_usage(vals: [u64; 7], count: usize) {{
    for (slot, v) in USAGE.iter().zip(vals) {{ slot.store(v, Ordering::Relaxed); }}
    COUNT.store(count, Ordering::Relaxed);
}}

fn main() {{
    // 1. HLT only (n = 0): ignores slots 1..=6.
    set_usage([100, 999, 999, 0, 0, 0, 0], 0);
    let mut r = interrupts::SyscallRegs {{ rdi: mesh_stats::OP_IDLE_WAKEUPS, rsi: 9, rdx: 9, r10: 9, r8: 9 }};
    assert_eq!(kernel_mesh_stats::syscall(&mut r), Some(mesh_stats::OK));
    assert_eq!((r.rsi, r.rdx, r.r10, r.r8), (100, 0x1234_5678, 0, 0));

    // 2. HLT + 2 C-states (n = 2): sums indices 0..=2 only.
    set_usage([10, 20, 30, 400, 0, 0, 0], 2);
    let mut r = interrupts::SyscallRegs {{ rdi: mesh_stats::OP_IDLE_WAKEUPS, r10: 7, r8: 8, ..Default::default() }};
    assert_eq!(kernel_mesh_stats::syscall(&mut r), Some(mesh_stats::OK));
    assert_eq!((r.rsi, r.rdx, r.r10, r.r8), (60, 0x1234_5678, 0, 0));

    // 3. Out-of-bounds count (n = 6, 99, usize::MAX): never panics, bounds to usage.len().
    for n in [6, 99, usize::MAX] {{
        set_usage([1, 2, 3, 4, 5, 6, 7], n);
        let mut r = interrupts::SyscallRegs {{ rdi: mesh_stats::OP_IDLE_WAKEUPS, ..Default::default() }};
        assert_eq!(kernel_mesh_stats::syscall(&mut r), Some(mesh_stats::OK));
        assert_eq!(r.rsi, 28);
    }}

    // 4. Saturation on overflow: never wraps.
    set_usage([u64::MAX, 5, 0, 0, 0, 0, 0], 1);
    let mut r = interrupts::SyscallRegs {{ rdi: mesh_stats::OP_IDLE_WAKEUPS, ..Default::default() }};
    assert_eq!(kernel_mesh_stats::syscall(&mut r), Some(mesh_stats::OK));
    assert_eq!(r.rsi, u64::MAX);

    // 5. Unknown op leaves regs untouched.
    let mut r = interrupts::SyscallRegs {{ rdi: 0, rsi: 11, rdx: 22, r10: 33, r8: 44 }};
    assert_eq!(kernel_mesh_stats::syscall(&mut r), None);
    assert_eq!(r, interrupts::SyscallRegs {{ rdi: 0, rsi: 11, rdx: 22, r10: 33, r8: 44 }});

    // 6. OP_CORE invalid clears output registers.
    let mut r = interrupts::SyscallRegs {{ rdi: mesh_stats::OP_CORE, rsi: 9, rdx: 22, r10: 33, r8: 44 }};
    assert_eq!(kernel_mesh_stats::syscall(&mut r), Some(mesh_stats::INVALID));
    assert_eq!((r.rsi, r.rdx, r.r10, r.r8), (0, 0, 0, 0));

    // 7. Rate calculation checks via sex_pdx::mesh_stats::wakeups_per_s_x100.
    assert_eq!(mesh_stats::wakeups_per_s_x100(100, 185, 2_000), 4_250);
    assert_eq!(mesh_stats::wakeups_per_s_x100(100, 185, 0), 0);
    assert_eq!(mesh_stats::wakeups_per_s_x100(500, 100, 2_000), 0);
    assert_eq!(mesh_stats::wakeups_per_s_x100(0, u64::MAX, 2_000), u64::MAX);
}}
""",
                encoding="utf-8",
            )
            bin_path = tmp_path / "probe_test"
            compile_res = subprocess.run(
                ["rustc", "--edition=2021", str(main_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(compile_res.returncode, 0, compile_res.stderr)
            run_res = subprocess.run([str(bin_path)], capture_output=True, text=True)
            self.assertEqual(run_res.returncode, 0, run_res.stderr)

    def test_sex_pdx_mesh_stats_unit_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lib_path = tmp_path / "lib.rs"
            lib_path.write_text(
                f"""
pub const SLOT_SHELL: u64 = 6;
pub fn pdx_call(_: u64, _: u64, _: u64, _: u64, _: u64) -> (u64, u64) {{ unreachable!() }}
#[path = {json.dumps(str(ROOT / "crates" / "sex-pdx" / "src" / "system_stats.rs"))}]
pub mod system_stats;
#[path = {json.dumps(str(ROOT / "crates" / "sex-pdx" / "src" / "mesh_stats.rs"))}]
pub mod mesh_stats;
""",
                encoding="utf-8",
            )
            bin_path = tmp_path / "mesh_stats_tests"
            compile_res = subprocess.run(
                ["rustc", "--edition=2021", "--test", str(lib_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(compile_res.returncode, 0, compile_res.stderr)
            run_res = subprocess.run([str(bin_path)], capture_output=True, text=True)
            self.assertEqual(run_res.returncode, 0, run_res.stderr)


if __name__ == "__main__":
    unittest.main()
