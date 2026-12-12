// SPDX-License-Identifier: GPL-3.0-only
//! SexBench: native `#![no_std]` hardware microbenchmark suite for SexOS.
//!
//! Emits structured JSON lines (`[sexbench.result] {...}` and `[sexbench.summary] {...}`)
//! over serial so `scripts/bench_vs_linux.py` can ingest live hardware numbers directly
//! over tether or from captured logs and render a side-by-side SexOS vs Linux table.
#![no_std]
#![no_main]

extern crate alloc;

use alloc::alloc::{alloc, dealloc, Layout};
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
use core::hint::black_box;
use sex_app::{files, Event, Window};

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    sex_pdx::serial_record!("[sexbench.fatal] {}", info);
    sex_pdx::task_finish(1);
}

#[inline(always)]
fn rdtsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// Calibrate TSC cycles per millisecond using `sex_pdx::get_ticks()` (1 kHz).
fn calibrate_tsc_per_ms() -> u64 {
    const WINDOW_MS: u64 = 20;
    const MAX_SPIN: u64 = 50_000_000;

    let t_init = sex_pdx::get_ticks();
    let mut spins = 0u64;
    let mut t_start = t_init;
    while t_start == t_init && spins < MAX_SPIN {
        t_start = sex_pdx::get_ticks();
        spins = spins.wrapping_add(1);
    }
    let c_start = rdtsc();
    let mut t_now = t_start;
    spins = 0;
    while t_now.saturating_sub(t_start) < WINDOW_MS && spins < MAX_SPIN {
        t_now = sex_pdx::get_ticks();
        spins = spins.wrapping_add(1);
    }
    let c_end = rdtsc();
    let dt_ms = t_now.saturating_sub(t_start);
    let dc = c_end.saturating_sub(c_start);
    if dt_ms == 0 || dc < 100_000 {
        // Fallback: 2.5 GHz nominal TSC
        2_500_000
    } else {
        (dc / dt_ms).max(1)
    }
}

/// Convert TSC cycles to nanoseconds (integer, rounded).
#[inline]
fn cycles_to_ns(cycles: u64, tsc_per_ms: u64) -> u64 {
    let num = (cycles as u128) * 1_000_000u128 + (tsc_per_ms as u128 / 2);
    (num / (tsc_per_ms.max(1) as u128)) as u64
}

/// Convert TSC cycles per op into hundredths of a nanosecond (`ns * 100`).
#[inline]
fn ns_per_op_x100(cycles: u64, ops: u64, tsc_per_ms: u64) -> u64 {
    let denom = (ops.max(1) as u128) * (tsc_per_ms.max(1) as u128);
    let num = (cycles as u128) * 100_000_000u128 + (denom / 2);
    (num / denom) as u64
}

/// Convert TSC cycles per op into hundredths of a microsecond (`us * 100`).
#[inline]
fn us_per_op_x100(cycles: u64, ops: u64, tsc_per_ms: u64) -> u64 {
    let denom = (ops.max(1) as u128) * (tsc_per_ms.max(1) as u128);
    let num = (cycles as u128) * 100_000u128 + (denom / 2);
    (num / denom) as u64
}

/// Convert total bytes and elapsed cycles into hundredths of MB/s (10^6 bytes/s * 100).
#[inline]
fn mb_s_x100(bytes: u64, cycles: u64, tsc_per_ms: u64) -> u64 {
    let ns = cycles_to_ns(cycles, tsc_per_ms).max(1) as u128;
    // bytes / (ns / 1e9) / 1e6 * 100 = bytes * 100_000 / ns
    let num = (bytes as u128) * 100_000u128 + (ns / 2);
    (num / ns) as u64
}

struct Metrics {
    tsc_khz: u64,
    syscall_ticks_ns_x100: u64,
    mem_alloc_4k_ns_x100: u64,
    memcpy_1m_mb_s_x100: u64,
    alpha_blend_1080p_us_x100: u64,
    sha256_mb_s_x100: u64,
    fs_seq_read_mb_s_x100: u64,
    fs_stat_us_x100: u64,
    fs_ok: bool,
}

fn emit_result(
    report: &mut String,
    metric: &str,
    val_x100: u64,
    unit: &str,
    ops: u64,
    cycles_per_op: u64,
    lower_is_better: bool,
) {
    let whole = val_x100 / 100;
    let frac = val_x100 % 100;
    sex_pdx::serial_record!(
        "[sexbench.result] {{\"metric\":\"{}\",\"value\":{}.{:02},\"unit\":\"{}\",\"ops\":{},\"cycles_per_op\":{},\"lower_is_better\":{}}}",
        metric,
        whole,
        frac,
        unit,
        ops,
        cycles_per_op,
        if lower_is_better { "true" } else { "false" }
    );
    let _ = writeln!(
        report,
        "{:<24} {:>10}.{:02} {:<6} ({} cyc/op)",
        metric, whole, frac, unit, cycles_per_op
    );
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency SHA-256 (FIPS 180-4) for `#![no_std]` throughput
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    #[inline]
    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        let mut i = 0;
        while i < 16 {
            let j = i * 4;
            w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
            i += 1;
        }
        while i < 64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
            i += 1;
        }
        let mut a = state[0];
        let mut b = state[1];
        let mut c = state[2];
        let mut d = state[3];
        let mut e = state[4];
        let mut f = state[5];
        let mut g = state[6];
        let mut h = state[7];

        let mut r = 0;
        while r < 64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[r])
                .wrapping_add(w[r]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
            r += 1;
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        let mut offset = 0usize;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            offset += take;
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while offset + 64 <= data.len() {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[offset..offset + 64]);
            Self::compress(&mut self.state, &block);
            offset += 64;
        }
        if offset < data.len() {
            let rem = data.len() - offset;
            self.buf[..rem].copy_from_slice(&data[offset..]);
            self.buf_len = rem;
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            let bytes = word.to_be_bytes();
            out[i * 4..i * 4 + 4].copy_from_slice(&bytes);
        }
        out
    }
}

fn sha256_self_check() -> bool {
    let mut h = Sha256::new();
    h.update(b"abc");
    let digest = h.finalize();
    // NIST SHA-256("abc") = ba7816bf 8f01cfea ...
    digest[0] == 0xba && digest[1] == 0x78 && digest[2] == 0x16 && digest[3] == 0xbf
}

// ---------------------------------------------------------------------------
// 1920x1080 ARGB Porter-Duff src-over alpha blend
// ---------------------------------------------------------------------------

#[inline(always)]
fn blend_pixel(dst: u32, src: u32) -> u32 {
    let sa = src >> 24;
    let inv = 255 - sa;
    let sr = (src >> 16) & 0xFF;
    let sg = (src >> 8) & 0xFF;
    let sb = src & 0xFF;
    let dr = (dst >> 16) & 0xFF;
    let dg = (dst >> 8) & 0xFF;
    let db = dst & 0xFF;
    let r = (sr * sa + dr * inv + 128) >> 8;
    let g = (sg * sa + dg * inv + 128) >> 8;
    let b = (sb * sa + db * inv + 128) >> 8;
    0xFF00_0000 | (r << 16) | (g << 8) | b
}

// ---------------------------------------------------------------------------
// Benchmark runner
// ---------------------------------------------------------------------------

const MIB: usize = 1024 * 1024;
const PIXELS_1080P: usize = 1920 * 1080;
const BENCH_FILE: &[u8] = b"sexbench.dat";

fn run_suite(window: &mut Window, report: &mut String) -> Metrics {
    let tsc_per_ms = calibrate_tsc_per_ms();
    let _ = writeln!(report, "SexBench (TSC ~{} kHz)\n", tsc_per_ms);

    // 1. syscall_ticks_ns: raw kernel syscall round-trip via get_ticks()
    let n_sys: u64 = 50_000;
    let c0 = rdtsc();
    let mut acc = 0u64;
    for _ in 0..n_sys {
        acc = acc.wrapping_add(sex_pdx::get_ticks());
    }
    let c_sys = rdtsc().saturating_sub(c0);
    black_box(acc);
    let syscall_ticks_ns_x100 = ns_per_op_x100(c_sys, n_sys, tsc_per_ms);
    emit_result(
        report,
        "syscall_ticks_ns",
        syscall_ticks_ns_x100,
        "ns",
        n_sys,
        c_sys / n_sys,
        true,
    );

    // 2. mem_alloc_4k_ns: 4 KiB page-aligned alloc / touch / free
    let n_alloc: u64 = 1_024;
    let mut mem_alloc_4k_ns_x100 = 0u64;
    if let Ok(layout) = Layout::from_size_align(4096, 4096) {
        let c0 = rdtsc();
        let mut completed = 0u64;
        for i in 0..n_alloc {
            let ptr = unsafe { alloc(layout) };
            if ptr.is_null() {
                break;
            }
            unsafe {
                core::ptr::write_volatile(ptr, (i & 0xFF) as u8);
                core::ptr::write_volatile(ptr.add(4095), ((i >> 4) & 0xFF) as u8);
                black_box(core::ptr::read_volatile(ptr));
                dealloc(ptr, layout);
            }
            completed += 1;
        }
        let c_alloc = rdtsc().saturating_sub(c0);
        if completed > 0 {
            mem_alloc_4k_ns_x100 = ns_per_op_x100(c_alloc, completed, tsc_per_ms);
            emit_result(
                report,
                "mem_alloc_4k_ns",
                mem_alloc_4k_ns_x100,
                "ns",
                completed,
                c_alloc / completed,
                true,
            );
        }
    }

    // 3. memcpy_1m_mb_s: 1 MiB sequential memory bandwidth (64 MiB total)
    let mut memcpy_1m_mb_s_x100 = 0u64;
    let mut src_1m: Vec<u8> = Vec::new();
    let mut dst_1m: Vec<u8> = Vec::new();
    if src_1m.try_reserve_exact(MIB).is_ok() && dst_1m.try_reserve_exact(MIB).is_ok() {
        src_1m.resize(MIB, 0x5Au8);
        dst_1m.resize(MIB, 0u8);
        let iters: u64 = 64;
        let c0 = rdtsc();
        for i in 0..iters {
            src_1m[0] = (i & 0xFF) as u8;
            dst_1m.copy_from_slice(&src_1m);
            black_box(dst_1m[MIB - 1]);
        }
        let c_cpy = rdtsc().saturating_sub(c0);
        let total_bytes = iters * (MIB as u64);
        memcpy_1m_mb_s_x100 = mb_s_x100(total_bytes, c_cpy, tsc_per_ms);
        emit_result(
            report,
            "memcpy_1m_mb_s",
            memcpy_1m_mb_s_x100,
            "MB/s",
            iters,
            c_cpy / iters,
            false,
        );
    }

    // 4. sha256_mb_s: pure-Rust SHA-256 over 8 MiB (reuse src_1m)
    let mut sha256_mb_s_x100 = 0u64;
    if sha256_self_check() && src_1m.len() == MIB {
        let iters: u64 = 8;
        let c0 = rdtsc();
        let mut hasher = Sha256::new();
        for _ in 0..iters {
            hasher.update(&src_1m);
        }
        let digest = hasher.finalize();
        let c_sha = rdtsc().saturating_sub(c0);
        black_box(digest[0]);
        let total_bytes = iters * (MIB as u64);
        sha256_mb_s_x100 = mb_s_x100(total_bytes, c_sha, tsc_per_ms);
        emit_result(
            report,
            "sha256_mb_s",
            sha256_mb_s_x100,
            "MB/s",
            iters,
            c_sha / iters,
            false,
        );
    }
    drop(src_1m);
    drop(dst_1m);

    // 5. alpha_blend_1080p_us: 1920x1080 ARGB surface alpha blend
    let mut alpha_blend_1080p_us_x100 = 0u64;
    let mut dst_fb: Vec<u32> = Vec::new();
    let mut src_fb: Vec<u32> = Vec::new();
    if dst_fb.try_reserve_exact(PIXELS_1080P).is_ok()
        && src_fb.try_reserve_exact(PIXELS_1080P).is_ok()
    {
        dst_fb.resize(PIXELS_1080P, 0xFF20_3040u32);
        src_fb.resize(PIXELS_1080P, 0x80C0_9060u32);
        let frames: u64 = 4;
        let c0 = rdtsc();
        for _ in 0..frames {
            for (d, &s) in dst_fb.iter_mut().zip(src_fb.iter()) {
                *d = blend_pixel(*d, s);
            }
            black_box(dst_fb[PIXELS_1080P - 1]);
        }
        let c_blend = rdtsc().saturating_sub(c0);
        alpha_blend_1080p_us_x100 = us_per_op_x100(c_blend, frames, tsc_per_ms);
        emit_result(
            report,
            "alpha_blend_1080p_us",
            alpha_blend_1080p_us_x100,
            "us",
            frames,
            c_blend / frames,
            true,
        );
    }
    drop(dst_fb);
    drop(src_fb);

    // 6 & 7. fs_seq_read_mb_s & fs_stat_us via SexFS (`sex_app::files`)
    let mut fs_seq_read_mb_s_x100 = 0u64;
    let mut fs_stat_us_x100 = 0u64;
    let mut fs_ok = false;
    let mut fs_buf: Vec<u8> = Vec::new();
    let fs_len = 4 * MIB;
    if fs_buf.try_reserve_exact(fs_len).is_ok() {
        fs_buf.resize(fs_len, 0xA5u8);
        if files::write(window, BENCH_FILE, &fs_buf).is_ok() && files::sync(window).is_ok() {
            let c0 = rdtsc();
            let got = files::read(window, BENCH_FILE, &mut fs_buf);
            let c_read = rdtsc().saturating_sub(c0);
            if got == Ok(fs_len) {
                fs_seq_read_mb_s_x100 = mb_s_x100(fs_len as u64, c_read, tsc_per_ms);
                emit_result(
                    report,
                    "fs_seq_read_mb_s",
                    fs_seq_read_mb_s_x100,
                    "MB/s",
                    1,
                    c_read,
                    false,
                );
                let n_stat: u64 = 500;
                let c0 = rdtsc();
                let mut ok_stats = 0u64;
                for _ in 0..n_stat {
                    if files::size(window, BENCH_FILE) == Ok(fs_len as u64) {
                        ok_stats += 1;
                    }
                }
                let c_stat = rdtsc().saturating_sub(c0);
                if ok_stats > 0 {
                    fs_stat_us_x100 = us_per_op_x100(c_stat, ok_stats, tsc_per_ms);
                    emit_result(
                        report,
                        "fs_stat_us",
                        fs_stat_us_x100,
                        "us",
                        ok_stats,
                        c_stat / ok_stats,
                        true,
                    );
                    fs_ok = true;
                }
            }
            let _ = files::remove(window, BENCH_FILE);
        }
    }

    Metrics {
        tsc_khz: tsc_per_ms,
        syscall_ticks_ns_x100,
        mem_alloc_4k_ns_x100,
        memcpy_1m_mb_s_x100,
        alpha_blend_1080p_us_x100,
        sha256_mb_s_x100,
        fs_seq_read_mb_s_x100,
        fs_stat_us_x100,
        fs_ok,
    }
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    let mut window = Window::open();
    window.title(b"SexBench");

    let mut arg_buf = [0u8; sex_pdx::fs::ARGS_MAX];
    let args = files::args(&mut window, &mut arg_buf);
    let auto_close = args == b"--once" || args == b"once";

    let mut report = String::new();
    let m = run_suite(&mut window, &mut report);

    sex_pdx::serial_record!(
        "[sexbench.summary] {{\"os\":\"sexos\",\"tsc_khz\":{},\"fs_ok\":{},\"metrics\":{{\"syscall_ticks_ns\":{}.{:02},\"mem_alloc_4k_ns\":{}.{:02},\"memcpy_1m_mb_s\":{}.{:02},\"alpha_blend_1080p_us\":{}.{:02},\"sha256_mb_s\":{}.{:02},\"fs_seq_read_mb_s\":{}.{:02},\"fs_stat_us\":{}.{:02}}}}}",
        m.tsc_khz,
        if m.fs_ok { "true" } else { "false" },
        m.syscall_ticks_ns_x100 / 100,
        m.syscall_ticks_ns_x100 % 100,
        m.mem_alloc_4k_ns_x100 / 100,
        m.mem_alloc_4k_ns_x100 % 100,
        m.memcpy_1m_mb_s_x100 / 100,
        m.memcpy_1m_mb_s_x100 % 100,
        m.alpha_blend_1080p_us_x100 / 100,
        m.alpha_blend_1080p_us_x100 % 100,
        m.sha256_mb_s_x100 / 100,
        m.sha256_mb_s_x100 % 100,
        m.fs_seq_read_mb_s_x100 / 100,
        m.fs_seq_read_mb_s_x100 % 100,
        m.fs_stat_us_x100 / 100,
        m.fs_stat_us_x100 % 100
    );
    sex_pdx::serial_record!("[sexbench.done] target={} task={}", window.target, window.task);

    let _ = writeln!(report, "\nDone. F11 closes.");
    window.show(report.as_bytes());
    if auto_close {
        window.close();
    }
    loop {
        if let Event::Close = window.next() {
            window.close();
        }
    }
}
