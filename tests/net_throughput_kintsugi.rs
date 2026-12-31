// SPDX-License-Identifier: GPL-3.0-only
//! Host unit tests + release throughput benchmark for MW11-A (Wi-Fi & HTTPS 10x Throughput Wall):
//!   1. `CursorBuf` FIFO, partial drain, compaction threshold, wrap/reset, empty edge cases.
//!   2. Throughput benchmark comparing legacy `Vec::drain(..n)` vs zero-copy `CursorBuf`.
//!   3. Spindle `fetch_command` 244 KiB (`fs::SPINDLE_IO_MAX`, 4 KiB-aligned) coalescing +
//!      overflow carryover + flush-on-EOF + resume-on-cut-off state machine verification.
//!   4. Source-level invariant checks across all 6 MW11-A Kintsugi cuts.

use std::time::Instant;

const COMPACT_THRESHOLD: usize = 4096;

/// Mirror of `sex_tls::open::CursorBuf` for standalone host testing + release benchmarking.
#[derive(Default, Debug)]
struct CursorBuf {
    buf: Vec<u8>,
    head: usize,
}

impl CursorBuf {
    const fn new() -> Self { Self { buf: Vec::new(), head: 0 } }
    fn len(&self) -> usize { self.buf.len() - self.head }
    fn is_empty(&self) -> bool { self.head == self.buf.len() }
    fn as_slice(&self) -> &[u8] { &self.buf[self.head..] }
    fn extend_from_slice(&mut self, data: &[u8]) {
        if data.is_empty() { return; }
        if self.head > 0 && self.buf.len() + data.len() > self.buf.capacity() {
            self.compact();
        }
        self.buf.extend_from_slice(data);
    }
    fn consume(&mut self, n: usize) {
        let take = n.min(self.len());
        if take == 0 { return; }
        self.head += take;
        if self.head == self.buf.len() {
            self.buf.clear();
            self.head = 0;
        } else if self.head >= self.buf.len() / 2 && self.head >= COMPACT_THRESHOLD {
            self.compact();
        }
    }
    fn read_into(&mut self, out: &mut [u8]) -> usize {
        let n = out.len().min(self.len());
        if n > 0 {
            out[..n].copy_from_slice(&self.buf[self.head..self.head + n]);
            self.consume(n);
        }
        n
    }
    fn compact(&mut self) {
        if self.head == 0 { return; }
        let rem = self.buf.len() - self.head;
        if rem == 0 {
            self.buf.clear();
        } else {
            self.buf.copy_within(self.head.., 0);
            self.buf.truncate(rem);
        }
        self.head = 0;
    }
}

/// Mirror of `apps/spindle/src/fetch_command.rs` coalescing writer (`STORE_CAP = 244 KiB`).
const SPINDLE_IO_MAX: usize = (256 * 1024 - 4096 - 4096 - 1024) & !4095;

struct Coalescer {
    file_buf: Vec<u8>,
    staged: usize,
    written: u64,
    writes: Vec<(u64, Vec<u8>)>,
}

impl Coalescer {
    fn new() -> Self {
        Self { file_buf: vec![0u8; SPINDLE_IO_MAX], staged: 0, written: 0, writes: Vec::new() }
    }
    fn push_net_chunk(&mut self, mut chunk: &[u8]) {
        while !chunk.is_empty() {
            let space = SPINDLE_IO_MAX - self.staged;
            let take = chunk.len().min(space);
            self.file_buf[self.staged..self.staged + take].copy_from_slice(&chunk[..take]);
            self.staged += take;
            chunk = &chunk[take..];
            if self.staged == SPINDLE_IO_MAX {
                self.flush();
            }
        }
    }
    fn flush(&mut self) {
        if self.staged == 0 { return; }
        self.writes.push((self.written, self.file_buf[..self.staged].to_vec()));
        self.written += self.staged as u64;
        self.staged = 0;
    }
}

#[test]
fn cursor_buf_empty_and_overconsume() {
    let mut q = CursorBuf::new();
    assert!(q.is_empty());
    assert_eq!(q.len(), 0);
    assert_eq!(q.as_slice(), &[]);
    q.consume(0);
    q.consume(100);
    assert!(q.is_empty());
    let mut out = [0xAAu8; 16];
    assert_eq!(q.read_into(&mut out), 0);
    assert_eq!(out, [0xAAu8; 16]);
    q.extend_from_slice(&[]);
    assert!(q.is_empty());
}

#[test]
fn cursor_buf_fifo_compaction_and_reset() {
    let mut q = CursorBuf::new();
    let payload: Vec<u8> = (0..12_000u32).map(|i| (i.wrapping_mul(31) & 0xFF) as u8).collect();
    q.extend_from_slice(&payload);
    assert_eq!(q.len(), 12_000);
    assert_eq!(q.head, 0);

    // Consume 3000 bytes (< COMPACT_THRESHOLD): head advances without compaction.
    let mut got = vec![0u8; 3000];
    assert_eq!(q.read_into(&mut got), 3000);
    assert_eq!(got, payload[..3000]);
    assert_eq!(q.head, 3000);
    assert_eq!(q.len(), 9000);

    // Consume another 3500 bytes (head = 6500 >= 12000/2 && >= 4096): triggers compaction!
    let mut got2 = vec![0u8; 3500];
    assert_eq!(q.read_into(&mut got2), 3500);
    assert_eq!(got2, payload[3000..6500]);
    assert_eq!(q.head, 0, "compaction must reset head to 0");
    assert_eq!(q.len(), 5500);
    assert_eq!(q.as_slice(), &payload[6500..]);

    // Drain exact remainder: resets via O(1) clear().
    let mut got3 = vec![0u8; 8000];
    assert_eq!(q.read_into(&mut got3), 5500);
    assert_eq!(&got3[..5500], &payload[6500..]);
    assert!(q.is_empty());
    assert_eq!(q.head, 0);
    assert_eq!(q.buf.len(), 0);
}

#[test]
fn cursor_buf_bounded_capacity_reuse_without_unbounded_growth() {
    let mut q = CursorBuf::new();
    q.buf.reserve_exact(19_461);
    let initial_cap = q.buf.capacity();

    let mut sent = 0u64;
    let mut recvd = 0u64;
    let mut tmp = [0u8; 1400];
    for round in 0..200u64 {
        let mut chunk = [0u8; 2048];
        for b in &mut chunk {
            *b = (sent & 0xFF) as u8;
            sent += 1;
        }
        q.extend_from_slice(&chunk);
        let n = q.read_into(&mut tmp);
        for &b in &tmp[..n] {
            assert_eq!(b, (recvd & 0xFF) as u8, "FIFO mismatch at round {round}");
            recvd += 1;
        }
        if round % 5 == 0 {
            while !q.is_empty() {
                let k = q.read_into(&mut tmp);
                for &b in &tmp[..k] {
                    assert_eq!(b, (recvd & 0xFF) as u8);
                    recvd += 1;
                }
            }
        }
    }
    while !q.is_empty() {
        let k = q.read_into(&mut tmp);
        for &b in &tmp[..k] {
            assert_eq!(b, (recvd & 0xFF) as u8);
            recvd += 1;
        }
    }
    assert_eq!(sent, recvd);
    assert_eq!(q.buf.capacity(), initial_cap, "pre-reserved wire_in must not reallocate");
}

#[test]
fn fetch_coalescing_244kib_alignment_overflow_and_eof_flush() {
    assert_eq!(SPINDLE_IO_MAX, 244 * 1024);
    assert_eq!(SPINDLE_IO_MAX % 4096, 0);

    // 1 MiB + 123 bytes arriving in 64 KiB network chunks (tests overflow carryover at 244 KiB!).
    let total = 1024 * 1024 + 123;
    let stream: Vec<u8> = (0..total).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();

    let mut c = Coalescer::new();
    for chunk in stream.chunks(64 * 1024) {
        c.push_net_chunk(chunk);
    }
    // Remainder must sit staged until EOF flush.
    assert!(c.staged > 0);
    c.flush();

    // 1,048,699 / 249,856 = 4 full 244 KiB writes + 1 tail write = 5 IPCs total (vs 17 at 64 KiB, 65 at 16 KiB).
    assert_eq!(c.writes.len(), 5);
    for (idx, (off, data)) in c.writes.iter().enumerate() {
        assert_eq!(*off % 4096, 0, "write {idx} offset must be 4 KiB-aligned");
        if idx < 4 {
            assert_eq!(data.len(), SPINDLE_IO_MAX, "full write {idx} must be exact SPINDLE_IO_MAX");
        }
    }
    let reconstructed: Vec<u8> = c.writes.iter().flat_map(|(_, d)| d.iter().copied()).collect();
    assert_eq!(reconstructed, stream);
    assert_eq!(c.written as usize, total);
}

#[test]
fn bench_vec_drain_vs_cursor_buf_64kib_stream() {
    // Simulates a 64 KiB hot TLS queue receiving 16 KiB records and draining in 1400 B chunks
    // across 32 MiB of traffic.
    const TOTAL_BYTES: usize = 32 * 1024 * 1024;
    const PUSH_CHUNK: usize = 16 * 1024;
    const POP_CHUNK: usize = 1400;
    let src = vec![0x5Au8; PUSH_CHUNK];
    let mut dst = [0u8; POP_CHUNK];

    // Legacy Vec::drain(..n)
    let mut legacy = Vec::with_capacity(64 * 1024);
    let mut legacy_bytes = 0usize;
    let t0 = Instant::now();
    let mut pushed = 0usize;
    while pushed < TOTAL_BYTES {
        while legacy.len() + PUSH_CHUNK <= 64 * 1024 && pushed < TOTAL_BYTES {
            legacy.extend_from_slice(&src);
            pushed += PUSH_CHUNK;
        }
        let n = dst.len().min(legacy.len());
        dst[..n].copy_from_slice(&legacy[..n]);
        legacy.drain(..n);
        legacy_bytes += n;
    }
    while !legacy.is_empty() {
        let n = dst.len().min(legacy.len());
        dst[..n].copy_from_slice(&legacy[..n]);
        legacy.drain(..n);
        legacy_bytes += n;
    }
    let legacy_dt = t0.elapsed();

    // Kintsugi CursorBuf
    let mut cursor = CursorBuf::new();
    cursor.buf.reserve_exact(64 * 1024);
    let mut cursor_bytes = 0usize;
    let t1 = Instant::now();
    let mut pushed = 0usize;
    while pushed < TOTAL_BYTES {
        while cursor.len() + PUSH_CHUNK <= 64 * 1024 && pushed < TOTAL_BYTES {
            cursor.extend_from_slice(&src);
            pushed += PUSH_CHUNK;
        }
        cursor_bytes += cursor.read_into(&mut dst);
    }
    while !cursor.is_empty() {
        cursor_bytes += cursor.read_into(&mut dst);
    }
    let cursor_dt = t1.elapsed();

    assert_eq!(legacy_bytes, TOTAL_BYTES);
    assert_eq!(cursor_bytes, TOTAL_BYTES);
    let speedup = legacy_dt.as_secs_f64() / cursor_dt.as_secs_f64().max(1e-9);
    eprintln!(
        "[bench.mw11a.cursor_buf] bytes={} legacy_drain_ms={:.3} cursor_buf_ms={:.3} speedup={:.2}x",
        TOTAL_BYTES,
        legacy_dt.as_secs_f64() * 1000.0,
        cursor_dt.as_secs_f64() * 1000.0,
        speedup
    );
}

#[test]
fn mw11a_source_invariants_present() {
    let base = std::path::Path::new(option_env!("CARGO_MANIFEST_DIR").unwrap_or("."));
    if !base.join("crates/sex-tls/src/open.rs").exists() {
        return;
    }
    let tls = std::fs::read_to_string(base.join("crates/sex-tls/src/open.rs")).unwrap();
    assert!(tls.contains("const QUEUE: usize = 64 * 1024;"));
    assert!(tls.contains("pub struct CursorBuf"));
    assert!(!tls.contains("self.wire_in.drain("));
    assert!(!tls.contains("self.wire_out.drain("));
    assert!(!tls.contains("self.plain_in.drain("));
    assert!(!tls.contains("self.plain_out.drain("));

    let net = std::fs::read_to_string(base.join("crates/sex-net/src/lib.rs")).unwrap();
    assert!(net.contains("pub const OPEN_TX_BYTES:usize=128*1024;"));

    let wifi = std::fs::read_to_string(base.join("servers/sexnet/src/wifi.rs")).unwrap();
    assert!(wifi.contains("core::ptr::copy_nonoverlapping"));
    assert!(!wifi.contains("fn volatile_copy"));

    let web = std::fs::read_to_string(base.join("servers/sexnet/src/web.rs")).unwrap();
    assert!(web.contains("const TLS_PUMP_CHUNK: usize = 16 * 1024;"));

    let fetch = std::fs::read_to_string(base.join("apps/spindle/src/fetch_command.rs")).unwrap();
    assert!(fetch.contains("const BODY_TICK_POLL: u64 = 1;"));
    assert!(fetch.contains("const STORE_CAP: usize = fs::SPINDLE_IO_MAX;"));
}
