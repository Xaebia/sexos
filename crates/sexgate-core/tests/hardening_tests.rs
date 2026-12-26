// SPDX-License-Identifier: GPL-3.0-only
//! Security & OOM hardening regression tests for `sexgate-core`.
//!
//! Includes a thread-local byte-tracking allocator to prove that forged file sizes,
//! oversized cap signature hex strings, split-header oversized frames, and zero-byte
//! out-of-order SFTP writes fail cleanly without upfront multi-MiB heap allocations.

use sexgate_core::caps::CapSet;
use sexgate_core::files::{Files, FsErr, Meta, StdFiles};
use sexgate_core::sftp::Sftp;
use sexgate_core::shell::{run_command, CapHost};
use sexgate_core::x9files::{Clock, SharedFiles, X9SlabPool, X9Stream, MAX_REQUEST, MAX_RESPONSE};
use sexgate_core::x9ring::{PkuArena, PkuArenaErr};
use sexgate_core::xshd::{parse_authorized, XshConnection};
use sexgate_core::xsh::Identity;
use spindle_shell::Host;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

struct ByteTrackingAlloc;

thread_local! {
    static TRACK_ON: Cell<bool> = const { Cell::new(false) };
    static TRACK_LIVE: Cell<usize> = const { Cell::new(0) };
    static TRACK_PEAK: Cell<usize> = const { Cell::new(0) };
    static TRACK_TOTAL: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc(size: usize) {
    let _ = TRACK_ON.try_with(|on| {
        if on.get() {
            let _ = TRACK_TOTAL.try_with(|t| t.set(t.get().saturating_add(size)));
            let _ = TRACK_LIVE.try_with(|l| {
                let next = l.get().saturating_add(size);
                l.set(next);
                let _ = TRACK_PEAK.try_with(|p| {
                    if next > p.get() {
                        p.set(next);
                    }
                });
            });
        }
    });
}

fn record_dealloc(size: usize) {
    let _ = TRACK_ON.try_with(|on| {
        if on.get() {
            let _ = TRACK_LIVE.try_with(|l| l.set(l.get().saturating_sub(size)));
        }
    });
}

unsafe impl GlobalAlloc for ByteTrackingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size > layout.size() {
            record_alloc(new_size - layout.size());
        } else {
            record_dealloc(layout.size() - new_size);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record_dealloc(layout.size());
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: ByteTrackingAlloc = ByteTrackingAlloc;

struct TrackGuard;

impl Drop for TrackGuard {
    fn drop(&mut self) {
        let _ = TRACK_ON.try_with(|o| o.set(false));
    }
}

fn measure_peak_and_total<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    TRACK_LIVE.with(|l| l.set(0));
    TRACK_PEAK.with(|p| p.set(0));
    TRACK_TOTAL.with(|t| t.set(0));
    TRACK_ON.with(|o| o.set(true));
    let guard = TrackGuard;
    let res = f();
    drop(guard);
    (res, TRACK_PEAK.with(|p| p.get()), TRACK_TOTAL.with(|t| t.get()))
}

struct MockFiles {
    reported_size: u64,
    data: Vec<u8>,
    flood_chunk: Option<Vec<u8>>,
    uploads: u64,
}

impl Files for MockFiles {
    fn stat(&self, path: &str) -> Result<Meta, FsErr> {
        if path == "/share" || path == "/" {
            Ok(Meta { dir: true, size: 0, mtime: 1 })
        } else if path == "/share/file" {
            Ok(Meta { dir: false, size: self.reported_size, mtime: 1 })
        } else {
            Err(FsErr::NotFound)
        }
    }
    fn list(&self, _path: &str) -> Result<Vec<(String, Meta)>, FsErr> {
        Ok(vec![("file".into(), Meta { dir: false, size: self.reported_size, mtime: 1 })])
    }
    fn read(&self, _path: &str, offset: u64, _len: usize) -> Result<Vec<u8>, FsErr> {
        if let Some(chunk) = &self.flood_chunk {
            return Ok(chunk.clone());
        }
        let off = offset as usize;
        if off >= self.data.len() {
            Ok(Vec::new())
        } else {
            Ok(self.data[off..].to_vec())
        }
    }
    fn mkdir(&mut self, _: &str) -> Result<(), FsErr> { Ok(()) }
    fn remove_file(&mut self, _: &str) -> Result<(), FsErr> { Ok(()) }
    fn remove_dir(&mut self, _: &str) -> Result<(), FsErr> { Ok(()) }
    fn rename(&mut self, _: &str, _: &str, _: bool) -> Result<(), FsErr> { Ok(()) }
    fn upload_begin(&mut self, _: &str) -> Result<u64, FsErr> {
        self.uploads += 1;
        Ok(self.uploads)
    }
    fn upload_append(&mut self, _: u64, _: &[u8]) -> Result<(), FsErr> { Ok(()) }
    fn upload_commit(&mut self, _: u64, _: bool) -> Result<(), FsErr> { Ok(()) }
    fn upload_abort(&mut self, _: u64) {}
}

fn sftp_pkt(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + body.len());
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(body);
    out
}

fn push_ssh_str(out: &mut Vec<u8>, s: &[u8]) {
    out.extend_from_slice(&(s.len() as u32).to_be_bytes());
    out.extend_from_slice(s);
}

fn parse_sftp_status(mut out: &[u8]) -> Vec<(u32, u32)> {
    let mut statuses = Vec::new();
    while out.len() >= 4 {
        let len = u32::from_be_bytes([out[0], out[1], out[2], out[3]]) as usize;
        let p = &out[4..4 + len];
        if p[0] == 101 && p.len() >= 9 {
            let id = u32::from_be_bytes([p[1], p[2], p[3], p[4]]);
            let code = u32::from_be_bytes([p[5], p[6], p[7], p[8]]);
            statuses.push((id, code));
        }
        out = &out[4 + len..];
    }
    statuses
}

fn parse_sftp_handle(out: &[u8]) -> Vec<u8> {
    let len = u32::from_be_bytes([out[0], out[1], out[2], out[3]]) as usize;
    let p = &out[4..4 + len];
    assert_eq!(p[0], 102, "expected SSH_FXP_HANDLE");
    let hlen = u32::from_be_bytes([p[5], p[6], p[7], p[8]]) as usize;
    p[9..9 + hlen].to_vec()
}

fn det_rng(seed: u64) -> Box<dyn FnMut(&mut [u8])> {
    let mut s = seed | 1;
    Box::new(move |buf: &mut [u8]| {
        for b in buf {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *b = s as u8;
        }
    })
}

#[test]
fn shell_read_file_ignores_forged_32mib_stat_and_rejects_u64_truncation() {
    let caps = Rc::new(CapSet::parse(&["cap://sexfiles/share?ops=rwcd".into()]).unwrap());
    let clock: Clock = Rc::new(|| 1_000);

    // 1. File stat lies claiming 32 MiB while actual file is 12 bytes.
    //    Before fix: Vec::with_capacity(32 << 20) allocated 32 MiB upfront!
    let mock: SharedFiles = Rc::new(RefCell::new(Box::new(MockFiles {
        reported_size: 32 << 20,
        data: b"twelve bytes".to_vec(),
        flood_chunk: None,
        uploads: 0,
    })));
    let host = CapHost::new(mock, caps.clone(), clock.clone());
    let (res, peak, total) = measure_peak_and_total(|| host.read_file("/share/file"));
    assert_eq!(res.unwrap(), b"twelve bytes");
    assert!(peak < 256 * 1024, "peak allocation {peak} too high for 12-byte file");
    assert!(total < 256 * 1024, "total allocation {total} too high for 12-byte file");

    // 2. File stat claims (1 << 32) | 16 (would truncate to 16 on 32-bit targets).
    let trunc: SharedFiles = Rc::new(RefCell::new(Box::new(MockFiles {
        reported_size: (1u64 << 32) | 16,
        data: b"0123456789abcdef".to_vec(),
        flood_chunk: None,
        uploads: 0,
    })));
    let host = CapHost::new(trunc, caps.clone(), clock.clone());
    assert!(host.read_file("/share/file").is_err());

    // 3. Backend lies returning 2 MiB chunks forever: stops cleanly at MAX_FILE without
    //    growing beyond MAX_FILE (checks before extending).
    let flood: SharedFiles = Rc::new(RefCell::new(Box::new(MockFiles {
        reported_size: 16,
        data: Vec::new(),
        flood_chunk: Some(vec![0xAB; 2 << 20]),
        uploads: 0,
    })));
    let host = CapHost::new(flood, caps.clone(), clock.clone());
    assert!(host.read_file("/share/file").is_err());

    // 4. Valid command round-trip still works cleanly.
    let ok_mock: SharedFiles = Rc::new(RefCell::new(Box::new(MockFiles {
        reported_size: 5,
        data: b"hello".to_vec(),
        flood_chunk: None,
        uploads: 0,
    })));
    let (text, status) = run_command("open /share/file", CapHost::new(ok_mock, caps, clock));
    assert_eq!(status, 0);
    assert_eq!(text.trim_end(), "hello");
}

#[test]
fn caps_rejects_oversized_hsig_and_sig_hex_without_decoding_allocation() {
    let huge_hex = "ab".repeat(2 << 20); // 4 MiB hex string -> would decode to 2 MiB
    let bad_hsig = format!("cap://sexfiles/share?ops=r&hsig={huge_hex}");
    let bad_sig = format!("cap://sexfiles/share?ops=r&sig={huge_hex}");

    for tok in [bad_hsig, bad_sig] {
        let input = vec![tok];
        let (res, peak, total) = measure_peak_and_total(|| CapSet::parse(&input));
        assert!(res.is_err());
        assert!(
            peak < 64 * 1024 && total < 64 * 1024,
            "oversized sig token caused large allocation: total={total}, peak={peak}"
        );
    }
}

#[test]
fn sftp_rejects_split_oversized_header_early_zero_len_flood_and_offset_wrap() {
    let caps = CapSet::parse(&["cap://sexfiles/share?ops=rwcd".into()]).unwrap();
    let mut files = MockFiles { reported_size: 0, data: Vec::new(), flood_chunk: None, uploads: 0 };

    // 1. Split oversized header (2 bytes + 2 bytes followed by 4 MiB garbage) fails
    //    immediately without copying the trailing 4 MiB garbage into Sftp::input.
    let mut s = Sftp::new();
    let garbage = {
        let mut v = vec![0xFFu8; 4 << 20];
        v[0] = 0x00;
        v[1] = 0x00; // completes 0x7FFF_0000 length header
        v
    };
    let (res, peak, total) = measure_peak_and_total(|| {
        s.receive(&[0x7F, 0xFF], &mut files, &caps, 1_000).unwrap();
        s.receive(&garbage, &mut files, &caps, 1_000)
    });
    assert!(res.is_err());
    assert!(peak < 64 * 1024 && total < 64 * 1024, "buffered garbage: peak={peak} total={total}");

    // 2. Zero-length packet rejected immediately.
    let mut s = Sftp::new();
    assert!(s.receive(&0u32.to_be_bytes(), &mut files, &caps, 1_000).is_err());

    // 3. Valid INIT + OPEN for write (split across header boundary).
    let mut s = Sftp::new();
    let init = sftp_pkt(&[1, 0, 0, 0, 3]);
    s.receive(&init[..2], &mut files, &caps, 1_000).unwrap();
    s.receive(&init[2..], &mut files, &caps, 1_000).unwrap();
    let _ = s.output();

    let mut open = vec![3u8]; // SSH_FXP_OPEN
    open.extend_from_slice(&1u32.to_be_bytes());
    push_ssh_str(&mut open, b"/share/new");
    open.extend_from_slice(&(0x02 | 0x08 | 0x10u32).to_be_bytes()); // WRITE|CREAT|TRUNC
    open.extend_from_slice(&0u32.to_be_bytes()); // attrs flags=0
    s.receive(&sftp_pkt(&open), &mut files, &caps, 1_000).unwrap();
    let handle = parse_sftp_handle(&s.output());

    // 4. Zero-byte out-of-order WRITE must fail cleanly (no empty BTreeMap node bomb).
    let mut write_zero = vec![6u8]; // SSH_FXP_WRITE
    write_zero.extend_from_slice(&2u32.to_be_bytes());
    push_ssh_str(&mut write_zero, &handle);
    write_zero.extend_from_slice(&100u64.to_be_bytes());
    push_ssh_str(&mut write_zero, b"");
    s.receive(&sftp_pkt(&write_zero), &mut files, &caps, 1_000).unwrap();
    assert_eq!(parse_sftp_status(&s.output()), vec![(2, 4)]); // FAILURE

    // 5. Offset wraparound (`off = u64::MAX - 2`, `data.len() = 8`) fails cleanly.
    let mut open2 = vec![3u8];
    open2.extend_from_slice(&3u32.to_be_bytes());
    push_ssh_str(&mut open2, b"/share/new2");
    open2.extend_from_slice(&(0x02 | 0x08 | 0x10u32).to_be_bytes());
    open2.extend_from_slice(&0u32.to_be_bytes());
    s.receive(&sftp_pkt(&open2), &mut files, &caps, 1_000).unwrap();
    let handle2 = parse_sftp_handle(&s.output());

    let mut write_wrap = vec![6u8];
    write_wrap.extend_from_slice(&4u32.to_be_bytes());
    push_ssh_str(&mut write_wrap, &handle2);
    write_wrap.extend_from_slice(&(u64::MAX - 2).to_be_bytes());
    push_ssh_str(&mut write_wrap, b"12345678");
    s.receive(&sftp_pkt(&write_wrap), &mut files, &caps, 1_000).unwrap();
    assert_eq!(parse_sftp_status(&s.output()), vec![(4, 4)]); // FAILURE

    // 6. Valid sequential write + close commits cleanly.
    let mut open3 = vec![3u8];
    open3.extend_from_slice(&5u32.to_be_bytes());
    push_ssh_str(&mut open3, b"/share/ok");
    open3.extend_from_slice(&(0x02 | 0x08 | 0x10u32).to_be_bytes());
    open3.extend_from_slice(&0u32.to_be_bytes());
    s.receive(&sftp_pkt(&open3), &mut files, &caps, 1_000).unwrap();
    let handle3 = parse_sftp_handle(&s.output());

    let mut w_ok = vec![6u8];
    w_ok.extend_from_slice(&6u32.to_be_bytes());
    push_ssh_str(&mut w_ok, &handle3);
    w_ok.extend_from_slice(&0u64.to_be_bytes());
    push_ssh_str(&mut w_ok, b"good data");
    let mut c_ok = vec![4u8]; // SSH_FXP_CLOSE
    c_ok.extend_from_slice(&7u32.to_be_bytes());
    push_ssh_str(&mut c_ok, &handle3);
    let mut batch = sftp_pkt(&w_ok);
    batch.extend_from_slice(&sftp_pkt(&c_ok));
    s.receive(&batch, &mut files, &caps, 1_000).unwrap();
    assert_eq!(parse_sftp_status(&s.output()), vec![(6, 0), (7, 0)]);
}

#[test]
fn sftp_rejects_early_chunk_count_flood_of_1byte_writes() {
    let caps = CapSet::parse(&["cap://sexfiles/share?ops=rwcd".into()]).unwrap();
    let mut files = MockFiles { reported_size: 0, data: Vec::new(), flood_chunk: None, uploads: 0 };
    let mut s = Sftp::new();
    s.receive(&sftp_pkt(&[1, 0, 0, 0, 3]), &mut files, &caps, 1_000).unwrap();
    let _ = s.output();

    let mut open = vec![3u8];
    open.extend_from_slice(&1u32.to_be_bytes());
    push_ssh_str(&mut open, b"/share/flood");
    open.extend_from_slice(&(0x02 | 0x08 | 0x10u32).to_be_bytes());
    open.extend_from_slice(&0u32.to_be_bytes());
    s.receive(&sftp_pkt(&open), &mut files, &caps, 1_000).unwrap();
    let handle = parse_sftp_handle(&s.output());

    let mut failed_at = None;
    for i in 1..=1100u64 {
        let mut w = vec![6u8];
        w.extend_from_slice(&(i as u32 + 10).to_be_bytes());
        push_ssh_str(&mut w, &handle);
        w.extend_from_slice(&i.to_be_bytes());
        push_ssh_str(&mut w, b"x");
        s.receive(&sftp_pkt(&w), &mut files, &caps, 1_000).unwrap();
        let st = parse_sftp_status(&s.output());
        if st[0].1 != 0 {
            failed_at = Some(i);
            break;
        }
    }
    assert_eq!(failed_at, Some(1025), "must reject 1025th out-of-order 1-byte chunk");
}

#[test]
fn xshd_rejects_split_oversized_hello_without_buffering_garbage() {
    let id = Arc::new(Identity::from_seed(&[0x55; 64]));
    let (keys, errs) = parse_authorized("");
    assert!(errs.is_empty());
    let files: SharedFiles = Rc::new(RefCell::new(Box::new(MockFiles {
        reported_size: 0,
        data: Vec::new(),
        flood_chunk: None,
        uploads: 0,
    })));
    let mut conn = XshConnection::new(id, Arc::new(keys), files, det_rng(1), Rc::new(|| 1_000));

    let mut garbage = vec![0xEEu8; 4 << 20];
    garbage[0] = 0x00;
    garbage[1] = 0x00; // completes 0x0100_0000 (> 4096 Hello limit)
    let (res, peak, total) = measure_peak_and_total(|| {
        conn.receive(&[0x01, 0x00]).unwrap();
        conn.receive(&garbage)
    });
    assert!(res.is_err());
    assert!(conn.closed());
    assert!(peak < 64 * 1024 && total < 64 * 1024, "xshd buffered garbage: peak={peak} total={total}");

    // Subsequent calls on closed connection allocate nothing.
    let (res2, peak2, total2) = measure_peak_and_total(|| conn.receive(&garbage));
    assert!(res2.is_err());
    assert_eq!((peak2, total2), (0, 0));
}

#[test]
fn x9stream_rejects_split_oversized_frame_without_buffering_garbage() {
    let caps = Rc::new(CapSet::parse(&["cap://sexfiles/share?ops=rwcd".into()]).unwrap());
    let files: SharedFiles = Rc::new(RefCell::new(Box::new(MockFiles {
        reported_size: 0,
        data: Vec::new(),
        flood_chunk: None,
        uploads: 0,
    })));
    let pool = Rc::new(RefCell::new(X9SlabPool::new(MAX_RESPONSE, 2)));
    let mut stream = X9Stream::new_with_slab_pool(files, caps, Rc::new(|| 1_000), pool.clone());

    let mut garbage = vec![0xDDu8; 4 << 20];
    garbage[0] = 0x00;
    garbage[1] = 0x00; // completes 0x0100_0000 (> MAX_REQUEST)
    let (res, peak, total) = measure_peak_and_total(|| {
        stream.receive(&[0x01, 0x00]).unwrap();
        stream.receive(&garbage)
    });
    assert_eq!(res, Err("that request is too long"));
    assert_eq!(pool.borrow().allocations(), 0);
    assert!(peak < 64 * 1024 && total < 64 * 1024, "x9stream buffered garbage: peak={peak} total={total}");
    assert!(MAX_REQUEST < 0x0100_0000);
}

#[test]
fn stdfiles_huge_read_does_not_preallocate_1mib_and_pku_arena_checks_overflow() {
    let dir = std::env::temp_dir().join(format!("sexgate-hardening-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("tiny.txt"), b"0123456789").unwrap();

    let sf = StdFiles::new(&dir).unwrap();
    let (res, peak, total) = measure_peak_and_total(|| sf.read("/tiny.txt", 0, usize::MAX));
    assert_eq!(res.unwrap(), b"0123456789");
    assert!(peak < 256 * 1024 && total < 256 * 1024, "StdFiles::read pre-allocated too much: peak={peak} total={total}");

    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(PkuArena::new(usize::MAX, 3).err(), Some(PkuArenaErr::OutOfBounds));
    assert_eq!(PkuArena::new(usize::MAX - 10, 3).err(), Some(PkuArenaErr::OutOfBounds));
}

#[test]
fn xshd_unsplit_closing_frame_returns_err_immediately() {
    let id = Arc::new(Identity::from_seed(&[0x55; 64]));
    let (keys, errs) = parse_authorized("");
    assert!(errs.is_empty());
    let files: SharedFiles = Rc::new(RefCell::new(Box::new(MockFiles {
        reported_size: 0,
        data: Vec::new(),
        flood_chunk: None,
        uploads: 0,
    })));
    let mut conn = XshConnection::new(id, Arc::new(keys), files, det_rng(1), Rc::new(|| 1_000));

    // Complete, unsplit malformed Hello frame (no trailing bytes) must return Err(()).
    let bad_hello = b"not-a-valid-xsh-hello";
    let mut frame = (bad_hello.len() as u32).to_be_bytes().to_vec();
    frame.extend_from_slice(bad_hello);
    assert!(conn.receive(&frame).is_err());
    assert!(conn.closed());
}

#[test]
fn caps_token_preview_handles_multibyte_utf8_at_byte_64() {
    // Prefix length 62 bytes + 4-byte UTF-8 char '🚀' straddling byte 64 (bytes 62..66).
    let prefix = format!("cap://sexfiles/{}", "a".repeat(47));
    assert_eq!(prefix.len(), 62);
    let tok = format!("{prefix}🚀?ops=rx");
    let err = CapSet::parse(&[tok]).unwrap_err();
    assert!(err.starts_with(&prefix), "unexpected preview truncation: {err}");
    assert!(!err.contains('🚀'), "multibyte char straddling byte 64 must be excluded cleanly");
    assert!(err.len() < 128, "error string unexpectedly long: {}", err.len());

    // Also test oversized base path with bad sig length (validates sig BEFORE allocating `unsigned`).
    let long_base = format!("cap://sexfiles/{}?ops=r&sig=deadbeef", "b".repeat(2 << 20));
    let input = vec![long_base];
    let (res, peak, total) = measure_peak_and_total(|| CapSet::parse(&input));
    assert!(res.is_err());
    assert!(peak < 64 * 1024 && total < 64 * 1024, "allocated unsigned before checking sig len: peak={peak} total={total}");
}
