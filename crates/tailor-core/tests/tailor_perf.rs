// SPDX-License-Identifier: GPL-3.0-only
//! Benchmarks and comprehensive parity/edge-case tests for `tailor-core` (`sse` and `diff`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use tailor_core::{
    compute_diff, format_unified_diff, DiffHunk, DiffLineKind, HttpSseDecoder, SseError, SseMessage,
};

struct TrackingAllocator;

static TRACK_ALLOCS: AtomicBool = AtomicBool::new(false);
static CUR_LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK_LIVE: AtomicUsize = AtomicUsize::new(0);
static TOTAL_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static TOTAL_ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && TRACK_ALLOCS.load(Ordering::Relaxed) {
            let size = layout.size();
            TOTAL_ALLOC_BYTES.fetch_add(size, Ordering::Relaxed);
            TOTAL_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            let live = CUR_LIVE.fetch_add(size, Ordering::Relaxed) + size;
            let mut peak = PEAK_LIVE.load(Ordering::Relaxed);
            while live > peak {
                match PEAK_LIVE.compare_exchange_weak(
                    peak,
                    live,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(actual) => peak = actual,
                }
            }
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if TRACK_ALLOCS.load(Ordering::Relaxed) {
            let size = layout.size();
            let mut cur = CUR_LIVE.load(Ordering::Relaxed);
            while let Err(actual) = CUR_LIVE.compare_exchange_weak(
                cur,
                cur.saturating_sub(size),
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                cur = actual;
            }
        }
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() && TRACK_ALLOCS.load(Ordering::Relaxed) {
            let old_size = layout.size();
            TOTAL_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
            TOTAL_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            if new_size >= old_size {
                let delta = new_size - old_size;
                let live = CUR_LIVE.fetch_add(delta, Ordering::Relaxed) + delta;
                let mut peak = PEAK_LIVE.load(Ordering::Relaxed);
                while live > peak {
                    match PEAK_LIVE.compare_exchange_weak(
                        peak,
                        live,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => break,
                        Err(actual) => peak = actual,
                    }
                }
            } else {
                let delta = old_size - new_size;
                let mut cur = CUR_LIVE.load(Ordering::Relaxed);
                while let Err(actual) = CUR_LIVE.compare_exchange_weak(
                    cur,
                    cur.saturating_sub(delta),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    cur = actual;
                }
            }
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator;

#[derive(Clone, Copy, Debug)]
struct AllocStats {
    peak_live: usize,
    total_bytes: usize,
    alloc_count: usize,
}

fn measure_allocs<F: FnOnce()>(f: F) -> AllocStats {
    CUR_LIVE.store(0, Ordering::SeqCst);
    PEAK_LIVE.store(0, Ordering::SeqCst);
    TOTAL_ALLOC_BYTES.store(0, Ordering::SeqCst);
    TOTAL_ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACK_ALLOCS.store(true, Ordering::SeqCst);
    f();
    TRACK_ALLOCS.store(false, Ordering::SeqCst);
    AllocStats {
        peak_live: PEAK_LIVE.load(Ordering::SeqCst),
        total_bytes: TOTAL_ALLOC_BYTES.load(Ordering::SeqCst),
        alloc_count: TOTAL_ALLOC_COUNT.load(Ordering::SeqCst),
    }
}

fn build_chunked_sse_stream(target_payload_bytes: usize) -> (Vec<u8>, usize) {
    let mut wire = Vec::with_capacity(target_payload_bytes + 65536);
    wire.extend_from_slice(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\nX-Request-Id: req_amok19_tailor_bench_0001\r\n\r\n",
    );
    let mut payload_bytes = 0usize;
    let mut events = 0usize;
    let mut idx = 0usize;
    while payload_bytes < target_payload_bytes {
        let mut frame = String::with_capacity(220);
        if idx % 17 == 0 {
            frame.push_str(": keepalive ping\r\n");
        }
        let _ = write!(
            &mut frame,
            "event: content_block_delta\r\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"seq\":{},\"delta\":{{\"type\":\"text_delta\",\"text\":\"token_{:05} optimizing tailor-core sse cursor and linear myers diff \"}}}}\r\n\r\n",
            idx, idx
        );
        let chunk_header = format!("{:x}\r\n", frame.len());
        wire.extend_from_slice(chunk_header.as_bytes());
        wire.extend_from_slice(frame.as_bytes());
        wire.extend_from_slice(b"\r\n");
        payload_bytes += frame.len();
        events += 1;
        idx += 1;
    }
    wire.extend_from_slice(b"0\r\n\r\n");
    (wire, events)
}

fn build_diff_pair(num_lines: usize, edit_pct: usize) -> (String, String) {
    let mut old = String::with_capacity(num_lines * 56);
    let mut new = String::with_capacity(num_lines * 56);
    let stride = (100 / edit_pct.max(1)).max(1);
    for i in 0..num_lines {
        let base_line = format!(
            "    let value_{i:05} = compute_step(state, idx_{i:05}, {}); // line {i}",
            (i * 37) % 997
        );
        old.push_str(&base_line);
        old.push('\n');

        if i > 3 && i + 3 < num_lines && i % stride == 0 {
            match (i / stride) % 3 {
                0 => {
                    let _ = writeln!(
                        &mut new,
                        "    let value_{i:05} = compute_step_v2(state, idx_{i:05}, {}); // edited {i}",
                        (i * 41) % 997
                    );
                }
                1 => {
                    new.push_str(&base_line);
                    new.push('\n');
                    let _ = writeln!(
                        &mut new,
                        "    trace_metric(\"step_{i:05}\", value_{i:05});"
                    );
                }
                _ => {}
            }
        } else {
            new.push_str(&base_line);
            new.push('\n');
        }
    }
    (old, new)
}

fn bench_min_median_us<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> (f64, f64) {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    (samples[0], samples[samples.len() / 2])
}

/// Strictly validates every `DiffHunk` invariant and reconstructs `new` lines from `old` + `hunks`.
fn apply_hunks_strict(old: &str, hunks: &[DiffHunk]) -> Vec<String> {
    let old_lines: Vec<&str> = old.lines().collect();
    let mut out = Vec::new();
    let mut old_cursor = 0usize; // 0-based index into `old_lines`
    let mut new_cursor = 0usize; // 0-based index into reconstructed `out`

    for hunk in hunks {
        let expected_old_count = hunk
            .lines
            .iter()
            .filter(|l| l.kind != DiffLineKind::Added)
            .count();
        let expected_new_count = hunk
            .lines
            .iter()
            .filter(|l| l.kind != DiffLineKind::Removed)
            .count();
        assert_eq!(hunk.old_count, expected_old_count, "hunk old_count mismatch");
        assert_eq!(hunk.new_count, expected_new_count, "hunk new_count mismatch");

        let hunk_old_start_0 = if hunk.old_count > 0 {
            assert!(hunk.old_start >= 1, "non-empty old hunk must be 1-based");
            hunk.old_start - 1
        } else {
            hunk.old_start
        };
        assert!(
            hunk_old_start_0 >= old_cursor,
            "overlapping hunks: hunk starts at {} before cursor {}",
            hunk_old_start_0,
            old_cursor
        );

        // Copy untouched lines before this hunk.
        while old_cursor < hunk_old_start_0 {
            out.push(String::from(old_lines[old_cursor]));
            old_cursor += 1;
            new_cursor += 1;
        }

        if hunk.new_count > 0 {
            assert_eq!(
                hunk.new_start,
                new_cursor + 1,
                "hunk new_start mismatch"
            );
        } else {
            assert_eq!(hunk.new_start, new_cursor, "pure-delete new_start mismatch");
        }

        for line in &hunk.lines {
            match line.kind {
                DiffLineKind::Context => {
                    assert_eq!(line.old_line, Some(old_cursor + 1));
                    assert_eq!(line.new_line, Some(new_cursor + 1));
                    assert_eq!(line.text, old_lines[old_cursor], "context text mismatch");
                    out.push(line.text.clone());
                    old_cursor += 1;
                    new_cursor += 1;
                }
                DiffLineKind::Removed => {
                    assert_eq!(line.old_line, Some(old_cursor + 1));
                    assert_eq!(line.new_line, None);
                    assert_eq!(line.text, old_lines[old_cursor], "removed text mismatch");
                    old_cursor += 1;
                }
                DiffLineKind::Added => {
                    assert_eq!(line.old_line, None);
                    assert_eq!(line.new_line, Some(new_cursor + 1));
                    out.push(line.text.clone());
                    new_cursor += 1;
                }
            }
        }
    }

    while old_cursor < old_lines.len() {
        out.push(String::from(old_lines[old_cursor]));
        old_cursor += 1;
    }
    out
}

/// Parses standard unified diff output from `format_unified_diff` and applies it to `old`.
fn apply_unified_strict(old: &str, unified: &str) -> Vec<String> {
    let old_lines: Vec<&str> = old.lines().collect();
    if unified.is_empty() {
        return old_lines.into_iter().map(String::from).collect();
    }

    let mut lines = unified.lines();
    let h1 = lines.next().expect("missing --- header");
    let h2 = lines.next().expect("missing +++ header");
    assert!(h1.starts_with("--- a/"));
    assert!(h2.starts_with("+++ b/"));

    let mut out = Vec::new();
    let mut old_cursor = 0usize;

    while let Some(header) = lines.next() {
        assert!(header.starts_with("@@ -") && header.ends_with(" @@"));
        let inner = &header[4..header.len() - 3];
        let (old_part, new_part) = inner.split_once(" +").expect("malformed @@ header");
        let (old_start, old_count): (usize, usize) = old_part
            .split_once(',')
            .map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap()))
            .unwrap();
        let (_new_start, new_count): (usize, usize) = new_part
            .split_once(',')
            .map(|(a, b)| (a.parse().unwrap(), b.parse().unwrap()))
            .unwrap();

        let start_0 = if old_count > 0 { old_start - 1 } else { old_start };
        while old_cursor < start_0 {
            out.push(String::from(old_lines[old_cursor]));
            old_cursor += 1;
        }

        let mut seen_old = 0usize;
        let mut seen_new = 0usize;
        while seen_old < old_count || seen_new < new_count {
            let body = lines.next().expect("truncated unified diff hunk");
            let (sigil, text) = body.split_at(1);
            match sigil {
                " " => {
                    assert_eq!(text, old_lines[old_cursor]);
                    out.push(String::from(text));
                    old_cursor += 1;
                    seen_old += 1;
                    seen_new += 1;
                }
                "-" => {
                    assert_eq!(text, old_lines[old_cursor]);
                    old_cursor += 1;
                    seen_old += 1;
                }
                "+" => {
                    out.push(String::from(text));
                    seen_new += 1;
                }
                other => panic!("unexpected diff prefix: {other:?}"),
            }
        }
    }

    while old_cursor < old_lines.len() {
        out.push(String::from(old_lines[old_cursor]));
        old_cursor += 1;
    }
    out
}

fn assert_diff_roundtrip(old: &str, new: &str) -> Vec<DiffHunk> {
    let expected: Vec<String> = new.lines().map(String::from).collect();
    let hunks = compute_diff(old, new);
    let from_hunks = apply_hunks_strict(old, &hunks);
    assert_eq!(from_hunks, expected, "compute_diff round-trip mismatch");

    let unified = format_unified_diff("test.txt", old, new);
    let from_unified = apply_unified_strict(old, &unified);
    assert_eq!(from_unified, expected, "format_unified_diff round-trip mismatch");

    if hunks.is_empty() {
        assert!(unified.is_empty());
    } else {
        assert!(!unified.is_empty());
    }
    hunks
}

fn reference_lcs_edit_distance(a: &[&str], b: &[&str]) -> usize {
    let m = a.len();
    let n = b.len();
    let mut dp = vec![0usize; (m + 1) * (n + 1)];
    for i in (0..m).rev() {
        for j in (0..n).rev() {
            dp[i * (n + 1) + j] = if a[i] == b[j] {
                dp[(i + 1) * (n + 1) + (j + 1)] + 1
            } else {
                dp[(i + 1) * (n + 1) + j].max(dp[i * (n + 1) + (j + 1)])
            };
        }
    }
    let lcs = dp[0];
    (m - lcs) + (n - lcs)
}

fn decode_with_chunk_size(wire: &[u8], step: usize) -> Result<(Option<u16>, bool, Vec<SseMessage>), SseError> {
    let mut dec = HttpSseDecoder::new();
    let mut msgs = Vec::new();
    for part in wire.chunks(step) {
        msgs.extend(dec.feed(part)?);
    }
    msgs.extend(dec.finish()?);
    Ok((dec.status(), dec.is_complete(), msgs))
}

// ============================ SSE PARITY & EDGE-CASE TESTS ============================

#[test]
fn sse_byte_by_byte_and_multi_event_chunks_match_bulk() {
    let chunk1 = b"event: start\r\ndata: {\"id\":1}\r\n\r\nevent: delta\ndata: part1\ndata: part2\n\n";
    let chunk2 = b": comment ping\r\nevent: empty_data\ndata:\ndata:\n\ndata:no-leading-space\n\n";
    // Split a single SSE event across chunk3 and chunk4 + include non-UTF-8 line that is skipped.
    let chunk3 = b"event: split_ev\r\ndata: hello ";
    let chunk4 = b"world\r\n\xff\xfeinvalid\r\n\r\n";

    let mut wire = Vec::new();
    wire.extend_from_slice(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: gzip, chunked\r\n\r\n",
    );
    wire.extend_from_slice(format!("{:X};ext=1;foo=bar\r\n", chunk1.len()).as_bytes());
    wire.extend_from_slice(chunk1);
    wire.extend_from_slice(b"\r\n");
    wire.extend_from_slice(format!("000{:x}\r\n", chunk2.len()).as_bytes());
    wire.extend_from_slice(chunk2);
    wire.extend_from_slice(b"\r\n");
    wire.extend_from_slice(format!("{:x}\r\n", chunk3.len()).as_bytes());
    wire.extend_from_slice(chunk3);
    wire.extend_from_slice(b"\r\n");
    wire.extend_from_slice(format!("{:x}\r\n", chunk4.len()).as_bytes());
    wire.extend_from_slice(chunk4);
    wire.extend_from_slice(b"\r\n");
    wire.extend_from_slice(b"0;last=true\r\nX-Trailer: ok\r\nX-Digest: sha256\r\n\r\n");

    let expected = vec![
        SseMessage {
            event: Some(String::from("start")),
            data: String::from(r#"{"id":1}"#),
        },
        SseMessage {
            event: Some(String::from("delta")),
            data: String::from("part1\npart2"),
        },
        SseMessage {
            event: Some(String::from("empty_data")),
            data: String::from("\n"),
        },
        SseMessage {
            event: None,
            data: String::from("no-leading-space"),
        },
        SseMessage {
            event: Some(String::from("split_ev")),
            data: String::from("hello world"),
        },
    ];

    for step in [1usize, 2, 3, 5, 7, 16, 64, wire.len()] {
        let (status, complete, msgs) = decode_with_chunk_size(&wire, step).unwrap();
        assert_eq!(status, Some(200), "step={step}");
        assert!(complete, "step={step}");
        assert_eq!(msgs, expected, "step={step}");
    }
}

#[test]
fn sse_lf_headers_content_length_and_close_delimited_variants() {
    // LF-only header separator + Content-Length
    let body = "data: cl-one\n\ndata: cl-two\n\n";
    let wire_cl = format!(
        "HTTP/1.1 200 OK\nContent-Length: {}\n\n{}",
        body.len(),
        body
    );
    for step in [1usize, 4, wire_cl.len()] {
        let (status, complete, msgs) = decode_with_chunk_size(wire_cl.as_bytes(), step).unwrap();
        assert_eq!(status, Some(200));
        assert!(complete);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].data, "cl-one");
        assert_eq!(msgs[1].data, "cl-two");
    }

    // Content-Length: 0 completes immediately in feed
    let mut dec = HttpSseDecoder::new();
    let msgs = dec
        .feed(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n")
        .unwrap();
    assert!(msgs.is_empty());
    assert!(dec.is_complete());
    assert_eq!(dec.status(), Some(204));

    // Close-delimited with trailing event lacking final blank line (flushed in finish)
    let wire_close = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: tail\ndata: final";
    for step in [1usize, 13, wire_close.len()] {
        let (status, complete, msgs) = decode_with_chunk_size(wire_close, step).unwrap();
        assert_eq!(status, Some(200));
        assert!(complete);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].event.as_deref(), Some("tail"));
        assert_eq!(msgs[0].data, "final");
    }

    // Non-2xx chunked HTTP error caps error_body at 8 KiB
    let big_err = "E".repeat(12_000);
    let wire_err = format!(
        "HTTP/1.1 502 Bad Gateway\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
        big_err.len(),
        big_err
    );
    let err = decode_with_chunk_size(wire_err.as_bytes(), 37).unwrap_err();
    match err {
        SseError::HttpStatus { status, body } => {
            assert_eq!(status, 502);
            assert_eq!(body.len(), 8192);
        }
        other => panic!("expected HttpStatus, got {other:?}"),
    }
}

#[test]
fn sse_rejects_invalid_chunk_size_crlf_and_header_smuggling() {
    let bad_chunk_cases: &[(&str, &[u8])] = &[
        (
            "non-hex chunk size",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\nhello\r\n0\r\n\r\n",
        ),
        (
            "empty chunk size",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n\r\n0\r\n\r\n",
        ),
        (
            "leading plus sign smuggling",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n+5\r\nhello\r\n0\r\n\r\n",
        ),
        (
            "negative chunk size",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n-5\r\nhello\r\n0\r\n\r\n",
        ),
        (
            "chunk size usize overflow",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nffffffffffffffffffff\r\n0\r\n\r\n",
        ),
        (
            "bare LF on chunk size line",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\nhello\r\n0\r\n\r\n",
        ),
        (
            "embedded CR in chunk size line",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r;ext=1\r\nhello\r\n0\r\n\r\n",
        ),
        (
            "bad chunk terminator XX",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhelloXX0\r\n\r\n",
        ),
        (
            "bad chunk terminator CR+X",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\rX0\r\n\r\n",
        ),
        (
            "bad chunk terminator LF+CR",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\n\r0\r\n\r\n",
        ),
        (
            "bare LF in trailers",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nX-Foo: bar\n\r\n",
        ),
    ];

    for &(label, wire) in bad_chunk_cases {
        for step in [1usize, 7, wire.len()] {
            let err = decode_with_chunk_size(wire, step).unwrap_err();
            assert_eq!(
                err,
                SseError::MalformedChunkSize,
                "case={label}, step={step}"
            );
        }
    }

    // Header smuggling / malformed header cases
    let bad_header_cases: &[(&str, &[u8])] = &[
        (
            "conflicting duplicate Content-Length",
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 10\r\n\r\nhello",
        ),
        (
            "signed Content-Length",
            b"HTTP/1.1 200 OK\r\nContent-Length: +5\r\n\r\nhello",
        ),
        (
            "non-3-digit status code",
            b"HTTP/1.1 +200 OK\r\nContent-Length: 0\r\n\r\n",
        ),
        (
            "truncated headers before EOF",
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n",
        ),
    ];
    for &(label, wire) in bad_header_cases {
        for step in [1usize, wire.len()] {
            let err = decode_with_chunk_size(wire, step).unwrap_err();
            assert_eq!(
                err,
                SseError::MalformedHeaders,
                "case={label}, step={step}"
            );
        }
    }
}

#[test]
fn sse_enforces_oversized_header_chunk_trailer_and_line_caps() {
    // 1. Exact 16 KiB header succeeds even byte-by-byte.
    let prefix = b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\nX-Pad: ";
    let pad_len = 16 * 1024 - prefix.len();
    let mut exact_hdr = Vec::with_capacity(16 * 1024 + 32);
    exact_hdr.extend_from_slice(prefix);
    exact_hdr.extend(core::iter::repeat(b'a').take(pad_len));
    exact_hdr.extend_from_slice(b"\r\n\r\ndata: ok\n\n");
    let (st, done, msgs) = decode_with_chunk_size(&exact_hdr, 1).unwrap();
    assert_eq!(st, Some(200));
    assert!(done);
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0].data, "ok");

    // 2. 16 KiB + 1 byte header fails with HeaderTooLarge (bulk and incremental).
    let mut over_hdr = Vec::with_capacity(16 * 1024 + 32);
    over_hdr.extend_from_slice(prefix);
    over_hdr.extend(core::iter::repeat(b'a').take(pad_len + 1));
    over_hdr.extend_from_slice(b"\r\n\r\ndata: ok\n\n");
    assert_eq!(
        decode_with_chunk_size(&over_hdr, over_hdr.len()).unwrap_err(),
        SseError::HeaderTooLarge
    );
    assert_eq!(
        decode_with_chunk_size(&over_hdr, 17).unwrap_err(),
        SseError::HeaderTooLarge
    );

    // 3. Oversized chunk (> 16 MiB) rejected immediately without allocating.
    let over_chunk = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1000001\r\n";
    assert_eq!(
        decode_with_chunk_size(over_chunk, over_chunk.len()).unwrap_err(),
        SseError::MalformedChunkSize
    );

    // 4. Oversized chunk-size extension line (> 4 KiB).
    let mut over_chunk_line = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5;".to_vec();
    over_chunk_line.extend(core::iter::repeat(b'x').take(4100));
    over_chunk_line.extend_from_slice(b"\r\nhello\r\n0\r\n\r\n");
    assert_eq!(
        decode_with_chunk_size(&over_chunk_line, 64).unwrap_err(),
        SseError::MalformedChunkSize
    );

    // 5. Oversized trailers (> 16 KiB).
    let mut over_trailers = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n".to_vec();
    for _ in 0..300 {
        over_trailers.extend_from_slice(b"X-Trailer-Line: 0123456789abcdef0123456789abcdef0123456789abcdef\r\n");
    }
    over_trailers.extend_from_slice(b"\r\n");
    assert_eq!(
        decode_with_chunk_size(&over_trailers, 128).unwrap_err(),
        SseError::HeaderTooLarge
    );

    // 6. Oversized single SSE line (> 4 MiB without newline).
    let mut dec = HttpSseDecoder::new();
    dec.feed(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: ")
        .unwrap();
    let big_block = vec![b'x'; 512 * 1024];
    let mut err = None;
    for _ in 0..10 {
        if let Err(e) = dec.feed(&big_block) {
            err = Some(e);
            break;
        }
    }
    assert_eq!(err, Some(SseError::HeaderTooLarge));

    // 7. Oversized accumulated SSE event (> 8 MiB across multiple `data:` lines).
    let mut dec2 = HttpSseDecoder::new();
    dec2.feed(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
        .unwrap();
    let mut line_block = Vec::with_capacity(512 * 1024 + 8);
    line_block.extend_from_slice(b"data: ");
    line_block.extend(core::iter::repeat(b'y').take(512 * 1024));
    line_block.push(b'\n');
    let mut err2 = None;
    for _ in 0..20 {
        if let Err(e) = dec2.feed(&line_block) {
            err2 = Some(e);
            break;
        }
    }
    assert_eq!(err2, Some(SseError::HeaderTooLarge));
}

// ============================ DIFF PARITY & EDGE-CASE TESTS ============================

#[test]
fn diff_empty_identical_all_new_all_deleted_and_no_trailing_newline() {
    assert!(assert_diff_roundtrip("", "").is_empty());
    assert!(assert_diff_roundtrip("alpha\nbeta\n", "alpha\nbeta\n").is_empty());
    assert!(assert_diff_roundtrip("single", "single").is_empty());
    // Trailing-newline-only difference has identical `.lines()` sequence -> 0 hunks.
    assert!(assert_diff_roundtrip("a\nb", "a\nb\n").is_empty());

    // All-new and all-deleted
    let h_add = assert_diff_roundtrip("", "first\nsecond\nthird\n");
    assert_eq!(h_add.len(), 1);
    assert_eq!((h_add[0].old_start, h_add[0].old_count), (0, 0));
    assert_eq!((h_add[0].new_start, h_add[0].new_count), (1, 3));

    let h_del = assert_diff_roundtrip("first\nsecond\nthird\n", "");
    assert_eq!(h_del.len(), 1);
    assert_eq!((h_del[0].old_start, h_del[0].old_count), (1, 3));
    assert_eq!((h_del[0].new_start, h_del[0].new_count), (0, 0));

    // Single-line without trailing newline
    assert_diff_roundtrip("", "solo");
    assert_diff_roundtrip("solo", "");
    assert_diff_roundtrip("a\nb\nc", "a\nB\nc");
    assert_diff_roundtrip("a\r\nb\r\nc\r\n", "a\r\nb\r\nC\r\n");
    assert_diff_roundtrip("\n\nfoo\n\n", "\nbar\n\n");
}

#[test]
fn diff_unicode_multibyte_roundtrip() {
    let old = "こんにちは世界\nمرحبا بالعالم\n🦀 Rust + SexOS 🔥\ncafe\u{0301}\nunchanged\n👨‍👩‍👧‍👦 family\n";
    let new = "こんにちは世界\nمرحبا بالعالم\n🦀 Pure-Rust Myers ⚡\ncafé\nunchanged\nadded 中文行\n👨‍👩‍👧‍👦 family\n";
    let hunks = assert_diff_roundtrip(old, new);
    assert_eq!(hunks.len(), 1);
    let unified = format_unified_diff("unicode.txt", old, new);
    assert!(unified.contains("-🦀 Rust + SexOS 🔥\n"));
    assert!(unified.contains("+🦀 Pure-Rust Myers ⚡\n"));
    assert!(unified.contains("+added 中文行\n"));
}

#[test]
fn diff_context_merge_boundary_6_vs_7_unchanged_lines() {
    // 6 unchanged lines between two edits -> 3 trailing + 3 leading touch -> merged into 1 hunk.
    let old6 = "x0\nA\n1\n2\n3\n4\n5\n6\nB\nx9\n";
    let new6 = "x0\nA2\n1\n2\n3\n4\n5\n6\nB2\nx9\n";
    let h6 = assert_diff_roundtrip(old6, new6);
    assert_eq!(h6.len(), 1);

    // 7 unchanged lines between two edits -> 2 separate hunks.
    let old7 = "x0\nA\n1\n2\n3\n4\n5\n6\n7\nB\nx9\n";
    let new7 = "x0\nA2\n1\n2\n3\n4\n5\n6\n7\nB2\nx9\n";
    let h7 = assert_diff_roundtrip(old7, new7);
    assert_eq!(h7.len(), 2);
}

#[test]
fn diff_5000_lines_5pct_edits_exact_hunks_and_roundtrip() {
    let (old, new) = build_diff_pair(5000, 5);
    let hunks = assert_diff_roundtrip(&old, &new);
    // Previously fell back to 1 giant monolithic replace hunk of 9,926 lines!
    assert!(
        hunks.len() > 200,
        "expected granular hunks, got {}",
        hunks.len()
    );
    let changed: usize = hunks
        .iter()
        .flat_map(|h| h.lines.iter())
        .filter(|l| l.kind != DiffLineKind::Context)
        .count();
    assert!(
        changed < 400,
        "expected minimal ~332 changed lines, got {}",
        changed
    );
}

#[test]
fn diff_exact_optimality_matches_reference_lcs_across_200_cases() {
    let alphabet = ["a", "b", "c", "d", ""];
    let mut seed: u64 = 0x5eed_cafe_beef_1234;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    for case in 0..200usize {
        let (n, m) = match case {
            0 => (1, 15),
            1 => (15, 1),
            2 => (2, 25),
            3 => (25, 2),
            4 => (2, 2),
            5 => (3, 3),
            _ => ((next_u64() % 42) as usize, (next_u64() % 42) as usize),
        };
        let mut old_lines = Vec::with_capacity(n);
        let mut new_lines = Vec::with_capacity(m);
        for _ in 0..n {
            old_lines.push(alphabet[(next_u64() as usize) % alphabet.len()]);
        }
        for _ in 0..m {
            new_lines.push(alphabet[(next_u64() as usize) % alphabet.len()]);
        }
        let old = old_lines.join("\n");
        let new = new_lines.join("\n");

        let hunks = assert_diff_roundtrip(&old, &new);

        let actual_edits: usize = hunks
            .iter()
            .flat_map(|h| h.lines.iter())
            .filter(|l| l.kind != DiffLineKind::Context)
            .count();
        let old_v: Vec<&str> = old.lines().collect();
        let new_v: Vec<&str> = new.lines().collect();
        let optimal_edits = reference_lcs_edit_distance(&old_v, &new_v);
        assert_eq!(
            actual_edits, optimal_edits,
            "non-optimal edit script on case {case} (n={n}, m={m})"
        );
    }
}

#[test]
fn diff_beyond_edit_budget_falls_back_safely_and_roundtrips() {
    // 9,000 completely disjoint lines => edit distance 18,000 > 2 * MAX_HALF_D (8,192).
    let mut old = String::with_capacity(9000 * 12);
    let mut new = String::with_capacity(9000 * 12);
    old.push_str("shared_head\n");
    new.push_str("shared_head\n");
    for i in 0..9000 {
        let _ = writeln!(&mut old, "old_line_{i}");
        let _ = writeln!(&mut new, "new_line_{i}");
    }
    old.push_str("shared_tail\n");
    new.push_str("shared_tail\n");

    let hunks = assert_diff_roundtrip(&old, &new);
    assert_eq!(hunks.len(), 1);
    assert_eq!(hunks[0].old_count, 9002);
    assert_eq!(hunks[0].new_count, 9002);
}

// ============================ RELEASE BENCHMARK HARNESS ============================

#[test]
#[ignore]
fn bench_sse_and_diff_perf() {
    let (wire_1m, expected_events) = build_chunked_sse_stream(1024 * 1024);
    println!(
        "=== SSE 1 MiB Chunked Stream (wire={} B, events={}) ===",
        wire_1m.len(),
        expected_events
    );

    for &(label, chunk_sz, iters) in &[
        ("16B", 16usize, 15usize),
        ("64B", 64usize, 15usize),
        ("4096B", 4096usize, 15usize),
        ("full_1MiB", wire_1m.len(), 11usize),
    ] {
        let mut msg_count = 0usize;
        let (min_us, median_us) = bench_min_median_us(3, iters, || {
            let mut dec = HttpSseDecoder::new();
            let mut count = 0usize;
            for chunk in black_box(wire_1m.as_slice()).chunks(chunk_sz) {
                let msgs = dec.feed(chunk).unwrap();
                count += msgs.len();
                black_box(msgs);
            }
            let tail = dec.finish().unwrap();
            count += tail.len();
            black_box(tail);
            msg_count = count;
        });
        assert_eq!(msg_count, expected_events);

        let alloc = measure_allocs(|| {
            let mut dec = HttpSseDecoder::new();
            for chunk in black_box(wire_1m.as_slice()).chunks(chunk_sz) {
                let msgs = dec.feed(chunk).unwrap();
                black_box(msgs);
            }
            let tail = dec.finish().unwrap();
            black_box(tail);
        });
        let mib_s = (wire_1m.len() as f64 / (1024.0 * 1024.0)) / (median_us / 1_000_000.0);
        println!(
            "SSE {:>9}: median={:9.1} us (min={:8.1} us, {:7.1} MiB/s) | peak_live={:9} B | total_alloc={:10} B | allocs={}",
            label, median_us, min_us, mib_s, alloc.peak_live, alloc.total_bytes, alloc.alloc_count
        );
    }

    println!("\n=== Diff 5% Edits ===");
    for &(label, lines, iters) in &[
        ("small_100", 100usize, 101usize),
        ("medium_1400", 1400usize, 21usize),
        ("medium_1500", 1500usize, 21usize),
        ("large_5000", 5000usize, 15usize),
    ] {
        let (old, new) = build_diff_pair(lines, 5);
        let mut hunks_len = 0usize;
        let mut diff_lines_len = 0usize;
        let mut added = 0usize;
        let mut removed = 0usize;
        let (min_us, median_us) = bench_min_median_us(3, iters, || {
            let hunks = compute_diff(black_box(&old), black_box(&new));
            hunks_len = hunks.len();
            diff_lines_len = hunks.iter().map(|h| h.lines.len()).sum();
            added = hunks
                .iter()
                .flat_map(|h| h.lines.iter())
                .filter(|l| l.kind == DiffLineKind::Added)
                .count();
            removed = hunks
                .iter()
                .flat_map(|h| h.lines.iter())
                .filter(|l| l.kind == DiffLineKind::Removed)
                .count();
            black_box(hunks);
        });
        let alloc = measure_allocs(|| {
            let hunks = compute_diff(black_box(&old), black_box(&new));
            black_box(hunks);
        });
        println!(
            "DIFF {:>11}: median={:9.1} us (min={:8.1} us) | hunks={:4} | diff_lines={:5} (+{}/-{}) | peak_live={:9} B | total_alloc={:10} B | allocs={}",
            label,
            median_us,
            min_us,
            hunks_len,
            diff_lines_len,
            added,
            removed,
            alloc.peak_live,
            alloc.total_bytes,
            alloc.alloc_count
        );
    }

    for &(label, lines, iters) in &[
        ("unified_1500", 1500usize, 21usize),
        ("unified_5000", 5000usize, 15usize),
    ] {
        let (old, new) = build_diff_pair(lines, 5);
        let mut out_bytes = 0usize;
        let (min_us, median_us) = bench_min_median_us(3, iters, || {
            let s = format_unified_diff("src/bench.rs", black_box(&old), black_box(&new));
            out_bytes = s.len();
            black_box(s);
        });
        let alloc = measure_allocs(|| {
            let s = format_unified_diff("src/bench.rs", black_box(&old), black_box(&new));
            black_box(s);
        });
        println!(
            "UNIF {:>11}: median={:9.1} us (min={:8.1} us) | out_bytes={:7} | peak_live={:9} B | total_alloc={:10} B | allocs={}",
            label, median_us, min_us, out_bytes, alloc.peak_live, alloc.total_bytes, alloc.alloc_count
        );
    }
}
