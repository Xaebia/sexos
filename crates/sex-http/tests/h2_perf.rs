// SPDX-License-Identifier: GPL-3.0-only
//! Release falsification micro-benchmarks & correctness regressions for:
//! 1. `sex_http::h2::Client::receive` (4 MiB burst of 16 KiB DATA frames in 1-4 KiB chunks)
//! 2. HPACK request header encoding (`hpack::encode` and `h2::Client::request`) across 2,000 requests
//! 3. `sex_http::hpack_dynamic` Huffman decoding across 10,000 compressed response header blocks

use std::hint::black_box;
use std::time::{Duration, Instant};

use sex_http::h2::{
    hpack, Client, Error as H2Error, Event, CONTINUATION, DATA, FRAME_SIZE_ERROR, HEADERS,
    OUR_MAX_FRAME, PING, PREFACE, SETTINGS,
};
use sex_http::hpack_dynamic::{
    huffman_decode as dyn_huffman_decode, huffman_decode_into as dyn_huffman_decode_into,
    huffman_encode as dyn_huffman_encode, HpackDecoder, HpackEncoder, HpackError, IndexingMode,
};

const END_STREAM: u8 = 1;
const END_HEADERS: u8 = 4;
const PADDED: u8 = 8;

fn raw_frame(out: &mut Vec<u8>, kind: u8, flags: u8, stream: u32, payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes()[1..]);
    out.push(kind);
    out.push(flags);
    out.extend_from_slice(&(stream & 0x7fff_ffff).to_be_bytes());
    out.extend_from_slice(payload);
}

fn settings_frame(pairs: &[(u16, u32)]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(pairs.len() * 6);
    for &(id, val) in pairs {
        payload.extend_from_slice(&id.to_be_bytes());
        payload.extend_from_slice(&val.to_be_bytes());
    }
    let mut frame = Vec::with_capacity(9 + payload.len());
    raw_frame(&mut frame, SETTINGS, 0, 0, &payload);
    frame
}

fn status_head(status: &[u8], extra: &[(&[u8], &[u8])]) -> Vec<u8> {
    let mut all = Vec::with_capacity(1 + extra.len());
    all.push((&b":status"[..], status));
    all.extend_from_slice(extra);
    let mut block = Vec::new();
    hpack::encode(&mut block, &all);
    block
}

struct Stats {
    min_us: f64,
    p50_us: f64,
    p99_us: f64,
}

fn bench_stats(warmup: usize, trials: usize, mut f: impl FnMut()) -> Stats {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed());
    }
    times.sort();
    let to_us = |d: Duration| d.as_secs_f64() * 1e6;
    let p99_idx = ((trials * 99) / 100).min(trials - 1);
    Stats {
        min_us: to_us(times[0]),
        p50_us: to_us(times[trials / 2]),
        p99_us: to_us(times[p99_idx]),
    }
}

#[test]
fn bench_h2_receive_hpack_encode_and_dynamic_huffman() {
    let (warmup, trials) = if cfg!(debug_assertions) { (1, 3) } else { (3, 15) };

    // ========================================================================
    // 1. h2::Client::receive: 4 MiB burst of 256 x 16 KiB DATA frames
    //    fed in realistic 1-4 KiB TLS record chunks (+ 64 KiB socket-read variant)
    // ========================================================================
    const FRAME_SIZE: usize = 16_384;
    const NUM_FRAMES: usize = 256; // 4 MiB exact
    const TOTAL_BODY_BYTES: usize = FRAME_SIZE * NUM_FRAMES;

    let mut data_wire = Vec::with_capacity(NUM_FRAMES * (9 + FRAME_SIZE));
    let mut payload = vec![0u8; FRAME_SIZE];
    for frame_idx in 0..NUM_FRAMES {
        let base = (frame_idx & 0xff) as u8;
        for (j, b) in payload.iter_mut().enumerate() {
            *b = base.wrapping_add((j as u8).wrapping_mul(31));
        }
        let flags = if frame_idx + 1 == NUM_FRAMES { END_STREAM } else { 0 };
        raw_frame(&mut data_wire, DATA, flags, 1, &payload);
    }

    let resp_headers = {
        let block = status_head(
            b"200",
            &[
                (b"content-type", b"application/octet-stream"),
                (b"content-length", b"4194304"),
            ],
        );
        let mut f = Vec::with_capacity(9 + block.len());
        raw_frame(&mut f, HEADERS, END_HEADERS, 1, &block);
        f
    };
    let srv_settings = settings_frame(&[(3, 100)]);
    let tls_chunk_sizes: [usize; 8] = [1369, 2048, 3072, 4096, 1440, 2738, 3584, 1024];

    let run_receive_burst = |chunk_sizes: &[usize]| -> Stats {
        let mut sample_times = Vec::with_capacity(trials);
        for iter in 0..(warmup + trials) {
            let mut client = Client::new();
            client.receive(&srv_settings).unwrap();
            client.output();
            let sid = client
                .request(
                    b"GET",
                    b"https",
                    b"cdn.example.com",
                    b"/assets/bundle.bin",
                    &[],
                    None,
                )
                .unwrap();
            assert_eq!(sid, 1);
            client.output();
            client.receive(&resp_headers).unwrap();
            while client.event().is_some() {}

            let t0 = Instant::now();
            let mut pos = 0usize;
            let mut ci = 0usize;
            let mut got_bytes = 0usize;
            let mut checksum = 0u64;
            let mut ended = false;
            while pos < data_wire.len() {
                let step = chunk_sizes[ci % chunk_sizes.len()];
                ci += 1;
                let end = (pos + step).min(data_wire.len());
                client.receive(black_box(&data_wire[pos..end])).unwrap();
                pos = end;
                while let Some(ev) = client.event() {
                    match ev {
                        Event::Data { bytes, .. } => {
                            got_bytes += bytes.len();
                            checksum = checksum
                                .wrapping_add(bytes[0] as u64)
                                .wrapping_add(bytes[bytes.len() - 1] as u64);
                        }
                        Event::End { .. } => ended = true,
                        other => panic!("unexpected event: {other:?}"),
                    }
                }
                if client.has_output() {
                    black_box(client.output());
                }
            }
            let elapsed = t0.elapsed();
            assert_eq!(got_bytes, TOTAL_BODY_BYTES);
            assert!(ended);
            black_box(checksum);
            if iter >= warmup {
                sample_times.push(elapsed);
            }
        }
        sample_times.sort();
        let to_us = |d: Duration| d.as_secs_f64() * 1e6;
        let p99_idx = ((trials * 99) / 100).min(trials - 1);
        Stats {
            min_us: to_us(sample_times[0]),
            p50_us: to_us(sample_times[trials / 2]),
            p99_us: to_us(sample_times[p99_idx]),
        }
    };

    let s_recv_tls = run_receive_burst(&tls_chunk_sizes);
    let s_recv_64k = run_receive_burst(&[65_536]);

    // ========================================================================
    // 2. HPACK Request Header Encoding across 2,000 realistic browser requests
    // ========================================================================
    const NUM_REQS: usize = 2000;
    let authorities: [&[u8]; 3] = [
        b"www.example.com",
        b"cdn.example.com",
        b"api.example.com",
    ];
    let paths: Vec<Vec<u8>> = (0..NUM_REQS)
        .map(|i| match i % 20 {
            0 => b"/".to_vec(),
            1 => b"/index.html".to_vec(),
            _ => format!("/api/v2/items/{i}?page={}&limit=50&sort=updated_at", i % 64).into_bytes(),
        })
        .collect();
    let dests: [&[u8]; 4] = [b"empty", b"script", b"image", b"document"];
    let modes: [&[u8]; 3] = [b"cors", b"no-cors", b"navigate"];
    let ua = b"Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";
    let accept = b"text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8";
    let accept_enc = b"gzip, deflate, br, zstd";
    let accept_lang = b"en-US,en;q=0.9";
    let sec_ch_ua = b"\"Chromium\";v=\"131\", \"Not_A Brand\";v=\"24\"";
    let sec_ch_mobile = b"?0";
    let sec_ch_plat = b"\"macOS\"";
    let sec_fetch_site = b"same-origin";
    let cookie = b"sid=a8f92b31c0d4e5f6; pref=dark; tz=America/Los_Angeles";
    let cache_ctrl = b"no-cache";

    // 2a. Stateless `hpack::encode`
    let mut stateless_wire_bytes = 0usize;
    let s_hpack_stateless = bench_stats(warmup, trials, || {
        let mut out = Vec::with_capacity(512);
        let mut total_wire = 0usize;
        for i in 0..NUM_REQS {
            out.clear();
            let method: &[u8] = if i % 10 == 9 { b"POST" } else { b"GET" };
            let headers: [(&[u8], &[u8]); 14] = [
                (b":method", method),
                (b":scheme", b"https"),
                (b":authority", authorities[i % authorities.len()]),
                (b":path", paths[i].as_slice()),
                (b"user-agent", ua),
                (b"accept", accept),
                (b"accept-encoding", accept_enc),
                (b"accept-language", accept_lang),
                (b"sec-ch-ua", sec_ch_ua),
                (b"sec-ch-ua-mobile", sec_ch_mobile),
                (b"sec-ch-ua-platform", sec_ch_plat),
                (b"sec-fetch-site", sec_fetch_site),
                (b"sec-fetch-mode", modes[i % modes.len()]),
                (b"cookie", cookie),
            ];
            hpack::encode(&mut out, black_box(&headers));
            total_wire += out.len();
        }
        stateless_wire_bytes = total_wire;
        black_box(total_wire);
    });

    // 2b. End-to-end `h2::Client::request` header emission across 2,000 requests
    let big_streams_settings = settings_frame(&[(3, 4096)]);
    let mut client_wire_bytes = 0usize;
    let s_h2_client_req = bench_stats(warmup, trials, || {
        let mut client = Client::new();
        client.receive(&big_streams_settings).unwrap();
        client.output();
        let mut total_wire = 0usize;
        for i in 0..NUM_REQS {
            let method: &[u8] = if i % 10 == 9 { b"POST" } else { b"GET" };
            let extra: [(&[u8], &[u8]); 12] = [
                (b"user-agent", ua),
                (b"accept", accept),
                (b"accept-encoding", accept_enc),
                (b"accept-language", accept_lang),
                (b"sec-ch-ua", sec_ch_ua),
                (b"sec-ch-ua-mobile", sec_ch_mobile),
                (b"sec-ch-ua-platform", sec_ch_plat),
                (b"sec-fetch-site", sec_fetch_site),
                (b"sec-fetch-mode", modes[i % modes.len()]),
                (b"sec-fetch-dest", dests[i % dests.len()]),
                (b"cache-control", cache_ctrl),
                (b"cookie", cookie),
            ];
            let sid = client
                .request(
                    method,
                    b"https",
                    authorities[i % authorities.len()],
                    paths[i].as_slice(),
                    black_box(&extra),
                    None,
                )
                .unwrap();
            black_box(sid);
            if i % 32 == 31 {
                total_wire += client.output().len();
            }
        }
        total_wire += client.output().len();
        client_wire_bytes = total_wire;
        black_box(total_wire);
    });

    // ========================================================================
    // 3. hpack_dynamic.rs Huffman decoding across 10,000 response header blocks
    // ========================================================================
    const NUM_RESP_BLOCKS: usize = 10_000;
    let resp_values: [&[u8]; 12] = [
        b"text/html; charset=utf-8",
        b"public, max-age=31536000, immutable",
        b"W/\"9f8a7c6b5d4e3f2a10\"",
        b"Thu, 24 Dec 2026 18:30:00 GMT",
        b"cloudflare",
        b"gzip",
        b"Accept-Encoding, Origin",
        b"max-age=63072000; includeSubDomains; preload",
        b"nosniff",
        b"SAMEORIGIN",
        b"https://cdn.example.com/assets/app.9f8a7c6b.min.js",
        b"session=abc123def456; Path=/; HttpOnly; Secure; SameSite=Lax",
    ];
    let resp_huff_encoded: Vec<Vec<u8>> = resp_values
        .iter()
        .map(|v| dyn_huffman_encode(v))
        .collect();
    let resp_plain_bytes_per_block: usize = resp_values.iter().map(|v| v.len()).sum();
    let resp_total_plain_bytes = resp_plain_bytes_per_block * NUM_RESP_BLOCKS;

    // 3a. Raw `hpack_dynamic::huffman_decode_into` over 10,000 response header blocks
    let s_dyn_huff_raw = bench_stats(warmup, trials, || {
        let mut scratch = Vec::with_capacity(128);
        let mut total = 0usize;
        for _ in 0..NUM_RESP_BLOCKS {
            for enc in &resp_huff_encoded {
                scratch.clear();
                dyn_huffman_decode_into(black_box(enc), &mut scratch, 4096).unwrap();
                total += scratch.len();
            }
        }
        assert_eq!(total, resp_total_plain_bytes);
        black_box(total);
    });

    // 3b. Full `hpack_dynamic::HpackDecoder::decode` over 10,000 Huffman response blocks
    let resp_block = {
        let mut enc = HpackEncoder::new(0, true);
        let mut block = Vec::new();
        let fields: [(&[u8], &[u8]); 13] = [
            (b":status", b"200"),
            (b"content-type", resp_values[0]),
            (b"cache-control", resp_values[1]),
            (b"etag", resp_values[2]),
            (b"date", resp_values[3]),
            (b"server", resp_values[4]),
            (b"content-encoding", resp_values[5]),
            (b"vary", resp_values[6]),
            (b"strict-transport-security", resp_values[7]),
            (b"x-content-type-options", resp_values[8]),
            (b"x-frame-options", resp_values[9]),
            (b"link", resp_values[10]),
            (b"set-cookie", resp_values[11]),
        ];
        for &(n, v) in &fields {
            enc.encode_field(n, v, IndexingMode::WithoutIndexing, &mut block);
        }
        block
    };
    let s_dyn_hpack_dec = bench_stats(warmup, trials, || {
        let mut dec = HpackDecoder::with_defaults();
        let mut total_hdrs = 0usize;
        for _ in 0..NUM_RESP_BLOCKS {
            let hdrs = dec.decode(black_box(&resp_block)).unwrap();
            total_hdrs += hdrs.len();
        }
        assert_eq!(total_hdrs, NUM_RESP_BLOCKS * 13);
        black_box(total_hdrs);
    });

    println!(
        "BENCH h2_recv_4m_tls_chunks min_us={:.1} p50_us={:.1} p99_us={:.1} MBps={:.1}",
        s_recv_tls.min_us,
        s_recv_tls.p50_us,
        s_recv_tls.p99_us,
        (TOTAL_BODY_BYTES as f64) / s_recv_tls.p50_us
    );
    println!(
        "BENCH h2_recv_4m_64k_chunks min_us={:.1} p50_us={:.1} p99_us={:.1} MBps={:.1}",
        s_recv_64k.min_us,
        s_recv_64k.p50_us,
        s_recv_64k.p99_us,
        (TOTAL_BODY_BYTES as f64) / s_recv_64k.p50_us
    );
    println!(
        "BENCH hpack_encode_2k_stateless min_us={:.1} p50_us={:.1} p99_us={:.1} wire_bytes={}",
        s_hpack_stateless.min_us,
        s_hpack_stateless.p50_us,
        s_hpack_stateless.p99_us,
        stateless_wire_bytes
    );
    println!(
        "BENCH h2_client_req_2k min_us={:.1} p50_us={:.1} p99_us={:.1} wire_bytes={}",
        s_h2_client_req.min_us,
        s_h2_client_req.p50_us,
        s_h2_client_req.p99_us,
        client_wire_bytes
    );
    println!(
        "BENCH hpack_dyn_huff_10k_raw min_us={:.1} p50_us={:.1} p99_us={:.1} plain_bytes={} MBps={:.1}",
        s_dyn_huff_raw.min_us,
        s_dyn_huff_raw.p50_us,
        s_dyn_huff_raw.p99_us,
        resp_total_plain_bytes,
        (resp_total_plain_bytes as f64) / s_dyn_huff_raw.p50_us
    );
    println!(
        "BENCH hpack_dyn_decoder_10k min_us={:.1} p50_us={:.1} p99_us={:.1} wire_bytes={}",
        s_dyn_hpack_dec.min_us,
        s_dyn_hpack_dec.p50_us,
        s_dyn_hpack_dec.p99_us,
        resp_block.len() * NUM_RESP_BLOCKS
    );
}

fn parse_client_frames(bytes: &[u8]) -> Vec<(u8, u8, u32, Vec<u8>)> {
    let mut b = bytes.strip_prefix(PREFACE).unwrap_or(bytes);
    let mut out = Vec::new();
    while b.len() >= 9 {
        let len = u32::from_be_bytes([0, b[0], b[1], b[2]]) as usize;
        let kind = b[3];
        let flags = b[4];
        let stream = u32::from_be_bytes([b[5], b[6], b[7], b[8]]) & 0x7fff_ffff;
        out.push((kind, flags, stream, b[9..9 + len].to_vec()));
        b = &b[9 + len..];
    }
    out
}

#[test]
fn cursor_compaction_under_1byte_partial_and_multiframe_feeds() {
    // Build a >200 KiB multi-frame stream (forcing multiple 64 KiB cursor compactions)
    // combining HEADERS + CONTINUATION, PADDED DATA, normal DATA, PING, and END_STREAM.
    let head_block = status_head(
        b"200",
        &[
            (b"content-type", b"application/octet-stream"),
            (b"x-long-header", &[b'h'; 240]),
        ],
    );
    let mut expected_body = Vec::new();
    let mut wire = Vec::new();
    raw_frame(&mut wire, HEADERS, 0, 1, &head_block[..60]);
    raw_frame(&mut wire, CONTINUATION, END_HEADERS, 1, &head_block[60..]);

    for idx in 0..16usize {
        let chunk: Vec<u8> = (0..12_345)
            .map(|j| ((idx * 37 + j * 13) & 0xff) as u8)
            .collect();
        expected_body.extend_from_slice(&chunk);
        if idx % 3 == 0 {
            let pad_len = 7usize;
            let mut padded = Vec::with_capacity(1 + chunk.len() + pad_len);
            padded.push(pad_len as u8);
            padded.extend_from_slice(&chunk);
            padded.resize(padded.len() + pad_len, 0);
            let flags = PADDED | if idx == 15 { END_STREAM } else { 0 };
            raw_frame(&mut wire, DATA, flags, 1, &padded);
        } else {
            let flags = if idx == 15 { END_STREAM } else { 0 };
            raw_frame(&mut wire, DATA, flags, 1, &chunk);
        }
        if idx % 4 == 2 {
            raw_frame(&mut wire, PING, 0, 0, &(idx as u64).to_be_bytes());
        }
    }

    let srv_settings = settings_frame(&[(3, 100)]);
    // Test 1-byte feed, odd/prime fragmented feeds, large unaligned feeds, and whole-buffer feed.
    let patterns: [&[usize]; 5] = [
        &[1],
        &[7, 13, 3, 29, 1],
        &[997, 1369, 4097, 257],
        &[32_771, 65_537],
        &[wire.len()],
    ];

    for pat in patterns {
        let mut client = Client::new();
        client.receive(&srv_settings).unwrap();
        client.output();
        let sid = client
            .request(b"GET", b"https", b"example.com", b"/stream", &[], None)
            .unwrap();
        assert_eq!(sid, 1);
        client.output();

        let mut got_status = 0u16;
        let mut got_body = Vec::with_capacity(expected_body.len());
        let mut ended = false;
        let mut pos = 0usize;
        let mut pi = 0usize;
        while pos < wire.len() {
            let step = pat[pi % pat.len()];
            pi += 1;
            let end = (pos + step).min(wire.len());
            client.receive(&wire[pos..end]).unwrap();
            pos = end;
            while let Some(ev) = client.event() {
                match ev {
                    Event::Headers { stream, status, trailers, .. } => {
                        assert_eq!(stream, 1);
                        assert!(!trailers);
                        got_status = status;
                    }
                    Event::Data { stream, bytes } => {
                        assert_eq!(stream, 1);
                        got_body.extend_from_slice(&bytes);
                    }
                    Event::End { stream } => {
                        assert_eq!(stream, 1);
                        ended = true;
                    }
                    other => panic!("unexpected event for pattern {pat:?}: {other:?}"),
                }
            }
            if client.has_output() {
                client.output();
            }
        }
        assert_eq!(got_status, 200);
        assert_eq!(got_body, expected_body);
        assert!(ended);
        assert_eq!(client.active(), 0);
    }

    // Oversized frame after buffered partial prefix must fail cleanly with FRAME_SIZE_ERROR.
    let mut client = Client::new();
    client.receive(&srv_settings).unwrap();
    client.output();
    client.request(b"GET", b"https", b"example.com", b"/", &[], None).unwrap();
    client.output();
    let mut bad = Vec::new();
    raw_frame(&mut bad, PING, 0, 0, b"12345678");
    bad.extend_from_slice(&((OUR_MAX_FRAME + 1) as u32).to_be_bytes()[1..]);
    bad.extend_from_slice(&[DATA, 0, 0, 0, 0, 1]);
    // Feed first 5 bytes so cursor enters buffered mode, then feed the rest.
    client.receive(&bad[..5]).unwrap();
    assert_eq!(
        client.receive(&bad[5..]),
        Err(H2Error::Connection(FRAME_SIZE_ERROR))
    );
}

#[test]
fn h2_client_dynamic_hpack_settings_resize_zero_and_queued_cancel() {
    let mut client = Client::new();
    // Server starts with MAX_CONCURRENT_STREAMS = 1 and default 4096-byte HPACK table.
    client.receive(&settings_frame(&[(3, 1)])).unwrap();
    client.output();

    let mut srv_dec = hpack::Decoder::new(4096, 65_536);

    let extra: [(&[u8], &[u8]); 5] = [
        (b"user-agent", b"SexOS-Browser/2.0 (RISC-V; Kintsugi)"),
        (b"sec-ch-ua", b"\"SexOS\";v=\"2\""),
        (b"accept-language", b"en-US,en;q=0.9"),
        (b"authorization", b"Bearer top-secret-token"),
        (b"cookie", b"sid=never-indexed-cookie"),
    ];

    // Queue 3 requests while MAX_CONCURRENT_STREAMS = 1: s1 launches immediately, s2 & s3 queue.
    let s1 = client
        .request(b"GET", b"https", b"api.example.com", b"/one", &extra, None)
        .unwrap();
    let s2 = client
        .request(b"GET", b"https", b"api.example.com", b"/two", &extra, None)
        .unwrap();
    let s3 = client
        .request(b"GET", b"https", b"api.example.com", b"/three", &extra, None)
        .unwrap();

    // Cancel queued s2 BEFORE it ever hits the wire. Because encoding is deferred until launch,
    // s3 must still decode cleanly against srv_dec without HPACK table desynchronization!
    client.cancel(s2);

    let fr1 = parse_client_frames(&client.output());
    assert_eq!(fr1.len(), 1);
    assert_eq!((fr1[0].0, fr1[0].2), (HEADERS, s1));
    let h1 = srv_dec.decode(&fr1[0].3).unwrap();
    assert!(h1.contains(&(b":path".to_vec(), b"/one".to_vec())));
    assert!(h1.contains(&(b"authorization".to_vec(), b"Bearer top-secret-token".to_vec())));
    assert!(h1.contains(&(b"cookie".to_vec(), b"sid=never-indexed-cookie".to_vec())));

    // Complete s1 -> s3 launches immediately using dynamic table entries from s1!
    let mut resp1 = Vec::new();
    raw_frame(&mut resp1, HEADERS, END_HEADERS | END_STREAM, s1, &status_head(b"200", &[]));
    client.receive(&resp1).unwrap();
    let fr3 = parse_client_frames(&client.output());
    let h3_frame = fr3.iter().find(|f| f.0 == HEADERS && f.2 == s3).expect("s3 HEADERS");
    assert!(
        h3_frame.3.len() < fr1[0].3.len(),
        "s3 should reuse dynamic entries from s1 ({} < {})",
        h3_frame.3.len(),
        fr1[0].3.len()
    );
    let h3 = srv_dec.decode(&h3_frame.3).unwrap();
    assert!(h3.contains(&(b":path".to_vec(), b"/three".to_vec())));
    assert!(h3.contains(&(b"user-agent".to_vec(), extra[0].1.to_vec())));

    // Complete s3, raise MAX_CONCURRENT_STREAMS, and test RFC 7541 §4.2 double resize (64 -> 256).
    let mut resp3 = Vec::new();
    raw_frame(&mut resp3, HEADERS, END_HEADERS | END_STREAM, s3, &status_head(b"200", &[]));
    client.receive(&resp3).unwrap();
    client.receive(&settings_frame(&[(1, 64), (3, 16)])).unwrap();
    client.receive(&settings_frame(&[(1, 256)])).unwrap();
    client.output();

    let s4 = client
        .request(b"GET", b"https", b"api.example.com", b"/four", &extra, None)
        .unwrap();
    let fr4 = parse_client_frames(&client.output());
    let h4_frame = fr4.iter().find(|f| f.0 == HEADERS && f.2 == s4).expect("s4 HEADERS");
    // Must start with two size updates (0x20.. for 64, then 0x20.. for 256).
    assert_eq!(h4_frame.3[0] & 0xe0, 0x20);
    let h4 = srv_dec.decode(&h4_frame.3).unwrap();
    assert!(h4.contains(&(b":path".to_vec(), b"/four".to_vec())));
    assert!(h4.contains(&(b"sec-ch-ua".to_vec(), extra[1].1.to_vec())));

    // Peer disables dynamic table completely via SETTINGS_HEADER_TABLE_SIZE = 0.
    client.receive(&settings_frame(&[(1, 0)])).unwrap();
    client.output();
    let s5 = client
        .request(b"GET", b"https", b"api.example.com", b"/five", &extra, None)
        .unwrap();
    let fr5 = parse_client_frames(&client.output());
    let h5_frame = fr5.iter().find(|f| f.0 == HEADERS && f.2 == s5).expect("s5 HEADERS");
    assert_eq!(h5_frame.3[0], 0x20, "must emit dynamic table size update 0");
    // A strict peer decoder capped at 0 must accept the size-0 update and decode s5 cleanly.
    let mut zero_dec = hpack::Decoder::new(0, 65_536);
    let h5 = zero_dec.decode(&h5_frame.3).unwrap();
    assert!(h5.contains(&(b":path".to_vec(), b"/five".to_vec())));
    assert!(h5.contains(&(b"user-agent".to_vec(), extra[0].1.to_vec())));
    // And a follow-up request with table size 0 must also decode cleanly with zero_dec.
    let s6 = client
        .request(b"GET", b"https", b"api.example.com", b"/six", &extra, None)
        .unwrap();
    let fr6 = parse_client_frames(&client.output());
    let h6_frame = fr6.iter().find(|f| f.0 == HEADERS && f.2 == s6).expect("s6 HEADERS");
    let h6 = zero_dec.decode(&h6_frame.3).unwrap();
    assert!(h6.contains(&(b":path".to_vec(), b"/six".to_vec())));
}

#[test]
fn hpack_dynamic_strict_rfc7541_huffman_eos_and_padding_rejection() {
    // 1. Embedded 30-bit EOS (0x3fffffff) at every bit offset 0..=7 must return HuffmanEosInData.
    // Prefix with valid 5..=8-bit symbols to hit every alignment modulo 8.
    let prefixes: [&[u8]; 8] = [
        b"",          // 0 bits
        b"0",         // 5 bits
        b" ",         // 6 bits
        b":",         // 7 bits
        b"&",         // 8 bits
        b"00",        // 10 bits -> mod 8 = 2
        b"0 ",        // 11 bits -> mod 8 = 3
        b"  ",        // 12 bits -> mod 8 = 4
    ];
    for p in prefixes {
        // Compute exact bitstream of `p` + 30 one-bits (EOS) + trailing ones to byte boundary.
        let mut bits: u64 = 0;
        let mut nbits: u32 = 0;
        let mut wire = Vec::new();
        for &b in p {
            let (code, len) = sex_http::hpack_dynamic::HUFFMAN_CODES[b as usize];
            bits = (bits << len) | code as u64;
            nbits += len as u32;
            while nbits >= 8 {
                nbits -= 8;
                wire.push((bits >> nbits) as u8);
            }
        }
        // Push 30 one-bits (EOS) + pad to next byte boundary with ones.
        bits = (bits << 30) | 0x3fff_ffff;
        nbits += 30;
        while nbits >= 8 {
            nbits -= 8;
            wire.push((bits >> nbits) as u8);
        }
        if nbits > 0 {
            wire.push(((bits << (8 - nbits)) as u8) | (0xffu8 >> nbits));
        }
        assert_eq!(
            dyn_huffman_decode(&wire),
            Err(HpackError::HuffmanEosInData),
            "failed EOS rejection for prefix {:?}",
            String::from_utf8_lossy(p)
        );
    }

    // 2. Non-all-1s padding for every pad length 1..=7 bits must return HuffmanInvalidPadding.
    // '0' = 5 bits (00000) -> 3 pad bits; all values 0..7 except 7 must fail.
    for pad in 0u8..7 {
        assert_eq!(
            dyn_huffman_decode(&[pad]),
            Err(HpackError::HuffmanInvalidPadding),
            "expected invalid padding for 0x{pad:02x}"
        );
    }
    assert_eq!(dyn_huffman_decode(&[0x07]).unwrap(), b"0");

    // 3. Overlong all-1s padding (8..=29 bits) after a complete symbol must fail.
    for extra_ones_bytes in 1..=3 {
        let mut buf = vec![0x07u8]; // '0' (5 bits) + 3 ones = 8 bits; adding 1..3 0xff adds 8..24 ones (total 11..27 ones < 30).
        buf.resize(1 + extra_ones_bytes, 0xff);
        assert_eq!(
            dyn_huffman_decode(&buf),
            Err(HpackError::HuffmanInvalidPadding),
            "expected invalid overlong padding for {extra_ones_bytes} extra 0xff bytes"
        );
    }

    // 4. `huffman_decode_into` respects `max_out_len` relative to pre-existing `out` bytes,
    //    including across the 2-symbol unrolled fast path!
    let sample = b"www.example.com/api/v2/items?sort=asc";
    let enc = dyn_huffman_encode(sample);
    let mut out = b"PREFIX:".to_vec();
    dyn_huffman_decode_into(&enc, &mut out, sample.len()).unwrap();
    assert_eq!(&out[..7], b"PREFIX:");
    assert_eq!(&out[7..], sample);

    for tight in [0usize, 1, 2, 3, sample.len() - 1] {
        let mut out = b"PRE".to_vec();
        assert_eq!(
            dyn_huffman_decode_into(&enc, &mut out, tight),
            Err(HpackError::LimitExceeded),
            "limit {tight} must reject"
        );
    }
}
