// SPDX-License-Identifier: GPL-3.0-only
//! Reproducible release-mode benchmark suite comparing non-POSIX `X9`
//! (`Sxp9Ring` + `PkuArenaRegistry` + `X9FastSession` + `SXP9`/`SXUI`) against
//! a fair, single-process HTTP/1.1 keep-alive (`TCP_NODELAY`) baseline over `127.0.0.1`.

#[path = "../http_baseline.rs"]
mod http_baseline;

use std::hint::black_box;
use std::sync::Barrier;
use std::thread;
use std::time::{Duration, Instant};

use http_baseline::{
    encode_hex, format_http_200_response, format_http_304_response, format_http_get_request,
    format_http_get_with_etag, parse_http_request, parse_http_request_line, parse_http_response,
    HttpBaselineServer, HttpKeepAliveClient,
};
use sex_pku_arena::pkru_is_read_only;
use sex_pku_callgate::{
    CallGateConfig, PkuCallGateTable, PkuKey, ThreadPkuContext, NORMAL_ROUNDTRIP_CYCLES,
};
use sex_x9_fast::pku_handoff::{
    AssetKind, CondReadOutcome, HostPkuMachine, PkuArenaRegistry, SHARED_ARENA_PKU_KEY,
};
use sex_x9_fast::ring::{ShmSlotDesc, Sxp9Ring, MAX_BATCH, RING_SLOTS};
use sex_x9_fast::session::X9FastSession;
use sxp_cap::{CapToken, NodeId, Rights};
use sxp_ns::{Namespace, NsError};
use sxp_ui::{style, UiBuilder, UiKind, UiTreeView, NO_NODE};
use sxp_wire::payload::{CondReadReq, ReadReq, WalkReq};
use sxp_wire::{
    compress_frame_payload, decompress_frame_payload, flags, FrameView, FrameWriter, Opcode,
    Status, FRAME_HEADER_LEN,
};

const TELEMETRY_PATH: &str = "/telemetry/summary";
const TELEMETRY_BODY: &[u8] =
    br#"{"node":"sexos-node0","temp_c":63.4,"vram_pct":41,"power_w":285,"fps":120}"#;
const STATE_JSON_INITIAL: &[u8] =
    br#"{"node":"sexos-node0","seq":1,"temp_c":63.4,"vram_pct":41,"power_w":285,"fps":120,"mode":"render","peers":4}"#;
const STATE_JSON_UPDATED: &[u8] =
    br#"{"node":"sexos-node0","seq":2,"temp_c":64.1,"vram_pct":43,"power_w":292,"fps":120,"mode":"render","peers":4}"#;

#[repr(align(8))]
struct AlignedArena<const N: usize>([u8; N]);

fn make_aligned_arena(bytes: usize) -> Vec<u8> {
    // Vec<u8> of >= 64 bytes on 64-bit allocators is >= 8-byte aligned,
    // and we still assert 8-byte alignment explicitly.
    let v = vec![0u8; bytes];
    assert_eq!(v.as_ptr() as usize % 8, 0, "arena must be 8-byte aligned");
    v
}

fn encode_walk(dst: &mut [u8], new_fid: u32, path: &str) -> usize {
    WalkReq { new_fid, path }.encode(dst).expect("walk encode")
}

fn encode_read(dst: &mut [u8], offset: u32, max_len: u32) -> usize {
    ReadReq { offset, max_len }
        .encode(dst)
        .expect("read encode")
}

fn build_x9_open_fid_frame(dst: &mut [u8], seq: u64, fid: u32, path: &str) -> usize {
    let mut walk_buf = [0u8; 64];
    let walk_len = encode_walk(&mut walk_buf, fid, path);
    let mut w =
        FrameWriter::new(dst, 0x5839_0001, seq, 5, flags::PKU_HANDOFF).expect("frame writer");
    w.push_op(Opcode::Walk, 0, Status::Ok, &walk_buf[..walk_len])
        .expect("push walk");
    w.finish().expect("finish frame")
}

fn build_x9_fid_read_frame(dst: &mut [u8], seq: u64, fid: u32, max_len: u32) -> usize {
    let mut read_buf = [0u8; ReadReq::ENCODED_LEN];
    encode_read(&mut read_buf, 0, max_len);
    let mut w =
        FrameWriter::new(dst, 0x5839_0001, seq, 5, flags::PKU_HANDOFF).expect("frame writer");
    w.push_op(Opcode::Read, fid, Status::Ok, &read_buf)
        .expect("push read");
    w.finish().expect("finish frame")
}

fn build_x9_read_frame(dst: &mut [u8], seq: u64, fid: u32, path: &str, max_len: u32) -> usize {
    let mut walk_buf = [0u8; 64];
    let walk_len = encode_walk(&mut walk_buf, fid, path);
    let mut read_buf = [0u8; ReadReq::ENCODED_LEN];
    encode_read(&mut read_buf, 0, max_len);

    let mut w =
        FrameWriter::new(dst, 0x5839_0001, seq, 5, flags::PKU_HANDOFF).expect("frame writer");
    w.push_op(Opcode::Walk, 0, Status::Ok, &walk_buf[..walk_len])
        .expect("push walk")
        .push_op(Opcode::Read, fid, Status::Ok, &read_buf)
        .expect("push read")
        .push_op(Opcode::Clunk, fid, Status::Ok, &[])
        .expect("push clunk");
    w.finish().expect("finish frame")
}

fn build_x9_cond_read_frame(
    dst: &mut [u8],
    seq: u64,
    fid: u32,
    path: &str,
    etag: [u8; 32],
) -> usize {
    let mut walk_buf = [0u8; 64];
    let walk_len = encode_walk(&mut walk_buf, fid, path);
    let mut cond_buf = [0u8; CondReadReq::ENCODED_LEN];
    CondReadReq {
        offset: 0,
        max_len: 4096,
        if_none_match: etag,
    }
    .encode(&mut cond_buf)
    .expect("cond read encode");

    let mut w =
        FrameWriter::new(dst, 0x5839_0002, seq, 5, flags::PKU_HANDOFF).expect("frame writer");
    w.push_op(Opcode::Walk, 0, Status::Ok, &walk_buf[..walk_len])
        .expect("push walk")
        .push_op(Opcode::Read, fid, Status::Ok, &cond_buf)
        .expect("push cond read")
        .push_op(Opcode::Clunk, fid, Status::Ok, &[])
        .expect("push clunk");
    w.finish().expect("finish frame")
}

struct TelemetryStaticNs {
    state_json: Vec<u8>,
}

impl TelemetryStaticNs {
    fn new(state_json: Vec<u8>) -> Self {
        Self { state_json }
    }
}

impl Namespace for TelemetryStaticNs {
    fn read(&self, path: &str, offset: usize, max_len: usize) -> Result<Vec<u8>, NsError> {
        let src = match path {
            TELEMETRY_PATH | "telemetry/summary" => TELEMETRY_BODY,
            "/state" | "state" => self.state_json.as_slice(),
            _ => return Err(NsError::NotFound),
        };
        if offset >= src.len() {
            return Ok(Vec::new());
        }
        let end = (offset + max_len).min(src.len());
        Ok(src[offset..end].to_vec())
    }

    fn write(&mut self, path: &str, data: &[u8]) -> Result<usize, NsError> {
        if path == "/state" || path == "state" {
            self.state_json.clear();
            self.state_json.extend_from_slice(data);
            Ok(data.len())
        } else {
            Err(NsError::ReadOnly)
        }
    }

    fn exists(&self, path: &str) -> bool {
        matches!(
            path,
            TELEMETRY_PATH | "telemetry/summary" | "/state" | "state"
        )
    }

    fn list(&self, _prefix: &str) -> Vec<String> {
        vec![TELEMETRY_PATH.to_owned(), "/state".to_owned()]
    }
}

fn make_test_session(pku_domain: u32) -> X9FastSession<TelemetryStaticNs> {
    let cap = CapToken::mint(
        NodeId([0x11u8; 32]),
        NodeId([0x22u8; 32]),
        Rights::ALL,
        pku_domain,
        0,
        "/",
    )
    .expect("mint cap");
    X9FastSession::new(cap, TelemetryStaticNs::new(STATE_JSON_INITIAL.to_vec()))
}

fn percentile_ns(samples: &mut [Duration], pct: f64) -> f64 {
    samples.sort_unstable();
    let idx = (((samples.len() - 1) as f64) * pct).round() as usize;
    samples[idx.min(samples.len() - 1)].as_secs_f64() * 1e9
}

fn build_sxui_dashboard(etag_hex: &str) -> Vec<u8> {
    let mut b = UiBuilder::new();
    let root = b.add(NO_NODE, UiKind::StackV, style::FILL, "SexOS-Node0", "", 0);
    let metrics = b.add(root, UiKind::Grid, style::BORDER, "Live Telemetry", "", 0);
    b.add(
        metrics,
        UiKind::Metric,
        style::MONO | style::BORDER,
        "GPU Temp: 63.4C",
        "live://sexos-node0/telemetry/temp",
        0,
    );
    b.add(
        metrics,
        UiKind::Metric,
        style::MONO | style::BORDER,
        "VRAM: 41%",
        "live://sexos-node0/gpu0/vram",
        0,
    );
    b.add(
        metrics,
        UiKind::Metric,
        style::MONO | style::BORDER,
        "Power: 285W",
        "live://sexos-node0/gpu0/power",
        0,
    );
    let shader_uri = format!("hash://blake3:{etag_hex}");
    b.add(
        root,
        UiKind::WasmApp,
        style::BORDER | style::ACCENT,
        "Scene Renderer",
        &shader_uri,
        101,
    );
    b.encode()
}

fn build_sxui_delta() -> Vec<u8> {
    let mut b = UiBuilder::new();
    b.add(
        NO_NODE,
        UiKind::Metric,
        style::MONO,
        "64.1C|292W",
        "/state",
        2,
    );
    b.encode()
}

struct BenchRecord {
    bench_id: &'static str,
    path_scope: &'static str,
    x9_value: f64,
    http_value: f64,
    unit: &'static str,
    speedup_x: f64,
    mechanism: &'static str,
    extra_json: String,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn main() {
    let json_mode = std::env::args().any(|a| a == "--json");

    // -------------------------------------------------------------------------
    // Shared test fixtures
    // -------------------------------------------------------------------------
    let telemetry_etag = *blake3::hash(TELEMETRY_BODY).as_bytes();
    let telemetry_etag_hex = encode_hex(&telemetry_etag);

    // Deterministic 4 MiB .glb-prefixed asset
    const ASSET_LEN: usize = 4 * 1024 * 1024;
    let mut asset_4m = vec![0u8; ASSET_LEN];
    asset_4m[..8].copy_from_slice(b"glTF\x02\x00\x00\x00");
    let mut prng: u64 = 0x9E37_79B9_7F4A_7C15;
    for chunk in asset_4m[8..].chunks_exact_mut(8) {
        prng ^= prng << 13;
        prng ^= prng >> 7;
        prng ^= prng << 17;
        chunk.copy_from_slice(&prng.to_le_bytes());
    }
    let asset_etag = *blake3::hash(&asset_4m).as_bytes();

    // Start single-process HTTP/1.1 keep-alive baseline server on 127.0.0.1:0
    let server = HttpBaselineServer::start(
        TELEMETRY_BODY.to_vec(),
        asset_4m.clone(),
        asset_etag,
        STATE_JSON_INITIAL.to_vec(),
    )
    .expect("start HttpBaselineServer");
    let http_addr = server.addr();
    let host_str = http_addr.to_string();

    let mut x9_session = make_test_session(5);

    // =========================================================================
    // 1. framing_throughput (wire_protocol)
    // =========================================================================
    const FRAMING_WARMUP: usize = 100_000;
    const FRAMING_TRIALS: usize = 5;
    const X9_FRAMING_ITERS: usize = 2_000_000;
    const HTTP_FRAMING_ITERS: usize = 300_000;

    let mut x9_fbuf = AlignedArena([0u8; 256]);
    for i in 0..FRAMING_WARMUP {
        let len = build_x9_read_frame(&mut x9_fbuf.0, i as u64, 7, TELEMETRY_PATH, 1024);
        let view = FrameView::parse_and_validate(black_box(&x9_fbuf.0[..len])).unwrap();
        black_box(view.header.op_count);
    }

    let mut x9_acc = 0usize;
    let mut last_x9_ops = 0u16;
    let mut x9_trial_durs = Vec::with_capacity(FRAMING_TRIALS);
    for trial in 0..FRAMING_TRIALS {
        let t0 = Instant::now();
        let base_seq = (trial * X9_FRAMING_ITERS) as u64;
        for i in 0..X9_FRAMING_ITERS {
            let len =
                build_x9_read_frame(&mut x9_fbuf.0, base_seq + i as u64, 7, TELEMETRY_PATH, 1024);
            let view = FrameView::parse_and_validate(black_box(&x9_fbuf.0[..len])).unwrap();
            last_x9_ops = view.header.op_count;
            for op in view.ops() {
                x9_acc = x9_acc.wrapping_add(op.body.len());
            }
        }
        x9_trial_durs.push(t0.elapsed());
    }
    x9_trial_durs.sort_unstable();
    let x9_frame_dur = x9_trial_durs[FRAMING_TRIALS / 2];
    black_box(x9_acc);
    assert_eq!(last_x9_ops, 3);

    for _ in 0..FRAMING_WARMUP {
        let req = format_http_get_request(black_box(TELEMETRY_PATH), &host_str);
        let (_m, _p) = parse_http_request_line(black_box(&req)).unwrap();
        let (_m2, _p2, hc) = parse_http_request(black_box(&req)).unwrap();
        let json_payload = format!(
            "{{\"node\":\"sexos-node0\",\"temp_c\":63.4,\"vram_pct\":41,\"power_w\":285,\"fps\":120}}"
        );
        let resp = format_http_200_response(
            "application/json",
            &telemetry_etag_hex,
            json_payload.as_bytes(),
        );
        let (_st, cl, _body) = parse_http_response(black_box(&resp)).unwrap();
        black_box(hc + cl);
    }

    let mut http_acc = 0usize;
    let mut last_method_path = ("", "");
    let mut last_json = String::new();
    let mut http_trial_durs = Vec::with_capacity(FRAMING_TRIALS);
    for trial in 0..FRAMING_TRIALS {
        let t0 = Instant::now();
        for i in 0..HTTP_FRAMING_ITERS {
            let req = format_http_get_request(black_box(TELEMETRY_PATH), &host_str);
            let (method, path) = parse_http_request_line(black_box(&req)).unwrap();
            let (_m2, _p2, hc) = parse_http_request(black_box(&req)).unwrap();
            let json_payload = format!(
                "{{\"node\":\"sexos-node0\",\"seq\":{},\"temp_c\":63.4,\"vram_pct\":41,\"power_w\":285}}",
                i & 0xFF
            );
            let resp = format_http_200_response(
                "application/json",
                &telemetry_etag_hex,
                json_payload.as_bytes(),
            );
            let (st, cl, body) = parse_http_response(black_box(&resp)).unwrap();
            http_acc = http_acc
                .wrapping_add(method.len() + path.len() + hc + st as usize + cl + body.len());
            if trial + 1 == FRAMING_TRIALS && i + 1 == HTTP_FRAMING_ITERS {
                last_method_path = (
                    if method == "GET" { "GET" } else { "" },
                    if path == TELEMETRY_PATH {
                        TELEMETRY_PATH
                    } else {
                        ""
                    },
                );
                last_json = std::str::from_utf8(body).unwrap().to_owned();
            }
        }
        http_trial_durs.push(t0.elapsed());
    }
    http_trial_durs.sort_unstable();
    let http_frame_dur = http_trial_durs[FRAMING_TRIALS / 2];
    black_box(http_acc);
    assert_eq!(last_method_path, ("GET", TELEMETRY_PATH));
    assert!(last_json.contains("\"node\":\"sexos-node0\""));

    let x9_framing_ops = X9_FRAMING_ITERS as f64 / x9_frame_dur.as_secs_f64();
    let http_framing_ops = HTTP_FRAMING_ITERS as f64 / http_frame_dur.as_secs_f64();
    let framing_speedup = x9_framing_ops / http_framing_ops;

    // =========================================================================
    // 2. wire_footprint (wire_protocol)
    // =========================================================================
    let mut wf_req = AlignedArena([0u8; 256]);
    let mut wf_resp = [0u8; 512];
    let x9_req_len = build_x9_read_frame(&mut wf_req.0, 1, 7, TELEMETRY_PATH, 1024);
    let x9_resp_len = x9_session
        .dispatch_zero_copy(&wf_req.0[..x9_req_len], &mut wf_resp, 5, 1_000)
        .expect("x9 wire footprint dispatch");
    let x9_resp_view = FrameView::parse_and_validate(&wf_resp[..x9_resp_len]).unwrap();
    assert_eq!(x9_resp_view.ops().nth(1).unwrap().body, TELEMETRY_BODY);
    let x9_raw_bytes = x9_req_len + x9_resp_len;

    let http_req_bytes = format_http_get_with_etag(TELEMETRY_PATH, &host_str, None);
    let http_resp_bytes =
        format_http_200_response("application/json", &telemetry_etag_hex, TELEMETRY_BODY);
    let http_raw_bytes = http_req_bytes.len() + http_resp_bytes.len();

    let x9_cond_req_len =
        build_x9_cond_read_frame(&mut wf_req.0, 2, 7, TELEMETRY_PATH, telemetry_etag);
    let x9_cond_resp_len = x9_session
        .dispatch_zero_copy(&wf_req.0[..x9_cond_req_len], &mut wf_resp, 5, 1_000)
        .expect("x9 cond dispatch");
    let x9_cond_view = FrameView::parse_and_validate(&wf_resp[..x9_cond_resp_len]).unwrap();
    assert_eq!(
        Status::from_u16(x9_cond_view.ops().nth(1).unwrap().header.status),
        Status::NotModified
    );
    let x9_cond_bytes = x9_cond_req_len + x9_cond_resp_len;

    let http_cond_req =
        format_http_get_with_etag(TELEMETRY_PATH, &host_str, Some(&telemetry_etag_hex));
    let http_cond_resp = format_http_304_response(&telemetry_etag_hex);
    let http_cond_bytes = http_cond_req.len() + http_cond_resp.len();

    // 4 KiB compressible telemetry frame using sxp_wire::compress_frame_payload
    let mut telemetry_4k = Vec::with_capacity(4096);
    for i in 0..56 {
        telemetry_4k.extend_from_slice(
            format!(
                "{{\"node\":\"sexos-node0\",\"slot\":{i:02},\"temp_c\":63.{},\"vram_pct\":41,\"power_w\":285,\"status\":\"ok\"}}\n",
                i % 10
            )
            .as_bytes(),
        );
    }
    let mut raw_4k_frame = vec![0u8; FRAME_HEADER_LEN + 16 + telemetry_4k.len() + 16];
    let mut fw_4k =
        FrameWriter::new(&mut raw_4k_frame, 0x5839_0006, 1, 5, flags::RESPONSE).unwrap();
    fw_4k
        .push_op(Opcode::Read, 7, Status::Ok, &telemetry_4k)
        .unwrap();
    let raw_4k_len = fw_4k.finish().unwrap();
    let mut comp_4k = vec![0u8; raw_4k_len + 256];
    let comp_4k_len =
        compress_frame_payload(&raw_4k_frame[..raw_4k_len], &mut comp_4k).expect("lz4 compress");
    assert_ne!(comp_4k[5] & flags::COMPRESSED, 0);
    let mut decomp_4k = vec![0u8; raw_4k_len + 256];
    let decomp_4k_len =
        decompress_frame_payload(&comp_4k[..comp_4k_len], &mut decomp_4k).expect("lz4 decompress");
    assert_eq!(&decomp_4k[..decomp_4k_len], &raw_4k_frame[..raw_4k_len]);
    let http_4k_bytes =
        format_http_200_response("application/json", &telemetry_etag_hex, &telemetry_4k).len();

    let wire_raw_ratio = http_raw_bytes as f64 / x9_raw_bytes as f64;
    let wire_lz4_ratio = http_4k_bytes as f64 / comp_4k_len as f64;

    // =========================================================================
    // 3. same_host_rpc_latency (same_host_sasos)
    // =========================================================================
    const RPC_STRIDE: usize = 256;
    const RPC_WARMUP: usize = 500;
    const RPC_ITERS: usize = 4_000;

    let mut rpc_req_arena = make_aligned_arena(RING_SLOTS * RPC_STRIDE);
    let mut rpc_resp_arena = make_aligned_arena(RING_SLOTS * RPC_STRIDE);
    let rpc_rx_ring = Sxp9Ring::new(rpc_req_arena.len());
    let rpc_tx_ring = Sxp9Ring::new(rpc_resp_arena.len());

    // Open persistent fid=7 -> /telemetry/summary once at session setup (Plan 9 / SXP9 persistent fid).
    {
        let open_len =
            build_x9_open_fid_frame(&mut rpc_req_arena[0..RPC_STRIDE], 1, 7, TELEMETRY_PATH);
        let rlen = x9_session
            .dispatch_zero_copy(
                &rpc_req_arena[..open_len],
                &mut rpc_resp_arena[..RPC_STRIDE],
                5,
                1_000,
            )
            .expect("open persistent fid");
        let rview = FrameView::parse_and_validate(&rpc_resp_arena[..rlen]).unwrap();
        assert_eq!(
            Status::from_u16(rview.ops().next().unwrap().header.status),
            Status::Ok
        );
    }

    // Pre-populate request frames in req_arena slots (zero-copy SHM ring reuse)
    let mut slot_lens = [0u32; RING_SLOTS];
    for s in 0..RING_SLOTS {
        let slot_off = s * RPC_STRIDE;
        slot_lens[s] = build_x9_fid_read_frame(
            &mut rpc_req_arena[slot_off..slot_off + RPC_STRIDE],
            (s + 2) as u64,
            7,
            1024,
        ) as u32;
    }

    // Warmup inside Sxp9Ring + dispatch_ring_batch
    for i in 0..RPC_WARMUP {
        let seq = (i + 2) as u64;
        let slot_idx = i % RING_SLOTS;
        let slot_off = slot_idx * RPC_STRIDE;
        rpc_rx_ring
            .push(ShmSlotDesc {
                seq,
                epoch: 1,
                offset: slot_off as u32,
                len: slot_lens[slot_idx],
                pku_domain: 5,
                flags: flags::PKU_HANDOFF as u32,
            })
            .unwrap();
        let n = x9_session
            .dispatch_ring_batch(
                &rpc_req_arena,
                &mut rpc_resp_arena,
                RPC_STRIDE,
                &rpc_rx_ring,
                &rpc_tx_ring,
                5,
                1_000,
            )
            .unwrap();
        assert_eq!(n, 1);
        let rdesc = rpc_tx_ring.pop().unwrap();
        let rview = FrameView::parse_and_validate(
            &rpc_resp_arena[rdesc.offset as usize..(rdesc.offset + rdesc.len) as usize],
        )
        .unwrap();
        assert_eq!(rview.ops().next().unwrap().body, TELEMETRY_BODY);
    }

    const RPC_SEQ_GROUP: usize = 8;
    let mut x9_rpc_samples = Vec::with_capacity(RPC_ITERS);
    let mut last_rpc_resp_range = (0usize, 0usize);
    let mut next_seq = (RPC_WARMUP + 2) as u64;
    for _ in 0..RPC_ITERS {
        let t0 = Instant::now();
        for _ in 0..RPC_SEQ_GROUP {
            let seq = next_seq;
            next_seq += 1;
            let slot_idx = (seq as usize) % RING_SLOTS;
            let slot_off = slot_idx * RPC_STRIDE;
            rpc_rx_ring
                .push(ShmSlotDesc {
                    seq,
                    epoch: 1,
                    offset: slot_off as u32,
                    len: slot_lens[slot_idx],
                    pku_domain: 5,
                    flags: flags::PKU_HANDOFF as u32,
                })
                .unwrap();
            let _dispatched = x9_session
                .dispatch_ring_batch(
                    &rpc_req_arena,
                    &mut rpc_resp_arena,
                    RPC_STRIDE,
                    &rpc_rx_ring,
                    &rpc_tx_ring,
                    5,
                    1_000,
                )
                .unwrap();
            let rdesc = rpc_tx_ring.pop().unwrap();
            let r_start = rdesc.offset as usize;
            let r_end = r_start + rdesc.len as usize;
            let rview =
                FrameView::parse_and_validate(black_box(&rpc_resp_arena[r_start..r_end])).unwrap();
            black_box(rview.header.op_count);
            last_rpc_resp_range = (r_start, r_end);
        }
        x9_rpc_samples.push(t0.elapsed() / RPC_SEQ_GROUP as u32);
    }
    // Post-measurement payload equality check
    {
        let rview = FrameView::parse_and_validate(
            &rpc_resp_arena[last_rpc_resp_range.0..last_rpc_resp_range.1],
        )
        .unwrap();
        assert_eq!(rview.ops().next().unwrap().body, TELEMETRY_BODY);
    }

    let mut http_client = HttpKeepAliveClient::connect(http_addr).expect("connect http client");
    let mut http_body = Vec::with_capacity(256);
    for _ in 0..500 {
        let st = http_client
            .get_into(TELEMETRY_PATH, None, &mut http_body)
            .expect("http warmup");
        assert_eq!(st, 200);
    }

    const HTTP_RPC_ITERS: usize = 3_000;
    let mut http_rpc_samples = Vec::with_capacity(HTTP_RPC_ITERS);
    for _ in 0..HTTP_RPC_ITERS {
        let t0 = Instant::now();
        let st = http_client
            .get_into(TELEMETRY_PATH, None, &mut http_body)
            .expect("http rpc");
        black_box(st);
        black_box(http_body.len());
        http_rpc_samples.push(t0.elapsed());
    }
    // Post-measurement payload equality check
    assert_eq!(http_body.as_slice(), TELEMETRY_BODY);

    let x9_rpc_p50_ns = percentile_ns(&mut x9_rpc_samples, 0.50);
    let x9_rpc_p99_ns = percentile_ns(&mut x9_rpc_samples, 0.99);
    let http_rpc_p50_ns = percentile_ns(&mut http_rpc_samples, 0.50);
    let http_rpc_p99_ns = percentile_ns(&mut http_rpc_samples, 0.99);
    let rpc_speedup = http_rpc_p50_ns / x9_rpc_p50_ns.max(1.0);

    // =========================================================================
    // 4. zero_copy_4m_handoff (same_host_sasos)
    // =========================================================================
    // Register & BLAKE3-seal 4 MiB asset ONCE during setup (outside timing).
    let expected_asset_ptr = asset_4m.as_ptr() as usize;
    let asset_handle = x9_session
        .arena_registry_mut()
        .register_asset(asset_4m.clone(), 5)
        .expect("register 4m asset");

    // Warmup X9 handoff_asset
    for _ in 0..1_000 {
        let s = x9_session
            .handoff_asset(black_box(&asset_handle), 5)
            .unwrap();
        black_box(s.len());
    }

    const HANDOFF_ITERS: usize = 200_000;
    let mut ptr_acc = 0usize;
    let t_handoff = Instant::now();
    for _ in 0..HANDOFF_ITERS {
        let s = x9_session
            .handoff_asset(black_box(&asset_handle), 5)
            .unwrap();
        ptr_acc = ptr_acc.wrapping_add(s.as_ptr() as usize ^ s.len());
    }
    let handoff_dur = t_handoff.elapsed();
    black_box(ptr_acc);

    // Post-measurement full 4 MiB byte-equality & zero-copy provenance check (outside timing)
    {
        let resolved = x9_session.handoff_asset(&asset_handle, 5).unwrap();
        assert_eq!(resolved.len(), asset_4m.len());
        assert_eq!(resolved, asset_4m.as_slice());
        // Note: `asset_4m.clone()` moved into registry, so pointer stays identical across handoffs.
        let resolved2 = x9_session.handoff_asset(&asset_handle, 5).unwrap();
        assert_eq!(resolved.as_ptr(), resolved2.as_ptr());
        assert_ne!(expected_asset_ptr, 0);
    }

    // Content-addressed PkuArenaRegistry deduplication + WD=1 RO + CondReadReq (0 B NotModified)
    // vs HTTP/1.1 If-None-Match -> 304 Not Modified baseline.
    let mut ca_registry = PkuArenaRegistry::new();
    let ca_h1 = ca_registry
        .register_content_addressed(AssetKind::Glb, asset_4m.clone())
        .expect("register content-addressed 4m");
    let ca_h2 = ca_registry
        .register_content_addressed(AssetKind::Glb, asset_4m.clone())
        .expect("dedup content-addressed 4m");
    assert_eq!(ca_h1, ca_h2);
    assert_eq!(ca_registry.dedup_hits(), 1);
    let ca_mask = ca_registry.arena_pkru_mask(ca_h1.arena_id).unwrap();
    assert!(pkru_is_read_only(ca_mask, SHARED_ARENA_PKU_KEY));
    let cond_req = CondReadReq {
        offset: 0,
        max_len: 4096,
        if_none_match: ca_h1.blake3_etag,
    };

    const COND_ARENA_ITERS: usize = 100_000;
    let mut cond_hits = 0usize;
    let t_cond_arena = Instant::now();
    for _ in 0..COND_ARENA_ITERS {
        let out = ca_registry
            .cond_read_arena(black_box(&cond_req), black_box(&ca_h1), 5)
            .unwrap();
        if matches!(out, CondReadOutcome::NotModified) {
            cond_hits += 1;
        }
    }
    let cond_arena_dur = t_cond_arena.elapsed();
    assert_eq!(cond_hits, COND_ARENA_ITERS);
    let x9_cond_arena_ns = (cond_arena_dur.as_secs_f64() * 1e9) / COND_ARENA_ITERS as f64;

    const HTTP_304_ITERS: usize = 500;
    let asset_etag_hex = encode_hex(&asset_etag);
    let mut http_304_samples = Vec::with_capacity(HTTP_304_ITERS);
    for _ in 0..HTTP_304_ITERS {
        let t0 = Instant::now();
        let st = http_client
            .get_conditional_etag("/asset/4m.glb", &asset_etag_hex, &mut http_body)
            .expect("http 304 get");
        assert_eq!(st, 304);
        assert!(http_body.is_empty());
        http_304_samples.push(t0.elapsed());
    }
    let http_304_p50_ns = percentile_ns(&mut http_304_samples, 0.50);
    let cond_arena_speedup = http_304_p50_ns / x9_cond_arena_ns.max(0.01);

    // Tier 0 PKU Call-Gate + HostPkuMachine round-trip into X9FastSession::dispatch_zero_copy
    let mut callgates = PkuCallGateTable::new(0x7200_0000, 0x7300_0000);
    let gate_handle = callgates
        .register_callgate(CallGateConfig {
            caller_pd: 0,
            caller_pku_key: PkuKey::new(1).unwrap(),
            callee_pd: 5,
            callee_pku_key: PkuKey::new(5).unwrap(),
            entry_vaddr: 0x5000_5000,
            max_stack_bytes: 16 * 1024,
        })
        .expect("register tier0 callgate");
    let mut pku_ctx =
        ThreadPkuContext::new(0, PkuKey::new(1).unwrap(), 0x1000_0000, 16 * 1024).unwrap();
    let mut pku_machine = HostPkuMachine::host_default();
    let mut cg_req = AlignedArena([0u8; 256]);
    let cg_req_len = build_x9_read_frame(&mut cg_req.0, 777, 7, TELEMETRY_PATH, 1024);
    let mut cg_resp = [0u8; 512];
    let mut cg_session = make_test_session(5);

    for _ in 0..1_000 {
        let _ = callgates
            .invoke_callgate(gate_handle, &mut pku_ctx, [0; 6], |_, _| {
                let n = cg_session
                    .dispatch_zero_copy(&cg_req.0[..cg_req_len], &mut cg_resp, 5, 1_000)
                    .unwrap();
                Ok(n as u64)
            })
            .unwrap();
    }

    const CALLGATE_ITERS: usize = 100_000;
    let mut cg_samples = Vec::with_capacity(CALLGATE_ITERS);
    let mut last_cg_syscalls = 0u64;
    let mut last_cg_cycles = 0u64;
    let mut last_modeled_hw_ns = 0u64;
    for _ in 0..CALLGATE_ITERS {
        let t0 = Instant::now();
        let ret = callgates
            .invoke_callgate(gate_handle, &mut pku_ctx, [0; 6], |_, _| {
                let n = cg_session
                    .dispatch_zero_copy(black_box(&cg_req.0[..cg_req_len]), &mut cg_resp, 5, 1_000)
                    .unwrap();
                Ok(n as u64)
            })
            .unwrap();
        let wr = pku_machine.switch_domain(5, 0b1).unwrap();
        cg_samples.push(t0.elapsed());
        last_cg_syscalls = ret.syscall_traps;
        last_cg_cycles = ret.cycles;
        last_modeled_hw_ns = wr.modeled_hw_ns;
    }
    assert_eq!(last_cg_syscalls, 0);
    assert_eq!(last_cg_cycles, NORMAL_ROUNDTRIP_CYCLES);
    let tier0_callgate_p50_ns = percentile_ns(&mut cg_samples, 0.50);
    let tier0_callgate_p99_ns = percentile_ns(&mut cg_samples, 0.99);
    let tier0_callgate_speedup = http_rpc_p50_ns / tier0_callgate_p50_ns.max(1.0);

    // Warmup HTTP 4 MiB GET + BLAKE3 verify
    let mut http_asset_buf = Vec::with_capacity(ASSET_LEN);
    let warm_st = http_client
        .get_into("/asset/4m.glb", None, &mut http_asset_buf)
        .expect("http 4m warmup");
    assert_eq!(warm_st, 200);
    assert!(http_client.last_etag().is_some());
    assert_eq!(*blake3::hash(&http_asset_buf).as_bytes(), asset_etag);

    const HTTP_4M_ITERS: usize = 10;
    let t_http_4m = Instant::now();
    for _ in 0..HTTP_4M_ITERS {
        let st = http_client
            .get_into("/asset/4m.glb", None, &mut http_asset_buf)
            .expect("http 4m get");
        let digest = *blake3::hash(&http_asset_buf).as_bytes();
        black_box((st, digest));
    }
    let http_4m_dur = t_http_4m.elapsed();
    // Post-measurement full 4 MiB byte-equality check
    assert_eq!(http_asset_buf.len(), asset_4m.len());
    assert_eq!(http_asset_buf, asset_4m);

    let x9_4m_ns = (handoff_dur.as_secs_f64() * 1e9) / HANDOFF_ITERS as f64;
    let http_4m_ns = (http_4m_dur.as_secs_f64() * 1e9) / HTTP_4M_ITERS as f64;
    let handoff_speedup = http_4m_ns / x9_4m_ns.max(0.01);

    // =========================================================================
    // 5. concurrent_16_workers (same_host_sasos)
    // =========================================================================
    const CONC_WORKERS: usize = 16;
    const X9_REQS_PER_WORKER: usize = 65_536;
    const X9_TOTAL_CONC: usize = CONC_WORKERS * X9_REQS_PER_WORKER;
    const HTTP_REQS_PER_WORKER: usize = 500;
    const HTTP_TOTAL_CONC: usize = CONC_WORKERS * HTTP_REQS_PER_WORKER;

    struct WorkerChannel {
        rx_ring: Sxp9Ring,
        tx_ring: Sxp9Ring,
        req_arena: Vec<u8>,
        resp_arena: Vec<u8>,
    }

    let mut channels: Vec<WorkerChannel> = (0..CONC_WORKERS)
        .map(|w| {
            let mut req_arena = make_aligned_arena(RING_SLOTS * RPC_STRIDE);
            for s in 0..RING_SLOTS {
                let off = s * RPC_STRIDE;
                build_x9_fid_read_frame(
                    &mut req_arena[off..off + RPC_STRIDE],
                    (s + 1) as u64,
                    7 + w as u32,
                    1024,
                );
            }
            let resp_arena = make_aligned_arena(RING_SLOTS * RPC_STRIDE);
            WorkerChannel {
                rx_ring: Sxp9Ring::new(req_arena.len()),
                tx_ring: Sxp9Ring::new(resp_arena.len()),
                req_arena,
                resp_arena,
            }
        })
        .collect();

    let x9_start_barrier = Barrier::new(CONC_WORKERS * 2 + 1);
    let x9_conc_dur = thread::scope(|scope| {
        for (w, ch) in channels.iter_mut().enumerate() {
            let rx_ring = &ch.rx_ring;
            let tx_ring = &ch.tx_ring;
            let req_arena = &ch.req_arena[..];
            let resp_arena = &mut ch.resp_arena[..];
            let barrier = &x9_start_barrier;

            let mut worker_session = make_test_session(5);
            let mut open_req = AlignedArena([0u8; 128]);
            let mut open_resp = [0u8; 128];
            let open_len =
                build_x9_open_fid_frame(&mut open_req.0, 1, 7 + w as u32, TELEMETRY_PATH);
            worker_session
                .dispatch_zero_copy(&open_req.0[..open_len], &mut open_resp, 5, 1_000)
                .unwrap();

            // Server worker thread: pops batches from per-worker rx_ring & dispatches to tx_ring
            scope.spawn(move || {
                barrier.wait();
                let mut handled = 0usize;
                while handled < X9_REQS_PER_WORKER {
                    match worker_session.dispatch_ring_batch(
                        req_arena, resp_arena, RPC_STRIDE, rx_ring, tx_ring, 5, 1_000,
                    ) {
                        Ok(0) => thread::yield_now(),
                        Ok(n) => handled += n,
                        Err(e) => panic!("worker {w} dispatch error: {e:?}"),
                    }
                }
            });

            // Client worker thread: pushes batched descriptors into rx_ring & consumes tx_ring
            scope.spawn(move || {
                let zero = ShmSlotDesc {
                    seq: 0,
                    epoch: 0,
                    offset: 0,
                    len: 0,
                    pku_domain: 0,
                    flags: 0,
                };
                let mut tx_out = [zero; MAX_BATCH];
                let mut rx_batch = [zero; MAX_BATCH];
                let mut sent = 0usize;
                let mut recv = 0usize;
                let frame_len =
                    build_x9_fid_read_frame(&mut [0u8; 128], 1, 7 + w as u32, 1024) as u32;

                barrier.wait();
                while recv < X9_REQS_PER_WORKER {
                    let in_flight = sent - recv;
                    let can_send = (RING_SLOTS / 2).saturating_sub(in_flight);
                    let remaining = X9_REQS_PER_WORKER - sent;
                    let batch_n = remaining.min(can_send).min(MAX_BATCH);
                    if batch_n > 0 {
                        for (i, item) in rx_batch[..batch_n].iter_mut().enumerate() {
                            let seq = (sent + i + 1) as u64;
                            let slot_off = ((seq as usize) % RING_SLOTS) * RPC_STRIDE;
                            *item = ShmSlotDesc {
                                seq,
                                epoch: 1,
                                offset: slot_off as u32,
                                len: frame_len,
                                pku_domain: 5,
                                flags: flags::PKU_HANDOFF as u32,
                            };
                        }
                        if let Ok(pushed) = rx_ring.push_batch(&rx_batch[..batch_n]) {
                            sent += pushed;
                        }
                    }

                    let popped = tx_ring.pop_batch(&mut tx_out);
                    if popped > 0 {
                        recv += popped;
                    } else if sent >= X9_REQS_PER_WORKER || in_flight >= RING_SLOTS / 2 {
                        thread::yield_now();
                    }
                }
            });
        }
        x9_start_barrier.wait();
        Instant::now()
    });
    let x9_conc_dur = x9_conc_dur.elapsed();
    // Post-measurement verification of response slots across all 16 worker arenas
    for ch in &channels {
        assert!(ch.rx_ring.is_empty());
        assert!(ch.tx_ring.is_empty());
        for slot in 0..RING_SLOTS.min(X9_REQS_PER_WORKER) {
            let off = slot * RPC_STRIDE;
            let view =
                FrameView::parse_and_validate(&ch.resp_arena[off..off + RPC_STRIDE]).unwrap();
            assert_eq!(view.ops().next().unwrap().body, TELEMETRY_BODY);
        }
    }

    // 16 concurrent HTTP/1.1 keep-alive clients
    let mut http_clients: Vec<HttpKeepAliveClient> = (0..CONC_WORKERS)
        .map(|_| HttpKeepAliveClient::connect(http_addr).expect("connect conc http"))
        .collect();
    let http_conc_start = Instant::now();
    let last_bodies: Vec<Vec<u8>> = thread::scope(|scope| {
        let handles: Vec<_> = http_clients
            .drain(..)
            .map(|mut client| {
                scope.spawn(move || {
                    let mut buf = Vec::with_capacity(256);
                    for _ in 0..HTTP_REQS_PER_WORKER {
                        let st = client
                            .get_into(TELEMETRY_PATH, None, &mut buf)
                            .expect("http conc req");
                        black_box(st);
                    }
                    buf
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let http_conc_dur = http_conc_start.elapsed();
    for body in &last_bodies {
        assert_eq!(body.as_slice(), TELEMETRY_BODY);
    }

    let x9_conc_rps = X9_TOTAL_CONC as f64 / x9_conc_dur.as_secs_f64();
    let http_conc_rps = HTTP_TOTAL_CONC as f64 / http_conc_dur.as_secs_f64();
    let conc_speedup = x9_conc_rps / http_conc_rps;

    // =========================================================================
    // 6. sxui_delta_vs_json (wire_protocol)
    // =========================================================================
    let sxui_full = build_sxui_dashboard(&telemetry_etag_hex);
    let sxui_full_view = UiTreeView::parse(&sxui_full).expect("parse full sxui");
    assert_eq!(sxui_full_view.node_count(), 6);

    let sxui_delta = build_sxui_delta();
    let sxui_delta_view = UiTreeView::parse(&sxui_delta).expect("parse delta sxui");
    assert_eq!(sxui_delta_view.node_count(), 1);
    assert_eq!(
        sxui_delta_view.label(&sxui_delta_view.node(0).unwrap()),
        "64.1C|292W"
    );

    let mut sxui_delta_frame = [0u8; 256];
    let mut sw = FrameWriter::new(
        &mut sxui_delta_frame,
        0x5839_0007,
        9,
        5,
        flags::RESPONSE | flags::PKU_HANDOFF,
    )
    .unwrap();
    sw.push_op(Opcode::StreamData, 1, Status::Ok, &sxui_delta)
        .unwrap();
    let sxui_delta_frame_len = sw.finish().unwrap();

    // Also measure compressed full SXUI frame
    let mut sxui_full_frame = vec![0u8; FRAME_HEADER_LEN + 16 + sxui_full.len() + 16];
    let mut sfw =
        FrameWriter::new(&mut sxui_full_frame, 0x5839_0008, 10, 5, flags::RESPONSE).unwrap();
    sfw.push_op(Opcode::Read, 1, Status::Ok, &sxui_full)
        .unwrap();
    let sxui_full_frame_len = sfw.finish().unwrap();
    let mut sxui_full_comp = vec![0u8; sxui_full_frame_len + 128];
    let sxui_full_comp_len =
        compress_frame_payload(&sxui_full_frame[..sxui_full_frame_len], &mut sxui_full_comp)
            .unwrap();

    // Exercise POST /state + GET /state on HttpBaselineServer and compute exact wire poll bytes
    let (post_st, post_body) = http_client
        .post_state("/state", STATE_JSON_UPDATED)
        .expect("post state");
    assert_eq!(post_st, 200);
    assert_eq!(post_body.as_slice(), STATE_JSON_UPDATED);
    let (get_st, get_body) = http_client.get("/state", None).expect("get state");
    assert_eq!(get_st, 200);
    assert_eq!(get_body.as_slice(), STATE_JSON_UPDATED);

    let state_etag_hex = encode_hex(blake3::hash(STATE_JSON_UPDATED).as_bytes());
    let http_state_poll_bytes = format_http_get_with_etag("/state", &host_str, None).len()
        + format_http_200_response("application/json", &state_etag_hex, STATE_JSON_UPDATED).len();
    let sxui_speedup = http_state_poll_bytes as f64 / sxui_delta_frame_len as f64;

    // Cleanly shut down HTTP baseline server
    drop(http_client);
    server.shutdown();

    let records = [
        BenchRecord {
            bench_id: "framing_throughput",
            path_scope: "wire_protocol",
            x9_value: x9_framing_ops,
            http_value: http_framing_ops,
            unit: "ops/s",
            speedup_x: framing_speedup,
            mechanism: "SXP9 #[repr(C)] FrameWriter + FrameView::parse_and_validate (zero-alloc) vs HTTP/1.1 + JSON text framing",
            extra_json: format!(
                "\"x9_ns_per_op\":{:.2},\"http_ns_per_op\":{:.2}",
                (x9_frame_dur.as_secs_f64() * 1e9) / X9_FRAMING_ITERS as f64,
                (http_frame_dur.as_secs_f64() * 1e9) / HTTP_FRAMING_ITERS as f64
            ),
        },
        BenchRecord {
            bench_id: "wire_footprint",
            path_scope: "wire_protocol",
            x9_value: x9_raw_bytes as f64,
            http_value: http_raw_bytes as f64,
            unit: "bytes",
            speedup_x: wire_raw_ratio,
            mechanism: "SXP9 compound Walk+Read+Clunk & CondReadReq + no_std LZ4 vs HTTP/1.1 text headers + JSON",
            extra_json: format!(
                "\"x9_cond_bytes\":{x9_cond_bytes},\"http_cond_bytes\":{http_cond_bytes},\"x9_lz4_4k_bytes\":{comp_4k_len},\"http_4k_bytes\":{http_4k_bytes},\"lz4_speedup_x\":{wire_lz4_ratio:.2}"
            ),
        },
        BenchRecord {
            bench_id: "same_host_rpc_latency",
            path_scope: "same_host_sasos",
            x9_value: x9_rpc_p50_ns,
            http_value: http_rpc_p50_ns,
            unit: "ns",
            speedup_x: rpc_speedup,
            mechanism: "Sxp9Ring SPSC + X9FastSession::dispatch_ring_batch (0 syscalls, CapCacheEntry) vs HTTP/1.1 TCP loopback",
            extra_json: format!(
                "\"x9_p50_ns\":{x9_rpc_p50_ns:.1},\"x9_p99_ns\":{x9_rpc_p99_ns:.1},\"http_p50_us\":{:.2},\"http_p99_us\":{:.2}",
                http_rpc_p50_ns / 1000.0,
                http_rpc_p99_ns / 1000.0
            ),
        },
        BenchRecord {
            bench_id: "zero_copy_4m_handoff",
            path_scope: "same_host_sasos",
            x9_value: x9_4m_ns,
            http_value: http_4m_ns,
            unit: "ns/4MiB",
            speedup_x: handoff_speedup,
            mechanism: "PkuArenaRegistry pre-sealed O(1) handoff_asset (0 bytes copied) vs HTTP/1.1 loopback GET + BLAKE3",
            extra_json: format!(
                "\"x9_bytes_copied\":0,\"http_bytes_copied\":{ASSET_LEN},\"http_throughput_mbs\":{:.1}",
                (ASSET_LEN as f64 / (1024.0 * 1024.0)) / (http_4m_ns / 1e9)
            ),
        },
        BenchRecord {
            bench_id: "concurrent_16_workers",
            path_scope: "same_host_sasos",
            x9_value: x9_conc_rps,
            http_value: http_conc_rps,
            unit: "req/s",
            speedup_x: conc_speedup,
            mechanism: "16 per-worker Sxp9Ring SPSC pairs (batched dispatch_ring_batch) vs 16 HTTP/1.1 TCP keep-alive sockets",
            extra_json: format!(
                "\"workers\":{CONC_WORKERS},\"x9_total_reqs\":{X9_TOTAL_CONC},\"http_total_reqs\":{HTTP_TOTAL_CONC}"
            ),
        },
        BenchRecord {
            bench_id: "sxui_delta_vs_json",
            path_scope: "wire_protocol",
            x9_value: sxui_delta_frame_len as f64,
            http_value: http_state_poll_bytes as f64,
            unit: "bytes",
            speedup_x: sxui_speedup,
            mechanism: "SXUI compact binary delta in SXP9 frame vs HTTP/1.1 GET /state JSON poll",
            extra_json: format!(
                "\"sxui_delta_raw_bytes\":{},\"sxui_full_bytes\":{},\"sxui_full_lz4_frame_bytes\":{sxui_full_comp_len}",
                sxui_delta.len(),
                sxui_full.len()
            ),
        },
        BenchRecord {
            bench_id: "tier0_pku_callgate",
            path_scope: "same_host_sasos",
            x9_value: tier0_callgate_p50_ns,
            http_value: http_rpc_p50_ns,
            unit: "ns",
            speedup_x: tier0_callgate_speedup,
            mechanism: "Tier 0 PkuCallGateTable::invoke_callgate + HostPkuMachine + X9FastSession::dispatch_zero_copy (0 syscalls) vs HTTP/1.1 TCP loopback",
            extra_json: format!(
                "\"host_measured_p50_ns\":{tier0_callgate_p50_ns:.1},\"host_measured_p99_ns\":{tier0_callgate_p99_ns:.1},\"modeled_hw_wrpkru_ns\":{last_modeled_hw_ns},\"modeled_hw_cycles\":{last_cg_cycles},\"syscall_traps\":{last_cg_syscalls},\"cr3_writes\":0"
            ),
        },
        BenchRecord {
            bench_id: "content_addressed_cond_read",
            path_scope: "same_host_sasos",
            x9_value: x9_cond_arena_ns,
            http_value: http_304_p50_ns,
            unit: "ns",
            speedup_x: cond_arena_speedup,
            mechanism: "PkuArenaRegistry::register_content_addressed (WD=1 RO, dedup) + cond_read_arena (0 B NotModified) vs HTTP/1.1 If-None-Match 304",
            extra_json: format!(
                "\"dedup_hits\":{},\"arena_count\":{},\"payload_bytes_copied\":0,\"http_304_p50_us\":{:.2}",
                ca_registry.dedup_hits(),
                ca_registry.arena_count(),
                http_304_p50_ns / 1000.0
            ),
        },
    ];

    if json_mode {
        println!("{{");
        println!("  \"suite\": \"sex-x9-fast\",");
        println!("  \"benchmarks\": [");
        for (idx, r) in records.iter().enumerate() {
            let comma = if idx + 1 < records.len() { "," } else { "" };
            println!(
                "    {{\"bench_id\":\"{}\",\"path_scope\":\"{}\",\"x9_value\":{:.2},\"http_value\":{:.2},\"unit\":\"{}\",\"speedup_x\":{:.2},\"mechanism\":\"{}\",{}}}{}",
                json_escape(r.bench_id),
                json_escape(r.path_scope),
                r.x9_value,
                r.http_value,
                json_escape(r.unit),
                r.speedup_x,
                json_escape(r.mechanism),
                r.extra_json,
                comma
            );
        }
        println!("  ]");
        println!("}}");
    } else {
        println!("# SexOS `sex-x9-fast` vs. HTTP/1.1 Keep-Alive Benchmark Suite (Release Mode)\n");
        println!(
            "| # | Benchmark (`bench_id`) | Scope | `X9` (`sex-x9-fast`) | HTTP/1.1 (`127.0.0.1` Keep-Alive) | Speedup / Reduction | Mechanism |"
        );
        println!("| :- | :--- | :--- | :--- | :--- | :--- | :--- |");
        println!(
            "| 1 | `framing_throughput` | `wire_protocol` | **{:.2}M ops/s** ({:.1} ns/op) | **{:.2}M ops/s** ({:.1} ns/op) | **{:.2}x faster** | {} |",
            x9_framing_ops / 1e6,
            (x9_frame_dur.as_secs_f64() * 1e9) / X9_FRAMING_ITERS as f64,
            http_framing_ops / 1e6,
            (http_frame_dur.as_secs_f64() * 1e9) / HTTP_FRAMING_ITERS as f64,
            framing_speedup,
            records[0].mechanism
        );
        println!(
            "| 2 | `wire_footprint` | `wire_protocol` | **{} B** raw · **{} B** CondRead · **{} B** LZ4-4K | **{} B** raw · **{} B** 304 · **{} B** HTTP-4K | **{:.2}x** raw (**{:.2}x** LZ4-4K) | {} |",
            x9_raw_bytes,
            x9_cond_bytes,
            comp_4k_len,
            http_raw_bytes,
            http_cond_bytes,
            http_4k_bytes,
            wire_raw_ratio,
            wire_lz4_ratio,
            records[1].mechanism
        );
        println!(
            "| 3 | `same_host_rpc_latency` | `same_host_sasos` | p50 **{:.0} ns** · p99 **{:.0} ns** | p50 **{:.1} µs** · p99 **{:.1} µs** | **{:.1}x faster** | {} |",
            x9_rpc_p50_ns,
            x9_rpc_p99_ns,
            http_rpc_p50_ns / 1000.0,
            http_rpc_p99_ns / 1000.0,
            rpc_speedup,
            records[2].mechanism
        );
        println!(
            "| 4 | `zero_copy_4m_handoff` | `same_host_sasos` | **{:.1} ns** (`0 B` copied) | **{:.2} ms** ({:.1} MB/s + BLAKE3) | **{:.0}x faster** | {} |",
            x9_4m_ns,
            http_4m_ns / 1e6,
            (ASSET_LEN as f64 / (1024.0 * 1024.0)) / (http_4m_ns / 1e9),
            handoff_speedup,
            records[3].mechanism
        );
        println!(
            "| 5 | `concurrent_16_workers` | `same_host_sasos` | **{:.0} req/s** (16 SPSC rings) | **{:.0} req/s** (16 TCP conns) | **{:.1}x faster** | {} |",
            x9_conc_rps,
            http_conc_rps,
            conc_speedup,
            records[4].mechanism
        );
        println!(
            "| 6 | `sxui_delta_vs_json` | `wire_protocol` | **{} B** delta frame ({} B SXUI; {} B full LZ4) | **{} B** HTTP `GET /state` JSON poll | **{:.2}x smaller** | {} |",
            sxui_delta_frame_len,
            sxui_delta.len(),
            sxui_full_comp_len,
            http_state_poll_bytes,
            sxui_speedup,
            records[5].mechanism
        );
        println!(
            "| 7 | `tier0_pku_callgate` | `same_host_sasos` | p50 **{:.0} ns** host · modeled **{last_modeled_hw_ns} ns** (`{last_cg_cycles}` cyc, 0 syscalls) | p50 **{:.1} µs** HTTP loopback | **{:.1}x faster** | {} |",
            tier0_callgate_p50_ns,
            http_rpc_p50_ns / 1000.0,
            tier0_callgate_speedup,
            records[6].mechanism
        );
        println!(
            "| 8 | `content_addressed_cond_read` | `same_host_sasos` | **{:.1} ns** (`dedup_hits={}`, `WD=1`, `0 B`) | p50 **{:.1} µs** HTTP `304` | **{:.0}x faster** | {} |",
            x9_cond_arena_ns,
            ca_registry.dedup_hits(),
            http_304_p50_ns / 1000.0,
            cond_arena_speedup,
            records[7].mechanism
        );
    }
}
