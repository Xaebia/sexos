// SPDX-License-Identifier: GPL-3.0-only
//! `tether-bridge`: Host-side Antigravity ACP + SexOS MCP bridge.
//!
//! Usage:
//!   tether-bridge serve [--port 7178] [--control-port 7179] [--pin 123456 | --no-auth] [--acp-cmd "agy acp" | --mock-acp]
//!                       [--agent antigravity|claude|codex] [--claude-cmd CMD] [--codex-cmd CMD] [--workdir DIR]
//!   tether-bridge mcp [--control-port 7179] [--caller NAME]
//!   tether-bridge status [--control-port 7179]
//!   tether-bridge call <method> [params_json] [--control-port 7179] [--caller NAME]
//!
//! `--caller` names the agent behind a request (claude, gemini, codex...): SexOS shows it
//! on the hardware lease, so the person sees which agent is acting.

mod bridge;
mod discovery;
mod mcp;

use std::env;
use std::process;
use tether_proto::frame::{DEFAULT_CONTROL_PORT, DEFAULT_PORT};
use tether_proto::rpc::json_escape;

fn print_help() {
    eprintln!(
        "tether-bridge v0.1.0 — SexOS Tether v2 Host Bridge (ACP + MCP)\n\
         \n\
         Subcommands:\n\
           serve        Listen for SexOS `apps/tether` connections, bridge `agy acp`, and serve local MCP/CLI control\n\
           mcp          Run MCP JSON-RPC 2.0 over stdio for any MCP agent (Claude Code, Antigravity/Gemini, Codex)\n\
           status       Query connected SexOS status from running `serve` daemon\n\
           call         Invoke a typed SexOS RPC method (e.g. `call sysinfo` or `call exec '{{\"command\":\"hw\"}}'`)\n"
    );
}

/// The caller name sent with each request: `--caller`, else `default`. Only letters,
/// digits, `-` and `_`, at most 24, so it can't break the JSON or pose as something else.
fn caller_name(given: Option<&str>, default: &str) -> String {
    let name: String = given
        .unwrap_or(default)
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(24)
        .collect();
    if name.is_empty() {
        String::from(default)
    } else {
        name
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_help();
        return;
    }

    let mut port = DEFAULT_PORT;
    let mut control_port = DEFAULT_CONTROL_PORT;
    let mut pin: Option<String> = None;
    let mut no_auth = false;
    let mut mock_acp = false;
    let mut acp_cmd = vec![String::from("agy"), String::from("acp")];
    let mut positional = Vec::new();
    let mut agent = String::from("antigravity");
    let mut claude_cmd: Vec<String> = Vec::new();
    let mut codex_cmd: Vec<String> = Vec::new();
    let mut caller: Option<String> = None;
    let mut workdir: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(DEFAULT_PORT);
                i += 2;
            }
            "--control-port" if i + 1 < args.len() => {
                control_port = args[i + 1].parse().unwrap_or(DEFAULT_CONTROL_PORT);
                i += 2;
            }
            "--pin" if i + 1 < args.len() => {
                pin = Some(args[i + 1].clone());
                i += 2;
            }
            "--no-auth" => {
                no_auth = true;
                i += 1;
            }
            "--mock-acp" => {
                mock_acp = true;
                i += 1;
            }
            "--agent" if i + 1 < args.len() => {
                agent = args[i + 1].to_ascii_lowercase();
                i += 2;
            }
            "--claude-cmd" if i + 1 < args.len() => {
                claude_cmd = args[i + 1].split_whitespace().map(String::from).collect();
                i += 2;
            }
            "--codex-cmd" if i + 1 < args.len() => {
                codex_cmd = args[i + 1].split_whitespace().map(String::from).collect();
                i += 2;
            }
            "--caller" if i + 1 < args.len() => {
                caller = Some(args[i + 1].to_ascii_lowercase());
                i += 2;
            }
            "--workdir" if i + 1 < args.len() => {
                workdir = Some(args[i + 1].clone());
                i += 2;
            }
            "--acp-cmd" if i + 1 < args.len() => {
                acp_cmd = args[i + 1].split_whitespace().map(String::from).collect();
                i += 2;
            }
            other => {
                positional.push(other.to_string());
                i += 1;
            }
        }
    }

    let control_addr = format!("127.0.0.1:{}", control_port);
    let res = match args[0].as_str() {
        "serve" => {
            let final_pin = if no_auth {
                None
            } else {
                Some(pin.unwrap_or_else(bridge::generate_pin))
            };
            bridge::run_serve(bridge::BridgeConfig {
                listen_addr: format!("0.0.0.0:{}", port),
                control_addr,
                pin: final_pin,
                acp_cmd,
                mock_acp,
                agent,
                claude_cmd,
                codex_cmd,
                workdir,
            })
        }
        "mcp" => mcp::run_mcp_stdio(&control_addr, &caller_name(caller.as_deref(), "mcp")),
        "status" => match bridge::control_call(&control_addr, "{\"method\":\"status\"}") {
            Ok(out) => {
                println!("{}", out);
                Ok(())
            }
            Err(e) => Err(e),
        },
        "call" => {
            let method = positional.first().map(String::as_str).unwrap_or("status");
            let params = positional.get(1).map(String::as_str).unwrap_or("{}");
            let req = format!(
                "{{\"method\":\"{}\",\"caller\":\"{}\",\"params\":{}}}",
                json_escape(method),
                caller_name(caller.as_deref(), "cli"),
                params
            );
            match bridge::control_call(&control_addr, &req) {
                Ok(out) => {
                    println!("{}", out);
                    Ok(())
                }
                Err(e) => Err(e),
            }
        }
        other => Err(format!("unknown subcommand '{}'", other)),
    };

    if let Err(e) = res {
        eprintln!("tether-bridge: error: {}", e);
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::bridge::{
        control_call, extract_json_object, start_test_bridge, write_frame_vectored,
        write_frames_batch,
    };
    use super::discovery::is_valid_app_find;
    use super::mcp::compact_tools_list_json;
    use std::collections::VecDeque;
    use std::hint::black_box;
    use std::io::{self, Read, Write};
    use std::net::TcpStream;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::mpsc;
    use std::thread;
    use std::time::{Duration, Instant};
    use tether_proto::acp::{acp_initialize, acp_session_prompt, parse_acp_incoming, AcpIncoming};
    use tether_proto::auth::{compute_auth_tag, verify_auth_tag};
    use tether_proto::discovery as disc;
    use tether_proto::frame::{
        Frame, FrameDecoder, FrameKind, FLAG_BINARY, HEARTBEAT_PING, HEARTBEAT_PONG, MAGIC,
    };
    use tether_proto::rpc::{json_get_str, rpc_ok_json, CapabilityMode};

    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn wait_until(timeout: Duration, mut pred: impl FnMut() -> bool) -> bool {
        let deadline = Instant::now() + timeout;
        while !pred() {
            if Instant::now() >= deadline {
                return false;
            }
            thread::yield_now();
            thread::sleep(Duration::from_millis(1));
        }
        true
    }

    #[test]
    fn end_to_end_pin_auth_acp_rpc_and_kill_switch() {
        let pin = String::from("482910");
        let (listen_addr, ctrl_addr, _state) = start_test_bridge(Some(pin.clone()));

        // Simulated SexOS `apps/tether` client connecting to host bridge
        let mut client = TcpStream::connect(&listen_addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let mut dec = FrameDecoder::new(true);

        // Send magic + Hello (capability = Dev)
        let mut hello = Vec::new();
        hello.extend_from_slice(&MAGIC);
        Frame::control(
            FrameKind::Hello,
            format!(
                "{{\"role\":\"sexos-tether\",\"capability\":{}}}",
                CapabilityMode::Dev as u8
            )
            .into_bytes(),
        )
        .encode(&mut hello);
        client.write_all(&hello).unwrap();

        let read_one = |s: &mut TcpStream, d: &mut FrameDecoder| -> Frame {
            let mut buf = [0u8; 4096];
            loop {
                if let Some(f) = d.next_frame().unwrap() {
                    return f;
                }
                let n = s.read(&mut buf).unwrap();
                assert!(n > 0);
                d.push(&buf[..n]).unwrap();
            }
        };

        // Host Hello -> AuthChallenge -> AuthResponse -> AuthOk
        let host_hello = read_one(&mut client, &mut dec);
        assert_eq!(host_hello.kind, FrameKind::Hello);
        let chal = read_one(&mut client, &mut dec);
        assert_eq!(chal.kind, FrameKind::AuthChallenge);
        let mut nonce = [0u8; 32];
        nonce.copy_from_slice(&chal.payload);
        let tag = compute_auth_tag(&pin, &nonce, b"sexos-client");
        client
            .write_all(&Frame::control(FrameKind::AuthResponse, tag.to_vec()).to_bytes())
            .unwrap();
        let ok = read_one(&mut client, &mut dec);
        assert_eq!(ok.kind, FrameKind::AuthOk);
        let mut host_tag = [0u8; 32];
        host_tag.copy_from_slice(&ok.payload);
        assert!(verify_auth_tag(&pin, &nonce, b"host-bridge", &host_tag));

        // 1. ACP roundtrip over Stream 0
        let init_msg = acp_initialize(1, "SexOS Tether", "0.1.0");
        client
            .write_all(&Frame::acp(init_msg.as_bytes()).to_bytes())
            .unwrap();
        let init_reply = read_one(&mut client, &mut dec);
        assert_eq!(init_reply.kind, FrameKind::AcpJson);
        assert!(matches!(
            parse_acp_incoming(&String::from_utf8(init_reply.payload).unwrap()),
            AcpIncoming::Initialized { id: 1, .. }
        ));

        let prompt_msg = acp_session_prompt(2, "sexos-mock-1", "Inspect Wi-Fi");
        client
            .write_all(&Frame::acp(prompt_msg.as_bytes()).to_bytes())
            .unwrap();
        let chunk = read_one(&mut client, &mut dec);
        let done = read_one(&mut client, &mut dec);
        assert!(matches!(
            parse_acp_incoming(&String::from_utf8(chunk.payload).unwrap()),
            AcpIncoming::AgentMessageChunk { .. }
        ));
        assert!(matches!(
            parse_acp_incoming(&String::from_utf8(done.payload).unwrap()),
            AcpIncoming::PromptDone { id: 2, .. }
        ));

        // 2. Host MCP/CLI RPC -> SexOS -> Host reply
        let ctrl_addr_clone = ctrl_addr.clone();
        let rpc_thread = thread::spawn(move || {
            control_call(&ctrl_addr_clone, "{\"method\":\"sysinfo\",\"caller\":\"mcp\"}").unwrap()
        });

        let rpc_req = read_one(&mut client, &mut dec);
        assert_eq!(rpc_req.kind, FrameKind::RpcRequest);
        let req_str = String::from_utf8(rpc_req.payload).unwrap();
        assert_eq!(json_get_str(&req_str, "method").as_deref(), Some("sysinfo"));

        let rpc_reply = rpc_ok_json(1, "{\"os\":\"SexOS\",\"pds\":42}");
        client
            .write_all(
                &Frame::new(
                    rpc_req.stream_id,
                    FrameKind::RpcResponse,
                    0,
                    rpc_reply.into_bytes(),
                )
                .to_bytes(),
            )
            .unwrap();
        let got_rpc = rpc_thread.join().unwrap();
        assert!(got_rpc.contains("\"os\":\"SexOS\""));

        // 3. Capability enforcement: Dev mode blocks FullControl `input_inject`
        let denied = control_call(
            &ctrl_addr,
            "{\"method\":\"input_inject\",\"caller\":\"mcp\",\"params\":{\"kind\":\"click\"}}",
        )
        .unwrap();
        assert!(denied.contains("capability_denied"));

        // 4. Kill switch blocks subsequent RPCs (deterministic TCP FIFO barrier via Heartbeat)
        client
            .write_all(&Frame::control(FrameKind::KillSwitch, vec![1]).to_bytes())
            .unwrap();
        client
            .write_all(&Frame::heartbeat_ping(0xCAFE).to_bytes())
            .unwrap();
        let pong = read_one(&mut client, &mut dec);
        assert_eq!(pong.kind, FrameKind::Heartbeat);
        assert_eq!(pong.payload[0], HEARTBEAT_PONG);

        let blocked =
            control_call(&ctrl_addr, "{\"method\":\"sysinfo\",\"caller\":\"mcp\"}").unwrap();
        assert!(blocked.contains("kill_switch"));
    }

    #[test]
    fn binary_fs_write_hotswap_heartbeat_and_clean_preemption() {
        use tether_proto::auth::fnv64;
        use tether_proto::rpc::{json_get_bool, json_get_u64};

        let (listen_addr, ctrl_addr, state) = start_test_bridge(None);

        let connect_client = |cap: CapabilityMode| -> (TcpStream, FrameDecoder) {
            let mut s = TcpStream::connect(&listen_addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let mut dec = FrameDecoder::new(true);
            let mut hello = Vec::new();
            hello.extend_from_slice(&MAGIC);
            Frame::control(
                FrameKind::Hello,
                format!("{{\"role\":\"sexos-tether\",\"capability\":{}}}", cap as u8).into_bytes(),
            )
            .encode(&mut hello);
            s.write_all(&hello).unwrap();

            let mut buf = [0u8; 4096];
            let mut got_ok = false;
            while !got_ok {
                let n = s.read(&mut buf).unwrap();
                assert!(n > 0);
                dec.push(&buf[..n]).unwrap();
                while let Some(f) = dec.next_frame().unwrap() {
                    if f.kind == FrameKind::AuthOk {
                        got_ok = true;
                        break;
                    }
                }
            }
            (s, dec)
        };

        let read_one = |s: &mut TcpStream, d: &mut FrameDecoder| -> Frame {
            let mut buf = [0u8; 16384];
            loop {
                if let Some(f) = d.next_frame().unwrap() {
                    return f;
                }
                let n = s.read(&mut buf).unwrap();
                assert!(n > 0);
                d.push(&buf[..n]).unwrap();
            }
        };

        // Session 1 connects, then Session 2 preempts it; Session 1 must receive EOF/shutdown cleanly.
        let (mut old_client, _old_dec) = connect_client(CapabilityMode::Observe);
        let (mut client, mut dec) = connect_client(CapabilityMode::Dev);
        let mut eof_buf = [0u8; 64];
        old_client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let old_res = old_client.read(&mut eof_buf);
        assert!(
            matches!(old_res, Ok(0) | Err(_)),
            "preempted session should close"
        );
        drop(old_client);

        // 1. Heartbeat Ping -> Pong (and verify Pong is NOT echoed back)
        client
            .write_all(&Frame::heartbeat_ping(0x1234).to_bytes())
            .unwrap();
        let pong = read_one(&mut client, &mut dec);
        assert_eq!(pong.kind, FrameKind::Heartbeat);
        assert_eq!(pong.payload[0], HEARTBEAT_PONG);
        assert_eq!(&pong.payload[1..], &0x1234u64.to_le_bytes());

        // Sending a Pong must NOT trigger another Heartbeat from host
        client
            .write_all(&Frame::heartbeat_pong(&[HEARTBEAT_PING, 9, 9]).to_bytes())
            .unwrap();

        // 2. Binary fs_write via local_path (multi-chunk > 64 KiB with null bytes)
        static BIN_SEQ: AtomicU64 = AtomicU64::new(0);
        let tmp_bin = TempFileGuard(std::env::temp_dir().join(format!(
            "tether-test-bin-{}-{}.elf",
            std::process::id(),
            BIN_SEQ.fetch_add(1, Ordering::Relaxed)
        )));
        let mut payload = vec![0x7f, b'E', b'L', b'F'];
        for i in 0..(70 * 1024usize) {
            payload.push((i % 251) as u8);
        }
        std::fs::write(&tmp_bin.0, &payload).unwrap();
        let expected_hash = format!("{:016x}", fnv64(&payload));

        let ctrl_c = ctrl_addr.clone();
        let lp = tmp_bin.0.to_string_lossy().into_owned();
        let write_thread = thread::spawn(move || {
            let req = format!(
                "{{\"method\":\"fs_write\",\"caller\":\"mcp\",\"params\":{{\"path\":\"/bin/splicy\",\"local_path\":\"{}\"}}}}",
                tether_proto::rpc::json_escape(&lp)
            );
            control_call(&ctrl_c, &req).unwrap()
        });

        let req_frame = read_one(&mut client, &mut dec);
        assert_eq!(req_frame.kind, FrameKind::RpcRequest);
        let req_str = String::from_utf8(req_frame.payload).unwrap();
        assert_eq!(json_get_str(&req_str, "method").as_deref(), Some("fs_write"));
        assert_eq!(json_get_bool(&req_str, "stream"), Some(true));
        assert_eq!(json_get_u64(&req_str, "size"), Some(payload.len() as u64));
        assert_eq!(
            json_get_str(&req_str, "fnv64").as_deref(),
            Some(expected_hash.as_str())
        );

        let mut received = Vec::new();
        let mut chunk_count = 0usize;
        loop {
            let f = read_one(&mut client, &mut dec);
            assert_eq!(f.stream_id, req_frame.stream_id);
            match f.kind {
                FrameKind::RpcStreamChunk => {
                    chunk_count += 1;
                    received.extend_from_slice(&f.payload);
                }
                FrameKind::RpcStreamEnd => break,
                other => panic!("unexpected frame during upload: {:?}", other),
            }
        }
        assert!(chunk_count >= 3, "expected multi-chunk upload");
        assert_eq!(received, payload);

        let reply = rpc_ok_json(1, &format!("{{\"written\":{}}}", received.len()));
        client
            .write_all(
                &Frame::new(
                    req_frame.stream_id,
                    FrameKind::RpcResponse,
                    0,
                    reply.into_bytes(),
                )
                .to_bytes(),
            )
            .unwrap();
        let write_out = write_thread.join().unwrap();
        assert!(write_out.contains(&format!("\"written\":{}", payload.len())));

        // 3. Binary fs_write via base64
        let ctrl_c = ctrl_addr.clone();
        let b64_thread = thread::spawn(move || {
            let req = "{\"method\":\"fs_write\",\"caller\":\"mcp\",\"params\":{\"path\":\"/tmp/b64.bin\",\"base64\":\"f0VMRgAA\"}}";
            control_call(&ctrl_c, req).unwrap()
        });
        let b64_req = read_one(&mut client, &mut dec);
        assert_eq!(b64_req.kind, FrameKind::RpcRequest);
        let b64_chunk = read_one(&mut client, &mut dec);
        assert_eq!(b64_chunk.kind, FrameKind::RpcStreamChunk);
        assert_eq!(b64_chunk.payload, b"\x7fELF\x00\x00");
        let b64_end = read_one(&mut client, &mut dec);
        assert_eq!(b64_end.kind, FrameKind::RpcStreamEnd);
        client
            .write_all(
                &Frame::new(
                    b64_req.stream_id,
                    FrameKind::RpcResponse,
                    0,
                    rpc_ok_json(2, "{\"written\":6}").into_bytes(),
                )
                .to_bytes(),
            )
            .unwrap();
        assert!(b64_thread.join().unwrap().contains("\"written\":6"));

        // 4. Hotswap via local ELF path streams chunks + RpcStreamEnd
        let ctrl_c = ctrl_addr.clone();
        let lp = tmp_bin.0.to_string_lossy().into_owned();
        let hs_thread = thread::spawn(move || {
            let req = format!(
                "{{\"method\":\"hotswap\",\"caller\":\"mcp\",\"params\":{{\"server\":\"sexbell\",\"elf_path\":\"{}\"}}}}",
                tether_proto::rpc::json_escape(&lp)
            );
            control_call(&ctrl_c, &req).unwrap()
        });
        let hs_req = read_one(&mut client, &mut dec);
        assert_eq!(hs_req.kind, FrameKind::RpcRequest);
        let hs_str = String::from_utf8(hs_req.payload).unwrap();
        assert_eq!(json_get_str(&hs_str, "method").as_deref(), Some("hotswap"));
        assert_eq!(json_get_str(&hs_str, "server").as_deref(), Some("sexbell"));
        assert_eq!(json_get_bool(&hs_str, "stream"), Some(true));
        let mut hs_bytes = Vec::new();
        loop {
            let f = read_one(&mut client, &mut dec);
            match f.kind {
                FrameKind::RpcStreamChunk => hs_bytes.extend_from_slice(&f.payload),
                FrameKind::RpcStreamEnd => break,
                other => panic!("unexpected hotswap frame: {:?}", other),
            }
        }
        assert_eq!(hs_bytes, payload);
        client
            .write_all(
                &Frame::new(
                    hs_req.stream_id,
                    FrameKind::RpcResponse,
                    0,
                    rpc_ok_json(3, "{\"server\":\"sexbell\",\"pd\":10}").into_bytes(),
                )
                .to_bytes(),
            )
            .unwrap();
        assert!(hs_thread.join().unwrap().contains("\"pd\":10"));

        drop(client);
        assert!(
            wait_until(Duration::from_secs(2), || {
                !state.connected.load(Ordering::SeqCst)
            }),
            "bridge should mark session disconnected promptly on client EOF"
        );
    }

    #[test]
    fn second_live_app_on_same_machine_is_refused_not_flapping() {
        let (listen_addr, _ctrl, state) = start_test_bridge(None);
        let connect = || -> (TcpStream, FrameDecoder) {
            let mut s = TcpStream::connect(&listen_addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let mut dec = FrameDecoder::new(true);
            let mut hello = Vec::new();
            hello.extend_from_slice(&MAGIC);
            Frame::control(
                FrameKind::Hello,
                b"{\"role\":\"sexos-tether\",\"capability\":1}".to_vec(),
            )
            .encode(&mut hello);
            s.write_all(&hello).unwrap();
            let mut buf = [0u8; 4096];
            'auth: loop {
                let n = s.read(&mut buf).unwrap();
                assert!(n > 0);
                dec.push(&buf[..n]).unwrap();
                while let Some(f) = dec.next_frame().unwrap() {
                    if f.kind == FrameKind::AuthOk {
                        break 'auth;
                    }
                }
            }
            (s, dec)
        };
        let pong = |s: &mut TcpStream, d: &mut FrameDecoder| -> bool {
            s.write_all(&Frame::heartbeat_ping(7).to_bytes()).unwrap();
            let mut buf = [0u8; 4096];
            loop {
                while let Some(f) = d.next_frame().unwrap() {
                    if f.kind == FrameKind::Heartbeat && f.payload[0] == HEARTBEAT_PONG {
                        return true;
                    }
                }
                match s.read(&mut buf) {
                    Ok(0) | Err(_) => return false,
                    Ok(n) => d.push(&buf[..n]).unwrap(),
                }
            }
        };
        // The first copy is live (receiving its pong proves `live_peer` was already updated).
        let (mut a, mut da) = connect();
        assert!(pong(&mut a, &mut da));
        // A second copy from the same machine is refused: its socket closes...
        let (mut b, _db) = connect();
        let mut buf = [0u8; 64];
        b.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        assert!(
            matches!(b.read(&mut buf), Ok(0) | Err(_)),
            "duplicate should be closed"
        );
        // ...and the first keeps working.
        assert!(pong(&mut a, &mut da), "live session must survive a duplicate");
        assert!(state.connected.load(Ordering::SeqCst));
    }

    #[test]
    fn newer_instance_gen_preempts_live_session_and_rejects_stale_gen() {
        let (listen_addr, _ctrl, state) = start_test_bridge(None);
        let connect_gen = |gen: u64| -> (TcpStream, FrameDecoder) {
            let mut s = TcpStream::connect(&listen_addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let mut dec = FrameDecoder::new(true);
            let mut hello = Vec::new();
            hello.extend_from_slice(&MAGIC);
            let payload = format!(
                "{{\"role\":\"sexos-tether\",\"capability\":2,\"instance_gen\":{}}}",
                gen
            );
            Frame::control(FrameKind::Hello, payload.into_bytes()).encode(&mut hello);
            s.write_all(&hello).unwrap();
            let mut buf = [0u8; 4096];
            'auth: loop {
                let n = s.read(&mut buf).unwrap();
                assert!(n > 0);
                dec.push(&buf[..n]).unwrap();
                while let Some(f) = dec.next_frame().unwrap() {
                    if f.kind == FrameKind::AuthOk {
                        break 'auth;
                    }
                }
            }
            (s, dec)
        };
        let pong = |s: &mut TcpStream, d: &mut FrameDecoder| -> bool {
            if s.write_all(&Frame::heartbeat_ping(9).to_bytes()).is_err() {
                return false;
            }
            let mut buf = [0u8; 4096];
            loop {
                while let Some(f) = d.next_frame().unwrap() {
                    if f.kind == FrameKind::Heartbeat && f.payload[0] == HEARTBEAT_PONG {
                        return true;
                    }
                }
                match s.read(&mut buf) {
                    Ok(0) | Err(_) => return false,
                    Ok(n) => d.push(&buf[..n]).unwrap(),
                }
            }
        };

        // First instance (gen=1) connects and is live.
        let (mut a, mut da) = connect_gen(1);
        assert!(pong(&mut a, &mut da));

        // Relaunched instance (gen=2) immediately supersedes gen=1.
        let (mut b, mut db) = connect_gen(2);
        assert!(
            pong(&mut b, &mut db),
            "newer instance_gen=2 must take over immediately"
        );

        // Old instance (gen=1) socket is closed by bridge preemption.
        let mut buf = [0u8; 64];
        a.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        assert!(
            matches!(a.read(&mut buf), Ok(0) | Err(_)),
            "superseded gen=1 must be closed"
        );

        // A stale gen=1 attempting to reconnect while gen=2 is live is refused.
        let (mut stale, _ds) = connect_gen(1);
        stale.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        assert!(
            matches!(stale.read(&mut buf), Ok(0) | Err(_)),
            "stale gen=1 must be refused"
        );

        // gen=2 stays alive and healthy.
        assert!(
            pong(&mut b, &mut db),
            "active gen=2 must survive stale reconnect"
        );
        assert!(state.connected.load(Ordering::SeqCst));
    }

    #[test]
    fn bench_hot_paths_before_after() {
        struct CountingSink {
            bytes: usize,
            writes: usize,
        }
        impl Write for CountingSink {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.bytes = self.bytes.wrapping_add(black_box(buf).len());
                self.writes += 1;
                Ok(buf.len())
            }
            fn write_vectored(&mut self, bufs: &[io::IoSlice<'_>]) -> io::Result<usize> {
                let mut total = 0usize;
                for s in bufs {
                    total += black_box(s.as_ref()).len();
                }
                self.bytes = self.bytes.wrapping_add(total);
                self.writes += 1;
                Ok(total)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        fn measure_samples(samples: usize, mut f: impl FnMut()) -> (u128, u128, u128) {
            let mut ns = Vec::with_capacity(samples);
            for _ in 0..samples {
                let t0 = Instant::now();
                f();
                ns.push(t0.elapsed().as_nanos());
            }
            ns.sort_unstable();
            (ns[0], ns[samples / 2], ns[(samples * 99) / 100])
        }

        let samples = if cfg!(debug_assertions) { 5 } else { 40 };

        // 1. 32 KiB streaming chunk write (256 frames = 8 MiB): to_bytes() vs write_frame_vectored
        let chunk_frame = Frame::new(
            7,
            FrameKind::RpcStreamChunk,
            FLAG_BINARY,
            vec![0x5Au8; 32 * 1024],
        );
        let (b_min, b_p50, b_p99) = measure_samples(samples, || {
            let mut sink = CountingSink { bytes: 0, writes: 0 };
            for _ in 0..256 {
                let wire = black_box(&chunk_frame).to_bytes();
                sink.write_all(&wire).unwrap();
            }
            black_box((sink.bytes, sink.writes));
        });
        let (a_min, a_p50, a_p99) = measure_samples(samples, || {
            let mut sink = CountingSink { bytes: 0, writes: 0 };
            for _ in 0..256 {
                write_frame_vectored(&mut sink, black_box(&chunk_frame)).unwrap();
            }
            black_box((sink.bytes, sink.writes));
        });
        println!(
            "[bench] 8MiB_stream_256x32KiB: BEFORE min/p50/p99={}/{}/{}ns | AFTER min/p50/p99={}/{}/{}ns | speedup={:.2}x",
            b_min, b_p50, b_p99, a_min, a_p50, a_p99,
            b_p50 as f64 / a_p50.max(1) as f64
        );

        // 2. 64 small ACP/RPC frames burst from channel: per-frame to_bytes()+write_all vs write_frames_batch
        let small = Frame::acp(
            br#"{"jsonrpc":"2.0","method":"session/update","params":{"text":"delta"}}"#,
        );
        let mut before_writes = 0usize;
        let mut b_ns = Vec::with_capacity(samples);
        for _ in 0..samples {
            let (tx, rx) = mpsc::channel();
            for _ in 0..64 {
                tx.send(small.clone()).unwrap();
            }
            drop(tx);
            let t0 = Instant::now();
            let mut sink = CountingSink { bytes: 0, writes: 0 };
            while let Ok(frame) = rx.recv() {
                let wire = black_box(&frame).to_bytes();
                sink.write_all(&wire).unwrap();
            }
            b_ns.push(t0.elapsed().as_nanos());
            before_writes = sink.writes;
            black_box((sink.bytes, sink.writes));
        }
        b_ns.sort_unstable();
        let (b_min, b_p50, b_p99) = (b_ns[0], b_ns[samples / 2], b_ns[(samples * 99) / 100]);

        let mut scratch = Vec::with_capacity(4096);
        let mut after_writes = 0usize;
        let mut a_ns = Vec::with_capacity(samples);
        for _ in 0..samples {
            let (tx, rx) = mpsc::channel();
            for _ in 0..64 {
                tx.send(small.clone()).unwrap();
            }
            drop(tx);
            let t0 = Instant::now();
            let mut sink = CountingSink { bytes: 0, writes: 0 };
            while let Ok(first) = rx.recv() {
                write_frames_batch(&mut sink, first, &rx, &mut scratch).unwrap();
            }
            a_ns.push(t0.elapsed().as_nanos());
            after_writes = sink.writes;
            black_box((sink.bytes, sink.writes));
        }
        a_ns.sort_unstable();
        let (a_min, a_p50, a_p99) = (a_ns[0], a_ns[samples / 2], a_ns[(samples * 99) / 100]);
        assert!(after_writes < before_writes);
        println!(
            "[bench] burst_64_small_frames: BEFORE min/p50/p99={}/{}/{}ns ({} writes) | AFTER min/p50/p99={}/{}/{}ns ({} writes) | speedup={:.2}x",
            b_min, b_p50, b_p99, before_writes, a_min, a_p50, a_p99, after_writes,
            b_p50 as f64 / a_p50.max(1) as f64
        );

        // 3. Discovery FIND filter on mixed LAN traffic (1000 packets: noise + HERE + valid FIND)
        let pkts: [&[u8]; 4] = [
            b"SEXOS-TETHER-HERE 1 svc=spindle port=7177 id=abcdef0123456789 name=host\n",
            b"M-SEARCH * HTTP/1.1\r\nHOST: 239.255.255.250:1900\r\n\r\n",
            b"SEXOS-TETHER-FIND 1 svc=app\n",
            b"SEXOS-TETHER-FIND 1 \x80\x9f svc=app\n",
        ];
        let (b_min, b_p50, b_p99) = measure_samples(samples, || {
            let mut hits = 0usize;
            for i in 0..1000 {
                if disc::parse_find(black_box(pkts[i & 3])) == Some(disc::SVC_APP) {
                    hits += 1;
                }
            }
            black_box(hits);
        });
        let (a_min, a_p50, a_p99) = measure_samples(samples, || {
            let mut hits = 0usize;
            for i in 0..1000 {
                if is_valid_app_find(black_box(pkts[i & 3])) {
                    hits += 1;
                }
            }
            black_box(hits);
        });
        println!(
            "[bench] discovery_1000_pkts  : BEFORE min/p50/p99={}/{}/{}ns | AFTER min/p50/p99={}/{}/{}ns | speedup={:.2}x",
            b_min, b_p50, b_p99, a_min, a_p50, a_p99,
            b_p50 as f64 / a_p50.max(1) as f64
        );

        // 4. MCP tools/list formatting (200 calls): raw `.replace('\n', "")` vs pre-compacted OnceLock
        let raw_sample = format!("{}\n  {}\n", compact_tools_list_json(), "");
        let (b_min, b_p50, b_p99) = measure_samples(samples, || {
            let mut total = 0usize;
            for i in 0..200u64 {
                let s = format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"tools\":{}}}}}",
                    i,
                    black_box(&raw_sample).replace('\n', "")
                );
                total += s.len();
            }
            black_box(total);
        });
        let (a_min, a_p50, a_p99) = measure_samples(samples, || {
            let mut total = 0usize;
            for i in 0..200u64 {
                let s = format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{{\"tools\":{}}}}}",
                    i,
                    black_box(compact_tools_list_json())
                );
                total += s.len();
            }
            black_box(total);
        });
        println!(
            "[bench] mcp_tools_list_x200  : BEFORE min/p50/p99={}/{}/{}ns | AFTER min/p50/p99={}/{}/{}ns | speedup={:.2}x",
            b_min, b_p50, b_p99, a_min, a_p50, a_p99,
            b_p50 as f64 / a_p50.max(1) as f64
        );

        // 5. Log ring push at capacity (2000 logs + 1000 pushes): Vec::drain(..1) vs VecDeque::pop_front
        let (b_min, b_p50, b_p99) = measure_samples(samples, || {
            let mut logs: Vec<String> = (0..2000).map(|i| format!("log-line-{}", i)).collect();
            for i in 0..1000 {
                logs.push(format!("new-{}", i));
                if logs.len() > 2000 {
                    let drain = logs.len() - 2000;
                    logs.drain(..drain);
                }
            }
            black_box(logs.len());
        });
        let (a_min, a_p50, a_p99) = measure_samples(samples, || {
            let mut logs: VecDeque<String> = (0..2000).map(|i| format!("log-line-{}", i)).collect();
            for i in 0..1000 {
                if logs.len() >= 2000 {
                    logs.pop_front();
                }
                logs.push_back(format!("new-{}", i));
            }
            black_box(logs.len());
        });
        println!(
            "[bench] log_ring_1000_pushes : BEFORE min/p50/p99={}/{}/{}ns | AFTER min/p50/p99={}/{}/{}ns | speedup={:.2}x",
            b_min, b_p50, b_p99, a_min, a_p50, a_p99,
            b_p50 as f64 / a_p50.max(1) as f64
        );

        // 6. Hardened JSON object extraction (1000 calls)
        let rpc_line = r#"{"jsonrpc":"2.0","id":42,"method":"tools/call","params":{"name":"sexos_fs_write","arguments":{"path":"/bin/splicy","local_path":"/tmp/splicy.elf"}}}"#;
        let (e_min, e_p50, e_p99) = measure_samples(samples, || {
            let mut acc = 0usize;
            for _ in 0..1000 {
                acc += extract_json_object(black_box(rpc_line), "arguments")
                    .map(str::len)
                    .unwrap_or(0);
            }
            black_box(acc);
        });
        println!(
            "[bench] extract_json_obj_x1k : AFTER  min/p50/p99={}/{}/{}ns",
            e_min, e_p50, e_p99
        );
    }
}
