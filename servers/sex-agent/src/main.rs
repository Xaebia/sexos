// SPDX-License-Identifier: GPL-3.0-only
//! Runnable `sex-agent` HTTP/1.1 daemon serving the Agent Gateway, Dograh Voice API,
//! Cron Pollers, Local GPU AI Dispatcher, Radicle Smart-HTTP Seed Node,
//! `drag-vmm` DeepFreeze Controller, and embedded zero-CDN dark-mode WebUI.

#![forbid(unsafe_code)]

#[cfg(target_os = "hermit")]
use sex_std as _;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use sex_agent::{AgentEngine, HttpResponse};

const MAX_REQUEST_BYTES: usize = 256 * 1024;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn parse_bind_addr() -> String {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--bind" || arg == "-b" {
            if let Some(addr) = args.next() {
                return addr;
            }
        }
    }
    std::env::var("SEX_AGENT_BIND").unwrap_or_else(|_| String::from("127.0.0.1:8097"))
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let mut header_end = None;
    let mut content_length = 0usize;

    loop {
        let n = stream.read(&mut tmp).ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.len() > MAX_REQUEST_BYTES {
            return None;
        }
        if header_end.is_none() {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let hdr_str = std::str::from_utf8(&buf[..pos]).ok()?;
                for line in hdr_str.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_length = v.trim().parse::<usize>().unwrap_or(0);
                        }
                    }
                }
            }
        }
        if let Some(end) = header_end {
            if buf.len() >= end + content_length {
                break;
            }
        }
    }

    let end = header_end?;
    let hdr_str = std::str::from_utf8(&buf[..end]).ok()?;
    let request_line = hdr_str.lines().next()?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let body_end = (end + content_length).min(buf.len());
    let body = buf[end..body_end].to_vec();
    Some((method, path, body))
}

fn write_http_response(stream: &mut TcpStream, resp: &HttpResponse) {
    let header = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        resp.status,
        resp.reason,
        resp.content_type,
        resp.body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(&resp.body);
    let _ = stream.flush();
}

fn handle_client(mut stream: TcpStream, engine: Arc<Mutex<AgentEngine>>) {
    let Some((method, path, body)) = read_http_request(&mut stream) else {
        return;
    };
    let resp = match engine.lock() {
        Ok(mut guard) => guard.handle_http(&method, &path, &body, now_ms()),
        Err(_) => HttpResponse::error(500, "Internal Server Error", "engine lock poisoned"),
    };
    write_http_response(&mut stream, &resp);
}

fn main() {
    let bind_addr = parse_bind_addr();
    let engine = Arc::new(Mutex::new(AgentEngine::bootstrap_default(now_ms())));
    let listener = TcpListener::bind(&bind_addr).unwrap_or_else(|e| {
        eprintln!("sex-agent: failed to bind {}: {}", bind_addr, e);
        std::process::exit(1);
    });

    eprintln!(
        "sex-agent (Engine 6 & 8) listening on http://{}/",
        bind_addr
    );

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let eng = Arc::clone(&engine);
                std::thread::spawn(move || handle_client(stream, eng));
            }
            Err(e) => {
                eprintln!("sex-agent: accept error: {}", e);
            }
        }
    }
}
