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
const MAX_HEADER_BYTES: usize = 64 * 1024;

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

fn read_http_request(stream: &mut TcpStream) -> Result<Option<(String, String, Vec<u8>)>, HttpResponse> {
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(10)));
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_length: Option<usize> = None;

    loop {
        if let Some(end) = header_end {
            let need = match end.checked_add(content_length.unwrap_or(0)) {
                Some(total) if total <= MAX_REQUEST_BYTES => total,
                _ => return Err(HttpResponse::error(413, "Payload Too Large", "request exceeds limit")),
            };
            if buf.len() >= need {
                break;
            }
        }
        let n = match stream.read(&mut tmp) {
            Ok(n) => n,
            Err(_) => return Ok(None),
        };
        if n == 0 {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.len() > MAX_REQUEST_BYTES {
            return Err(HttpResponse::error(413, "Payload Too Large", "request exceeds 256 KiB"));
        }
        if header_end.is_none() {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                if pos > MAX_HEADER_BYTES {
                    return Err(HttpResponse::error(431, "Request Header Fields Too Large", "headers exceed 64 KiB"));
                }
                let end = pos + 4;
                header_end = Some(end);
                let hdr_str = std::str::from_utf8(&buf[..pos])
                    .map_err(|_| HttpResponse::error(400, "Bad Request", "non-UTF8 headers"))?;
                for line in hdr_str.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        let key = k.trim();
                        let val = v.trim();
                        if key.eq_ignore_ascii_case("transfer-encoding") {
                            return Err(HttpResponse::error(501, "Not Implemented", "Transfer-Encoding not supported"));
                        }
                        if key.eq_ignore_ascii_case("content-length") {
                            if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                                return Err(HttpResponse::error(400, "Bad Request", "invalid Content-Length"));
                            }
                            let parsed = val.parse::<usize>().map_err(|_| {
                                HttpResponse::error(413, "Payload Too Large", "Content-Length overflow")
                            })?;
                            if let Some(prev) = content_length {
                                if prev != parsed {
                                    return Err(HttpResponse::error(400, "Bad Request", "conflicting Content-Length"));
                                }
                            }
                            if parsed > MAX_REQUEST_BYTES || end.checked_add(parsed).is_none_or(|t| t > MAX_REQUEST_BYTES) {
                                return Err(HttpResponse::error(413, "Payload Too Large", "Content-Length exceeds 256 KiB"));
                            }
                            content_length = Some(parsed);
                        }
                    }
                }
            } else if buf.len() > MAX_HEADER_BYTES {
                return Err(HttpResponse::error(431, "Request Header Fields Too Large", "headers exceed 64 KiB"));
            }
        }
    }

    let Some(end) = header_end else {
        return Err(HttpResponse::error(400, "Bad Request", "incomplete HTTP headers"));
    };
    let cl = content_length.unwrap_or(0);
    let total = end
        .checked_add(cl)
        .filter(|&t| t <= buf.len())
        .ok_or_else(|| HttpResponse::error(400, "Bad Request", "truncated HTTP body"))?;
    let hdr_str = std::str::from_utf8(&buf[..end])
        .map_err(|_| HttpResponse::error(400, "Bad Request", "non-UTF8 headers"))?;
    let request_line = hdr_str
        .lines()
        .next()
        .ok_or_else(|| HttpResponse::error(400, "Bad Request", "missing request line"))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpResponse::error(400, "Bad Request", "missing method"))?
        .to_string();
    let path = parts
        .next()
        .ok_or_else(|| HttpResponse::error(400, "Bad Request", "missing path"))?
        .to_string();
    let body = buf[end..total].to_vec();
    Ok(Some((method, path, body)))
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
    let (method, path, body) = match read_http_request(&mut stream) {
        Ok(Some(v)) => v,
        Ok(None) => return,
        Err(err_resp) => {
            write_http_response(&mut stream, &err_resp);
            return;
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier5_content_length_usize_max_returns_413_without_panic() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let eng = Arc::new(Mutex::new(AgentEngine::bootstrap_default(1_000)));
        let srv_eng = Arc::clone(&eng);
        let h = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            handle_client(stream, srv_eng);
        });

        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(b"POST /api/status HTTP/1.1\r\nHost: localhost\r\nContent-Length: 18446744073709551615\r\n\r\nx").unwrap();
        let mut resp = String::new();
        c.read_to_string(&mut resp).unwrap();
        h.join().unwrap();
        assert!(resp.starts_with("HTTP/1.1 413 Payload Too Large"), "got: {resp}");
    }
}
