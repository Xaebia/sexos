// SPDX-License-Identifier: GPL-3.0-only
//! `sexweb`: native high-performance HTTP/1.1 static asset, RFC 6455 WebSocket
//! room hub, and X9 SXP content server for SexOS.
//!
//! Usage:
//!   run +net sexweb [--port 8080] [--x9-port 9080] [--root /site] [--cache-mb 32] [--no-coop-coep]
//!
//! Optimized for Three.js games and `xmetaspace`:
//!   - In-memory hot asset cache with FNV-1a ETag / 304 Not Modified
//!   - Pre-compressed `.br` / `.gz` negotiation, HTTP `Range` (206), Keep-Alive
//!   - COOP/COEP headers for WASM SharedArrayBuffer / WebGPU games
//!   - Native RFC 6455 WebSocket rooms (`/ws/<room>`) for realtime multiplayer state
//!   - Parallel read-only X9 SXP content listener on `--x9-port`
//!   - `/healthz` JSON status endpoint

use sex_std as _;
use sexweb_core::cache::AssetCache;
use sexweb_core::http::{
    build_error_response, build_json_response, build_static_response, parse_request, resolve_asset,
    AssetStore, ParseError, ServeOptions, MAX_HEADER_BYTES,
};
use sexweb_core::ws::{decode_client_frame, encode_server_frame, upgrade_response, FrameError, Opcode};
use sexweb_core::x9::{serve_x9_stream, ReadOnlySite};
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn record(s: &str) {
    sex_std::record(s);
}

struct FsStore {
    root: PathBuf,
}

impl FsStore {
    fn full(&self, rel: &str) -> PathBuf {
        if rel.is_empty() {
            self.root.clone()
        } else {
            self.root.join(rel)
        }
    }
}

impl AssetStore for FsStore {
    fn read_file(&mut self, rel_path: &str) -> Option<Vec<u8>> {
        fs::read(self.full(rel_path)).ok()
    }
}

impl ReadOnlySite for FsStore {
    fn stat(&self, rel_path: &str) -> Option<(u64, bool)> {
        let m = fs::metadata(self.full(rel_path)).ok()?;
        Some((m.len(), m.is_dir()))
    }
    fn list(&self, rel_path: &str) -> Option<Vec<(String, u64, bool)>> {
        let mut out = Vec::new();
        for entry in fs::read_dir(self.full(rel_path)).ok()?.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let meta = entry.metadata().ok();
            let (size, is_dir) = meta.map_or((0, false), |m| (m.len(), m.is_dir()));
            out.push((name, size, is_dir));
        }
        Some(out)
    }
    fn read(&self, rel_path: &str) -> Option<Vec<u8>> {
        fs::read(self.full(rel_path)).ok()
    }
}

/// Realtime WebSocket room hub: maps room name -> list of `(client_id, outbound_stream)`.
struct RoomHub {
    next_id: u64,
    rooms: BTreeMap<String, Vec<(u64, TcpStream)>>,
}

impl RoomHub {
    fn new() -> Self {
        Self {
            next_id: 1,
            rooms: BTreeMap::new(),
        }
    }

    fn join(&mut self, room: &str, stream: TcpStream) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.rooms.entry(room.to_string()).or_default().push((id, stream));
        id
    }

    fn leave(&mut self, room: &str, id: u64) {
        if let Some(list) = self.rooms.get_mut(room) {
            list.retain(|(cid, _)| *cid != id);
            if list.is_empty() {
                self.rooms.remove(room);
            }
        }
    }

    fn broadcast(&mut self, room: &str, sender: u64, opcode: Opcode, payload: &[u8]) {
        let wire = encode_server_frame(opcode, payload);
        if let Some(list) = self.rooms.get_mut(room) {
            list.retain_mut(|(cid, peer)| {
                if *cid == sender {
                    return true;
                }
                peer.write_all(&wire).is_ok()
            });
        }
    }

    fn stats(&self) -> (usize, usize) {
        let rooms = self.rooms.len();
        let clients: usize = self.rooms.values().map(|v| v.len()).sum();
        (rooms, clients)
    }
}

struct SharedState {
    root: PathBuf,
    cache: Mutex<AssetCache>,
    hub: Mutex<RoomHub>,
    opts: ServeOptions,
    requests: AtomicU64,
}

fn handle_ws(mut stream: TcpStream, room: String, state: Arc<SharedState>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let Ok(peer_clone) = stream.try_clone() else { return; };
    let client_id = state.hub.lock().unwrap().join(&room, peer_clone);

    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    loop {
        let n = match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        buf.extend_from_slice(&chunk[..n]);
        loop {
            match decode_client_frame(&buf) {
                Ok((frame, used)) => {
                    buf.drain(..used);
                    match frame.opcode {
                        Opcode::Text | Opcode::Binary => {
                            state.hub.lock().unwrap().broadcast(&room, client_id, frame.opcode, &frame.payload);
                        }
                        Opcode::Ping => {
                            let pong = encode_server_frame(Opcode::Pong, &frame.payload);
                            if stream.write_all(&pong).is_err() {
                                state.hub.lock().unwrap().leave(&room, client_id);
                                return;
                            }
                        }
                        Opcode::Close => {
                            let close = encode_server_frame(Opcode::Close, &[]);
                            let _ = stream.write_all(&close);
                            state.hub.lock().unwrap().leave(&room, client_id);
                            return;
                        }
                        Opcode::Continuation | Opcode::Pong => {}
                    }
                }
                Err(FrameError::Incomplete) => break,
                Err(_) => {
                    state.hub.lock().unwrap().leave(&room, client_id);
                    return;
                }
            }
        }
    }
    state.hub.lock().unwrap().leave(&room, client_id);
}

fn handle_http(mut stream: TcpStream, state: Arc<SharedState>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));
    let mut store = FsStore { root: state.root.clone() };
    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];

    loop {
        let (req, consumed) = loop {
            match parse_request(&buf) {
                Ok(parsed) => break parsed,
                Err(ParseError::Incomplete) => {
                    if buf.len() >= MAX_HEADER_BYTES {
                        let _ = stream.write_all(&build_error_response(431, "Request Header Fields Too Large", false));
                        return;
                    }
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => return,
                        Ok(n) => buf.extend_from_slice(&chunk[..n]),
                    }
                }
                Err(ParseError::TooLarge) => {
                    let _ = stream.write_all(&build_error_response(431, "Request Header Fields Too Large", false));
                    return;
                }
                Err(ParseError::Malformed) => {
                    let _ = stream.write_all(&build_error_response(400, "Bad Request", false));
                    return;
                }
            }
        };
        buf.drain(..consumed);
        state.requests.fetch_add(1, Ordering::Relaxed);

        // WebSocket upgrade on `/ws` or `/ws/<room>`.
        if let Some(ref key) = req.ws_key {
            if req.target == "/ws" || req.target.starts_with("/ws/") {
                let room = req
                    .target
                    .strip_prefix("/ws/")
                    .unwrap_or("lobby")
                    .split('?')
                    .next()
                    .unwrap_or("lobby")
                    .to_string();
                if stream.write_all(&upgrade_response(key)).is_ok() {
                    let _ = stream.flush();
                    handle_ws(stream, room, state);
                }
                return;
            }
        }

        if req.target == "/healthz" {
            let (hits, misses, cached_bytes, cached_files) = {
                let c = state.cache.lock().unwrap();
                (c.hits, c.misses, c.used_bytes(), c.len())
            };
            let (rooms, ws_clients) = state.hub.lock().unwrap().stats();
            let reqs = state.requests.load(Ordering::Relaxed);
            let json = format!(
                "{{\"ok\":true,\"requests\":{reqs},\"cache_hits\":{hits},\"cache_misses\":{misses},\"cache_bytes\":{cached_bytes},\"cache_files\":{cached_files},\"ws_rooms\":{rooms},\"ws_clients\":{ws_clients}}}\n"
            );
            if stream.write_all(&build_json_response(&json, req.keep_alive)).is_err() {
                return;
            }
            if !req.keep_alive {
                return;
            }
            continue;
        }

        if !matches!(req.method.as_str(), "GET" | "HEAD") {
            let _ = stream.write_all(&build_error_response(405, "Method Not Allowed", req.keep_alive));
            if !req.keep_alive { return; }
            continue;
        }

        let asset = {
            let mut cache = state.cache.lock().unwrap();
            resolve_asset(&req, &mut cache, &mut store)
        };
        let resp = match asset {
            Some(a) => build_static_response(&req, &a, state.opts),
            None => build_error_response(404, "Not Found", req.keep_alive),
        };
        if stream.write_all(&resp).is_err() {
            return;
        }
        if !req.keep_alive {
            return;
        }
    }
}

fn spawn_x9_listener(port: u16, root: PathBuf) {
    let addr = format!("0.0.0.0:{port}");
    let Ok(listener) = TcpListener::bind(&addr) else {
        record(&format!("[sexweb.x9.bind.err] addr={addr}"));
        return;
    };
    record(&format!("[sexweb.x9.listening] port={port} root={}", root.display()));
    std::thread::spawn(move || {
        for incoming in listener.incoming() {
            let Ok(stream) = incoming else { continue; };
            let r = root.clone();
            std::thread::spawn(move || {
                let _ = serve_x9_stream(FsStore { root: r }, stream);
            });
        }
    });
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut port: u16 = 8080;
    let mut x9_port: u16 = 9080;
    let mut root = PathBuf::from("/");
    let mut cache_mb: usize = 32;
    let mut coop_coep = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(port);
                i += 2;
            }
            "--x9-port" if i + 1 < args.len() => {
                x9_port = args[i + 1].parse().unwrap_or(x9_port);
                i += 2;
            }
            "--root" if i + 1 < args.len() => {
                root = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--cache-mb" if i + 1 < args.len() => {
                cache_mb = args[i + 1].parse().unwrap_or(cache_mb).clamp(1, 512);
                i += 2;
            }
            "--no-coop-coep" => {
                coop_coep = false;
                i += 1;
            }
            _ => i += 1,
        }
    }

    if !Path::new(&root).exists() {
        record(&format!("[sexweb.root.warn] missing={}", root.display()));
    }

    if x9_port != 0 {
        spawn_x9_listener(x9_port, root.clone());
    }

    let state = Arc::new(SharedState {
        root,
        cache: Mutex::new(AssetCache::new(cache_mb * 1024 * 1024)),
        hub: Mutex::new(RoomHub::new()),
        opts: ServeOptions { coop_coep },
        requests: AtomicU64::new(0),
    });

    let addr = format!("0.0.0.0:{port}");
    let listener = match TcpListener::bind(&addr) {
        Ok(l) => l,
        Err(e) => {
            record(&format!("[sexweb.bind.err] addr={addr} err={e}"));
            return;
        }
    };
    record(&format!(
        "[sexweb.ready] http_port={port} x9_port={x9_port} cache_mb={cache_mb} coop_coep={}",
        coop_coep as u8
    ));

    for incoming in listener.incoming() {
        let Ok(stream) = incoming else { continue; };
        let st = Arc::clone(&state);
        std::thread::spawn(move || handle_http(stream, st));
    }
}
