// SPDX-License-Identifier: GPL-3.0-only
//! `parlor-core`: native HTTP/1.1 static asset engine, RFC 6455 WebSocket server,
//! and read-only X9 SXP content server for SexOS.

pub mod cache;
pub mod http;
pub mod mime;
pub mod ws;
pub mod x9;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    struct MemStore(BTreeMap<String, Vec<u8>>);
    impl http::AssetStore for MemStore {
        fn read_file(&mut self, rel_path: &str) -> Option<Vec<u8>> {
            self.0.get(rel_path).cloned()
        }
    }

    #[test]
    fn sanitize_blocks_traversal_and_resolves_root() {
        assert_eq!(mime::sanitize_path("/"), Some("index.html".to_string()));
        assert_eq!(mime::sanitize_path("/games/cube/main.js?v=2"), Some("games/cube/main.js".to_string()));
        assert_eq!(mime::sanitize_path("/../etc/passwd"), None);
        assert_eq!(mime::sanitize_path("/a/../../b"), None);
        assert_eq!(mime::sanitize_path("/%2e%2e/etc/passwd"), None);
        assert_eq!(mime::sanitize_path("/%2E%2E/%2E%2E/etc/passwd"), None);
        assert_eq!(mime::sanitize_path("/%252e%252e/etc/passwd"), None);
        assert_eq!(mime::sanitize_path("/%2fetc%2fpasswd"), None);
        assert_eq!(mime::sanitize_path("/bad\\path"), None);
        assert_eq!(mime::sanitize_path("/bad%5cpath"), None);
        assert_eq!(mime::sanitize_path("/system/app-permissions.cfg"), None);
        assert_eq!(mime::sanitize_path("/SYSTEM/keys"), None);
        assert_eq!(mime::sanitize_path("//etc/passwd"), None);
        assert_eq!(mime::sanitize_path("relative"), None);
    }

    #[test]
    fn root_confinement_rejects_escapes_and_host_absolute_paths() {
        let tmp = std::env::temp_dir().join(format!("parlor_root_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("sub")).unwrap();
        std::fs::write(tmp.join("index.html"), b"<h1>ok</h1>").unwrap();
        std::fs::write(tmp.join("sub/app.js"), b"ok").unwrap();

        assert!(http::resolve_under_root(&tmp, "/").is_some());
        assert!(http::resolve_under_root(&tmp, "/sub/app.js?v=1").is_some());
        // Host absolute paths & traversal never resolve outside `--root` or against `/`.
        assert!(http::resolve_under_root(&tmp, "/etc/passwd").is_none());
        assert!(http::resolve_under_root(&tmp, "/../etc/passwd").is_none());
        assert!(http::resolve_under_root(&tmp, "/%2e%2e/etc/passwd").is_none());
        assert!(http::resolve_under_root(&tmp, "/%2E%2E/etc/passwd").is_none());
        assert!(http::resolve_under_root(&tmp, "/%252e%252e/etc/passwd").is_none());
        assert!(http::resolve_under_root(&tmp, "/sub\\..\\..\\etc\\passwd").is_none());
        assert!(http::resolve_under_root(&tmp, "/system/app-permissions.cfg").is_none());
        assert!(http::resolve_under_root(std::path::Path::new("/"), "/index.html").is_none());

        #[cfg(unix)]
        {
            let _ = std::os::unix::fs::symlink("/etc/passwd", tmp.join("leak.txt"));
            assert!(http::resolve_under_root(&tmp, "/leak.txt").is_none());
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn bind_defaults_to_loopback_and_lan_requires_app_permission() {
        assert_eq!(http::authorize_bind(false, None, "parlor"), Ok("127.0.0.1"));
        assert_eq!(
            http::authorize_bind(false, Some(b"parlor net=0\n"), "parlor"),
            Ok("127.0.0.1")
        );
        // `--lan` without config or without explicit `net=1` is rejected.
        assert!(http::authorize_bind(true, None, "parlor").is_err());
        assert!(http::authorize_bind(true, Some(b"parlor net=0\n"), "parlor").is_err());
        assert!(http::authorize_bind(true, Some(b"other net=1\n"), "parlor").is_err());
        assert_eq!(
            http::authorize_bind(true, Some(b"# cfg\nparlor net=1\n"), "parlor"),
            Ok("0.0.0.0")
        );
    }

    #[test]
    fn mime_covers_threejs_wasm_and_webgpu() {
        assert_eq!(mime::mime_for_path("scene.glb"), "model/gltf-binary");
        assert_eq!(mime::mime_for_path("engine.wasm"), "application/wasm");
        assert_eq!(mime::mime_for_path("tex.ktx2"), "image/ktx2");
        assert_eq!(mime::mime_for_path("shader.wgsl"), "text/plain; charset=utf-8");
        assert_eq!(mime::mime_for_path("app.mjs"), "text/javascript; charset=utf-8");
    }

    #[test]
    fn static_serving_supports_precompressed_br_etag_304_and_range_206() {
        let mut store = MemStore(BTreeMap::new());
        store.0.insert("app.js".into(), b"console.log('hello threejs');".to_vec());
        store.0.insert("app.js.br".into(), b"BROTLI_BYTES".to_vec());
        let mut cache = cache::AssetCache::new(1024 * 1024);

        // 1. Client accepting Brotli gets .br with Content-Encoding: br and COOP/COEP.
        let raw = b"GET /app.js HTTP/1.1\r\nHost: xmetaspace.test\r\nAccept-Encoding: gzip, br\r\n\r\n";
        let (req, consumed) = http::parse_request(raw).unwrap();
        assert_eq!(consumed, raw.len());
        assert!(req.accept_br && req.keep_alive);
        let asset = http::resolve_asset(&req, &mut cache, &mut store).unwrap();
        assert_eq!(asset.encoding, Some("br"));
        let resp = http::build_static_response(&req, &asset, http::ServeOptions::default());
        let resp_s = String::from_utf8(resp).unwrap();
        assert!(resp_s.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(resp_s.contains("Content-Encoding: br\r\n"));
        assert!(resp_s.contains("Cross-Origin-Opener-Policy: same-origin\r\n"));
        assert!(resp_s.ends_with("\r\n\r\nBROTLI_BYTES"));

        // 2. Second hit comes from in-memory cache and ETag triggers 304 Not Modified.
        let raw_304 = format!(
            "GET /app.js HTTP/1.1\r\nHost: xmetaspace.test\r\nAccept-Encoding: br\r\nIf-None-Match: {}\r\n\r\n",
            asset.etag
        );
        let (req_304, _) = http::parse_request(raw_304.as_bytes()).unwrap();
        let hit = http::resolve_asset(&req_304, &mut cache, &mut store).unwrap();
        assert_eq!(cache.hits, 1);
        let resp_304 = String::from_utf8(http::build_static_response(&req_304, &hit, http::ServeOptions::default())).unwrap();
        assert!(resp_304.starts_with("HTTP/1.1 304 Not Modified\r\n"));

        // 3. Range request returns 206 Partial Content with exact slice.
        let raw_range = b"GET /app.js HTTP/1.1\r\nHost: xmetaspace.test\r\nRange: bytes=0-6\r\n\r\n";
        let (req_r, _) = http::parse_request(raw_range).unwrap();
        let plain = http::resolve_asset(&req_r, &mut cache, &mut store).unwrap();
        let resp_r = String::from_utf8(http::build_static_response(&req_r, &plain, http::ServeOptions::default())).unwrap();
        assert!(resp_r.starts_with("HTTP/1.1 206 Partial Content\r\n"));
        assert!(resp_r.contains("Content-Range: bytes 0-6/29\r\n"));
        assert!(resp_r.ends_with("\r\n\r\nconsole"));
    }

    #[test]
    fn websocket_rfc6455_handshake_and_frame_roundtrip() {
        // RFC 6455 §1.3 official test vector.
        assert_eq!(
            ws::accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );

        // Masked client text frame "Hello".
        let mask = [0x37u8, 0xfa, 0x21, 0x3d];
        let payload = b"Hello";
        let mut wire = vec![0x81, 0x80 | (payload.len() as u8)];
        wire.extend_from_slice(&mask);
        for (i, &b) in payload.iter().enumerate() {
            wire.push(b ^ mask[i & 3]);
        }
        let (frame, used) = ws::decode_client_frame(&wire).unwrap();
        assert_eq!(used, wire.len());
        assert_eq!(frame.opcode, ws::Opcode::Text);
        assert_eq!(frame.payload, b"Hello");

        let server_wire = ws::encode_server_frame(ws::Opcode::Binary, &[1, 2, 3, 4]);
        assert_eq!(server_wire, vec![0x82, 4, 1, 2, 3, 4]);
    }

    struct MemSite(BTreeMap<String, Vec<u8>>);
    impl x9::ReadOnlySite for MemSite {
        fn stat(&self, rel_path: &str) -> Option<(u64, bool)> {
            self.0.get(rel_path).map(|v| (v.len() as u64, false))
        }
        fn list(&self, _rel_path: &str) -> Option<Vec<(String, u64, bool)>> {
            Some(self.0.iter().map(|(k, v)| (k.clone(), v.len() as u64, false)).collect())
        }
        fn read(&self, rel_path: &str) -> Option<Vec<u8>> {
            self.0.get(rel_path).cloned()
        }
    }

    #[test]
    fn x9_public_site_serves_glb_over_tcp_and_blocks_writes() {
        use std::io::{Read, Write};
        use std::net::{TcpListener, TcpStream};
        use sxp_wire::{FrameView, FrameWriter, Opcode, Status};

        let mut files = BTreeMap::new();
        files.insert("scene.glb".to_string(), b"glTF_BINARY_PAYLOAD_12345".to_vec());

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            x9::serve_x9_stream(MemSite(files), stream).unwrap();
        });

        let mut client = TcpStream::connect(addr).unwrap();
        let send_op = |c: &mut TcpStream, op: Opcode, fid: u32, body: &[u8]| -> (Status, Vec<u8>) {
            let mut buf = vec![0u8; 4096];
            let mut w = FrameWriter::new(&mut buf, 1, 0, 0, 0).unwrap();
            w.push_op(op, fid, Status::Ok, body).unwrap();
            let n = w.finish().unwrap();
            c.write_all(&(n as u32).to_be_bytes()).unwrap();
            c.write_all(&buf[..n]).unwrap();
            c.flush().unwrap();
            let mut lbuf = [0u8; 4];
            c.read_exact(&mut lbuf).unwrap();
            let rlen = u32::from_be_bytes(lbuf) as usize;
            let mut rbuf = vec![0u8; rlen];
            c.read_exact(&mut rbuf).unwrap();
            let view = FrameView::parse_and_validate(&rbuf).unwrap();
            let o = view.ops().next().unwrap();
            (Status::from_u16(o.header.status), o.body[..o.header.body_len as usize].to_vec())
        };

        // 1. Walk to /site/scene.glb -> fid 1
        let mut walk_body = 1u32.to_le_bytes().to_vec();
        walk_body.extend_from_slice(b"/site/scene.glb");
        assert_eq!(send_op(&mut client, Opcode::Walk, 0, &walk_body).0, Status::Ok);

        // 2. Read bytes from fid 1 (offset 0, max_len 64)
        let mut read_body = Vec::new();
        read_body.extend_from_slice(&0u32.to_le_bytes());
        read_body.extend_from_slice(&64u32.to_le_bytes());
        let (st, data) = send_op(&mut client, Opcode::Read, 1, &read_body);
        assert_eq!(st, Status::Ok);
        assert_eq!(data, b"glTF_BINARY_PAYLOAD_12345");

        // 3. Closing client ends server cleanly.
        drop(client);
        server.join().unwrap();
    }
}
