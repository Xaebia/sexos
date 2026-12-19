// SPDX-License-Identifier: GPL-3.0-only
//! MIME types and caching policy tuned for Three.js, WebGPU, WASM, and xmetaspace assets.

pub fn mime_for_path(path: &str) -> &'static str {
    let ext = match path.rsplit('.').next() {
        Some(e) if e.len() < path.len() => e,
        _ => return "application/octet-stream",
    };
    match ext.to_ascii_lowercase().as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" | "map" => "application/json; charset=utf-8",
        "wasm" => "application/wasm",
        "glb" => "model/gltf-binary",
        "gltf" => "model/gltf+json",
        "ktx2" => "image/ktx2",
        "hdr" => "image/vnd.radiance",
        "exr" => "image/x-exr",
        "wgsl" | "glsl" | "vert" | "frag" => "text/plain; charset=utf-8",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "avif" => "image/avif",
        "gif" => "image/gif",
        "svg" => "image/svg+xml",
        "ico" => "image/x-icon",
        "mp3" => "audio/mpeg",
        "ogg" => "audio/ogg",
        "wav" => "audio/wav",
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "ttf" => "font/ttf",
        "txt" | "md" => "text/plain; charset=utf-8",
        "xml" => "application/xml; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// Aggressive browser caching for static binary/hashed game assets; revalidate HTML.
pub fn cache_control_for_path(path: &str) -> &'static str {
    if path.ends_with(".html") || path.ends_with(".htm") || path == "/" {
        "public, max-age=0, must-revalidate"
    } else if path.ends_with(".wasm")
        || path.ends_with(".glb")
        || path.ends_with(".ktx2")
        || path.ends_with(".woff2")
    {
        "public, max-age=86400, immutable"
    } else {
        "public, max-age=3600"
    }
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decode one pass of URL percent-encoding while rejecting malformed `%` sequences,
/// double-encoding (`%25`), encoded slashes (`%2f`), backslashes (`\` / `%5c`), and
/// NUL/control bytes.
fn decode_url_path_strict(raw_path: &str) -> Option<String> {
    let bytes = raw_path.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x20 || b == 0x7f || b == b'\\' {
            return None;
        }
        if b == b'%' {
            let hi = hex_val(*bytes.get(i + 1)?)?;
            let lo = hex_val(*bytes.get(i + 2)?)?;
            let decoded = (hi << 4) | lo;
            if decoded < 0x20
                || decoded == 0x7f
                || decoded == b'%'
                || decoded == b'/'
                || decoded == b'\\'
            {
                return None;
            }
            out.push(decoded);
            i += 3;
        } else {
            out.push(b);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// Clean a URL path into a safe relative path without leading `/`, traversal (`..`, `.`,
/// `%2e%2e`, `%252e%252e`, `\`), or SexOS `/system/` access.
/// Returns `None` on invalid/escaping paths.
pub fn sanitize_path(raw: &str) -> Option<String> {
    let no_frag = raw.split('#').next().unwrap_or(raw);
    let path = no_frag.split('?').next().unwrap_or(no_frag);
    if !path.starts_with('/') || path.starts_with("//") {
        return None;
    }
    let decoded = decode_url_path_strict(path)?;
    let mut parts: Vec<&str> = Vec::new();
    for seg in decoded.split('/') {
        if seg.is_empty() {
            continue;
        }
        if seg == "." || seg == ".." {
            return None;
        }
        parts.push(seg);
    }
    if parts
        .first()
        .is_some_and(|first| first.eq_ignore_ascii_case("system"))
    {
        return None;
    }
    if parts.is_empty() {
        Some("index.html".to_string())
    } else {
        Some(parts.join("/"))
    }
}
