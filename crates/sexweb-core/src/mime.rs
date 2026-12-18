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

/// Clean a URL path into a safe relative path without leading `/` or `..` traversal.
/// Returns `None` on invalid/escaping paths.
pub fn sanitize_path(raw: &str) -> Option<String> {
    let path = raw.split('?').next().unwrap_or(raw);
    if !path.starts_with('/') || path.contains('\0') || path.contains('\\') {
        return None;
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return None;
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        Some("index.html".to_string())
    } else {
        Some(parts.join("/"))
    }
}
