// SPDX-License-Identifier: GPL-3.0-only
//! Minimal `#![no_std]` HTTP request/response abstractions and zero-copy stream
//! descriptors shared by all `sex-media-srv` protocol routers.

use crate::catalog::FileLendRef;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Get,
    Post,
    Patch,
    Put,
    Delete,
    Head,
}

/// Incoming HTTP request routed to `sex-media-srv` (e.g. from `sex-edge` over `sex-io-ring`).
#[derive(Clone, Debug)]
pub struct HttpRequest {
    pub method: Method,
    /// Path without query string (e.g. `/Users/1/Items`).
    pub path: String,
    /// Raw query string without leading `?`.
    pub query: String,
    /// Lowercased or raw `(name, value)` headers.
    pub headers: Vec<(String, String)>,
    /// Request body bytes (empty for GET/DELETE).
    pub body: Vec<u8>,
    /// Current wall-clock Unix epoch in seconds (supplied by the host runtime).
    pub now_epoch: u64,
}

impl HttpRequest {
    pub fn get(path: impl Into<String>) -> Self {
        Self::from_path_and_query(Method::Get, path.into())
    }

    pub fn post(path: impl Into<String>, body: impl Into<Vec<u8>>) -> Self {
        let mut r = Self::from_path_and_query(Method::Post, path.into());
        r.body = body.into();
        r
    }

    pub fn patch(path: impl Into<String>, body: impl Into<Vec<u8>>) -> Self {
        let mut r = Self::from_path_and_query(Method::Patch, path.into());
        r.body = body.into();
        r
    }

    pub fn delete(path: impl Into<String>) -> Self {
        Self::from_path_and_query(Method::Delete, path.into())
    }

    fn from_path_and_query(method: Method, full: String) -> Self {
        let (path, query) = match full.split_once('?') {
            Some((p, q)) => (String::from(p), String::from(q)),
            None => (full, String::new()),
        };
        Self {
            method,
            path,
            query,
            headers: Vec::new(),
            body: Vec::new(),
            now_epoch: 0,
        }
    }

    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    pub fn with_now(mut self, epoch: u64) -> Self {
        self.now_epoch = epoch;
        self
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn query_param(&self, key: &str) -> Option<String> {
        if self.query.is_empty() {
            return None;
        }
        for pair in self.query.split('&') {
            if pair.is_empty() {
                continue;
            }
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            if k.eq_ignore_ascii_case(key) {
                return Some(percent_decode(v));
            }
        }
        None
    }

    pub fn query_u64(&self, key: &str) -> Option<u64> {
        self.query_param(key)?.parse::<u64>().ok()
    }

    pub fn query_u32(&self, key: &str) -> Option<u32> {
        self.query_param(key)?.parse::<u32>().ok()
    }

    pub fn query_bool(&self, key: &str) -> Option<bool> {
        let v = self.query_param(key)?;
        if v.eq_ignore_ascii_case("true") || v == "1" {
            Some(true)
        } else if v.eq_ignore_ascii_case("false") || v == "0" {
            Some(false)
        } else {
            None
        }
    }

    pub fn body_str(&self) -> &str {
        core::str::from_utf8(&self.body).unwrap_or("")
    }

    /// Extract bearer/token auth from `Authorization`, `X-Emby-Token`, or `api_key` query param.
    pub fn auth_token(&self) -> Option<String> {
        if let Some(t) = self.header("X-Emby-Token") {
            return Some(String::from(t.trim()));
        }
        if let Some(auth) = self.header("Authorization") {
            if let Some(rest) = auth.strip_prefix("Bearer ").or_else(|| auth.strip_prefix("bearer ")) {
                return Some(String::from(rest.trim()));
            }
            // Jellyfin MediaBrowser header: `MediaBrowser ..., Token="abc"`
            if let Some(idx) = auth.find("Token=\"") {
                let tail = &auth[idx + 7..];
                if let Some(end) = tail.find('"') {
                    return Some(String::from(&tail[..end]));
                }
            }
        }
        self.query_param("api_key").or_else(|| self.query_param("token"))
    }
}

/// Hardware acceleration backend available on the host node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HwAccelBackend {
    /// Pure CPU software transcode fallback.
    Software,
    /// Intel QuickSync / VAAPI (e.g. `zima` i5-1235U).
    IntelQuickSyncVaapi,
    /// NVIDIA NVDEC/NVENC (`sex-gpu-nv`).
    NvidiaNvdecNvenc,
}

impl HwAccelBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            HwAccelBackend::Software => "software",
            HwAccelBackend::IntelQuickSyncVaapi => "vaapi-qsv",
            HwAccelBackend::NvidiaNvdecNvenc => "nvdec-nvenc",
        }
    }
}

/// Zero-copy stream or transcode pipeline descriptor returned by streaming endpoints.
/// The host runtime (`sex-edge` + `sex-io-ring` + `sex-codecs`) executes this directly
/// without duplicating media payloads in `sex-media-srv`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamDescriptor {
    /// Zero-copy direct file lend (no transcode, no RAM duplication).
    DirectFile(FileLendRef),
    /// HLS MPEG-TS / fMP4 segment pipeline descriptor.
    HlsSegment {
        source: FileLendRef,
        segment_index: u32,
        start_ms: u64,
        duration_ms: u64,
        hw_accel: HwAccelBackend,
        remux_only: bool,
        video_codec: &'static str,
        audio_codec: &'static str,
        target_height: u32,
        target_bitrate_kbps: u32,
    },
    /// Audio stream with optional bitrate/codec transcode (OpenSubsonic `/rest/stream`).
    AudioTranscode {
        source: FileLendRef,
        target_format: String,
        target_bitrate_kbps: u32,
    },
    /// Live IPTV stream proxy bound to an active HDHomeRun tuner lease.
    LiveIptv {
        lease_id: u64,
        tuner_index: u32,
        channel_id: String,
        upstream_url: String,
    },
}

/// Response payload: either buffered control-plane bytes (JSON/M3U8) or a zero-copy data-plane handle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResponseBody {
    Empty,
    Bytes(Vec<u8>),
    Stream(StreamDescriptor),
}

impl ResponseBody {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            ResponseBody::Bytes(b) => core::str::from_utf8(b).ok(),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpResponse {
    pub status: u16,
    pub content_type: &'static str,
    pub headers: Vec<(String, String)>,
    pub body: ResponseBody,
}

impl HttpResponse {
    pub fn json(status: u16, body: String) -> Self {
        Self {
            status,
            content_type: "application/json; charset=utf-8",
            headers: Vec::new(),
            body: ResponseBody::Bytes(body.into_bytes()),
        }
    }

    pub fn text(status: u16, content_type: &'static str, body: String) -> Self {
        Self {
            status,
            content_type,
            headers: Vec::new(),
            body: ResponseBody::Bytes(body.into_bytes()),
        }
    }

    pub fn no_content() -> Self {
        Self {
            status: 204,
            content_type: "text/plain",
            headers: Vec::new(),
            body: ResponseBody::Empty,
        }
    }

    pub fn stream(content_type: &'static str, desc: StreamDescriptor) -> Self {
        Self {
            status: 200,
            content_type,
            headers: Vec::new(),
            body: ResponseBody::Stream(desc),
        }
    }

    pub fn not_found(msg: &str) -> Self {
        let mut j = crate::json::JsonBuf::new();
        j.begin_object();
        j.field_str("error", msg);
        j.end_object();
        Self::json(404, j.into_string())
    }

    pub fn bad_request(msg: &str) -> Self {
        let mut j = crate::json::JsonBuf::new();
        j.begin_object();
        j.field_str("error", msg);
        j.end_object();
        Self::json(400, j.into_string())
    }

    pub fn unauthorized(msg: &str) -> Self {
        let mut j = crate::json::JsonBuf::new();
        j.begin_object();
        j.field_str("error", msg);
        j.end_object();
        Self::json(401, j.into_string())
    }

    pub fn forbidden(msg: &str) -> Self {
        let mut j = crate::json::JsonBuf::new();
        j.begin_object();
        j.field_str("error", msg);
        j.end_object();
        Self::json(403, j.into_string())
    }

    pub fn service_unavailable(msg: &str) -> Self {
        let mut j = crate::json::JsonBuf::new();
        j.begin_object();
        j.field_str("error", msg);
        j.end_object();
        Self::json(503, j.into_string())
    }

    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    pub fn body_str(&self) -> Option<&str> {
        self.body.as_str()
    }
}

/// Server identity and runtime configuration.
#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub server_id: String,
    pub server_name: String,
    pub base_url: String,
    pub version: &'static str,
    pub hw_accel: HwAccelBackend,
    pub max_transcode_bitrate_kbps: u32,
    pub hls_segment_secs: u32,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            server_id: String::from("sexos-media-0001"),
            server_name: String::from("SexOS Media Engine"),
            base_url: String::from("http://zima.local:8096"),
            version: "10.9.11-sexos",
            hw_accel: HwAccelBackend::IntelQuickSyncVaapi,
            max_transcode_bitrate_kbps: 20_000,
            hls_segment_secs: 6,
        }
    }
}

/// Decode `%XX` and `+` in URL query parameters.
pub fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        if b[i] == b'%' && i + 2 < b.len() {
            let h = (b[i + 1] as char).to_digit(16);
            let l = (b[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (h, l) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}
