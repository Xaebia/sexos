// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! `ipp://`, `ipps://`, `http://` and `https://` addresses.
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Url {
    pub scheme: String,
    pub host: String,
    pub port: u16,
    /// Starts with `/`.
    pub path: String,
}

fn is_valid_host_char(b: u8) -> bool {
    b.is_ascii_graphic() && !matches!(b, b'/' | b'?' | b'#' | b'@' | b'\\' | b'[' | b']' | b':')
}

fn is_valid_ipv6_char(b: u8) -> bool {
    b.is_ascii_hexdigit() || matches!(b, b':' | b'.')
}

fn is_valid_path_char(b: u8) -> bool {
    b > 0x20 && b < 0x7F && b != b'#'
}

fn parse_port(p: &str) -> Option<u16> {
    if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    p.parse::<u16>().ok().filter(|&port| port != 0)
}

fn has_control_or_ws(s: &str) -> bool {
    s.bytes().any(|b| b <= 0x20 || b >= 0x7F)
}

fn normalize_abs_path(raw: &str) -> Option<String> {
    if !raw.starts_with('/') || !raw.bytes().all(is_valid_path_char) {
        return None;
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in raw.split('/') {
        match seg {
            "" | "." => {}
            ".." => { parts.pop()?; }
            s => parts.push(s),
        }
    }
    if parts.is_empty() {
        Some(String::from("/"))
    } else {
        Some(format!("/{}", parts.join("/")))
    }
}

impl Url {
    pub fn parse(s: &str) -> Option<Url> {
        if has_control_or_ws(s) { return None; }
        let (scheme, rest) = s.split_once("://")?;
        let scheme = scheme.to_ascii_lowercase();
        let default = match scheme.as_str() { "ipp" => 631, "ipps" => 631, "http" => 80, "https" => 443, _ => return None };
        let (authority, path) = match rest.find('/') { Some(i) => (&rest[..i], &rest[i..]), None => (rest, "/") };
        if authority.is_empty() || authority.contains('@') || authority.contains('?') || authority.contains('#') {
            return None;
        }
        let (host, port) = if let Some(v6) = authority.strip_prefix('[') {
            let (h, after) = v6.split_once(']')?;
            if h.is_empty() || !h.contains(':') || !h.bytes().all(is_valid_ipv6_char) {
                return None;
            }
            let port = if after.is_empty() {
                None
            } else {
                Some(after.strip_prefix(':')?)
            };
            (h, port)
        } else {
            let (h, p) = match authority.rsplit_once(':') { Some((h, p)) => (h, Some(p)), None => (authority, None) };
            if h.is_empty() || !h.bytes().all(is_valid_host_char) {
                return None;
            }
            (h, p)
        };
        let port = match port { Some(p) => parse_port(p)?, None => default };
        let norm_path = normalize_abs_path(path)?;
        Some(Url { scheme, host: host.to_string(), port, path: norm_path })
    }

    /// Whether the transport is TLS (ipps/https): not spoken by Needle yet.
    pub fn tls(&self) -> bool { self.scheme == "ipps" || self.scheme == "https" }

    /// The `Host:` header value.
    pub fn host_header(&self) -> String {
        let h = if self.host.contains(':') { format!("[{}]", self.host) } else { self.host.clone() };
        format!("{h}:{}", self.port)
    }

    /// A path or same-origin URL from a `Location:` header, against this URL.
    /// Rejects cross-origin redirects (SSRF), control/CRLF injection, and escaping `..` traversal.
    pub fn join(&self, location: &str) -> Option<Url> {
        if location.is_empty() || has_control_or_ws(location) || location.starts_with("//") {
            return None;
        }
        if location.contains("://") {
            let target = Url::parse(location)?;
            if target.scheme != self.scheme
                || !target.host.eq_ignore_ascii_case(&self.host)
                || target.port != self.port
            {
                return None;
            }
            return Some(target);
        }
        if !location.bytes().all(is_valid_path_char) {
            return None;
        }
        let raw_path = if location.starts_with('/') {
            location.to_string()
        } else {
            let base = if self.path.starts_with('/') {
                &self.path[..self.path.rfind('/').map_or(1, |i| i + 1)]
            } else {
                "/"
            };
            format!("{base}{location}")
        };
        let path = normalize_abs_path(&raw_path)?;
        Some(Url { path, ..self.clone() })
    }
}

impl core::fmt::Display for Url {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}://{}{}", self.scheme, self.host_header(), self.path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parse_and_join() {
        let u = Url::parse("ipp://10.0.2.2:8631/ipp/print").unwrap();
        assert_eq!((u.host.as_str(), u.port, u.path.as_str()), ("10.0.2.2", 8631, "/ipp/print"));
        assert_eq!(Url::parse("ipp://printer.local").unwrap().port, 631);
        let v6 = Url::parse("http://[fd00::1]:80/eSCL").unwrap();
        assert_eq!(v6.host, "fd00::1");
        assert_eq!(v6.host_header(), "[fd00::1]:80");
        let e = Url::parse("http://h:9/eSCL").unwrap();
        assert_eq!(e.join("/eSCL/ScanJobs/1").unwrap().path, "/eSCL/ScanJobs/1");
        assert_eq!(e.join("http://h:9/eSCL/ScanJobs/2").unwrap().path, "/eSCL/ScanJobs/2");
        assert_eq!(e.join("http://H:9/eSCL/ScanJobs/3").unwrap().path, "/eSCL/ScanJobs/3");
        assert!(Url::parse("ftp://x/").is_none());
    }

    #[test]
    fn rejects_ssrf_redirects_traversal_and_crlf_injection() {
        let base = Url::parse("http://scanner.local:80/eSCL").unwrap();
        // Cross-origin SSRF attempts must be rejected.
        assert!(base.join("http://127.0.0.1:8080/admin").is_none());
        assert!(base.join("http://scanner.local:81/eSCL/ScanJobs/1").is_none());
        assert!(base.join("https://scanner.local:80/eSCL/ScanJobs/1").is_none());
        assert!(base.join("//127.0.0.1/eSCL/ScanJobs/1").is_none());
        // Escaping traversal above root must be rejected; bounded dot segments normalized.
        assert!(base.join("/eSCL/../../etc/passwd").is_none());
        assert_eq!(base.join("/eSCL/ScanJobs/../ScanJobs/1").unwrap().path, "/eSCL/ScanJobs/1");
        // CRLF / whitespace / NUL header injection rejected in parse & join.
        assert!(Url::parse("ipp://printer.local:631/ipp/print\r\nEvil: 1").is_none());
        assert!(Url::parse("ipp://printer.local\nHost: evil:631/ipp/print").is_none());
        assert!(Url::parse("http://printer.local:80/a b").is_none());
        assert!(base.join("/eSCL/ScanJobs/1\r\nX-Injected: yes").is_none());
    }
}
