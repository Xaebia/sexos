// SPDX-License-Identifier: GPL-3.0-only
//! `ipp://`, `ipps://`, `http://` and `https://` addresses.
use alloc::format;
use alloc::string::{String, ToString};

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

impl Url {
    pub fn parse(s: &str) -> Option<Url> {
        if s.bytes().any(|b| b <= 0x20 || b >= 0x7F) {
            return None;
        }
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
        if !path.starts_with('/') || !path.bytes().all(is_valid_path_char) {
            return None;
        }
        Some(Url { scheme, host: host.to_string(), port, path: path.to_string() })
    }

    /// Whether the transport is TLS (ipps/https): not spoken by Needle yet.
    pub fn tls(&self) -> bool { self.scheme == "ipps" || self.scheme == "https" }

    /// The `Host:` header value.
    pub fn host_header(&self) -> String {
        let h = if self.host.contains(':') { format!("[{}]", self.host) } else { self.host.clone() };
        format!("{h}:{}", self.port)
    }

    /// A path or absolute URL from a `Location:` header, against this URL.
    pub fn join(&self, location: &str) -> Option<Url> {
        if location.is_empty() || location.bytes().any(|b| b <= 0x20 || b >= 0x7F) {
            return None;
        }
        if location.contains("://") { return Url::parse(location); }
        if location.starts_with("//") || !location.bytes().all(is_valid_path_char) {
            return None;
        }
        let path = if location.starts_with('/') {
            location.to_string()
        } else {
            let base = if self.path.starts_with('/') {
                &self.path[..self.path.rfind('/').map_or(1, |i| i + 1)]
            } else {
                "/"
            };
            format!("{base}{location}")
        };
        if !path.starts_with('/') || !path.bytes().all(is_valid_path_char) {
            return None;
        }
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
        assert!(Url::parse("ftp://x/").is_none());
    }
}
