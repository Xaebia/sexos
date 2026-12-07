// SPDX-License-Identifier: GPL-3.0-only
//! Allocation-free HTTP/1.x wire helpers shared by `sexnet` and other `no_std`
//! clients: bounded GET request serialization, status-line parsing, and header
//! terminator detection.

/// Maximum byte length scanned for an HTTP/1.x response status line.
pub const MAX_STATUS_LINE: usize = 128;

/// Parsed HTTP/1.x response status line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatusLine {
    pub status: u16,
    pub line_len: usize,
    pub version: &'static str,
}

/// Write a `GET <path> HTTP/1.1` request with `Host`, `Connection: close`, and
/// `User-Agent` headers into `out`. Returns `None` if `out` is too small.
pub fn write_get_request(
    out: &mut [u8],
    host: &[u8],
    path: &[u8],
    user_agent: &[u8],
) -> Option<usize> {
    let parts: [&[u8]; 7] = [
        b"GET ",
        path,
        b" HTTP/1.1\r\nHost: ",
        host,
        b"\r\nConnection: close\r\nUser-Agent: ",
        user_agent,
        b"\r\n\r\n",
    ];
    let needed: usize = parts.iter().map(|p| p.len()).sum();
    if needed > out.len() {
        return None;
    }
    let mut off = 0;
    for part in parts {
        out[off..off + part.len()].copy_from_slice(part);
        off += part.len();
    }
    Some(off)
}

/// Parse an HTTP/1.0 or HTTP/1.1 response status line from `buf`.
///
/// On failure, returns `(scanned_line_len, reason)` with a stable diagnostic
/// reason string suitable for serial proof markers.
pub fn parse_status_line(buf: &[u8]) -> Result<StatusLine, (usize, &'static str)> {
    if buf.is_empty() {
        return Err((0, "empty"));
    }
    let scan_cap = buf.len().min(MAX_STATUS_LINE);
    let line_end = match buf[..scan_cap].iter().position(|&b| b == b'\r' || b == b'\n') {
        Some(pos) => pos,
        None if buf.len() >= MAX_STATUS_LINE => return Err((scan_cap, "status_line_too_long")),
        None => return Err((scan_cap, "missing_line_ending")),
    };
    if line_end < 12 {
        return Err((line_end, "status_line_too_short"));
    }
    if &buf[..7] != b"HTTP/1." {
        return Err((line_end, "bad_http_prefix"));
    }
    let version = match buf[7] {
        b'0' => "HTTP/1.0",
        b'1' => "HTTP/1.1",
        _ => return Err((line_end, "unsupported_http_version")),
    };
    if buf[8] != b' ' {
        return Err((line_end, "missing_status_space"));
    }
    if !buf[9..12].iter().all(u8::is_ascii_digit) {
        return Err((line_end, "status_digits_invalid"));
    }
    if line_end > 12 && buf[12] != b' ' {
        return Err((line_end, "missing_reason_separator"));
    }
    let status = ((buf[9] - b'0') as u16) * 100
        + ((buf[10] - b'0') as u16) * 10
        + ((buf[11] - b'0') as u16);
    Ok(StatusLine { status, line_len: line_end, version })
}

/// Return the byte offset immediately following the first `\r\n\r\n` header
/// terminator in `buf`, if present.
pub fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|i| i + 4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_get_request_matches_exact_wire_bytes_and_checks_capacity() {
        let mut buf = [0u8; 192];
        let n = write_get_request(&mut buf, b"example.com", b"/", b"sexnet/phase-i").unwrap();
        assert_eq!(
            &buf[..n],
            b"GET / HTTP/1.1\r\nHost: example.com\r\nConnection: close\r\nUser-Agent: sexnet/phase-i\r\n\r\n"
        );
        let mut tiny = [0u8; 16];
        assert_eq!(write_get_request(&mut tiny, b"example.com", b"/", b"sexnet/phase-i"), None);
    }

    #[test]
    fn parse_status_line_accepts_http10_and_http11_with_or_without_reason() {
        assert_eq!(
            parse_status_line(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"),
            Ok(StatusLine { status: 200, line_len: 15, version: "HTTP/1.1" })
        );
        assert_eq!(
            parse_status_line(b"HTTP/1.0 404\n"),
            Ok(StatusLine { status: 404, line_len: 12, version: "HTTP/1.0" })
        );
    }

    #[test]
    fn parse_status_line_preserves_all_rejection_reasons() {
        assert_eq!(parse_status_line(b""), Err((0, "empty")));
        assert_eq!(parse_status_line(b"HTTP/1.1 200 OK"), Err((15, "missing_line_ending")));
        assert_eq!(parse_status_line(&[b'A'; 128]), Err((128, "status_line_too_long")));
        assert_eq!(parse_status_line(b"HTTP/1.1 20\r\n"), Err((11, "status_line_too_short")));
        assert_eq!(parse_status_line(b"HTTP/2.0 200 OK\r\n"), Err((15, "bad_http_prefix")));
        assert_eq!(parse_status_line(b"HTTP/1.9 200 OK\r\n"), Err((15, "unsupported_http_version")));
        assert_eq!(parse_status_line(b"HTTP/1.1X200 OK\r\n"), Err((15, "missing_status_space")));
        assert_eq!(parse_status_line(b"HTTP/1.1 20X OK\r\n"), Err((15, "status_digits_invalid")));
        assert_eq!(parse_status_line(b"HTTP/1.1 200OK\r\n"), Err((14, "missing_reason_separator")));
    }

    #[test]
    fn find_header_end_locates_body_start() {
        let resp = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello";
        let start = find_header_end(resp).unwrap();
        assert_eq!(&resp[start..], b"hello");
        assert_eq!(find_header_end(b"HTTP/1.1 200 OK\r\n"), None);
    }
}
