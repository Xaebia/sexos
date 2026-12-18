// SPDX-License-Identifier: GPL-3.0-only
//! Unified watch-progress / resume persistence shared by Qupid and BrootLite.
//! Stored as `ms<TAB>key` lines (newest first), ignoring positions within 3 seconds
//! of either end so finished or barely-started items start fresh.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use sex_app::{files, Window};

/// Shared resume filename in the program's data directory.
pub const RESUME_FILE: &[u8] = b"qupid-resume.txt";
const RESUME_MAX: usize = 64;
const RESUME_EDGE_MS: u64 = 3000;

/// Look up saved playback position (in ms) for `key` (URL or file path).
pub fn load(window: &mut Window, key: &str) -> u64 {
    let mut buf = [0u8; 8192];
    let Ok(n) = files::read(window, RESUME_FILE, &mut buf) else {
        return 0;
    };
    parse_position(&buf[..n], key)
}

/// Pure parser (host-testable) for `ms<TAB>key` resume table.
pub fn parse_position(bytes: &[u8], key: &str) -> u64 {
    let Ok(text) = core::str::from_utf8(bytes) else {
        return 0;
    };
    for line in text.lines() {
        if let Some((ms_str, k)) = line.split_once('\t') {
            if k == key {
                return ms_str.parse().unwrap_or(0);
            }
        }
    }
    0
}

/// Save (or clear if near start/end) the playback position for `key`.
pub fn save(window: &mut Window, key: &str, at_ms: u64, duration_ms: u64) {
    let mut buf = [0u8; 8192];
    let n = files::read(window, RESUME_FILE, &mut buf).unwrap_or(0);
    let updated = update_table(&buf[..n], key, at_ms, duration_ms);
    let _ = files::write(window, RESUME_FILE, updated.as_bytes());
}

/// Pure table updater (host-testable).
pub fn update_table(existing: &[u8], key: &str, at_ms: u64, duration_ms: u64) -> String {
    let keep = at_ms >= RESUME_EDGE_MS
        && (duration_ms == 0 || at_ms + RESUME_EDGE_MS < duration_ms);
    let mut lines: Vec<String> = Vec::new();
    if keep {
        lines.push(format!("{}\t{}", at_ms, key));
    }
    if let Ok(text) = core::str::from_utf8(existing) {
        for line in text.lines() {
            if lines.len() >= RESUME_MAX {
                break;
            }
            if let Some((_, k)) = line.split_once('\t') {
                if k != key {
                    lines.push(String::from(line));
                }
            }
        }
    }
    let mut out = String::new();
    for line in lines {
        out.push_str(&line);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_edge_trim() {
        let t1 = update_table(b"", "https://example.com/a.mp4", 45_000, 120_000);
        assert_eq!(parse_position(t1.as_bytes(), "https://example.com/a.mp4"), 45_000);
        // Near end clears entry.
        let t2 = update_table(t1.as_bytes(), "https://example.com/a.mp4", 118_500, 120_000);
        assert_eq!(parse_position(t2.as_bytes(), "https://example.com/a.mp4"), 0);
        // Near start clears entry.
        let t3 = update_table(t1.as_bytes(), "https://example.com/a.mp4", 1_500, 120_000);
        assert_eq!(parse_position(t3.as_bytes(), "https://example.com/a.mp4"), 0);
    }
}
