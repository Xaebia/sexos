// SPDX-License-Identifier: GPL-3.0-only
//! Direct self-update orchestration for Settings (`apps/settings`):
//! fetches signed release metadata, verifies signature chains via `sexfiles` (`w::UPDATE`
//! confined to `/data/tatami/ota/`), streams Patchwork delta or full image with progress,
//! and surfaces trial / early-boot attempt / rollback status in the Settings UI.

#[cfg(not(test))]
extern crate alloc;

#[cfg(test)]
extern crate alloc;

use alloc::vec::Vec;

/// Confined directory inside `/data/tatami/` where Settings stages OTA artifacts.
pub const OTA_DIR: &str = "ota";
pub const OTA_INDEX_REL: &str = "ota/sexos-update.txt";
pub const OTA_SIG_REL: &str = "ota/sexos-update.sig";
pub const OTA_HSIG_REL: &str = "ota/sexos-update.hsig";
pub const OTA_HPUB_REL: &str = "ota/sexos-update.hpub";
pub const OTA_DELEGATION_REL: &str = "ota/sexos-update.delegation";
pub const OTA_QUORUM_REL: &str = "ota/sexos-update.quorum";
pub const OTA_PROGRAMS_REL: &str = "ota/sexos-programs.txt";
pub const OTA_NVGSP_REL: &str = "ota/NVGSP.PAK";
pub const OTA_DELTA_REL: &str = "ota/sexos-update.delta";
pub const OTA_IMAGE_REL: &str = "ota/sexos-boot.img";

/// Maximum bounded sizes for metadata / delta / full image artifacts.
pub const SIG_MAX_BYTES: usize = 64 * 1024;
pub const DELEGATION_MAX_BYTES: usize = 256 * 1024;
pub const IMAGE_MAX_BYTES: usize = 128 * 1024 * 1024;

/// Parsed live slot, epoch, trial, and early-boot counter state from `sex_pdx::facts::UPDATES`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrialState {
    None,
    Pending,
    Started,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UpdateFacts {
    pub installed: bool,
    pub version: u64,
    pub epoch: u64,
    pub candidate: u64,
    pub trial: TrialState,
    pub attempts: u8,
    pub threshold: usize,
}

impl UpdateFacts {
    pub const fn unknown() -> Self {
        Self {
            installed: false,
            version: 0,
            epoch: 0,
            candidate: 0,
            trial: TrialState::None,
            attempts: 0,
            threshold: 1,
        }
    }

    /// Parses `sex_pdx::facts::UPDATES` response bytes.
    pub fn parse(data: &[u8]) -> Self {
        let mut out = Self::unknown();
        for raw_line in data.split(|&b| b == b'\n') {
            let line = trim_ascii(raw_line);
            if let Some(v) = line.strip_prefix(b"slot=") {
                out.installed = v != b"none" && !v.is_empty();
            } else if let Some(v) = line.strip_prefix(b"version=") {
                if let Some(n) = parse_u64(v) { out.version = n; }
            } else if let Some(v) = line.strip_prefix(b"epoch=") {
                if let Some(n) = parse_u64(v) { out.epoch = n; }
            } else if let Some(v) = line.strip_prefix(b"candidate=") {
                if let Some(n) = parse_u64(v) { out.candidate = n; }
            } else if let Some(v) = line.strip_prefix(b"attempts=") {
                if let Some(n) = parse_u64(v) { out.attempts = n.min(255) as u8; }
            } else if let Some(v) = line.strip_prefix(b"threshold=") {
                if let Some(n) = parse_u64(v) { out.threshold = (n as usize).max(1); }
            } else if let Some(v) = line.strip_prefix(b"trial=") {
                out.trial = match v {
                    b"pending" => TrialState::Pending,
                    b"started" => TrialState::Started,
                    b"failed" => TrialState::Failed,
                    _ => TrialState::None,
                };
            }
        }
        if out.epoch == 0 {
            out.epoch = out.version;
        }
        out
    }

    /// Formats a concise human-readable rollback/trial summary into `out`, returning bytes written.
    pub fn format_status_banner(&self, out: &mut [u8]) -> usize {
        if !self.installed {
            return copy_trunc(out, b"Live boot (no installed A/B slot on disk)");
        }
        match self.trial {
            TrialState::Pending => format_simple(
                out,
                b"Update v",
                self.candidate,
                b" staged (reboot to try, ",
                self.attempts as u64,
                b" early tries)",
            ),
            TrialState::Started => format_simple(
                out,
                b"Trial v",
                self.candidate,
                b" running (fallback ready on v",
                self.version,
                b")",
            ),
            TrialState::Failed => format_simple(
                out,
                b"Rolled back to v",
                self.version,
                b" after v",
                self.candidate,
                b" failed",
            ),
            TrialState::None => format_simple(
                out,
                b"Healthy v",
                self.version,
                b" (epoch ",
                self.epoch,
                b")",
            ),
        }
    }
}

/// Optional metadata fields from `sexos-update.txt` relevant to Settings direct staging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexHints {
    pub has_delta: bool,
    pub epoch: Option<u64>,
    pub threshold: usize,
    pub has_programs_manifest: bool,
    pub has_nvgsp: bool,
    pub nvgsp_bytes: Option<u64>,
}

pub fn parse_index_hints(data: &[u8]) -> IndexHints {
    let mut hints = IndexHints {
        has_delta: false,
        epoch: None,
        threshold: 1,
        has_programs_manifest: false,
        has_nvgsp: false,
        nvgsp_bytes: None,
    };
    for raw in data.split(|&b| b == b'\n') {
        let line = trim_ascii(raw);
        if line.is_empty() || line.starts_with(b"#") {
            continue;
        }
        if line.starts_with(b"delta=") || line.starts_with(b"delta_plan_sha256=") {
            hints.has_delta = true;
        } else if let Some(v) = line.strip_prefix(b"security_epoch=").or_else(|| line.strip_prefix(b"epoch=")) {
            hints.epoch = parse_u64(v);
        } else if let Some(v) = line.strip_prefix(b"threshold=").or_else(|| line.strip_prefix(b"quorum=")) {
            if let Some(n) = parse_u64(v) {
                hints.threshold = (n as usize).max(1);
            }
        } else if line.starts_with(b"programs_sha256=") {
            hints.has_programs_manifest = true;
        } else if line.starts_with(b"nvgsp_sha256=") {
            hints.has_nvgsp = true;
        } else if let Some(v) = line.strip_prefix(b"nvgsp_bytes=") {
            hints.nvgsp_bytes = parse_u64(v);
            hints.has_nvgsp = true;
        }
    }
    hints
}

/// Planned bundle artifacts to fetch alongside `sexos-update.txt`:
/// `(remote_name, local_rel, max_bytes, required)`.
pub fn plan_bundle_artifacts(hints: IndexHints) -> Vec<(&'static str, &'static str, usize, bool)> {
    let mut list = alloc::vec![
        ("sexos-update.sig", OTA_SIG_REL, 4096, false),
        ("sexos-update.hsig", OTA_HSIG_REL, SIG_MAX_BYTES, false),
        ("sexos-update.hpub", OTA_HPUB_REL, SIG_MAX_BYTES, false),
        ("sexos-update.delegation", OTA_DELEGATION_REL, DELEGATION_MAX_BYTES, false),
        ("sexos-update.quorum", OTA_QUORUM_REL, DELEGATION_MAX_BYTES, false),
        ("sexos-programs.txt", OTA_PROGRAMS_REL, DELEGATION_MAX_BYTES, hints.has_programs_manifest),
    ];
    if hints.has_nvgsp {
        let cap = hints
            .nvgsp_bytes
            .map(|b| (b as usize).clamp(4096, IMAGE_MAX_BYTES))
            .unwrap_or(IMAGE_MAX_BYTES);
        list.push(("NVGSP.PAK", OTA_NVGSP_REL, cap, true));
    }
    list
}

/// Builds `<base_feed_dir>/<artifact>` into `out`, returning length if valid HTTP/HTTPS URL.
pub fn build_artifact_url(feed_url: &str, artifact: &str, out: &mut [u8]) -> Option<usize> {
    let trimmed = feed_url.trim();
    if !(trimmed.starts_with("https://") || trimmed.starts_with("http://")) {
        return None;
    }
    if trimmed.bytes().any(|b| b <= 0x20 || b >= 0x7F) || artifact.is_empty() {
        return None;
    }
    let dir = if let Some(stripped) = trimmed.strip_suffix("/sexos-update.txt") {
        stripped
    } else {
        trimmed.trim_end_matches('/')
    };
    let need = dir.len() + 1 + artifact.len();
    if need > out.len() {
        return None;
    }
    out[..dir.len()].copy_from_slice(dir.as_bytes());
    out[dir.len()] = b'/';
    out[dir.len() + 1..need].copy_from_slice(artifact.as_bytes());
    Some(need)
}

/// Builds the NUL-separated `paths` payload passed to `sex_app::files::update`.
pub fn build_update_paths(image_rel: Option<&str>, delta_rel: Option<&str>) -> Vec<u8> {
    let mut out = Vec::with_capacity(96);
    out.extend_from_slice(OTA_INDEX_REL.as_bytes());
    out.push(0);
    out.extend_from_slice(OTA_SIG_REL.as_bytes());
    if image_rel.is_some() || delta_rel.is_some() {
        out.push(0);
        if let Some(img) = image_rel {
            out.extend_from_slice(img.as_bytes());
        }
        if let Some(delta) = delta_rel {
            out.push(0);
            out.extend_from_slice(delta.as_bytes());
        }
    }
    out
}

/// Formats a compact download/apply progress line (`"<stage>: <done>/<total> MiB"`).
pub fn format_progress(stage: &[u8], done_bytes: u64, total_bytes: u64, out: &mut [u8]) -> usize {
    let done_mib = done_bytes / (1024 * 1024);
    let total_mib = total_bytes.div_ceil(1024 * 1024).max(1);
    format_simple(out, stage, done_mib, b"/", total_mib, b" MiB")
}

fn trim_ascii(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') { s = &s[1..]; } else { break; }
    }
    while let Some(&b) = s.last() {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') { s = &s[..s.len() - 1]; } else { break; }
    }
    s
}

fn parse_u64(s: &[u8]) -> Option<u64> {
    let s = trim_ascii(s);
    if s.is_empty() { return None; }
    let mut v = 0u64;
    for &b in s {
        if !b.is_ascii_digit() { return None; }
        v = v.checked_mul(10)?.checked_add((b - b'0') as u64)?;
    }
    Some(v)
}

fn copy_trunc(out: &mut [u8], src: &[u8]) -> usize {
    let n = src.len().min(out.len());
    out[..n].copy_from_slice(&src[..n]);
    n
}

fn put_u64(out: &mut [u8], mut at: usize, mut v: u64) -> usize {
    let mut tmp = [0u8; 20];
    let mut k = 0;
    loop {
        tmp[k] = b'0' + (v % 10) as u8;
        k += 1;
        v /= 10;
        if v == 0 { break; }
    }
    while k > 0 && at < out.len() {
        k -= 1;
        out[at] = tmp[k];
        at += 1;
    }
    at
}

fn format_simple(out: &mut [u8], a: &[u8], n1: u64, b: &[u8], n2: u64, c: &[u8]) -> usize {
    let mut at = copy_trunc(out, a);
    at = put_u64(out, at, n1);
    at += copy_trunc(&mut out[at..], b);
    at = put_u64(out, at, n2);
    at += copy_trunc(&mut out[at..], c);
    at
}

/// Live OS runtime integration (excluded during standalone host tests).
#[cfg(all(not(test), target_os = "none"))]
pub mod live {
    use super::*;
    use alloc::format;
    use alloc::string::{String, ToString};
    use crate::candy_gui::GuiState;
    use crate::model::Model;
    use crate::updates;
    use sex_app::Window;
    use sex_pdx::fs as w;

    fn ensure_ota_dir(window: &mut Window) {
        let _ = sex_app::files::mkdir(window, OTA_DIR.as_bytes());
    }

    fn fetch_optional_artifact(
        window: &mut Window,
        feed_url: &str,
        remote_name: &str,
        local_rel: &str,
        max_bytes: usize,
        http_get: fn(&mut Window, &str, Option<&str>, usize) -> Result<(u16, Vec<u8>), &'static str>,
    ) -> Result<bool, &'static str> {
        let mut ubuf = [0u8; 320];
        let Some(ulen) = build_artifact_url(feed_url, remote_name, &mut ubuf) else {
            return Err("invalid release feed URL");
        };
        let url = core::str::from_utf8(&ubuf[..ulen]).unwrap_or("");
        match http_get(window, url, None, max_bytes) {
            Ok((200, body)) => {
                sex_app::files::write(window, local_rel.as_bytes(), &body)
                    .map_err(|_| "failed to save update metadata to /data/tatami/ota")?;
                Ok(true)
            }
            Ok((404, _)) => Ok(false),
            Ok((status, _)) => {
                let _ = status;
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }

    /// Streams a large artifact (`sexos-update.delta` or `sexos-boot.img`) to `local_rel`
    /// while updating `gui.updates.system_status` and redrawing periodically.
    fn stream_artifact_to_file(
        window: &mut Window,
        gui: &mut GuiState,
        m: &mut Model,
        show: fn(&mut Window, &Model, &mut GuiState),
        feed_url: &str,
        remote_name: &str,
        local_rel: &str,
        stage_label: &[u8],
        expected_bytes: u64,
        max_bytes: usize,
    ) -> Result<bool, &'static str> {
        let mut ubuf = [0u8; 320];
        let Some(ulen) = build_artifact_url(feed_url, remote_name, &mut ubuf) else {
            return Err("invalid release feed URL");
        };
        let mut url = core::str::from_utf8(&ubuf[..ulen]).unwrap_or("").to_string();

        for _hop in 0..=updates::MAX_REDIRECTS {
            let hdrs = [("Accept", "*/*")];
            let req = sex_fetch::Request {
                method: "GET",
                url: &url,
                headers: &hdrs,
                body: &[],
                trusted_origin: false,
                referrer: None,
            };
            let mut ex = sex_app::net::Exchange::start(window, &req, None, max_bytes)
                .map_err(|_| "could not start download")?;

            let _ = sex_app::files::remove(window, local_rel.as_bytes());
            sex_app::files::create(window, local_rel.as_bytes())
                .map_err(|_| "could not create staging file in /data/tatami/ota")?;

            let mut offset = 0u64;
            let mut chunk = Vec::new();
            let mut streamed = false;
            let mut last_ui_mib = u64::MAX;

            loop {
                let done = ex.poll(window).map_err(|_| "download interrupted")?;
                if let Some(head) = ex.head() {
                    if head.is_redirect() {
                        let loc = head.get("location").unwrap_or("");
                        ex.cancel(window);
                        url = sex_fetch::join(&url, loc).ok_or("invalid redirect URL")?;
                        break;
                    }
                    if head.status == 404 {
                        ex.cancel(window);
                        let _ = sex_app::files::remove(window, local_rel.as_bytes());
                        return Ok(false);
                    }
                    if head.status != 200 {
                        ex.cancel(window);
                        let _ = sex_app::files::remove(window, local_rel.as_bytes());
                        return Err("release server returned HTTP error");
                    }
                }
                if let Some(total_opt) = ex.stream(&mut chunk) {
                    streamed = true;
                    if !chunk.is_empty() {
                        if offset + chunk.len() as u64 > max_bytes as u64 {
                            ex.cancel(window);
                            let _ = sex_app::files::remove(window, local_rel.as_bytes());
                            return Err("download exceeds safety size limit");
                        }
                        let mut wrote = 0usize;
                        while wrote < chunk.len() {
                            let n = sex_app::files::write_at(
                                window,
                                local_rel.as_bytes(),
                                offset + wrote as u64,
                                &chunk[wrote..],
                            )
                            .map_err(|_| "disk write failed while downloading")?;
                            if n == 0 {
                                ex.cancel(window);
                                return Err("disk write stalled");
                            }
                            wrote += n;
                        }
                        offset += chunk.len() as u64;
                        chunk.clear();
                        let cur_mib = offset >> 20;
                        if cur_mib != last_ui_mib {
                            last_ui_mib = cur_mib;
                            let mut pbuf = [0u8; 96];
                            let total_hint = total_opt.unwrap_or(expected_bytes).max(offset);
                            let pn = format_progress(stage_label, offset, total_hint, &mut pbuf);
                            gui.updates.set_system_status(&pbuf[..pn]);
                            show(window, m, gui);
                        }
                    }
                }
                if done {
                    if !streamed {
                        let resp = ex.finish().map_err(|_| "download decode failed")?;
                        if resp.head.status == 404 {
                            let _ = sex_app::files::remove(window, local_rel.as_bytes());
                            return Ok(false);
                        }
                        if resp.head.status != 200 {
                            let _ = sex_app::files::remove(window, local_rel.as_bytes());
                            return Err("release server returned HTTP error");
                        }
                        sex_app::files::write(window, local_rel.as_bytes(), &resp.body)
                            .map_err(|_| "failed to write downloaded file")?;
                    }
                    let _ = sex_app::files::sync(window);
                    return Ok(true);
                }
            }
        }
        Err("too many redirects")
    }

    fn fetch_metadata_bundle(
        window: &mut Window,
        feed_url: &str,
        http_get: fn(&mut Window, &str, Option<&str>, usize) -> Result<(u16, Vec<u8>), &'static str>,
    ) -> Result<(Vec<u8>, IndexHints), &'static str> {
        ensure_ota_dir(window);
        let mut idx_url_buf = [0u8; 320];
        let Some(ulen) = updates::build_update_index_url(feed_url, &mut idx_url_buf) else {
            return Err("invalid release feed URL (must start with https:// or http://)");
        };
        let idx_url = core::str::from_utf8(&idx_url_buf[..ulen]).unwrap_or("");
        let (status, index_body) = http_get(window, idx_url, None, updates::UPDATE_INDEX_MAX_BYTES)?;
        if status != 200 {
            return Err("failed to fetch sexos-update.txt");
        }
        sex_app::files::write(window, OTA_INDEX_REL.as_bytes(), &index_body)
            .map_err(|_| "could not write /data/tatami/ota/sexos-update.txt")?;

        let hints = parse_index_hints(&index_body);
        if !hints.has_nvgsp {
            let _ = sex_app::files::remove(window, OTA_NVGSP_REL.as_bytes());
        }
        for (remote, local, max_bytes, required) in plan_bundle_artifacts(hints) {
            match fetch_optional_artifact(window, feed_url, remote, local, max_bytes, http_get) {
                Ok(true) => {}
                Ok(false) if !required => {}
                Ok(false) => {
                    return Err(if remote == "sexos-programs.txt" {
                        "missing sexos-programs.txt required by release manifest"
                    } else {
                        "missing NVGSP.PAK required by release manifest"
                    });
                }
                Err(e) if required => return Err(e),
                Err(_) => {}
            }
        }
        let _ = sex_app::files::sync(window);
        Ok((index_body, hints))
    }

    fn trim_report(raw: &[u8]) -> &str {
        let s = core::str::from_utf8(raw).unwrap_or("").trim();
        s.lines().next().unwrap_or(s)
    }

    /// Direct Settings update check + signature verification via `sexfiles` `w::UPDATE`.
    pub fn check_and_verify(
        window: &mut Window,
        gui: &mut GuiState,
        m: &mut Model,
        show: fn(&mut Window, &Model, &mut GuiState),
        http_get: fn(&mut Window, &str, Option<&str>, usize) -> Result<(u16, Vec<u8>), &'static str>,
    ) {
        let mut fbuf = [0u8; 1024];
        let ufacts = match sex_app::files::facts(window, sex_pdx::facts::UPDATES, &mut fbuf) {
            Ok(n) => UpdateFacts::parse(&fbuf[..n]),
            Err(_) => UpdateFacts::unknown(),
        };
        if ufacts.installed {
            gui.updates.local_version = Some(ufacts.version);
        }

        gui.updates.set_system_status(b"Checking & verifying SexOS release...");
        m.say("Checking and verifying SexOS release...");
        show(window, m, gui);

        let feed = gui.updates.config.feed_url_str().to_string();
        let (index_body, hints) = match fetch_metadata_bundle(window, &feed, http_get) {
            Ok(v) => v,
            Err(why) => {
                gui.updates.update_result = updates::UpdateCheckResult::Error;
                gui.updates.set_system_status(why.as_bytes());
                m.say("Update check failed.");
                return;
            }
        };

        let Some(parsed) = updates::parse_update_index(&index_body) else {
            gui.updates.update_result = updates::UpdateCheckResult::Error;
            gui.updates.set_system_status(b"Invalid sexos-update.txt format.");
            m.say("Invalid sexos-update.txt response.");
            return;
        };

        // Ask sexfiles to verify signature chain, channel, and monotonic anti-rollback epoch.
        let check_paths = build_update_paths(None, None);
        let mut report = [0u8; 512];
        match sex_app::files::update(window, &check_paths, &mut report) {
            Ok((w::OK, n)) => {
                let local = gui.updates.local_version.unwrap_or(0);
                let result = updates::compare_update(local, parsed);
                gui.updates.update_result = result;
                gui.updates.system_checked = true;
                let mut banner = [0u8; 96];
                let blen = updates::format_update_banner(result, &mut banner);
                let msg = if hints.has_delta {
                    format!("{} (verified, delta ready)", core::str::from_utf8(&banner[..blen]).unwrap_or("Update available"))
                } else {
                    format!("{} (verified)", core::str::from_utf8(&banner[..blen]).unwrap_or("Update available"))
                };
                gui.updates.set_system_status(msg.as_bytes());
                sex_pdx::serial_record!(
                    "[settings.updates.verified] local={} remote={} epoch={} delta={} report={}",
                    local, parsed.version, hints.epoch.unwrap_or(parsed.version), hints.has_delta as u8, trim_report(&report[..n])
                );
                m.say("Verified SexOS update available.");
            }
            Ok((w::EXISTS, _)) => {
                let local = gui.updates.local_version.unwrap_or(parsed.version);
                let result = updates::compare_update(local, parsed);
                gui.updates.update_result = result;
                gui.updates.system_checked = true;
                let mut sbuf = [0u8; 96];
                let sn = ufacts.format_status_banner(&mut sbuf);
                gui.updates.set_system_status(&sbuf[..sn]);
                m.say("System is up to date.");
            }
            Ok((_, n)) => {
                gui.updates.update_result = updates::UpdateCheckResult::Error;
                let why = trim_report(&report[..n]);
                gui.updates.set_system_status(why.as_bytes());
                sex_pdx::serial_record!("[settings.updates.denied] {}", why);
                m.say("Update verification refused by Files.");
            }
            Err(_) if !ufacts.installed => {
                let result = updates::compare_update(0, parsed);
                gui.updates.update_result = result;
                gui.updates.system_checked = true;
                gui.updates.set_system_status(b"Live system: install SexOS to disk to apply OTA updates.");
                m.say("Live system cannot apply slot updates.");
            }
            Err(e) => {
                gui.updates.update_result = updates::UpdateCheckResult::Error;
                let msg = format!("Files update check failed (err {})", e);
                gui.updates.set_system_status(msg.as_bytes());
                m.say("Update check failed.");
            }
        }
    }

    /// Direct Settings self-update: verifies signatures, tries Patchwork delta first with
    /// safe fallback to full `sexos-boot.img`, stages standby slot, and reports rollback status.
    pub fn install_direct(
        window: &mut Window,
        gui: &mut GuiState,
        m: &mut Model,
        show: fn(&mut Window, &Model, &mut GuiState),
        http_get: fn(&mut Window, &str, Option<&str>, usize) -> Result<(u16, Vec<u8>), &'static str>,
    ) {
        let feed = gui.updates.config.feed_url_str().to_string();
        gui.updates.set_system_status(b"Verifying release signatures...");
        m.say("Verifying SexOS release...");
        show(window, m, gui);

        let (index_body, hints) = match fetch_metadata_bundle(window, &feed, http_get) {
            Ok(v) => v,
            Err(why) => {
                gui.updates.update_result = updates::UpdateCheckResult::Error;
                gui.updates.set_system_status(why.as_bytes());
                m.say("Update verification failed.");
                return;
            }
        };
        let Some(parsed) = updates::parse_update_index(&index_body) else {
            gui.updates.update_result = updates::UpdateCheckResult::Error;
            gui.updates.set_system_status(b"Invalid sexos-update.txt format.");
            return;
        };

        // Pre-flight verify before downloading delta/image bytes.
        let check_paths = build_update_paths(None, None);
        let mut report = [0u8; 1024];
        match sex_app::files::update(window, &check_paths, &mut report) {
            Ok((w::OK, _)) => {}
            Ok((w::EXISTS, n)) => {
                gui.updates.update_result = updates::UpdateCheckResult::UpToDate {
                    local_version: gui.updates.local_version.unwrap_or(parsed.version),
                    remote_version: parsed.version,
                };
                gui.updates.set_system_status(trim_report(&report[..n]).as_bytes());
                m.say("System is already up to date.");
                return;
            }
            Ok((_, n)) => {
                gui.updates.update_result = updates::UpdateCheckResult::Error;
                let why = trim_report(&report[..n]);
                gui.updates.set_system_status(why.as_bytes());
                m.say("Update refused by Files.");
                return;
            }
            Err(e) => {
                gui.updates.update_result = updates::UpdateCheckResult::Error;
                let msg = format!("Files refused update check (err {})", e);
                gui.updates.set_system_status(msg.as_bytes());
                return;
            }
        }

        // Try Patchwork delta first if advertised or available on server.
        let mut staged = false;
        if hints.has_delta {
            gui.updates.set_system_status(b"Downloading Patchwork delta...");
            show(window, m, gui);
            if let Ok(true) = stream_artifact_to_file(
                window,
                gui,
                m,
                show,
                &feed,
                "sexos-update.delta",
                OTA_DELTA_REL,
                b"Delta ",
                parsed.bytes,
                IMAGE_MAX_BYTES,
            ) {
                gui.updates.set_system_status(b"Applying verified delta to standby slot...");
                show(window, m, gui);
                let delta_paths = build_update_paths(None, Some(OTA_DELTA_REL));
                if let Ok((w::OK, n)) = sex_app::files::update(window, &delta_paths, &mut report) {
                    staged = true;
                    gui.updates.set_system_status(trim_report(&report[..n]).as_bytes());
                    sex_pdx::serial_record!("[settings.updates.staged] mode=delta version={}", parsed.version);
                    m.say("Delta update staged. Reboot to try.");
                } else {
                    sex_pdx::serial_record!("[settings.updates.delta_fallback] reason=files_delta_mismatch");
                }
            }
        }

        // Full image download + stage (primary or fallback when base slot differs).
        if !staged {
            gui.updates.set_system_status(b"Downloading system image...");
            m.say("Downloading system image...");
            show(window, m, gui);
            match stream_artifact_to_file(
                window,
                gui,
                m,
                show,
                &feed,
                "sexos-boot.img",
                OTA_IMAGE_REL,
                b"Downloading ",
                parsed.bytes,
                IMAGE_MAX_BYTES,
            ) {
                Ok(true) => {}
                Ok(false) => {
                    gui.updates.update_result = updates::UpdateCheckResult::Error;
                    gui.updates.set_system_status(b"Release image sexos-boot.img not found (404).");
                    m.say("Release image not found.");
                    return;
                }
                Err(why) => {
                    gui.updates.update_result = updates::UpdateCheckResult::Error;
                    gui.updates.set_system_status(why.as_bytes());
                    m.say("Image download failed.");
                    return;
                }
            }

            gui.updates.set_system_status(b"Writing standby slot & verifying hash...");
            show(window, m, gui);
            let full_paths = build_update_paths(Some(OTA_IMAGE_REL), None);
            match sex_app::files::update(window, &full_paths, &mut report) {
                Ok((w::OK, n)) => {
                    gui.updates.set_system_status(trim_report(&report[..n]).as_bytes());
                    sex_pdx::serial_record!("[settings.updates.staged] mode=full version={}", parsed.version);
                    m.say("Update staged. Reboot to try.");
                }
                Ok((_, n)) => {
                    gui.updates.update_result = updates::UpdateCheckResult::Error;
                    let why = trim_report(&report[..n]);
                    gui.updates.set_system_status(why.as_bytes());
                    sex_pdx::serial_record!("[settings.updates.failed] {}", why);
                    m.say("Update staging failed.");
                }
                Err(e) => {
                    gui.updates.update_result = updates::UpdateCheckResult::Error;
                    let msg = format!("Files staging failed (err {})", e);
                    gui.updates.set_system_status(msg.as_bytes());
                    m.say("Update staging failed.");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_update_facts_and_formats_rollback_banners() {
        let raw = b"slot=b\nversion=7\nepoch=10\ncandidate=8\ntrial=pending\nattempts=2\nother=1\nthreshold=2\n";
        let f = UpdateFacts::parse(raw);
        assert!(f.installed);
        assert_eq!(f.version, 7);
        assert_eq!(f.epoch, 10);
        assert_eq!(f.candidate, 8);
        assert_eq!(f.trial, TrialState::Pending);
        assert_eq!(f.attempts, 2);
        assert_eq!(f.threshold, 2);

        let mut buf = [0u8; 96];
        let n = f.format_status_banner(&mut buf);
        assert_eq!(
            core::str::from_utf8(&buf[..n]).unwrap(),
            "Update v8 staged (reboot to try, 2 early tries)"
        );

        let failed = UpdateFacts::parse(b"slot=a\nversion=7\ncandidate=8\ntrial=failed\nattempts=0\n");
        let n2 = failed.format_status_banner(&mut buf);
        assert_eq!(
            core::str::from_utf8(&buf[..n2]).unwrap(),
            "Rolled back to v7 after v8 failed"
        );
    }

    #[test]
    fn artifact_url_and_update_paths_format_cleanly() {
        let mut buf = [0u8; 256];
        let n = build_artifact_url("https://github.com/Xaebia/sexos/releases/latest/download/", "sexos-update.hsig", &mut buf).unwrap();
        assert_eq!(
            core::str::from_utf8(&buf[..n]).unwrap(),
            "https://github.com/Xaebia/sexos/releases/latest/download/sexos-update.hsig"
        );
        let n2 = build_artifact_url("https://mirror.example.org/sexos-update.txt", "sexos-update.delta", &mut buf).unwrap();
        assert_eq!(
            core::str::from_utf8(&buf[..n2]).unwrap(),
            "https://mirror.example.org/sexos-update.delta"
        );

        assert_eq!(
            build_update_paths(None, None),
            b"ota/sexos-update.txt\0ota/sexos-update.sig".to_vec()
        );
        assert_eq!(
            build_update_paths(None, Some(OTA_DELTA_REL)),
            b"ota/sexos-update.txt\0ota/sexos-update.sig\0\0ota/sexos-update.delta".to_vec()
        );
        assert_eq!(
            build_update_paths(Some(OTA_IMAGE_REL), None),
            b"ota/sexos-update.txt\0ota/sexos-update.sig\0ota/sexos-boot.img".to_vec()
        );
    }

    #[test]
    fn parses_index_hints_and_progress() {
        let hints = parse_index_hints(
            b"version=9\nepoch=12\nthreshold=2\ndelta_plan_sha256=aaaa\nprograms_sha256=bbbb\nnvgsp_sha256=cccc\nnvgsp_bytes=40960000\n",
        );
        assert!(hints.has_delta);
        assert_eq!(hints.epoch, Some(12));
        assert_eq!(hints.threshold, 2);
        assert!(hints.has_programs_manifest);
        assert!(hints.has_nvgsp);
        assert_eq!(hints.nvgsp_bytes, Some(40960000));

        let plan = plan_bundle_artifacts(hints);
        assert!(plan.iter().any(|(r, l, _, req)| *r == "sexos-programs.txt" && *l == OTA_PROGRAMS_REL && *req));
        assert!(plan.iter().any(|(r, l, cap, req)| *r == "NVGSP.PAK" && *l == OTA_NVGSP_REL && *cap == 40960000 && *req));

        let basic_plan = plan_bundle_artifacts(parse_index_hints(b"version=1\n"));
        assert!(basic_plan.iter().any(|(r, _, _, req)| *r == "sexos-programs.txt" && !*req));
        assert!(!basic_plan.iter().any(|(r, _, _, _)| *r == "NVGSP.PAK"));

        let mut pbuf = [0u8; 64];
        let n = format_progress(b"Downloading ", 16 * 1024 * 1024, 32 * 1024 * 1024, &mut pbuf);
        assert_eq!(core::str::from_utf8(&pbuf[..n]).unwrap(), "Downloading 16/32 MiB");
    }
}
