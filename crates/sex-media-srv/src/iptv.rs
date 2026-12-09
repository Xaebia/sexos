// SPDX-License-Identifier: GPL-3.0-only
//! Native M3U8 + XMLTV EPG + HDHomeRun Emulation (`iptv`) — Dispatcharr Replacement.
//!
//! Features:
//! - `#EXTM3U` / `#EXTINF` playlist parser (`tvg-id`, `tvg-name`, `tvg-logo`, `group-title`, `tvg-chno`)
//! - XMLTV EPG parser (reusing `sex-xml`) with pure `#![no_std]` timestamp-to-epoch conversion
//! - HDHomeRun emulation endpoints:
//!   - `GET /discover.json`
//!   - `GET /lineup_status.json`
//!   - `GET /lineup.json`
//!   - `GET /playlist.m3u`
//!   - `GET /auto/v{guide_number}` (acquires tuner lease & returns zero-copy `StreamDescriptor::LiveIptv`)
//!   - `DELETE /tuners/{lease_id}` (releases an active tuner lease)
//! - Active tuner stream lease manager with heartbeat renewal and TTL expiration.

use crate::http::{HttpRequest, HttpResponse, Method, ServerConfig, StreamDescriptor};
use crate::json::JsonBuf;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// One parsed IPTV channel from an `#EXTM3U` playlist.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IptvChannel {
    pub tvg_id: String,
    pub tvg_name: String,
    pub tvg_logo: String,
    pub group_title: String,
    pub display_name: String,
    pub guide_number: String,
    pub stream_url: String,
    pub hd: bool,
    pub favorite: bool,
}

/// One parsed XMLTV programme entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpgProgramme {
    pub channel_id: String,
    pub start_epoch: u64,
    pub stop_epoch: u64,
    pub title: String,
    pub sub_title: String,
    pub description: String,
    pub category: String,
}

/// An active tuner stream lease managed by [`TunerPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TunerLease {
    pub lease_id: u64,
    pub tuner_index: u32,
    pub guide_number: String,
    pub channel_id: String,
    pub client_id: String,
    pub started_epoch: u64,
    pub last_heartbeat_epoch: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TunerError {
    NoTunerAvailable,
    LeaseNotFound,
}

/// Manages a fixed pool of virtual HDHomeRun tuners and active stream leases.
#[derive(Clone, Debug)]
pub struct TunerPool {
    max_tuners: u32,
    next_lease_id: u64,
    leases: Vec<TunerLease>,
}

impl TunerPool {
    pub fn new(max_tuners: u32) -> Self {
        Self {
            max_tuners: max_tuners.max(1),
            next_lease_id: 1,
            leases: Vec::new(),
        }
    }

    pub fn max_tuners(&self) -> u32 {
        self.max_tuners
    }

    pub fn active_count(&self) -> usize {
        self.leases.len()
    }

    pub fn active_leases(&self) -> &[TunerLease] {
        &self.leases
    }

    pub fn acquire(
        &mut self,
        guide_number: &str,
        channel_id: &str,
        client_id: &str,
        now_epoch: u64,
    ) -> Result<TunerLease, TunerError> {
        // Find lowest free tuner index.
        let free_tuner = (0..self.max_tuners)
            .find(|&idx| !self.leases.iter().any(|l| l.tuner_index == idx))
            .ok_or(TunerError::NoTunerAvailable)?;
        let lease = TunerLease {
            lease_id: self.next_lease_id,
            tuner_index: free_tuner,
            guide_number: String::from(guide_number),
            channel_id: String::from(channel_id),
            client_id: String::from(client_id),
            started_epoch: now_epoch,
            last_heartbeat_epoch: now_epoch,
        };
        self.next_lease_id += 1;
        self.leases.push(lease.clone());
        Ok(lease)
    }

    pub fn renew(&mut self, lease_id: u64, now_epoch: u64) -> Result<(), TunerError> {
        let lease = self
            .leases
            .iter_mut()
            .find(|l| l.lease_id == lease_id)
            .ok_or(TunerError::LeaseNotFound)?;
        lease.last_heartbeat_epoch = now_epoch;
        Ok(())
    }

    pub fn release(&mut self, lease_id: u64) -> Result<TunerLease, TunerError> {
        let pos = self
            .leases
            .iter()
            .position(|l| l.lease_id == lease_id)
            .ok_or(TunerError::LeaseNotFound)?;
        Ok(self.leases.remove(pos))
    }

    /// Reap leases whose `last_heartbeat_epoch + ttl_secs <= now_epoch`. Returns count reaped.
    pub fn reap_expired(&mut self, now_epoch: u64, ttl_secs: u64) -> usize {
        let before = self.leases.len();
        self.leases
            .retain(|l| l.last_heartbeat_epoch.saturating_add(ttl_secs) > now_epoch);
        before - self.leases.len()
    }
}

/// Complete IPTV channel lineup, XMLTV EPG store, and HDHomeRun tuner pool.
#[derive(Clone, Debug)]
pub struct IptvRegistry {
    pub device_id: String,
    pub friendly_name: String,
    pub model_number: String,
    pub firmware_name: String,
    pub firmware_version: String,
    pub device_auth: String,
    pub epg_url: Option<String>,
    pub channels: Vec<IptvChannel>,
    pub programmes: BTreeMap<String, Vec<EpgProgramme>>,
    pub tuners: TunerPool,
}

impl Default for IptvRegistry {
    fn default() -> Self {
        Self::new(4)
    }
}

impl IptvRegistry {
    pub fn new(tuner_count: u32) -> Self {
        Self {
            device_id: String::from("5E051B70"),
            friendly_name: String::from("SexOS HDHomeRun"),
            model_number: String::from("HDHR5-4US"),
            firmware_name: String::from("sex-media-srv"),
            firmware_version: String::from("20261209"),
            device_auth: String::from("sexos-iptv-auth"),
            epg_url: None,
            channels: Vec::new(),
            programmes: BTreeMap::new(),
            tuners: TunerPool::new(tuner_count),
        }
    }

    /// Parse and append channels from an `#EXTM3U` playlist. Returns number of channels added.
    pub fn load_m3u(&mut self, playlist: &str) -> usize {
        let (epg, parsed) = parse_m3u(playlist, self.channels.len() as u32 + 101);
        if epg.is_some() {
            self.epg_url = epg;
        }
        let added = parsed.len();
        self.channels.extend(parsed);
        added
    }

    /// Parse and index programmes from an XMLTV document. Returns number of programmes indexed.
    pub fn load_xmltv(&mut self, xml: &str) -> usize {
        let progs = parse_xmltv(xml);
        let count = progs.len();
        for p in progs {
            let list = self.programmes.entry(p.channel_id.clone()).or_default();
            list.push(p);
        }
        for list in self.programmes.values_mut() {
            list.sort_by_key(|p| p.start_epoch);
        }
        count
    }

    /// Look up the currently airing and next upcoming programme for `tvg_id` at `now_epoch`.
    pub fn now_and_next(&self, tvg_id: &str, now_epoch: u64) -> (Option<&EpgProgramme>, Option<&EpgProgramme>) {
        let Some(list) = self.programmes.get(tvg_id) else {
            return (None, None);
        };
        let now = list
            .iter()
            .find(|p| p.start_epoch <= now_epoch && now_epoch < p.stop_epoch);
        let next = list.iter().find(|p| p.start_epoch > now_epoch);
        (now, next)
    }

    pub fn channel_by_guide_number(&self, guide_number: &str) -> Option<&IptvChannel> {
        self.channels.iter().find(|c| c.guide_number == guide_number)
    }

    /// Render the normalized `#EXTM3U` playlist for `/playlist.m3u`.
    pub fn render_m3u(&self, base_url: &str) -> String {
        let mut out = String::from("#EXTM3U");
        if let Some(epg) = &self.epg_url {
            out.push_str(&format!(" url-tvg=\"{}\"", epg));
        }
        out.push('\n');
        let base = base_url.trim_end_matches('/');
        for ch in &self.channels {
            out.push_str(&format!(
                "#EXTINF:-1 tvg-id=\"{}\" tvg-name=\"{}\" tvg-logo=\"{}\" tvg-chno=\"{}\" group-title=\"{}\",{}\n{}/auto/v{}\n",
                ch.tvg_id,
                ch.tvg_name,
                ch.tvg_logo,
                ch.guide_number,
                ch.group_title,
                ch.display_name,
                base,
                ch.guide_number
            ));
        }
        out
    }
}

/// Parse an `#EXTM3U` / `#EXTINF` playlist into `(optional_epg_url, channels)`.
pub fn parse_m3u(text: &str, start_guide_num: u32) -> (Option<String>, Vec<IptvChannel>) {
    let mut epg_url = None;
    let mut channels = Vec::new();
    let mut next_num = start_guide_num;

    let mut pending_attrs: Option<(String, String, String, String, String, String)> = None;
    let mut pending_group: Option<String> = None;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("#EXTM3U") {
            if let Some(u) = extract_m3u_attr(line, "url-tvg")
                .or_else(|| extract_m3u_attr(line, "x-tvg-url"))
            {
                epg_url = Some(u);
            }
            continue;
        }
        if let Some(grp) = line.strip_prefix("#EXTGRP:") {
            pending_group = Some(String::from(grp.trim()));
            continue;
        }
        if line.starts_with("#EXTINF:") {
            let (meta_part, display_part) = split_extinf_comma(line);
            let tvg_id = extract_m3u_attr(meta_part, "tvg-id").unwrap_or_default();
            let tvg_name = extract_m3u_attr(meta_part, "tvg-name")
                .unwrap_or_else(|| String::from(display_part));
            let tvg_logo = extract_m3u_attr(meta_part, "tvg-logo").unwrap_or_default();
            let group_title = extract_m3u_attr(meta_part, "group-title").unwrap_or_default();
            let chno = extract_m3u_attr(meta_part, "tvg-chno").unwrap_or_default();
            pending_attrs = Some((
                tvg_id,
                tvg_name,
                tvg_logo,
                group_title,
                chno,
                String::from(display_part),
            ));
            continue;
        }
        if line.starts_with('#') {
            continue;
        }

        // Stream URL line
        if let Some((tvg_id, tvg_name, tvg_logo, mut group_title, chno, display_name)) =
            pending_attrs.take()
        {
            if group_title.is_empty() {
                if let Some(g) = pending_group.take() {
                    group_title = g;
                }
            } else {
                pending_group = None;
            }
            let guide_number = if !chno.is_empty() {
                chno
            } else {
                let n = format!("{}", next_num);
                next_num += 1;
                n
            };
            let hd = display_name.to_ascii_uppercase().contains("HD")
                || display_name.contains("1080")
                || display_name.contains("4K");
            channels.push(IptvChannel {
                tvg_id,
                tvg_name,
                tvg_logo,
                group_title,
                display_name,
                guide_number,
                stream_url: String::from(line),
                hd,
                favorite: false,
            });
        }
    }

    (epg_url, channels)
}

/// Split `#EXTINF:...` on the first comma that is outside double quotes.
fn split_extinf_comma(line: &str) -> (&str, &str) {
    let mut in_quotes = false;
    for (i, b) in line.bytes().enumerate() {
        match b {
            b'"' => in_quotes = !in_quotes,
            b',' if !in_quotes => return (&line[..i], line[i + 1..].trim()),
            _ => {}
        }
    }
    (line, "")
}

/// Extract `key="value"` from an `#EXTM3U` / `#EXTINF` directive line.
fn extract_m3u_attr(line: &str, key: &str) -> Option<String> {
    let pat = format!("{}=", key);
    let bytes = line.as_bytes();
    let pbytes = pat.as_bytes();
    if pbytes.len() > bytes.len() {
        return None;
    }
    let mut i = 0;
    while i + pbytes.len() <= bytes.len() {
        let boundary = i == 0 || bytes[i - 1].is_ascii_whitespace();
        if boundary && bytes[i..i + pbytes.len()].eq_ignore_ascii_case(pbytes) {
            let rest = &line[i + pbytes.len()..];
            if let Some(quoted) = rest.strip_prefix('"') {
                let end = quoted.find('"')?;
                return Some(String::from(&quoted[..end]));
            } else {
                let end = rest
                    .find(|c: char| c.is_ascii_whitespace() || c == ',')
                    .unwrap_or(rest.len());
                return Some(String::from(&rest[..end]));
            }
        }
        i += 1;
    }
    None
}

/// Parse an XMLTV `<tv>` document into [`EpgProgramme`] entries using `sex_xml`.
pub fn parse_xmltv(xml: &str) -> Vec<EpgProgramme> {
    let root = sex_xml::parse(xml);
    let tv = root.child("tv").unwrap_or(&root);
    let mut out = Vec::new();
    for prog in tv.children_named("programme") {
        let Some(channel_id) = prog.attr("channel") else {
            continue;
        };
        let Some(start_raw) = prog.attr("start") else {
            continue;
        };
        let Some(stop_raw) = prog.attr("stop") else {
            continue;
        };
        let (Some(start_epoch), Some(stop_epoch)) =
            (parse_xmltv_time(start_raw), parse_xmltv_time(stop_raw))
        else {
            continue;
        };
        out.push(EpgProgramme {
            channel_id: String::from(channel_id),
            start_epoch,
            stop_epoch,
            title: prog.child_text("title"),
            sub_title: prog.child_text("sub-title"),
            description: prog.child_text("desc"),
            category: prog.child_text("category"),
        });
    }
    out
}

/// Parse an XMLTV timestamp (`YYYYMMDDHHMMSS` with optional ` +HHMM` / ` -HHMM`) to Unix epoch seconds.
pub fn parse_xmltv_time(s: &str) -> Option<u64> {
    let s = s.trim();
    if s.len() < 14 {
        return None;
    }
    let year: i64 = s[0..4].parse().ok()?;
    let month: u32 = s[4..6].parse().ok()?;
    let day: u32 = s[6..8].parse().ok()?;
    let hour: i64 = s[8..10].parse().ok()?;
    let min: i64 = s[10..12].parse().ok()?;
    let sec: i64 = s[12..14].parse().ok()?;

    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || min > 59 || sec > 59 {
        return None;
    }

    let days = days_from_civil(year, month, day);
    let mut epoch = days * 86_400 + hour * 3600 + min * 60 + sec;

    // Optional timezone offset (`+HHMM` or `-HHMM`).
    let tz = s[14..].trim();
    if tz.len() >= 5 && (tz.starts_with('+') || tz.starts_with('-')) {
        let sign: i64 = if tz.starts_with('+') { 1 } else { -1 };
        let tz_h: i64 = tz[1..3].parse().ok()?;
        let tz_m: i64 = tz[3..5].parse().ok()?;
        let offset_secs = sign * (tz_h * 3600 + tz_m * 60);
        // UTC = local - offset
        epoch -= offset_secs;
    }

    if epoch < 0 {
        None
    } else {
        Some(epoch as u64)
    }
}

/// Howard Hinnant's civil-to-days algorithm (days since 1970-01-01). Pure `#![no_std]`.
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = month as u64;
    let d = day as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

/// Dispatch an HTTP request to the HDHomeRun / IPTV router.
/// Returns `None` if the path does not belong to the IPTV namespace.
pub fn handle_request(
    iptv: &mut IptvRegistry,
    cfg: &ServerConfig,
    req: &HttpRequest,
) -> Option<HttpResponse> {
    let path = req.path.trim_end_matches('/');

    if path == "/discover.json" && req.method == Method::Get {
        return Some(handle_discover(iptv, cfg));
    }
    if path == "/lineup_status.json" && req.method == Method::Get {
        return Some(handle_lineup_status());
    }
    if path == "/lineup.json" && req.method == Method::Get {
        return Some(handle_lineup(iptv, cfg));
    }
    if path == "/playlist.m3u" && req.method == Method::Get {
        return Some(HttpResponse::text(
            200,
            "audio/x-mpegurl; charset=utf-8",
            iptv.render_m3u(&cfg.base_url),
        ));
    }
    if let Some(guide) = path.strip_prefix("/auto/v") {
        if req.method == Method::Get && !guide.is_empty() {
            return Some(handle_tune(iptv, guide, req));
        }
    }
    if let Some(lease_str) = path.strip_prefix("/tuners/") {
        if req.method == Method::Delete {
            let Ok(lease_id) = lease_str.parse::<u64>() else {
                return Some(HttpResponse::bad_request("invalid lease id"));
            };
            return Some(match iptv.tuners.release(lease_id) {
                Ok(_) => HttpResponse::no_content(),
                Err(_) => HttpResponse::not_found("lease not found"),
            });
        }
    }

    None
}

fn handle_discover(iptv: &IptvRegistry, cfg: &ServerConfig) -> HttpResponse {
    let base = cfg.base_url.trim_end_matches('/');
    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_str("FriendlyName", &iptv.friendly_name);
    j.field_str("ModelNumber", &iptv.model_number);
    j.field_str("FirmwareName", &iptv.firmware_name);
    j.field_u64("TunerCount", iptv.tuners.max_tuners() as u64);
    j.field_str("FirmwareVersion", &iptv.firmware_version);
    j.field_str("DeviceID", &iptv.device_id);
    j.field_str("DeviceAuth", &iptv.device_auth);
    j.field_str("BaseURL", base);
    j.field_str("LineupURL", &format!("{}/lineup.json", base));
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_lineup_status() -> HttpResponse {
    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_u64("ScanInProgress", 0);
    j.field_u64("ScanPossible", 1);
    j.field_str("Source", "Cable");
    j.field_array("SourceList", |j| {
        j.str_val("Cable");
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_lineup(iptv: &IptvRegistry, cfg: &ServerConfig) -> HttpResponse {
    let base = cfg.base_url.trim_end_matches('/');
    let mut j = JsonBuf::with_capacity(512);
    j.begin_array();
    for ch in &iptv.channels {
        j.elem_object(|j| {
            j.field_str("GuideNumber", &ch.guide_number);
            j.field_str("GuideName", &ch.display_name);
            j.field_str("URL", &format!("{}/auto/v{}", base, ch.guide_number));
            j.field_u64("HD", if ch.hd { 1 } else { 0 });
            j.field_u64("Favorite", if ch.favorite { 1 } else { 0 });
        });
    }
    j.end_array();
    HttpResponse::json(200, j.into_string())
}

fn handle_tune(iptv: &mut IptvRegistry, guide_number: &str, req: &HttpRequest) -> HttpResponse {
    let Some(ch) = iptv.channel_by_guide_number(guide_number).cloned() else {
        return HttpResponse::not_found("channel not found");
    };
    let client_id = req
        .header("X-Client-Id")
        .unwrap_or("anonymous");
    match iptv
        .tuners
        .acquire(&ch.guide_number, &ch.tvg_id, client_id, req.now_epoch)
    {
        Ok(lease) => HttpResponse::stream(
            "video/mp2t",
            StreamDescriptor::LiveIptv {
                lease_id: lease.lease_id,
                tuner_index: lease.tuner_index,
                channel_id: ch.tvg_id,
                upstream_url: ch.stream_url,
            },
        )
        .with_header("X-SexOS-Tuner-Lease", format!("{}", lease.lease_id)),
        Err(TunerError::NoTunerAvailable) => {
            HttpResponse::service_unavailable("all tuners are currently in use")
        }
        Err(TunerError::LeaseNotFound) => HttpResponse::not_found("lease not found"),
    }
}
