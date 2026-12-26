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

use crate::catalog::{Catalog, UserId};
use crate::http::{HttpRequest, HttpResponse, Method, ServerConfig, StreamDescriptor};
use crate::json::{self, JsonBuf};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Maximum DVR recordings retained in [`IptvRegistry`].
pub const MAX_DVR_RECORDINGS: usize = 2048;

/// Maximum DVR series-pass rules retained in [`IptvRegistry`].
pub const MAX_SERIES_PASS_RULES: usize = 256;

/// Maximum concurrent live-TV timeshift buffers in [`IptvRegistry`].
pub const MAX_TIMESHIFT_BUFFERS: usize = 64;

/// Maximum per-buffer timeshift capacity (16 GiB).
const MAX_TIMESHIFT_CAPACITY_BYTES: u64 = 16 * 1024 * 1024 * 1024;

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

/// Lifecycle state of a scheduled or active DVR recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordingState {
    Scheduled,
    Recording,
    Completed,
    Failed,
    Cancelled,
}

impl RecordingState {
    pub fn as_str(self) -> &'static str {
        match self {
            RecordingState::Scheduled => "scheduled",
            RecordingState::Recording => "recording",
            RecordingState::Completed => "completed",
            RecordingState::Failed => "failed",
            RecordingState::Cancelled => "cancelled",
        }
    }
}

/// A scheduled or active EPG DVR recording job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DvrRecording {
    pub id: u64,
    pub channel_id: String,
    pub guide_number: String,
    pub title: String,
    pub start_epoch: u64,
    pub stop_epoch: u64,
    pub pre_pad_secs: u64,
    pub post_pad_secs: u64,
    pub state: RecordingState,
    pub lease_id: Option<u64>,
    pub output_path: String,
    pub bytes_recorded: u64,
    pub series_rule_id: Option<u64>,
    pub error: Option<String>,
}

/// Automatic series-pass DVR rule matching XMLTV programmes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeriesPassRule {
    pub id: u64,
    pub title_contains: String,
    pub channel_id: Option<String>,
    pub category: Option<String>,
    pub pre_pad_secs: u64,
    pub post_pad_secs: u64,
    pub keep_max: u32,
    pub enabled: bool,
}

/// Summary of state transitions produced by [`IptvRegistry::tick_dvr`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DvrTickReport {
    pub started: Vec<u64>,
    pub completed: Vec<u64>,
    pub failed: Vec<u64>,
}

/// Descriptor for an active live-TV time-shift ring buffer (pause/rewind live TV).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimeshiftRingBuffer {
    pub buffer_id: u64,
    pub lease_id: u64,
    pub guide_number: String,
    pub channel_id: String,
    pub capacity_bytes: u64,
    pub max_duration_secs: u32,
    pub write_offset: u64,
    pub read_offset: u64,
    pub buffered_secs: u32,
    pub paused: bool,
    pub started_epoch: u64,
}

/// Dispatcharr-style channel group configuration & logo metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChannelGroup {
    pub name: String,
    pub enabled: bool,
    pub sort_order: u32,
    pub logo_url: Option<String>,
}

/// Complete IPTV channel lineup, XMLTV EPG store, HDHomeRun tuner pool,
/// DVR scheduler, series-pass rules, time-shift ring buffers, and Dispatcharr group manager.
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
    pub groups: BTreeMap<String, ChannelGroup>,
    pub recordings: Vec<DvrRecording>,
    pub series_rules: Vec<SeriesPassRule>,
    pub timeshift_buffers: Vec<TimeshiftRingBuffer>,
    next_recording_id: u64,
    next_series_rule_id: u64,
    next_timeshift_id: u64,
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
            groups: BTreeMap::new(),
            recordings: Vec::new(),
            series_rules: Vec::new(),
            timeshift_buffers: Vec::new(),
            next_recording_id: 1,
            next_series_rule_id: 1,
            next_timeshift_id: 1,
        }
    }

    /// Parse and append channels from an `#EXTM3U` playlist. Returns number of channels added.
    pub fn load_m3u(&mut self, playlist: &str) -> usize {
        let (epg, parsed) = parse_m3u(playlist, self.channels.len() as u32 + 101);
        if epg.is_some() {
            self.epg_url = epg;
        }
        let added = parsed.len();
        for ch in &parsed {
            if !ch.group_title.is_empty() && !self.groups.contains_key(&ch.group_title) {
                let order = self.groups.len() as u32;
                self.groups.insert(
                    ch.group_title.clone(),
                    ChannelGroup {
                        name: ch.group_title.clone(),
                        enabled: true,
                        sort_order: order,
                        logo_url: None,
                    },
                );
            }
        }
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

    pub fn channel_by_tvg_id(&self, tvg_id: &str) -> Option<&IptvChannel> {
        self.channels.iter().find(|c| c.tvg_id == tvg_id)
    }

    pub fn set_channel_logo(&mut self, guide_number: &str, logo_url: impl Into<String>) -> bool {
        if let Some(ch) = self.channels.iter_mut().find(|c| c.guide_number == guide_number) {
            ch.tvg_logo = logo_url.into();
            true
        } else {
            false
        }
    }

    pub fn set_channel_group(&mut self, guide_number: &str, group: impl Into<String>) -> bool {
        let group = group.into();
        if let Some(ch) = self.channels.iter_mut().find(|c| c.guide_number == guide_number) {
            ch.group_title = group.clone();
            if !group.is_empty() && !self.groups.contains_key(&group) {
                let order = self.groups.len() as u32;
                self.groups.insert(
                    group.clone(),
                    ChannelGroup {
                        name: group,
                        enabled: true,
                        sort_order: order,
                        logo_url: None,
                    },
                );
            }
            true
        } else {
            false
        }
    }

    pub fn set_channel_favorite(&mut self, guide_number: &str, favorite: bool) -> bool {
        if let Some(ch) = self.channels.iter_mut().find(|c| c.guide_number == guide_number) {
            ch.favorite = favorite;
            true
        } else {
            false
        }
    }

    pub fn upsert_group(&mut self, name: impl Into<String>, enabled: bool, sort_order: u32, logo_url: Option<String>) {
        let name = name.into();
        self.groups.insert(
            name.clone(),
            ChannelGroup {
                name,
                enabled,
                sort_order,
                logo_url,
            },
        );
    }

    pub fn set_group_enabled(&mut self, group_name: &str, enabled: bool) -> bool {
        if let Some(g) = self.groups.get_mut(group_name) {
            g.enabled = enabled;
            true
        } else {
            false
        }
    }

    pub fn visible_channels(&self) -> Vec<&IptvChannel> {
        self.channels
            .iter()
            .filter(|ch| {
                ch.group_title.is_empty()
                    || self
                        .groups
                        .get(&ch.group_title)
                        .map(|g| g.enabled)
                        .unwrap_or(true)
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn schedule_recording(
        &mut self,
        guide_number: impl Into<String>,
        channel_id: impl Into<String>,
        title: impl Into<String>,
        start_epoch: u64,
        stop_epoch: u64,
        pre_pad_secs: u64,
        post_pad_secs: u64,
        series_rule_id: Option<u64>,
    ) -> u64 {
        if self.recordings.len() >= MAX_DVR_RECORDINGS {
            if let Some(pos) = self.recordings.iter().position(|r| {
                matches!(
                    r.state,
                    RecordingState::Completed | RecordingState::Failed | RecordingState::Cancelled
                )
            }) {
                self.recordings.remove(pos);
            } else {
                self.recordings.remove(0);
            }
        }
        let id = self.next_recording_id;
        self.next_recording_id += 1;
        let title_str = title.into();
        let slug: String = title_str
            .chars()
            .take(64)
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let output_path = format!("/srv/media/dvr/{}_{}_{}.ts", slug, start_epoch, id);
        self.recordings.push(DvrRecording {
            id,
            channel_id: channel_id.into(),
            guide_number: guide_number.into(),
            title: title_str,
            start_epoch,
            stop_epoch: stop_epoch.max(start_epoch),
            pre_pad_secs,
            post_pad_secs,
            state: RecordingState::Scheduled,
            lease_id: None,
            output_path,
            bytes_recorded: 0,
            series_rule_id,
            error: None,
        });
        id
    }

    pub fn cancel_recording(&mut self, recording_id: u64) -> bool {
        let Some(rec) = self.recordings.iter_mut().find(|r| r.id == recording_id) else {
            return false;
        };
        if let Some(lid) = rec.lease_id.take() {
            let _ = self.tuners.release(lid);
        }
        rec.state = RecordingState::Cancelled;
        true
    }

    pub fn tick_dvr(&mut self, now_epoch: u64) -> DvrTickReport {
        let mut report = DvrTickReport::default();
        for rec in &mut self.recordings {
            let effective_start = rec.start_epoch.saturating_sub(rec.pre_pad_secs);
            let effective_stop = rec.stop_epoch.saturating_add(rec.post_pad_secs);

            match rec.state {
                RecordingState::Scheduled => {
                    if now_epoch >= effective_stop {
                        rec.state = RecordingState::Failed;
                        rec.error = Some(String::from("missed recording window"));
                        report.failed.push(rec.id);
                    } else if now_epoch >= effective_start {
                        let client = format!("dvr-rec-{}", rec.id);
                        match self.tuners.acquire(
                            &rec.guide_number,
                            &rec.channel_id,
                            &client,
                            now_epoch,
                        ) {
                            Ok(lease) => {
                                rec.lease_id = Some(lease.lease_id);
                                rec.state = RecordingState::Recording;
                                report.started.push(rec.id);
                            }
                            Err(_) => {
                                rec.state = RecordingState::Failed;
                                rec.error = Some(String::from("no tuner available"));
                                report.failed.push(rec.id);
                            }
                        }
                    }
                }
                RecordingState::Recording => {
                    if let Some(lid) = rec.lease_id {
                        let _ = self.tuners.renew(lid, now_epoch);
                    }
                    let elapsed = now_epoch.saturating_sub(effective_start);
                    let est = elapsed.saturating_mul(1_250_000);
                    if est > rec.bytes_recorded {
                        rec.bytes_recorded = est;
                    }
                    if now_epoch >= effective_stop {
                        if let Some(lid) = rec.lease_id.take() {
                            let _ = self.tuners.release(lid);
                        }
                        rec.state = RecordingState::Completed;
                        report.completed.push(rec.id);
                    }
                }
                _ => {}
            }
        }
        report
    }

    pub fn add_series_pass(
        &mut self,
        title_contains: impl Into<String>,
        channel_id: Option<String>,
        category: Option<String>,
        pre_pad_secs: u64,
        post_pad_secs: u64,
        keep_max: u32,
    ) -> u64 {
        if self.series_rules.len() >= MAX_SERIES_PASS_RULES {
            self.series_rules.remove(0);
        }
        let id = self.next_series_rule_id;
        self.next_series_rule_id += 1;
        self.series_rules.push(SeriesPassRule {
            id,
            title_contains: title_contains.into(),
            channel_id,
            category,
            pre_pad_secs,
            post_pad_secs,
            keep_max: keep_max.max(1),
            enabled: true,
        });
        id
    }

    pub fn remove_series_pass(&mut self, rule_id: u64) -> bool {
        if let Some(pos) = self.series_rules.iter().position(|r| r.id == rule_id) {
            self.series_rules.remove(pos);
            true
        } else {
            false
        }
    }

    pub fn apply_series_passes(&mut self, now_epoch: u64) -> usize {
        let rules = self.series_rules.clone();
        let mut to_schedule: Vec<(String, String, String, u64, u64, u64, u64, u64)> = Vec::new();

        for rule in &rules {
            if !rule.enabled || rule.title_contains.is_empty() {
                continue;
            }
            let needle = rule.title_contains.to_ascii_lowercase();
            for (ch_id, progs) in &self.programmes {
                if let Some(filter_ch) = &rule.channel_id {
                    if !filter_ch.is_empty() && filter_ch != ch_id {
                        continue;
                    }
                }
                let guide_num = self
                    .channel_by_tvg_id(ch_id)
                    .map(|c| c.guide_number.clone())
                    .unwrap_or_else(|| ch_id.clone());

                for p in progs {
                    if p.stop_epoch <= now_epoch {
                        continue;
                    }
                    if !p.title.to_ascii_lowercase().contains(&needle) {
                        continue;
                    }
                    if let Some(cat) = &rule.category {
                        if !cat.is_empty()
                            && !p.category.to_ascii_lowercase().contains(&cat.to_ascii_lowercase())
                        {
                            continue;
                        }
                    }
                    let already = self.recordings.iter().any(|r| {
                        r.channel_id == *ch_id
                            && r.start_epoch == p.start_epoch
                            && r.state != RecordingState::Cancelled
                    }) || to_schedule.iter().any(|x| x.1 == *ch_id && x.3 == p.start_epoch);
                    if !already {
                        to_schedule.push((
                            guide_num.clone(),
                            ch_id.clone(),
                            p.title.clone(),
                            p.start_epoch,
                            p.stop_epoch,
                            rule.pre_pad_secs,
                            rule.post_pad_secs,
                            rule.id,
                        ));
                    }
                }
            }
        }

        let count = to_schedule.len();
        for (guide, ch_id, title, start, stop, pre, post, rid) in to_schedule {
            self.schedule_recording(guide, ch_id, title, start, stop, pre, post, Some(rid));
        }
        count
    }

    pub fn open_timeshift(
        &mut self,
        guide_number: &str,
        max_duration_secs: u32,
        capacity_bytes: u64,
        client_id: &str,
        now_epoch: u64,
    ) -> Result<TimeshiftRingBuffer, TunerError> {
        if self.timeshift_buffers.len() >= MAX_TIMESHIFT_BUFFERS {
            return Err(TunerError::NoTunerAvailable);
        }
        let ch = self
            .channel_by_guide_number(guide_number)
            .cloned()
            .ok_or(TunerError::LeaseNotFound)?;
        let lease = self
            .tuners
            .acquire(&ch.guide_number, &ch.tvg_id, client_id, now_epoch)?;
        let buffer_id = self.next_timeshift_id;
        self.next_timeshift_id += 1;
        let buf = TimeshiftRingBuffer {
            buffer_id,
            lease_id: lease.lease_id,
            guide_number: ch.guide_number,
            channel_id: ch.tvg_id,
            capacity_bytes: capacity_bytes.clamp(16 * 1024 * 1024, MAX_TIMESHIFT_CAPACITY_BYTES),
            max_duration_secs: max_duration_secs.max(60),
            write_offset: 0,
            read_offset: 0,
            buffered_secs: 0,
            paused: false,
            started_epoch: now_epoch,
        };
        self.timeshift_buffers.push(buf.clone());
        Ok(buf)
    }

    pub fn advance_timeshift(&mut self, buffer_id: u64, delta_bytes: u64, now_epoch: u64) -> Option<&TimeshiftRingBuffer> {
        let buf = self.timeshift_buffers.iter_mut().find(|b| b.buffer_id == buffer_id)?;
        let cap = buf.capacity_bytes.max(1) as u128;
        buf.write_offset = ((buf.write_offset as u128 + delta_bytes as u128) % cap) as u64;
        if !buf.paused {
            buf.read_offset = buf.write_offset;
        }
        let elapsed = now_epoch
            .saturating_sub(buf.started_epoch)
            .min(buf.max_duration_secs as u64) as u32;
        buf.buffered_secs = elapsed;
        let _ = self.tuners.renew(buf.lease_id, now_epoch);
        Some(buf)
    }

    pub fn pause_timeshift(&mut self, buffer_id: u64, paused: bool) -> bool {
        if let Some(buf) = self.timeshift_buffers.iter_mut().find(|b| b.buffer_id == buffer_id) {
            buf.paused = paused;
            true
        } else {
            false
        }
    }

    pub fn seek_timeshift(&mut self, buffer_id: u64, offset_secs_behind_live: u32) -> Option<u64> {
        let buf = self.timeshift_buffers.iter_mut().find(|b| b.buffer_id == buffer_id)?;
        let cap = buf.capacity_bytes.max(1) as u128;
        let clamped = offset_secs_behind_live.min(buf.buffered_secs) as u128;
        let bytes_per_sec = cap / (buf.max_duration_secs.max(1) as u128);
        let write = (buf.write_offset as u128) % cap;
        let delta = clamped.saturating_mul(bytes_per_sec) % cap;
        buf.read_offset = ((write + cap - delta) % cap) as u64;
        Some(buf.read_offset)
    }

    pub fn close_timeshift(&mut self, buffer_id: u64) -> bool {
        let Some(pos) = self
            .timeshift_buffers
            .iter()
            .position(|b| b.buffer_id == buffer_id)
        else {
            return false;
        };
        let buf = self.timeshift_buffers.remove(pos);
        let _ = self.tuners.release(buf.lease_id);
        true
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

fn forbidden(msg: &str) -> HttpResponse {
    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_str("error", msg);
    j.end_object();
    HttpResponse::json(403, j.into_string())
}

fn require_user(catalog: &Catalog, req: &HttpRequest) -> Result<UserId, HttpResponse> {
    req.auth_token()
        .and_then(|t| catalog.user_by_token(&t))
        .ok_or_else(|| HttpResponse::unauthorized("authentication required"))
}

fn require_admin(catalog: &Catalog, req: &HttpRequest) -> Result<UserId, HttpResponse> {
    let uid = require_user(catalog, req)?;
    if !catalog.is_admin(uid) {
        return Err(forbidden("admin privileges required"));
    }
    Ok(uid)
}

/// Dispatch an HTTP request to the HDHomeRun / IPTV router.
/// Returns `None` if the path does not belong to the IPTV namespace.
pub fn handle_request(
    iptv: &mut IptvRegistry,
    catalog: &Catalog,
    cfg: &ServerConfig,
    req: &HttpRequest,
) -> Option<HttpResponse> {
    let path = req.path.trim_end_matches('/');

    if path == "/discover.json" && req.method == Method::Get {
        if let Err(resp) = require_user(catalog, req) {
            return Some(resp);
        }
        return Some(handle_discover(iptv, cfg));
    }
    if path == "/lineup_status.json" && req.method == Method::Get {
        if let Err(resp) = require_user(catalog, req) {
            return Some(resp);
        }
        return Some(handle_lineup_status());
    }
    if path == "/lineup.json" && req.method == Method::Get {
        if let Err(resp) = require_user(catalog, req) {
            return Some(resp);
        }
        return Some(handle_lineup(iptv, cfg));
    }
    if path == "/playlist.m3u" && req.method == Method::Get {
        if let Err(resp) = require_user(catalog, req) {
            return Some(resp);
        }
        return Some(HttpResponse::text(
            200,
            "audio/x-mpegurl; charset=utf-8",
            iptv.render_m3u(&cfg.base_url),
        ));
    }
    if let Some(guide) = path.strip_prefix("/auto/v") {
        if req.method == Method::Get && !guide.is_empty() {
            let uid = match require_user(catalog, req) {
                Ok(u) => u,
                Err(resp) => return Some(resp),
            };
            return Some(handle_tune(iptv, guide, uid, req));
        }
    }
    if let Some(lease_str) = path.strip_prefix("/tuners/") {
        if req.method == Method::Delete {
            if let Err(resp) = require_admin(catalog, req) {
                return Some(resp);
            }
            let Ok(lease_id) = lease_str.parse::<u64>() else {
                return Some(HttpResponse::bad_request("invalid lease id"));
            };
            return Some(match iptv.tuners.release(lease_id) {
                Ok(_) => HttpResponse::no_content(),
                Err(_) => HttpResponse::not_found("lease not found"),
            });
        }
    }

    if path == "/api/v1/iptv/channels" && req.method == Method::Get {
        if let Err(resp) = require_user(catalog, req) {
            return Some(resp);
        }
        return Some(handle_iptv_channels(iptv, cfg, req.now_epoch));
    }
    if path == "/api/v1/iptv/groups" && req.method == Method::Get {
        if let Err(resp) = require_user(catalog, req) {
            return Some(resp);
        }
        return Some(handle_iptv_groups(iptv));
    }
    if path == "/api/v1/iptv/groups" && req.method == Method::Post {
        if let Err(resp) = require_admin(catalog, req) {
            return Some(resp);
        }
        return Some(handle_iptv_group_upsert(iptv, req));
    }
    if let Some(rest) = path.strip_prefix("/api/v1/iptv/channels/") {
        if let Some((guide, action)) = rest.split_once('/') {
            if req.method == Method::Post && action == "logo" {
                if let Err(resp) = require_admin(catalog, req) {
                    return Some(resp);
                }
                let logo = json::extract_str(req.body_str(), "logo_url").unwrap_or_default();
                return Some(if iptv.set_channel_logo(guide, logo) {
                    HttpResponse::no_content()
                } else {
                    HttpResponse::not_found("channel not found")
                });
            }
            if req.method == Method::Post && action == "group" {
                if let Err(resp) = require_admin(catalog, req) {
                    return Some(resp);
                }
                let grp = json::extract_str(req.body_str(), "group").unwrap_or_default();
                return Some(if iptv.set_channel_group(guide, grp) {
                    HttpResponse::no_content()
                } else {
                    HttpResponse::not_found("channel not found")
                });
            }
        }
    }
    if path == "/api/v1/dvr/recordings" && req.method == Method::Get {
        if let Err(resp) = require_user(catalog, req) {
            return Some(resp);
        }
        return Some(handle_dvr_list_recordings(iptv));
    }
    if path == "/api/v1/dvr/recordings" && req.method == Method::Post {
        if let Err(resp) = require_admin(catalog, req) {
            return Some(resp);
        }
        return Some(handle_dvr_schedule(iptv, req));
    }
    if let Some(id_str) = path.strip_prefix("/api/v1/dvr/recordings/") {
        if req.method == Method::Delete {
            if let Err(resp) = require_admin(catalog, req) {
                return Some(resp);
            }
            let Ok(id) = id_str.parse::<u64>() else {
                return Some(HttpResponse::bad_request("invalid recording id"));
            };
            return Some(if iptv.cancel_recording(id) {
                HttpResponse::no_content()
            } else {
                HttpResponse::not_found("recording not found")
            });
        }
    }
    if path == "/api/v1/dvr/series-rules" && req.method == Method::Get {
        if let Err(resp) = require_user(catalog, req) {
            return Some(resp);
        }
        return Some(handle_dvr_list_series_rules(iptv));
    }
    if path == "/api/v1/dvr/series-rules" && req.method == Method::Post {
        if let Err(resp) = require_admin(catalog, req) {
            return Some(resp);
        }
        return Some(handle_dvr_add_series_rule(iptv, req));
    }
    if let Some(id_str) = path.strip_prefix("/api/v1/dvr/series-rules/") {
        if req.method == Method::Delete {
            if let Err(resp) = require_admin(catalog, req) {
                return Some(resp);
            }
            let Ok(id) = id_str.parse::<u64>() else {
                return Some(HttpResponse::bad_request("invalid rule id"));
            };
            return Some(if iptv.remove_series_pass(id) {
                HttpResponse::no_content()
            } else {
                HttpResponse::not_found("series rule not found")
            });
        }
    }
    if path == "/api/v1/dvr/timeshift" && req.method == Method::Get {
        if let Err(resp) = require_user(catalog, req) {
            return Some(resp);
        }
        return Some(handle_timeshift_list(iptv));
    }
    if path == "/api/v1/dvr/timeshift" && req.method == Method::Post {
        if let Err(resp) = require_admin(catalog, req) {
            return Some(resp);
        }
        return Some(handle_timeshift_open(iptv, req));
    }
    if let Some(id_str) = path.strip_prefix("/api/v1/dvr/timeshift/") {
        if req.method == Method::Delete {
            if let Err(resp) = require_admin(catalog, req) {
                return Some(resp);
            }
            let Ok(id) = id_str.parse::<u64>() else {
                return Some(HttpResponse::bad_request("invalid buffer id"));
            };
            return Some(if iptv.close_timeshift(id) {
                HttpResponse::no_content()
            } else {
                HttpResponse::not_found("timeshift buffer not found")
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

fn handle_tune(
    iptv: &mut IptvRegistry,
    guide_number: &str,
    uid: UserId,
    req: &HttpRequest,
) -> HttpResponse {
    let Some(ch) = iptv.channel_by_guide_number(guide_number).cloned() else {
        return HttpResponse::not_found("channel not found");
    };
    let client_id = req
        .header("X-Client-Id")
        .map(String::from)
        .unwrap_or_else(|| format!("user-{}", uid.0));
    match iptv
        .tuners
        .acquire(&ch.guide_number, &ch.tvg_id, &client_id, req.now_epoch)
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

fn handle_iptv_channels(iptv: &IptvRegistry, cfg: &ServerConfig, now_epoch: u64) -> HttpResponse {
    let base = cfg.base_url.trim_end_matches('/');
    let mut j = JsonBuf::with_capacity(1024);
    j.begin_object();
    j.field_u64("tuner_count", iptv.tuners.max_tuners() as u64);
    j.field_u64("active_tuners", iptv.tuners.active_count() as u64);
    j.field_array("channels", |j| {
        for ch in iptv.visible_channels() {
            let (now_prog, next_prog) = iptv.now_and_next(&ch.tvg_id, now_epoch);
            j.elem_object(|j| {
                j.field_str("guide_number", &ch.guide_number);
                j.field_str("tvg_id", &ch.tvg_id);
                j.field_str("name", &ch.display_name);
                j.field_str("group", &ch.group_title);
                j.field_str("logo_url", &ch.tvg_logo);
                j.field_bool("hd", ch.hd);
                j.field_bool("favorite", ch.favorite);
                j.field_str("tune_url", &format!("{}/auto/v{}", base, ch.guide_number));
                if let Some(p) = now_prog {
                    j.field_object("now", |j| {
                        j.field_str("title", &p.title);
                        j.field_str("category", &p.category);
                        j.field_u64("start_epoch", p.start_epoch);
                        j.field_u64("stop_epoch", p.stop_epoch);
                    });
                } else {
                    j.field_null("now");
                }
                if let Some(p) = next_prog {
                    j.field_object("next", |j| {
                        j.field_str("title", &p.title);
                        j.field_u64("start_epoch", p.start_epoch);
                        j.field_u64("stop_epoch", p.stop_epoch);
                    });
                } else {
                    j.field_null("next");
                }
            });
        }
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_iptv_groups(iptv: &IptvRegistry) -> HttpResponse {
    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_array("groups", |j| {
        for g in iptv.groups.values() {
            j.elem_object(|j| {
                j.field_str("name", &g.name);
                j.field_bool("enabled", g.enabled);
                j.field_u64("sort_order", g.sort_order as u64);
                if let Some(logo) = &g.logo_url {
                    j.field_str("logo_url", logo);
                } else {
                    j.field_null("logo_url");
                }
            });
        }
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_iptv_group_upsert(iptv: &mut IptvRegistry, req: &HttpRequest) -> HttpResponse {
    let body = req.body_str();
    let Some(name) = json::extract_str(body, "name") else {
        return HttpResponse::bad_request("missing group name");
    };
    let enabled = json::extract_bool(body, "enabled").unwrap_or(true);
    let sort_order = json::extract_u64(body, "sort_order").unwrap_or(iptv.groups.len() as u64) as u32;
    let logo_url = json::extract_str(body, "logo_url");
    iptv.upsert_group(name, enabled, sort_order, logo_url);
    HttpResponse::no_content()
}

fn handle_dvr_list_recordings(iptv: &IptvRegistry) -> HttpResponse {
    let mut j = JsonBuf::with_capacity(512);
    j.begin_object();
    j.field_array("recordings", |j| {
        for r in &iptv.recordings {
            j.elem_object(|j| {
                j.field_u64("id", r.id);
                j.field_str("channel_id", &r.channel_id);
                j.field_str("guide_number", &r.guide_number);
                j.field_str("title", &r.title);
                j.field_u64("start_epoch", r.start_epoch);
                j.field_u64("stop_epoch", r.stop_epoch);
                j.field_str("state", r.state.as_str());
                j.field_str("output_path", &r.output_path);
                j.field_u64("bytes_recorded", r.bytes_recorded);
                if let Some(lid) = r.lease_id {
                    j.field_u64("lease_id", lid);
                } else {
                    j.field_null("lease_id");
                }
            });
        }
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_dvr_schedule(iptv: &mut IptvRegistry, req: &HttpRequest) -> HttpResponse {
    if iptv.recordings.len() >= MAX_DVR_RECORDINGS {
        return HttpResponse::service_unavailable("maximum DVR recordings reached");
    }
    let body = req.body_str();
    let guide = json::extract_str(body, "guide_number").unwrap_or_default();
    let channel_id = json::extract_str(body, "channel_id")
        .or_else(|| iptv.channel_by_guide_number(&guide).map(|c| c.tvg_id.clone()))
        .unwrap_or_else(|| guide.clone());
    let Some(title) = json::extract_str(body, "title") else {
        return HttpResponse::bad_request("missing title");
    };
    let start_epoch = json::extract_u64(body, "start_epoch").unwrap_or(req.now_epoch);
    let stop_epoch = json::extract_u64(body, "stop_epoch")
        .unwrap_or_else(|| start_epoch.saturating_add(3600));
    if stop_epoch < start_epoch {
        return HttpResponse::bad_request("stop_epoch cannot precede start_epoch");
    }
    let pre_pad = json::extract_u64(body, "pre_pad_secs").unwrap_or(60).min(86_400);
    let post_pad = json::extract_u64(body, "post_pad_secs").unwrap_or(120).min(86_400);
    let id = iptv.schedule_recording(guide, channel_id, title, start_epoch, stop_epoch, pre_pad, post_pad, None);
    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_u64("id", id);
    j.field_str("state", "scheduled");
    j.end_object();
    HttpResponse::json(201, j.into_string())
}

fn handle_dvr_list_series_rules(iptv: &IptvRegistry) -> HttpResponse {
    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_array("rules", |j| {
        for r in &iptv.series_rules {
            j.elem_object(|j| {
                j.field_u64("id", r.id);
                j.field_str("title_contains", &r.title_contains);
                j.field_bool("enabled", r.enabled);
                j.field_u64("keep_max", r.keep_max as u64);
                j.field_u64("pre_pad_secs", r.pre_pad_secs);
                j.field_u64("post_pad_secs", r.post_pad_secs);
            });
        }
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_dvr_add_series_rule(iptv: &mut IptvRegistry, req: &HttpRequest) -> HttpResponse {
    if iptv.series_rules.len() >= MAX_SERIES_PASS_RULES {
        return HttpResponse::service_unavailable("maximum DVR series rules reached");
    }
    let body = req.body_str();
    let Some(title_contains) = json::extract_str(body, "title_contains") else {
        return HttpResponse::bad_request("missing title_contains");
    };
    let channel_id = json::extract_str(body, "channel_id");
    let category = json::extract_str(body, "category");
    let pre_pad = json::extract_u64(body, "pre_pad_secs").unwrap_or(60).min(86_400);
    let post_pad = json::extract_u64(body, "post_pad_secs").unwrap_or(120).min(86_400);
    let keep_max = json::extract_u64(body, "keep_max")
        .unwrap_or(10)
        .min(u32::MAX as u64) as u32;
    let id = iptv.add_series_pass(title_contains, channel_id, category, pre_pad, post_pad, keep_max);
    let scheduled = iptv.apply_series_passes(req.now_epoch);
    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_u64("id", id);
    j.field_u64("scheduled_count", scheduled as u64);
    j.end_object();
    HttpResponse::json(201, j.into_string())
}

fn handle_timeshift_list(iptv: &IptvRegistry) -> HttpResponse {
    let mut j = JsonBuf::new();
    j.begin_object();
    j.field_array("buffers", |j| {
        for b in &iptv.timeshift_buffers {
            j.elem_object(|j| {
                j.field_u64("buffer_id", b.buffer_id);
                j.field_u64("lease_id", b.lease_id);
                j.field_str("guide_number", &b.guide_number);
                j.field_str("channel_id", &b.channel_id);
                j.field_u64("capacity_bytes", b.capacity_bytes);
                j.field_u64("max_duration_secs", b.max_duration_secs as u64);
                j.field_u64("buffered_secs", b.buffered_secs as u64);
                j.field_bool("paused", b.paused);
            });
        }
    });
    j.end_object();
    HttpResponse::json(200, j.into_string())
}

fn handle_timeshift_open(iptv: &mut IptvRegistry, req: &HttpRequest) -> HttpResponse {
    let body = req.body_str();
    let Some(guide) = json::extract_str(body, "guide_number") else {
        return HttpResponse::bad_request("missing guide_number");
    };
    let max_secs = json::extract_u64(body, "max_duration_secs")
        .unwrap_or(1800)
        .min(86_400) as u32;
    let cap_bytes = json::extract_u64(body, "capacity_bytes")
        .unwrap_or(512 * 1024 * 1024)
        .clamp(16 * 1024 * 1024, MAX_TIMESHIFT_CAPACITY_BYTES);
    let client_id = req.header("X-Client-Id").unwrap_or("timeshift-ui");
    match iptv.open_timeshift(&guide, max_secs, cap_bytes, client_id, req.now_epoch) {
        Ok(b) => {
            let mut j = JsonBuf::new();
            j.begin_object();
            j.field_u64("buffer_id", b.buffer_id);
            j.field_u64("lease_id", b.lease_id);
            j.field_str("guide_number", &b.guide_number);
            j.field_u64("capacity_bytes", b.capacity_bytes);
            j.field_u64("max_duration_secs", b.max_duration_secs as u64);
            j.end_object();
            HttpResponse::json(201, j.into_string())
        }
        Err(TunerError::NoTunerAvailable) => HttpResponse::service_unavailable("no tuner available"),
        Err(TunerError::LeaseNotFound) => HttpResponse::not_found("channel not found"),
    }
}
