// SPDX-License-Identifier: GPL-3.0-only
//! Minimal RFC 4960 SCTP over DTLS + RFC 8832 DCEP for W3C `RTCDataChannel` (`#![no_std]` + `alloc`).
//!
//! Handles CRC32c packet checksums, the 4-way SCTP association handshake
//! (`INIT` / `INIT-ACK` / `COOKIE-ECHO` / `COOKIE-ACK`), ordered/unordered
//! reliable/partially-reliable `DATA` + `SACK` + `HEARTBEAT`, and DCEP
//! `DATA_CHANNEL_OPEN` / `DATA_CHANNEL_ACK` signaling on PPID 50.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

pub const SCTP_DEFAULT_PORT: u16 = 5000;
pub const MAX_MESSAGE_SIZE: usize = 262_144;

const CHUNK_DATA: u8 = 0;
const CHUNK_INIT: u8 = 1;
const CHUNK_INIT_ACK: u8 = 2;
const CHUNK_SACK: u8 = 3;
const CHUNK_HEARTBEAT: u8 = 4;
const CHUNK_HEARTBEAT_ACK: u8 = 5;
const CHUNK_ABORT: u8 = 6;
const CHUNK_SHUTDOWN: u8 = 7;
const CHUNK_SHUTDOWN_ACK: u8 = 8;
const CHUNK_COOKIE_ECHO: u8 = 10;
const CHUNK_COOKIE_ACK: u8 = 11;
const CHUNK_SHUTDOWN_COMPLETE: u8 = 14;

const PARAM_STATE_COOKIE: u16 = 0x0007;

pub const PPID_DCEP: u32 = 50;
pub const PPID_STRING: u32 = 51;
pub const PPID_BINARY: u32 = 53;
pub const PPID_STRING_EMPTY: u32 = 54;
pub const PPID_BINARY_EMPTY: u32 = 56;

const DCEP_ACK: u8 = 0x02;
const DCEP_OPEN: u8 = 0x03;

const FLAG_END: u8 = 0x01;
const FLAG_BEGIN: u8 = 0x02;
const FLAG_UNORDERED: u8 = 0x04;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssocState {
    New,
    CookieWait,
    CookieEchoed,
    Established,
    Closed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelState {
    Connecting,
    Open,
    Closing,
    Closed,
}

impl ChannelState {
    pub fn as_str(self) -> &'static str {
        match self {
            ChannelState::Connecting => "connecting",
            ChannelState::Open => "open",
            ChannelState::Closing => "closing",
            ChannelState::Closed => "closed",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ChannelConfig {
    pub label: String,
    pub ordered: bool,
    pub max_retransmits: Option<u16>,
    pub max_packet_life_time: Option<u16>,
    pub protocol: String,
    pub negotiated: bool,
    pub id: Option<u16>,
}

#[derive(Clone, Debug)]
pub struct DataChannel {
    pub dc_id: u32,
    pub stream_id: u16,
    pub label: String,
    pub ordered: bool,
    pub max_retransmits: Option<u16>,
    pub max_packet_life_time: Option<u16>,
    pub protocol: String,
    pub negotiated: bool,
    pub state: ChannelState,
    pub buffered_amount: usize,
    pub next_ssn: u16,
    pub open_sent: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SctpEvent {
    Open { dc_id: u32, stream_id: u16 },
    RemoteChannel {
        dc_id: u32,
        stream_id: u16,
        label: String,
        protocol: String,
        ordered: bool,
        max_retransmits: Option<u16>,
        max_packet_life_time: Option<u16>,
    },
    Message { dc_id: u32, binary: bool, data: Vec<u8> },
    Close { dc_id: u32 },
}

#[derive(Clone)]
struct PendingTx {
    tsn: u32,
    stream_id: u16,
    ssn: u16,
    ppid: u32,
    flags: u8,
    payload: Vec<u8>,
    sent_at: u64,
    tries: u32,
    max_retransmits: Option<u16>,
    expires_at: Option<u64>,
}

pub struct SctpAssoc {
    pub state: AssocState,
    pub local_port: u16,
    pub remote_port: u16,
    local_tag: u32,
    remote_tag: u32,
    next_tsn: u32,
    peer_cum_tsn: Option<u32>,
    is_client: bool,
    next_dc_id: u32,
    next_stream_even: u16,
    next_stream_odd: u16,
    pub channels: Vec<DataChannel>,
    out_packets: VecDeque<Vec<u8>>,
    tx_queue: VecDeque<PendingTx>,
    events: VecDeque<SctpEvent>,
    init_sent_at: u64,
    cookie_bytes: Vec<u8>,
    pub opened_count: u32,
    pub closed_count: u32,
}

impl SctpAssoc {
    pub fn new(seed: u32, is_client: bool) -> Self {
        let local_tag = (seed ^ 0x5A3C_19F7).max(1);
        let initial_tsn = seed.wrapping_mul(0x9E37_79B1) ^ 0x1234_0001;
        Self {
            state: AssocState::New,
            local_port: SCTP_DEFAULT_PORT,
            remote_port: SCTP_DEFAULT_PORT,
            local_tag,
            remote_tag: 0,
            next_tsn: initial_tsn,
            peer_cum_tsn: None,
            is_client,
            next_dc_id: 1,
            next_stream_even: 0,
            next_stream_odd: 1,
            channels: Vec::new(),
            out_packets: VecDeque::new(),
            tx_queue: VecDeque::new(),
            events: VecDeque::new(),
            init_sent_at: 0,
            cookie_bytes: Vec::new(),
            opened_count: 0,
            closed_count: 0,
        }
    }

    pub fn start(&mut self, now: u64) {
        if self.state != AssocState::New || !self.is_client {
            return;
        }
        self.state = AssocState::CookieWait;
        self.init_sent_at = now;
        self.send_init();
    }

    pub fn create_channel(&mut self, cfg: ChannelConfig) -> Result<(u32, u16), &'static str> {
        let stream_id = match cfg.id {
            Some(id) => {
                if self.channels.iter().any(|c| c.stream_id == id && c.state != ChannelState::Closed) {
                    return Err("DataChannel stream id already in use");
                }
                id
            }
            None => {
                let id = if self.is_client {
                    let s = self.next_stream_even;
                    self.next_stream_even = self.next_stream_even.saturating_add(2);
                    s
                } else {
                    let s = self.next_stream_odd;
                    self.next_stream_odd = self.next_stream_odd.saturating_add(2);
                    s
                };
                id
            }
        };
        let dc_id = self.next_dc_id;
        self.next_dc_id += 1;
        let open_now = cfg.negotiated && self.state == AssocState::Established;
        let state = if open_now { ChannelState::Open } else { ChannelState::Connecting };
        self.channels.push(DataChannel {
            dc_id,
            stream_id,
            label: cfg.label,
            ordered: cfg.ordered,
            max_retransmits: cfg.max_retransmits,
            max_packet_life_time: cfg.max_packet_life_time,
            protocol: cfg.protocol,
            negotiated: cfg.negotiated,
            state,
            buffered_amount: 0,
            next_ssn: 0,
            open_sent: false,
        });
        if open_now {
            self.opened_count += 1;
            self.events.push_back(SctpEvent::Open { dc_id, stream_id });
        } else if self.state == AssocState::Established {
            self.flush_pending_opens(0);
        }
        Ok((dc_id, stream_id))
    }

    pub fn send_message(&mut self, now: u64, dc_id: u32, binary: bool, data: &[u8]) -> Result<(), &'static str> {
        if data.len() > MAX_MESSAGE_SIZE {
            return Err("Message exceeds max-message-size");
        }
        let idx = self
            .channels
            .iter()
            .position(|c| c.dc_id == dc_id)
            .ok_or("Unknown DataChannel")?;
        if self.channels[idx].state != ChannelState::Open {
            return Err("RTCDataChannel.readyState is not 'open'");
        }
        let stream_id = self.channels[idx].stream_id;
        let ordered = self.channels[idx].ordered;
        let max_retransmits = self.channels[idx].max_retransmits;
        let max_life = self.channels[idx].max_packet_life_time;
        let ssn = if ordered {
            let s = self.channels[idx].next_ssn;
            self.channels[idx].next_ssn = s.wrapping_add(1);
            s
        } else {
            0
        };
        let ppid = if data.is_empty() {
            if binary { PPID_BINARY_EMPTY } else { PPID_STRING_EMPTY }
        } else if binary {
            PPID_BINARY
        } else {
            PPID_STRING
        };
        let flags = FLAG_BEGIN | FLAG_END | if ordered { 0 } else { FLAG_UNORDERED };
        let tsn = self.next_tsn;
        self.next_tsn = self.next_tsn.wrapping_add(1);
        let expires_at = max_life.map(|ms| now.saturating_add(ms as u64));
        let tx = PendingTx {
            tsn,
            stream_id,
            ssn,
            ppid,
            flags,
            payload: data.to_vec(),
            sent_at: now,
            tries: 1,
            max_retransmits,
            expires_at,
        };
        let pkt = self.encode_data_packet(&tx);
        self.out_packets.push_back(pkt);
        self.tx_queue.push_back(tx);
        Ok(())
    }

    pub fn close_channel(&mut self, dc_id: u32) {
        if let Some(c) = self.channels.iter_mut().find(|c| c.dc_id == dc_id) {
            if c.state != ChannelState::Closed {
                c.state = ChannelState::Closed;
                self.closed_count += 1;
                self.events.push_back(SctpEvent::Close { dc_id });
            }
        }
    }

    pub fn poll_transmit(&mut self) -> Option<Vec<u8>> {
        self.out_packets.pop_front()
    }

    pub fn poll_event(&mut self) -> Option<SctpEvent> {
        self.events.pop_front()
    }

    pub fn handle_timeout(&mut self, now: u64) {
        match self.state {
            AssocState::CookieWait if now >= self.init_sent_at + 500 => {
                self.init_sent_at = now;
                self.send_init();
            }
            AssocState::CookieEchoed if now >= self.init_sent_at + 500 && !self.cookie_bytes.is_empty() => {
                self.init_sent_at = now;
                let cookie = self.cookie_bytes.clone();
                self.send_cookie_echo(&cookie);
            }
            AssocState::Established => {
                if !self.tx_queue.is_empty() {
                    self.tx_queue.retain(|tx| {
                        if tx.expires_at.is_some_and(|exp| now >= exp) {
                            return false;
                        }
                        if tx.max_retransmits.is_some_and(|m| tx.tries > m as u32) {
                            return false;
                        }
                        true
                    });
                    let (local_port, remote_port, remote_tag) = (self.local_port, self.remote_port, self.remote_tag);
                    for tx in &mut self.tx_queue {
                        if now >= tx.sent_at.saturating_add(400) {
                            tx.sent_at = now;
                            tx.tries = tx.tries.saturating_add(1);
                            self.out_packets.push_back(encode_data_packet_raw(local_port, remote_port, remote_tag, tx));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    pub fn handle_packet(&mut self, now: u64, raw: &[u8]) {
        if raw.len() < 12 {
            return;
        }
        let expected_crc = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if crc32c_packet(raw) != expected_crc {
            return;
        }
        let _src_port = u16::from_be_bytes([raw[0], raw[1]]);
        let _dst_port = u16::from_be_bytes([raw[2], raw[3]]);
        let vtag = u32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]);

        let mut offset = 12usize;
        let mut need_sack = false;
        while offset + 4 <= raw.len() {
            let chunk_type = raw[offset];
            let chunk_flags = raw[offset + 1];
            let chunk_len = u16::from_be_bytes([raw[offset + 2], raw[offset + 3]]) as usize;
            if chunk_len < 4 || offset + chunk_len > raw.len() {
                break;
            }
            let body = &raw[offset + 4..offset + chunk_len];
            let padded_len = (chunk_len + 3) & !3;
            offset = offset.saturating_add(padded_len);

            if chunk_type != CHUNK_INIT && vtag != self.local_tag {
                continue;
            }
            match chunk_type {
                CHUNK_INIT => self.on_init(body),
                CHUNK_INIT_ACK => self.on_init_ack(now, body),
                CHUNK_COOKIE_ECHO => self.on_cookie_echo(now, body),
                CHUNK_COOKIE_ACK => self.on_cookie_ack(now),
                CHUNK_SACK => self.on_sack(body),
                CHUNK_DATA => {
                    if self.on_data(now, chunk_flags, body) {
                        need_sack = true;
                    }
                }
                CHUNK_HEARTBEAT => self.on_heartbeat(body),
                CHUNK_SHUTDOWN => {
                    self.send_simple_chunk(CHUNK_SHUTDOWN_ACK, &[]);
                    self.state = AssocState::Closed;
                }
                CHUNK_SHUTDOWN_ACK => {
                    self.send_simple_chunk(CHUNK_SHUTDOWN_COMPLETE, &[]);
                    self.state = AssocState::Closed;
                }
                CHUNK_ABORT | CHUNK_SHUTDOWN_COMPLETE => {
                    self.state = AssocState::Closed;
                }
                _ => {}
            }
        }
        if need_sack {
            self.send_sack();
        }
    }

    fn send_init(&mut self) {
        let mut body = Vec::with_capacity(16);
        body.extend_from_slice(&self.local_tag.to_be_bytes());
        body.extend_from_slice(&262_144u32.to_be_bytes()); // a_rwnd
        body.extend_from_slice(&1024u16.to_be_bytes()); // OS
        body.extend_from_slice(&1024u16.to_be_bytes()); // MIS
        body.extend_from_slice(&self.next_tsn.to_be_bytes());
        let pkt = self.wrap_packet(0, &[(CHUNK_INIT, 0, &body)]);
        self.out_packets.push_back(pkt);
    }

    fn on_init(&mut self, body: &[u8]) {
        if body.len() < 16 {
            return;
        }
        let init_tag = u32::from_be_bytes(body[0..4].try_into().unwrap());
        let initial_tsn = u32::from_be_bytes(body[12..16].try_into().unwrap());
        if init_tag == 0 {
            return;
        }
        self.remote_tag = init_tag;
        self.peer_cum_tsn = Some(initial_tsn.wrapping_sub(1));

        // State cookie parameter containing init_tag + initial_tsn.
        let mut cookie = Vec::with_capacity(12);
        cookie.extend_from_slice(&PARAM_STATE_COOKIE.to_be_bytes());
        cookie.extend_from_slice(&12u16.to_be_bytes());
        cookie.extend_from_slice(&init_tag.to_be_bytes());
        cookie.extend_from_slice(&initial_tsn.to_be_bytes());

        let mut ack_body = Vec::with_capacity(16 + cookie.len());
        ack_body.extend_from_slice(&self.local_tag.to_be_bytes());
        ack_body.extend_from_slice(&262_144u32.to_be_bytes());
        ack_body.extend_from_slice(&1024u16.to_be_bytes());
        ack_body.extend_from_slice(&1024u16.to_be_bytes());
        ack_body.extend_from_slice(&self.next_tsn.to_be_bytes());
        ack_body.extend_from_slice(&cookie);
        let pkt = self.wrap_packet(self.remote_tag, &[(CHUNK_INIT_ACK, 0, &ack_body)]);
        self.out_packets.push_back(pkt);
    }

    fn on_init_ack(&mut self, now: u64, body: &[u8]) {
        if self.state != AssocState::CookieWait || body.len() < 16 {
            return;
        }
        let r_tag = u32::from_be_bytes(body[0..4].try_into().unwrap());
        let initial_tsn = u32::from_be_bytes(body[12..16].try_into().unwrap());
        if r_tag == 0 {
            return;
        }
        self.remote_tag = r_tag;
        self.peer_cum_tsn = Some(initial_tsn.wrapping_sub(1));

        // Extract State Cookie TLV from parameters.
        let mut pos = 16usize;
        let mut cookie = None;
        while pos + 4 <= body.len() {
            let p_type = u16::from_be_bytes([body[pos], body[pos + 1]]);
            let p_len = u16::from_be_bytes([body[pos + 2], body[pos + 3]]) as usize;
            if p_len < 4 || pos + p_len > body.len() {
                break;
            }
            if p_type == PARAM_STATE_COOKIE {
                cookie = Some(body[pos + 4..pos + p_len].to_vec());
                break;
            }
            pos = pos.saturating_add((p_len + 3) & !3);
        }
        let cookie = cookie.unwrap_or_else(|| alloc::vec![1, 2, 3, 4]);
        self.cookie_bytes = cookie.clone();
        self.state = AssocState::CookieEchoed;
        self.init_sent_at = now;
        self.send_cookie_echo(&cookie);
    }

    fn send_cookie_echo(&mut self, cookie: &[u8]) {
        let pkt = self.wrap_packet(self.remote_tag, &[(CHUNK_COOKIE_ECHO, 0, cookie)]);
        self.out_packets.push_back(pkt);
    }

    fn on_cookie_echo(&mut self, now: u64, _body: &[u8]) {
        self.state = AssocState::Established;
        let pkt = self.wrap_packet(self.remote_tag, &[(CHUNK_COOKIE_ACK, 0, &[])]);
        self.out_packets.push_back(pkt);
        self.become_established(now);
    }

    fn on_cookie_ack(&mut self, now: u64) {
        if self.state == AssocState::CookieEchoed {
            self.state = AssocState::Established;
            self.cookie_bytes.clear();
            self.become_established(now);
        }
    }

    fn become_established(&mut self, now: u64) {
        for c in &mut self.channels {
            if c.negotiated && c.state == ChannelState::Connecting {
                c.state = ChannelState::Open;
                self.opened_count += 1;
                self.events.push_back(SctpEvent::Open {
                    dc_id: c.dc_id,
                    stream_id: c.stream_id,
                });
            }
        }
        self.flush_pending_opens(now);
    }

    fn flush_pending_opens(&mut self, now: u64) {
        let pending: Vec<(u16, u16, u32, String, String)> = self
            .channels
            .iter_mut()
            .filter(|c| !c.negotiated && !c.open_sent && c.state == ChannelState::Connecting)
            .map(|c| {
                c.open_sent = true;
                let (ctype, rparam) = if let Some(r) = c.max_retransmits {
                    (if c.ordered { 0x01 } else { 0x81 }, r as u32)
                } else if let Some(ms) = c.max_packet_life_time {
                    (if c.ordered { 0x02 } else { 0x82 }, ms as u32)
                } else {
                    (if c.ordered { 0x00 } else { 0x80 }, 0)
                };
                let ssn = c.next_ssn;
                c.next_ssn = ssn.wrapping_add(1);
                (c.stream_id, ssn, (ctype as u32) << 24 | (rparam & 0x00FF_FFFF), c.label.clone(), c.protocol.clone())
            })
            .collect();

        for (stream_id, ssn, packed_type, label, protocol) in pending {
            let ctype = (packed_type >> 24) as u8;
            let ch = self.channels.iter().find(|c| c.stream_id == stream_id).unwrap();
            let rparam = ch.max_retransmits.map(|v| v as u32).or_else(|| ch.max_packet_life_time.map(|v| v as u32)).unwrap_or(0);
            let mut dcep = Vec::with_capacity(12 + label.len() + protocol.len());
            dcep.push(DCEP_OPEN);
            dcep.push(ctype);
            dcep.extend_from_slice(&256u16.to_be_bytes()); // priority
            dcep.extend_from_slice(&rparam.to_be_bytes());
            dcep.extend_from_slice(&(label.len() as u16).to_be_bytes());
            dcep.extend_from_slice(&(protocol.len() as u16).to_be_bytes());
            dcep.extend_from_slice(label.as_bytes());
            dcep.extend_from_slice(protocol.as_bytes());

            let tsn = self.next_tsn;
            self.next_tsn = self.next_tsn.wrapping_add(1);
            let tx = PendingTx {
                tsn,
                stream_id,
                ssn,
                ppid: PPID_DCEP,
                flags: FLAG_BEGIN | FLAG_END,
                payload: dcep,
                sent_at: now,
                tries: 1,
                max_retransmits: None,
                expires_at: None,
            };
            let pkt = self.encode_data_packet(&tx);
            self.out_packets.push_back(pkt);
            self.tx_queue.push_back(tx);
        }
    }

    fn on_sack(&mut self, body: &[u8]) {
        if body.len() < 8 {
            return;
        }
        let cum_ack = u32::from_be_bytes(body[0..4].try_into().unwrap());
        // TSNs are enqueued in strictly increasing order, so cumulative ACK pops from the front in O(1) amortized.
        while self.tx_queue.front().is_some_and(|tx| !wrapping_gt(tx.tsn, cum_ack)) {
            self.tx_queue.pop_front();
        }
    }

    fn on_data(&mut self, _now: u64, _flags: u8, body: &[u8]) -> bool {
        if body.len() < 12 {
            return false;
        }
        let tsn = u32::from_be_bytes(body[0..4].try_into().unwrap());
        let stream_id = u16::from_be_bytes([body[4], body[5]]);
        let _ssn = u16::from_be_bytes([body[6], body[7]]);
        let ppid = u32::from_be_bytes(body[8..12].try_into().unwrap());
        let payload = &body[12..];

        let is_dup = match self.peer_cum_tsn {
            Some(cum) => !wrapping_gt(tsn, cum),
            None => false,
        };
        if self.peer_cum_tsn.is_none_or(|cum| wrapping_gt(tsn, cum)) {
            self.peer_cum_tsn = Some(tsn);
        }
        if is_dup {
            return true;
        }

        match ppid {
            PPID_DCEP => self.on_dcep(stream_id, payload),
            PPID_STRING | PPID_STRING_EMPTY => {
                if let Some(c) = self.channels.iter().find(|c| c.stream_id == stream_id && c.state == ChannelState::Open) {
                    let data = if ppid == PPID_STRING_EMPTY { Vec::new() } else { payload.to_vec() };
                    self.events.push_back(SctpEvent::Message { dc_id: c.dc_id, binary: false, data });
                }
            }
            PPID_BINARY | PPID_BINARY_EMPTY => {
                if let Some(c) = self.channels.iter().find(|c| c.stream_id == stream_id && c.state == ChannelState::Open) {
                    let data = if ppid == PPID_BINARY_EMPTY { Vec::new() } else { payload.to_vec() };
                    self.events.push_back(SctpEvent::Message { dc_id: c.dc_id, binary: true, data });
                }
            }
            _ => {}
        }
        true
    }

    fn on_dcep(&mut self, stream_id: u16, payload: &[u8]) {
        let Some(&msg_type) = payload.first() else { return };
        match msg_type {
            DCEP_OPEN if payload.len() >= 12 => {
                let ctype = payload[1];
                let rparam = u32::from_be_bytes(payload[4..8].try_into().unwrap());
                let label_len = u16::from_be_bytes([payload[8], payload[9]]) as usize;
                let proto_len = u16::from_be_bytes([payload[10], payload[11]]) as usize;
                if 12usize.saturating_add(label_len).saturating_add(proto_len) > payload.len() {
                    return;
                }
                let label = String::from_utf8_lossy(&payload[12..12 + label_len]).into_owned();
                let protocol = String::from_utf8_lossy(&payload[12 + label_len..12 + label_len + proto_len]).into_owned();
                let ordered = (ctype & 0x80) == 0;
                let base_type = ctype & 0x7F;
                let max_retransmits = (base_type == 0x01).then_some(rparam as u16);
                let max_packet_life_time = (base_type == 0x02).then_some(rparam as u16);

                let dc_id = if let Some(existing) = self.channels.iter_mut().find(|c| c.stream_id == stream_id) {
                    existing.state = ChannelState::Open;
                    existing.dc_id
                } else {
                    let dc_id = self.next_dc_id;
                    self.next_dc_id += 1;
                    self.channels.push(DataChannel {
                        dc_id,
                        stream_id,
                        label: label.clone(),
                        ordered,
                        max_retransmits,
                        max_packet_life_time,
                        protocol: protocol.clone(),
                        negotiated: false,
                        state: ChannelState::Open,
                        buffered_amount: 0,
                        next_ssn: 0,
                        open_sent: true,
                    });
                    self.opened_count += 1;
                    self.events.push_back(SctpEvent::RemoteChannel {
                        dc_id,
                        stream_id,
                        label,
                        protocol,
                        ordered,
                        max_retransmits,
                        max_packet_life_time,
                    });
                    dc_id
                };
                let _ = dc_id;
                // Send DATA_CHANNEL_ACK on the same stream.
                let tsn = self.next_tsn;
                self.next_tsn = self.next_tsn.wrapping_add(1);
                let tx = PendingTx {
                    tsn,
                    stream_id,
                    ssn: 0,
                    ppid: PPID_DCEP,
                    flags: FLAG_BEGIN | FLAG_END,
                    payload: alloc::vec![DCEP_ACK],
                    sent_at: 0,
                    tries: 1,
                    max_retransmits: None,
                    expires_at: None,
                };
                let pkt = self.encode_data_packet(&tx);
                self.out_packets.push_back(pkt);
                self.tx_queue.push_back(tx);
            }
            DCEP_ACK => {
                if let Some(c) = self.channels.iter_mut().find(|c| c.stream_id == stream_id && c.state == ChannelState::Connecting) {
                    c.state = ChannelState::Open;
                    self.opened_count += 1;
                    self.events.push_back(SctpEvent::Open { dc_id: c.dc_id, stream_id });
                }
            }
            _ => {}
        }
    }

    fn on_heartbeat(&mut self, body: &[u8]) {
        self.send_simple_chunk(CHUNK_HEARTBEAT_ACK, body);
    }

    fn send_sack(&mut self) {
        let cum = self.peer_cum_tsn.unwrap_or(0);
        let mut body = Vec::with_capacity(12);
        body.extend_from_slice(&cum.to_be_bytes());
        body.extend_from_slice(&262_144u32.to_be_bytes());
        body.extend_from_slice(&0u16.to_be_bytes());
        body.extend_from_slice(&0u16.to_be_bytes());
        self.send_simple_chunk(CHUNK_SACK, &body);
    }

    fn send_simple_chunk(&mut self, ctype: u8, body: &[u8]) {
        let pkt = self.wrap_packet(self.remote_tag, &[(ctype, 0, body)]);
        self.out_packets.push_back(pkt);
    }

    fn encode_data_packet(&self, tx: &PendingTx) -> Vec<u8> {
        encode_data_packet_raw(self.local_port, self.remote_port, self.remote_tag, tx)
    }

    fn wrap_packet(&self, vtag: u32, chunks: &[(u8, u8, &[u8])]) -> Vec<u8> {
        let mut total = 12usize;
        for &(_, _, body) in chunks {
            total += (4 + body.len() + 3) & !3;
        }
        let mut pkt = Vec::with_capacity(total);
        pkt.extend_from_slice(&self.local_port.to_be_bytes());
        pkt.extend_from_slice(&self.remote_port.to_be_bytes());
        pkt.extend_from_slice(&vtag.to_be_bytes());
        pkt.extend_from_slice(&[0u8; 4]); // placeholder for CRC32c
        for &(ctype, flags, body) in chunks {
            let len = 4 + body.len();
            pkt.push(ctype);
            pkt.push(flags);
            pkt.extend_from_slice(&(len as u16).to_be_bytes());
            pkt.extend_from_slice(body);
            let pad = (4 - (pkt.len() & 3)) & 3;
            pkt.resize(pkt.len() + pad, 0);
        }
        let crc = crc32c_packet(&pkt);
        pkt[8..12].copy_from_slice(&crc.to_le_bytes());
        pkt
    }
}

/// Single-allocation SCTP DATA packet builder (avoids intermediate body Vec + reallocations).
fn encode_data_packet_raw(local_port: u16, remote_port: u16, remote_tag: u32, tx: &PendingTx) -> Vec<u8> {
    let chunk_len = 16 + tx.payload.len();
    let padded_chunk = (chunk_len + 3) & !3;
    let total = 12 + padded_chunk;
    let mut pkt = Vec::with_capacity(total);
    pkt.extend_from_slice(&local_port.to_be_bytes());
    pkt.extend_from_slice(&remote_port.to_be_bytes());
    pkt.extend_from_slice(&remote_tag.to_be_bytes());
    pkt.extend_from_slice(&[0u8; 4]); // placeholder for CRC32c
    pkt.push(CHUNK_DATA);
    pkt.push(tx.flags);
    pkt.extend_from_slice(&(chunk_len as u16).to_be_bytes());
    pkt.extend_from_slice(&tx.tsn.to_be_bytes());
    pkt.extend_from_slice(&tx.stream_id.to_be_bytes());
    pkt.extend_from_slice(&tx.ssn.to_be_bytes());
    pkt.extend_from_slice(&tx.ppid.to_be_bytes());
    pkt.extend_from_slice(&tx.payload);
    pkt.resize(total, 0);
    let crc = crc32c_packet(&pkt);
    pkt[8..12].copy_from_slice(&crc.to_le_bytes());
    pkt
}

#[inline]
fn wrapping_gt(a: u32, b: u32) -> bool {
    a != b && a.wrapping_sub(b) < 0x8000_0000
}

const fn build_crc32c_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            let mask = (c & 1).wrapping_neg();
            c = (c >> 1) ^ (0x82F6_3B78 & mask);
            bit += 1;
        }
        tables[0][i] = c;
        i += 1;
    }
    let mut k = 1usize;
    while k < 8 {
        let mut j = 0usize;
        while j < 256 {
            let prev = tables[k - 1][j];
            tables[k][j] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            j += 1;
        }
        k += 1;
    }
    tables
}

const CRC32C_TABLES: [[u32; 256]; 8] = build_crc32c_tables();

/// RFC 4960 Appendix B / RFC 3309 Castagnoli CRC32c with bytes 8..12 zeroed (slicing-by-8).
pub fn crc32c_packet(pkt: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    if pkt.len() < 12 {
        for (i, &byte) in pkt.iter().enumerate() {
            let b = if (8..12).contains(&i) { 0 } else { byte };
            crc = (crc >> 8) ^ CRC32C_TABLES[0][((crc ^ b as u32) & 0xFF) as usize];
        }
        return !crc;
    }
    let t = &CRC32C_TABLES;
    // Bytes 0..8 via one slicing-by-8 step.
    let lo = u32::from_le_bytes([pkt[0], pkt[1], pkt[2], pkt[3]]) ^ crc;
    let hi = u32::from_le_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]);
    crc = t[7][(lo & 0xFF) as usize]
        ^ t[6][((lo >> 8) & 0xFF) as usize]
        ^ t[5][((lo >> 16) & 0xFF) as usize]
        ^ t[4][((lo >> 24) & 0xFF) as usize]
        ^ t[3][(hi & 0xFF) as usize]
        ^ t[2][((hi >> 8) & 0xFF) as usize]
        ^ t[1][((hi >> 16) & 0xFF) as usize]
        ^ t[0][((hi >> 24) & 0xFF) as usize];
    // Bytes 8..12 treated as 4 zero bytes via slicing-by-4.
    crc = t[3][(crc & 0xFF) as usize]
        ^ t[2][((crc >> 8) & 0xFF) as usize]
        ^ t[1][((crc >> 16) & 0xFF) as usize]
        ^ t[0][((crc >> 24) & 0xFF) as usize];
    // Remaining payload in 8-byte SWAR chunks.
    let mut chunks = pkt[12..].chunks_exact(8);
    for c in &mut chunks {
        let lo = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) ^ crc;
        let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        crc = t[7][(lo & 0xFF) as usize]
            ^ t[6][((lo >> 8) & 0xFF) as usize]
            ^ t[5][((lo >> 16) & 0xFF) as usize]
            ^ t[4][((lo >> 24) & 0xFF) as usize]
            ^ t[3][(hi & 0xFF) as usize]
            ^ t[2][((hi >> 8) & 0xFF) as usize]
            ^ t[1][((hi >> 16) & 0xFF) as usize]
            ^ t[0][((hi >> 24) & 0xFF) as usize];
    }
    for &b in chunks.remainder() {
        crc = (crc >> 8) ^ t[0][((crc ^ b as u32) & 0xFF) as usize];
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sctp_handshake_and_dcep_datachannel_exchange() {
        let mut a = SctpAssoc::new(111, true);
        let mut b = SctpAssoc::new(222, false);

        let (dc_a, stream_a) = a
            .create_channel(ChannelConfig {
                label: "chat".into(),
                ordered: true,
                max_retransmits: None,
                max_packet_life_time: None,
                protocol: "json".into(),
                negotiated: false,
                id: None,
            })
            .unwrap();
        assert_eq!(stream_a, 0);

        a.start(10);
        for step in 0..10 {
            let now = 10 + step * 5;
            while let Some(pkt) = a.poll_transmit() {
                b.handle_packet(now, &pkt);
            }
            while let Some(pkt) = b.poll_transmit() {
                a.handle_packet(now, &pkt);
            }
        }
        assert_eq!(a.state, AssocState::Established);
        assert_eq!(b.state, AssocState::Established);

        let mut a_open = false;
        while let Some(ev) = a.poll_event() {
            if matches!(ev, SctpEvent::Open { dc_id, .. } if dc_id == dc_a) {
                a_open = true;
            }
        }
        assert!(a_open);

        let mut dc_b = None;
        while let Some(ev) = b.poll_event() {
            if let SctpEvent::RemoteChannel { dc_id, label, protocol, ordered, .. } = ev {
                assert_eq!(label, "chat");
                assert_eq!(protocol, "json");
                assert!(ordered);
                dc_b = Some(dc_id);
            }
        }
        let dc_b = dc_b.expect("remote datachannel event");

        a.send_message(100, dc_a, false, b"hello sctp").unwrap();
        b.send_message(100, dc_b, true, &[1, 2, 3, 4]).unwrap();
        while let Some(pkt) = a.poll_transmit() {
            b.handle_packet(105, &pkt);
        }
        while let Some(pkt) = b.poll_transmit() {
            a.handle_packet(105, &pkt);
        }

        assert_eq!(
            b.poll_event(),
            Some(SctpEvent::Message {
                dc_id: dc_b,
                binary: false,
                data: b"hello sctp".to_vec()
            })
        );
        assert_eq!(
            a.poll_event(),
            Some(SctpEvent::Message {
                dc_id: dc_a,
                binary: true,
                data: vec![1, 2, 3, 4]
            })
        );
    }
}
