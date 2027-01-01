// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial edge-case, and paired `--release` microbenchmark suite for:
//! - `sex_web::webrtc_realtime`
//! - `sex_web::devtools_profiler`
//! - `sex_web::oopif_isolation`

use sex_web::devtools_profiler::{
    BoxModelMetrics, BoxRect, CacheStatus, CpuFlamegraph, CssDeclaration, DomInspector, EdgeSizes,
    GpuApi, GpuCallKind, GpuDrawRecord, GpuFrameInspector, HeapObject, HeapSnapshot, HttpHeader,
    JsDebugValue, JsDebugger, MatchedRule, NetTimingEntry, NetworkWaterfall, SampleFrame,
    Specificity, StepMode, export_har_json_with_redaction,
};
use sex_web::oopif_isolation::{
    CspFrameAncestors, FrameError, FrameNavigationPolicy, FrameTree, MAX_IFRAME_DEPTH,
    MAX_PKU_DOMAINS, Origin, OriginTuple, PostMessageEnvelope, PostMessageError, SandboxFlags,
    SiteIsolationManager, TargetOrigin, Transferable, XFrameOptions,
};
use sex_web::webrtc_realtime::{
    ChannelReliability, DataChannel, DataChannelFrame, IceAddress, IceAgent, IceCandidate,
    IceCandidateType, IceCheckState, IceIp, IceRole, RTP_MIN_HEADER_LEN, RtcpFeedback, RtpError,
    RtpPacket, SRTP_AUTH_TAG_LEN, STUN_FINGERPRINT_XOR, STUN_HEADER_LEN, STUN_MAGIC_COOKIE,
    SrtpError, SrtpReplayWindow, SrtpSession, StunAttribute, StunError, StunMessage,
    VP8_DESCRIPTOR_LEN, Vp8FrameReassembler, Vp8RtpPacketizer, compute_pair_priority, crc32_ieee,
    rtp_seq_cmp,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

// ============================================================================
// Embedded Verbatim `origin/master` Baseline Reference Implementations
// ============================================================================

mod baseline {
    use super::*;
    use core::cmp::Ordering;
    use sha2::{Digest, Sha256};

    fn sha256(parts: &[&[u8]]) -> [u8; 32] {
        let mut hasher = Sha256::new();
        for part in parts {
            hasher.update(part);
        }
        hasher.finalize().into()
    }

    fn hmac_sha256(key: &[u8], parts: &[&[u8]]) -> [u8; 32] {
        let mut k_block = [0u8; 64];
        if key.len() > 64 {
            let hashed = sha256(&[key]);
            k_block[..32].copy_from_slice(&hashed);
        } else {
            k_block[..key.len()].copy_from_slice(key);
        }
        let mut ipad = [0x36u8; 64];
        let mut opad = [0x5cu8; 64];
        for i in 0..64 {
            ipad[i] ^= k_block[i];
            opad[i] ^= k_block[i];
        }
        let mut inner_parts: Vec<&[u8]> = Vec::with_capacity(parts.len() + 1);
        inner_parts.push(&ipad);
        for p in parts {
            inner_parts.push(p);
        }
        let inner = sha256(&inner_parts);
        sha256(&[&opad, &inner])
    }

    fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
        if a.len() != b.len() {
            return false;
        }
        let mut diff = 0u8;
        for i in 0..a.len() {
            diff |= a[i] ^ b[i];
        }
        diff == 0
    }

    // --- Baseline STUN encode ---
    pub fn stun_encode_with_fingerprint(msg: &StunMessage) -> Vec<u8> {
        let mut attrs_buf = Vec::new();
        for attr in &msg.attributes {
            if matches!(attr, StunAttribute::Fingerprint(_)) {
                continue;
            }
            let (attr_type, value): (u16, Vec<u8>) = match attr {
                StunAttribute::Username(u) => (0x0006, u.as_bytes().to_vec()),
                StunAttribute::ErrorCode { code, reason } => {
                    let mut v = vec![0, 0, (*code / 100) as u8 & 0x07, (*code % 100) as u8];
                    v.extend_from_slice(reason.as_bytes());
                    (0x0009, v)
                }
                StunAttribute::XorMappedAddress(addr) => {
                    let xport = (addr.port ^ ((STUN_MAGIC_COOKIE >> 16) as u16)).to_be_bytes();
                    let cookie = STUN_MAGIC_COOKIE.to_be_bytes();
                    let mut v = match addr.ip {
                        IceIp::V4(o) => vec![
                            0,
                            0x01,
                            xport[0],
                            xport[1],
                            o[0] ^ cookie[0],
                            o[1] ^ cookie[1],
                            o[2] ^ cookie[2],
                            o[3] ^ cookie[3],
                        ],
                        IceIp::V6(o) => {
                            let mut b = vec![0, 0x02, xport[0], xport[1]];
                            for i in 0..4 {
                                b.push(o[i] ^ cookie[i]);
                            }
                            for i in 0..12 {
                                b.push(o[4 + i] ^ msg.transaction_id[i]);
                            }
                            b
                        }
                    };
                    v.shrink_to_fit();
                    (0x0020, v)
                }
                StunAttribute::Priority(p) => (0x0024, p.to_be_bytes().to_vec()),
                StunAttribute::UseCandidate => (0x0025, Vec::new()),
                StunAttribute::IceControlled(tb) => (0x8029, tb.to_be_bytes().to_vec()),
                StunAttribute::IceControlling(tb) => (0x802A, tb.to_be_bytes().to_vec()),
                StunAttribute::Fingerprint(fp) => (0x8028, fp.to_be_bytes().to_vec()),
                StunAttribute::Unknown { attr_type, value } => (*attr_type, value.clone()),
            };
            attrs_buf.extend_from_slice(&attr_type.to_be_bytes());
            attrs_buf.extend_from_slice(&(value.len() as u16).to_be_bytes());
            attrs_buf.extend_from_slice(&value);
            for _ in 0..((4 - (value.len() % 4)) % 4) {
                attrs_buf.push(0);
            }
        }
        let msg_len = (attrs_buf.len() + 8) as u16;
        let m: u16 = match msg.method {
            sex_web::webrtc_realtime::StunMethod::Binding => 0x0001,
            sex_web::webrtc_realtime::StunMethod::Other(v) => v & 0x0FFF,
        };
        let c: u16 = match msg.class {
            sex_web::webrtc_realtime::StunClass::Request => 0b00,
            sex_web::webrtc_realtime::StunClass::Indication => 0b01,
            sex_web::webrtc_realtime::StunClass::SuccessResponse => 0b10,
            sex_web::webrtc_realtime::StunClass::ErrorResponse => 0b11,
        };
        let msg_type = (m & 0x000F)
            | ((c & 1) << 4)
            | ((m & 0x0070) << 1)
            | (((c >> 1) & 1) << 8)
            | ((m & 0x0F80) << 2);

        let mut out = Vec::with_capacity(STUN_HEADER_LEN + attrs_buf.len() + 8);
        out.extend_from_slice(&msg_type.to_be_bytes());
        out.extend_from_slice(&msg_len.to_be_bytes());
        out.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
        out.extend_from_slice(&msg.transaction_id);
        out.extend_from_slice(&attrs_buf);
        let fp = crc32_ieee(&out) ^ STUN_FINGERPRINT_XOR;
        out.extend_from_slice(&0x8028u16.to_be_bytes());
        out.extend_from_slice(&4u16.to_be_bytes());
        out.extend_from_slice(&fp.to_be_bytes());
        out
    }

    // --- Baseline ICE form_checklist ---
    pub fn ice_form_checklist(
        role: IceRole,
        local_candidates: &[IceCandidate],
        remote_candidates: &[IceCandidate],
    ) -> Vec<(String, u64, IceCheckState)> {
        let mut checklist: Vec<(String, u64, IceCheckState)> = Vec::new();
        for local in local_candidates {
            for remote in remote_candidates {
                if local.component_id != remote.component_id
                    || !local.address.ip.same_family(&remote.address.ip)
                {
                    continue;
                }
                let priority = match role {
                    IceRole::Controlling => compute_pair_priority(local.priority, remote.priority),
                    IceRole::Controlled => compute_pair_priority(remote.priority, local.priority),
                };
                let mut foundation =
                    String::with_capacity(local.foundation.len() + 1 + remote.foundation.len());
                foundation.push_str(&local.foundation);
                foundation.push(':');
                foundation.push_str(&remote.foundation);
                checklist.push((foundation, priority, IceCheckState::Frozen));
            }
        }
        checklist.sort_by(|a, b| b.1.cmp(&a.1));
        let mut seen_foundations: Vec<String> = Vec::new();
        for pair in &mut checklist {
            if !seen_foundations.iter().any(|f| f == &pair.0) {
                pair.2 = IceCheckState::Waiting;
                seen_foundations.push(pair.0.clone());
            }
        }
        checklist
    }

    // --- Baseline SRTP Session ---
    pub struct BaselineSrtpSession {
        enc_key: [u8; 32],
        auth_key: [u8; 32],
        salt: [u8; 14],
        send_initialized: bool,
        send_last_seq: u16,
        send_roc: u32,
        recv_initialized: bool,
        recv_s_l: u16,
        recv_roc: u32,
        replay_window: SrtpReplayWindow,
    }

    impl BaselineSrtpSession {
        pub fn new(master_key: &[u8; 16], master_salt: &[u8; 14]) -> Self {
            Self {
                enc_key: sha256(&[b"SRTP-ENC", master_key, master_salt]),
                auth_key: sha256(&[b"SRTP-AUTH", master_key, master_salt]),
                salt: *master_salt,
                send_initialized: false,
                send_last_seq: 0,
                send_roc: 0,
                recv_initialized: false,
                recv_s_l: 0,
                recv_roc: 0,
                replay_window: SrtpReplayWindow::new(),
            }
        }

        fn apply_keystream(&self, ssrc: u32, index: u64, data: &mut [u8]) {
            let ssrc_be = ssrc.to_be_bytes();
            let idx_be = index.to_be_bytes();
            let mut block_counter: u32 = 0;
            let mut offset = 0;
            while offset < data.len() {
                let ctr_be = block_counter.to_be_bytes();
                let ks = sha256(&[&self.enc_key, &self.salt, &ssrc_be, &idx_be, &ctr_be]);
                let take = (data.len() - offset).min(32);
                for i in 0..take {
                    data[offset + i] ^= ks[i];
                }
                offset += take;
                block_counter = block_counter.wrapping_add(1);
            }
        }

        fn compute_auth_tag(&self, auth_portion: &[u8], roc: u32) -> [u8; SRTP_AUTH_TAG_LEN] {
            let roc_be = roc.to_be_bytes();
            let full = hmac_sha256(&self.auth_key, &[auth_portion, &roc_be]);
            let mut tag = [0u8; SRTP_AUTH_TAG_LEN];
            tag.copy_from_slice(&full[..SRTP_AUTH_TAG_LEN]);
            tag
        }

        pub fn protect(&mut self, packet: &RtpPacket) -> Vec<u8> {
            let seq = packet.sequence_number;
            let v = if !self.send_initialized {
                self.send_initialized = true;
                self.send_last_seq = seq;
                self.send_roc
            } else if self.send_last_seq >= 32_768
                && seq < self.send_last_seq
                && (self.send_last_seq - seq) > 32_768
            {
                self.send_roc = self.send_roc.wrapping_add(1);
                self.send_last_seq = seq;
                self.send_roc
            } else if self.send_last_seq < 32_768
                && seq > self.send_last_seq
                && (seq - self.send_last_seq) > 32_768
            {
                self.send_roc.saturating_sub(1)
            } else {
                if seq > self.send_last_seq {
                    self.send_last_seq = seq;
                }
                self.send_roc
            };
            let index = (u64::from(v) << 16) | u64::from(seq);
            let header = packet.encode_header();
            let mut encrypted_payload = packet.payload.clone();
            self.apply_keystream(packet.ssrc, index, &mut encrypted_payload);
            let mut out =
                Vec::with_capacity(header.len() + encrypted_payload.len() + SRTP_AUTH_TAG_LEN);
            out.extend_from_slice(&header);
            out.extend_from_slice(&encrypted_payload);
            let tag = self.compute_auth_tag(&out, v);
            out.extend_from_slice(&tag);
            out
        }

        fn estimate_index(&self, seq: u16) -> Result<(u32, u64), SrtpError> {
            if !self.recv_initialized {
                return Ok((self.recv_roc, (u64::from(self.recv_roc) << 16) | u64::from(seq)));
            }
            let s_l = self.recv_s_l;
            let v = if s_l < 32_768 {
                if seq > s_l && (seq - s_l) > 32_768 {
                    self.recv_roc.checked_sub(1).ok_or(SrtpError::ReplayTooOld)?
                } else {
                    self.recv_roc
                }
            } else if s_l > seq && (s_l - seq) > 32_768 {
                self.recv_roc.wrapping_add(1)
            } else {
                self.recv_roc
            };
            Ok((v, (u64::from(v) << 16) | u64::from(seq)))
        }

        pub fn unprotect(&mut self, raw: &[u8]) -> Result<(RtpPacket, u64), SrtpError> {
            if raw.len() < RTP_MIN_HEADER_LEN + SRTP_AUTH_TAG_LEN {
                return Err(SrtpError::PacketTooShort);
            }
            let auth_len = raw.len() - SRTP_AUTH_TAG_LEN;
            let auth_portion = &raw[..auth_len];
            let recv_tag = &raw[auth_len..];
            let mut rtp = RtpPacket::decode(auth_portion).map_err(SrtpError::InvalidRtp)?;
            let (v, index) = self.estimate_index(rtp.sequence_number)?;
            self.replay_window.check(index)?;
            let expected = self.compute_auth_tag(auth_portion, v);
            if !constant_time_eq(recv_tag, &expected) {
                return Err(SrtpError::AuthenticationFailed);
            }
            self.apply_keystream(rtp.ssrc, index, &mut rtp.payload);
            self.replay_window.accept(index);
            if !self.recv_initialized {
                self.recv_initialized = true;
                self.recv_roc = v;
                self.recv_s_l = rtp.sequence_number;
            } else if index > ((u64::from(self.recv_roc) << 16) | u64::from(self.recv_s_l)) {
                self.recv_roc = v;
                self.recv_s_l = rtp.sequence_number;
            }
            Ok((rtp, index))
        }
    }

    // --- Baseline VP8 Reassembler ---
    #[derive(Clone)]
    struct BaseVp8Pkt {
        seq: u16,
        timestamp: u32,
        picture_id: u16,
        is_start: bool,
        is_end: bool,
        is_keyframe: bool,
        data: Vec<u8>,
    }

    pub struct BaselineVp8Reassembler {
        initialized: bool,
        highest_seq: u16,
        packets: BTreeMap<u16, BaseVp8Pkt>,
        missing_seqs: BTreeMap<u16, u8>,
    }

    impl BaselineVp8Reassembler {
        pub fn new() -> Self {
            Self {
                initialized: false,
                highest_seq: 0,
                packets: BTreeMap::new(),
                missing_seqs: BTreeMap::new(),
            }
        }

        pub fn push_packet(&mut self, pkt: &RtpPacket) -> Option<(u32, u16, bool, Vec<u8>)> {
            if pkt.payload.len() < VP8_DESCRIPTOR_LEN {
                return None;
            }
            let b0 = pkt.payload[0];
            let is_start = (b0 & 0x10) != 0;
            let is_keyframe = (b0 & 0x20) == 0;
            let pic_id = u16::from_be_bytes([pkt.payload[2], pkt.payload[3]]) & 0x7FFF;
            let seq = pkt.sequence_number;
            if !self.initialized {
                self.initialized = true;
                self.highest_seq = seq;
            } else {
                match rtp_seq_cmp(seq, self.highest_seq) {
                    Ordering::Greater => {
                        let mut s = self.highest_seq.wrapping_add(1);
                        while s != seq {
                            self.missing_seqs.entry(s).or_insert(0);
                            s = s.wrapping_add(1);
                        }
                        self.highest_seq = seq;
                    }
                    Ordering::Less => {
                        self.missing_seqs.remove(&seq);
                    }
                    Ordering::Equal => {}
                }
            }
            let target_ts = pkt.timestamp;
            self.packets.insert(
                seq,
                BaseVp8Pkt {
                    seq,
                    timestamp: target_ts,
                    picture_id: pic_id,
                    is_start,
                    is_end: pkt.marker,
                    is_keyframe,
                    data: pkt.payload[VP8_DESCRIPTOR_LEN..].to_vec(),
                },
            );

            let mut start_seq = None;
            let mut end_seq = None;
            for p in self.packets.values() {
                if p.timestamp == target_ts {
                    if p.is_start {
                        start_seq = Some(p.seq);
                    }
                    if p.is_end {
                        end_seq = Some(p.seq);
                    }
                }
            }
            let (start, end) = (start_seq?, end_seq?);
            if rtp_seq_cmp(start, end) == Ordering::Greater {
                return None;
            }
            let mut seqs = Vec::new();
            let mut cur = start;
            loop {
                let p = self.packets.get(&cur)?;
                if p.timestamp != target_ts {
                    return None;
                }
                seqs.push(cur);
                if cur == end {
                    break;
                }
                cur = cur.wrapping_add(1);
            }
            let first = self.packets.get(&start)?;
            let (picture_id, is_kf) = (first.picture_id, first.is_keyframe);
            let mut data = Vec::new();
            for s in seqs {
                if let Some(p) = self.packets.remove(&s) {
                    data.extend_from_slice(&p.data);
                }
            }
            Some((target_ts, picture_id, is_kf, data))
        }

        pub fn missing_sequences(&self) -> Vec<u16> {
            let mut lost: Vec<u16> = self.missing_seqs.keys().copied().collect();
            lost.sort_by(|a, b| rtp_seq_cmp(*a, *b));
            lost
        }
    }

    // --- Baseline DataChannel (BTreeMap-backed) ---
    pub struct BaselineDataChannel {
        next_send_seq: u32,
        in_flight: BTreeMap<u32, (Vec<u8>, u64)>,
        next_deliver_seq: u32,
        reorder: BTreeMap<u32, Vec<u8>>,
        inbox: Vec<(u32, Vec<u8>)>,
    }

    impl BaselineDataChannel {
        pub fn new() -> Self {
            Self {
                next_send_seq: 0,
                in_flight: BTreeMap::new(),
                next_deliver_seq: 0,
                reorder: BTreeMap::new(),
                inbox: Vec::new(),
            }
        }
        pub fn send(&mut self, payload: Vec<u8>, now_ms: u64) -> DataChannelFrame {
            let seq = self.next_send_seq;
            self.next_send_seq = self.next_send_seq.wrapping_add(1);
            self.in_flight.insert(seq, (payload.clone(), now_ms));
            DataChannelFrame::Data { seq, payload }
        }
        pub fn receive(&mut self, frame: DataChannelFrame) -> Option<DataChannelFrame> {
            match frame {
                DataChannelFrame::Data { seq, payload } => {
                    if seq >= self.next_deliver_seq {
                        self.reorder.entry(seq).or_insert(payload);
                        while let Some(p) = self.reorder.remove(&self.next_deliver_seq) {
                            self.inbox.push((self.next_deliver_seq, p));
                            self.next_deliver_seq = self.next_deliver_seq.wrapping_add(1);
                        }
                    }
                    Some(DataChannelFrame::Ack { seq })
                }
                DataChannelFrame::Ack { seq } => {
                    self.in_flight.remove(&seq);
                    None
                }
                DataChannelFrame::Abandon { seq } => {
                    if seq >= self.next_deliver_seq {
                        self.reorder.remove(&seq);
                        if seq == self.next_deliver_seq {
                            self.next_deliver_seq = self.next_deliver_seq.wrapping_add(1);
                            while let Some(p) = self.reorder.remove(&self.next_deliver_seq) {
                                self.inbox.push((self.next_deliver_seq, p));
                                self.next_deliver_seq = self.next_deliver_seq.wrapping_add(1);
                            }
                        }
                    }
                    None
                }
            }
        }
        pub fn drain(&mut self) -> Vec<(u32, Vec<u8>)> {
            core::mem::take(&mut self.inbox)
        }
    }

    // --- Baseline CpuFlamegraph ---
    #[derive(Clone)]
    pub struct BaseFlameNode {
        pub frame: SampleFrame,
        pub self_us: u64,
        pub total_us: u64,
        pub sample_count: u64,
        pub children: Vec<BaseFlameNode>,
    }

    impl BaseFlameNode {
        fn insert(&mut self, rest: &[SampleFrame], duration_us: u64) {
            self.total_us = self.total_us.saturating_add(duration_us);
            self.sample_count = self.sample_count.saturating_add(1);
            if let Some((next, tail)) = rest.split_first() {
                if let Some(child) = self.children.iter_mut().find(|c| &c.frame == next) {
                    child.insert(tail, duration_us);
                } else {
                    let mut child = BaseFlameNode {
                        frame: next.clone(),
                        self_us: 0,
                        total_us: 0,
                        sample_count: 0,
                        children: Vec::new(),
                    };
                    child.insert(tail, duration_us);
                    self.children.push(child);
                }
            } else {
                self.self_us = self.self_us.saturating_add(duration_us);
            }
        }
    }

    pub struct BaselineCpuFlamegraph {
        roots: Vec<BaseFlameNode>,
        total_us: u64,
        folded: BTreeMap<String, u64>,
    }

    impl BaselineCpuFlamegraph {
        pub fn new() -> Self {
            Self {
                roots: Vec::new(),
                total_us: 0,
                folded: BTreeMap::new(),
            }
        }

        pub fn record_sample(&mut self, stack: &[SampleFrame], duration_us: u64) {
            let Some((first, rest)) = stack.split_first() else {
                return;
            };
            self.total_us = self.total_us.saturating_add(duration_us);
            if let Some(root) = self.roots.iter_mut().find(|r| &r.frame == first) {
                root.insert(rest, duration_us);
            } else {
                let mut root = BaseFlameNode {
                    frame: first.clone(),
                    self_us: 0,
                    total_us: 0,
                    sample_count: 0,
                    children: Vec::new(),
                };
                root.insert(rest, duration_us);
                self.roots.push(root);
            }
            let mut key = String::new();
            for (i, f) in stack.iter().enumerate() {
                if i > 0 {
                    key.push(';');
                }
                key.push_str(&f.function_name);
            }
            let acc = self.folded.entry(key).or_insert(0);
            *acc = acc.saturating_add(duration_us);
        }

        pub fn folded_stacks(&self) -> Vec<(String, u64)> {
            self.folded.iter().map(|(k, v)| (k.clone(), *v)).collect()
        }

        pub fn hot_functions(&self) -> Vec<(String, String, u32, u64, u64, u64)> {
            fn collect(
                node: &BaseFlameNode,
                anc: &mut Vec<SampleFrame>,
                agg: &mut BTreeMap<SampleFrame, (u64, u64, u64)>,
            ) {
                let is_rec = anc.iter().any(|a| a == &node.frame);
                let e = agg.entry(node.frame.clone()).or_insert((0, 0, 0));
                e.0 = e.0.saturating_add(node.self_us);
                if !is_rec {
                    e.1 = e.1.saturating_add(node.total_us);
                }
                e.2 = e.2.saturating_add(node.sample_count);
                anc.push(node.frame.clone());
                for c in &node.children {
                    collect(c, anc, agg);
                }
                anc.pop();
            }
            let mut agg = BTreeMap::new();
            let mut anc = Vec::new();
            for r in &self.roots {
                collect(r, &mut anc, &mut agg);
            }
            let mut out: Vec<_> = agg
                .into_iter()
                .map(|(f, (s, t, c))| (f.function_name, f.script_id, f.line, s, t, c))
                .collect();
            out.sort_by(|a, b| b.3.cmp(&a.3).then_with(|| b.4.cmp(&a.4)).then_with(|| a.0.cmp(&b.0)));
            out
        }
    }

    // --- Baseline HeapSnapshot::diff ---
    pub fn heap_diff(
        before: &BTreeMap<u64, HeapObject>,
        after: &BTreeMap<u64, HeapObject>,
    ) -> (i64, i64, Vec<(String, usize, usize, usize, usize, i64, i64, Vec<u64>)>) {
        let mut by_ctor: BTreeMap<String, (usize, usize, usize, usize, i64, i64, Vec<u64>)> =
            BTreeMap::new();
        for (id, obj) in before {
            let e = by_ctor
                .entry(obj.constructor.clone())
                .or_insert_with(|| (0, 0, 0, 0, 0, 0, Vec::new()));
            e.0 += 1;
            e.4 -= obj.shallow_bytes as i64;
            e.5 -= obj.retained_bytes as i64;
            if !after.contains_key(id) {
                e.3 += 1;
            }
        }
        for (id, obj) in after {
            let e = by_ctor
                .entry(obj.constructor.clone())
                .or_insert_with(|| (0, 0, 0, 0, 0, 0, Vec::new()));
            e.1 += 1;
            e.4 += obj.shallow_bytes as i64;
            e.5 += obj.retained_bytes as i64;
            if !before.contains_key(id) {
                e.2 += 1;
                e.6.push(*id);
            }
        }
        let mut list: Vec<_> = by_ctor
            .into_iter()
            .map(|(c, (bc, ac, add, free, sd, rd, leaked))| (c, bc, ac, add, free, sd, rd, leaked))
            .collect();
        list.sort_by(|a, b| b.6.cmp(&a.6).then_with(|| b.5.cmp(&a.5)).then_with(|| a.0.cmp(&b.0)));
        let total_s: i64 = after.values().map(|o| o.shallow_bytes).sum::<u64>() as i64
            - before.values().map(|o| o.shallow_bytes).sum::<u64>() as i64;
        let total_r: i64 = after.values().map(|o| o.retained_bytes).sum::<u64>() as i64
            - before.values().map(|o| o.retained_bytes).sum::<u64>() as i64;
        (total_s, total_r, list)
    }

    // --- Baseline HAR 1.2 JSON exporter ---
    fn base_push_json_str(out: &mut String, s: &str) {
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\u{08}' => out.push_str("\\b"),
                '\u{0C}' => out.push_str("\\f"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    fn base_push_us_as_ms(out: &mut String, us: u64) {
        let whole = us / 1_000;
        let frac = us % 1_000;
        if frac == 0 {
            let _ = write!(out, "{}", whole);
        } else {
            let _ = write!(out, "{}.{:03}", whole, frac);
        }
    }

    fn base_iso(ms: u64) -> String {
        let total_secs = ms / 1_000;
        let rem_ms = ms % 1_000;
        let secs_of_day = total_secs % 86_400;
        let days = (total_secs / 86_400) as i64;
        let hour = secs_of_day / 3_600;
        let minute = (secs_of_day % 3_600) / 60;
        let second = secs_of_day % 60;
        let z = days + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = (z - era * 146_097) as u64;
        let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
        let y = (yoe as i64) + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = y + if m <= 2 { 1 } else { 0 };
        format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z", year, m, d, hour, minute, second, rem_ms)
    }

    pub fn export_har_json(wf: &NetworkWaterfall, redact: bool) -> String {
        let mut out = String::new();
        out.push_str("{\"log\":{\"version\":\"1.2\",\"creator\":{\"name\":");
        base_push_json_str(&mut out, &wf.creator_name);
        out.push_str(",\"version\":");
        base_push_json_str(&mut out, &wf.creator_version);
        out.push_str("},\"entries\":[");
        for (idx, e) in wf.entries().iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"startedDateTime\":");
            let iso = base_iso(e.started_at_ms);
            base_push_json_str(&mut out, &iso);
            out.push_str(",\"time\":");
            base_push_us_as_ms(&mut out, e.total_us());
            out.push_str(",\"request\":{\"method\":");
            base_push_json_str(&mut out, &e.method);
            out.push_str(",\"url\":");
            base_push_json_str(&mut out, &e.url);
            out.push_str(",\"httpVersion\":\"HTTP/2.0\",\"cookies\":[],\"headers\":[");
            for (i, h) in e.request_headers.iter().enumerate() {
                if i > 0 { out.push(','); }
                out.push_str("{\"name\":");
                base_push_json_str(&mut out, &h.name);
                out.push_str(",\"value\":");
                let sens = h.name.eq_ignore_ascii_case("authorization")
                    || h.name.eq_ignore_ascii_case("proxy-authorization")
                    || h.name.eq_ignore_ascii_case("cookie")
                    || h.name.eq_ignore_ascii_case("set-cookie");
                if redact && sens {
                    base_push_json_str(&mut out, "[REDACTED]");
                } else {
                    base_push_json_str(&mut out, &h.value);
                }
                out.push('}');
            }
            out.push_str("],\"queryString\":[],\"headersSize\":-1,\"bodySize\":");
            let _ = write!(out, "{}", e.request_bytes);
            out.push('}');
            out.push_str(",\"response\":{\"status\":");
            let _ = write!(out, "{}", e.status);
            out.push_str(",\"statusText\":");
            base_push_json_str(&mut out, &e.status_text);
            out.push_str(",\"httpVersion\":\"HTTP/2.0\",\"cookies\":[],\"headers\":[");
            for (i, h) in e.response_headers.iter().enumerate() {
                if i > 0 { out.push(','); }
                out.push_str("{\"name\":");
                base_push_json_str(&mut out, &h.name);
                out.push_str(",\"value\":");
                let sens = h.name.eq_ignore_ascii_case("authorization")
                    || h.name.eq_ignore_ascii_case("proxy-authorization")
                    || h.name.eq_ignore_ascii_case("cookie")
                    || h.name.eq_ignore_ascii_case("set-cookie");
                if redact && sens {
                    base_push_json_str(&mut out, "[REDACTED]");
                } else {
                    base_push_json_str(&mut out, &h.value);
                }
                out.push('}');
            }
            out.push_str("],\"content\":{\"size\":");
            let _ = write!(out, "{}", e.response_bytes);
            out.push_str(",\"mimeType\":");
            base_push_json_str(&mut out, &e.mime_type);
            out.push_str("},\"redirectURL\":\"\",\"headersSize\":-1,\"bodySize\":");
            let _ = write!(out, "{}", e.response_bytes);
            out.push('}');
            out.push_str(",\"cache\":");
            if e.cache_status.is_hit() {
                out.push_str("{\"beforeRequest\":{\"hitCount\":1,\"comment\":");
                base_push_json_str(&mut out, e.cache_status.as_str());
                out.push_str("}}");
            } else {
                out.push_str("{}");
            }
            out.push_str(",\"timings\":{\"blocked\":");
            base_push_us_as_ms(&mut out, e.blocked_us);
            out.push_str(",\"dns\":");
            base_push_us_as_ms(&mut out, e.dns_us);
            out.push_str(",\"connect\":");
            base_push_us_as_ms(&mut out, e.tcp_us.saturating_add(e.tls_us));
            out.push_str(",\"ssl\":");
            base_push_us_as_ms(&mut out, e.tls_us);
            out.push_str(",\"send\":0,\"wait\":");
            base_push_us_as_ms(&mut out, e.ttfb_us);
            out.push_str(",\"receive\":");
            base_push_us_as_ms(&mut out, e.download_us);
            out.push_str("}}");
        }
        out.push_str("]}}");
        out
    }

    // --- Baseline JsDebugger (linear scan + String::to_string on every statement) ---
    pub struct BaselineJsDebugger {
        breakpoints: Vec<(u32, String, u32, Option<u32>, Option<String>, bool, u32)>,
        stack: Vec<(String, u32, u32, BTreeMap<String, JsDebugValue>)>,
    }

    impl BaselineJsDebugger {
        pub fn new() -> Self {
            Self {
                breakpoints: Vec::new(),
                stack: Vec::new(),
            }
        }
        pub fn set_bp(&mut self, id: u32, script: &str, line: u32, cond: Option<&str>) {
            self.breakpoints.push((id, script.to_string(), line, None, cond.map(str::to_string), true, 0));
        }
        pub fn push_frame(&mut self, script: &str, line: u32, locals: BTreeMap<String, JsDebugValue>) {
            self.stack.push((script.to_string(), line, 0, locals));
        }
        pub fn on_statement(&mut self, script: &str, line: u32, col: u32) -> Option<u32> {
            if let Some(top) = self.stack.last_mut() {
                top.0 = script.to_string();
                top.1 = line;
                top.2 = col;
            }
            let locals = self.stack.last().map(|f| &f.3);
            for bp in &mut self.breakpoints {
                if !bp.5 || bp.1 != script || bp.2 != line {
                    continue;
                }
                let ok = match &bp.4 {
                    None => true,
                    Some(expr) => {
                        let t = expr.trim();
                        if let Some((lhs, rhs)) = t.split_once(">=") {
                            match (locals.and_then(|m| m.get(lhs.trim())), rhs.trim().parse::<i64>()) {
                                (Some(JsDebugValue::Int(n)), Ok(r)) => *n >= r,
                                _ => false,
                            }
                        } else {
                            t == "true"
                        }
                    }
                };
                if ok {
                    bp.6 += 1;
                    return Some(bp.0);
                }
            }
            None
        }
    }

    // --- Baseline OOPIF BTreeMap-backed post_message router & SiteIsolationManager ---
    pub struct BaselineOopifRouter {
        frames: BTreeMap<u64, (Origin, u8, VecDeque<(u64, Origin, Vec<u8>, Vec<Transferable>)>)>,
        next_msg_id: u64,
        pub delivered: u64,
        pub dropped: u64,
    }

    impl BaselineOopifRouter {
        pub fn new() -> Self {
            Self {
                frames: BTreeMap::new(),
                next_msg_id: 1,
                delivered: 0,
                dropped: 0,
            }
        }
        pub fn insert_frame(&mut self, id: u64, origin: Origin, pku: u8) {
            self.frames.insert(id, (origin, pku, VecDeque::new()));
        }
        pub fn post_message(
            &mut self,
            src: u64,
            dst: u64,
            target_origin: TargetOrigin,
            payload: Vec<u8>,
            transfers: Vec<Transferable>,
        ) -> Result<u64, u64> {
            let mut seen = BTreeSet::new();
            for t in &transfers {
                if !seen.insert(t.transfer_id()) {
                    return Err(t.transfer_id());
                }
            }
            let src_origin = self.frames.get(&src).ok_or(0u64)?.0.clone();
            let (dst_origin, dst_pku) = {
                let d = self.frames.get(&dst).ok_or(0u64)?;
                (d.0.clone(), d.1)
            };
            if let TargetOrigin::Exact(ref exp) = target_origin {
                let ok = match &dst_origin {
                    Origin::Tuple(t) => t.is_same_origin(exp),
                    Origin::Opaque(_) => false,
                };
                if !ok {
                    self.dropped += 1;
                    return Err(1);
                }
            }
            let transferred: Vec<Transferable> = transfers
                .into_iter()
                .map(|t| match t {
                    Transferable::MessagePort { port_id, entangled_peer_id } => {
                        Transferable::MessagePort { port_id, entangled_peer_id }
                    }
                    Transferable::ArrayBuffer { buffer_id, byte_len, .. } => {
                        Transferable::ArrayBuffer { buffer_id, byte_len, owner_pku_key: dst_pku }
                    }
                })
                .collect();
            let mid = self.next_msg_id;
            self.next_msg_id += 1;
            if let Some(d) = self.frames.get_mut(&dst) {
                d.2.push_back((mid, src_origin, payload, transferred));
            }
            self.delivered += 1;
            Ok(mid)
        }
        pub fn drain(&mut self, id: u64) -> usize {
            self.frames.get_mut(&id).map(|f| f.2.drain(..).count()).unwrap_or(0)
        }
    }

    pub struct BaselineSiteIsolation {
        instances: BTreeMap<u64, (Origin, u8, usize)>,
        origin_index: BTreeMap<Origin, u64>,
        free_keys: BTreeSet<u8>,
        next_id: u64,
    }

    impl BaselineSiteIsolation {
        pub fn new() -> Self {
            Self {
                instances: BTreeMap::new(),
                origin_index: BTreeMap::new(),
                free_keys: (1..=15).collect(),
                next_id: 1,
            }
        }
        pub fn acquire(&mut self, origin: Origin) -> Option<(u64, u8)> {
            if let Some(&id) = self.origin_index.get(&origin) {
                if let Some(inst) = self.instances.get_mut(&id) {
                    inst.2 += 1;
                    return Some((id, inst.1));
                }
            }
            let key = *self.free_keys.iter().next()?;
            self.free_keys.remove(&key);
            let id = self.next_id;
            self.next_id += 1;
            self.origin_index.insert(origin.clone(), id);
            self.instances.insert(id, (origin, key, 1));
            Some((id, key))
        }
        pub fn release(&mut self, id: u64) -> bool {
            let remove = match self.instances.get_mut(&id) {
                Some(inst) => {
                    inst.2 = inst.2.saturating_sub(1);
                    inst.2 == 0
                }
                None => return false,
            };
            if remove {
                if let Some((origin, key, _)) = self.instances.remove(&id) {
                    self.origin_index.remove(&origin);
                    self.free_keys.insert(key);
                }
            }
            true
        }
        pub fn verify(&self) -> bool {
            let mut keys = BTreeSet::new();
            let mut origins = BTreeSet::new();
            for (o, k, fc) in self.instances.values() {
                if *k < 1 || *k > 15 || *fc == 0 || self.free_keys.contains(k) {
                    return false;
                }
                if !keys.insert(*k) || !origins.insert(o.clone()) {
                    return false;
                }
            }
            keys.len() + self.free_keys.len() == 15
        }
    }
}

// ============================================================================
// 1. WebRTC Parity & Adversarial Tests
// ============================================================================

#[test]
fn parity_stun_encode_decode_and_ice_checklist() {
    let tx_id = [0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98, 0xA9, 0xBA, 0xCB];
    let mut msg = StunMessage::binding_request(tx_id);
    msg.attributes.push(StunAttribute::Username("ufrag_r:ufrag_l".into()));
    msg.attributes.push(StunAttribute::Priority(0x7E00_1234));
    msg.attributes.push(StunAttribute::IceControlling(0xDEAD_BEEF_CAFE_BABE));
    msg.attributes.push(StunAttribute::UseCandidate);
    msg.attributes.push(StunAttribute::XorMappedAddress(IceAddress::v4(198, 51, 100, 77, 45678)));
    msg.attributes.push(StunAttribute::XorMappedAddress(IceAddress::v6(
        [0x20, 0x01, 0x0d, 0xb8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        8443,
    )));
    msg.attributes.push(StunAttribute::ErrorCode { code: 487, reason: "Role Conflict".into() });
    msg.attributes.push(StunAttribute::Unknown { attr_type: 0x8055, value: vec![1, 2, 3] });

    let opt_wire = msg.encode_with_fingerprint();
    let base_wire = baseline::stun_encode_with_fingerprint(&msg);
    assert_eq!(opt_wire, base_wire, "STUN wire bytes must match baseline verbatim");
    let decoded = StunMessage::decode(&opt_wire, true).expect("STUN roundtrip");
    assert_eq!(decoded.transaction_id, tx_id);
    assert!(decoded.has_use_candidate());

    // ICE checklist parity on a 25x25 mixed IPv4/IPv6 + foundation grid.
    let mut agent = IceAgent::new(IceRole::Controlling, 999, "loc", "rem");
    let mut locals = Vec::new();
    let mut remotes = Vec::new();
    for i in 0..25u16 {
        let ctype = match i % 4 {
            0 => IceCandidateType::Host,
            1 => IceCandidateType::Prflx,
            2 => IceCandidateType::Srflx,
            _ => IceCandidateType::Relay,
        };
        let addr = if i % 5 == 0 {
            IceAddress::v6([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (i + 1) as u8], 5000 + i)
        } else {
            IceAddress::v4(10, 0, (i / 10) as u8, (i % 250) as u8, 5000 + i)
        };
        let lc = IceCandidate::new(format!("lf{}", i % 7), 1, ctype, addr, 65535 - i * 17);
        let rc = IceCandidate::new(format!("rf{}", i % 6), 1, ctype, addr, 65000 - i * 23);
        agent.add_local_candidate(lc.clone());
        agent.add_remote_candidate(rc.clone());
        locals.push(lc);
        remotes.push(rc);
    }
    agent.form_checklist();
    let base_list = baseline::ice_form_checklist(IceRole::Controlling, &locals, &remotes);
    assert_eq!(agent.checklist.len(), base_list.len());
    for (opt, base) in agent.checklist.iter().zip(base_list.iter()) {
        assert_eq!((opt.foundation.as_str(), opt.priority, opt.state), (base.0.as_str(), base.1, base.2));
    }
}

#[test]
fn parity_srtp_protect_unprotect_and_wraparound() {
    let key = [0x5Au8; 16];
    let salt = [0xA5u8; 14];
    let mut opt_tx = SrtpSession::new(&key, &salt);
    let mut opt_rx = SrtpSession::new(&key, &salt);
    let mut base_tx = baseline::BaselineSrtpSession::new(&key, &salt);
    let mut base_rx = baseline::BaselineSrtpSession::new(&key, &salt);

    // Cross 16-bit sequence wraparound (65520..65535 -> 0..80) with variable payload sizes.
    let mut protected_wires = Vec::new();
    for i in 0..96u16 {
        let seq = 65_520u16.wrapping_add(i);
        let payload_len = ((i as usize) * 37) % 1200;
        let payload: Vec<u8> = (0..payload_len).map(|j| ((j * 13 + i as usize) & 0xFF) as u8).collect();
        let mut pkt = RtpPacket::new(96, seq, 90_000 + u32::from(i) * 3000, 0x1357_9BDF, i % 5 == 0, payload);
        if i % 7 == 0 {
            pkt.csrc = vec![0x1111_2222, 0x3333_4444];
        }
        let w_opt = opt_tx.protect(&pkt);
        let w_base = base_tx.protect(&pkt);
        assert_eq!(w_opt, w_base, "SRTP ciphertext/tag parity failed at seq {seq}");
        protected_wires.push(w_opt);
    }

    // Deliver slightly out-of-order across wraparound boundary.
    let mut order: Vec<usize> = (0..protected_wires.len()).collect();
    for chunk in order.chunks_mut(4) {
        chunk.reverse();
    }
    for idx in order {
        let r_opt = opt_rx.unprotect(&protected_wires[idx]).unwrap();
        let r_base = base_rx.unprotect(&protected_wires[idx]).unwrap();
        assert_eq!(r_opt, r_base);
        // Immediate duplicate must fail with ReplayDuplicate without changing ROC.
        assert_eq!(opt_rx.unprotect(&protected_wires[idx]), Err(SrtpError::ReplayDuplicate));
    }
    assert_eq!(opt_rx.recv_roc(), 1);
}

#[test]
fn parity_vp8_packetize_reassemble_and_rtcp_nack() {
    let mut p_opt = Vp8RtpPacketizer::new(0xBEEF, 96, 250, 65_530);
    let mut r_opt = Vp8FrameReassembler::new(0x1111, 0xBEEF);
    let mut r_base = baseline::BaselineVp8Reassembler::new();

    for frame_idx in 0..8u32 {
        let data: Vec<u8> = (0..(900 + frame_idx * 130)).map(|i| ((i * 7 + frame_idx) & 0xFF) as u8).collect();
        let pkts = p_opt.packetize_frame(&data, 90_000 + frame_idx * 3000, frame_idx % 3 == 0);
        // Scramble arrival order; leave packet 1 of frame 2 dropped to test concurrent buffered frames + NACK.
        let mut idxs: Vec<usize> = (0..pkts.len()).collect();
        idxs.reverse();
        if idxs.len() > 2 {
            idxs.swap(0, 2);
        }
        for i in idxs {
            if frame_idx == 2 && i == 1 {
                continue;
            }
            let out_opt = r_opt.push_packet(&pkts[i]).map(|f| (f.timestamp, f.picture_id, f.is_keyframe, f.data));
            let out_base = r_base.push_packet(&pkts[i]);
            assert_eq!(out_opt, out_base, "VP8 reassembly mismatch on frame {frame_idx} pkt {i}");
        }
    }
    assert_eq!(r_opt.missing_sequences(), r_base.missing_sequences());
    let nack = r_opt.generate_nack().expect("missing seq from frame 2");
    assert_eq!(RtcpFeedback::decode(&nack.encode()), Some(nack));
}

#[test]
fn adversarial_webrtc_malformed_and_wraparound() {
    // 1. Malformed STUN attributes.
    assert_eq!(StunMessage::decode(&[0u8; 4], true), Err(StunError::PacketTooShort));
    // Non-empty USE-CANDIDATE rejected as InvalidAttribute.
    let mut bad_uc = Vec::new();
    bad_uc.extend_from_slice(&0x0001u16.to_be_bytes());
    bad_uc.extend_from_slice(&8u16.to_be_bytes());
    bad_uc.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
    bad_uc.extend_from_slice(&[0x55; 12]);
    bad_uc.extend_from_slice(&0x0025u16.to_be_bytes());
    bad_uc.extend_from_slice(&4u16.to_be_bytes());
    bad_uc.extend_from_slice(&[1, 2, 3, 4]);
    assert_eq!(StunMessage::decode(&bad_uc, false), Err(StunError::InvalidAttribute));

    // ErrorCode number >= 100 rejected as InvalidAttribute.
    let mut bad_err = Vec::new();
    bad_err.extend_from_slice(&0x0111u16.to_be_bytes());
    bad_err.extend_from_slice(&8u16.to_be_bytes());
    bad_err.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
    bad_err.extend_from_slice(&[0x66; 12]);
    bad_err.extend_from_slice(&0x0009u16.to_be_bytes());
    bad_err.extend_from_slice(&4u16.to_be_bytes());
    bad_err.extend_from_slice(&[0, 0, 4, 150]);
    assert_eq!(StunMessage::decode(&bad_err, false), Err(StunError::InvalidAttribute));

    // 2. Malformed RTP headers.
    assert_eq!(RtpPacket::decode(&[0u8; 5]), Err(RtpError::PacketTooShort));
    let mut bad_ver = [0u8; 12];
    bad_ver[0] = 0x40; // version 1
    assert_eq!(RtpPacket::decode(&bad_ver), Err(RtpError::UnsupportedVersion(1)));
    let mut bad_pad = [0u8; 13];
    bad_pad[0] = 0xA0; // v=2, padding=1
    bad_pad[12] = 0; // invalid 0 padding
    assert_eq!(RtpPacket::decode(&bad_pad), Err(RtpError::InvalidPadding));

    // 3. Adversarial cyclic RTP NACK spanning > 32768 (must NOT panic on sort!).
    let cyclic_nack = RtcpFeedback::Nack {
        sender_ssrc: 1,
        media_ssrc: 2,
        lost_seqs: vec![0, 25_000, 50_000, 65_535, 1, 25_001],
    };
    let encoded = cyclic_nack.encode();
    let decoded = RtcpFeedback::decode(&encoded).expect("valid cyclic NACK decode");
    if let RtcpFeedback::Nack { lost_seqs, .. } = decoded {
        let mut s = lost_seqs;
        s.sort_unstable();
        assert_eq!(s, vec![0, 1, 25_000, 25_001, 50_000, 65_535]);
    } else {
        panic!("expected Nack");
    }

    // 4. DataChannel out-of-order Abandon must NOT deadlock ordered delivery.
    let mut rx = DataChannel::new("ordered", ChannelReliability::PartialRetransmits(1), true);
    rx.receive_frame(DataChannelFrame::Data { seq: 2, payload: b"after-gap".to_vec() });
    assert!(rx.drain_messages().is_empty());
    // Out-of-order Abandon: seq 1 abandoned before seq 0.
    rx.receive_frame(DataChannelFrame::Abandon { seq: 1 });
    assert!(rx.drain_messages().is_empty());
    rx.receive_frame(DataChannelFrame::Abandon { seq: 0 });
    assert_eq!(rx.drain_messages(), vec![(2, b"after-gap".to_vec())]);
}

// ============================================================================
// 2. DevTools Profiler Parity & Adversarial Tests
// ============================================================================

#[test]
fn parity_flamegraph_heap_diff_and_har_export() {
    // --- CpuFlamegraph parity (including recursion, zero-duration leaves, wide fanout >= 24) ---
    let mut fg_opt = CpuFlamegraph::new();
    let mut fg_base = baseline::BaselineCpuFlamegraph::new();
    let root = SampleFrame::new("main", "app.js", 1);
    let dispatch = SampleFrame::new("dispatch", "app.js", 10);
    let rec = SampleFrame::new("fib", "math.js", 5);
    for i in 0..32u32 {
        let leaf = SampleFrame::new(&format!("handler_{i}"), "handlers.js", 100 + i);
        let stack = vec![root.clone(), dispatch.clone(), leaf];
        let dur = if i == 0 { 0 } else { u64::from(i) * 15 };
        fg_opt.record_sample(&stack, dur);
        fg_base.record_sample(&stack, dur);
    }
    // Recursive stack & duplicate hits.
    for _ in 0..5 {
        let stack = vec![root.clone(), rec.clone(), rec.clone(), rec.clone()];
        fg_opt.record_sample(&stack, 120);
        fg_base.record_sample(&stack, 120);
    }
    assert_eq!(fg_opt.folded_stacks(), fg_base.folded_stacks());
    let hot_opt: Vec<_> = fg_opt
        .hot_functions()
        .into_iter()
        .map(|h| (h.function_name, h.script_id, h.line, h.self_us, h.total_us, h.sample_count))
        .collect();
    assert_eq!(hot_opt, fg_base.hot_functions());

    // --- HeapSnapshot::diff parity ---
    let mut before_opt = HeapSnapshot::new(100);
    let mut after_opt = HeapSnapshot::new(500);
    let mut before_map = BTreeMap::new();
    let mut after_map = BTreeMap::new();
    let ctors = ["DOMNode", "Closure", "ArrayBuffer", "DetachedView", "String"];
    for id in 1..=200u64 {
        let obj = HeapObject::new(id, ctors[(id as usize) % ctors.len()], 64 + id, 256 + id * 4);
        before_opt.add_object(obj.clone());
        before_map.insert(id, obj);
    }
    for id in 50..=300u64 {
        // Modify constructor & size on id=100 to verify exact surviving-changed semantics.
        let ctor = if id == 100 { "MutatedCtor" } else { ctors[(id as usize) % ctors.len()] };
        let obj = HeapObject::new(id, ctor, 80 + id, 300 + id * 5);
        after_opt.add_object(obj.clone());
        after_map.insert(id, obj);
    }
    let diff_opt = before_opt.diff(&after_opt);
    let (base_s, base_r, base_list) = baseline::heap_diff(&before_map, &after_map);
    assert_eq!(diff_opt.total_shallow_delta_bytes, base_s);
    assert_eq!(diff_opt.total_retained_delta_bytes, base_r);
    let opt_list: Vec<_> = diff_opt
        .by_constructor
        .iter()
        .map(|c| {
            (
                c.constructor.clone(),
                c.before_count,
                c.after_count,
                c.added_count,
                c.freed_count,
                c.shallow_delta_bytes,
                c.retained_delta_bytes,
                c.leaked_object_ids.clone(),
            )
        })
        .collect();
    assert_eq!(opt_list, base_list);

    // --- HAR 1.2 export parity (control chars, quotes, backslashes, UTF-8, redaction) ---
    let mut wf = NetworkWaterfall::new("Kaleidoscope \"Test\"", "1.0\\dev");
    wf.record(NetTimingEntry {
        id: 1,
        url: "https://ex.com/p?a=\"1\"&b=\\x\n\t\x01\x08\x0c\r&u=café".into(),
        method: "POST".into(),
        started_at_ms: 1_700_000_000_005,
        blocked_us: 0,
        dns_us: 1_000,
        tcp_us: 2_345,
        tls_us: 655,
        ttfb_us: 999,
        download_us: 123_456,
        status: 201,
        status_text: "Created".into(),
        mime_type: "application/json; charset=utf-8".into(),
        request_headers: vec![
            HttpHeader::new("Authorization", "Bearer top-secret"),
            HttpHeader::new("X-Custom", "line1\nline2"),
        ],
        response_headers: vec![HttpHeader::new("Set-Cookie", "id=xyz")],
        request_bytes: 512,
        response_bytes: 4096,
        cache_status: CacheStatus::HitDisk,
    });
    assert_eq!(
        export_har_json_with_redaction(&wf, true),
        baseline::export_har_json(&wf, true)
    );
    assert_eq!(
        export_har_json_with_redaction(&wf, false),
        baseline::export_har_json(&wf, false)
    );
}

#[test]
fn parity_dom_cascade_js_debugger_and_gpu_inspector() {
    // DOM cascade + live edit + revert parity.
    let mut dom = DomInspector::new();
    let bm = BoxModelMetrics::from_content_box(
        BoxRect::new(0.0, 0.0, 100.0, 50.0),
        EdgeSizes::ZERO,
        EdgeSizes::ZERO,
        EdgeSizes::ZERO,
    );
    let mut rules = Vec::new();
    for i in 0..20u32 {
        rules.push(MatchedRule {
            rule_id: i + 1,
            selector: format!(".c{i}"),
            specificity: Specificity::new(0, (i % 5) as u16, 1),
            layer_order: if i % 3 == 0 { u16::MAX } else { (i % 3) as u16 },
            is_inline: i == 19,
            source_order: i,
            declarations: vec![
                CssDeclaration::new("color", &format!("c{i}"), i == 4),
                CssDeclaration::new("margin", &format!("{i}px"), false),
            ],
        });
    }
    dom.register_node(1, "div", None, vec![], vec![], bm, rules);
    assert_eq!(dom.computed_styles(1).unwrap().get("color").map(String::as_str), Some("c4"));
    dom.edit_property(1, 20, "COLOR", "gold", true).unwrap();
    assert_eq!(dom.computed_styles(1).unwrap().get("color").map(String::as_str), Some("gold"));
    dom.revert_rule(1, 20).unwrap();
    assert_eq!(dom.computed_styles(1).unwrap().get("color").map(String::as_str), Some("c4"));

    // JsDebugger parity across 50 breakpoints & conditional hits.
    let mut dbg_opt = JsDebugger::new();
    let mut dbg_base = baseline::BaselineJsDebugger::new();
    let mut locals = BTreeMap::new();
    locals.insert("i".into(), JsDebugValue::Int(0));
    dbg_opt.push_frame("loop", "hot.js", 1, 0);
    dbg_opt.set_local("i", JsDebugValue::Int(0));
    dbg_base.push_frame("hot.js", 1, locals);
    for line in (10..510).step_by(10) {
        let cond = if line == 250 { Some("i >= 5") } else { None };
        let id = dbg_opt.set_breakpoint("hot.js", line, None, cond);
        dbg_base.set_bp(id, "hot.js", line, cond);
    }
    for iter in 0..8i64 {
        dbg_opt.set_local("i", JsDebugValue::Int(iter));
        dbg_base.push_frame("hot.js", 250, BTreeMap::from([("i".into(), JsDebugValue::Int(iter))]));
        let opt_paused = matches!(
            dbg_opt.on_statement("hot.js", 250, 0),
            sex_web::devtools_profiler::DebugState::Paused(_)
        );
        let base_paused = dbg_base.on_statement("hot.js", 250, 0).is_some();
        assert_eq!(opt_paused, base_paused);
        if opt_paused {
            dbg_opt.resume(StepMode::Continue);
        }
    }

    // GpuFrameInspector interleaved pass parity.
    let mut gpu = GpuFrameInspector::new(15_000);
    gpu.begin_frame(1);
    for (pass, cov) in [("p1", 8_000), ("p2", 6_000), ("p1", 9_000)] {
        gpu.record_call(GpuDrawRecord {
            call_index: 0,
            api: GpuApi::WebGpu,
            kind: GpuCallKind::Draw,
            pass_label: pass.into(),
            pipeline_id: 1,
            bind_group_ids: vec![1],
            vertex_count: 6,
            instance_count: 1,
            workgroups: [0, 0, 0],
            viewport_coverage_bps: cov,
            gpu_time_us: 10,
            explicit_pipeline_bind: true,
            explicit_bind_group_rebind: true,
        });
    }
    let summary = gpu.end_frame();
    assert_eq!(summary.draw_calls, 3);
    // p1 accumulated 8_000 + 9_000 = 17_000 > 15_000 across interleaved passes.
    assert!(summary.diagnostics.iter().any(|d| matches!(
        d,
        sex_web::devtools_profiler::GpuDiagnostic::OverdrawHotspot {
            pass_label,
            cumulative_coverage_bps: 17_000,
            draw_count: 2
        } if pass_label == "p1"
    )));
}

#[test]
fn adversarial_deep_and_cyclic_profiler_stacks() {
    // Deep depth-8000 stack + cyclic recursion must NEVER overflow OS stack on record,
    // folded_stacks, hot_functions, OR drop!
    let depth = if cfg!(debug_assertions) { 2_000 } else { 8_000 };
    let mut fg = CpuFlamegraph::new();
    let cyclic_a = SampleFrame::new("ping", "cycle.js", 10);
    let cyclic_b = SampleFrame::new("pong", "cycle.js", 20);
    let mut deep_stack = Vec::with_capacity(depth);
    for i in 0..depth {
        deep_stack.push(if i % 2 == 0 { cyclic_a.clone() } else { cyclic_b.clone() });
    }
    fg.record_sample(&deep_stack, 1_000);
    assert_eq!(fg.total_us(), 1_000);

    let hot = fg.hot_functions();
    assert_eq!(hot.len(), 2);
    // Neither ping nor pong may double-count inclusive total_us across thousands of recursive frames!
    for entry in &hot {
        assert_eq!(entry.total_us, 1_000);
    }
    let folded = fg.folded_stacks();
    assert_eq!(folded.len(), 1);
    assert_eq!(folded[0].1, 1_000);
    drop(fg); // Iterative Drop must not stack-overflow!
}

// ============================================================================
// 3. OOPIF Site Isolation Parity & Adversarial Tests
// ============================================================================

#[test]
fn parity_oopif_site_isolation_and_post_message() {
    let mut opt_mgr = SiteIsolationManager::new();
    let mut base_mgr = baseline::BaselineSiteIsolation::new();

    // Acquire 15 origins, release odd ones, re-acquire new ones, verifying exact PKU key parity.
    let mut opt_ids = Vec::new();
    let mut base_ids = Vec::new();
    for i in 0..MAX_PKU_DOMAINS {
        let origin = Origin::Tuple(OriginTuple::new("https", &format!("site{i}.test"), 443));
        let oi = opt_mgr.acquire_site_instance(origin.clone()).unwrap();
        let bi = base_mgr.acquire(origin).unwrap();
        assert_eq!((oi.id.0, oi.pku_key), bi);
        opt_ids.push(oi.id);
        base_ids.push(bi.0);
    }
    assert!(opt_mgr.verify_isolation_invariant());
    assert!(base_mgr.verify());

    for i in (1..MAX_PKU_DOMAINS).step_by(2) {
        assert_eq!(opt_mgr.release_site_instance(opt_ids[i]), base_mgr.release(base_ids[i]));
    }
    assert!(opt_mgr.verify_isolation_invariant());

    for i in 100..107 {
        let origin = Origin::Tuple(OriginTuple::new("https", &format!("new{i}.test"), 443));
        let oi = opt_mgr.acquire_site_instance(origin.clone()).unwrap();
        let bi = base_mgr.acquire(origin).unwrap();
        assert_eq!((oi.id.0, oi.pku_key), bi);
    }
    assert!(opt_mgr.verify_isolation_invariant());

    // FrameTree + postMessage parity vs baseline.
    let orig_a = OriginTuple::new("https", "a.test", 443);
    let orig_b = OriginTuple::new("https", "b.test", 443);
    let mut tree = FrameTree::new("https://a.test/", orig_a.clone()).unwrap();
    let root = tree.root_id();
    let allow = FrameNavigationPolicy::allow_all();
    let child = tree.create_iframe(root, "https://b.test/", orig_b.clone(), None, &allow).unwrap();

    let mut base_router = baseline::BaselineOopifRouter::new();
    base_router.insert_frame(
        root.0,
        Origin::Tuple(orig_a.clone()),
        tree.site_instance_for_frame(root).unwrap().pku_key,
    );
    base_router.insert_frame(
        child.0,
        Origin::Tuple(orig_b.clone()),
        tree.site_instance_for_frame(child).unwrap().pku_key,
    );

    for i in 0..50u64 {
        let target_orig = if i % 4 == 0 {
            TargetOrigin::Exact(orig_a.clone()) // mismatch against child (orig_b)
        } else {
            TargetOrigin::Exact(orig_b.clone())
        };
        let transfers = vec![
            Transferable::MessagePort { port_id: i * 10 + 1, entangled_peer_id: None },
            Transferable::ArrayBuffer { buffer_id: i * 10 + 2, byte_len: 1024, owner_pku_key: 1 },
        ];
        let r_opt = tree.post_message(PostMessageEnvelope {
            source_frame: root,
            target_frame: child,
            target_origin: target_orig.clone(),
            payload: vec![i as u8; 32],
            transfers: transfers.clone(),
        });
        let r_base = base_router.post_message(root.0, child.0, target_orig, vec![i as u8; 32], transfers);
        assert_eq!(r_opt.is_ok(), r_base.is_ok());
    }
    assert_eq!(tree.post_message_stats().delivered, base_router.delivered);
    assert_eq!(tree.post_message_stats().dropped_origin_mismatch, base_router.dropped);
    assert_eq!(tree.drain_inbox(child).len(), base_router.drain(child.0));
}

#[test]
fn adversarial_oopif_origin_sandbox_and_churn() {
    // 1. Malformed URLs rejected cleanly.
    assert!(OriginTuple::parse_url("http://[]/").is_none());
    assert!(OriginTuple::parse_url("https://evil .example/").is_none());
    assert!(OriginTuple::parse_url("https://evil\n.example/").is_none());
    assert!(OriginTuple::parse_url("https://[::1]garbage/").is_none());
    assert_eq!(
        format!("{}", OriginTuple::parse_url("HTTPS://Example.COM:8443/x").unwrap()),
        "https://example.com:8443"
    );

    // 2. Heavy create/remove churn stressing open-addressed FrameMap backward-shift deletion.
    let orig_a = OriginTuple::new("https", "app.example", 443);
    let orig_b = OriginTuple::new("https", "widget.example", 443);
    let mut tree = FrameTree::new("https://app.example/", orig_a.clone()).unwrap();
    let root = tree.root_id();
    let allow = FrameNavigationPolicy::allow_all();
    let mut live = Vec::new();
    for round in 0..200u32 {
        let orig = if round % 2 == 0 { orig_a.clone() } else { orig_b.clone() };
        let id = tree
            .create_iframe(root, "https://app.example/f", orig, None, &allow)
            .unwrap();
        live.push(id);
        if live.len() > 24 {
            let victim = live.remove(round as usize % live.len());
            assert_eq!(tree.remove_frame(victim).unwrap(), 1);
            assert!(tree.frame(victim).is_none());
        }
        for &fid in &live {
            assert!(tree.frame(fid).is_some(), "FrameMap lost live frame {fid:?}");
        }
    }
    assert!(tree.isolation_manager().verify_isolation_invariant());

    // 3. CSP & sandbox boundary edge cases at max depth + opaque sandbox postMessage isolation.
    let sandbox_opaque = tree
        .create_iframe(
            root,
            "https://app.example/untrusted",
            orig_a.clone(),
            Some(SandboxFlags::ALLOW_SCRIPTS),
            &allow,
        )
        .unwrap();
    assert!(tree.frame(sandbox_opaque).unwrap().is_oopif);
    assert!(matches!(
        tree.post_message(PostMessageEnvelope {
            source_frame: root,
            target_frame: sandbox_opaque,
            target_origin: TargetOrigin::Exact(orig_a.clone()),
            payload: b"secret".to_vec(),
            transfers: Vec::new(),
        }),
        Err(PostMessageError::OriginMismatch { actual: Origin::Opaque(_), .. })
    ));
    assert_eq!(tree.remove_frame(sandbox_opaque).unwrap(), 1);

    let mut cur = root;
    for d in 1..=MAX_IFRAME_DEPTH {
        let csp = CspFrameAncestors::parse_csp("frame-ancestors 'self'").unwrap();
        let pol = FrameNavigationPolicy {
            x_frame_options: XFrameOptions::Deny, // overridden by CSP!
            csp_frame_ancestors: Some(csp),
        };
        cur = tree
            .create_iframe(cur, &format!("https://app.example/{d}"), orig_a.clone(), None, &pol)
            .unwrap();
    }
    assert_eq!(
        tree.create_iframe(cur, "https://app.example/overflow", orig_a.clone(), None, &allow),
        Err(FrameError::MaxDepthExceeded { max_depth: MAX_IFRAME_DEPTH })
    );

    // Duplicate transfer error order preservation: [7, 9, 9, 7] must report DuplicateTransferId(9).
    let err = tree
        .post_message(PostMessageEnvelope {
            source_frame: root,
            target_frame: root,
            target_origin: TargetOrigin::Any,
            payload: vec![1, 2, 3],
            transfers: vec![
                Transferable::MessagePort { port_id: 7, entangled_peer_id: None },
                Transferable::MessagePort { port_id: 9, entangled_peer_id: None },
                Transferable::ArrayBuffer { buffer_id: 9, byte_len: 8, owner_pku_key: 1 },
                Transferable::ArrayBuffer { buffer_id: 7, byte_len: 8, owner_pku_key: 1 },
            ],
        })
        .unwrap_err();
    assert_eq!(err, PostMessageError::DuplicateTransferId(9));
}

// ============================================================================
// 4. Paired Wall-Clock Microbenchmarks (Baseline vs Optimized, Median Trials)
// ============================================================================

fn bench_median_ns<F: FnMut()>(trials: usize, mut f: F) -> u128 {
    let mut times = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_nanos());
    }
    times.sort_unstable();
    times[trials / 2]
}

#[test]
fn bench_rtc_devtools_oopif_paired_suite() {
    let is_debug = cfg!(debug_assertions);
    let trials = if is_debug { 3 } else { 7 };
    let mut rows: Vec<(&str, u128, u128)> = Vec::new();

    // 1. WebRTC SRTP protect + unprotect (1200B video packets)
    {
        let n = if is_debug { 20 } else { 300 };
        let key = [0x42u8; 16];
        let salt = [0x24u8; 14];
        let pkts: Vec<RtpPacket> = (0..n)
            .map(|i| {
                RtpPacket::new(
                    96,
                    i as u16,
                    90_000 + (i as u32) * 3000,
                    0xAABB_CCDD,
                    i % 10 == 9,
                    vec![(i & 0xFF) as u8; 1180],
                )
            })
            .collect();
        let mut base_sum = 0usize;
        let mut opt_sum = 0usize;
        let base_ns = bench_median_ns(trials, || {
            let mut tx = baseline::BaselineSrtpSession::new(&key, &salt);
            let mut rx = baseline::BaselineSrtpSession::new(&key, &salt);
            let mut acc = 0usize;
            for p in &pkts {
                let wire = tx.protect(p);
                let (dec, _) = rx.unprotect(&wire).unwrap();
                acc += dec.payload.len();
            }
            base_sum = black_box(acc);
        });
        let opt_ns = bench_median_ns(trials, || {
            let mut tx = SrtpSession::new(&key, &salt);
            let mut rx = SrtpSession::new(&key, &salt);
            let mut acc = 0usize;
            for p in &pkts {
                let wire = tx.protect(p);
                let (dec, _) = rx.unprotect(&wire).unwrap();
                acc += dec.payload.len();
            }
            opt_sum = black_box(acc);
        });
        assert_eq!(base_sum, opt_sum);
        rows.push(("webrtc/srtp_protect_unprotect", base_ns, opt_ns));
    }

    // 2. WebRTC STUN encode + ICE 40x40 checklist formation
    {
        let cands = if is_debug { 12usize } else { 40usize };
        let mut locals = Vec::with_capacity(cands);
        let mut remotes = Vec::with_capacity(cands);
        for i in 0..cands {
            locals.push(IceCandidate::new(
                format!("f{}", i % 20),
                1,
                IceCandidateType::Host,
                IceAddress::v4(10, 0, 0, (i as u8).wrapping_add(1), 5000 + i as u16),
                65535 - i as u16,
            ));
            remotes.push(IceCandidate::new(
                format!("r{}", i % 20),
                1,
                IceCandidateType::Srflx,
                IceAddress::v4(198, 51, 100, (i as u8).wrapping_add(1), 6000 + i as u16),
                65535 - i as u16,
            ));
        }
        let mut stun = StunMessage::binding_request([0xAB; 12]);
        stun.attributes.push(StunAttribute::Username("rem:loc".into()));
        stun.attributes.push(StunAttribute::Priority(0x7E00_0001));
        stun.attributes.push(StunAttribute::IceControlling(12345));
        stun.attributes.push(StunAttribute::XorMappedAddress(IceAddress::v4(203, 0, 113, 9, 443)));

        let mut base_cnt = 0usize;
        let mut opt_cnt = 0usize;
        let base_ns = bench_median_ns(trials, || {
            let list = baseline::ice_form_checklist(IceRole::Controlling, &locals, &remotes);
            let mut bytes = 0usize;
            for _ in 0..50 {
                bytes += baseline::stun_encode_with_fingerprint(&stun).len();
            }
            base_cnt = black_box(list.len() + bytes);
        });
        let opt_ns = bench_median_ns(trials, || {
            let mut agent = IceAgent::new(IceRole::Controlling, 1, "loc", "rem");
            for c in &locals {
                agent.add_local_candidate(c.clone());
            }
            for c in &remotes {
                agent.add_remote_candidate(c.clone());
            }
            agent.form_checklist();
            let mut bytes = 0usize;
            for _ in 0..50 {
                bytes += stun.encode_with_fingerprint().len();
            }
            opt_cnt = black_box(agent.checklist.len() + bytes);
        });
        assert_eq!(base_cnt, opt_cnt);
        rows.push(("webrtc/stun_ice_checklist", base_ns, opt_ns));
    }

    // 3. WebRTC VP8 out-of-order reassembler with stalled frames buffered
    {
        let frames = if is_debug { 8u32 } else { 40u32 };
        let mut p = Vp8RtpPacketizer::new(0x9999, 96, 200, 1000);
        let mut all_pkts = Vec::new();
        for f in 0..frames {
            let data = vec![(f & 0xFF) as u8; 3_000];
            let mut pkts = p.packetize_frame(&data, 90_000 + f * 3000, f % 10 == 0);
            // Drop 1 packet on every 5th frame so incomplete frames stay buffered in jitter window.
            if f % 5 == 0 && pkts.len() > 3 {
                pkts.remove(2);
            }
            pkts.reverse();
            all_pkts.extend(pkts);
        }
        let mut base_bytes = 0usize;
        let mut opt_bytes = 0usize;
        let base_ns = bench_median_ns(trials, || {
            let mut r = baseline::BaselineVp8Reassembler::new();
            let mut acc = 0usize;
            for pkt in &all_pkts {
                if let Some(f) = r.push_packet(pkt) {
                    acc += f.3.len();
                }
            }
            base_bytes = black_box(acc);
        });
        let opt_ns = bench_median_ns(trials, || {
            let mut r = Vp8FrameReassembler::new(1, 0x9999);
            let mut acc = 0usize;
            for pkt in &all_pkts {
                if let Some(f) = r.push_packet(pkt) {
                    acc += f.data.len();
                }
            }
            opt_bytes = black_box(acc);
        });
        assert_eq!(base_bytes, opt_bytes);
        rows.push(("webrtc/vp8_reassembler_ooo", base_ns, opt_ns));
    }

    // 4. WebRTC DataChannel ordered send + recv + ack flow
    {
        let n = if is_debug { 200usize } else { 4_000usize };
        let mut base_deliv = 0usize;
        let mut opt_deliv = 0usize;
        let base_ns = bench_median_ns(trials, || {
            let mut tx = baseline::BaselineDataChannel::new();
            let mut rx = baseline::BaselineDataChannel::new();
            for i in 0..n {
                let f = tx.send(vec![(i & 0xFF) as u8; 64], i as u64);
                if let Some(ack) = rx.receive(f) {
                    tx.receive(ack);
                }
            }
            base_deliv = black_box(rx.drain().len());
        });
        let opt_ns = bench_median_ns(trials, || {
            let mut tx = DataChannel::new("dc", ChannelReliability::ReliableOrdered, true);
            let mut rx = DataChannel::new("dc", ChannelReliability::ReliableOrdered, true);
            for i in 0..n {
                let f = tx.send(vec![(i & 0xFF) as u8; 64], i as u64).unwrap();
                if let Some(ack) = rx.receive_frame(f) {
                    tx.receive_frame(ack);
                }
            }
            opt_deliv = black_box(rx.drain_messages().len());
        });
        assert_eq!(base_deliv, opt_deliv);
        rows.push(("webrtc/datachannel_ordered", base_ns, opt_ns));
    }

    // 5. DevTools CpuFlamegraph record_sample + hot_functions + folded_stacks
    {
        let samples = if is_debug { 100usize } else { 3_000usize };
        let stacks: Vec<Vec<SampleFrame>> = (0..40u32)
            .map(|w| {
                (0..16u32)
                    .map(|d| {
                        SampleFrame::new(
                            &format!("fn_{}_{}", d, if d > 2 { w } else { 0 }),
                            "https://app.example/bundle.js",
                            100 + d * 10 + w,
                        )
                    })
                    .collect()
            })
            .collect();
        let mut base_check = 0usize;
        let mut opt_check = 0usize;
        let base_ns = bench_median_ns(trials, || {
            let mut fg = baseline::BaselineCpuFlamegraph::new();
            for i in 0..samples {
                fg.record_sample(&stacks[i % stacks.len()], 50);
            }
            base_check = black_box(fg.hot_functions().len() + fg.folded_stacks().len());
        });
        let opt_ns = bench_median_ns(trials, || {
            let mut fg = CpuFlamegraph::new();
            for i in 0..samples {
                fg.record_sample(&stacks[i % stacks.len()], 50);
            }
            opt_check = black_box(fg.hot_functions().len() + fg.folded_stacks().len());
        });
        assert_eq!(base_check, opt_check);
        rows.push(("devtools/cpu_flamegraph", base_ns, opt_ns));
    }

    // 6. DevTools HeapSnapshot::diff
    {
        let n = if is_debug { 400u64 } else { 10_000u64 };
        let ctors = ["DOMNode", "Closure", "Array", "Object", "String", "Promise", "EventTarget", "Buffer"];
        let mut b_opt = HeapSnapshot::new(100);
        let mut a_opt = HeapSnapshot::new(200);
        let mut b_map = BTreeMap::new();
        let mut a_map = BTreeMap::new();
        for id in 0..n {
            let o = HeapObject::new(id, ctors[(id as usize) % ctors.len()], 64, 256);
            b_opt.add_object(o.clone());
            b_map.insert(id, o);
        }
        for id in (n / 4)..(n + n / 4) {
            let o = HeapObject::new(id, ctors[(id as usize) % ctors.len()], 64, 512);
            a_opt.add_object(o.clone());
            a_map.insert(id, o);
        }
        let mut base_rd = 0i64;
        let mut opt_rd = 0i64;
        let base_ns = bench_median_ns(trials, || {
            let (_, rd, _) = baseline::heap_diff(&b_map, &a_map);
            base_rd = black_box(rd);
        });
        let opt_ns = bench_median_ns(trials, || {
            let d = b_opt.diff(&a_opt);
            opt_rd = black_box(d.total_retained_delta_bytes);
        });
        assert_eq!(base_rd, opt_rd);
        rows.push(("devtools/heap_snapshot_diff", base_ns, opt_ns));
    }

    // 7. DevTools HAR 1.2 JSON export
    {
        let n = if is_debug { 50usize } else { 1_000usize };
        let mut wf = NetworkWaterfall::default();
        for i in 0..n {
            wf.record(NetTimingEntry {
                id: i as u64,
                url: format!("https://cdn.example.com/assets/chunk_{i}.js?v=42"),
                method: "GET".into(),
                started_at_ms: 1_700_000_000_000 + (i as u64) * 17,
                blocked_us: 200,
                dns_us: 1_500,
                tcp_us: 3_250,
                tls_us: 4_750,
                ttfb_us: 12_345,
                download_us: 8_500,
                status: 200,
                status_text: "OK".into(),
                mime_type: "application/javascript".into(),
                request_headers: vec![
                    HttpHeader::new("Authorization", "Bearer secret-token"),
                    HttpHeader::new("Accept", "*/*"),
                ],
                response_headers: vec![
                    HttpHeader::new("Content-Type", "application/javascript"),
                    HttpHeader::new("Cache-Control", "max-age=31536000"),
                ],
                request_bytes: 0,
                response_bytes: 32_768,
                cache_status: if i % 3 == 0 { CacheStatus::HitMemory } else { CacheStatus::Miss },
            });
        }
        let mut base_len = 0usize;
        let mut opt_len = 0usize;
        let base_ns = bench_median_ns(trials, || {
            base_len = black_box(baseline::export_har_json(&wf, true).len());
        });
        let opt_ns = bench_median_ns(trials, || {
            opt_len = black_box(export_har_json_with_redaction(&wf, true).len());
        });
        assert_eq!(base_len, opt_len);
        rows.push(("devtools/har_json_export", base_ns, opt_ns));
    }

    // 8. DevTools JsDebugger::on_statement across 100 breakpoints
    {
        let stmts = if is_debug { 300u32 } else { 10_000u32 };
        let mut dbg_opt = JsDebugger::new();
        let mut dbg_base = baseline::BaselineJsDebugger::new();
        dbg_opt.push_frame("run", "app.js", 1, 0);
        dbg_opt.set_local("x", JsDebugValue::Int(1));
        dbg_base.push_frame("app.js", 1, BTreeMap::from([("x".into(), JsDebugValue::Int(1))]));
        for b in 0..100u32 {
            let script = if b < 50 { "other.js" } else { "app.js" };
            let line = 50_000 + b * 10;
            let id = dbg_opt.set_breakpoint(script, line, None, Some("x >= 999"));
            dbg_base.set_bp(id, script, line, Some("x >= 999"));
        }
        let mut base_hits = 0usize;
        let mut opt_hits = 0usize;
        let base_ns = bench_median_ns(trials, || {
            let mut h = 0usize;
            for line in 1..=stmts {
                if dbg_base.on_statement("app.js", line, 0).is_some() {
                    h += 1;
                }
            }
            base_hits = black_box(h);
        });
        let opt_ns = bench_median_ns(trials, || {
            let mut h = 0usize;
            for line in 1..=stmts {
                if matches!(
                    dbg_opt.on_statement("app.js", line, 0),
                    sex_web::devtools_profiler::DebugState::Paused(_)
                ) {
                    h += 1;
                }
            }
            opt_hits = black_box(h);
        });
        assert_eq!(base_hits, opt_hits);
        rows.push(("devtools/js_debugger_stmts", base_ns, opt_ns));
    }

    // 9. OOPIF postMessage routing storm (mixed valid transfers + cross-origin drops)
    {
        let msgs = if is_debug { 200u64 } else { 5_000u64 };
        let orig_a = OriginTuple::new("https", "bank.example", 443);
        let orig_b = OriginTuple::new("https", "pay.example", 443);
        let mut tree = FrameTree::new("https://bank.example/", orig_a.clone()).unwrap();
        let root = tree.root_id();
        let child = tree
            .create_iframe(root, "https://pay.example/", orig_b.clone(), None, &FrameNavigationPolicy::allow_all())
            .unwrap();
        let mut base_r = baseline::BaselineOopifRouter::new();
        base_r.insert_frame(root.0, Origin::Tuple(orig_a.clone()), 1);
        base_r.insert_frame(child.0, Origin::Tuple(orig_b.clone()), 2);

        let mut base_deliv = 0usize;
        let mut opt_deliv = 0usize;
        let base_ns = bench_median_ns(trials, || {
            for i in 0..msgs {
                let to = if i % 4 == 0 {
                    TargetOrigin::Exact(orig_a.clone())
                } else {
                    TargetOrigin::Exact(orig_b.clone())
                };
                let _ = base_r.post_message(
                    root.0,
                    child.0,
                    to,
                    vec![0xAA; 16],
                    vec![
                        Transferable::MessagePort { port_id: i * 4 + 1, entangled_peer_id: None },
                        Transferable::ArrayBuffer { buffer_id: i * 4 + 2, byte_len: 4096, owner_pku_key: 1 },
                        Transferable::ArrayBuffer { buffer_id: i * 4 + 3, byte_len: 2048, owner_pku_key: 1 },
                    ],
                );
            }
            base_deliv = black_box(base_r.drain(child.0));
        });
        let opt_ns = bench_median_ns(trials, || {
            for i in 0..msgs {
                let to = if i % 4 == 0 {
                    TargetOrigin::Exact(orig_a.clone())
                } else {
                    TargetOrigin::Exact(orig_b.clone())
                };
                let _ = tree.post_message(PostMessageEnvelope {
                    source_frame: root,
                    target_frame: child,
                    target_origin: to,
                    payload: vec![0xAA; 16],
                    transfers: vec![
                        Transferable::MessagePort { port_id: i * 4 + 1, entangled_peer_id: None },
                        Transferable::ArrayBuffer { buffer_id: i * 4 + 2, byte_len: 4096, owner_pku_key: 1 },
                        Transferable::ArrayBuffer { buffer_id: i * 4 + 3, byte_len: 2048, owner_pku_key: 1 },
                    ],
                });
            }
            opt_deliv = black_box(tree.drain_inbox(child).len());
        });
        assert_eq!(base_deliv, opt_deliv);
        rows.push(("oopif/post_message_storm", base_ns, opt_ns));
    }

    // 10. OOPIF SiteIsolationManager acquire/verify/release churn
    {
        let rounds = if is_debug { 30usize } else { 1_000usize };
        let origins: Vec<Origin> = (0..15)
            .map(|i| Origin::Tuple(OriginTuple::new("https", &format!("o{i}.example"), 443)))
            .collect();
        let mut base_ok = 0usize;
        let mut opt_ok = 0usize;
        let base_ns = bench_median_ns(trials, || {
            let mut mgr = baseline::BaselineSiteIsolation::new();
            let mut acc = 0usize;
            for _ in 0..rounds {
                let mut ids = [0u64; 15];
                for (i, o) in origins.iter().enumerate() {
                    ids[i] = mgr.acquire(o.clone()).unwrap().0;
                }
                if mgr.verify() {
                    acc += 1;
                }
                for id in ids {
                    mgr.release(id);
                }
            }
            base_ok = black_box(acc);
        });
        let opt_ns = bench_median_ns(trials, || {
            let mut mgr = SiteIsolationManager::new();
            let mut acc = 0usize;
            for _ in 0..rounds {
                let mut ids = [sex_web::oopif_isolation::SiteInstanceId(0); 15];
                for (i, o) in origins.iter().enumerate() {
                    ids[i] = mgr.acquire_site_instance(o.clone()).unwrap().id;
                }
                if mgr.verify_isolation_invariant() {
                    acc += 1;
                }
                for id in ids {
                    mgr.release_site_instance(id);
                }
            }
            opt_ok = black_box(acc);
        });
        assert_eq!(base_ok, opt_ok);
        rows.push(("oopif/site_isolation_churn", base_ns, opt_ns));
    }

    if !is_debug {
        println!("\n=== Wave 11 WebRTC + DevTools + OOPIF Paired Benchmarks (--release, median of {trials}) ===");
        println!("{:<32} {:>12} {:>12} {:>10}", "Benchmark", "Baseline", "Optimized", "Speedup");
        for (name, b_ns, o_ns) in &rows {
            let speedup = (*b_ns as f64) / (*o_ns as f64).max(1.0);
            println!(
                "{:<32} {:>9.2} us {:>9.2} us {:>9.2}x",
                name,
                (*b_ns as f64) / 1000.0,
                (*o_ns as f64) / 1000.0,
                speedup
            );
        }
    }
}
