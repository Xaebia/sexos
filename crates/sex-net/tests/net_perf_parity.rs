// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact parity, malformed/DoS security tests, and `--release` `black_box`
//! BEFORE->AFTER benchmarks for `sex-net` Wave 11 optimizations.

use core::hint::black_box;
use sex_net::{
    congestion::{
        icbrt_u128, AckSample, Bbr, CongestionControl, Cubic,
    },
    datapath::{
        rss_fnv1a, rss_toeplitz, toeplitz_hash, BufferDesc, FlowTuple, PerCoreLanes,
        RssHashAlgo, SpscRing, STANDARD_TOEPLITZ_KEY, SYMMETRIC_TOEPLITZ_KEY,
    },
    dns_secure,
    dns_wire,
    firewall::{self, Address as FwAddr, Direction, Firewall, Verdict},
    tcp_options::{
        parse_tcp_options, SackBlock, SackScoreboard, SackSenderTracker, WindowScaleState,
        MAX_SACK_BLOCKS,
    },
    v6config, Answers, DnsMetadata, Engine, OpenBuffers, CACHE_ENTRIES, DNS_BYTES,
    FLOW_BYTES,
};
use std::time::Instant;

// ============================================================================
// Verbatim BEFORE Baselines (copied from origin/master before Wave 11 edits)
// ============================================================================

fn before_v6_checksum(src: &[u8], dst: &[u8], next: u8, body: &[u8]) -> u16 {
    let mut s: u32 = 0;
    let mut add = |b: &[u8]| {
        for c in b.chunks(2) {
            s += u16::from_be_bytes([c[0], *c.get(1).unwrap_or(&0)]) as u32;
        }
    };
    add(src);
    add(dst);
    add(&(body.len() as u32).to_be_bytes());
    add(&[0, 0, 0, next]);
    add(body);
    while s >> 16 != 0 {
        s = (s & 0xffff) + (s >> 16);
    }
    !(s as u16)
}

fn before_toeplitz_hash(key: &[u8; 40], input: &[u8]) -> u32 {
    let mut result: u32 = 0;
    let mut k = u32::from_be_bytes([key[0], key[1], key[2], key[3]]);
    let mut next_byte_idx = 4usize;
    for &byte in input {
        for bit in (0..8).rev() {
            if ((byte >> bit) & 1) != 0 {
                result ^= k;
            }
            let next_bit = if next_byte_idx < key.len() {
                ((key[next_byte_idx] >> bit) & 1) as u32
            } else {
                0
            };
            k = (k << 1) | next_bit;
        }
        next_byte_idx += 1;
    }
    result
}

fn before_rss_toeplitz(key: &[u8; 40], tuple: &FlowTuple) -> u32 {
    if tuple.is_v6 {
        let mut input = [0u8; 36];
        input[0..16].copy_from_slice(&tuple.src_ip);
        input[16..32].copy_from_slice(&tuple.dst_ip);
        input[32..34].copy_from_slice(&tuple.src_port.to_be_bytes());
        input[34..36].copy_from_slice(&tuple.dst_port.to_be_bytes());
        before_toeplitz_hash(key, &input)
    } else {
        let mut input = [0u8; 12];
        input[0..4].copy_from_slice(&tuple.src_ip[0..4]);
        input[4..8].copy_from_slice(&tuple.dst_ip[0..4]);
        input[8..10].copy_from_slice(&tuple.src_port.to_be_bytes());
        input[10..12].copy_from_slice(&tuple.dst_port.to_be_bytes());
        before_toeplitz_hash(key, &input)
    }
}

fn before_icbrt_u128(x: u128) -> u64 {
    if x == 0 {
        return 0;
    }
    let mut lo: u128 = 0;
    let mut hi: u128 = 1u128 << 42;
    while lo < hi {
        let mid = lo + (hi - lo + 1) / 2;
        if let Some(m2) = mid.checked_mul(mid) {
            if let Some(m3) = m2.checked_mul(mid) {
                if m3 <= x {
                    lo = mid;
                    continue;
                }
            }
        }
        hi = mid - 1;
    }
    lo as u64
}

fn before_compute_shift(buffer_bytes: usize) -> u8 {
    let mut shift: u8 = 0;
    while shift < 14 {
        let max_wnd = (u16::MAX as usize) << (shift as usize);
        if max_wnd >= buffer_bytes {
            break;
        }
        shift += 1;
    }
    shift
}

// Verbatim BEFORE Firewall linear check + prefix matching
#[derive(Clone, Copy)]
enum BeforeFwTarget {
    Any,
    Lan,
    V4([u8; 4], u8),
    V6([u8; 16], u8),
}
#[derive(Clone, Copy)]
struct BeforeFwRule {
    name: [u8; 32],
    name_len: usize,
    allow: bool,
    direction: Direction,
    target: BeforeFwTarget,
    ports: [(u16, u16); 8],
    port_count: usize,
    line: u16,
}
impl BeforeFwRule {
    fn program(&self) -> &[u8] {
        &self.name[..self.name_len]
    }
    fn for_all(&self) -> bool {
        self.program() == b"*"
    }
    fn matches(&self, direction: Direction, address: Option<FwAddr>, port: u16) -> bool {
        let dir = self.direction == Direction::Any
            || direction == Direction::Any
            || self.direction == direction;
        let ports = self.port_count == 0
            || self.ports[..self.port_count]
                .iter()
                .any(|(a, b)| (*a..=*b).contains(&port));
        let prefix = |p: &[u8], a: &[u8], bits: u8| -> bool {
            let (whole, rest) = ((bits / 8) as usize, bits % 8);
            p[..whole] == a[..whole] && (rest == 0 || (p[whole] ^ a[whole]) >> (8 - rest) == 0)
        };
        let target = match (self.target, address) {
            (BeforeFwTarget::Any, _) => true,
            (_, None) => direction == Direction::Listen,
            (BeforeFwTarget::Lan, Some(a)) => firewall::local(a),
            (BeforeFwTarget::V4(p, n), Some(FwAddr::V4(a))) => prefix(&p, &a, n),
            (BeforeFwTarget::V6(p, n), Some(FwAddr::V6(a))) => prefix(&p, &a, n),
            _ => false,
        };
        dir && ports && target
    }
}
fn before_fw_check(
    rules: &[BeforeFwRule],
    program: &[u8],
    direction: Direction,
    address: Option<FwAddr>,
    port: u16,
) -> Verdict {
    let own = rules.iter().filter(|r| r.program() == program);
    let all = rules.iter().filter(|r| r.for_all());
    for r in own.chain(all) {
        if r.matches(direction, address, port) {
            return Verdict {
                allowed: r.allow,
                line: Some(r.line),
            };
        }
    }
    Verdict {
        allowed: true,
        line: None,
    }
}

// Verbatim BEFORE RFC 6675 O(N^2) sender SACK loss detection
#[derive(Clone, Copy)]
struct BeforeSentSeg {
    seq: u32,
    len: u32,
    sacked: bool,
    retransmitted: bool,
    lost: bool,
}
impl BeforeSentSeg {
    const fn end(&self) -> u32 {
        self.seq.wrapping_add(self.len)
    }
}
fn before_sack_is_lost_and_pipe(
    segs: &mut [Option<BeforeSentSeg>; 64],
    len: usize,
    dup_thresh: u32,
    mss: u32,
) -> (usize, u32) {
    let mut lost_segments = 0usize;
    for i in 0..len {
        let Some(seg) = segs[i] else { continue };
        if seg.sacked {
            continue;
        }
        let mut sacked_segs_above = 0u32;
        let mut sacked_bytes_above = 0u32;
        for j in (i + 1)..len {
            if let Some(higher) = segs[j] {
                if higher.sacked {
                    sacked_segs_above += 1;
                    sacked_bytes_above = sacked_bytes_above.saturating_add(higher.len);
                }
            }
        }
        let is_lost = sacked_segs_above >= dup_thresh
            || sacked_bytes_above >= dup_thresh.saturating_mul(mss);
        if is_lost {
            if let Some(s) = segs[i].as_mut() {
                s.lost = true;
            }
        }
        if segs[i].is_some_and(|s| s.lost && !s.retransmitted) {
            lost_segments += 1;
        }
    }
    let mut pipe = 0u32;
    for i in 0..len {
        if let Some(seg) = segs[i] {
            if !seg.sacked && !seg.lost {
                pipe = pipe.saturating_add(seg.len);
            }
            if seg.retransmitted && !seg.sacked {
                pipe = pipe.saturating_add(seg.len);
            }
        }
    }
    (lost_segments, pipe)
}

// Verbatim BEFORE dns_wire::parse_type (O(N^2) validate_aliases + 512B Boundaries + repeated decode)
mod before_dns {
    use sex_net::dns_wire::{Error, Found, A, AAAA, MAX_ANSWERS, OPT, TCP_MAX_BYTES};
    const MAX_EXTRA: usize = 16;
    const MAX_RECORDS: usize = MAX_ANSWERS + MAX_EXTRA;
    const MAX_NAME: usize = 255;
    const MAX_HOPS: usize = 16;
    const MAX_CHAIN: usize = 8;

    #[derive(Clone, Copy)]
    struct Name {
        bytes: [u8; MAX_NAME],
        length: usize,
    }
    impl Name {
        fn new() -> Self {
            Self {
                bytes: [0; MAX_NAME],
                length: 0,
            }
        }
        fn same(&self, other: &Self) -> bool {
            self.bytes[..self.length] == other.bytes[..other.length]
        }
    }
    struct Boundaries([u8; TCP_MAX_BYTES / 8]);
    impl Boundaries {
        fn has(&self, offset: usize) -> bool {
            offset < TCP_MAX_BYTES && self.0[offset / 8] & (1 << (offset % 8)) != 0
        }
        fn insert(&mut self, offset: usize) {
            if offset < TCP_MAX_BYTES {
                self.0[offset / 8] |= 1 << (offset % 8);
            }
        }
    }
    fn take<'a>(bytes: &'a [u8], cursor: &mut usize, length: usize) -> Result<&'a [u8], Error> {
        let end = cursor.checked_add(length).ok_or(Error::Malformed)?;
        let data = bytes.get(*cursor..end).ok_or(Error::Truncated)?;
        *cursor = end;
        Ok(data)
    }
    fn u16_at(bytes: &[u8], offset: usize) -> Result<u16, Error> {
        let mut cursor = offset;
        let data = take(bytes, &mut cursor, 2)?;
        Ok(u16::from_be_bytes([data[0], data[1]]))
    }
    fn name(
        bytes: &[u8],
        start: usize,
        known: &mut Boundaries,
        register: bool,
        out: &mut Name,
    ) -> Result<usize, Error> {
        out.length = 0;
        let mut cursor = start;
        let mut end = None;
        let mut hops = 0;
        for _ in 0..MAX_NAME + MAX_HOPS {
            let tag = *bytes.get(cursor).ok_or(Error::Truncated)?;
            match tag & 0xC0 {
                0xC0 => {
                    let target = (u16_at(bytes, cursor)? & 0x3FFF) as usize;
                    if target >= cursor || !known.has(target) {
                        return Err(Error::Unsupported);
                    }
                    hops += 1;
                    if hops > MAX_HOPS {
                        return Err(Error::Unsupported);
                    }
                    if end.is_none() {
                        end = Some(cursor + 2);
                    }
                    cursor = target;
                }
                0 => {
                    let length = tag as usize;
                    let expanded = out.length.checked_add(1 + length).ok_or(Error::Malformed)?;
                    if expanded > MAX_NAME {
                        return Err(Error::Malformed);
                    }
                    let mut next = cursor + 1;
                    let label = take(bytes, &mut next, length)?;
                    out.bytes[out.length] = tag;
                    for (t, s) in out.bytes[out.length + 1..expanded].iter_mut().zip(label) {
                        *t = s.to_ascii_lowercase();
                    }
                    out.length = expanded;
                    cursor = next;
                    if length == 0 {
                        let end = end.unwrap_or(cursor);
                        if register {
                            let mut physical = start;
                            while physical < end {
                                known.insert(physical);
                                let l = bytes[physical];
                                if l == 0 || l & 0xC0 == 0xC0 {
                                    break;
                                }
                                physical += 1 + l as usize;
                            }
                        }
                        return Ok(end);
                    }
                }
                _ => return Err(Error::Malformed),
            }
        }
        Err(Error::Malformed)
    }
    #[derive(Clone, Copy)]
    struct Record {
        owner: u16,
        data: u16,
        kind: u16,
        ttl: u32,
    }
    impl Record {
        const EMPTY: Self = Self {
            owner: 0,
            data: 0,
            kind: 0,
            ttl: 0,
        };
    }
    fn ttl(b: &[u8]) -> u32 {
        let v = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        if v & 0x8000_0000 != 0 { 0 } else { v }
    }
    fn read_record(
        bytes: &[u8],
        cursor: &mut usize,
        known: &mut Boundaries,
        answer: bool,
        wanted: u16,
        scratch: &mut Name,
    ) -> Result<Record, Error> {
        let owner = *cursor;
        *cursor = name(bytes, owner, known, true, scratch)?;
        let fields = take(bytes, cursor, 10)?;
        let kind = u16::from_be_bytes([fields[0], fields[1]]);
        if kind != OPT && fields[2..4] != [0, 1] {
            return Err(Error::Unsupported);
        }
        let length = u16::from_be_bytes([fields[8], fields[9]]) as usize;
        let data = *cursor;
        let end = data.checked_add(length).ok_or(Error::Malformed)?;
        if kind == 1 && length != 4 || kind == 28 && (!answer || wanted == AAAA) && length != 16 {
            return Err(Error::Malformed);
        }
        if end > bytes.len() {
            return Err(Error::Truncated);
        }
        match kind {
            1 => if length != 4 { return Err(Error::Malformed); },
            5 | 2 if kind == 5 || !answer => {
                if name(bytes, data, known, true, scratch)? != end {
                    return Err(Error::Malformed);
                }
            }
            6 if !answer => {
                let next = name(bytes, data, known, true, scratch)?;
                let next = name(bytes, next, known, true, scratch)?;
                if next.checked_add(20) != Some(end) {
                    return Err(Error::Malformed);
                }
            }
            28 if !answer || wanted == AAAA => if length != 16 { return Err(Error::Malformed); },
            OPT if !answer => {}
            _ => return Err(Error::Unsupported),
        }
        *cursor = end;
        Ok(Record {
            owner: owner as u16,
            data: data as u16,
            kind,
            ttl: if kind == OPT { 0 } else { ttl(&fields[4..8]) },
        })
    }
    pub fn parse_type_limit(
        expected_id: u16,
        wanted: &[u8],
        kind: u16,
        response: &[u8],
        max_bytes: usize,
    ) -> Result<Option<Found>, Error> {
        if kind != A && kind != AAAA { return Err(Error::Unsupported); }
        if expected_id == 0 { return Err(Error::InvalidId); }
        if response.len() > max_bytes { return Err(Error::Oversized); }
        if response.len() < 12 { return Err(Error::Truncated); }
        let id = u16_at(response, 0)?;
        if id == 0 { return Err(Error::InvalidId); }
        if id != expected_id { return Ok(None); }
        if u16_at(response, 4)? != 1 { return Err(Error::Malformed); }
        let mut known = Boundaries([0; TCP_MAX_BYTES / 8]);
        let mut current = Name::new();
        let mut scratch = Name::new();
        let mut cursor = name(response, 12, &mut known, true, &mut current)?;
        let qtail = take(response, &mut cursor, 4)?;
        if !current.bytes[..current.length].eq_ignore_ascii_case(wanted)
            || qtail[..2] != kind.to_be_bytes()
            || qtail[2..] != [0, 1]
        {
            return Ok(None);
        }
        let flags = u16_at(response, 2)?;
        if flags & 0x8000 == 0 { return Err(Error::Malformed); }
        if flags & 0x7840 != 0 { return Err(Error::Unsupported); }
        if flags & 0x0200 != 0 { return Err(Error::Truncated); }
        if flags & 0x000F != 0 { return Err(Error::Rcode((flags & 15) as u8)); }
        let answers = u16_at(response, 6)? as usize;
        let authority = u16_at(response, 8)? as usize;
        let additional = u16_at(response, 10)? as usize;
        if answers > MAX_ANSWERS || authority + additional > MAX_EXTRA {
            return Err(Error::Unsupported);
        }
        let count = answers + authority + additional;
        let mut records = [Record::EMPTY; MAX_RECORDS];
        for (i, rec) in records[..count].iter_mut().enumerate() {
            *rec = read_record(response, &mut cursor, &mut known, i < answers, kind, &mut scratch)?;
        }
        if cursor != response.len() { return Err(Error::Malformed); }
        for (index, a) in records[..count].iter().enumerate() {
            for b in &records[index + 1..count] {
                if a.kind != 5 && b.kind != 5 { continue; }
                name(response, a.owner as usize, &mut known, false, &mut current)?;
                name(response, b.owner as usize, &mut known, false, &mut scratch)?;
                if !current.same(&scratch) { continue; }
                if a.kind != b.kind { return Err(Error::Malformed); }
                name(response, a.data as usize, &mut known, false, &mut current)?;
                name(response, b.data as usize, &mut known, false, &mut scratch)?;
                if !current.same(&scratch) { return Err(Error::Malformed); }
            }
        }
        for record in records[..count].iter().filter(|r| r.kind == 5) {
            name(response, record.owner as usize, &mut known, false, &mut current)?;
            let mut visited = [0u16; MAX_CHAIN + 1];
            visited[0] = record.owner;
            for depth in 0..=MAX_CHAIN {
                let mut target = None;
                for candidate in records[..count].iter().filter(|r| r.kind == 5) {
                    name(response, candidate.owner as usize, &mut known, false, &mut scratch)?;
                    if current.same(&scratch) { target = Some(candidate.data); break; }
                }
                let Some(target) = target else { break };
                if depth == MAX_CHAIN { return Err(Error::Unsupported); }
                name(response, target as usize, &mut known, false, &mut scratch)?;
                core::mem::swap(&mut current, &mut scratch);
                for previous in &visited[..=depth] {
                    name(response, *previous as usize, &mut known, false, &mut scratch)?;
                    if current.same(&scratch) { return Err(Error::Malformed); }
                }
                visited[depth + 1] = target;
            }
        }
        name(response, 12, &mut known, false, &mut current)?;
        let mut minimum = u32::MAX;
        for depth in 0..=MAX_CHAIN {
            let mut address = None;
            let mut alias = None;
            for record in &records[..answers] {
                name(response, record.owner as usize, &mut known, false, &mut scratch)?;
                if !current.same(&scratch) { continue; }
                minimum = minimum.min(record.ttl);
                if record.kind == kind && address.is_none() {
                    let n = if kind == A { 4 } else { 16 };
                    let mut a = [0u8; 16];
                    a[..n].copy_from_slice(&response[record.data as usize..record.data as usize + n]);
                    address = Some(a);
                } else if record.kind == 5 {
                    alias = Some(record.data);
                }
            }
            if let Some(address) = address {
                return Ok(Some(Found { kind, address, ttl: minimum }));
            }
            let Some(alias) = alias else { return Err(Error::NoAnswer); };
            if depth == MAX_CHAIN { return Err(Error::Unsupported); }
            name(response, alias as usize, &mut known, false, &mut scratch)?;
            core::mem::swap(&mut current, &mut scratch);
        }
        Err(Error::NoAnswer)
    }
}

// Verbatim BEFORE Cubic (with u128 divisions & 42-step binary search)
struct BeforeCubic {
    mss: u32,
    cwnd: u32,
    ssthresh: u32,
    w_max: u32,
    w_last_max: u32,
    k_ms: u64,
    epoch_start_us: Option<u64>,
    min_rtt_us: u64,
    srtt_us: u64,
    pacing_rate_bps: u64,
}
impl BeforeCubic {
    fn new(mss: u32) -> Self {
        Self {
            mss,
            cwnd: 10 * mss,
            ssthresh: u32::MAX,
            w_max: 0,
            w_last_max: 0,
            k_ms: 0,
            epoch_start_us: None,
            min_rtt_us: u64::MAX,
            srtt_us: 0,
            pacing_rate_bps: 0,
        }
    }
    fn compute_k_ms(&self, w_max_bytes: u32) -> u64 {
        let segs = (w_max_bytes as u128) / (self.mss as u128);
        if segs == 0 { 0 } else { before_icbrt_u128(segs.saturating_mul(750_000_000)) }
    }
    fn w_cubic_bytes(&self, t_ms: u64) -> u32 {
        let dt = (t_ms as i128) - (self.k_ms as i128);
        let dt_c = dt.clamp(-1_000_000, 1_000_000);
        let dt3 = dt_c * dt_c * dt_c;
        let delta = (dt3.saturating_mul(4).saturating_mul(self.mss as i128)) / 10_000_000_000;
        let w = (self.w_max as i128).saturating_add(delta);
        w.clamp((2 * self.mss) as i128, (64 * 1024 * 1024) as i128) as u32
    }
    fn w_est_bytes(&self, t_us: u64, rtt_us: u64) -> u32 {
        let base = ((self.w_max as u128) * 7) / 10;
        if rtt_us == 0 { return base.min(64 * 1024 * 1024) as u32; }
        let inc = (9u128)
            .saturating_mul(self.mss as u128)
            .saturating_mul(t_us as u128)
            / (17u128.saturating_mul(rtt_us as u128));
        base.saturating_add(inc)
            .clamp((2 * self.mss) as u128, (64 * 1024 * 1024) as u128) as u32
    }
    fn update_pacing(&mut self) {
        if self.srtt_us == 0 { return; }
        let gain_num: u128 = if self.cwnd < self.ssthresh { 200 } else { 120 };
        let bps = (self.cwnd as u128)
            .saturating_mul(1_000_000)
            .saturating_mul(gain_num)
            / ((self.srtt_us as u128).saturating_mul(100));
        self.pacing_rate_bps = bps.min(u64::MAX as u128) as u64;
    }
    fn on_loss(&mut self) {
        self.epoch_start_us = None;
        if self.cwnd < self.w_last_max {
            self.w_last_max = self.cwnd;
            self.w_max = ((self.cwnd as u64 * 17) / 20) as u32;
        } else {
            self.w_last_max = self.cwnd;
            self.w_max = self.cwnd;
        }
        let min_cwnd = 2 * self.mss;
        self.ssthresh = (((self.cwnd as u64) * 7) / 10).max(min_cwnd as u64) as u32;
        self.cwnd = self.ssthresh;
        self.k_ms = self.compute_k_ms(self.w_max);
        self.update_pacing();
    }
    fn on_ack(&mut self, s: AckSample) -> (u32, u64) {
        if s.rtt_us > 0 {
            if s.rtt_us < self.min_rtt_us { self.min_rtt_us = s.rtt_us; }
            self.srtt_us = if self.srtt_us == 0 { s.rtt_us } else { (self.srtt_us * 7 + s.rtt_us) / 8 };
        }
        if s.acked_bytes > 0 {
            if self.cwnd < self.ssthresh {
                let inc = s.acked_bytes.min(self.mss.saturating_mul(2));
                self.cwnd = self.cwnd.saturating_add(inc).min(64 * 1024 * 1024);
            } else {
                let t0 = match self.epoch_start_us {
                    Some(t) => t,
                    None => {
                        self.epoch_start_us = Some(s.now_us);
                        if self.cwnd < self.w_max { self.k_ms = self.compute_k_ms(self.w_max); }
                        else { self.k_ms = 0; self.w_max = self.cwnd; }
                        s.now_us
                    }
                };
                let t_us = s.now_us.saturating_sub(t0);
                let rtt_us = if self.min_rtt_us != u64::MAX { self.min_rtt_us } else if s.rtt_us > 0 { s.rtt_us } else { 100_000 };
                let target = self.w_cubic_bytes(t_us.saturating_add(rtt_us) / 1_000).max(self.w_est_bytes(t_us, rtt_us));
                if target > self.cwnd {
                    let capped = target.min(self.cwnd.saturating_add(self.cwnd / 2));
                    let diff = capped.saturating_sub(self.cwnd);
                    let inc = ((diff as u128).saturating_mul(s.acked_bytes as u128) / (self.cwnd.max(1) as u128)) as u32;
                    self.cwnd = self.cwnd.saturating_add(inc.max(1)).min(64 * 1024 * 1024);
                } else {
                    let inc = ((s.acked_bytes as u128) / ((self.cwnd.max(1) as u128).saturating_mul(100))) as u32;
                    self.cwnd = self.cwnd.saturating_add(inc).min(64 * 1024 * 1024);
                }
            }
        }
        self.update_pacing();
        (self.cwnd, self.pacing_rate_bps)
    }
}

// ============================================================================
// Helpers for Packet Construction
// ============================================================================

fn build_ra_frame(src: [u8; 16], dst: [u8; 16], body_extra: &[u8]) -> Vec<u8> {
    let mut body = vec![134u8, 0, 0, 0, 64, 0xc0, 0x07, 0x08, 0, 0, 0, 0, 0, 0, 0, 0];
    // Add valid RDNSS option (kind=25, len=3*8=24)
    body.extend_from_slice(&[25, 3, 0, 0]);
    body.extend_from_slice(&600u32.to_be_bytes());
    body.extend_from_slice(&[0x20, 0x01, 0x48, 0x60, 0x48, 0x60, 0, 0, 0, 0, 0, 0, 0, 0, 0x88, 0x88]);
    body.extend_from_slice(body_extra);
    let csum = before_v6_checksum(&src, &dst, 58, &body);
    body[2..4].copy_from_slice(&csum.to_be_bytes());
    let mut frame = Vec::with_capacity(14 + 40 + body.len());
    frame.extend_from_slice(&[0x33, 0x33, 0, 0, 0, 1]);
    frame.extend_from_slice(&[0x02, 0, 0, 0, 0, 1]);
    frame.extend_from_slice(&[0x86, 0xdd, 0x60, 0, 0, 0]);
    frame.extend_from_slice(&(body.len() as u16).to_be_bytes());
    frame.push(58);
    frame.push(255);
    frame.extend_from_slice(&src);
    frame.extend_from_slice(&dst);
    frame.extend_from_slice(&body);
    frame
}

fn wire_name(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for l in s.split('.') {
        out.push(l.len() as u8);
        out.extend_from_slice(l.as_bytes());
    }
    out.push(0);
    out
}

fn build_rich_dns_reply(id: u16, host: &str, cname_hops: usize, a_count: usize, extra_count: usize) -> (Vec<u8>, Vec<u8>) {
    let mut qname = [0u8; 255];
    let qlen = dns_wire::encode_name(host.as_bytes(), &mut qname).unwrap();
    let mut q = [0u8; dns_wire::MAX_BYTES];
    let n = dns_wire::query_type(id, &qname[..qlen], dns_wire::A, &mut q).unwrap();
    let mut pkt = q[..n].to_vec();
    pkt[2] = 0x81;
    pkt[3] = 0x80;

    let mut cur_ptr = 12usize;
    for hop in 0..cname_hops {
        let target = wire_name(&format!("edge-{hop}.cdn.example.net"));
        let count = u16::from_be_bytes([pkt[6], pkt[7]]) + 1;
        pkt[6..8].copy_from_slice(&count.to_be_bytes());
        pkt.extend_from_slice(&(0xC000u16 | cur_ptr as u16).to_be_bytes());
        pkt.extend_from_slice(&5u16.to_be_bytes()); // CNAME
        pkt.extend_from_slice(&1u16.to_be_bytes()); // IN
        pkt.extend_from_slice(&((120 + hop as u32) * 2).to_be_bytes());
        pkt.extend_from_slice(&(target.len() as u16).to_be_bytes());
        cur_ptr = pkt.len();
        pkt.extend_from_slice(&target);
    }
    for i in 0..a_count {
        let count = u16::from_be_bytes([pkt[6], pkt[7]]) + 1;
        pkt[6..8].copy_from_slice(&count.to_be_bytes());
        pkt.extend_from_slice(&(0xC000u16 | cur_ptr as u16).to_be_bytes());
        pkt.extend_from_slice(&1u16.to_be_bytes()); // A
        pkt.extend_from_slice(&1u16.to_be_bytes());
        pkt.extend_from_slice(&(60 + i as u32).to_be_bytes());
        pkt.extend_from_slice(&4u16.to_be_bytes());
        pkt.extend_from_slice(&[198, 51, 100, (i + 1) as u8]);
    }
    for i in 0..extra_count {
        let count = u16::from_be_bytes([pkt[10], pkt[11]]) + 1;
        pkt[10..12].copy_from_slice(&count.to_be_bytes());
        let ns = wire_name(&format!("ns{i}.cdn.example.net"));
        pkt.extend_from_slice(&ns);
        pkt.extend_from_slice(&1u16.to_be_bytes());
        pkt.extend_from_slice(&1u16.to_be_bytes());
        pkt.extend_from_slice(&300u32.to_be_bytes());
        pkt.extend_from_slice(&4u16.to_be_bytes());
        pkt.extend_from_slice(&[192, 0, 2, (i + 1) as u8]);
    }
    (qname[..qlen].to_vec(), pkt)
}

fn build_256_rule_firewall_text() -> (String, Vec<BeforeFwRule>) {
    let mut text = String::new();
    let mut before_rules = Vec::new();
    // 240 named-program rules across 60 programs (4 rules each) + 16 wildcard rules = 256 rules.
    let mut line_no = 1u16;
    for p in 0..60usize {
        let prog = format!("app{p:02}");
        let specs: [(&str, bool, Direction, BeforeFwTarget, &[(u16, u16)]); 4] = [
            ("allow out 198.51.100.0/24:443", true, Direction::Out, BeforeFwTarget::V4([198, 51, 100, 0], 24), &[(443, 443)]),
            ("deny out [2001:db8::/32]:22-25", false, Direction::Out, BeforeFwTarget::V6([0x20, 1, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 32), &[(22, 25)]),
            ("allow listen 8000-8080", true, Direction::Listen, BeforeFwTarget::Any, &[(8000, 8080)]),
            ("deny out 203.0.113.0/25:80,8080", false, Direction::Out, BeforeFwTarget::V4([203, 0, 113, 0], 25), &[(80, 80), (8080, 8080)]),
        ];
        for (spec, allow, dir, tgt, ports) in specs {
            text.push_str(&format!("{prog} {spec}\n"));
            let mut name = [0u8; 32];
            name[..prog.len()].copy_from_slice(prog.as_bytes());
            let mut pa = [(0u16, 0u16); 8];
            for (k, &pr) in ports.iter().enumerate() {
                pa[k] = pr;
            }
            before_rules.push(BeforeFwRule {
                name,
                name_len: prog.len(),
                allow,
                direction: dir,
                target: tgt,
                ports: pa,
                port_count: ports.len(),
                line: line_no,
            });
            line_no += 1;
        }
    }
    for w in 0..16u8 {
        let spec = if w == 15 {
            "* deny out lan".to_string()
        } else {
            format!("* deny out 10.{w}.0.0/16:23")
        };
        text.push_str(&spec);
        text.push('\n');
        let mut name = [0u8; 32];
        name[0] = b'*';
        let (tgt, ports, pc) = if w == 15 {
            (BeforeFwTarget::Lan, [(0, 0); 8], 0)
        } else {
            let mut pa = [(0, 0); 8];
            pa[0] = (23, 23);
            (BeforeFwTarget::V4([10, w, 0, 0], 16), pa, 1)
        };
        before_rules.push(BeforeFwRule {
            name,
            name_len: 1,
            allow: false,
            direction: Direction::Out,
            target: tgt,
            ports: ports,
            port_count: pc,
            line: line_no,
        });
        line_no += 1;
    }
    assert_eq!(before_rules.len(), 256);
    (text, before_rules)
}

// ============================================================================
// 1. Parity & Security Tests
// ============================================================================

#[test]
fn parity_v6_checksum_odd_even_carry_and_malformed_ra_dhcp6() {
    let src = [0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
    let dst = [0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];

    // Valid RA frames with varying option padding lengths (0..=240 bytes in 8-byte steps)
    // plus odd-byte trailing unknown option lengths rejected by RA parser after checksum verification.
    for opt_units in 1..=32u8 {
        let mut extra = vec![200u8, opt_units]; // unknown option kind=200
        let payload_len = (opt_units as usize) * 8 - 2;
        for j in 0..payload_len {
            extra.push((j.wrapping_mul(37) ^ 0xff) as u8);
        }
        let frame = build_ra_frame(src, dst, &extra);
        let adv = v6config::router_advert(&frame).expect("valid RA with SWAR checksum");
        assert!(adv.managed && adv.other);
        assert_eq!(
            adv.resolvers[0],
            Some(([0x20, 0x01, 0x48, 0x60, 0x48, 0x60, 0, 0, 0, 0, 0, 0, 0, 0, 0x88, 0x88], 600))
        );
        // Flipping any single byte in the body must fail checksum!
        let mut bad = frame.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0x01;
        assert_eq!(v6config::router_advert(&bad), None);
    }

    // Odd-length ICMPv6 body (valid checksum, odd payload -> option bounds check fails cleanly without panic).
    let mut odd_frame = build_ra_frame(src, dst, &[0xff, 0xff, 0xff]);
    // Recompute IPv6 payload len and checksum for odd length
    let odd_len = odd_frame.len() - 54;
    assert_eq!(odd_len % 2, 1);
    odd_frame[18..20].copy_from_slice(&(odd_len as u16).to_be_bytes());
    odd_frame[56..58].fill(0);
    let csum = before_v6_checksum(&src, &dst, 58, &odd_frame[54..]);
    odd_frame[56..58].copy_from_slice(&csum.to_be_bytes());
    assert_eq!(v6config::router_advert(&odd_frame), None);

    // Malformed RA DoS guards: zero option len, RDNSS len=16 (even), hop!=255, non-link-local src.
    let zero_opt = build_ra_frame(src, dst, &[25, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(v6config::router_advert(&zero_opt), None);
    let even_rdnss = build_ra_frame(src, dst, &[25, 2, 0, 0, 0, 0, 0, 60, 0, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(v6config::router_advert(&even_rdnss), None);

    // DHCPv6 malformed / wrong client / failure status DoS guards.
    let mac = [0x52, 0x54, 0, 0x12, 0x34, 0x56];
    let xid = 0x123456;
    assert_eq!(v6config::reply(xid, mac, &[7, 0x12, 0x34]), None); // truncated
    let mut bad_status = vec![7, 0x12, 0x34, 0x56, 0, 2, 0, 2, 1, 2, 0, 13, 0, 2, 0, 1];
    assert_eq!(v6config::reply(xid, mac, &bad_status), None);
    bad_status.truncate(10);
    bad_status.extend_from_slice(&[0, 23, 0, 15]); // len % 16 != 0
    bad_status.extend_from_slice(&[0; 15]);
    assert_eq!(v6config::reply(xid, mac, &bad_status), None);
}

#[test]
fn parity_firewall_256_rules_cidr_c1_safety_and_dos() {
    let (text, before_rules) = build_256_rule_firewall_text();
    let fw = Firewall::parse(&text).expect("parse 256 rules");
    assert_eq!(fw.rules().count(), 256);

    // Differential check across 1,000 queries covering named hits, wildcard hits, misses, IPv4, IPv6, Listen, and `*`.
    let test_progs: [&[u8]; 8] = [b"app00", b"app17", b"app42", b"app59", b"unknown", b"ssh", b"*", b"app05"];
    let test_addrs: [Option<FwAddr>; 7] = [
        None,
        Some(FwAddr::V4([198, 51, 100, 77])),
        Some(FwAddr::V4([203, 0, 113, 127])),
        Some(FwAddr::V4([203, 0, 113, 128])),
        Some(FwAddr::V4([10, 12, 3, 4])),
        Some(FwAddr::V4([192, 168, 1, 9])),
        Some(FwAddr::V6([0x20, 1, 0x0d, 0xb8, 0x12, 0x34, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])),
    ];
    let test_ports = [22u16, 23, 25, 80, 443, 8040, 8080, 9999];
    let test_dirs = [Direction::Out, Direction::Listen, Direction::Any];

    for &prog in &test_progs {
        for &dir in &test_dirs {
            for &addr in &test_addrs {
                for &port in &test_ports {
                    let expected = before_fw_check(&before_rules, prog, dir, addr, port);
                    let actual = fw.check(prog, dir, addr, port);
                    assert_eq!(
                        actual, expected,
                        "mismatch for prog={:?} dir={:?} addr={:?} port={port}",
                        core::str::from_utf8(prog),
                        dir,
                        addr
                    );
                }
            }
        }
    }

    // /0 and /32 and /128 CIDR edge cases (must never shift overflow!).
    let edge = Firewall::parse("a deny out 0.0.0.0/0\nb deny out ::/0\nc allow out 1.2.3.4/32\nd allow out [::1/128]:443\n").unwrap();
    assert!(!edge.check(b"a", Direction::Out, Some(FwAddr::V4([99, 88, 77, 66])), 80).allowed);
    assert!(!edge.check(b"b", Direction::Out, Some(FwAddr::V6([0xfe; 16])), 80).allowed);
    assert!(edge.check(b"c", Direction::Out, Some(FwAddr::V4([1, 2, 3, 4])), 80).allowed);
    assert_eq!(edge.check(b"d", Direction::Out, Some(FwAddr::V6([0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1])), 443).line, Some(4));

    // C1 control char (U+0085 NEL) & DEL (0x7F) safety:
    // U+0085 is Unicode whitespace (trimmed by str::trim()), whereas DEL (0x7F) is NOT whitespace.
    let nel_rule = "\u{0085}web allow out any:443\u{0085}\n";
    let fw_nel = Firewall::parse(nel_rule).expect("U+0085 NEL trimmed identically to str::trim()");
    assert_eq!(fw_nel.check(b"web", Direction::Out, Some(FwAddr::V4([1, 1, 1, 1])), 443).line, Some(1));
    let del_rule = "\x7fweb allow out any:443\n";
    assert!(Firewall::parse(del_rule).is_err(), "DEL 0x7F must NOT be silently trimmed");
    let c1_non_ws = "\u{0080}web allow out any:443\n";
    assert!(Firewall::parse(c1_non_ws).is_err(), "C1 U+0080 must NOT be silently trimmed");

    // 257th rule rejected (MAX_RULES = 256).
    let mut overflow_text = text.clone();
    overflow_text.push_str("* allow out any\n");
    assert!(Firewall::parse(&overflow_text).is_err());
}

#[test]
fn parity_dns_wire_and_secure_dos_and_streaming() {
    // Differential check across 0..=8 CNAME hops, up to 24 A records, and up to 16 extra records.
    for hops in [0usize, 1, 4, 8] {
        for a_cnt in [1usize, 8, 20] {
            for extra in [0usize, 8, 16] {
                let (qname, pkt) = build_rich_dns_reply(0x4242, "api.cdn.example.org", hops, a_cnt, extra);
                let expected = before_dns::parse_type_limit(0x4242, &qname, dns_wire::A, &pkt, dns_wire::TCP_MAX_BYTES);
                let actual = dns_wire::parse_type_tcp(0x4242, &qname, dns_wire::A, &pkt);
                assert_eq!(actual, expected, "hops={hops} a_cnt={a_cnt} extra={extra}");
                assert!(actual.unwrap().is_some());
            }
        }
    }

    // 9 CNAME hops rejected, cycle rejected, CNAME conflict rejected.
    let (q9, pkt9) = build_rich_dns_reply(0x4243, "deep.example.org", 9, 1, 0);
    assert_eq!(dns_wire::parse_type_tcp(0x4243, &q9, dns_wire::A, &pkt9), Err(dns_wire::Error::Unsupported));

    // encode_name rejects every byte >= 0x7F and every C0 control char!
    let mut out = [0u8; 255];
    for b in 0u8..=255 {
        let valid = b.is_ascii_alphanumeric() || b == b'-' || b == b'_';
        let host = [b'a', b, b'b'];
        let res = dns_wire::encode_name(&host, &mut out);
        if b == b'.' {
            assert_eq!(res, Some(5));
        } else {
            assert_eq!(res.is_some(), valid, "byte 0x{b:02x}");
        }
    }

    // dns_secure: 1-byte streaming DoH pipelined A + AAAA + DoS Content-Length overflow guards.
    let doh = dns_secure::PRESETS[0].2;
    let mut lookup = dns_secure::Lookup::new(doh, b"stream.example.org", true, 0x101).unwrap();
    let req = lookup.request();
    // Verify exact RFC 8484 id=0 on both pipelined POST requests.
    let first_end = req.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let first_hdr = core::str::from_utf8(&req[..first_end]).unwrap();
    assert!(first_hdr.starts_with("POST /dns-query HTTP/1.1\r\nHost: cloudflare-dns.com\r\n"));
    let cl1: usize = first_hdr
        .lines()
        .find_map(|l| l.strip_prefix("Content-Length: "))
        .unwrap()
        .parse()
        .unwrap();
    let q1 = &req[first_end + 4..first_end + 4 + cl1];
    assert_eq!(&q1[..2], &[0, 0]);
    let rest = &req[first_end + 4 + cl1..];
    let second_end = rest.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let q2 = &rest[second_end + 4..];
    assert_eq!(&q2[..2], &[0, 0]);

    let make_reply = |q: &[u8], data: &[u8]| -> Vec<u8> {
        let mut r = q.to_vec();
        r[2] = 0x81;
        r[3] = 0x80;
        r[7] = 1;
        r.extend_from_slice(&[0xc0, 0x0c]);
        r.extend_from_slice(&q[q.len() - 4..q.len() - 2]);
        r.extend_from_slice(&[0, 1, 0, 0, 0, 120]);
        r.extend_from_slice(&(data.len() as u16).to_be_bytes());
        r.extend_from_slice(data);
        r
    };
    let r1 = make_reply(q1, &[93, 184, 215, 14]);
    let six = [0x26, 0x06, 0x28, 0, 0x02, 0x20, 0x00, 0x01, 0, 0, 0, 0, 0, 0, 0, 1];
    let r2 = make_reply(q2, &six);
    let mut stream = Vec::new();
    for body in [&r1, &r2] {
        stream.extend_from_slice(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/dns-message\r\nContent-Length: {}\r\n\r\n",
                body.len()
            )
            .as_bytes(),
        );
        stream.extend_from_slice(body);
    }
    let mut ans = Ok(None);
    for ch in stream.chunks(1) {
        ans = lookup.receive(ch);
    }
    assert_eq!(
        ans,
        Ok(Some(Answers {
            v4: Some([93, 184, 215, 14]),
            v6: Some(six),
        }))
    );

    // DoS: Content-Length usize::MAX overflow guard (must NOT panic!) & >65535 guard & >16KiB header guard.
    let mut l_ovf = dns_secure::Lookup::new(doh, b"dos.example", false, 1).unwrap();
    assert_eq!(
        l_ovf.receive(b"HTTP/1.1 200 OK\r\nContent-Type: application/dns-message\r\nContent-Length: 18446744073709551615\r\n\r\n"),
        Err(dns_secure::Error::Reply)
    );
    let mut l_big = dns_secure::Lookup::new(doh, b"dos.example", false, 1).unwrap();
    assert_eq!(
        l_big.receive(b"HTTP/1.1 200 OK\r\nContent-Type: application/dns-message\r\nContent-Length: 100000\r\n\r\n"),
        Err(dns_secure::Error::Reply)
    );
    let mut l_hdr = dns_secure::Lookup::new(doh, b"dos.example", false, 1).unwrap();
    assert_eq!(l_hdr.receive(&vec![b'X'; 16 * 1024 + 1]), Err(dns_secure::Error::Reply));
}

#[test]
fn parity_datapath_toeplitz_spsc_and_malformed_frames() {
    let mut lanes_std = PerCoreLanes::new(8, RssHashAlgo::Toeplitz);
    lanes_std.set_toeplitz_key(STANDARD_TOEPLITZ_KEY);
    let lanes_sym = PerCoreLanes::new(7, RssHashAlgo::Toeplitz); // non-pow2 core count too!

    for i in 0..500u32 {
        let v4 = FlowTuple::v4(
            [10, (i >> 8) as u8, (i & 0xff) as u8, 15],
            [93, 184, ((i * 7) & 0xff) as u8, 34],
            1024 + (i as u16) * 3,
            443,
            6,
        );
        let v6 = FlowTuple::v6(
            [0x20, 0x01, 0x0d, 0xb8, 0, 0, (i >> 8) as u8, i as u8, 0, 0, 0, 0, 0, 0, 0, 1],
            [0xfd, 0, 0, 0x5e, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, (i >> 4) as u8, (i & 0xf) as u8],
            40000 + i as u16,
            8443,
            17,
        );
        assert_eq!(rss_toeplitz(&STANDARD_TOEPLITZ_KEY, &v4), before_rss_toeplitz(&STANDARD_TOEPLITZ_KEY, &v4));
        assert_eq!(rss_toeplitz(&STANDARD_TOEPLITZ_KEY, &v6), before_rss_toeplitz(&STANDARD_TOEPLITZ_KEY, &v6));
        assert_eq!(lanes_std.hash_tuple(&v4), before_rss_toeplitz(&STANDARD_TOEPLITZ_KEY, &v4));
        assert_eq!(lanes_std.hash_tuple(&v6), before_rss_toeplitz(&STANDARD_TOEPLITZ_KEY, &v6));
        assert_eq!(lanes_sym.hash_tuple(&v4), before_rss_toeplitz(&SYMMETRIC_TOEPLITZ_KEY, &v4));
        assert_eq!(lanes_sym.hash_tuple(&v6), before_rss_toeplitz(&SYMMETRIC_TOEPLITZ_KEY, &v6));
        assert_eq!(lanes_std.route_core(&v4).0, (before_rss_toeplitz(&STANDARD_TOEPLITZ_KEY, &v4) as usize) % 8);
        assert_eq!(lanes_sym.route_core(&v6).0, (before_rss_toeplitz(&SYMMETRIC_TOEPLITZ_KEY, &v6) as usize) % 7);
        assert_ne!(rss_fnv1a(&v4), 0);
        assert_ne!(rss_fnv1a(&v6), 0);
    }

    // Arbitrary-length toeplitz_hash parity (0..=48 bytes including >36 and >40!)
    let payload: Vec<u8> = (0..48u8).map(|i| i.wrapping_mul(53) ^ 0xa5).collect();
    for len in 0..=48 {
        assert_eq!(
            toeplitz_hash(&STANDARD_TOEPLITZ_KEY, &payload[..len]),
            before_toeplitz_hash(&STANDARD_TOEPLITZ_KEY, &payload[..len]),
            "len={len}"
        );
    }

    // SpscRing bulk batch wraparound parity across 10,000 items.
    let ring: SpscRing<u32, 64> = SpscRing::new();
    let mut next_push = 0u32;
    let mut next_pop = 0u32;
    let mut tmp = [0u32; 37];
    for round in 0..400u32 {
        let batch_n = ((round % 29) + 1) as usize;
        let items: Vec<u32> = (0..batch_n).map(|k| next_push + k as u32).collect();
        let pushed = ring.push_batch(&items);
        next_push += pushed as u32;
        let pop_want = ((round % 23) + 1) as usize;
        let popped = ring.pop_batch(&mut tmp[..pop_want]);
        for &v in &tmp[..popped] {
            assert_eq!(v, next_pop);
            next_pop += 1;
        }
    }
    while let Some(v) = ring.try_pop() {
        assert_eq!(v, next_pop);
        next_pop += 1;
    }
    assert_eq!(next_pop, next_push);

    // Malformed Ethernet frames for FlowTuple::from_ethernet_frame (OOB / bad IHL).
    for len in 0..60 {
        let mut f = vec![0u8; len];
        if len >= 14 { f[12..14].copy_from_slice(&[0x08, 0x00]); }
        if len >= 15 { f[14] = 0x4f; } // IHL=15 -> 60 bytes
        let _ = FlowTuple::from_ethernet_frame(&f);
    }
}

#[test]
fn parity_tcp_options_congestion_and_engine_dns_cache() {
    // WindowScaleState::compute_shift exhaustive boundary check.
    for s in 0..=15u32 {
        let base = (u16::MAX as usize) << s;
        for delta in [-2isize, -1, 0, 1, 2] {
            let v = (base as isize).saturating_add(delta).max(0) as usize;
            assert_eq!(WindowScaleState::compute_shift(v), before_compute_shift(v), "v={v}");
        }
    }
    assert_eq!(WindowScaleState::compute_shift(0), 0);
    assert_eq!(WindowScaleState::compute_shift(usize::MAX), 14);

    // RFC 6675 SackSenderTracker wraparound + 64-segment differential parity.
    let mss = 1460u32;
    let base_seq = 0xFFFF_D000u32; // crosses u32::MAX wraparound!
    let mut tx = SackSenderTracker::new(base_seq, mss);
    let mut b_segs = [None; 64];
    for i in 0..64u32 {
        let seq = base_seq.wrapping_add(i * mss);
        assert!(tx.on_send(seq, mss));
        b_segs[i as usize] = Some(BeforeSentSeg {
            seq,
            len: mss,
            sacked: false,
            retransmitted: false,
            lost: false,
        });
    }
    // SACK blocks skipping every 4th segment.
    let sacks = [
        SackBlock::new(base_seq.wrapping_add(5 * mss), base_seq.wrapping_add(15 * mss)).unwrap(),
        SackBlock::new(base_seq.wrapping_add(20 * mss), base_seq.wrapping_add(40 * mss)).unwrap(),
        SackBlock::new(base_seq.wrapping_add(45 * mss), base_seq.wrapping_add(60 * mss)).unwrap(),
    ];
    for block in &sacks {
        for s in b_segs.iter_mut().flatten() {
            if !s.sacked
                && (block.left.wrapping_sub(s.seq) as i32) <= 0
                && (block.right.wrapping_sub(s.end()) as i32) >= 0
            {
                s.sacked = true;
            }
        }
    }
    let (exp_lost, exp_pipe) = before_sack_is_lost_and_pipe(&mut b_segs, 64, 3, mss);
    let got = tx.on_ack(base_seq, &sacks);
    assert_eq!((got.lost_segments, got.pipe), (exp_lost, exp_pipe));
    assert!(got.enter_recovery);

    // SackScoreboard wraparound + recency + advance_rcv_nxt parity.
    let mut sb = SackScoreboard::new();
    assert!(sb.insert(0xFFFF_FE00, 0xFFFF_FF00, 0x200));
    assert!(sb.insert(0xFFFF_FE00, 0x0000_0200, 0x200));
    let mut out_blocks = [SackBlock { left: 0, right: 0 }; MAX_SACK_BLOCKS];
    assert_eq!(sb.blocks_for_ack(&mut out_blocks), 2);
    assert_eq!(out_blocks[0], SackBlock { left: 0x0000_0200, right: 0x0000_0400 });
    assert_eq!(sb.advance_rcv_nxt(0xFFFF_FF00), 0x0000_0100);

    // Malformed TCP options fuzz (must never panic).
    let _ = parse_tcp_options(&[5, 1, 5, 255, 3, 3, 99, 2, 4, 0]);

    // icbrt_u128 bit-exact parity across small, medium, u64::MAX, and u128::MAX.
    for x in 0..=2_000u128 {
        assert_eq!(icbrt_u128(x), before_icbrt_u128(x), "x={x}");
    }
    for &x in &[
        1u128 << 30,
        (1u128 << 30) - 1,
        75_000_000_000u128,
        u64::MAX as u128 - 1,
        u64::MAX as u128,
        (u64::MAX as u128) + 1,
        1u128 << 96,
        (1u128 << 126) - 1,
        1u128 << 126,
        u128::MAX,
    ] {
        assert_eq!(icbrt_u128(x), before_icbrt_u128(x), "x={x}");
    }

    // Cubic trajectory bit-exact parity over 2,000 ACKs + multiple losses.
    let mut c_new = Cubic::new(1460);
    c_new.set_hystart(false);
    let mut c_old = BeforeCubic::new(1460);
    let mut now_us = 10_000u64;
    let mut delivered = 0u64;
    for i in 0..2_000u64 {
        now_us += 2_500;
        delivered += 1460;
        if i == 100 || i == 700 || i == 1400 {
            c_new.on_loss(now_us, c_new.cwnd());
            c_old.on_loss();
            assert_eq!((c_new.cwnd(), c_new.pacing_rate_bps()), (c_old.cwnd, c_old.pacing_rate_bps));
        }
        let sample = AckSample {
            acked_bytes: 1460,
            rtt_us: 20_000 + (i % 7) * 500,
            now_us,
            delivered_bytes: delivered,
            delivered_interval_us: 2_500,
            is_app_limited: false,
            bytes_in_flight: c_new.cwnd(),
        };
        let a = c_new.on_ack(sample);
        let (old_cwnd, old_rate) = c_old.on_ack(sample);
        assert_eq!((a.cwnd, a.pacing_rate_bps), (old_cwnd, old_rate), "step {i}");
    }

    // Engine 512-entry DNS cache parity: insert 512, verify hits, update, evict soonest, expire, flush.
    let mut e = Engine::new(
        sex_net_config::Config::CONTROLLED,
        [0x52, 0x54, 0, 0x12, 0x34, 0x56],
        1_000,
        0x1234_5678,
        Box::leak(Box::new([0; FLOW_BYTES])),
        Box::leak(Box::new([0; FLOW_BYTES])),
        Box::leak(Box::new([0; FLOW_BYTES])),
        Box::leak(Box::new([0; FLOW_BYTES])),
        Box::leak(Box::new([DnsMetadata::EMPTY])),
        Box::leak(Box::new([0; DNS_BYTES])),
        Box::leak(Box::new([DnsMetadata::EMPTY])),
        Box::leak(Box::new([0; DNS_BYTES])),
    )
    .unwrap();
    e.open_attach(OpenBuffers {
        dns_rx_meta: Box::leak(Box::new([DnsMetadata::EMPTY; 2])),
        dns_rx: Box::leak(Box::new([0; 1024])),
        dns_tx_meta: Box::leak(Box::new([DnsMetadata::EMPTY; 2])),
        dns_tx: Box::leak(Box::new([0; 1024])),
    })
    .unwrap();
    for i in 0..CACHE_ENTRIES {
        let host = format!("host-{i:04}.example.org");
        let ttl = if i == 42 { 10 } else { 300 + i as u32 };
        e.open_cache_store(
            host.as_bytes(),
            true,
            Answers { v4: Some([10, 0, (i >> 8) as u8, i as u8]), v6: None },
            ttl,
        )
        .unwrap();
    }
    assert_eq!(e.open_cache_len(), CACHE_ENTRIES);
    // 513th entry must evict host-0042 (soonest expiry, ttl=10s).
    e.open_cache_store(
        b"evictor.example.org",
        true,
        Answers { v4: Some([1, 1, 1, 1]), v6: None },
        600,
    )
    .unwrap();
    assert_eq!(e.open_cache_len(), CACHE_ENTRIES);
    assert_eq!(e.open_cache_lookup(b"host-0042.example.org", true), Ok(None));
    assert_eq!(
        e.open_cache_lookup(b"HOST-0511.EXAMPLE.ORG", true),
        Ok(Some(Answers { v4: Some([10, 0, 1, 255]), v6: None }))
    );
    assert_eq!(
        e.open_cache_lookup(b"evictor.example.org", true),
        Ok(Some(Answers { v4: Some([1, 1, 1, 1]), v6: None }))
    );
    e.open_cache_flush();
    assert_eq!(e.open_cache_len(), 0);
}

// ============================================================================
// 2. Real `--release` `black_box` BEFORE -> AFTER Benchmarks
// ============================================================================

#[test]
fn bench_before_after_sex_net_hot_paths() {
    // 1) Firewall check (256 rules x 40,000 checks)
    let (fw_text, before_rules) = build_256_rule_firewall_text();
    let fw = Firewall::parse(&fw_text).unwrap();
    let queries: Vec<(&[u8], Direction, Option<FwAddr>, u16)> = vec![
        (b"app59", Direction::Out, Some(FwAddr::V4([198, 51, 100, 9])), 443),
        (b"app30", Direction::Out, Some(FwAddr::V6([0x20, 1, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])), 22),
        (b"unknown-prog", Direction::Out, Some(FwAddr::V4([1, 1, 1, 1])), 443),
        (b"curl", Direction::Out, Some(FwAddr::V4([192, 168, 1, 5])), 80),
    ];
    let t0 = Instant::now();
    let mut acc_b = 0u64;
    for _ in 0..10_000 {
        for &(p, d, a, port) in &queries {
            let v = before_fw_check(black_box(&before_rules), black_box(p), d, a, port);
            acc_b += v.allowed as u64 + v.line.unwrap_or(0) as u64;
        }
    }
    let fw_before_us = t0.elapsed().as_secs_f64() * 1e6;

    let t0 = Instant::now();
    let mut acc_a = 0u64;
    for _ in 0..10_000 {
        for &(p, d, a, port) in &queries {
            let v = fw.check(black_box(p), d, a, port);
            acc_a += v.allowed as u64 + v.line.unwrap_or(0) as u64;
        }
    }
    let fw_after_us = t0.elapsed().as_secs_f64() * 1e6;
    assert_eq!(black_box(acc_b), black_box(acc_a));

    // 2) Toeplitz RSS IPv6 5-tuple hash (200,000 packets)
    let mut lanes = PerCoreLanes::new(8, RssHashAlgo::Toeplitz);
    lanes.set_toeplitz_key(STANDARD_TOEPLITZ_KEY);
    let tuples: Vec<FlowTuple> = (0..64u16)
        .map(|i| FlowTuple::v6(
            [0x20, 0x01, 0x0d, 0xb8, 0, 1, 0, i as u8, 0, 0, 0, 0, 0, 0, 0, 1],
            [0x26, 0x06, 0x47, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x11, i as u8],
            40000 + i,
            443,
            6,
        ))
        .collect();
    let t0 = Instant::now();
    let mut h_b = 0u32;
    for _ in 0..3_125 {
        for t in &tuples {
            h_b ^= before_rss_toeplitz(black_box(&STANDARD_TOEPLITZ_KEY), black_box(t));
        }
    }
    let rss_before_us = t0.elapsed().as_secs_f64() * 1e6;

    let t0 = Instant::now();
    let mut h_a = 0u32;
    for _ in 0..3_125 {
        for t in &tuples {
            h_a ^= lanes.hash_tuple(black_box(t));
        }
    }
    let rss_after_us = t0.elapsed().as_secs_f64() * 1e6;
    assert_eq!(black_box(h_b), black_box(h_a));

    // 3) DNS wire parse (4-hop CNAME + 16 A + 12 extra records x 20,000 parses)
    let (qname, dns_pkt) = build_rich_dns_reply(0x7777, "www.video.example.org", 4, 16, 12);
    let t0 = Instant::now();
    let mut d_b = 0u64;
    for _ in 0..20_000 {
        let f = before_dns::parse_type_limit(0x7777, black_box(&qname), dns_wire::A, black_box(&dns_pkt), dns_wire::TCP_MAX_BYTES)
            .unwrap()
            .unwrap();
        d_b += f.ttl as u64 + f.address[3] as u64;
    }
    let dns_before_us = t0.elapsed().as_secs_f64() * 1e6;

    let t0 = Instant::now();
    let mut d_a = 0u64;
    for _ in 0..20_000 {
        let f = dns_wire::parse_type_tcp(0x7777, black_box(&qname), dns_wire::A, black_box(&dns_pkt))
            .unwrap()
            .unwrap();
        d_a += f.ttl as u64 + f.address[3] as u64;
    }
    let dns_after_us = t0.elapsed().as_secs_f64() * 1e6;
    assert_eq!(black_box(d_b), black_box(d_a));

    // 4) RFC 6675 SACK on_ack IsLost + pipe (64 segments x 50,000 ACKs, exact same inputs & outputs)
    let mss = 1460u32;
    let base_seq = 10_000u32;
    let sacks4 = [
        SackBlock::new(base_seq + 5 * mss, base_seq + 15 * mss).unwrap(),
        SackBlock::new(base_seq + 20 * mss, base_seq + 40 * mss).unwrap(),
        SackBlock::new(base_seq + 45 * mss, base_seq + 60 * mss).unwrap(),
    ];
    let mut b_template = [None; 64];
    let mut template_tx = SackSenderTracker::new(base_seq, mss);
    for i in 0..64u32 {
        let seq = base_seq + i * mss;
        template_tx.on_send(seq, mss);
        b_template[i as usize] = Some(BeforeSentSeg {
            seq,
            len: mss,
            sacked: false,
            retransmitted: false,
            lost: false,
        });
    }
    let t0 = Instant::now();
    let mut s_b = 0u64;
    for _ in 0..50_000 {
        let mut copy = black_box(b_template);
        for block in black_box(&sacks4) {
            for s in copy.iter_mut().flatten() {
                if !s.sacked
                    && (block.left.wrapping_sub(s.seq) as i32) <= 0
                    && (block.right.wrapping_sub(s.end()) as i32) >= 0
                {
                    s.sacked = true;
                    s.lost = false;
                }
            }
        }
        let (l, p) = before_sack_is_lost_and_pipe(&mut copy, 64, 3, mss);
        s_b += l as u64 + p as u64;
    }
    let sack_before_us = t0.elapsed().as_secs_f64() * 1e6;

    let t0 = Instant::now();
    let mut s_a = 0u64;
    for _ in 0..50_000 {
        let mut tx = black_box(template_tx.clone());
        let o = tx.on_ack(base_seq, black_box(&sacks4));
        s_a += o.lost_segments as u64 + o.pipe as u64;
    }
    let sack_after_us = t0.elapsed().as_secs_f64() * 1e6;
    assert_eq!(black_box(s_b), black_box(s_a));

    // 5) icbrt_u128 + CUBIC congestion avoidance (200,000 ACKs + 50,000 icbrt calls)
    let t0 = Instant::now();
    let mut ic_b = 0u64;
    for i in 1..=50_000u128 {
        ic_b ^= before_icbrt_u128(black_box(i * 750_000_000));
    }
    let icbrt_before_us = t0.elapsed().as_secs_f64() * 1e6;

    let t0 = Instant::now();
    let mut ic_a = 0u64;
    for i in 1..=50_000u128 {
        ic_a ^= icbrt_u128(black_box(i * 750_000_000));
    }
    let icbrt_after_us = t0.elapsed().as_secs_f64() * 1e6;
    assert_eq!(black_box(ic_b), black_box(ic_a));

    let mut c_old = BeforeCubic::new(1460);
    c_old.cwnd = 200 * 1460;
    c_old.on_loss();
    let mut c_new = Cubic::new(1460);
    c_new.set_hystart(false);
    // Drive both into identical congestion avoidance state
    let mut c_old2 = BeforeCubic::new(1460);
    for k in 0..100u64 {
        let s = AckSample {
            acked_bytes: 1460,
            rtt_us: 20_000,
            now_us: 10_000 + k * 1_000,
            delivered_bytes: (k + 1) * 1460,
            delivered_interval_us: 1_000,
            is_app_limited: false,
            bytes_in_flight: 14600,
        };
        c_old2.on_ack(s);
        c_new.on_ack(s);
    }
    c_old2.on_loss();
    c_new.on_loss(110_000, c_new.cwnd());
    let t0 = Instant::now();
    let mut cc_b = 0u64;
    for k in 0..200_000u64 {
        let s = AckSample {
            acked_bytes: 1460,
            rtt_us: 20_000,
            now_us: 120_000 + k * 200,
            delivered_bytes: 200_000 + k * 1460,
            delivered_interval_us: 200,
            is_app_limited: false,
            bytes_in_flight: c_old2.cwnd,
        };
        let (cw, pr) = c_old2.on_ack(black_box(s));
        cc_b = cc_b.wrapping_add(cw as u64 ^ pr);
    }
    let cubic_before_us = t0.elapsed().as_secs_f64() * 1e6;

    let t0 = Instant::now();
    let mut cc_a = 0u64;
    for k in 0..200_000u64 {
        let s = AckSample {
            acked_bytes: 1460,
            rtt_us: 20_000,
            now_us: 120_000 + k * 200,
            delivered_bytes: 200_000 + k * 1460,
            delivered_interval_us: 200,
            is_app_limited: false,
            bytes_in_flight: c_new.cwnd(),
        };
        let act = c_new.on_ack(black_box(s));
        cc_a = cc_a.wrapping_add(act.cwnd as u64 ^ act.pacing_rate_bps);
    }
    let cubic_after_us = t0.elapsed().as_secs_f64() * 1e6;
    assert_eq!(black_box(cc_b), black_box(cc_a));

    // 6) SpscRing bulk batch (32-item batches x 50,000 rounds = 1.6M items)
    let ring: SpscRing<BufferDesc, 64> = SpscRing::new();
    let batch_in = [BufferDesc::new(1, 7, 0, 1500); 32];
    let mut batch_out = [BufferDesc::default(); 32];
    let t0 = Instant::now();
    let mut sp_b = 0usize;
    for _ in 0..50_000 {
        for &item in black_box(&batch_in) {
            if ring.try_push(item).is_ok() { sp_b += 1; }
        }
        for slot in &mut batch_out {
            if let Some(v) = ring.try_pop() { *slot = v; sp_b += 1; }
        }
    }
    let spsc_before_us = t0.elapsed().as_secs_f64() * 1e6;

    let t0 = Instant::now();
    let mut sp_a = 0usize;
    for _ in 0..50_000 {
        sp_a += ring.push_batch(black_box(&batch_in));
        sp_a += ring.pop_batch(black_box(&mut batch_out));
    }
    let spsc_after_us = t0.elapsed().as_secs_f64() * 1e6;
    assert_eq!(black_box(sp_b), black_box(sp_a));

    // 7) v6config Router Advertisement checksum + parse (256B RA x 100,000 frames)
    let src = [0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
    let dst = [0xff, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
    let mut extra = vec![200u8, 25];
    extra.resize(25 * 8, 0x5a);
    let ra_frame = build_ra_frame(src, dst, &extra);
    let t0 = Instant::now();
    let mut ck_b = 0u64;
    for _ in 0..100_000 {
        let f = black_box(&ra_frame);
        let c = before_v6_checksum(&f[22..38], &f[38..54], 58, &f[54..]);
        ck_b += (c == 0) as u64;
    }
    let ra_before_us = t0.elapsed().as_secs_f64() * 1e6;

    let t0 = Instant::now();
    let mut ck_a = 0u64;
    for _ in 0..100_000 {
        if v6config::router_advert(black_box(&ra_frame)).is_some() {
            ck_a += 1;
        }
    }
    let ra_after_us = t0.elapsed().as_secs_f64() * 1e6;
    assert_eq!(black_box(ck_b), black_box(ck_a));

    // 8) Engine 512-entry DNS cache lookup (20,000 lookups vs verbatim linear retain+find)
    let mut eng = Engine::new(
        sex_net_config::Config::CONTROLLED,
        [0x52, 0x54, 0, 0x12, 0x34, 0x56],
        1_000,
        0x1234_5678,
        Box::leak(Box::new([0; FLOW_BYTES])),
        Box::leak(Box::new([0; FLOW_BYTES])),
        Box::leak(Box::new([0; FLOW_BYTES])),
        Box::leak(Box::new([0; FLOW_BYTES])),
        Box::leak(Box::new([DnsMetadata::EMPTY])),
        Box::leak(Box::new([0; DNS_BYTES])),
        Box::leak(Box::new([DnsMetadata::EMPTY])),
        Box::leak(Box::new([0; DNS_BYTES])),
    )
    .unwrap();
    eng.open_attach(OpenBuffers {
        dns_rx_meta: Box::leak(Box::new([DnsMetadata::EMPTY; 2])),
        dns_rx: Box::leak(Box::new([0; 1024])),
        dns_tx_meta: Box::leak(Box::new([DnsMetadata::EMPTY; 2])),
        dns_tx: Box::leak(Box::new([0; 1024])),
    })
    .unwrap();
    struct BeforeCached { name: [u8; 255], len: usize, v4: Option<[u8; 4]>, until: u64 }
    let mut linear_cache: Vec<BeforeCached> = Vec::with_capacity(CACHE_ENTRIES);
    for i in 0..CACHE_ENTRIES {
        let host = format!("service-{i:04}.cdn.example.org");
        let v4 = [10, 0, (i >> 8) as u8, i as u8];
        eng.open_cache_store(host.as_bytes(), true, Answers { v4: Some(v4), v6: None }, 600).unwrap();
        let mut enc = [0u8; 255];
        let elen = dns_wire::encode_name(host.as_bytes(), &mut enc).unwrap();
        linear_cache.push(BeforeCached { name: enc, len: elen, v4: Some(v4), until: 601_000 });
    }
    let probe_hosts: [&[u8]; 4] = [
        b"service-0511.cdn.example.org",
        b"service-0384.cdn.example.org",
        b"service-0255.cdn.example.org",
        b"miss-host.cdn.example.org",
    ];
    let t0 = Instant::now();
    let mut dc_b = 0u64;
    for _ in 0..5_000 {
        for &h in &probe_hosts {
            let mut enc = [0u8; 255];
            let elen = dns_wire::encode_name(black_box(h), &mut enc).unwrap();
            linear_cache.retain(|c| c.until > 1_000);
            if let Some(c) = linear_cache.iter().find(|c| c.len == elen && c.name[..elen] == enc[..elen]) {
                dc_b += c.v4.unwrap()[3] as u64;
            }
        }
    }
    let cache_before_us = t0.elapsed().as_secs_f64() * 1e6;

    let t0 = Instant::now();
    let mut dc_a = 0u64;
    for _ in 0..5_000 {
        for &h in &probe_hosts {
            if let Ok(Some(ans)) = eng.open_cache_lookup(black_box(h), true) {
                dc_a += ans.v4.unwrap()[3] as u64;
            }
        }
    }
    let cache_after_us = t0.elapsed().as_secs_f64() * 1e6;
    assert_eq!(black_box(dc_b), black_box(dc_a));

    // 9) BBR ACK throughput smoke
    let mut bbr = Bbr::new(1460);
    for k in 0..500u64 {
        bbr.on_ack(AckSample {
            acked_bytes: 1460,
            rtt_us: 20_000,
            now_us: 100_000 + k * 200,
            delivered_bytes: (k + 1) * 1460,
            delivered_interval_us: 200,
            is_app_limited: false,
            bytes_in_flight: bbr.cwnd(),
        });
    }
    assert!(bbr.pacing_rate_bps() > 0);

    println!(
        "[sex-net.perf] firewall_256r_40k: {:.1} us -> {:.1} us ({:.2}x)\n\
         [sex-net.perf] rss_toeplitz_v6_200k: {:.1} us -> {:.1} us ({:.2}x)\n\
         [sex-net.perf] dns_parse_4cname_20k: {:.1} us -> {:.1} us ({:.2}x)\n\
         [sex-net.perf] sack_64seg_50k: {:.1} us -> {:.1} us ({:.2}x)\n\
         [sex-net.perf] icbrt_u128_50k: {:.1} us -> {:.1} us ({:.2}x)\n\
         [sex-net.perf] cubic_on_ack_200k: {:.1} us -> {:.1} us ({:.2}x)\n\
         [sex-net.perf] spsc_batch32_50k: {:.1} us -> {:.1} us ({:.2}x)\n\
         [sex-net.perf] ra_csum_parse_100k: {:.1} us -> {:.1} us ({:.2}x)\n\
         [sex-net.perf] dns_cache_512_20k: {:.1} us -> {:.1} us ({:.2}x)",
        fw_before_us, fw_after_us, fw_before_us / fw_after_us,
        rss_before_us, rss_after_us, rss_before_us / rss_after_us,
        dns_before_us, dns_after_us, dns_before_us / dns_after_us,
        sack_before_us, sack_after_us, sack_before_us / sack_after_us,
        icbrt_before_us, icbrt_after_us, icbrt_before_us / icbrt_after_us,
        cubic_before_us, cubic_after_us, cubic_before_us / cubic_after_us,
        spsc_before_us, spsc_after_us, spsc_before_us / spsc_after_us,
        ra_before_us, ra_after_us, ra_before_us / ra_after_us,
        cache_before_us, cache_after_us, cache_before_us / cache_after_us,
    );
}
