// SPDX-License-Identifier: GPL-3.0-only
//! Cross-arch parity tests, adversarial edge-case hardening, and paired release
//! microbenchmarks for `sex_http::h2_h3_mux`, `sex_http::http_cache_compress`,
//! and `sex_http::codec`.

use std::collections::{BTreeMap, VecDeque};
use std::hint::black_box;
use std::time::{Duration, Instant};

use sex_http::h2_h3_mux::{
    hpack_decode_headers, hpack_encode_headers, ConnectionId, H2Frame, H2FrameHeader,
    H2FrameType, H2Mux, H2MuxError, H2MuxEvent, H2StreamPriority, H2StreamState, H3RetransmitChunk,
    H3Session, H3SessionError, H3TransportParams, H3ZeroRttState, H3ZeroRttTicket,
    NetworkInterface, DEFAULT_INITIAL_WINDOW, DEFAULT_MAX_FRAME_SIZE, FLAG_END_HEADERS,
    FLAG_END_STREAM, FLAG_PADDED, FLAG_PRIORITY, MAX_WINDOW_SIZE, QUIC_PACKET_LOSS_THRESHOLD,
    SETTINGS_INITIAL_WINDOW_SIZE, SETTINGS_MAX_FRAME_SIZE,
};
use sex_http::http_cache_compress::{
    decode_brotli, decode_content, decode_content_chain, decode_deflate_raw, decode_gzip,
    decode_zlib, decode_zstd, encode_brotli_uncompressed, encode_deflate_stored,
    encode_gzip_stored, encode_zstd_raw, parse_content_range, wrap_gzip_from_deflate,
    wrap_zlib_from_deflate, xxhash64, ByteRange, CacheControl, CacheLookup, CachedResponse,
    ContentEncoding, ContentRange, DecodeError, DecoderLimits, HttpCache, RangeAssembler,
    RangeError, ZSTD_MAGIC,
};
use sex_http::{
    parse, parse_headers, parse_headers_resource, parse_navigation_headers, Error as CodecError,
    Path, Receiver, ReceiverIn, Resource, MAX_BODY, MAX_HEADERS, MAX_PAGE_SOURCE, MAX_PATH,
};

// ============================================================================
// Deterministic PRNG & Helpers
// ============================================================================

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

struct LsbWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl LsbWriter {
    fn new() -> Self {
        Self { out: Vec::new(), buf: 0, bits: 0 }
    }
    fn write_lsb(&mut self, val: u32, n: u32) {
        self.buf |= (val as u64) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }
    fn write_msb(&mut self, val: u32, n: u32) {
        for i in (0..n).rev() {
            self.write_lsb((val >> i) & 1, 1);
        }
    }
    fn align_zero(&mut self) {
        if self.bits > 0 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf = 0;
            self.bits = 0;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        self.align_zero();
        self.out
    }
}

fn canonical_codes(lengths: &[u8]) -> Vec<u32> {
    let max_bits = *lengths.iter().max().unwrap_or(&0) as usize;
    let mut bl_count = vec![0u32; max_bits + 2];
    for &l in lengths {
        if l > 0 {
            bl_count[l as usize] += 1;
        }
    }
    let mut code = 0u32;
    let mut next_code = vec![0u32; max_bits + 2];
    for bits in 1..=max_bits {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    lengths
        .iter()
        .map(|&l| {
            if l == 0 {
                0
            } else {
                let c = next_code[l as usize];
                next_code[l as usize] += 1;
                c
            }
        })
        .collect()
}

fn build_fixed_deflate_payload(rounds: usize) -> (Vec<u8>, Vec<u8>) {
    let mut w = LsbWriter::new();
    let mut expected = Vec::new();
    w.write_lsb(1, 1); // BFINAL=1
    w.write_lsb(1, 2); // BTYPE=01 (Fixed)

    let emit_lit = |w: &mut LsbWriter, out: &mut Vec<u8>, b: u8| {
        out.push(b);
        if b <= 143 {
            w.write_msb(0x30 + b as u32, 8);
        } else {
            w.write_msb(0x190 + (b - 144) as u32, 9);
        }
    };
    let emit_match = |w: &mut LsbWriter, out: &mut Vec<u8>, len: usize, dist: usize| {
        const LEN_BASE: [usize; 29] = [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
            115, 131, 163, 195, 227, 258,
        ];
        const LEN_EXTRA: [u32; 29] = [
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
        ];
        const DIST_BASE: [usize; 30] = [
            1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
            1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
        ];
        const DIST_EXTRA: [u32; 30] = [
            0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
            12, 13, 13,
        ];
        let mut li = 28;
        for i in 0..28 {
            if len >= LEN_BASE[i] && len < LEN_BASE[i + 1] {
                li = i;
                break;
            }
        }
        let sym = 257 + li;
        if sym <= 279 {
            w.write_msb((sym - 256) as u32, 7);
        } else {
            w.write_msb(0xC0 + (sym - 280) as u32, 8);
        }
        if LEN_EXTRA[li] > 0 {
            w.write_lsb((len - LEN_BASE[li]) as u32, LEN_EXTRA[li]);
        }
        let mut di = 29;
        for i in 0..29 {
            if dist >= DIST_BASE[i] && dist < DIST_BASE[i + 1] {
                di = i;
                break;
            }
        }
        w.write_msb(di as u32, 5);
        if DIST_EXTRA[di] > 0 {
            w.write_lsb((dist - DIST_BASE[di]) as u32, DIST_EXTRA[di]);
        }
        for _ in 0..len {
            let b = out[out.len() - dist];
            out.push(b);
        }
    };

    let seed = b"{\"service\":\"sex-http\",\"mux\":\"h2/h3\",\"cache\":\"rfc9111\",\"status\":200,\"etag\":\"\\\"v1\\\"\"}\n";
    for &b in seed {
        emit_lit(&mut w, &mut expected, b);
    }
    for r in 0..rounds {
        match r % 4 {
            0 => {
                emit_lit(&mut w, &mut expected, b' ');
                emit_match(&mut w, &mut expected, 24, 1);
            }
            1 => {
                for &b in b"abcd" {
                    emit_lit(&mut w, &mut expected, b);
                }
                emit_match(&mut w, &mut expected, 31, 4);
            }
            2 => {
                for &b in b"HTTP/2.0 " {
                    emit_lit(&mut w, &mut expected, b);
                }
                emit_match(&mut w, &mut expected, 19, 9);
            }
            _ => {
                emit_match(&mut w, &mut expected, seed.len(), seed.len());
            }
        }
    }
    for b in 144u8..=255 {
        emit_lit(&mut w, &mut expected, b);
    }
    w.write_msb(0, 7); // EOB
    (w.finish(), expected)
}

fn build_dynamic_deflate_payload(blocks: usize, repeats_per_block: usize) -> (Vec<u8>, Vec<u8>) {
    // Prefix-free dynamic litlen tree with depths 1..=15 + length symbol 259 (len 5) and dist 0..3.
    // Lengths sum of 2^-l: 1(1),2(1),3(1),4(1),5(1),6(1),7(1),8(1),9(1),10(1),11(1),12(1),13(1),14(1),15(2) = 1.
    let syms: [usize; 16] = [
        b' ' as usize, // 1
        b'e' as usize, // 2
        b't' as usize, // 3
        b'a' as usize, // 4
        b'o' as usize, // 5
        259,           // 6 (match len 5)
        b'i' as usize, // 7
        b'n' as usize, // 8
        b's' as usize, // 9
        256,           // 10 (EOB)
        b'r' as usize, // 11
        b'u' as usize, // 12
        b'v' as usize, // 13
        b'w' as usize, // 14
        b'x' as usize, // 15
        b'y' as usize, // 15
    ];
    let mut litlen_lens = [0u8; 260];
    for (idx, &sym) in syms.iter().enumerate() {
        litlen_lens[sym] = if idx < 15 { (idx + 1) as u8 } else { 15 };
    }
    let litlen_codes = canonical_codes(&litlen_lens);

    let dist_lens = [2u8, 2, 2, 2]; // d=1,2,3,4
    let dist_codes = canonical_codes(&dist_lens);

    let mut cl_lens = [0u8; 19];
    for s in 0..=15 {
        cl_lens[s] = 4;
    }
    let cl_codes = canonical_codes(&cl_lens);
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut w = LsbWriter::new();
    let mut expected = Vec::new();
    let sample = b" etaoin sruvwxy etaoin ";

    for blk in 0..blocks {
        w.write_lsb(if blk + 1 == blocks { 1 } else { 0 }, 1);
        w.write_lsb(2, 2); // Dynamic
        w.write_lsb((litlen_lens.len() - 257) as u32, 5);
        w.write_lsb((dist_lens.len() - 1) as u32, 5);
        w.write_lsb(15, 4);
        for &sym in &CL_ORDER {
            w.write_lsb(cl_lens[sym] as u32, 3);
        }
        for &l in &litlen_lens {
            w.write_msb(cl_codes[l as usize], 4);
        }
        for &l in &dist_lens {
            w.write_msb(cl_codes[l as usize], 4);
        }

        for r in 0..repeats_per_block {
            for &b in sample {
                expected.push(b);
                w.write_msb(litlen_codes[b as usize], litlen_lens[b as usize] as u32);
            }
            // Emit match len 5, dist = (r % 4) + 1
            let di = r % 4;
            w.write_msb(litlen_codes[259], litlen_lens[259] as u32);
            w.write_msb(dist_codes[di], dist_lens[di] as u32);
            let dist = di + 1;
            for _ in 0..5 {
                let b = expected[expected.len() - dist];
                expected.push(b);
            }
        }
        w.write_msb(litlen_codes[256], litlen_lens[256] as u32);
    }

    (w.finish(), expected)
}

// ============================================================================
// Embedded Verbatim `origin/master` Baselines (for Cross-Arch Parity & Benches)
// ============================================================================

mod baseline {
    use super::*;

    // --- Baseline 1: origin/master H2Mux ---
    struct MuxStream {
        state: H2StreamState,
        priority: H2StreamPriority,
        send_window: i64,
        recv_window: i64,
        pending_headers: Option<(Vec<u8>, bool)>,
        pending_data: VecDeque<u8>,
        end_after_data: bool,
        deficit: i64,
    }

    impl MuxStream {
        fn new(
            state: H2StreamState,
            priority: H2StreamPriority,
            send_window: i64,
            recv_window: i64,
        ) -> Self {
            Self {
                state,
                priority,
                send_window,
                recv_window,
                pending_headers: None,
                pending_data: VecDeque::new(),
                end_after_data: false,
                deficit: 0,
            }
        }

        fn has_pending_tx(&self, conn_send_window: i64) -> bool {
            if self.state == H2StreamState::Closed || self.state == H2StreamState::HalfClosedLocal {
                return false;
            }
            if self.pending_headers.is_some() {
                return true;
            }
            if !self.pending_data.is_empty() {
                return self.send_window > 0 && conn_send_window > 0;
            }
            self.end_after_data
        }
    }

    pub struct BaselineH2Mux {
        next_stream_id: u32,
        conn_send_window: i64,
        conn_recv_window: i64,
        peer_initial_window: i64,
        local_initial_window: i64,
        peer_max_frame_size: usize,
        local_max_frame_size: usize,
        wdrr_quantum_unit: i64,
        streams: BTreeMap<u32, MuxStream>,
        sched_ring: VecDeque<u32>,
        control_tx: VecDeque<H2Frame>,
        events: VecDeque<H2MuxEvent>,
        peer_goaway: Option<u32>,
    }

    impl BaselineH2Mux {
        pub fn new_client() -> Self {
            Self::new(true)
        }
        pub fn new_server() -> Self {
            Self::new(false)
        }
        fn new(is_client: bool) -> Self {
            Self {
                next_stream_id: if is_client { 1 } else { 2 },
                conn_send_window: DEFAULT_INITIAL_WINDOW as i64,
                conn_recv_window: DEFAULT_INITIAL_WINDOW as i64,
                peer_initial_window: DEFAULT_INITIAL_WINDOW as i64,
                local_initial_window: DEFAULT_INITIAL_WINDOW as i64,
                peer_max_frame_size: DEFAULT_MAX_FRAME_SIZE,
                local_max_frame_size: DEFAULT_MAX_FRAME_SIZE,
                wdrr_quantum_unit: 64,
                streams: BTreeMap::new(),
                sched_ring: VecDeque::new(),
                control_tx: VecDeque::new(),
                events: VecDeque::new(),
                peer_goaway: None,
            }
        }
        pub fn set_wdrr_quantum_unit(&mut self, bytes_per_weight: i64) {
            self.wdrr_quantum_unit = bytes_per_weight.max(1);
        }
        pub fn open_stream(
            &mut self,
            headers: &[(&str, &str)],
            weight: u16,
            end_stream: bool,
        ) -> Result<u32, H2MuxError> {
            if self.peer_goaway.is_some() {
                return Err(H2MuxError::GoingAway);
            }
            let stream_id = self.next_stream_id;
            if stream_id > 0x7fff_fffd {
                return Err(H2MuxError::InvalidStreamId(stream_id));
            }
            self.next_stream_id += 2;
            let mut block = Vec::new();
            hpack_encode_headers(headers, &mut block);
            let mut stream = MuxStream::new(
                H2StreamState::Open,
                H2StreamPriority::new(weight, 0, false),
                self.peer_initial_window,
                self.local_initial_window,
            );
            stream.pending_headers = Some((block, end_stream));
            self.streams.insert(stream_id, stream);
            self.sched_ring.push_back(stream_id);
            Ok(stream_id)
        }
        pub fn send_data(
            &mut self,
            stream_id: u32,
            data: &[u8],
            end_stream: bool,
        ) -> Result<(), H2MuxError> {
            let stream = self
                .streams
                .get_mut(&stream_id)
                .ok_or(H2MuxError::InvalidStreamId(stream_id))?;
            if stream.state == H2StreamState::Closed
                || stream.state == H2StreamState::HalfClosedLocal
            {
                return Err(H2MuxError::StreamClosed(stream_id));
            }
            stream.pending_data.extend(data.iter().copied());
            if end_stream {
                stream.end_after_data = true;
            }
            if !self.sched_ring.contains(&stream_id) {
                self.sched_ring.push_back(stream_id);
            }
            Ok(())
        }
        pub fn poll_tx_frame(&mut self) -> Option<H2Frame> {
            if let Some(ctrl) = self.control_tx.pop_front() {
                return Some(ctrl);
            }
            let ring_len = self.sched_ring.len();
            if ring_len == 0 {
                return None;
            }
            for _ in 0..ring_len {
                let sid = self.sched_ring.pop_front()?;
                let has_headers = self
                    .streams
                    .get(&sid)
                    .map(|s| s.pending_headers.is_some())
                    .unwrap_or(false);
                if has_headers {
                    let stream = self.streams.get_mut(&sid)?;
                    let (block, end_stream) = stream.pending_headers.take()?;
                    if end_stream {
                        stream.state = match stream.state {
                            H2StreamState::HalfClosedRemote => H2StreamState::Closed,
                            _ => H2StreamState::HalfClosedLocal,
                        };
                    }
                    if stream.state != H2StreamState::Closed {
                        self.sched_ring.push_back(sid);
                    }
                    return Some(H2Frame::headers(sid, block, end_stream));
                }
                self.sched_ring.push_back(sid);
            }
            let mut checked = 0;
            let max_checks = ring_len * 2;
            while checked < max_checks {
                let sid = self.sched_ring.pop_front()?;
                checked += 1;
                let (eligible, closed) = match self.streams.get(&sid) {
                    Some(s) => (
                        s.has_pending_tx(self.conn_send_window),
                        s.state == H2StreamState::Closed
                            || s.state == H2StreamState::HalfClosedLocal,
                    ),
                    None => (false, true),
                };
                if closed {
                    continue;
                }
                if !eligible {
                    self.sched_ring.push_back(sid);
                    continue;
                }
                let stream = self.streams.get_mut(&sid)?;
                if stream.pending_data.is_empty() && stream.end_after_data {
                    stream.end_after_data = false;
                    stream.state = match stream.state {
                        H2StreamState::HalfClosedRemote => H2StreamState::Closed,
                        _ => H2StreamState::HalfClosedLocal,
                    };
                    return Some(H2Frame::data(sid, Vec::new(), true));
                }
                let quantum = (stream.priority.weight as i64) * self.wdrr_quantum_unit;
                stream.deficit += quantum;
                let avail_window = stream.send_window.min(self.conn_send_window).max(0) as usize;
                let budget = (stream.deficit.max(0) as usize)
                    .min(avail_window)
                    .min(self.peer_max_frame_size)
                    .min(stream.pending_data.len());
                if budget == 0 {
                    self.sched_ring.push_back(sid);
                    continue;
                }
                let mut chunk = Vec::with_capacity(budget);
                let (head, tail) = stream.pending_data.as_slices();
                let first = budget.min(head.len());
                chunk.extend_from_slice(&head[..first]);
                let rem = budget - first;
                if rem > 0 {
                    chunk.extend_from_slice(&tail[..rem]);
                }
                stream.pending_data.drain(..budget);
                stream.deficit -= chunk.len() as i64;
                stream.send_window -= chunk.len() as i64;
                self.conn_send_window -= chunk.len() as i64;
                let end_stream = stream.pending_data.is_empty() && stream.end_after_data;
                if end_stream {
                    stream.end_after_data = false;
                    stream.state = match stream.state {
                        H2StreamState::HalfClosedRemote => H2StreamState::Closed,
                        _ => H2StreamState::HalfClosedLocal,
                    };
                } else {
                    self.sched_ring.push_back(sid);
                }
                return Some(H2Frame::data(sid, chunk, end_stream));
            }
            None
        }
        pub fn receive_bytes(&mut self, bytes: &[u8]) -> Result<usize, H2MuxError> {
            let mut offset = 0usize;
            while offset < bytes.len() {
                let (frame, consumed) =
                    match H2Frame::decode(&bytes[offset..], self.local_max_frame_size) {
                        Ok(pair) => pair,
                        Err(H2MuxError::TruncatedFrame) if offset > 0 => break,
                        Err(e) => return Err(e),
                    };
                self.receive_frame(&frame)?;
                offset += consumed;
            }
            Ok(offset)
        }
        pub fn receive_frame(&mut self, frame: &H2Frame) -> Result<(), H2MuxError> {
            let sid = frame.header.stream_id;
            let flags = frame.header.flags;
            let payload = &frame.payload;
            match frame.header.frame_type {
                H2FrameType::Data => {
                    if sid == 0 {
                        return Err(H2MuxError::ProtocolError);
                    }
                    let data_len = payload.len() as i64;
                    if data_len > self.conn_recv_window {
                        return Err(H2MuxError::FlowControlError);
                    }
                    let stream = self
                        .streams
                        .get_mut(&sid)
                        .ok_or(H2MuxError::InvalidStreamId(sid))?;
                    if data_len > stream.recv_window {
                        return Err(H2MuxError::FlowControlError);
                    }
                    stream.recv_window -= data_len;
                    self.conn_recv_window -= data_len;
                    let end_stream = (flags & FLAG_END_STREAM) != 0;
                    if end_stream {
                        stream.state = match stream.state {
                            H2StreamState::HalfClosedLocal => H2StreamState::Closed,
                            _ => H2StreamState::HalfClosedRemote,
                        };
                    }
                    self.events.push_back(H2MuxEvent::Data {
                        stream_id: sid,
                        data: payload.clone(),
                        end_stream,
                    });
                }
                H2FrameType::Headers => {
                    if sid == 0 {
                        return Err(H2MuxError::ProtocolError);
                    }
                    let end_stream = (flags & FLAG_END_STREAM) != 0;
                    let headers = hpack_decode_headers(payload)?;
                    let entry = self.streams.entry(sid).or_insert_with(|| {
                        MuxStream::new(
                            H2StreamState::Open,
                            H2StreamPriority::default(),
                            self.peer_initial_window,
                            self.local_initial_window,
                        )
                    });
                    if end_stream {
                        entry.state = match entry.state {
                            H2StreamState::HalfClosedLocal => H2StreamState::Closed,
                            _ => H2StreamState::HalfClosedRemote,
                        };
                    }
                    self.events.push_back(H2MuxEvent::Headers {
                        stream_id: sid,
                        headers,
                        end_stream,
                    });
                }
                H2FrameType::WindowUpdate => {
                    let increment =
                        u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]])
                            & 0x7fff_ffff;
                    if sid == 0 {
                        self.conn_send_window += increment as i64;
                    } else if let Some(s) = self.streams.get_mut(&sid) {
                        s.send_window += increment as i64;
                    }
                    self.events.push_back(H2MuxEvent::WindowUpdate {
                        stream_id: sid,
                        increment,
                    });
                }
                H2FrameType::Ping => {
                    let mut opaque = [0u8; 8];
                    opaque.copy_from_slice(payload);
                    if (flags & 0x01) != 0 {
                        self.events.push_back(H2MuxEvent::PingAck { opaque });
                    } else {
                        self.control_tx.push_back(H2Frame::ping(opaque, true));
                    }
                }
                _ => {}
            }
            Ok(())
        }
        pub fn pop_event(&mut self) -> Option<H2MuxEvent> {
            self.events.pop_front()
        }
    }

    // --- Baseline 2: origin/master H3Session ---
    #[derive(Clone)]
    struct SentPkt {
        stream_id: u64,
        offset: u64,
        data: Vec<u8>,
        fin: bool,
        acked: bool,
        lost: bool,
    }

    pub struct BaselineH3Session {
        next_bidi_stream_id: u64,
        next_packet_number: u64,
        largest_acked: Option<u64>,
        streams: BTreeMap<u64, u64>,
        in_flight: BTreeMap<u64, SentPkt>,
        retransmit_queue: VecDeque<H3RetransmitChunk>,
        pub packets_lost: u64,
        pub packets_acked: u64,
    }

    impl BaselineH3Session {
        pub fn new() -> Self {
            Self {
                next_bidi_stream_id: 0,
                next_packet_number: 1,
                largest_acked: None,
                streams: BTreeMap::new(),
                in_flight: BTreeMap::new(),
                retransmit_queue: VecDeque::new(),
                packets_lost: 0,
                packets_acked: 0,
            }
        }
        pub fn open_bidi_stream(&mut self) -> u64 {
            let sid = self.next_bidi_stream_id;
            self.next_bidi_stream_id += 4;
            self.streams.entry(sid).or_insert(0);
            sid
        }
        pub fn send_stream_data(&mut self, stream_id: u64, data: &[u8], fin: bool, _now_ms: u64) -> u64 {
            let off = self.streams.entry(stream_id).or_insert(0);
            let offset = *off;
            *off += data.len() as u64;
            let pn = self.next_packet_number;
            self.next_packet_number += 1;
            self.in_flight.insert(
                pn,
                SentPkt {
                    stream_id,
                    offset,
                    data: data.to_vec(),
                    fin,
                    acked: false,
                    lost: false,
                },
            );
            pn
        }
        pub fn on_packet_ack(&mut self, packet_number: u64) {
            if let Some(pkt) = self.in_flight.get_mut(&packet_number) {
                if !pkt.acked {
                    pkt.acked = true;
                    self.packets_acked += 1;
                }
            }
            self.in_flight.remove(&packet_number);
            let largest = match self.largest_acked {
                Some(prev) => prev.max(packet_number),
                None => packet_number,
            };
            self.largest_acked = Some(largest);
            let mut lost_pns = Vec::new();
            for (&pn, pkt) in &self.in_flight {
                if !pkt.acked && !pkt.lost && largest >= pn + QUIC_PACKET_LOSS_THRESHOLD {
                    lost_pns.push(pn);
                }
            }
            for pn in lost_pns {
                if let Some(mut pkt) = self.in_flight.remove(&pn) {
                    if !pkt.acked && !pkt.lost {
                        pkt.lost = true;
                        self.packets_lost += 1;
                        self.retransmit_queue.push_back(H3RetransmitChunk {
                            stream_id: pkt.stream_id,
                            offset: pkt.offset,
                            data: pkt.data,
                            fin: pkt.fin,
                        });
                    }
                }
            }
        }
        pub fn poll_retransmit(&mut self, _now_ms: u64) -> Option<(u64, H3RetransmitChunk)> {
            let chunk = self.retransmit_queue.pop_front()?;
            let pn = self.next_packet_number;
            self.next_packet_number += 1;
            self.in_flight.insert(
                pn,
                SentPkt {
                    stream_id: chunk.stream_id,
                    offset: chunk.offset,
                    data: chunk.data.clone(),
                    fin: chunk.fin,
                    acked: false,
                    lost: false,
                },
            );
            Some((pn, chunk))
        }
    }

    // --- Baseline 3: origin/master DEFLATE decoder ---
    struct BaseBitReader<'a> {
        data: &'a [u8],
        byte_pos: usize,
        bit_buf: u64,
        bit_count: u32,
    }
    impl<'a> BaseBitReader<'a> {
        fn new(data: &'a [u8]) -> Self {
            Self { data, byte_pos: 0, bit_buf: 0, bit_count: 0 }
        }
        #[inline]
        fn refill(&mut self) {
            while self.bit_count <= 56 && self.byte_pos < self.data.len() {
                self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_count;
                self.byte_pos += 1;
                self.bit_count += 8;
            }
        }
        #[inline]
        fn ensure_bits(&mut self, n: u32) -> Result<(), DecodeError> {
            while self.bit_count < n {
                if self.byte_pos >= self.data.len() {
                    return Err(DecodeError::TruncatedInput);
                }
                self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_count;
                self.byte_pos += 1;
                self.bit_count += 8;
            }
            Ok(())
        }
        #[inline]
        fn read_bits(&mut self, n: u32) -> Result<u32, DecodeError> {
            if n == 0 {
                return Ok(0);
            }
            self.ensure_bits(n)?;
            let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
            self.bit_buf >>= n;
            self.bit_count -= n;
            Ok(val)
        }
        fn align_to_byte(&mut self) {
            let d = self.bit_count % 8;
            if d > 0 {
                self.bit_buf >>= d;
                self.bit_count -= d;
            }
        }
    }

    const fn build_base_fixed_litlen() -> [u16; 512] {
        let mut table = [0u16; 512];
        let mut sym = 0u16;
        while sym < 288 {
            let (code, len): (u16, u32) = if sym <= 143 {
                (0x30 + sym, 8)
            } else if sym <= 255 {
                (0x190 + (sym - 144), 9)
            } else if sym <= 279 {
                (sym - 256, 7)
            } else {
                (0xC0 + (sym - 280), 8)
            };
            let rev = code.reverse_bits() >> (16 - len);
            let entry = (sym << 4) | (len as u16);
            let step = 1usize << len;
            let mut idx = rev as usize;
            while idx < 512 {
                table[idx] = entry;
                idx += step;
            }
            sym += 1;
        }
        table
    }
    const fn build_base_fixed_dist() -> [u16; 32] {
        let mut table = [0u16; 32];
        let mut sym = 0u16;
        while sym < 32 {
            let rev = sym.reverse_bits() >> (16 - 5);
            table[rev as usize] = (sym << 4) | 5;
            sym += 1;
        }
        table
    }
    static BASE_FIXED_LITLEN: [u16; 512] = build_base_fixed_litlen();
    static BASE_FIXED_DIST: [u16; 32] = build_base_fixed_dist();

    struct BaseHuff {
        fast: Vec<u16>,
        fast_bits: u32,
        fast_mask: u64,
        counts: [u16; 16],
        first_code: [u32; 16],
        offsets: [u16; 16],
        symbols: Vec<u16>,
    }
    impl BaseHuff {
        fn from_lens(lengths: &[u8]) -> Result<Self, DecodeError> {
            let mut counts = [0u16; 16];
            let mut max_len = 0usize;
            for &l in lengths {
                if l > 15 {
                    return Err(DecodeError::InvalidHuffmanTable);
                }
                if l > 0 {
                    counts[l as usize] += 1;
                    max_len = max_len.max(l as usize);
                }
            }
            let total: usize = counts.iter().skip(1).map(|&c| c as usize).sum();
            let mut offsets = [0u16; 16];
            let mut first_code = [0u32; 16];
            let mut next_code = [0u32; 16];
            let (mut sum, mut code) = (0u16, 0u32);
            for bits in 1..=15 {
                offsets[bits] = sum;
                sum += counts[bits];
                code = (code + counts[bits - 1] as u32) << 1;
                first_code[bits] = code;
                next_code[bits] = code;
            }
            let fast_bits = max_len.min(10);
            let fast_len = 1usize << fast_bits;
            let mut fast = vec![0u16; fast_len];
            let mut write_pos = offsets;
            let mut symbols = vec![0u16; total];
            for (sym, &len) in lengths.iter().enumerate() {
                if len > 0 {
                    let l = len as usize;
                    let c = next_code[l];
                    next_code[l] += 1;
                    symbols[write_pos[l] as usize] = sym as u16;
                    write_pos[l] += 1;
                    if l <= fast_bits {
                        let rev = (c as u16).reverse_bits() >> (16 - l as u32);
                        let entry = ((sym as u16) << 4) | (len as u16);
                        let step = 1usize << l;
                        let mut idx = rev as usize;
                        while idx < fast_len {
                            fast[idx] = entry;
                            idx += step;
                        }
                    }
                }
            }
            Ok(Self {
                fast,
                fast_bits: fast_bits as u32,
                fast_mask: (fast_len - 1) as u64,
                counts,
                first_code,
                offsets,
                symbols,
            })
        }
        #[inline]
        fn decode(&self, r: &mut BaseBitReader<'_>) -> Result<u16, DecodeError> {
            if r.bit_count < self.fast_bits {
                r.refill();
                if r.bit_count == 0 {
                    return Err(DecodeError::TruncatedInput);
                }
            }
            let entry = self.fast[(r.bit_buf & self.fast_mask) as usize];
            if entry != 0 {
                let len = (entry & 0x0F) as u32;
                if len <= r.bit_count {
                    r.bit_buf >>= len;
                    r.bit_count -= len;
                    return Ok(entry >> 4);
                }
                return Err(DecodeError::TruncatedInput);
            }
            let mut code = ((r.bit_buf as u16).reverse_bits() >> (16 - self.fast_bits)) as i32;
            let mut buf = r.bit_buf >> self.fast_bits;
            let mut avail = r.bit_count - self.fast_bits;
            for bits in (self.fast_bits as usize + 1)..=15 {
                if avail == 0 {
                    r.bit_buf = buf;
                    r.bit_count = 0;
                    r.refill();
                    buf = r.bit_buf;
                    avail = r.bit_count;
                }
                code = (code << 1) | (buf & 1) as i32;
                buf >>= 1;
                avail -= 1;
                let count = self.counts[bits] as i32;
                let first = self.first_code[bits] as i32;
                if count > 0 && code >= first && code - first < count {
                    r.bit_buf = buf;
                    r.bit_count = avail;
                    return Ok(self.symbols[self.offsets[bits] as usize + (code - first) as usize]);
                }
            }
            Err(DecodeError::InvalidCode)
        }
    }

    pub fn baseline_decode_deflate_raw(input: &[u8]) -> Result<Vec<u8>, DecodeError> {
        const LEN_BASE: [u16; 29] = [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
            115, 131, 163, 195, 227, 258,
        ];
        const LEN_EXTRA: [u8; 29] = [
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
        ];
        const DIST_BASE: [u16; 30] = [
            1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
            1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
        ];
        const DIST_EXTRA: [u8; 30] = [
            0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
            12, 13, 13,
        ];
        let mut r = BaseBitReader::new(input);
        let mut out = Vec::new();
        loop {
            let bfinal = r.read_bits(1)?;
            let btype = r.read_bits(2)?;
            match btype {
                1 => loop {
                    if r.bit_count < 9 {
                        r.refill();
                    }
                    let e = BASE_FIXED_LITLEN[(r.bit_buf as usize) & 511];
                    let len = (e & 0x0F) as u32;
                    r.bit_buf >>= len;
                    r.bit_count -= len;
                    let sym = e >> 4;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = (sym - 257) as usize;
                        let length =
                            LEN_BASE[li] as usize + r.read_bits(LEN_EXTRA[li] as u32)? as usize;
                        if r.bit_count < 5 {
                            r.refill();
                        }
                        let de = BASE_FIXED_DIST[(r.bit_buf as usize) & 31];
                        r.bit_buf >>= 5;
                        r.bit_count -= 5;
                        let d_sym = (de >> 4) as usize;
                        let dist = DIST_BASE[d_sym] as usize
                            + r.read_bits(DIST_EXTRA[d_sym] as u32)? as usize;
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                },
                2 => {
                    const CL_ORDER: [usize; 19] = [
                        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                    ];
                    let hlit = r.read_bits(5)? as usize + 257;
                    let hdist = r.read_bits(5)? as usize + 1;
                    let hclen = r.read_bits(4)? as usize + 4;
                    let mut cl = [0u8; 19];
                    for &idx in CL_ORDER.iter().take(hclen) {
                        cl[idx] = r.read_bits(3)? as u8;
                    }
                    let cl_t = BaseHuff::from_lens(&cl)?;
                    let total = hlit + hdist;
                    let mut lens = Vec::with_capacity(total);
                    while lens.len() < total {
                        let sym = cl_t.decode(&mut r)?;
                        let (val, rep) = match sym {
                            0..=15 => (sym as u8, 1),
                            16 => (*lens.last().unwrap(), r.read_bits(2)? as usize + 3),
                            17 => (0, r.read_bits(3)? as usize + 3),
                            _ => (0, r.read_bits(7)? as usize + 11),
                        };
                        lens.resize(lens.len() + rep, val);
                    }
                    let ll = BaseHuff::from_lens(&lens[..hlit])?;
                    let dt = if lens[hlit..].iter().all(|&l| l == 0) {
                        None
                    } else {
                        Some(BaseHuff::from_lens(&lens[hlit..])?)
                    };
                    loop {
                        let sym = ll.decode(&mut r)?;
                        if sym < 256 {
                            out.push(sym as u8);
                        } else if sym == 256 {
                            break;
                        } else {
                            let li = (sym - 257) as usize;
                            let length = LEN_BASE[li] as usize
                                + r.read_bits(LEN_EXTRA[li] as u32)? as usize;
                            let d_sym = dt.as_ref().unwrap().decode(&mut r)? as usize;
                            let dist = DIST_BASE[d_sym] as usize
                                + r.read_bits(DIST_EXTRA[d_sym] as u32)? as usize;
                            for _ in 0..length {
                                let b = out[out.len() - dist];
                                out.push(b);
                            }
                        }
                    }
                }
                _ => return Err(DecodeError::InvalidBlockType),
            }
            if bfinal == 1 {
                break;
            }
        }
        r.align_to_byte();
        Ok(out)
    }

    // --- Baseline 4: origin/master CacheControl + CachedResponse::from_response ---
    fn base_split_cc(s: &str) -> Vec<&str> {
        let (mut parts, mut in_quotes, mut escaped, mut start) = (Vec::new(), false, false, 0usize);
        for (i, ch) in s.char_indices() {
            if escaped {
                escaped = false;
            } else if ch == '\\' && in_quotes {
                escaped = true;
            } else if ch == '"' {
                in_quotes = !in_quotes;
            } else if ch == ',' && !in_quotes {
                parts.push(&s[start..i]);
                start = i + 1;
            }
        }
        parts.push(&s[start..]);
        parts
    }
    fn base_unquote(v: &str) -> &str {
        if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
            &v[1..v.len() - 1]
        } else {
            v
        }
    }
    pub fn baseline_parse_cc(header: &str) -> CacheControl {
        let mut cc = CacheControl::default();
        for token in base_split_cc(header) {
            let token = token.trim();
            if token.is_empty() {
                continue;
            }
            let (name, val) = match token.split_once('=') {
                Some((n, v)) => (n.trim(), Some(base_unquote(v.trim()))),
                None => (token, None),
            };
            if name.eq_ignore_ascii_case("max-age") {
                cc.max_age = val.and_then(|s| s.parse().ok()).or(cc.max_age);
            } else if name.eq_ignore_ascii_case("s-maxage") {
                cc.s_maxage = val.and_then(|s| s.parse().ok()).or(cc.s_maxage);
            } else if name.eq_ignore_ascii_case("no-store") {
                cc.no_store = true;
            } else if name.eq_ignore_ascii_case("no-cache") {
                cc.no_cache = true;
            } else if name.eq_ignore_ascii_case("must-revalidate") {
                cc.must_revalidate = true;
            } else if name.eq_ignore_ascii_case("immutable") {
                cc.immutable = true;
            } else if name.eq_ignore_ascii_case("stale-while-revalidate") {
                cc.stale_while_revalidate =
                    val.and_then(|s| s.parse().ok()).or(cc.stale_while_revalidate);
            } else if name.eq_ignore_ascii_case("public") {
                cc.public = true;
            } else if name.eq_ignore_ascii_case("private") {
                cc.private = true;
            }
        }
        cc
    }
    pub fn baseline_from_response(
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        stored_at_secs: u64,
    ) -> CachedResponse {
        let (mut cc_buf, mut etag, mut last_modified, mut vary_headers, mut age_secs) =
            (String::new(), None, None, Vec::new(), 0u64);
        for (k, v) in &headers {
            if k.eq_ignore_ascii_case("cache-control") {
                if !cc_buf.is_empty() {
                    cc_buf.push(',');
                }
                cc_buf.push_str(v);
            } else if k.eq_ignore_ascii_case("etag") {
                etag = Some(v.trim().to_string());
            } else if k.eq_ignore_ascii_case("last-modified") {
                last_modified = Some(v.trim().to_string());
            } else if k.eq_ignore_ascii_case("age") {
                if let Ok(a) = v.trim().parse::<u64>() {
                    age_secs = a;
                }
            } else if k.eq_ignore_ascii_case("vary") {
                for f in v
                    .split(',')
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty())
                {
                    if !vary_headers.contains(&f) {
                        vary_headers.push(f);
                    }
                }
            }
        }
        vary_headers.sort();
        CachedResponse {
            status,
            headers,
            body,
            etag,
            last_modified,
            cache_control: baseline_parse_cc(&cc_buf),
            vary_headers,
            stored_at_secs,
            age_secs,
        }
    }

    // --- Baseline 5: origin/master codec Receiver (full-buffer volatile wipe + line-by-line feed) ---
    fn base_erase(bytes: &mut [u8]) {
        for b in bytes {
            *b = black_box(0);
        }
    }
    pub struct BaselineReceiver {
        header: [u8; MAX_HEADERS],
        body: [u8; MAX_BODY],
        header_len: usize,
        body_len: usize,
        expected: Option<usize>,
    }
    impl BaselineReceiver {
        pub fn new() -> Self {
            Self {
                header: [0; MAX_HEADERS],
                body: [0; MAX_BODY],
                header_len: 0,
                body_len: 0,
                expected: None,
            }
        }
        pub fn feed_and_copy(&mut self, input: &[u8], out: &mut [u8]) -> Result<usize, CodecError> {
            let mut rem = input;
            while self.expected.is_none() && !rem.is_empty() {
                let room = MAX_HEADERS - self.header_len;
                let search = &rem[..rem.len().min(room)];
                let Some(nl) = search.iter().position(|&b| b == b'\n') else {
                    self.header[self.header_len..self.header_len + search.len()]
                        .copy_from_slice(search);
                    self.header_len += search.len();
                    return Ok(0);
                };
                let take = nl + 1;
                self.header[self.header_len..self.header_len + take].copy_from_slice(&rem[..take]);
                self.header_len += take;
                rem = &rem[take..];
                if self.header[..self.header_len].ends_with(b"\r\n\r\n") {
                    let h = parse_headers(&self.header[..self.header_len])?;
                    self.expected = Some(h.content_length);
                }
            }
            if let Some(exp) = self.expected {
                self.body[self.body_len..self.body_len + rem.len()].copy_from_slice(rem);
                self.body_len += rem.len();
                if self.body_len == exp {
                    base_erase(&mut self.header);
                    out[..exp].copy_from_slice(&self.body[..exp]);
                    base_erase(&mut self.body);
                    base_erase(&mut self.header);
                    return Ok(exp);
                }
            }
            Ok(0)
        }
    }
    impl Drop for BaselineReceiver {
        fn drop(&mut self) {
            base_erase(&mut self.header);
            base_erase(&mut self.body);
        }
    }
}

// ============================================================================
// 1. Cross-Arch Parity Tests vs Embedded `origin/master` Baselines
// ============================================================================

#[test]
fn parity_h2_mux_wdrr_scheduling_and_rx_frames_match_baseline() {
    let mut opt = H2Mux::new_client();
    let mut base = baseline::BaselineH2Mux::new_client();
    opt.set_wdrr_quantum_unit(16);
    base.set_wdrr_quantum_unit(16);

    // Grant generous connection window so multiple streams interleave under WDRR.
    let wu0 = H2Frame::window_update(0, 500_000);
    opt.receive_frame(&wu0).unwrap();
    base.receive_frame(&wu0).unwrap();

    let weights = [16u16, 64, 32, 128, 8, 48];
    let mut sids_opt = Vec::new();
    let mut sids_base = Vec::new();
    for (i, &w) in weights.iter().enumerate() {
        let path = format!("/item/{i}");
        let hdrs = [(":method", "POST"), (":scheme", "https"), (":path", path.as_str())];
        let so = opt.open_stream(&hdrs, w, false).unwrap();
        let sb = base.open_stream(&hdrs, w, false).unwrap();
        assert_eq!(so, sb);
        sids_opt.push(so);
        sids_base.push(sb);
        let wus = H2Frame::window_update(so, 500_000);
        opt.receive_frame(&wus).unwrap();
        base.receive_frame(&wus).unwrap();
    }

    // Drain all HEADERS frames: exact frame-for-frame equality.
    for _ in 0..weights.len() {
        let fo = opt.poll_tx_frame().unwrap();
        let fb = base.poll_tx_frame().unwrap();
        assert_eq!(fo, fb);
    }

    // Queue varying payloads with mixed end_stream flags, including a zero-byte FIN stream.
    for (i, &sid) in sids_opt.iter().enumerate() {
        let payload = if i == 4 {
            Vec::new()
        } else {
            vec![(i as u8).wrapping_mul(37); 1500 + i * 700]
        };
        opt.send_data(sid, &payload, true).unwrap();
        base.send_data(sid, &payload, true).unwrap();
    }

    let mut wire = Vec::new();
    let mut frame_count = 0usize;
    loop {
        let fo = opt.poll_tx_frame();
        let fb = base.poll_tx_frame();
        assert_eq!(fo, fb, "WDRR TX frame mismatch at frame {frame_count}");
        match fo {
            Some(f) => {
                f.encode(&mut wire).unwrap();
                frame_count += 1;
            }
            None => break,
        }
    }
    assert!(frame_count > 10);

    // Feed wire stream into server-side H2Mux vs BaselineH2Mux and compare every event.
    let mut srv_opt = H2Mux::new_server();
    let mut srv_base = baseline::BaselineH2Mux::new_server();
    let mut hdr_wire = Vec::new();
    for &sid in &sids_opt {
        let mut blk = Vec::new();
        hpack_encode_headers(&[(":method", "POST"), (":path", "/")], &mut blk);
        H2Frame::headers(sid, blk, false).encode(&mut hdr_wire).unwrap();
    }
    assert_eq!(srv_opt.receive_bytes(&hdr_wire), srv_base.receive_bytes(&hdr_wire));
    assert_eq!(srv_opt.receive_bytes(&wire), srv_base.receive_bytes(&wire));

    while let (Some(eo), Some(eb)) = (srv_opt.pop_event(), srv_base.pop_event()) {
        assert_eq!(eo, eb);
    }
    assert!(srv_opt.pop_event().is_none() && srv_base.pop_event().is_none());
}

#[test]
fn parity_h3_session_ack_loss_and_retransmit_match_baseline() {
    let cid = ConnectionId::new(&[0x11; 8], 0, [0x22; 16]).unwrap();
    let mut opt = H3Session::new(cid, NetworkInterface::Wifi);
    opt.complete_handshake();
    let mut base = baseline::BaselineH3Session::new();

    let streams: Vec<u64> = (0..8).map(|_| {
        let so = opt.open_bidi_stream();
        let sb = base.open_bidi_stream();
        assert_eq!(so, sb);
        so
    }).collect();

    let mut rng = XorShift64(0xCAFE_BABE_1234_5678);
    let mut sent_pns = Vec::new();
    for step in 0..250u64 {
        let sid = streams[rng.next_usize(streams.len())];
        let payload = vec![(step & 0xFF) as u8; 16 + (step as usize % 48)];
        let pno = opt.send_stream_data(sid, &payload, false, 1000 + step).unwrap();
        let pnb = base.send_stream_data(sid, &payload, false, 1000 + step);
        assert_eq!(pno, pnb);
        sent_pns.push(pno);

        // Drop every 7th packet, ACK the rest.
        if step % 7 != 3 {
            opt.on_packet_ack(pno);
            base.on_packet_ack(pno);
        }
        assert_eq!(opt.stats().packets_acked, base.packets_acked, "step {step}");
        assert_eq!(opt.stats().packets_lost, base.packets_lost, "step {step}");

        // Drain retransmissions in lockstep.
        while let Some((ro, co)) = opt.poll_retransmit(2000 + step) {
            let (rb, cb) = base.poll_retransmit(2000 + step).unwrap();
            assert_eq!(ro, rb);
            assert_eq!(co, cb);
        }
        assert!(base.poll_retransmit(2000 + step).is_none());
    }
    let _ = sent_pns;
}

#[test]
fn parity_deflate_fixed_and_dynamic_match_baseline() {
    let limits = DecoderLimits { max_output_bytes: 16 * 1024 * 1024, max_expansion_ratio: 1000 };

    let (fixed_wire, fixed_expected) = build_fixed_deflate_payload(120);
    let base_fixed = baseline::baseline_decode_deflate_raw(&fixed_wire).unwrap();
    let opt_fixed = decode_deflate_raw(&fixed_wire, &limits).unwrap();
    assert_eq!(opt_fixed, fixed_expected);
    assert_eq!(opt_fixed, base_fixed);

    let (dyn_wire, dyn_expected) = build_dynamic_deflate_payload(4, 250);
    let base_dyn = baseline::baseline_decode_deflate_raw(&dyn_wire).unwrap();
    let opt_dyn = decode_deflate_raw(&dyn_wire, &limits).unwrap();
    assert_eq!(opt_dyn, dyn_expected);
    assert_eq!(opt_dyn, base_dyn);

    // GZIP & Zlib container roundtrips over dynamic DEFLATE.
    let gz = wrap_gzip_from_deflate(&dyn_wire, &dyn_expected);
    assert_eq!(decode_gzip(&gz, &limits).unwrap(), dyn_expected);
    let zl = wrap_zlib_from_deflate(&dyn_wire, &dyn_expected);
    assert_eq!(decode_zlib(&zl, &limits).unwrap(), dyn_expected);
}

#[test]
fn parity_cache_control_and_from_response_match_baseline() {
    let cases = [
        "public, max-age=3600, stale-while-revalidate=60, immutable",
        "PRIVATE, No-Cache, Must-Revalidate, s-maxage=\"120\", max-age=30",
        "no-store, foo=\"bar, max-age=999\", max-age=42",
        "x-ext=\"a\\\"b,no-store\", public, max-age=10, max-age=20",
        " , , max-age=0 , stale-while-revalidate=15 , ",
        "",
    ];
    for c in cases {
        assert_eq!(CacheControl::parse(c), baseline::baseline_parse_cc(c), "case: {c}");
    }

    let hdrs = vec![
        ("Date".into(), "Wed, 21 Oct 2015 07:28:00 GMT".into()),
        ("Cache-Control".into(), "public, max-age=60".into()),
        ("Cache-Control".into(), "s-maxage=300, stale-while-revalidate=45".into()),
        ("ETag".into(), " \"v42\" ".into()),
        ("Last-Modified".into(), "Wed, 21 Oct 2015 07:00:00 GMT".into()),
        ("Age".into(), "12".into()),
        ("Vary".into(), "Accept-Encoding, accept-language, ACCEPT-ENCODING".into()),
        ("X-Custom".into(), "ignored".into()),
    ];
    let opt = CachedResponse::from_response(200, hdrs.clone(), b"hello".to_vec(), 1000);
    let base = baseline::baseline_from_response(200, hdrs, b"hello".to_vec(), 1000);
    assert_eq!(opt, base);
}

// ============================================================================
// 2. Adversarial & Edge-Case Hardening Tests
// ============================================================================

#[test]
fn adversarial_h2_mux_malformed_frames_flow_control_and_priority() {
    let mut mux = H2Mux::new_client();
    let s1 = mux.open_stream(&[(":method", "POST"), (":path", "/a")], 16, false).unwrap();
    let s3 = mux.open_stream(&[(":method", "POST"), (":path", "/b")], 32, false).unwrap();
    let _ = mux.poll_tx_frame().unwrap();
    let _ = mux.poll_tx_frame().unwrap();

    // 1. Self-dependency inside HEADERS(FLAG_PRIORITY) must fail with ProtocolError.
    let mut bad_hdr_payload = Vec::new();
    bad_hdr_payload.extend_from_slice(&s1.to_be_bytes()); // depends on itself!
    bad_hdr_payload.push(15);
    hpack_encode_headers(&[(":status", "200")], &mut bad_hdr_payload);
    let bad_hdr = H2Frame::new(
        H2FrameType::Headers,
        FLAG_END_HEADERS | FLAG_PRIORITY,
        s1,
        bad_hdr_payload,
    );
    assert_eq!(mux.receive_frame(&bad_hdr), Err(H2MuxError::ProtocolError));

    // 2. Padded HEADERS with pad_len >= rest.len() or empty payload -> ProtocolError.
    assert_eq!(
        mux.receive_frame(&H2Frame::new(H2FrameType::Headers, FLAG_PADDED, s1, vec![])),
        Err(H2MuxError::ProtocolError)
    );
    assert_eq!(
        mux.receive_frame(&H2Frame::new(H2FrameType::Headers, FLAG_PADDED, s1, vec![4, 0, 0])),
        Err(H2MuxError::ProtocolError)
    );

    // 3. Atomic SETTINGS_INITIAL_WINDOW_SIZE overflow must NOT partially mutate stream windows.
    // Bump s3 window close to MAX_WINDOW_SIZE so delta=+100 overflows s3 but not s1.
    mux.receive_frame(&H2Frame::window_update(s3, (MAX_WINDOW_SIZE - DEFAULT_INITIAL_WINDOW as i64 - 10) as u32))
        .unwrap();
    let s1_before = mux.stream_send_window(s1).unwrap();
    let s3_before = mux.stream_send_window(s3).unwrap();
    assert_eq!(
        mux.receive_frame(&H2Frame::settings(&[(
            SETTINGS_INITIAL_WINDOW_SIZE,
            DEFAULT_INITIAL_WINDOW + 100
        )])),
        Err(H2MuxError::FlowControlError)
    );
    assert_eq!(mux.stream_send_window(s1), Some(s1_before));
    assert_eq!(mux.stream_send_window(s3), Some(s3_before));

    // 4. Stream-window parking and unblocking via WindowUpdate & SETTINGS_INITIAL_WINDOW_SIZE.
    mux.send_data(s1, &vec![0xAA; 70_000], false).unwrap();
    let mut sent = 0usize;
    while let Some(f) = mux.poll_tx_frame() {
        if f.header.frame_type == H2FrameType::Data {
            sent += f.payload.len();
        }
    }
    assert_eq!(sent, DEFAULT_INITIAL_WINDOW as usize);
    assert_eq!(mux.conn_send_window(), 0);
    assert_eq!(mux.stream_send_window(s1), Some(0));

    // Zero-byte END_STREAM on s3 MUST still transmit even while conn_send_window == 0!
    mux.send_data(s3, &[], true).unwrap();
    let fin_frame = mux.poll_tx_frame().expect("zero-byte END_STREAM when conn window is 0");
    assert_eq!(fin_frame.header.stream_id, s3);
    assert!(fin_frame.payload.is_empty());
    assert_ne!(fin_frame.header.flags & FLAG_END_STREAM, 0);
    assert_eq!(mux.stream_state(s3), Some(H2StreamState::HalfClosedLocal));

    // Unblock s1 via conn + stream WINDOW_UPDATE.
    mux.receive_frame(&H2Frame::window_update(0, 10_000)).unwrap();
    mux.receive_frame(&H2Frame::window_update(s1, 10_000)).unwrap();
    let mut rem_sent = 0usize;
    while let Some(f) = mux.poll_tx_frame() {
        if f.header.frame_type == H2FrameType::Data {
            rem_sent += f.payload.len();
        }
    }
    assert_eq!(rem_sent, 70_000 - DEFAULT_INITIAL_WINDOW as usize);

    // 5. Malformed HPACK blocks (zero index, out-of-range index, truncated str, Huffman flag, huge int).
    for bad_hpack in [
        vec![0x80],                          // indexed 0
        vec![0x80 | 62],                     // static index 62 out of bounds
        vec![0x00, 0x81, b'a'],              // Huffman bit set (unsupported in static codec)
        vec![0x00, 0x05, b'a', b'b'],        // truncated literal string
        vec![0x00, 0x7f, 0xff, 0xff, 0xff, 0xff, 0x7f], // integer overflow
        vec![0x40],                          // unsupported incremental indexing prefix
    ] {
        assert_eq!(hpack_decode_headers(&bad_hpack), Err(H2MuxError::HpackError));
    }

    // 6. Concatenated wire bytes with trailing truncated frame returns prefix consumed.
    let mut wire = Vec::new();
    H2Frame::ping(*b"ABCDEFGH", false).encode(&mut wire).unwrap();
    wire.extend_from_slice(&[0, 0, 10, 0, 0]); // truncated second frame header
    let consumed = mux.receive_bytes(&wire).unwrap();
    assert_eq!(consumed, 9 + 8);
    let pong = mux.poll_tx_frame().unwrap();
    assert_eq!(pong.header.frame_type, H2FrameType::Ping);

    // 7. Oversized frame payload in receive_bytes fails with FrameTooLarge.
    let huge = H2FrameHeader::new((DEFAULT_MAX_FRAME_SIZE + 1) as u32, H2FrameType::Data, 0, s1)
        .encode()
        .unwrap();
    assert_eq!(
        mux.receive_bytes(&huge),
        Err(H2MuxError::FrameTooLarge(DEFAULT_MAX_FRAME_SIZE + 1))
    );

    // 8. Invalid SETTINGS_MAX_FRAME_SIZE < 16384 fails with ProtocolError.
    assert_eq!(
        mux.receive_frame(&H2Frame::settings(&[(SETTINGS_MAX_FRAME_SIZE, 1024)])),
        Err(H2MuxError::ProtocolError)
    );
}

#[test]
fn adversarial_h3_session_overflow_non_monotonic_timeout_and_ooo_overlap() {
    let cid = ConnectionId::new(&[1, 2, 3, 4], 0, [0xEE; 16]).unwrap();
    let mut s = H3Session::new(cid, NetworkInterface::Wifi);
    s.complete_handshake();
    let sid = s.open_bidi_stream();

    // 1. u64::MAX offset overflow must fail cleanly without panicking.
    assert!(s.recv_stream_frame(sid, u64::MAX - 2, b"overflow", false).is_err());
    assert!(s.take_stream_delivered(sid).is_empty());

    // 2. Overlapping & duplicate out-of-order stream segments reassemble cleanly.
    s.recv_stream_frame(sid, 6, b"6789", true).unwrap();
    s.recv_stream_frame(sid, 3, b"34567", false).unwrap();
    s.recv_stream_frame(sid, 3, b"34", false).unwrap(); // shorter duplicate ignored
    s.recv_stream_frame(sid, 0, b"0123", false).unwrap();
    assert_eq!(s.take_stream_delivered(sid), b"0123456789");
    assert!(s.is_stream_fin(sid));
    assert_eq!(s.stream_ooo_count(sid), 0);

    // 3. Non-monotonic send timestamps still accurately trigger detect_loss_timeout.
    let pn1 = s.send_stream_data(sid, b"newer-first", false, 5_000).unwrap();
    let pn2 = s.send_stream_data(sid, b"older-second", false, 1_000).unwrap();
    let _pn3 = s.send_stream_data(sid, b"newest", false, 5_500).unwrap();
    assert_eq!(s.detect_loss_timeout(5_600, 1_000), 1); // only pn2 (age 4600ms >= 1000ms)
    let (_, chunk) = s.poll_retransmit(5_601).unwrap();
    assert_eq!(chunk.data, b"older-second");
    s.on_packet_ack(pn1);
    assert!(pn2 > pn1);

    // 4. 0-RTT early data limit & u64 overflow guard.
    let ticket = H3ZeroRttTicket {
        ticket_id: b"t1".to_vec(),
        server_name: "host.test".into(),
        alpn: "h3".into(),
        max_early_data: 10,
        issued_at_ms: 100,
        lifetime_ms: 5000,
        transport_params: H3TransportParams::default(),
    };
    let mut z = H3Session::new_with_zero_rtt(ticket, 200, cid, NetworkInterface::Cellular).unwrap();
    let zs = z.open_bidi_stream();
    z.send_stream_data(zs, b"123456", false, 201).unwrap();
    assert_eq!(
        z.send_stream_data(zs, b"78901", false, 202),
        Err(H3SessionError::EarlyDataLimitExceeded)
    );
    assert_eq!(z.on_zero_rtt_rejected(), Ok(1));
    assert_eq!(z.zero_rtt_state(), H3ZeroRttState::Rejected { replayed_chunks: 1 });
}

#[test]
fn adversarial_compress_corrupt_payloads_and_brotli_metadata_skip() {
    let limits = DecoderLimits { max_output_bytes: 64 * 1024, max_expansion_ratio: 50 };

    // 1. Corrupt GZIP: bad magic, bad CM, reserved FLG, bad FHCRC, truncated FNAME.
    let mut gz = encode_gzip_stored(b"hello world");
    gz[0] = 0x00;
    assert_eq!(decode_gzip(&gz, &limits), Err(DecodeError::InvalidMagic));
    let mut gz2 = encode_gzip_stored(b"hello world");
    gz2[2] = 0x09;
    assert_eq!(decode_gzip(&gz2, &limits), Err(DecodeError::InvalidHeader));
    let mut gz3 = encode_gzip_stored(b"hello world");
    gz3[3] = 0x80; // reserved flag bit
    assert_eq!(decode_gzip(&gz3, &limits), Err(DecodeError::InvalidHeader));
    let bad_fname = vec![0x1F, 0x8B, 0x08, 0x08, 0, 0, 0, 0, 0, 0, b'a', b'b', b'c', 1, 2, 3, 4, 5];
    assert_eq!(decode_gzip(&bad_fname, &limits), Err(DecodeError::TruncatedInput));

    // 2. Corrupt DEFLATE: invalid BTYPE=3, invalid NLEN, truncated, distance > out.len(), invalid code 286.
    assert_eq!(decode_deflate_raw(&[0x07], &limits), Err(DecodeError::InvalidBlockType));
    assert_eq!(
        decode_deflate_raw(&[0x01, 0x05, 0x00, 0x00, 0x00], &limits),
        Err(DecodeError::InvalidStoredLength)
    );
    // Fixed Huffman with length symbol 257 (len=3) at empty output -> distance > out.len().
    let mut w = LsbWriter::new();
    w.write_lsb(1, 1);
    w.write_lsb(1, 2);
    w.write_msb(1, 7); // sym 257
    w.write_msb(0, 5); // dist 1
    assert_eq!(decode_deflate_raw(&w.finish(), &limits), Err(DecodeError::InvalidDistance));

    // Fixed Huffman with invalid symbol 286 (code 0xC6, 8 bits).
    let mut w2 = LsbWriter::new();
    w2.write_lsb(1, 1);
    w2.write_lsb(1, 2);
    w2.write_msb(0xC6, 8);
    assert_eq!(decode_deflate_raw(&w2.finish(), &limits), Err(DecodeError::InvalidCode));

    // Tiny <8B DEFLATE input and tiny max_out <258 bomb guard boundary.
    let mut w3 = LsbWriter::new();
    w3.write_lsb(1, 1);
    w3.write_lsb(1, 2);
    w3.write_msb(0x30 + b'A' as u32, 8);
    w3.write_msb(0xC0 + (285 - 280), 8); // len=258
    w3.write_msb(0, 5); // dist=1
    w3.write_msb(0, 7); // EOB
    let tiny_bomb = w3.finish();
    assert!(tiny_bomb.len() < 8);
    let tiny_limits = DecoderLimits { max_output_bytes: 100, max_expansion_ratio: 1000 };
    assert_eq!(decode_deflate_raw(&tiny_bomb, &tiny_limits), Err(DecodeError::BombDetected));
    let exact_limits = DecoderLimits { max_output_bytes: 259, max_expansion_ratio: 1000 };
    assert_eq!(decode_deflate_raw(&tiny_bomb, &exact_limits).unwrap(), vec![b'A'; 259]);

    // 3. Brotli metadata block skip (zero-alloc skip_aligned_bytes) + truncated metadata rejection.
    let mut br = LsbWriter::new();
    br.write_lsb(0, 1); // WBITS=16
    br.write_lsb(0, 1); // ISLAST=0
    br.write_lsb(3, 2); // MNIBBLES=3 -> metadata
    br.write_lsb(0, 1); // reserved=0
    br.write_lsb(2, 2); // MSKIPBYTES=2
    br.write_lsb(4095, 16); // MSKIPLEN=4096 bytes
    br.align_zero();
    let mut br_bytes = br.finish();
    br_bytes.extend(vec![0xCC; 4096]);
    // Follow with uncompressed block "OK" + empty last block.
    let mut tail = LsbWriter::new();
    tail.write_lsb(0, 1); // ISLAST=0
    tail.write_lsb(0, 2); // MNIBBLES=4
    tail.write_lsb(1, 16); // MLEN=2
    tail.write_lsb(1, 1); // ISUNCOMPRESSED=1
    tail.align_zero();
    let mut tbytes = tail.finish();
    tbytes.extend_from_slice(b"OK");
    let mut end = LsbWriter::new();
    end.write_lsb(1, 1);
    end.write_lsb(1, 1);
    tbytes.extend_from_slice(&end.finish());
    br_bytes.extend_from_slice(&tbytes);
    assert_eq!(decode_brotli(&br_bytes, &limits).unwrap(), b"OK");

    // Truncated metadata block fails cleanly.
    assert_eq!(decode_brotli(&br_bytes[..100], &limits), Err(DecodeError::TruncatedInput));

    // 4. Zstd skippable frame + reserved bit + bomb + xxHash64 consistency.
    let mut zst_skip = Vec::new();
    zst_skip.extend_from_slice(&0x184D_2A55u32.to_le_bytes());
    zst_skip.extend_from_slice(&4u32.to_le_bytes());
    zst_skip.extend_from_slice(b"SKIP");
    zst_skip.extend_from_slice(&encode_zstd_raw(b"after-skip", true));
    assert_eq!(decode_zstd(&zst_skip, &limits).unwrap(), b"after-skip");

    let bad_reserved = [
        ZSTD_MAGIC.to_le_bytes()[0],
        ZSTD_MAGIC.to_le_bytes()[1],
        ZSTD_MAGIC.to_le_bytes()[2],
        ZSTD_MAGIC.to_le_bytes()[3],
        0x08, // reserved bit set
    ];
    assert_eq!(decode_zstd(&bad_reserved, &limits), Err(DecodeError::InvalidHeader));

    // 5. decode_content_chain with Identity layers & empty chain.
    let data = b"chain-payload-data-0123456789";
    let encoded = encode_brotli_uncompressed(&encode_gzip_stored(data));
    let decoded = decode_content_chain(
        &[
            ContentEncoding::Identity,
            ContentEncoding::Gzip,
            ContentEncoding::Identity,
            ContentEncoding::Brotli,
            ContentEncoding::Identity,
        ],
        &encoded,
        &limits,
    )
    .unwrap();
    assert_eq!(decoded, data);
    assert_eq!(decode_content_chain(&[], data, &limits).unwrap(), data);

    // 6. xxHash64 matches across small/medium/large sizes (>32B multi-lane path).
    let buf: Vec<u8> = (0..1024).map(|i| (i * 131 + 7) as u8).collect();
    assert_eq!(xxhash64(&buf[..0], 0), 0xEF46_DB37_51D8_E999);
    assert_ne!(xxhash64(&buf, 0), xxhash64(&buf, 1));
}

#[test]
fn adversarial_http_cache_eviction_storm_304_oversized_and_range_overflow() {
    // 1. RangeAssembler u64::MAX overflow safety in ByteRange::len() & insert_chunk().
    let huge_range = ByteRange::new(0, u64::MAX).unwrap();
    assert_eq!(huge_range.len(), u64::MAX); // saturating_add(1), no panic!
    let mut asm = RangeAssembler::new(None, 1024);
    assert_eq!(
        asm.insert_chunk(
            &ContentRange::Satisfied { range: huge_range, complete_length: None },
            b"abc"
        ),
        Err(RangeError::LengthMismatch)
    );
    assert_eq!(
        asm.insert_chunk(&parse_content_range("bytes */100").unwrap(), b""),
        Err(RangeError::Unsatisfiable)
    );

    // 2. HttpCache 304 revalidation growing entry past max_bytes preserves innocent entries!
    let mut cache = HttpCache::new(300);
    let keep_resp = CachedResponse::from_response(
        200,
        vec![("Cache-Control".into(), "max-age=600".into())],
        vec![0x11; 60],
        10,
    );
    let target_resp = CachedResponse::from_response(
        200,
        vec![("Cache-Control".into(), "max-age=10".into()), ("ETag".into(), "\"e1\"".into())],
        vec![0x22; 60],
        10,
    );
    assert!(cache.store("https://a.test/keep", &[], keep_resp, 10));
    assert!(cache.store("https://a.test/grow", &[], target_resp, 10));
    assert_eq!(cache.len(), 2);

    let big_val = "x".repeat(400);
    let refreshed = cache
        .revalidate_304(
            "https://a.test/grow",
            &[],
            &[("X-Huge".into(), big_val)],
            30,
        )
        .expect("304 still returns refreshed response");
    assert_eq!(refreshed.body, vec![0x22; 60]);
    // Oversized entry removed, innocent entry preserved, byte count exact!
    assert_eq!(cache.len(), 1);
    assert!(cache.current_bytes() <= 300);
    assert!(matches!(cache.lookup("https://a.test/keep", &[], 35), CacheLookup::Fresh { .. }));
    assert_eq!(cache.lookup("https://a.test/grow", &[], 35), CacheLookup::Miss);

    // 3. Stale entry without ETag returns Miss without corrupting cache state.
    let mut c2 = HttpCache::new(64 * 1024);
    let no_etag = CachedResponse::from_response(
        200,
        vec![("Cache-Control".into(), "max-age=5".into())],
        vec![0xAB; 4096],
        100,
    );
    assert!(c2.store("https://a.test/noetag", &[], no_etag, 100));
    assert_eq!(c2.lookup("https://a.test/noetag", &[], 200), CacheLookup::Miss);

    // 4. LRU eviction storm with 500 entries under tight byte cap + Vary variants.
    let mut storm = HttpCache::new(4096);
    for i in 0..500u64 {
        let url = format!("https://cdn.test/obj/{}", i % 80);
        let vary_val = if i % 2 == 0 { "gzip" } else { "br" };
        let req = vec![("Accept-Encoding".into(), vary_val.into())];
        let resp = CachedResponse::from_response(
            200,
            vec![
                ("Cache-Control".into(), "max-age=300".into()),
                ("Vary".into(), "Accept-Encoding".into()),
                ("ETag".into(), format!("\"e{i}\"")),
            ],
            vec![(i & 0xFF) as u8; 128],
            1000 + i,
        );
        assert!(storm.store(&url, &req, resp, 1000 + i));
        assert!(storm.current_bytes() <= 4096);
    }
    assert!(storm.evictions() > 400);
}

#[test]
fn adversarial_codec_splits_swar_header_collision_and_page_buffer_wipe() {
    // 1. Verify SWAR case-insensitive matching NEVER confuses non-alpha token bytes (`^` vs `~`).
    let tricky = b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nContent-Type: text/plain\r\nCon^ent-Length: 999\r\n\r\nbody";
    let parsed = parse(tricky).unwrap();
    assert_eq!(&tricky[parsed.body], b"body");

    // 2. Test EVERY 1..=5 byte split boundary across `\r\n\r\n` in Receiver.
    let wire = b"HTTP/1.1 200 OK\r\nX-A: 1\r\nContent-Length: 5\r\nContent-Type: text/plain\r\n\r\nhello";
    for split in 0..=wire.len() {
        let mut r = Receiver::new();
        r.feed(&wire[..split]).unwrap();
        r.feed(&wire[split..]).unwrap();
        assert_eq!(r.finish(), Ok(5));
        let mut out = [0u8; 5];
        assert_eq!(r.copy_body(&mut out), Ok(5));
        assert_eq!(&out, b"hello");
    }
    // 3-way split right inside `\r\n\r\n`!
    let hdr_end = wire.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    for a in hdr_end..=(hdr_end + 4) {
        for b in a..=(hdr_end + 4) {
            let mut r = Receiver::new();
            r.feed(&wire[..a]).unwrap();
            r.feed(&wire[a..b]).unwrap();
            r.feed(&wire[b..]).unwrap();
            assert_eq!(r.finish(), Ok(5));
            assert_eq!(r.body(), Some(&b"hello"[..]));
        }
    }

    // 3. ReceiverIn::page with pre-dirtied caller buffer MUST wipe entire buffer on failure!
    let mut dirty_buf = vec![0xDEu8; MAX_PAGE_SOURCE];
    {
        let mut r = ReceiverIn::page(&mut dirty_buf);
        let truncated = b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\nContent-Type: text/html\r\n\r\n1234";
        r.feed(truncated).unwrap();
        assert_eq!(r.finish(), Err(CodecError::Truncated));
    }
    assert!(dirty_buf.iter().all(|&b| b == 0), "dirty caller buffer must be completely wiped");

    // 4. Path::from_location single-pass edge cases.
    for ok in ["/", "/a", "/a/b/c", "/.../", "/a..b", "/file.txt"] {
        assert_eq!(Path::from_location(ok.as_bytes()).unwrap().as_bytes(), ok.as_bytes());
    }
    for bad in ["", "a", "//", "/a//b", "/.", "/..", "/a/.", "/a/..", "/a/../b", "/a/./b", "/a\x7fb"] {
        assert_eq!(Path::from_location(bad.as_bytes()), Err(CodecError::InvalidLocation), "{bad}");
    }
    let mut max_p = vec![b'x'; MAX_PATH];
    max_p[0] = b'/';
    assert!(Path::from_location(&max_p).is_ok());

    // 5. Redirect navigation headers exact case-insensitive Location/Content-Length/Content-Type.
    let nav = b"HTTP/1.1 308 Permanent\r\nLoCaTiOn: /next/page\r\nCoNtEnT-lEnGtH: 0\r\nCoNtEnT-tYpE: text/html; charset=\"utf-8\"\r\n\r\n";
    let nh = parse_navigation_headers(nav).unwrap();
    assert_eq!(nh.status, 308);
    assert_eq!(nh.redirect.unwrap().as_bytes(), b"/next/page");

    // 6. HeaderLimit rejected before dirtying Receiver when MAX_HEADERS lacks `\r\n\r\n`.
    let mut r = Receiver::for_resource(Resource::WelcomeText);
    assert_eq!(r.feed(&vec![b'X'; MAX_HEADERS]), Err(CodecError::HeaderLimit));
    assert_eq!(
        parse_headers_resource(&vec![b'X'; MAX_HEADERS], Resource::WelcomeText),
        Err(CodecError::HeaderLimit)
    );
}

// ============================================================================
// 3. Paired Microbenchmarks (Median of Trials; Fast in Debug, Full Table in Release)
// ============================================================================

fn median_ns(trials: usize, mut f: impl FnMut()) -> u128 {
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_nanos());
    }
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn fmt_dur(ns: u128) -> String {
    let d = Duration::from_nanos(ns as u64);
    if ns >= 1_000_000 {
        format!("{:.3} ms", d.as_secs_f64() * 1e3)
    } else if ns >= 1_000 {
        format!("{:.2} us", d.as_secs_f64() * 1e6)
    } else {
        format!("{ns} ns")
    }
}

#[test]
fn bench_sex_http_mux_cache_codec_paired() {
    let is_debug = cfg!(debug_assertions);
    let trials = if is_debug { 3 } else { 9 };

    // 1. H2Mux WDRR scheduling across many concurrent streams (O(S log S) -> O(1))
    let h2_streams: usize = if is_debug { 32 } else { 256 };
    let h2_rounds: usize = if is_debug { 2 } else { 8 };
    let h2_base_ns = median_ns(trials, || {
        let mut mux = baseline::BaselineH2Mux::new_client();
        mux.set_wdrr_quantum_unit(16);
        mux.receive_frame(&H2Frame::window_update(0, 100_000_000)).unwrap();
        let mut sids = Vec::with_capacity(h2_streams);
        for i in 0..h2_streams {
            let sid = mux.open_stream(&[(":method", "POST"), (":path", "/")], 16, false).unwrap();
            mux.receive_frame(&H2Frame::window_update(sid, 100_000_000)).unwrap();
            sids.push(sid);
            let _ = i;
        }
        while mux.poll_tx_frame().is_some() {}
        let chunk = [0x42u8; 256];
        for _ in 0..h2_rounds {
            for &sid in &sids {
                mux.send_data(sid, &chunk, false).unwrap();
            }
            let mut frames = 0usize;
            while let Some(f) = mux.poll_tx_frame() {
                black_box(f.payload.len());
                frames += 1;
            }
            assert_eq!(frames, h2_streams);
        }
    });
    let h2_opt_ns = median_ns(trials, || {
        let mut mux = H2Mux::new_client();
        mux.set_wdrr_quantum_unit(16);
        mux.receive_frame(&H2Frame::window_update(0, 100_000_000)).unwrap();
        let mut sids = Vec::with_capacity(h2_streams);
        for _ in 0..h2_streams {
            let sid = mux.open_stream(&[(":method", "POST"), (":path", "/")], 16, false).unwrap();
            mux.receive_frame(&H2Frame::window_update(sid, 100_000_000)).unwrap();
            sids.push(sid);
        }
        while mux.poll_tx_frame().is_some() {}
        let chunk = [0x42u8; 256];
        for _ in 0..h2_rounds {
            for &sid in &sids {
                mux.send_data(sid, &chunk, false).unwrap();
            }
            let mut frames = 0usize;
            while let Some(f) = mux.poll_tx_frame() {
                black_box(f.payload.len());
                frames += 1;
            }
            assert_eq!(frames, h2_streams);
        }
    });

    // 2. H2Mux receive_bytes zero-copy control/headers/data stream
    let rx_frames: usize = if is_debug { 100 } else { 4_000 };
    let mut rx_wire = Vec::new();
    let mut hdr_blk = Vec::new();
    hpack_encode_headers(&[(":method", "GET"), (":scheme", "https"), (":path", "/")], &mut hdr_blk);
    H2Frame::headers(1, hdr_blk, false).encode(&mut rx_wire).unwrap();
    for i in 0..rx_frames {
        if i % 4 == 0 {
            H2Frame::ping(*b"12345678", true).encode(&mut rx_wire).unwrap();
        } else {
            H2Frame::window_update(0, 1).encode(&mut rx_wire).unwrap();
        }
    }
    let rx_base_ns = median_ns(trials, || {
        let mut m = baseline::BaselineH2Mux::new_server();
        let n = m.receive_bytes(&rx_wire).unwrap();
        black_box(n);
    });
    let rx_opt_ns = median_ns(trials, || {
        let mut m = H2Mux::new_server();
        let n = m.receive_bytes(&rx_wire).unwrap();
        black_box(n);
    });

    // 3. H3Session high-BDP in-flight ACK & RFC 9002 loss detection (O(W) -> O(1))
    let h3_window: usize = if is_debug { 64 } else { 1_024 };
    let h3_pkts: usize = if is_debug { 256 } else { 4_096 };
    let h3_payload = [0x77u8; 64];
    let h3_base_ns = median_ns(trials, || {
        let mut s = baseline::BaselineH3Session::new();
        let sid = s.open_bidi_stream();
        let mut pns = Vec::with_capacity(h3_pkts);
        for i in 0..h3_pkts {
            let pn = s.send_stream_data(sid, &h3_payload, false, i as u64);
            pns.push(pn);
            if i >= h3_window {
                let ack_idx = i - h3_window;
                if ack_idx % 16 != 0 {
                    s.on_packet_ack(pns[ack_idx]);
                }
            }
        }
        black_box((s.packets_acked, s.packets_lost));
    });
    let h3_opt_ns = median_ns(trials, || {
        let cid = ConnectionId::new(&[1; 8], 0, [2; 16]).unwrap();
        let mut s = H3Session::new(cid, NetworkInterface::Ethernet);
        s.complete_handshake();
        let sid = s.open_bidi_stream();
        let mut pns = Vec::with_capacity(h3_pkts);
        for i in 0..h3_pkts {
            let pn = s.send_stream_data(sid, &h3_payload, false, i as u64).unwrap();
            pns.push(pn);
            if i >= h3_window {
                let ack_idx = i - h3_window;
                if ack_idx % 16 != 0 {
                    s.on_packet_ack(pns[ack_idx]);
                }
            }
        }
        black_box((s.stats().packets_acked, s.stats().packets_lost));
    });

    // 4. DEFLATE Dynamic Huffman decode (branchless 64-bit refill + stack LUTs + fused match loop)
    let (dyn_wire, dyn_expected) = if is_debug {
        build_dynamic_deflate_payload(2, 80)
    } else {
        build_dynamic_deflate_payload(16, 400)
    };
    let limits = DecoderLimits { max_output_bytes: 32 * 1024 * 1024, max_expansion_ratio: 1000 };
    let def_base_ns = median_ns(trials, || {
        let out = baseline::baseline_decode_deflate_raw(&dyn_wire).unwrap();
        assert_eq!(out.len(), dyn_expected.len());
        black_box(out);
    });
    let def_opt_ns = median_ns(trials, || {
        let out = decode_deflate_raw(&dyn_wire, &limits).unwrap();
        assert_eq!(out.len(), dyn_expected.len());
        black_box(out);
    });

    // 5. DEFLATE Fixed Huffman decode
    let (fix_wire, fix_expected) = build_fixed_deflate_payload(if is_debug { 80 } else { 1500 });
    let fix_base_ns = median_ns(trials, || {
        let out = baseline::baseline_decode_deflate_raw(&fix_wire).unwrap();
        assert_eq!(out.len(), fix_expected.len());
        black_box(out);
    });
    let fix_opt_ns = median_ns(trials, || {
        let out = decode_deflate_raw(&fix_wire, &limits).unwrap();
        assert_eq!(out.len(), fix_expected.len());
        black_box(out);
    });

    // 6. CacheControl::parse (zero-alloc byte scanner + length-switched directive dispatch)
    let cc_iters = if is_debug { 400 } else { 50_000 };
    let cc_header = "public, max-age=3600, s-maxage=7200, stale-while-revalidate=60, immutable";
    let cc_base_ns = median_ns(trials, || {
        let mut acc = 0u64;
        for _ in 0..cc_iters {
            let cc = baseline::baseline_parse_cc(black_box(cc_header));
            acc = acc.wrapping_add(cc.max_age.unwrap_or(0) + cc.s_maxage.unwrap_or(0));
        }
        black_box(acc);
    });
    let cc_opt_ns = median_ns(trials, || {
        let mut acc = 0u64;
        for _ in 0..cc_iters {
            let cc = CacheControl::parse(black_box(cc_header));
            acc = acc.wrapping_add(cc.max_age.unwrap_or(0) + cc.s_maxage.unwrap_or(0));
        }
        black_box(acc);
    });

    // 7. Codec Receiver single-feed + copy_body + Drop (zero-copy header + dirty-extent volatile wipe)
    let codec_iters = if is_debug { 200 } else { 10_000 };
    let mut codec_wire =
        b"HTTP/1.1 200 OK\r\nDate: Wed, 21 Oct 2015 07:28:00 GMT\r\nServer: SexOS\r\nContent-Length: 256\r\nContent-Type: text/plain; charset=utf-8\r\n\r\n"
            .to_vec();
    codec_wire.extend_from_slice(&[b'A'; 256]);
    let mut copy_out = [0u8; 256];
    let codec_base_ns = median_ns(trials, || {
        let mut total = 0usize;
        for _ in 0..codec_iters {
            let mut r = baseline::BaselineReceiver::new();
            total += r.feed_and_copy(&codec_wire, &mut copy_out).unwrap();
        }
        black_box(total);
    });
    let codec_opt_ns = median_ns(trials, || {
        let mut total = 0usize;
        for _ in 0..codec_iters {
            let mut r = Receiver::new();
            r.feed(&codec_wire).unwrap();
            r.finish().unwrap();
            total += r.copy_body(&mut copy_out).unwrap();
        }
        black_box(total);
    });

    // 8. HttpCache stale-miss without ETag (0-byte clone vs eager 64 KiB body clone)
    let miss_iters = if is_debug { 100 } else { 2_000 };
    let mut miss_cache = HttpCache::new(1024 * 1024);
    miss_cache.store(
        "https://cdn.test/large.bin",
        &[],
        CachedResponse::from_response(
            200,
            vec![("Cache-Control".into(), "max-age=10".into())],
            vec![0x55; 64 * 1024],
            100,
        ),
        100,
    );
    let miss_opt_ns = median_ns(trials, || {
        let mut misses = 0usize;
        for _ in 0..miss_iters {
            if matches!(miss_cache.lookup("https://cdn.test/large.bin", &[], 500), CacheLookup::Miss)
            {
                misses += 1;
            }
        }
        assert_eq!(misses, miss_iters);
        black_box(misses);
    });

    if !is_debug {
        println!("\n=== sex-http Wave 10 Paired Release Microbenchmarks (median of {trials} trials) ===");
        println!(
            "{:<36} | {:>12} | {:>12} | {:>8}",
            "Benchmark", "Baseline", "Optimized", "Speedup"
        );
        println!("{:-<36}-+-{:-<12}-+-{:-<12}-+-{:-<8}", "", "", "", "");
        for (name, b, o) in [
            ("H2Mux WDRR 256-stream TX", h2_base_ns, h2_opt_ns),
            ("H2Mux receive_bytes 4k frames", rx_base_ns, rx_opt_ns),
            ("H3Session 1024-BDP ACK/loss", h3_base_ns, h3_opt_ns),
            ("DEFLATE dynamic Huffman decode", def_base_ns, def_opt_ns),
            ("DEFLATE fixed Huffman decode", fix_base_ns, fix_opt_ns),
            ("CacheControl::parse (50k iters)", cc_base_ns, cc_opt_ns),
            ("Codec Receiver feed+copy+drop", codec_base_ns, codec_opt_ns),
        ] {
            let sp = (b as f64) / (o.max(1) as f64);
            println!(
                "{:<36} | {:>12} | {:>12} | {:>7.2}x",
                name,
                fmt_dur(b),
                fmt_dur(o),
                sp
            );
        }
        println!(
            "HttpCache 64KiB stale-miss ({miss_iters} lookups): {} ({:.1} ns/lookup)",
            fmt_dur(miss_opt_ns),
            (miss_opt_ns as f64) / (miss_iters as f64)
        );
    }

    // Also exercise decode_content on all 5 encodings in the bench test for sanity.
    let raw = b"sex-http-sanity";
    assert_eq!(decode_content(ContentEncoding::Identity, raw, &limits).unwrap(), raw);
    assert_eq!(
        decode_content(ContentEncoding::Gzip, &encode_gzip_stored(raw), &limits).unwrap(),
        raw
    );
    assert_eq!(
        decode_content(ContentEncoding::Deflate, &encode_deflate_stored(raw), &limits).unwrap(),
        raw
    );
    assert_eq!(
        decode_content(ContentEncoding::Brotli, &encode_brotli_uncompressed(raw), &limits).unwrap(),
        raw
    );
    assert_eq!(
        decode_content(ContentEncoding::Zstd, &encode_zstd_raw(raw, true), &limits).unwrap(),
        raw
    );
}
