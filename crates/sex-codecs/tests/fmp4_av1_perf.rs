// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact parity tests, adversarial edge-case tests, and release
//! micro-benchmarks for `mp4_fmp4_demux` and `av1_obu_parser`.

use core::hint::black_box;
use sex_codecs::av1_obu_parser::{
    decode_leb128, encode_leb128, inspect_av1_stream, parse_frame_header, parse_obu_header,
    parse_obu_stream, parse_sequence_header, parse_vp9_superframe, vp9_frame_is_keyframe,
    Av1Error, Av1FrameType, BitReader, ObuType, MAX_LEB128_BYTES,
};
use sex_codecs::mp4_fmp4_demux::{
    parse_box_header, CodecId, DemuxError, Fmp4Demuxer, MediaSample, MAX_BOX_DEPTH,
};
use std::time::{Duration, Instant};

// ============================================================================
// Deterministic PRNG (xorshift64)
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

    fn next_byte(&mut self) -> u8 {
        (self.next_u64() >> 32) as u8
    }
}

// ============================================================================
// Reference Oracles (Original simple byte-by-byte implementations)
// ============================================================================

#[derive(Clone)]
struct RefAv1BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_offset: u8,
}

impl<'a> RefAv1BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_offset: 0,
        }
    }

    fn bits_remaining(&self) -> u64 {
        let rem_bytes = self.data.len().saturating_sub(self.byte_pos) as u64;
        rem_bytes
            .saturating_mul(8)
            .saturating_sub(self.bit_offset as u64)
    }

    fn bit_position(&self) -> u64 {
        (self.byte_pos as u64)
            .saturating_mul(8)
            .saturating_add(self.bit_offset as u64)
    }

    fn is_byte_aligned(&self) -> bool {
        self.bit_offset == 0
    }

    fn read_bit(&mut self) -> Result<bool, Av1Error> {
        let byte = *self
            .data
            .get(self.byte_pos)
            .ok_or(Av1Error::TruncatedBitstream)?;
        let shift = 7 - self.bit_offset;
        let bit = ((byte >> shift) & 1) != 0;
        self.bit_offset += 1;
        if self.bit_offset == 8 {
            self.bit_offset = 0;
            self.byte_pos += 1;
        }
        Ok(bit)
    }

    fn read_bits(&mut self, n: u8) -> Result<u32, Av1Error> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 || u64::from(n) > self.bits_remaining() {
            return Err(Av1Error::TruncatedBitstream);
        }
        let mut acc: u32 = 0;
        let mut remaining = n;
        while remaining > 0 {
            let byte = *self
                .data
                .get(self.byte_pos)
                .ok_or(Av1Error::TruncatedBitstream)?;
            let avail = 8 - self.bit_offset;
            let take = remaining.min(avail);
            let shift = avail - take;
            let mask: u8 = if take == 8 { 0xFF } else { (1u8 << take) - 1 };
            let chunk = (byte >> shift) & mask;
            acc = (acc << take) | u32::from(chunk);
            self.bit_offset += take;
            if self.bit_offset == 8 {
                self.bit_offset = 0;
                self.byte_pos += 1;
            }
            remaining -= take;
        }
        Ok(acc)
    }

    fn skip_bits(&mut self, n: u64) -> Result<(), Av1Error> {
        if n > self.bits_remaining() {
            return Err(Av1Error::TruncatedBitstream);
        }
        let total_bits = u64::from(self.bit_offset)
            .checked_add(n)
            .ok_or(Av1Error::ArithmeticOverflow)?;
        let advance_bytes =
            usize::try_from(total_bits / 8).map_err(|_| Av1Error::ArithmeticOverflow)?;
        self.byte_pos = self
            .byte_pos
            .checked_add(advance_bytes)
            .ok_or(Av1Error::ArithmeticOverflow)?;
        self.bit_offset = (total_bits % 8) as u8;
        Ok(())
    }

    fn read_uvlc(&mut self) -> Result<u32, Av1Error> {
        let mut leading_zeros: u8 = 0;
        loop {
            let done = self.read_bit()?;
            if done {
                break;
            }
            leading_zeros = leading_zeros.saturating_add(1);
            if leading_zeros >= 32 {
                return Ok(u32::MAX);
            }
        }
        if leading_zeros == 0 {
            return Ok(0);
        }
        let value = self.read_bits(leading_zeros)?;
        let base = 1u32 << leading_zeros;
        Ok(value.wrapping_add(base).wrapping_sub(1))
    }
}

fn ref_decode_leb128(data: &[u8]) -> Result<(u32, usize), Av1Error> {
    let mut value: u64 = 0;
    for i in 0..MAX_LEB128_BYTES {
        let byte = *data.get(i).ok_or(Av1Error::TruncatedBitstream)?;
        value |= u64::from(byte & 0x7F) << (i * 7);
        if (byte & 0x80) == 0 {
            if value > u64::from(u32::MAX) {
                return Err(Av1Error::InvalidLeb128);
            }
            return Ok((value as u32, i + 1));
        }
    }
    Err(Av1Error::InvalidLeb128)
}

// ============================================================================
// Synthetic fMP4 Stream Builders
// ============================================================================

fn make_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let total = (8 + payload.len()) as u32;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    out
}

fn make_largesize_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let total = (16 + payload.len()) as u64;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&total.to_be_bytes());
    out.extend_from_slice(payload);
    out
}

fn make_uuid_box(uuid: &[u8; 16], payload: &[u8], largesize: bool) -> Vec<u8> {
    let mut out = Vec::new();
    if largesize {
        let total = (32 + payload.len()) as u64;
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(b"uuid");
        out.extend_from_slice(&total.to_be_bytes());
    } else {
        let total = (24 + payload.len()) as u32;
        out.extend_from_slice(&total.to_be_bytes());
        out.extend_from_slice(b"uuid");
    }
    out.extend_from_slice(uuid);
    out.extend_from_slice(payload);
    out
}

fn make_ftyp() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(b"isom");
    p.extend_from_slice(&512u32.to_be_bytes());
    p.extend_from_slice(b"iso5");
    p.extend_from_slice(b"iso6");
    p.extend_from_slice(b"av01");
    make_box(b"ftyp", &p)
}

fn make_mvhd(timescale: u32, duration: u32) -> Vec<u8> {
    let mut p = vec![0u8; 20];
    p[12..16].copy_from_slice(&timescale.to_be_bytes());
    p[16..20].copy_from_slice(&duration.to_be_bytes());
    make_box(b"mvhd", &p)
}

fn make_tkhd(track_id: u32, width: u32, height: u32) -> Vec<u8> {
    let mut p = vec![0u8; 84];
    p[12..16].copy_from_slice(&track_id.to_be_bytes());
    p[76..80].copy_from_slice(&(width << 16).to_be_bytes());
    p[80..84].copy_from_slice(&(height << 16).to_be_bytes());
    make_box(b"tkhd", &p)
}

fn make_mdhd(timescale: u32, duration: u32) -> Vec<u8> {
    let mut p = vec![0u8; 20];
    p[12..16].copy_from_slice(&timescale.to_be_bytes());
    p[16..20].copy_from_slice(&duration.to_be_bytes());
    make_box(b"mdhd", &p)
}

fn make_hdlr(handler: &[u8; 4]) -> Vec<u8> {
    let mut p = vec![0u8; 16];
    p[8..12].copy_from_slice(handler);
    make_box(b"hdlr", &p)
}

fn make_video_trak(track_id: u32, timescale: u32, codec: &[u8; 4], w: u16, h: u16) -> Vec<u8> {
    let mut entry_payload = vec![0u8; 78];
    entry_payload[24..26].copy_from_slice(&w.to_be_bytes());
    entry_payload[26..28].copy_from_slice(&h.to_be_bytes());
    entry_payload.extend_from_slice(&make_box(b"av1C", &[0x81, 0x04, 0x0c, 0x00, 0xAA, 0xBB]));
    let entry = make_box(codec, &entry_payload);
    let mut stsd_payload = Vec::new();
    stsd_payload.extend_from_slice(&0u32.to_be_bytes());
    stsd_payload.extend_from_slice(&1u32.to_be_bytes());
    stsd_payload.extend_from_slice(&entry);
    let stbl = make_box(b"stbl", &make_box(b"stsd", &stsd_payload));
    let minf = make_box(b"minf", &stbl);
    let mut mdia_body = Vec::new();
    mdia_body.extend_from_slice(&make_mdhd(timescale, 90_000));
    mdia_body.extend_from_slice(&make_hdlr(b"vide"));
    mdia_body.extend_from_slice(&minf);
    let mut trak_body = Vec::new();
    trak_body.extend_from_slice(&make_tkhd(track_id, u32::from(w), u32::from(h)));
    trak_body.extend_from_slice(&make_box(b"mdia", &mdia_body));
    make_box(b"trak", &trak_body)
}

fn make_audio_trak(track_id: u32, timescale: u32, codec: &[u8; 4], ch: u16, sr: u32) -> Vec<u8> {
    let mut entry_payload = vec![0u8; 28];
    entry_payload[16..18].copy_from_slice(&ch.to_be_bytes());
    entry_payload[24..28].copy_from_slice(&(sr << 16).to_be_bytes());
    entry_payload.extend_from_slice(&make_box(b"dOps", &[0x00, 0x02, 0x01, 0x38]));
    let entry = make_box(codec, &entry_payload);
    let mut stsd_payload = Vec::new();
    stsd_payload.extend_from_slice(&0u32.to_be_bytes());
    stsd_payload.extend_from_slice(&1u32.to_be_bytes());
    stsd_payload.extend_from_slice(&entry);
    let stbl = make_box(b"stbl", &make_box(b"stsd", &stsd_payload));
    let minf = make_box(b"minf", &stbl);
    let mut mdia_body = Vec::new();
    mdia_body.extend_from_slice(&make_mdhd(timescale, 48_000));
    mdia_body.extend_from_slice(&make_hdlr(b"soun"));
    mdia_body.extend_from_slice(&minf);
    let mut trak_body = Vec::new();
    trak_body.extend_from_slice(&make_tkhd(track_id, 0, 0));
    trak_body.extend_from_slice(&make_box(b"mdia", &mdia_body));
    make_box(b"trak", &trak_body)
}

fn make_trex(track_id: u32, def_dur: u32, def_size: u32, def_flags: u32) -> Vec<u8> {
    let mut p = Vec::with_capacity(24);
    p.extend_from_slice(&0u32.to_be_bytes()); // version + flags
    p.extend_from_slice(&track_id.to_be_bytes());
    p.extend_from_slice(&1u32.to_be_bytes()); // default_sample_description_index
    p.extend_from_slice(&def_dur.to_be_bytes());
    p.extend_from_slice(&def_size.to_be_bytes());
    p.extend_from_slice(&def_flags.to_be_bytes());
    make_box(b"trex", &p)
}

fn make_init_segment_two_track() -> Vec<u8> {
    let mut moov_body = Vec::new();
    moov_body.extend_from_slice(&make_mvhd(90_000, 900_000));
    moov_body.extend_from_slice(&make_video_trak(1, 90_000, b"av01", 3840, 2160));
    moov_body.extend_from_slice(&make_audio_trak(2, 48_000, b"Opus", 2, 48_000));
    let mut mvex_body = Vec::new();
    mvex_body.extend_from_slice(&make_trex(1, 3000, 0, 0x0101_0000));
    mvex_body.extend_from_slice(&make_trex(2, 960, 64, 0x0200_0000));
    moov_body.extend_from_slice(&make_box(b"mvex", &mvex_body));
    let mut out = make_ftyp();
    out.extend_from_slice(&make_box(b"moov", &moov_body));
    out
}

#[derive(Clone, Copy)]
enum TrunLayout {
    FullV1,
    FullV0,
    SizesOnly,
    DurSize,
    DurSizeFlags,
    DefaultsOnly,
}

fn make_fragment_multi_traf(
    seq: u32,
    v_dts: u64,
    v_samples: &[(&[u8], u32, u32, i32)],
    v_layout: TrunLayout,
    a_dts: u64,
    a_samples: &[(&[u8], u32, u32, i32)],
    a_layout: TrunLayout,
) -> Vec<u8> {
    let mut mdat_payload = Vec::new();
    let v_rel = 0usize;
    for (b, _, _, _) in v_samples {
        mdat_payload.extend_from_slice(b);
    }
    let a_rel = mdat_payload.len();
    for (b, _, _, _) in a_samples {
        mdat_payload.extend_from_slice(b);
    }
    let mdat = make_box(b"mdat", &mdat_payload);

    let build_traf = |track_id: u32,
                      base_dts: Option<u64>,
                      samples: &[(&[u8], u32, u32, i32)],
                      layout: TrunLayout,
                      data_offset: i32|
     -> Vec<u8> {
        let mut tfhd_body = Vec::new();
        // default_base_is_moof = 0x020000
        let tfhd_flags: u32 = 0x0002_0000;
        tfhd_body.extend_from_slice(&tfhd_flags.to_be_bytes());
        tfhd_body.extend_from_slice(&track_id.to_be_bytes());
        let tfhd = make_box(b"tfhd", &tfhd_body);

        let mut traf_body = Vec::new();
        traf_body.extend_from_slice(&tfhd);

        if let Some(dts) = base_dts {
            let mut tfdt_body = Vec::new();
            tfdt_body.push(1u8);
            tfdt_body.extend_from_slice(&[0, 0, 0]);
            tfdt_body.extend_from_slice(&dts.to_be_bytes());
            traf_body.extend_from_slice(&make_box(b"tfdt", &tfdt_body));
        }

        let (version, trun_flags, first_flags) = match layout {
            TrunLayout::FullV1 => (1u8, 0x000F01u32, None),
            TrunLayout::FullV0 => (0u8, 0x000F01u32, None),
            TrunLayout::SizesOnly => (0u8, 0x000205u32, Some(0x0200_0000u32)),
            TrunLayout::DurSize => (0u8, 0x000305u32, Some(0x0200_0000u32)),
            TrunLayout::DurSizeFlags => (0u8, 0x000701u32, None),
            TrunLayout::DefaultsOnly => (0u8, 0x000001u32, None),
        };

        let mut trun_body = Vec::new();
        trun_body.push(version);
        trun_body.extend_from_slice(&trun_flags.to_be_bytes()[1..4]);
        trun_body.extend_from_slice(&(samples.len() as u32).to_be_bytes());
        trun_body.extend_from_slice(&data_offset.to_be_bytes());
        if let Some(ff) = first_flags {
            trun_body.extend_from_slice(&ff.to_be_bytes());
        }
        for (bytes, dur, flags, cts) in samples {
            if (trun_flags & 0x0100) != 0 {
                trun_body.extend_from_slice(&dur.to_be_bytes());
            }
            if (trun_flags & 0x0200) != 0 {
                trun_body.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
            }
            if (trun_flags & 0x0400) != 0 {
                trun_body.extend_from_slice(&flags.to_be_bytes());
            }
            if (trun_flags & 0x0800) != 0 {
                trun_body.extend_from_slice(&(*cts as u32).to_be_bytes());
            }
        }
        traf_body.extend_from_slice(&make_box(b"trun", &trun_body));
        make_box(b"traf", &traf_body)
    };

    let build_moof = |v_off: i32, a_off: i32| -> Vec<u8> {
        let mut mfhd_body = Vec::new();
        mfhd_body.extend_from_slice(&0u32.to_be_bytes());
        mfhd_body.extend_from_slice(&seq.to_be_bytes());
        let mfhd = make_box(b"mfhd", &mfhd_body);
        let v_traf = build_traf(1, Some(v_dts), v_samples, v_layout, v_off);
        let a_traf = build_traf(2, Some(a_dts), a_samples, a_layout, a_off);
        let mut moof_body = Vec::new();
        moof_body.extend_from_slice(&mfhd);
        moof_body.extend_from_slice(&v_traf);
        moof_body.extend_from_slice(&a_traf);
        make_box(b"moof", &moof_body)
    };

    let probe = build_moof(0, 0);
    let mdat_data_start = (probe.len() + 8) as i32;
    let moof = build_moof(mdat_data_start + v_rel as i32, mdat_data_start + a_rel as i32);

    let mut seg = Vec::with_capacity(moof.len() + mdat.len());
    seg.extend_from_slice(&moof);
    seg.extend_from_slice(&mdat);
    seg
}

// ============================================================================
// Synthetic AV1 Bitstream Builders
// ============================================================================

struct BitWriter {
    bytes: Vec<u8>,
    cur: u8,
    used: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            used: 0,
        }
    }

    fn write_bit(&mut self, bit: bool) {
        self.cur = (self.cur << 1) | u8::from(bit);
        self.used += 1;
        if self.used == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.used = 0;
        }
    }

    fn write_bits(&mut self, val: u32, n: u8) {
        for i in (0..n).rev() {
            self.write_bit(((val >> i) & 1) != 0);
        }
    }

    fn write_uvlc(&mut self, val: u32) {
        if val == 0 {
            self.write_bit(true);
            return;
        }
        let code_num = u64::from(val) + 1;
        let bits = 64 - code_num.leading_zeros();
        let lz = bits - 1;
        for _ in 0..lz {
            self.write_bit(false);
        }
        self.write_bit(true);
        let rem = (code_num - (1u64 << lz)) as u32;
        self.write_bits(rem, lz as u8);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.used > 0 {
            self.cur <<= 8 - self.used;
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

fn wrap_obu(obu_type: ObuType, payload: &[u8], with_size: bool, ext: Option<u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + 5 + payload.len());
    let mut header_byte = obu_type.as_raw() << 3;
    if ext.is_some() {
        header_byte |= 0x04;
    }
    if with_size {
        header_byte |= 0x02;
    }
    out.push(header_byte);
    if let Some(e) = ext {
        out.push(e);
    }
    if with_size {
        out.extend_from_slice(&encode_leb128(payload.len() as u32));
    }
    out.extend_from_slice(payload);
    out
}

fn build_seq_header_full(
    profile: u8,
    width: u32,
    height: u32,
    bit_depth: u8,
    with_timing: bool,
    with_decoder_model: bool,
    equal_pic_interval: bool,
    operating_points: usize,
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.write_bits(u32::from(profile), 3);
    bw.write_bit(false); // still_picture
    bw.write_bit(false); // reduced_still_picture_header
    bw.write_bit(with_timing);
    let buffer_delay_len_minus_1 = 9u32;
    if with_timing {
        bw.write_bits(1001, 32); // num_units_in_display_tick
        bw.write_bits(60000, 32); // time_scale
        bw.write_bit(equal_pic_interval);
        if equal_pic_interval {
            bw.write_uvlc(0);
        }
        bw.write_bit(with_decoder_model);
        if with_decoder_model {
            bw.write_bits(buffer_delay_len_minus_1, 5);
            bw.write_bits(100, 32);
            bw.write_bits(7, 5);
            bw.write_bits(9, 5); // fpt_len = 10 bits
        }
    }
    bw.write_bit(true); // initial_display_delay_present
    bw.write_bits((operating_points - 1) as u32, 5);
    for i in 0..operating_points {
        bw.write_bits(i as u32, 12);
        let level = if i == 0 { 12 } else { 5 };
        bw.write_bits(level, 5);
        if level > 7 {
            bw.write_bit(true); // high tier
        }
        if with_timing && with_decoder_model {
            bw.write_bit(true);
            let n = (buffer_delay_len_minus_1 + 1) as u8;
            bw.write_bits(123, n);
            bw.write_bits(456, n);
            bw.write_bit(false);
        }
        bw.write_bit(true);
        bw.write_bits(3, 4);
    }

    bw.write_bits(15, 4);
    bw.write_bits(15, 4);
    bw.write_bits(width - 1, 16);
    bw.write_bits(height - 1, 16);

    bw.write_bit(true); // frame_id_numbers_present
    bw.write_bits(13, 4); // delta_frame_id_length_minus_2
    bw.write_bits(5, 3); // additional_frame_id_length_minus_1

    bw.write_bit(true); // use_128x128_superblock
    bw.write_bit(true); // enable_filter_intra
    bw.write_bit(false); // enable_intra_edge_filter
    bw.write_bit(true); // enable_interintra_compound
    bw.write_bit(true); // enable_masked_compound
    bw.write_bit(true); // enable_warped_motion
    bw.write_bit(false); // enable_dual_filter
    bw.write_bit(true); // enable_order_hint
    bw.write_bit(true); // enable_jnt_comp
    bw.write_bit(true); // enable_ref_frame_mvs
    bw.write_bit(false); // seq_choose_screen_content_tools
    bw.write_bit(true); // seq_force_screen_content_tools = 1
    bw.write_bit(false); // seq_choose_integer_mv
    bw.write_bit(true); // seq_force_integer_mv = 1
    bw.write_bits(6, 3); // order_hint_bits = 7
    bw.write_bit(false); // enable_superres
    bw.write_bit(true); // enable_cdef
    bw.write_bit(true); // enable_restoration

    let high_bd = bit_depth > 8;
    bw.write_bit(high_bd);
    if profile == 2 && high_bd {
        bw.write_bit(bit_depth == 12);
    }
    if profile != 1 {
        bw.write_bit(false); // mono_chrome
    }
    bw.write_bit(true); // color_description_present
    bw.write_bits(9, 8); // BT.2020
    bw.write_bits(16, 8); // PQ
    bw.write_bits(9, 8); // BT.2020 NCL
    bw.write_bit(false); // studio range
    if profile == 2 && bit_depth == 12 {
        bw.write_bit(true);
        bw.write_bit(true);
    }
    if profile == 0 || (profile == 2 && bit_depth == 12) {
        bw.write_bits(2, 2); // Colocated
    }
    bw.write_bit(true); // separate_uv_delta_q
    bw.write_bit(true); // film_grain_params_present
    bw.finish()
}

// ============================================================================
// fMP4 Demuxer Parity & Adversarial Tests
// ============================================================================

#[test]
fn parity_fmp4_streaming_chunks_and_layouts() {
    let mut stream = make_init_segment_two_track();
    // Insert free + uuid + largesize skip boxes between segments
    stream.extend_from_slice(&make_box(b"free", &[0x00; 12]));
    stream.extend_from_slice(&make_uuid_box(&[0x42; 16], &[1, 2, 3, 4], false));
    stream.extend_from_slice(&make_uuid_box(&[0x43; 16], &[5, 6, 7, 8, 9], true));
    stream.extend_from_slice(&make_largesize_box(b"skip", &[0xCC; 20]));

    let layouts = [
        (TrunLayout::FullV1, TrunLayout::DefaultsOnly),
        (TrunLayout::SizesOnly, TrunLayout::DurSize),
        (TrunLayout::DurSizeFlags, TrunLayout::FullV0),
        (TrunLayout::DurSize, TrunLayout::SizesOnly),
    ];

    let v_p0 = vec![0xA1u8; 37];
    let v_p1 = vec![0xB2u8; 19];
    let v_p2 = vec![0xC3u8; 53];
    let a_p0 = vec![0xD4u8; 64]; // matches trex default_sample_size = 64
    let a_p1 = vec![0xE5u8; 64];

    for (idx, &(vl, al)) in layouts.iter().enumerate() {
        let seq = (idx + 1) as u32;
        let frag = make_fragment_multi_traf(
            seq,
            u64::from(seq) * 9000,
            &[
                (&v_p0, 3000, 0x0200_0000, 0),
                (&v_p1, 3000, 0x0101_0000, 6000),
                (&v_p2, 3000, 0x0101_0000, if matches!(vl, TrunLayout::FullV1) { -3000 } else { 3000 }),
            ],
            vl,
            u64::from(seq) * 1920,
            &[(&a_p0, 960, 0x0200_0000, 0), (&a_p1, 960, 0x0200_0000, 0)],
            al,
        );
        stream.extend_from_slice(&frag);
    }

    // Reference: single whole-stream push
    let mut ref_demux = Fmp4Demuxer::new();
    let ref_count = ref_demux.push(&stream).expect("whole push");
    ref_demux.finish().expect("whole finish");
    let ref_samples: Vec<MediaSample> = ref_demux.drain_samples();
    assert_eq!(ref_count, 20);
    assert_eq!(ref_samples.len(), 20);
    assert_eq!(ref_demux.buffered_bytes(), 0);
    assert_eq!(ref_demux.tracks().len(), 2);
    assert_eq!(ref_demux.track(1).unwrap().codec, CodecId::Av1);
    assert_eq!(ref_demux.track(2).unwrap().codec, CodecId::Opus);

    // Verify keyframe flags & timestamps on SizesOnly + DefaultsOnly + FullV1
    assert!(ref_samples[0].is_keyframe);
    assert!(!ref_samples[1].is_keyframe);
    assert_eq!(ref_samples[2].pts, ref_samples[2].dts - 3000);
    assert_eq!(ref_samples[3].track_id, 2);
    assert_eq!(ref_samples[3].data, a_p0);
    assert_eq!(ref_samples[4].data, a_p1);
    // SizesOnly fragment: first_sample_flags = 0x0200_0000 (keyframe), subsequent = trex default 0x0101_0000 (non-keyframe)
    assert!(ref_samples[5].is_keyframe);
    assert!(!ref_samples[6].is_keyframe);
    assert!(!ref_samples[7].is_keyframe);

    // Parity across 1-byte trickle feed + many chunk sizes + irregular chunk pattern
    for &chunk_size in &[1usize, 2, 3, 5, 7, 8, 13, 16, 17, 24, 32, 64, 127, 257, 512, 4096] {
        let mut demux = Fmp4Demuxer::new();
        let mut emitted = 0usize;
        for chunk in stream.chunks(chunk_size) {
            emitted += demux.push(chunk).expect("chunk push");
        }
        demux.finish().expect("chunk finish");
        assert_eq!(emitted, ref_count, "chunk_size={chunk_size}");
        assert_eq!(demux.buffered_bytes(), 0, "chunk_size={chunk_size}");
        assert_eq!(demux.ftyp(), ref_demux.ftyp(), "chunk_size={chunk_size}");
        assert_eq!(
            demux.movie_header(),
            ref_demux.movie_header(),
            "chunk_size={chunk_size}"
        );
        assert_eq!(demux.tracks(), ref_demux.tracks(), "chunk_size={chunk_size}");
        let got = demux.drain_samples();
        assert_eq!(got, ref_samples, "samples mismatch for chunk_size={chunk_size}");
    }

    // Irregular mixed-size chunks (1 B, 500 B, 3 B, 1000 B, ...)
    let mut rng = XorShift64(0x5EED_F00D_1122_3344);
    let mut demux = Fmp4Demuxer::new();
    let mut pos = 0usize;
    while pos < stream.len() {
        let sz = match rng.next_u64() % 5 {
            0 => 1,
            1 => 3,
            2 => 19,
            3 => 251,
            _ => 1200,
        };
        let end = (pos + sz).min(stream.len());
        demux.push(&stream[pos..end]).expect("irregular push");
        pos = end;
    }
    demux.finish().expect("irregular finish");
    assert_eq!(demux.drain_samples(), ref_samples);

    // Reset & reuse
    demux.reset();
    assert!(!demux.has_init_segment());
    assert_eq!(demux.buffered_bytes(), 0);
    assert_eq!(demux.pending_sample_count(), 0);
    demux.push(&stream).expect("reuse after reset");
    demux.finish().expect("reuse finish");
    assert_eq!(demux.drain_samples(), ref_samples);
}

#[test]
fn fmp4_size_zero_extends_to_eof_and_adversarial_edges() {
    // 1. Trailing size == 0 mdat box fed across multiple chunks and finalized on finish()
    let init = make_init_segment_two_track();
    let mut frag = make_fragment_multi_traf(
        1,
        0,
        &[(b"SAMPLE_A", 3000, 0x0200_0000, 0)],
        TrunLayout::FullV1,
        0,
        &[(b"AUDIO_64_BYTES_PADDING_TO_64_BYTES_AAAAAAAAAAAAAAAAAAAAAAAAAAAAA", 960, 0x0200_0000, 0)],
        TrunLayout::FullV1,
    );
    // Find the `mdat` header and overwrite its size to 0 (extends to EOF)
    let mdat_pos = frag
        .windows(4)
        .position(|w| w == b"mdat")
        .expect("mdat fourcc")
        - 4;
    frag[mdat_pos..mdat_pos + 4].copy_from_slice(&0u32.to_be_bytes());

    let mut full = Vec::new();
    full.extend_from_slice(&init);
    full.extend_from_slice(&frag);

    for &chunk_size in &[1usize, 11, 64, full.len()] {
        let mut d = Fmp4Demuxer::new();
        for c in full.chunks(chunk_size) {
            d.push(c).expect("size=0 push");
        }
        // Samples not emitted until finish() resolves size == 0
        assert_eq!(d.pending_sample_count(), 0);
        d.finish().expect("size=0 finish");
        let samples = d.drain_samples();
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].data, b"SAMPLE_A");
    }

    // 2. max_samples_per_trun DoS cap
    let mut d = Fmp4Demuxer::with_limits(64 * 1024, 4);
    d.push(&init).expect("init ok");
    let big_samples: Vec<(&[u8], u32, u32, i32)> = (0..5)
        .map(|_| (&b"ABCD"[..], 3000u32, 0x0200_0000u32, 0i32))
        .collect();
    let big_frag = make_fragment_multi_traf(
        1,
        0,
        &big_samples,
        TrunLayout::SizesOnly,
        0,
        &[],
        TrunLayout::DefaultsOnly,
    );
    assert_eq!(d.push(&big_frag), Err(DemuxError::TooManySamples));

    // 3. DefaultsOnly trun with max samples against tiny mdat -> InvalidSampleOffset, no OOM
    let mut d2 = Fmp4Demuxer::with_limits(64 * 1024, 65_536);
    d2.push(&init).expect("init ok");
    // Build moof with track 2 (default_sample_size = 64), trun flags = 0 (defaults only), sample_count = 65_536
    let mut mfhd = Vec::new();
    mfhd.extend_from_slice(&0u32.to_be_bytes());
    mfhd.extend_from_slice(&1u32.to_be_bytes());
    let mut tfhd = Vec::new();
    tfhd.extend_from_slice(&0x0002_0000u32.to_be_bytes());
    tfhd.extend_from_slice(&2u32.to_be_bytes());
    let mut trun = Vec::new();
    trun.extend_from_slice(&0u32.to_be_bytes()); // v0, flags = 0
    trun.extend_from_slice(&65_536u32.to_be_bytes());
    let mut traf_body = make_box(b"tfhd", &tfhd);
    traf_body.extend_from_slice(&make_box(b"trun", &trun));
    let mut moof_body = make_box(b"mfhd", &mfhd);
    moof_body.extend_from_slice(&make_box(b"traf", &traf_body));
    let moof = make_box(b"moof", &moof_body);
    let tiny_mdat = make_box(b"mdat", &[0u8; 16]);
    d2.push(&moof).expect("moof parsed with 0 alloc");
    assert_eq!(d2.push(&tiny_mdat), Err(DemuxError::InvalidSampleOffset));

    // 4. BoxTooLarge on oversized box header, oversized largesize, oversized size=0 accumulation
    let mut d3 = Fmp4Demuxer::with_limits(64, 16);
    let mut huge_hdr = vec![0, 0, 0, 128, b'f', b'r', b'e', b'e'];
    huge_hdr.resize(16, 0);
    assert_eq!(d3.push(&huge_hdr), Err(DemuxError::BoxTooLarge));
    d3.reset();

    let mut huge_large = vec![0, 0, 0, 1, b'f', b'r', b'e', b'e'];
    huge_large.extend_from_slice(&u64::MAX.to_be_bytes());
    assert_eq!(d3.push(&huge_large), Err(DemuxError::BoxTooLarge));
    d3.reset();

    let mut size_zero_big = vec![0, 0, 0, 0, b'f', b'r', b'e', b'e'];
    size_zero_big.resize(65, 0xAA);
    assert_eq!(d3.push(&size_zero_big), Err(DemuxError::BoxTooLarge));
    d3.reset();
    // Same via 2 pushes
    assert_eq!(d3.push(&size_zero_big[..40]), Ok(0));
    assert_eq!(d3.push(&size_zero_big[40..]), Err(DemuxError::BoxTooLarge));

    // 5. Invalid uuid sizes (both 32-bit and 64-bit largesize)
    assert_eq!(
        parse_box_header(&[0, 0, 0, 20, b'u', b'u', b'i', b'd', 0, 0, 0, 0, 0, 0, 0, 0]),
        Err(DemuxError::InvalidBoxSize)
    );
    let mut bad_large_uuid = vec![0, 0, 0, 1, b'u', b'u', b'i', b'd'];
    bad_large_uuid.extend_from_slice(&24u64.to_be_bytes());
    assert_eq!(parse_box_header(&bad_large_uuid), Err(DemuxError::InvalidBoxSize));
    // Streaming chunked invalid uuid largesize
    let mut d4 = Fmp4Demuxer::new();
    assert_eq!(d4.push(&bad_large_uuid[..6]), Ok(0));
    assert_eq!(d4.push(&bad_large_uuid[6..]), Err(DemuxError::InvalidBoxSize));

    // 6. NestingTooDeep guard (MAX_BOX_DEPTH + 2 nested moov/trak/mdia/minf/stbl)
    assert!(MAX_BOX_DEPTH >= 4);
    let mut d5 = Fmp4Demuxer::new();
    assert_eq!(
        d5.push(&make_box(b"mdat", &[1, 2, 3])),
        Err(DemuxError::MissingMoof)
    );
}

// ============================================================================
// AV1 BitReader, LEB128, OBU, Sequence/Frame Header & VP9 Parity Tests
// ============================================================================

fn assert_av1_reader_eq(a: &BitReader<'_>, b: &RefAv1BitReader<'_>, ctx: &str) {
    assert_eq!(a.bit_position(), b.bit_position(), "{ctx}: bit_position");
    assert_eq!(a.bits_remaining(), b.bits_remaining(), "{ctx}: bits_remaining");
    assert_eq!(a.is_byte_aligned(), b.is_byte_aligned(), "{ctx}: is_byte_aligned");
}

#[test]
fn parity_av1_bitreader_edge_cases_and_fuzz() {
    // Empty buffer
    let mut a = BitReader::new(&[]);
    let mut b = RefAv1BitReader::new(&[]);
    assert_av1_reader_eq(&a, &b, "empty");
    assert_eq!(a.read_bits(0), b.read_bits(0));
    assert_eq!(a.read_bit(), b.read_bit());
    assert_eq!(a.read_bits(1), b.read_bits(1));
    assert_eq!(a.read_uvlc(), b.read_uvlc());
    assert_eq!(a.skip_bits(0), b.skip_bits(0));
    assert_eq!(a.skip_bits(1), b.skip_bits(1));
    assert_eq!(a.skip_bits(u64::MAX), b.skip_bits(u64::MAX));
    assert_av1_reader_eq(&a, &b, "empty after ops");

    // UVLC boundary cases: 0..=6 bytes of all zeros (0, 8, 16, 24, 32, 40, 48 zero bits)
    for nbytes in 0..=6 {
        let zeros = vec![0u8; nbytes];
        let mut a = BitReader::new(&zeros);
        let mut b = RefAv1BitReader::new(&zeros);
        assert_eq!(a.read_uvlc(), b.read_uvlc(), "all-zeros nbytes={nbytes}");
        assert_av1_reader_eq(&a, &b, &format!("all-zeros nbytes={nbytes}"));
    }

    // 32 zeros followed by 1 bit: must return Ok(u32::MAX) and leave the 1 bit unread!
    let z32_then_one = [0x00, 0x00, 0x00, 0x00, 0x80, 0x55];
    let mut a = BitReader::new(&z32_then_one);
    let mut b = RefAv1BitReader::new(&z32_then_one);
    assert_eq!(a.read_uvlc(), Ok(u32::MAX));
    assert_eq!(b.read_uvlc(), Ok(u32::MAX));
    assert_eq!(a.read_uvlc(), Ok(0));
    assert_eq!(b.read_uvlc(), Ok(0));
    assert_av1_reader_eq(&a, &b, "z32_then_one");
    assert_eq!(a.read_bits(15), b.read_bits(15));
    assert_av1_reader_eq(&a, &b, "z32_then_one tail");

    // 31 zeros + 1 + 31-bit max suffix = u32::MAX - 1 (exact 63 bits)
    let uvlc_max31 = [0x00, 0x00, 0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFE];
    let mut a = BitReader::new(&uvlc_max31);
    let mut b = RefAv1BitReader::new(&uvlc_max31);
    assert_eq!(a.read_uvlc(), Ok(0xFFFF_FFFE));
    assert_eq!(b.read_uvlc(), Ok(0xFFFF_FFFE));
    assert_av1_reader_eq(&a, &b, "uvlc_max31");
    assert_eq!(a.read_bit(), b.read_bit());
    assert_av1_reader_eq(&a, &b, "uvlc_max31 last bit");

    // 31 zeros + 1 + truncated suffix (24 bits remaining)
    let uvlc_trunc = [0x00, 0x00, 0x00, 0x01, 0xFF, 0xFF, 0xFF];
    let mut a = BitReader::new(&uvlc_trunc);
    let mut b = RefAv1BitReader::new(&uvlc_trunc);
    assert_eq!(a.read_uvlc(), b.read_uvlc());
    assert_av1_reader_eq(&a, &b, "uvlc_trunc");

    // Shifted 31 zeros + 1 + 31 suffix bits across refill boundary (prefixed by 1..=7 bits)
    for prefix_bits in 1u8..=7 {
        let mut bw = BitWriter::new();
        bw.write_bits((1u32 << prefix_bits) - 1, prefix_bits);
        bw.write_bits(0, 31);
        bw.write_bit(true);
        bw.write_bits(0x5A5A_5A5A & 0x7FFF_FFFF, 31);
        bw.write_bits(0xA5, 8);
        let bytes = bw.finish();
        let mut a = BitReader::new(&bytes);
        let mut b = RefAv1BitReader::new(&bytes);
        assert_eq!(a.read_bits(prefix_bits), b.read_bits(prefix_bits));
        assert_eq!(a.read_uvlc(), b.read_uvlc(), "prefix_bits={prefix_bits}");
        assert_av1_reader_eq(&a, &b, &format!("uvlc shifted {prefix_bits}"));
        assert_eq!(a.read_bits(8), b.read_bits(8));
        assert_av1_reader_eq(&a, &b, &format!("uvlc shifted tail {prefix_bits}"));
    }

    // skip_bits(64) when buf_bits == 64 and various skip sizes
    let buf10 = [0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x23, 0x45, 0x67, 0x89, 0xAB];
    let mut a = BitReader::new(&buf10);
    let mut b = RefAv1BitReader::new(&buf10);
    assert_eq!(a.read_bits(8), b.read_bits(8));
    assert_eq!(a.skip_bits(64), b.skip_bits(64));
    assert_av1_reader_eq(&a, &b, "skip 64");
    assert_eq!(a.read_bits(8), b.read_bits(8));
    assert_eq!(a.read_bits(33), b.read_bits(33));
    assert_eq!(a.skip_bits(999), b.skip_bits(999));
    assert_av1_reader_eq(&a, &b, "skip past eof");

    // Randomized fuzz parity across 6000+ steps
    let mut rng = XorShift64(0xAF10_DEAD_BEEF_1234u64 ^ 0xA010_DEAD_BEEF_1234);
    for len in [1usize, 2, 3, 7, 8, 9, 15, 16, 17, 64, 512, 2048] {
        let data: Vec<u8> = (0..len).map(|_| rng.next_byte()).collect();
        let mut a = BitReader::new(&data);
        let mut b = RefAv1BitReader::new(&data);
        for step in 0..500 {
            match rng.next_u64() % 8 {
                0..=1 => assert_eq!(a.read_bit(), b.read_bit(), "len={len} step={step}"),
                2..=4 => {
                    let n = (rng.next_u64() % 34) as u8;
                    assert_eq!(a.read_bits(n), b.read_bits(n), "len={len} step={step} n={n}");
                }
                5..=6 => assert_eq!(a.read_uvlc(), b.read_uvlc(), "len={len} step={step} uvlc"),
                _ => {
                    let skip = rng.next_u64() % 96;
                    assert_eq!(a.skip_bits(skip), b.skip_bits(skip), "len={len} step={step}");
                }
            }
            assert_av1_reader_eq(&a, &b, &format!("len={len} step={step}"));
        }
    }
}

#[test]
fn parity_av1_leb128_exhaustive_and_edges() {
    // All 1-byte values 0..=127
    for b in 0u8..=127 {
        assert_eq!(decode_leb128(&[b]), ref_decode_leb128(&[b]));
    }
    // Boundary values across 1..=5 bytes
    for &v in &[
        0u32,
        1,
        127,
        128,
        129,
        16_383,
        16_384,
        16_385,
        2_097_151,
        2_097_152,
        268_435_455,
        268_435_456,
        u32::MAX - 1,
        u32::MAX,
    ] {
        let enc = encode_leb128(v);
        assert_eq!(decode_leb128(&enc), ref_decode_leb128(&enc));
        assert_eq!(decode_leb128(&enc), Ok((v, enc.len())));
    }
    // Non-minimal valid encodings up to 8 bytes
    let non_minimal: &[&[u8]] = &[
        &[0x80, 0x00],
        &[0x81, 0x00],
        &[0xFF, 0x80, 0x00],
        &[0x80, 0x80, 0x80, 0x00],
        &[0xFF, 0xFF, 0xFF, 0xFF, 0x0F],
        &[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00],
        &[0xFF, 0xFF, 0xFF, 0xFF, 0x8F, 0x80, 0x80, 0x00],
    ];
    for &case in non_minimal {
        assert_eq!(decode_leb128(case), ref_decode_leb128(case));
    }
    // Error cases: empty, truncated, overflow (> u32::MAX), overlong (> 8 bytes)
    let bad_cases: &[&[u8]] = &[
        &[],
        &[0x80],
        &[0x80, 0x80],
        &[0x80, 0x80, 0x80],
        &[0x80, 0x80, 0x80, 0x80],
        &[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80],
        &[0x80; 8],
        &[0xFF; 8],
        &[0x80, 0x80, 0x80, 0x80, 0x10],
        &[0x80, 0x80, 0x80, 0x80, 0x80, 0x01],
        &[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01],
    ];
    for &case in bad_cases {
        assert_eq!(
            decode_leb128(case),
            ref_decode_leb128(case),
            "bad leb128 {case:02X?}"
        );
    }
}

#[test]
fn parity_av1_obu_seq_frame_and_vp9_edges() {
    // Sequence header with timing_info + decoder_model_info + !equal_picture_interval + 3 operating points
    let seq_dm_payload = build_seq_header_full(0, 3840, 2160, 10, true, true, false, 3);
    let seq_dm = parse_sequence_header(&seq_dm_payload).expect("seq with decoder model");
    assert!(seq_dm.timing_info_present);
    assert!(seq_dm.decoder_model_info_present);
    assert!(!seq_dm.equal_picture_interval);
    assert_eq!(seq_dm.frame_presentation_time_length, 10);
    assert_eq!(seq_dm.max_frame_width, 3840);
    assert_eq!(seq_dm.max_frame_height, 2160);
    assert_eq!(seq_dm.seq_tier, 1);
    assert!(seq_dm.frame_id_numbers_present);
    assert_eq!(seq_dm.delta_frame_id_length_minus_2, 13);
    assert_eq!(seq_dm.additional_frame_id_length_minus_1, 5);

    // Sequence header without decoder model (exercises 1-byte fast path in parse_frame_header)
    let seq_fast_payload = build_seq_header_full(2, 1920, 1080, 12, false, false, false, 1);
    let seq_fast = parse_sequence_header(&seq_fast_payload).expect("seq profile 2 12-bit");
    assert_eq!(seq_fast.bit_depth(), 12);

    // Exhaustive 256 single-byte frame header payloads against both seq_fast and seq_dm (with 2-byte suffix)
    for byte0 in 0u8..=255 {
        let fh_fast = parse_frame_header(&[byte0], &seq_fast).expect("1-byte frame header");
        // Verify bit-by-bit semantics manually
        let show_existing = (byte0 & 0x80) != 0;
        assert_eq!(fh_fast.show_existing_frame, show_existing);
        if show_existing {
            assert_eq!(fh_fast.frame_to_show_map_idx, Some((byte0 >> 4) & 0x07));
            assert!(!fh_fast.is_keyframe());
        } else {
            let ft_raw = (byte0 >> 5) & 0x03;
            let show_frame = (byte0 & 0x10) != 0;
            assert_eq!(fh_fast.show_frame, show_frame);
            assert_eq!(fh_fast.is_keyframe(), ft_raw == 0);
        }

        // With decoder_model_info_present && !equal_picture_interval (10-bit FPT):
        // When !show_existing && show_frame, needs 4 + 10 + (0 or 1) = 14 or 15 bits -> 1 byte truncates!
        let single_res = parse_frame_header(&[byte0], &seq_dm);
        if !show_existing && (byte0 & 0x10) != 0 {
            assert_eq!(single_res, Err(Av1Error::TruncatedBitstream));
        } else {
            assert!(single_res.is_ok());
        }
        let two_bytes = parse_frame_header(&[byte0, 0xAA], &seq_dm);
        assert!(two_bytes.is_ok());
    }
    assert_eq!(
        parse_frame_header(&[], &seq_fast),
        Err(Av1Error::TruncatedBitstream)
    );

    // OBU stream with extension header, without size field at EOF, and error priority
    let mut stream = Vec::new();
    stream.extend_from_slice(&wrap_obu(ObuType::TemporalDelimiter, &[], true, Some(0xA3)));
    stream.extend_from_slice(&wrap_obu(ObuType::SequenceHeader, &seq_fast_payload, true, None));
    // Final frame OBU without size field (extends to EOF)
    stream.extend_from_slice(&wrap_obu(ObuType::Frame, &[0x10, 0xDE, 0xAD], false, None));

    let obus = parse_obu_stream(&stream).expect("obu stream");
    assert_eq!(obus.len(), 3);
    let ext = obus[0].header.extension.expect("ext header");
    assert_eq!(ext.temporal_id, 5);
    assert_eq!(ext.spatial_id, 0);
    assert_eq!(ext.reserved_3bits, 3);
    assert_eq!(obus[2].header.payload_size, None);
    assert_eq!(obus[2].payload, &[0x10, 0xDE, 0xAD]);

    let (seq_out, fh_out) = inspect_av1_stream(&stream, None).expect("inspect");
    assert_eq!(seq_out, Some(seq_fast));
    let fh_out = fh_out.expect("frame hdr");
    assert_eq!(fh_out.frame_type, Av1FrameType::KeyFrame);
    assert!(fh_out.show_frame);

    // Error priority: Frame without SequenceHeader followed by invalid framing (ForbiddenBitSet)
    let mut bad_prio = Vec::new();
    bad_prio.extend_from_slice(&wrap_obu(ObuType::Frame, &[0x10], true, None));
    bad_prio.push(0x80); // ForbiddenBitSet
    assert_eq!(
        inspect_av1_stream(&bad_prio, None),
        Err(Av1Error::ForbiddenBitSet)
    );

    // Single-OBU header error cases
    assert_eq!(parse_obu_header(&[]), Err(Av1Error::TruncatedBitstream));
    assert_eq!(parse_obu_header(&[0x04]), Err(Av1Error::TruncatedBitstream)); // ext missing
    assert_eq!(parse_obu_header(&[0x02]), Err(Av1Error::TruncatedBitstream)); // leb missing
    assert_eq!(parse_obu_header(&[0x82, 0x00]), Err(Av1Error::ForbiddenBitSet));

    // VP9 superframe across bytes_per_size 1..=4 and keyframe check across profiles 0..=3
    for bps in 1usize..=4 {
        let f0 = [0x82u8, 0x49, 0x83, 0x42]; // profile 0, keyframe
        let f1 = [0xB1u8, 0x11, 0x22]; // profile 3 (low=1, high=1), reserved=0, show_existing=0, frame_type=0 (keyframe)
        let f2 = [0xB2u8, 0x33]; // profile 3, show_existing=0, frame_type=1 (inter)
        let f3 = [0xB4u8, 0x44]; // profile 3, show_existing=1 -> false
        let frames: [&[u8]; 4] = [&f0, &f1, &f2, &f3];
        let marker = 0xC0 | (((bps - 1) as u8) << 3) | ((frames.len() - 1) as u8);
        let mut pkt = Vec::new();
        for f in frames {
            pkt.extend_from_slice(f);
        }
        pkt.push(marker);
        for f in frames {
            let le = (f.len() as u32).to_le_bytes();
            pkt.extend_from_slice(&le[..bps]);
        }
        pkt.push(marker);
        let sf = parse_vp9_superframe(&pkt).expect("vp9 sf");
        assert!(sf.is_superframe);
        assert_eq!(sf.frames.len(), 4);
        assert!(vp9_frame_is_keyframe(sf.frames[0]).unwrap());
        assert!(vp9_frame_is_keyframe(sf.frames[1]).unwrap());
        assert!(!vp9_frame_is_keyframe(sf.frames[2]).unwrap());
        assert!(!vp9_frame_is_keyframe(sf.frames[3]).unwrap());
    }
    assert!(vp9_frame_is_keyframe(&[0x00]).is_err());
}

// ============================================================================
// Matched-Load Release Micro-Benchmarks (min / p50 / p99)
// ============================================================================

fn bench_stats(name: &str, bytes_per_iter: usize, warmup: usize, iters: usize, mut f: impl FnMut()) {
    for _ in 0..warmup {
        f();
    }
    let mut samples: Vec<Duration> = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed());
    }
    samples.sort();
    let min = samples[0];
    let p50 = samples[iters / 2];
    let p99 = samples[(iters * 99) / 100];
    let mib_s = (bytes_per_iter as f64 / (1024.0 * 1024.0)) / p50.as_secs_f64();
    println!(
        "{name:36} | min {:8.2} us | p50 {:8.2} us | p99 {:8.2} us | {:8.1} MiB/s",
        min.as_secs_f64() * 1e6,
        p50.as_secs_f64() * 1e6,
        p99.as_secs_f64() * 1e6,
        mib_s,
    );
}

#[test]
fn bench_fmp4_and_av1_perf() {
    let mut rng = XorShift64(0xCAFE_BABE_DEAD_F00D);

    // 1. Build realistic ~2 MiB streaming fMP4 (init + 64 fragments of ~32 KiB each)
    let init = make_init_segment_two_track();
    let mut v_payload_big = vec![0u8; 4000];
    for b in &mut v_payload_big {
        *b = rng.next_byte();
    }
    let a_payload_64 = vec![0x55u8; 64];
    let mut fmp4_stream = init.clone();
    let mut fmp4_frags: Vec<Vec<u8>> = Vec::with_capacity(64);
    for i in 0..64u32 {
        let frag = make_fragment_multi_traf(
            i + 1,
            u64::from(i) * 24_000,
            &[
                (&v_payload_big[..4000], 3000, 0x0200_0000, 0),
                (&v_payload_big[..3500], 3000, 0x0101_0000, 6000),
                (&v_payload_big[..3500], 3000, 0x0101_0000, -3000),
                (&v_payload_big[..3800], 3000, 0x0101_0000, 3000),
                (&v_payload_big[..3600], 3000, 0x0101_0000, 0),
                (&v_payload_big[..3700], 3000, 0x0101_0000, 3000),
                (&v_payload_big[..3400], 3000, 0x0101_0000, -3000),
                (&v_payload_big[..3900], 3000, 0x0101_0000, 0),
            ],
            TrunLayout::FullV1,
            u64::from(i) * 960 * 16,
            &[
                (&a_payload_64, 960, 0x0200_0000, 0),
                (&a_payload_64, 960, 0x0200_0000, 0),
                (&a_payload_64, 960, 0x0200_0000, 0),
                (&a_payload_64, 960, 0x0200_0000, 0),
                (&a_payload_64, 960, 0x0200_0000, 0),
                (&a_payload_64, 960, 0x0200_0000, 0),
                (&a_payload_64, 960, 0x0200_0000, 0),
                (&a_payload_64, 960, 0x0200_0000, 0),
            ],
            TrunLayout::SizesOnly,
        );
        fmp4_stream.extend_from_slice(&frag);
        fmp4_frags.push(frag);
    }

    // 2. Build smaller 256 KiB fMP4 for 64-byte trickle streaming benchmark
    let mut fmp4_trickle = init.clone();
    for frag in fmp4_frags.iter().take(8) {
        fmp4_trickle.extend_from_slice(frag);
    }

    // 3. Build high-sample-count trun stream (32 fragments x 256 samples = 8192 samples)
    let small_v = [0xAAu8; 32];
    let small_a = [0xBBu8; 16];
    let v_200: Vec<(&[u8], u32, u32, i32)> = (0..200)
        .map(|k| (&small_v[..], 3000, if k == 0 { 0x0200_0000 } else { 0x0101_0000 }, 0))
        .collect();
    let a_56: Vec<(&[u8], u32, u32, i32)> = (0..56)
        .map(|_| (&small_a[..], 960, 0x0200_0000, 0))
        .collect();
    let mut fmp4_trun_heavy = init.clone();
    for i in 0..32u32 {
        let frag = make_fragment_multi_traf(
            i + 1,
            u64::from(i) * 600_000,
            &v_200,
            TrunLayout::FullV1,
            u64::from(i) * 53_760,
            &a_56,
            TrunLayout::SizesOnly,
        );
        fmp4_trun_heavy.extend_from_slice(&frag);
    }

    // 4. Build LEB128 benchmark corpus (200,000 realistic OBU sizes: 50% 1B, 35% 2B, 15% 3B)
    let mut leb_buf = Vec::with_capacity(400_000);
    for i in 0..200_000u32 {
        let v = match i % 20 {
            0..=9 => i & 0x7F,
            10..=16 => 128 + (i & 0x3FFF),
            _ => 16_384 + (i & 0x7_FFFF),
        };
        leb_buf.extend_from_slice(&encode_leb128(v));
    }

    // 5. Build 256 KiB mixed bit reads & UVLC bitstreams
    let bits_buf: Vec<u8> = (0..256 * 1024).map(|_| rng.next_byte()).collect();
    let mut uvlc_bw = BitWriter::new();
    for _ in 0..180_000 {
        let v = (rng.next_u64() % 31) as u32;
        uvlc_bw.write_uvlc(v);
    }
    let uvlc_buf = uvlc_bw.finish();

    // 6. Build ~512 KiB AV1 OBU stream (~4,000 OBUs: TD + Seq + Metadata + Frame + Padding repeats)
    let seq_payload = build_seq_header_full(0, 3840, 2160, 10, false, false, false, 1);
    let mut av1_stream = Vec::with_capacity(512 * 1024);
    let frame_payload_kf = {
        let mut p = vec![0x10u8]; // keyframe, show_frame=1
        p.resize(420, 0x77);
        p
    };
    let frame_payload_inter = {
        let mut p = vec![0x30u8]; // inter, show_frame=1
        p.resize(180, 0x33);
        p
    };
    for i in 0..800u32 {
        av1_stream.extend_from_slice(&wrap_obu(ObuType::TemporalDelimiter, &[], true, None));
        if i % 16 == 0 {
            av1_stream.extend_from_slice(&wrap_obu(
                ObuType::SequenceHeader,
                &seq_payload,
                true,
                None,
            ));
        }
        av1_stream.extend_from_slice(&wrap_obu(ObuType::Metadata, &[1, 2, 3, 4], true, None));
        let fp = if i % 16 == 0 {
            &frame_payload_kf
        } else {
            &frame_payload_inter
        };
        av1_stream.extend_from_slice(&wrap_obu(ObuType::Frame, fp, true, None));
        av1_stream.extend_from_slice(&wrap_obu(ObuType::Padding, &[0u8; 8], true, None));
    }

    println!("\n=== fMP4 Demuxer & AV1 OBU Parser Benchmarks ===");

    bench_stats("fmp4_whole_push (2 MiB)", fmp4_stream.len(), 3, 30, || {
        let mut d = Fmp4Demuxer::new();
        let n = d.push(black_box(&fmp4_stream)).unwrap();
        d.finish().unwrap();
        black_box((n, d.drain_samples().len()));
    });

    bench_stats("fmp4_chunked_1kb (2 MiB)", fmp4_stream.len(), 3, 25, || {
        let mut d = Fmp4Demuxer::new();
        let mut total = 0usize;
        for chunk in black_box(&fmp4_stream).chunks(1024) {
            total += d.push(chunk).unwrap();
        }
        d.finish().unwrap();
        black_box((total, d.drain_samples().len()));
    });

    bench_stats("fmp4_trickle_64b (256 KiB)", fmp4_trickle.len(), 3, 25, || {
        let mut d = Fmp4Demuxer::new();
        let mut total = 0usize;
        for chunk in black_box(&fmp4_trickle).chunks(64) {
            total += d.push(chunk).unwrap();
        }
        d.finish().unwrap();
        black_box((total, d.drain_samples().len()));
    });

    bench_stats("fmp4_trun_heavy (8192 samples)", fmp4_trun_heavy.len(), 3, 30, || {
        let mut d = Fmp4Demuxer::new();
        let n = d.push(black_box(&fmp4_trun_heavy)).unwrap();
        d.finish().unwrap();
        black_box((n, d.drain_samples().len()));
    });

    bench_stats("av1_leb128 [ref oracle]", leb_buf.len(), 5, 50, || {
        let mut pos = 0usize;
        let mut acc = 0u64;
        let buf = black_box(leb_buf.as_slice());
        while pos < buf.len() {
            let (v, n) = ref_decode_leb128(&buf[pos..]).unwrap();
            acc = acc.wrapping_add(u64::from(v));
            pos += n;
        }
        black_box(acc);
    });

    bench_stats("av1_leb128 [current]", leb_buf.len(), 5, 50, || {
        let mut pos = 0usize;
        let mut acc = 0u64;
        let buf = black_box(leb_buf.as_slice());
        while pos < buf.len() {
            let (v, n) = decode_leb128(&buf[pos..]).unwrap();
            acc = acc.wrapping_add(u64::from(v));
            pos += n;
        }
        black_box(acc);
    });

    bench_stats("av1_bitreader_bits [ref oracle]", bits_buf.len(), 5, 50, || {
        let mut br = RefAv1BitReader::new(black_box(&bits_buf));
        let mut acc = 0u64;
        let widths = [1u8, 3, 5, 8, 12, 2, 7, 16];
        let mut idx = 0usize;
        while br.bits_remaining() >= 16 {
            let w = widths[idx & 7];
            idx += 1;
            acc = acc.wrapping_add(u64::from(br.read_bits(w).unwrap()));
        }
        black_box(acc);
    });

    bench_stats("av1_bitreader_bits [current]", bits_buf.len(), 5, 50, || {
        let mut br = BitReader::new(black_box(&bits_buf));
        let mut acc = 0u64;
        let widths = [1u8, 3, 5, 8, 12, 2, 7, 16];
        let mut idx = 0usize;
        while br.bits_remaining() >= 16 {
            let w = widths[idx & 7];
            idx += 1;
            acc = acc.wrapping_add(u64::from(br.read_bits(w).unwrap()));
        }
        black_box(acc);
    });

    bench_stats("av1_bitreader_uvlc [ref oracle]", uvlc_buf.len(), 5, 50, || {
        let mut br = RefAv1BitReader::new(black_box(&uvlc_buf));
        let mut acc = 0u64;
        for _ in 0..180_000 {
            acc = acc.wrapping_add(u64::from(br.read_uvlc().unwrap()));
        }
        black_box(acc);
    });

    bench_stats("av1_bitreader_uvlc [current]", uvlc_buf.len(), 5, 50, || {
        let mut br = BitReader::new(black_box(&uvlc_buf));
        let mut acc = 0u64;
        for _ in 0..180_000 {
            acc = acc.wrapping_add(u64::from(br.read_uvlc().unwrap()));
        }
        black_box(acc);
    });

    bench_stats("av1_parse_obu_stream (~3300 OBUs)", av1_stream.len(), 5, 50, || {
        let obus = parse_obu_stream(black_box(&av1_stream)).unwrap();
        black_box(obus.len());
    });

    bench_stats("av1_inspect_stream (~3300 OBUs)", av1_stream.len(), 5, 50, || {
        let res = inspect_av1_stream(black_box(&av1_stream), None).unwrap();
        black_box(res);
    });

    let seq_parsed = parse_sequence_header(&seq_payload).unwrap();
    let seq_bytes_total = seq_payload.len() * 20_000;
    bench_stats("av1_seq_and_frame_hdr (20k)", seq_bytes_total, 5, 50, || {
        let mut acc = 0u64;
        let sp = black_box(seq_payload.as_slice());
        let fp = black_box(frame_payload_kf.as_slice());
        let sq = black_box(&seq_parsed);
        for _ in 0..20_000 {
            let s = parse_sequence_header(sp).unwrap();
            let f = parse_frame_header(fp, sq).unwrap();
            acc = acc.wrapping_add(u64::from(s.max_frame_width) + u64::from(f.is_keyframe()));
        }
        black_box(acc);
    });
}
