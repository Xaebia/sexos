// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial hardening, and release `black_box` BEFORE->AFTER benchmarks
//! for `sex-thunderbolt`. Compiles cleanly under BOTH default (`no_std`/no-alloc)
//! and `--features alloc`.

use std::hint::black_box;
use std::time::Instant;

use sex_thunderbolt::drom::{
    self, Drom, DromError, ENTRY_TYPE_GENERIC, GENERIC_MODEL_NAME, GENERIC_VENDOR_NAME,
    HEADER_SIZE,
};
use sex_thunderbolt::frame::{
    checked, config_read, crc32c, crc32c_update, crc8, crc8_update, decode, decode_into, encode, route_of, Error as FrameError, Words, MAX_WORDS, PDF_ERROR, PDF_EVENT,
    PDF_ICM_COMMAND, PDF_ICM_EVENT, PDF_ICM_RESPONSE, PDF_NOTIFY_ACK, PDF_OVERRIDE, PDF_READ,
    PDF_RESET, PDF_WRITE, PDF_XDOMAIN_REQUEST, PDF_XDOMAIN_RESPONSE, SPACE_SWITCH,
};
use sex_thunderbolt::icm;
use sex_thunderbolt::regs::FRAME_SIZE;
use sex_thunderbolt::ring::{Error as RingError, Layout, Ring, SLOTS};
use sex_thunderbolt::{known, Nhi, ICM_NHI};

// ---------------------------------------------------------------------------
// Deterministic xorshift64* PRNG for reproducible parity & fuzz vectors
// ---------------------------------------------------------------------------
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }
}

// ---------------------------------------------------------------------------
// Exact BEFORE reference implementations (bit-by-bit / O(N) / O(N^2))
// ---------------------------------------------------------------------------

#[inline(never)]
fn crc32c_ref_bit_by_bit(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0x82f6_3b78
            } else {
                c >> 1
            };
        }
    }
    !c
}

#[inline(never)]
fn crc8_ref_bit_by_bit(data: &[u8]) -> u8 {
    let mut c = 0u8;
    for &b in data {
        c ^= b;
        for _ in 0..8 {
            c = if c & 0x80 != 0 {
                (c << 1) ^ 0x07
            } else {
                c << 1
            };
        }
    }
    c
}

#[inline(never)]
fn below_ref_loop(route: u64, parent: u64) -> bool {
    if route == parent {
        return false;
    }
    let depth = (0..8).take_while(|i| (parent >> (8 * i)) & 0xff != 0).count();
    if depth == 8 {
        return false;
    }
    route & ((1u64 << (8 * depth)) - 1) == parent
}

#[inline(never)]
fn frame_encode_ref(words: &[u32], out: &mut [u8]) -> Option<usize> {
    if words.is_empty() || words.len() > MAX_WORDS {
        return None;
    }
    let n = words.len() * 4;
    if out.len() < n + 4 {
        return None;
    }
    for (i, w) in words.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    let crc = crc32c_ref_bit_by_bit(&out[..n]);
    out[n..n + 4].copy_from_slice(&crc.to_be_bytes());
    Some(n + 4)
}

#[inline(never)]
fn frame_decode_ref(pdf: u8, bytes: &[u8]) -> Result<Words, FrameError> {
    if pdf > 0x0f || bytes.len() < 8 || bytes.len() % 4 != 0 || bytes.len() > FRAME_SIZE {
        return Err(FrameError::Size);
    }
    let n = bytes.len() - 4;
    if checked(pdf) && crc32c_ref_bit_by_bit(&bytes[..n]).to_be_bytes() != bytes[n..] {
        return Err(FrameError::Crc);
    }
    let mut out = Words {
        pdf,
        len: n / 4,
        w: [0; MAX_WORDS],
    };
    for i in 0..out.len {
        out.w[i] = u32::from_be_bytes([
            bytes[i * 4],
            bytes[i * 4 + 1],
            bytes[i * 4 + 2],
            bytes[i * 4 + 3],
        ]);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Parity tests (always compiled, both default no-alloc and --features alloc)
// ---------------------------------------------------------------------------

#[test]
fn parity_crc32c_slice_by_8_matches_bit_by_bit() {
    assert_eq!(crc32c(b""), crc32c_ref_bit_by_bit(b""));
    assert_eq!(crc32c(b"123456789"), 0xe306_9283);

    let mut rng = Rng(0x5eed_cafe_1234_5678);
    let mut buf = [0u8; 320];
    rng.fill_bytes(&mut buf);

    // Every length 0..=300 and every unaligned start offset 0..8.
    for start in 0..8 {
        for len in 0..=300 {
            let slice = &buf[start..start + len];
            assert_eq!(
                crc32c(slice),
                crc32c_ref_bit_by_bit(slice),
                "crc32c mismatch at start={start} len={len}"
            );
        }
    }

    // Streaming incremental parity across arbitrary splits.
    for split in [0, 1, 3, 7, 8, 9, 15, 16, 63, 64, 127, 252, 300] {
        let full = crc32c(&buf[..300]);
        let part1 = crc32c_update(0, &buf[..split]);
        let part2 = crc32c_update(part1, &buf[split..300]);
        assert_eq!(full, part2, "streaming crc32c mismatch at split={split}");
    }
}

#[test]
fn parity_crc8_lut_matches_bit_by_bit() {
    assert_eq!(crc8(b""), 0);
    for b in 0u8..=255 {
        assert_eq!(crc8(&[b]), crc8_ref_bit_by_bit(&[b]));
    }
    let mut rng = Rng(0xdead_beef_c0de_0001);
    let mut buf = [0u8; 128];
    rng.fill_bytes(&mut buf);
    for len in 0..=128 {
        let slice = &buf[..len];
        assert_eq!(crc8(slice), crc8_ref_bit_by_bit(slice), "len={len}");
    }
    // Streaming incremental parity.
    for split in [0, 1, 4, 8, 31, 64, 128] {
        let full = crc8(&buf);
        let p = crc8_update(crc8_update(0, &buf[..split]), &buf[split..]);
        assert_eq!(full, p);
    }
}

#[test]
fn parity_frame_encode_decode_checked_and_known() {
    // checked() parity across all 256 PDF values.
    for pdf in 0u8..=255 {
        let expected = matches!(
            pdf,
            PDF_READ
                | PDF_WRITE
                | PDF_ERROR
                | PDF_NOTIFY_ACK
                | PDF_EVENT
                | PDF_XDOMAIN_REQUEST
                | PDF_XDOMAIN_RESPONSE
                | PDF_OVERRIDE
                | PDF_RESET
        );
        assert_eq!(checked(pdf), expected, "checked({pdf})");
    }

    // known() parity across all 65,536 device IDs + wrong vendor.
    for dev in 0u16..=u16::MAX {
        let expected = ICM_NHI.iter().find(|(d, _)| *d == dev).map(|(_, n)| *n);
        assert_eq!(known(0x8086, dev), expected);
    }
    assert_eq!(known(0x10de, 0x9a1f), None);

    // Encode/decode/decode_into parity across all word counts 1..=MAX_WORDS.
    let mut rng = Rng(0x1337_babe_9999_0001);
    let mut words = [0u32; MAX_WORDS];
    for w in &mut words {
        *w = rng.next_u64() as u32;
    }
    let mut out_fast = [0u8; FRAME_SIZE];
    let mut out_ref = [0u8; FRAME_SIZE];
    let mut scratch = [0u32; MAX_WORDS];

    for count in 1..=MAX_WORDS {
        let n_fast = encode(&words[..count], &mut out_fast).unwrap();
        let n_ref = frame_encode_ref(&words[..count], &mut out_ref).unwrap();
        assert_eq!(n_fast, n_ref);
        assert_eq!(&out_fast[..n_fast], &out_ref[..n_ref]);

        let dec = decode(PDF_READ, &out_fast[..n_fast]).unwrap();
        assert_eq!(dec.words(), &words[..count]);
        let n_words = decode_into(PDF_READ, &out_fast[..n_fast], &mut scratch).unwrap();
        assert_eq!(n_words, count);
        assert_eq!(&scratch[..n_words], &words[..count]);
        assert_eq!(
            route_of(&dec),
            ((dec.word(0) & 0x003f_ffff) as u64) << 32 | dec.word(1) as u64
        );
    }

    // config_read masks high bits safely.
    let cr = config_read(0xffff_ffff_ffff_ffff, SPACE_SWITCH, 0xff, 0xffff, 0xff, 0xff);
    assert_eq!(cr[0], 0x003f_ffff);
    assert_eq!(cr[1], 0xffff_ffff);
}

#[test]
fn parity_icm_below_swar_matches_loop() {
    let interesting: &[u64] = &[
        0,
        0x01,
        0x80,
        0xff,
        0x0101,
        0x0301,
        0x050301,
        0x0002_0001,       // gap
        0x8080_8080_8080_8080,
        0x0102_0304_0506_0708,
        0xffff_ffff_ffff_ffff,
        0x00ff_00ff_00ff_00ff,
        0x0100_0000_0000_0000,
    ];
    for &a in interesting {
        for &b in interesting {
            assert_eq!(
                icm::below(a, b),
                below_ref_loop(a, b),
                "below({a:#x}, {b:#x})"
            );
        }
    }
    let mut rng = Rng(0x70b0_1010_abcd_ef01);
    for _ in 0..10_000 {
        let shift_a = (rng.next_u64() % 8) * 8;
        let shift_b = (rng.next_u64() % 8) * 8;
        let a = rng.next_u64() >> shift_a;
        let b = rng.next_u64() >> shift_b;
        assert_eq!(icm::below(a, b), below_ref_loop(a, b));
    }
}

// ---------------------------------------------------------------------------
// Adversarial untrusted-DROM, truncated-frame, and ring-overflow hardening
// ---------------------------------------------------------------------------

#[test]
fn adversarial_drom_parsing_and_valid_roundtrip() {
    // Build a valid DROM with vendor name, model name, and 2 port entries.
    let mut entries = Vec::new();
    // Generic vendor name: "SexOS\0" (len = 2 + 6 = 8)
    let vendor = b"SexOS\0";
    entries.push(ENTRY_TYPE_GENERIC | ((2 + vendor.len()) as u8));
    entries.push(GENERIC_VENDOR_NAME);
    entries.extend_from_slice(vendor);
    // Generic model name: "TB4-Dock\0" (len = 2 + 9 = 11)
    let model = b"TB4-Dock\0";
    entries.push(ENTRY_TYPE_GENERIC | ((2 + model.len()) as u8));
    entries.push(GENERIC_MODEL_NAME);
    entries.extend_from_slice(model);
    // Active port entry for port 3 (len = 4)
    entries.push(4);
    entries.push(3);
    entries.extend_from_slice(&[0xaa, 0xbb]);
    // Disabled port entry for port 5 (len = 2)
    entries.push(2);
    entries.push(0x80 | 5);

    let mut raw = [0u8; 256];
    let total = drom::encode(
        0x0123_4567_89ab_cdef,
        2,
        0x8086,
        0x15ef,
        1,
        3,
        &entries,
        &mut raw,
    )
    .unwrap();
    assert_eq!(total, HEADER_SIZE + entries.len());

    let parsed = Drom::parse(&raw[..total]).unwrap();
    assert_eq!(parsed.header().uid, 0x0123_4567_89ab_cdef);
    assert_eq!(parsed.header().vendor_id, 0x8086);
    assert_eq!(parsed.header().model_id, 0x15ef);
    assert_eq!(parsed.vendor_name(), Some(&b"SexOS"[..]));
    assert_eq!(parsed.model_name(), Some(&b"TB4-Dock"[..]));
    let list: Vec<_> = parsed.entries().collect();
    assert_eq!(list.len(), 4);
    assert_eq!(list[2].port(), Some(3));
    assert!(!list[2].port_disabled());
    assert_eq!(list[3].port(), Some(5));
    assert!(list[3].port_disabled());

    // 1. Truncated buffers (< HEADER_SIZE) rejected cleanly.
    for len in 0..HEADER_SIZE {
        assert_eq!(Drom::parse(&raw[..len]), Err(DromError::TooShort));
    }

    // 2. Corrupted header CRC-8 rejected cleanly.
    let mut bad_crc8 = raw;
    bad_crc8[0] ^= 0x01;
    assert!(matches!(
        Drom::parse(&bad_crc8[..total]),
        Err(DromError::BadHeaderCrc8 { .. })
    ));

    // 3. Corrupted body CRC-32C rejected cleanly.
    let mut bad_crc32 = raw;
    bad_crc32[total - 1] ^= 0x80;
    assert!(matches!(
        Drom::parse(&bad_crc32[..total]),
        Err(DromError::BadDataCrc32 { .. })
    ));

    // 4. data_len < 9 (underflow attack) and data_len > available (OOB read attack).
    let mut tiny_len = raw;
    tiny_len[14..16].copy_from_slice(&4u16.to_le_bytes());
    assert!(matches!(
        Drom::parse(&tiny_len[..total]),
        Err(DromError::InvalidDataLen { data_len: 4, .. })
    ));
    let mut huge_len = raw;
    huge_len[14..16].copy_from_slice(&0x0fffu16.to_le_bytes());
    assert!(matches!(
        Drom::parse(&huge_len[..total]),
        Err(DromError::InvalidDataLen { data_len: 0x0fff, .. })
    ));

    // 5. Zero-length TLV entry (infinite-loop bomb!) with valid CRC-8 + CRC-32C.
    let mut loop_bomb = [0u8; 64];
    let n_bomb = drom::encode(0x42, 2, 0x8086, 0x1, 0, 0, &[0x00, 0x01], &mut loop_bomb).unwrap();
    assert_eq!(
        Drom::parse(&loop_bomb[..n_bomb]),
        Err(DromError::MalformedEntry { offset: HEADER_SIZE })
    );

    // 6. 1-byte TLV entry (len = 1 < 2) rejected.
    let mut one_byte = [0u8; 64];
    let n_one = drom::encode(0x42, 2, 0x8086, 0x1, 0, 0, &[0x01, 0x01], &mut one_byte).unwrap();
    assert_eq!(
        Drom::parse(&one_byte[..n_one]),
        Err(DromError::MalformedEntry { offset: HEADER_SIZE })
    );

    // 7. Entry claiming length larger than remaining DROM body rejected.
    let mut over_entry = [0u8; 64];
    let n_over = drom::encode(0x42, 2, 0x8086, 0x1, 0, 0, &[0x20, 0x01, 0xaa], &mut over_entry).unwrap();
    assert_eq!(
        Drom::parse(&over_entry[..n_over]),
        Err(DromError::MalformedEntry { offset: HEADER_SIZE })
    );

    // 8. Trailing 1-byte orphan entry rejected.
    let mut orphan = [0u8; 64];
    let n_orphan = drom::encode(0x42, 2, 0x8086, 0x1, 0, 0, &[2, 1, 0xff], &mut orphan).unwrap();
    assert_eq!(
        Drom::parse(&orphan[..n_orphan]),
        Err(DromError::MalformedEntry { offset: HEADER_SIZE + 2 })
    );

    // 9. Encoder rejects overflow > MAX_DATA_LEN or too-small output buffer.
    let big = vec![0u8; drom::MAX_DATA_LEN];
    let mut tiny_out = [0u8; 16];
    assert_eq!(drom::encode(1, 1, 1, 1, 0, 0, &big, &mut raw), None);
    assert_eq!(drom::encode(1, 1, 1, 1, 0, 0, &[], &mut tiny_out), None);
}

#[test]
fn adversarial_truncated_frames_and_ring_overflows() {
    let mut out = [0u8; FRAME_SIZE];
    // Empty and oversized word slices rejected.
    assert_eq!(encode(&[], &mut out), None);
    assert_eq!(encode(&[0u32; MAX_WORDS + 1], &mut out), None);
    assert_eq!(encode(&[1, 2], &mut out[..11]), None);

    // Truncated / misaligned / invalid-PDF / too-small-scratch decode rejected.
    let n = encode(&[0xdead_beef, 0x1234_5678], &mut out).unwrap();
    let mut small = [0u32; 1];
    assert_eq!(decode_into(PDF_READ, &out[..n], &mut small), Err(FrameError::Size));
    assert_eq!(decode(PDF_READ, &[]), Err(FrameError::Size));
    assert_eq!(decode(PDF_READ, &out[..4]), Err(FrameError::Size));
    assert_eq!(decode(PDF_READ, &out[..9]), Err(FrameError::Size));
    assert_eq!(decode(0x10, &out[..n]), Err(FrameError::Size));
    assert_eq!(decode(PDF_READ, &[0u8; FRAME_SIZE + 4]), Err(FrameError::Size));

    // Corrupting CRC fails every checked PDF and passes unchecked ICM PDFs.
    out[0] ^= 0x80;
    for pdf in [
        PDF_READ,
        PDF_WRITE,
        PDF_ERROR,
        PDF_NOTIFY_ACK,
        PDF_EVENT,
        PDF_XDOMAIN_REQUEST,
        PDF_XDOMAIN_RESPONSE,
        PDF_OVERRIDE,
        PDF_RESET,
    ] {
        assert_eq!(decode(pdf, &out[..n]), Err(FrameError::Crc));
    }
    for pdf in [PDF_ICM_EVENT, PDF_ICM_COMMAND, PDF_ICM_RESPONSE] {
        assert!(decode(pdf, &out[..n]).is_ok());
    }

    // Ring arithmetic overflow protection when bus/descriptors/buffers are near u64::MAX.
    struct DummyNhi;
    impl Nhi for DummyNhi {
        fn read(&mut self, _: u32) -> u32 { 0 }
        fn write(&mut self, _: u32, _: u32) {}
        fn load(&self, _: u64, out: &mut [u8]) { out.fill(0); }
        fn store(&mut self, _: u64, _: &[u8]) {}
    }
    let mut nhi = DummyNhi;
    let layout = Layout::control(u64::MAX - 64);
    let mut tx = Ring::tx(&layout, 0);
    tx.start(&mut nhi);
    assert!(!tx.running, "overflowing DMA bus address must refuse to start");
    assert_eq!(tx.send(&mut nhi, &[1, 2, 3, 4], PDF_READ), Err(RingError::Full));

    let mut bad_buf = Ring {
        hop: 0,
        tx: false,
        size: SLOTS,
        descriptors: u64::MAX - 4,
        buffers: u64::MAX - 4,
        bus: 0,
        head: 1,
        tail: 0,
        running: true,
    };
    let mut rx_buf = [0u8; FRAME_SIZE];
    assert_eq!(bad_buf.receive(&mut nhi, &mut rx_buf), None);
}

// ---------------------------------------------------------------------------
// Alloc-gated parity & adversarial tests (`usb4_tunnel` + `dp_mst_dock`)
// ---------------------------------------------------------------------------
#[cfg(feature = "alloc")]
mod alloc_parity {
    use super::*;
    use sex_thunderbolt::dp_mst_dock::{
        DisplayMode, DpLinkRate, DscCompression, MonitorIdentity, MstError, MstRelativeAddress,
        MstTopology, USABLE_VC_SLOTS,
    };
    use sex_thunderbolt::usb4_tunnel::{
        LinkBandwidth, RouterRouteString, SecurityLevel, TunnelError, TunnelKind,
        Usb4ConnectionManager, FIRST_DYNAMIC_HOP_ID, MAX_HOP_ID, MAX_PORT_NUMBER, MAX_ROUTER_DEPTH,
    };

    #[inline(never)]
    fn validate_route_ref(raw: u64) -> Result<(), TunnelError> {
        let mut ended = false;
        for idx in 0..8u8 {
            let port = ((raw >> (idx * 8)) & 0xff) as u8;
            if port == 0 {
                ended = true;
            } else {
                if ended {
                    return Err(TunnelError::InvalidPort(0));
                }
                if idx >= MAX_ROUTER_DEPTH {
                    return Err(TunnelError::RouteDepthExceeded);
                }
                if port > MAX_PORT_NUMBER {
                    return Err(TunnelError::InvalidPort(port));
                }
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn depth_route_ref(raw: u64) -> u8 {
        let mut d = 0u8;
        while d < MAX_ROUTER_DEPTH && ((raw >> (d * 8)) & 0xff) != 0 {
            d += 1;
        }
        d
    }

    #[inline(never)]
    pub(super) fn is_descendant_ref(child: u64, ancestor: u64) -> bool {
        if validate_route_ref(child).is_err() || validate_route_ref(ancestor).is_err() {
            return false;
        }
        if ancestor == 0 {
            return true;
        }
        let ad = depth_route_ref(ancestor);
        let sd = depth_route_ref(child);
        if sd < ad {
            return false;
        }
        let mask = if ad >= 8 { u64::MAX } else { (1u64 << (ad * 8)) - 1 };
        (child & mask) == ancestor
    }

    #[inline(never)]
    fn required_mbps_u128_ref(mode: DisplayMode, dsc: DscCompression) -> u32 {
        let source_bpp = (mode.bpc as u32) * 3;
        let src_x16 = source_bpp.saturating_mul(16);
        let eff_bpp_x16 = match dsc {
            DscCompression::None => src_x16,
            DscCompression::Ratio2x => src_x16.div_ceil(2),
            DscCompression::Ratio3x => src_x16.div_ceil(3),
            DscCompression::TargetBppX16(b) => b as u32,
        } as u128;
        let active = (mode.width as u128) * (mode.height as u128) * (mode.refresh_hz as u128);
        let total = (active * 106) / 100;
        let mbps = (total * eff_bpp_x16).div_ceil(16u128 * 1_000_000u128);
        mbps.min(u32::MAX as u128) as u32
    }

    #[test]
    fn parity_route_string_swar_matches_reference() {
        let edges: &[u64] = &[
            0,
            0x01,
            0x3f,
            0x40,
            0xff,
            0x0001_0000,
            0x0002_0001,
            0x0040_0001,             // gap BEFORE bad port -> InvalidPort(0)
            0x0100_0040,             // bad port BEFORE gap -> InvalidPort(0x40)
            0x07_06_05_04_03_02_01,  // depth 7 -> RouteDepthExceeded
            0x07_06_05_04_03_02_40,  // bad port at idx 0 before depth 7 -> InvalidPort(0x40)
            0x80_06_05_04_03_02_01,  // depth 7 + high bit
            0x3f_3e_3d_3c_3b_3a,     // valid depth 6 max ports
            0x01_02_03_04_05_06,     // valid depth 6
            u64::MAX,
        ];
        for &raw in edges {
            let r = RouterRouteString::from_raw(raw);
            assert_eq!(r.validate(), validate_route_ref(raw), "validate({raw:#x})");
            assert_eq!(r.is_valid(), validate_route_ref(raw).is_ok());
            assert_eq!(r.depth(), depth_route_ref(raw), "depth({raw:#x})");
            for &anc in edges {
                let a = RouterRouteString::from_raw(anc);
                assert_eq!(
                    r.is_self_or_descendant_of(a),
                    is_descendant_ref(raw, anc),
                    "desc({raw:#x}, {anc:#x})"
                );
            }
        }

        let mut rng = Rng(0xc0de_1234_5678_9abc);
        for _ in 0..10_000 {
            let raw = rng.next_u64() & (if rng.next_u64() & 1 == 0 { 0x0000_3f3f_3f3f_3f3f } else { u64::MAX });
            let anc = rng.next_u64() & 0x0000_3f3f_3f3f_3f3f;
            let r = RouterRouteString::from_raw(raw);
            let a = RouterRouteString::from_raw(anc);
            assert_eq!(r.validate(), validate_route_ref(raw));
            assert_eq!(r.depth(), depth_route_ref(raw));
            assert_eq!(r.is_self_or_descendant_of(a), is_descendant_ref(raw, anc));
        }
    }

    #[test]
    fn parity_hop_bitset_exhaustion_recycling_and_6hop_hot_unplug() {
        let mut cm = Usb4ConnectionManager::new(SecurityLevel::UserApproval, LinkBandwidth::Gbps80);
        // Build a full 6-hop daisy chain (max USB4 depth) + sibling branch.
        let mut chain = Vec::new();
        let mut cur = RouterRouteString::root();
        for hop in 1u8..=6 {
            cur = cur.child(hop).unwrap();
            cm.attach_router(cur, 0x8086, 0x5780 + hop as u16, [hop; 16])
                .unwrap();
            cm.approve_router_dma(cur).unwrap();
            chain.push(cur);
        }
        // Depth 7 must be rejected (no cycles or over-deep trees).
        assert_eq!(cur.child(1), Err(TunnelError::RouteDepthExceeded));

        let sibling = RouterRouteString::from_ports(&[2]).unwrap();
        cm.attach_router(sibling, 0x8086, 0x9999, [0xee; 16]).unwrap();
        cm.approve_router_dma(sibling).unwrap();

        // Exhaust all 2040 dynamic HopIDs (= 1020 tunnels of 1 Mbps each!).
        let max_tunnels = ((MAX_HOP_ID - FIRST_DYNAMIC_HOP_ID + 1) / 2) as usize;
        assert_eq!(max_tunnels, 1020);
        let mut ids = Vec::with_capacity(max_tunnels);
        for i in 0..max_tunnels {
            let kind = match i % 4 {
                0 => TunnelKind::Pcie,
                1 => TunnelKind::Usb3,
                2 => TunnelKind::DisplayPort,
                _ => TunnelKind::HostToHost,
            };
            let target = if i == 0 { sibling } else { chain[i % chain.len()] };
            let t = cm.open_tunnel(target, kind, 1).unwrap();
            assert_eq!(t.ingress_hop_id, FIRST_DYNAMIC_HOP_ID + (i as u16) * 2);
            assert_eq!(t.egress_hop_id, FIRST_DYNAMIC_HOP_ID + (i as u16) * 2 + 1);
            ids.push(t.id);
        }
        assert_eq!(cm.allocated_hop_id_count(), 2040);
        assert_eq!(cm.bandwidth_by_kind(TunnelKind::Pcie), 255);
        assert_eq!(cm.bandwidth_by_kind(TunnelKind::Usb3), 255);
        assert_eq!(cm.bandwidth_by_kind(TunnelKind::DisplayPort), 255);
        assert_eq!(cm.bandwidth_by_kind(TunnelKind::HostToHost), 255);

        // Next tunnel must fail with HopIdExhausted cleanly.
        assert_eq!(
            cm.open_tunnel(sibling, TunnelKind::Usb3, 1),
            Err(TunnelError::HopIdExhausted)
        );

        // Close tunnel #500 (HopIDs 1008, 1009) and #10 (HopIDs 28, 29):
        // lowest freed HopIDs (28, 29) MUST be recycled first!
        cm.close_tunnel(ids[500]).unwrap();
        cm.close_tunnel(ids[10]).unwrap();
        let rec1 = cm.open_tunnel(chain[0], TunnelKind::Usb3, 1).unwrap();
        assert_eq!((rec1.ingress_hop_id, rec1.egress_hop_id), (28, 29));
        let rec2 = cm.open_tunnel(chain[0], TunnelKind::Usb3, 1).unwrap();
        assert_eq!((rec2.ingress_hop_id, rec2.egress_hop_id), (1008, 1009));

        // Hot-unplugging chain[0] tears down all 6 routers deepest-first and leaves sibling untouched.
        let report = cm.hot_unplug(chain[0]).unwrap();
        let mut expected_removed = chain.clone();
        expected_removed.reverse();
        assert_eq!(report.removed_routers, expected_removed);
        assert_eq!(report.torn_down_tunnels.len(), 1019);
        assert_eq!(report.freed_hop_ids.len(), 2038);
        assert_eq!(report.reclaimed_bandwidth_mbps, 1019);
        assert_eq!(cm.attached_router_count(), 1);
        assert_eq!(cm.active_tunnel_count(), 1);
        assert_eq!(cm.allocated_hop_id_count(), 2);
        assert_eq!(cm.allocated_bandwidth_mbps(), 1);
        assert_eq!(cm.bandwidth_by_kind(TunnelKind::Pcie), 1);
        assert_eq!(cm.bandwidth_by_kind(TunnelKind::Usb3), 0);
        assert_eq!(cm.bandwidth_by_kind(TunnelKind::DisplayPort), 0);
        assert_eq!(cm.bandwidth_by_kind(TunnelKind::HostToHost), 0);
    }

    #[test]
    fn parity_mst_63_vc_slots_compaction_and_bandwidth_fast_path() {
        // Verify u64 fast path matches u128 reference across normal & overflow-boundary modes.
        let modes = [
            DisplayMode::UHD_4K_60HZ_8BPC,
            DisplayMode::UHD_4K_120HZ_8BPC,
            DisplayMode::UHD_4K_120HZ_10BPC,
            DisplayMode { width: 7680, height: 4320, refresh_hz: 120, bpc: 12 },
            DisplayMode { width: 65535, height: 65535, refresh_hz: 240, bpc: 16 },
            DisplayMode { width: u32::MAX, height: 1080, refresh_hz: 60, bpc: 8 },
            DisplayMode { width: 1_000_000, height: 1_000_000, refresh_hz: 240, bpc: 12 },
        ];
        for mode in modes {
            for dsc in [
                DscCompression::None,
                DscCompression::Ratio2x,
                DscCompression::Ratio3x,
                DscCompression::TargetBppX16(128),
                DscCompression::TargetBppX16(65535),
            ] {
                assert_eq!(mode.required_mbps(dsc), required_mbps_u128_ref(mode, dsc));
            }
        }

        // Fill all 63 VC slots (1 slot each on UHBR20 x4 with tiny low-res streams),
        // then detach middle entries and verify compaction + O(1) lowest VC ID recycling.
        let mut mst = MstTopology::new(DpLinkRate::Uhbr20, 4).unwrap();
        let tiny_mode = DisplayMode {
            width: 640,
            height: 480,
            refresh_hz: 60,
            bpc: 8,
        };
        let mut mon_ids = Vec::new();
        for i in 0..USABLE_VC_SLOTS {
            let ident = MonitorIdentity {
                edid_manufacturer: 0x10AC,
                edid_product: 0x1000,
                serial_number: i as u32 + 1,
            };
            // Encode unique valid 2-hop MST RAD (ports 1..=15).
            let p1 = (i / 15) + 1;
            let p2 = (i % 15) + 1;
            let m = mst
                .attach_monitor(
                    ident,
                    MstRelativeAddress::new(&[p1, p2]),
                    tiny_mode,
                    DscCompression::None,
                )
                .unwrap();
            assert_eq!(m.vc_allocation.vc_id, i + 1);
            assert_eq!(m.vc_allocation.start_slot, i + 1);
            assert_eq!(m.vc_allocation.slot_count, 1);
            mon_ids.push(m.id);
        }
        assert_eq!(mst.vc_table().used_slots(), 63);
        assert_eq!(mst.vc_table().free_slots(), 0);

        // 64th monitor must be rejected as oversubscribed.
        let extra_id = MonitorIdentity {
            edid_manufacturer: 0x10AC,
            edid_product: 0x1000,
            serial_number: 999,
        };
        assert_eq!(
            mst.attach_monitor(
                extra_id,
                MstRelativeAddress::new(&[15, 15, 1]),
                tiny_mode,
                DscCompression::None,
            ),
            Err(MstError::LinkOversubscribed {
                needed_slots: 1,
                available_slots: 0,
                used_slots: 63,
            })
        );

        // Detach monitors #5 (VC 6) and #40 (VC 41) -> compaction keeps slots 1..=61 contiguous
        // and slots 62..=63 zeroed.
        mst.detach_monitor(mon_ids[40]).unwrap();
        mst.detach_monitor(mon_ids[5]).unwrap();
        assert_eq!(mst.vc_table().used_slots(), 61);
        assert_eq!(mst.vc_table().free_slots(), 2);
        let raw = mst.vc_table().raw_slots();
        assert_eq!(raw[0], 0);
        assert!(raw[1..=61].iter().all(|&v| v != 0));
        assert_eq!(raw[62], 0);
        assert_eq!(raw[63], 0);
        for alloc in mst.vc_table().allocations() {
            assert_eq!(mst.monitor(alloc.monitor_id).unwrap().vc_allocation, *alloc);
        }

        // Next two attaches must recycle VC IDs 6 then 41 (lowest free first!).
        let r1 = mst
            .attach_monitor(
                MonitorIdentity { edid_manufacturer: 1, edid_product: 1, serial_number: 500 },
                MstRelativeAddress::new(&[15, 14]),
                tiny_mode,
                DscCompression::None,
            )
            .unwrap();
        let r2 = mst
            .attach_monitor(
                MonitorIdentity { edid_manufacturer: 1, edid_product: 1, serial_number: 501 },
                MstRelativeAddress::new(&[15, 15]),
                tiny_mode,
                DscCompression::None,
            )
            .unwrap();
        assert_eq!(r1.vc_allocation.vc_id, 6);
        assert_eq!(r2.vc_allocation.vc_id, 41);
    }
}

// ---------------------------------------------------------------------------
// Release `black_box` BEFORE -> AFTER microbenchmarks
// ---------------------------------------------------------------------------

#[test]
fn bench_before_after_hot_paths() {
    let iters_crc = if cfg!(debug_assertions) { 2_000 } else { 200_000 };
    let iters_route = if cfg!(debug_assertions) { 10_000 } else { 2_000_000 };

    // 1. CRC-32C (252-byte full control frame payload)
    let mut payload = [0u8; 252];
    let mut rng = Rng(0xfeed_face_0001_0002);
    rng.fill_bytes(&mut payload);

    let t0 = Instant::now();
    let mut acc_before = 0u32;
    for _ in 0..iters_crc {
        acc_before ^= crc32c_ref_bit_by_bit(black_box(&payload));
    }
    let dt_crc32_before = t0.elapsed();

    let t1 = Instant::now();
    let mut acc_after = 0u32;
    for _ in 0..iters_crc {
        acc_after ^= crc32c(black_box(&payload));
    }
    let dt_crc32_after = t1.elapsed();
    assert_eq!(acc_before, acc_after);

    // 2. CRC-8 (8-byte DROM UID & 64-byte header)
    let mut hdr64 = [0u8; 64];
    rng.fill_bytes(&mut hdr64);
    let t0 = Instant::now();
    let mut c8_before = 0u8;
    for _ in 0..iters_crc {
        c8_before ^= crc8_ref_bit_by_bit(black_box(&hdr64));
    }
    let dt_crc8_before = t0.elapsed();

    let t1 = Instant::now();
    let mut c8_after = 0u8;
    for _ in 0..iters_crc {
        c8_after ^= crc8(black_box(&hdr64));
    }
    let dt_crc8_after = t1.elapsed();
    assert_eq!(c8_before, c8_after);

    // 3. Control frame encode + decode roundtrip (63 words = 256B wire frame)
    let mut words = [0u32; MAX_WORDS];
    for w in &mut words {
        *w = rng.next_u64() as u32;
    }
    let mut wire = [0u8; FRAME_SIZE];
    let mut scratch = [0u32; MAX_WORDS];
    let t0 = Instant::now();
    let mut sum_before = 0u32;
    for _ in 0..iters_crc {
        let n = frame_encode_ref(black_box(&words), &mut wire).unwrap();
        let w = frame_decode_ref(PDF_READ, black_box(&wire[..n])).unwrap();
        sum_before = sum_before.wrapping_add(w.word(0));
    }
    let dt_frame_before = t0.elapsed();

    let t1 = Instant::now();
    let mut sum_after = 0u32;
    for _ in 0..iters_crc {
        let n = encode(black_box(&words), &mut wire).unwrap();
        let wc = decode_into(PDF_READ, black_box(&wire[..n]), &mut scratch).unwrap();
        sum_after = sum_after.wrapping_add(scratch[0] ^ wc as u32);
    }
    let dt_frame_after = t1.elapsed();
    black_box((sum_before, sum_after));

    // 4. Route-string subtree check `icm::below`
    let t0 = Instant::now();
    let mut hits_before = 0u64;
    for i in 0..iters_route as u64 {
        let parent = 0x0503_01u64;
        let route = parent | (((i & 0x3f) + 1) << 24);
        if below_ref_loop(black_box(route), black_box(parent)) {
            hits_before += 1;
        }
    }
    let dt_below_before = t0.elapsed();

    let t1 = Instant::now();
    let mut hits_after = 0u64;
    for i in 0..iters_route as u64 {
        let parent = 0x0503_01u64;
        let route = parent | (((i & 0x3f) + 1) << 24);
        if icm::below(black_box(route), black_box(parent)) {
            hits_after += 1;
        }
    }
    let dt_below_after = t1.elapsed();
    assert_eq!(hits_before, hits_after);

    eprintln!(
        "[bench] crc32c_252B: BEFORE={:?} AFTER={:?} ({:.2}x)",
        dt_crc32_before,
        dt_crc32_after,
        dt_crc32_before.as_secs_f64() / dt_crc32_after.as_secs_f64().max(1e-9)
    );
    eprintln!(
        "[bench] crc8_64B:    BEFORE={:?} AFTER={:?} ({:.2}x)",
        dt_crc8_before,
        dt_crc8_after,
        dt_crc8_before.as_secs_f64() / dt_crc8_after.as_secs_f64().max(1e-9)
    );
    eprintln!(
        "[bench] frame_rt:    BEFORE={:?} AFTER={:?} ({:.2}x)",
        dt_frame_before,
        dt_frame_after,
        dt_frame_before.as_secs_f64() / dt_frame_after.as_secs_f64().max(1e-9)
    );
    eprintln!(
        "[bench] icm_below:   BEFORE={:?} AFTER={:?} ({:.2}x)",
        dt_below_before,
        dt_below_after,
        dt_below_before.as_secs_f64() / dt_below_after.as_secs_f64().max(1e-9)
    );

    #[cfg(feature = "alloc")]
    {
        use sex_thunderbolt::dp_mst_dock::{
            DisplayMode, DpLinkRate, DscCompression, MstTopology, USABLE_VC_SLOTS,
        };
        use sex_thunderbolt::usb4_tunnel::{
            LinkBandwidth, RouterRouteString, SecurityLevel, TunnelKind, Usb4ConnectionManager,
            FIRST_DYNAMIC_HOP_ID, MAX_HOP_ID,
        };

        // 5. HopID allocator at 512 active tunnels (BEFORE Vec::contains O(N^2) vs AFTER 2048-bit bitset O(1))
        let hop_rounds = if cfg!(debug_assertions) { 5 } else { 200 };

        let t0 = Instant::now();
        let mut hop_sum_before = 0u64;
        for _ in 0..hop_rounds {
            let mut used: Vec<u16> = Vec::new();
            for _ in 0..512 {
                for cand in FIRST_DYNAMIC_HOP_ID..=MAX_HOP_ID {
                    if !used.contains(&cand) {
                        used.push(cand);
                        hop_sum_before += cand as u64;
                        break;
                    }
                }
            }
            for h in (FIRST_DYNAMIC_HOP_ID..FIRST_DYNAMIC_HOP_ID + 512).rev() {
                if let Some(p) = used.iter().position(|&x| x == h) {
                    used.swap_remove(p);
                }
            }
            black_box(&used);
        }
        let dt_hop_before = t0.elapsed();

        let t1 = Instant::now();
        let mut hop_sum_after = 0u64;
        let dock = RouterRouteString::from_ports(&[1]).unwrap();
        let mut cm = Usb4ConnectionManager::new(SecurityLevel::UserApproval, LinkBandwidth::Gbps80);
        cm.attach_router(dock, 0x8086, 0x5781, [0x11; 16]).unwrap();
        cm.approve_router_dma(dock).unwrap();
        let mut open_ids = Vec::with_capacity(256);
        for _ in 0..hop_rounds {
            open_ids.clear();
            for _ in 0..256 {
                let t = cm.open_tunnel(black_box(dock), TunnelKind::Usb3, 1).unwrap();
                hop_sum_after += t.ingress_hop_id as u64 + t.egress_hop_id as u64;
                open_ids.push(t.id);
            }
            for id in open_ids.iter().rev().copied() {
                let _ = cm.close_tunnel(id);
            }
        }
        let dt_hop_after = t1.elapsed();
        assert_eq!(hop_sum_before, hop_sum_after);

        // 6. DP MST bandwidth/slot calculation (u128 BEFORE vs native u64 fast path AFTER, apples-to-apples black_box)
        #[inline(never)]
        fn mst_slots_u128_before(m: DisplayMode, cap: u32) -> u8 {
            let source_bpp = (m.bpc as u32) * 3;
            let eff = DscCompression::Ratio3x.effective_bpp_x16(source_bpp as u8) as u128;
            let active = (m.width as u128) * (m.height as u128) * (m.refresh_hz as u128);
            let tot = (active * 106) / 100;
            let mbps = (tot * eff).div_ceil(16_000_000u128);
            let s = (mbps * USABLE_VC_SLOTS as u128).div_ceil(cap as u128);
            s.min(255) as u8
        }

        let mst = MstTopology::new(DpLinkRate::Hbr3, 4).unwrap();
        let mst_iters = if cfg!(debug_assertions) { 5_000 } else { 1_000_000 };
        let mode = DisplayMode::UHD_4K_120HZ_8BPC;
        let cap = mst.link_capacity_mbps();
        let t0 = Instant::now();
        let mut slots_before = 0u64;
        for i in 0..mst_iters {
            let m = DisplayMode {
                refresh_hz: 60 + (i % 180) as u32,
                ..mode
            };
            slots_before += mst_slots_u128_before(black_box(m), black_box(cap)) as u64;
        }
        let dt_mst_before = t0.elapsed();

        let t1 = Instant::now();
        let mut slots_after = 0u64;
        for i in 0..mst_iters {
            let m = DisplayMode {
                refresh_hz: 60 + (i % 180) as u32,
                ..mode
            };
            let s = mst
                .required_vc_slots(black_box(m), DscCompression::Ratio3x)
                .unwrap();
            slots_after += s as u64;
        }
        let dt_mst_after = t1.elapsed();
        assert_eq!(slots_before, slots_after);

        // 7. Route-string subtree check `RouterRouteString::is_self_or_descendant_of` (4x loop BEFORE vs SWAR AFTER)
        let r_anc = RouterRouteString::from_ports(&[1, 3, 5]).unwrap();
        let t0 = Instant::now();
        let mut r_before = 0u64;
        for i in 0..iters_route as u64 {
            let child = r_anc.raw() | (((i & 0x3e) + 1) << 24);
            if alloc_parity::is_descendant_ref(black_box(child), black_box(r_anc.raw())) {
                r_before += 1;
            }
        }
        let dt_route_before = t0.elapsed();

        let t1 = Instant::now();
        let mut r_after = 0u64;
        for i in 0..iters_route as u64 {
            let child = RouterRouteString::from_raw(r_anc.raw() | (((i & 0x3e) + 1) << 24));
            if black_box(child).is_self_or_descendant_of(black_box(r_anc)) {
                r_after += 1;
            }
        }
        let dt_route_after = t1.elapsed();
        assert_eq!(r_before, r_after);

        eprintln!(
            "[bench] hop_alloc512: BEFORE={:?} AFTER={:?} ({:.2}x)",
            dt_hop_before,
            dt_hop_after,
            dt_hop_before.as_secs_f64() / dt_hop_after.as_secs_f64().max(1e-9)
        );
        eprintln!(
            "[bench] mst_slots:    BEFORE={:?} AFTER={:?} ({:.2}x)",
            dt_mst_before,
            dt_mst_after,
            dt_mst_before.as_secs_f64() / dt_mst_after.as_secs_f64().max(1e-9)
        );
        eprintln!(
            "[bench] route_desc:   BEFORE={:?} AFTER={:?} ({:.2}x)",
            dt_route_before,
            dt_route_after,
            dt_route_before.as_secs_f64() / dt_route_after.as_secs_f64().max(1e-9)
        );
    }
}
