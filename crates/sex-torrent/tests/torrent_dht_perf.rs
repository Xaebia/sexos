// SPDX-License-Identifier: GPL-3.0-only
//! Integration, protocol-invariant, adversarial edge-case, and performance tests
//! for `sex_torrent::session` and `sex_torrent::dht`.

use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::Instant;

use sex_torrent::bencode;
use sex_torrent::dht::{
    bep42_node_id, bep42_valid, common_prefix, crc32c, distance_cmp, is_local, Body, Config, Dht,
    Event, Krpc, NodeId, Out, Query, Reply, Table, ERR_METHOD, ERR_PROTOCOL, K, MAX_PACKET,
    PEER_TTL, RPC_TIMEOUT, TOKEN_ROTATE,
};
use sex_torrent::peer::{
    Bitfield, BlockRef, Handshake, Message, PeerError, PeerKey, Reserved, BLOCK_SIZE,
};
use sex_torrent::picker::Playhead;
use sex_torrent::session::{
    Action, CloseReason, Session, SessionConfig, Sha1Pieces, Torrent, TorrentParams, TorrentState,
};
use sex_torrent::storage::{DiskOp, TorrentLayout};
use sex_torrent::{InfoHashV1, InfoHashes, Ip, Millis, PeerAddr, PeerId};

// ---------------------------------------------------------------------------
// Deterministic PRNG & helpers
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
    fn node_id(&mut self) -> NodeId {
        let mut id = [0u8; 20];
        let a = self.next_u64().to_be_bytes();
        let b = self.next_u64().to_be_bytes();
        let c = self.next_u32().to_be_bytes();
        id[..8].copy_from_slice(&a);
        id[8..16].copy_from_slice(&b);
        id[16..20].copy_from_slice(&c);
        id
    }
}

fn ref_crc32c_bitwise(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0x82F6_3B78
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn ref_xor(a: &NodeId, b: &NodeId) -> NodeId {
    let mut out = [0u8; 20];
    for i in 0..20 {
        out[i] = a[i] ^ b[i];
    }
    out
}

fn ref_common_prefix(a: &NodeId, b: &NodeId) -> usize {
    for bit in 0..160 {
        let mask = 0x80u8 >> (bit % 8);
        if (a[bit / 8] & mask) != (b[bit / 8] & mask) {
            return bit;
        }
    }
    160
}

fn make_addr_v4(idx: usize) -> PeerAddr {
    PeerAddr {
        ip: Ip::V4([
            11 + ((idx >> 16) as u8 % 200),
            ((idx >> 8) & 0xff) as u8,
            (idx & 0xff) as u8,
            1 + ((idx % 250) as u8),
        ]),
        port: 10000 + (idx % 50000) as u16,
    }
}

fn make_addr_v6(idx: usize) -> PeerAddr {
    let mut ip = [0u8; 16];
    ip[0] = 0x20;
    ip[1] = 0x01;
    ip[2] = 0x0d;
    ip[3] = 0xb8;
    ip[12..16].copy_from_slice(&(idx as u32 + 1).to_be_bytes());
    PeerAddr {
        ip: Ip::V6(ip),
        port: 20000 + (idx % 40000) as u16,
    }
}

/// Builds a routing table with `num_nodes` spread across deep buckets so splits exercise
/// 100+ buckets and 1,000+ entries.
fn build_large_table(num_nodes: usize, seed: u64) -> Table {
    let mut rng = Rng::new(seed);
    let own = rng.node_id();
    let mut table = Table::new(own, 0);
    // Spread nodes across prefix lengths 0..150 so the table splits deeply and retains 1,000+ nodes.
    let mut placed = 0usize;
    let mut seq = 0usize;
    let max_prefix = 152usize;
    while placed < num_nodes {
        let pref = seq % max_prefix;
        let mut id = own;
        // Flip bit `pref` so common_prefix(own, id) == pref.
        id[pref / 8] ^= 0x80u8 >> (pref % 8);
        // Randomize remaining bits after `pref`.
        let r = rng.node_id();
        for bit in (pref + 1)..160 {
            let byte = bit / 8;
            let mask = 0x80u8 >> (bit % 8);
            id[byte] = (id[byte] & !mask) | (r[byte] & mask);
        }
        let before = table.len();
        table.insert(id, make_addr_v4(seq), 1_000, true);
        if table.len() > before {
            placed += 1;
        }
        seq += 1;
        if seq > num_nodes * 16 {
            break;
        }
    }
    table
}

fn make_handshake(ih: [u8; 20], peer_byte: u8, fast: bool) -> Vec<u8> {
    let mut pid = [0u8; 20];
    pid[0..8].copy_from_slice(b"-TEST01-");
    pid[8] = peer_byte;
    pid[9] = peer_byte.wrapping_mul(37);
    pid[10] = peer_byte.wrapping_add(13);
    Handshake {
        reserved: Reserved::new(true, fast, true, false),
        info_hash: ih,
        peer_id: pid,
    }
    .encode()
    .to_vec()
}

fn make_peer_wire_handshake_bitfield_unchoke(
    ih: [u8; 20],
    peer_id_seed: u32,
    bf: &Bitfield,
    fast: bool,
) -> Vec<u8> {
    let mut pid = [0u8; 20];
    pid[..8].copy_from_slice(b"-PERF01-");
    pid[8..12].copy_from_slice(&peer_id_seed.to_be_bytes());
    let mut wire = Handshake {
        reserved: Reserved::new(true, fast, false, false),
        info_hash: ih,
        peer_id: pid,
    }
    .encode()
    .to_vec();
    if fast && bf.all() {
        Message::HaveAll.encode_into(&mut wire);
    } else if fast && bf.none() {
        Message::HaveNone.encode_into(&mut wire);
    } else {
        Message::Bitfield(bf.as_bytes().to_vec()).encode_into(&mut wire);
    }
    Message::Unchoke.encode_into(&mut wire);
    wire
}

fn extract_requests(actions: &[Action]) -> Vec<(PeerKey, BlockRef)> {
    let mut out = Vec::new();
    for a in actions {
        if let Action::Send { peer, bytes } = a {
            let mut pos = 0;
            while pos + 4 <= bytes.len() {
                let len = u32::from_be_bytes([
                    bytes[pos],
                    bytes[pos + 1],
                    bytes[pos + 2],
                    bytes[pos + 3],
                ]) as usize;
                pos += 4;
                if len == 0 {
                    continue;
                }
                if pos + len > bytes.len() {
                    break;
                }
                if bytes[pos] == 6 && len == 13 {
                    let piece = u32::from_be_bytes([
                        bytes[pos + 1],
                        bytes[pos + 2],
                        bytes[pos + 3],
                        bytes[pos + 4],
                    ]);
                    let begin = u32::from_be_bytes([
                        bytes[pos + 5],
                        bytes[pos + 6],
                        bytes[pos + 7],
                        bytes[pos + 8],
                    ]);
                    let blen = u32::from_be_bytes([
                        bytes[pos + 9],
                        bytes[pos + 10],
                        bytes[pos + 11],
                        bytes[pos + 12],
                    ]);
                    out.push((*peer, BlockRef { piece, begin, len: blen }));
                }
                pos += len;
            }
        }
    }
    out
}

fn extract_cancels(actions: &[Action]) -> Vec<(PeerKey, BlockRef)> {
    let mut out = Vec::new();
    for a in actions {
        if let Action::Send { peer, bytes } = a {
            let mut pos = 0;
            while pos + 4 <= bytes.len() {
                let len = u32::from_be_bytes([
                    bytes[pos],
                    bytes[pos + 1],
                    bytes[pos + 2],
                    bytes[pos + 3],
                ]) as usize;
                pos += 4;
                if len == 0 {
                    continue;
                }
                if pos + len > bytes.len() {
                    break;
                }
                if bytes[pos] == 8 && len == 13 {
                    let piece = u32::from_be_bytes([
                        bytes[pos + 1],
                        bytes[pos + 2],
                        bytes[pos + 3],
                        bytes[pos + 4],
                    ]);
                    let begin = u32::from_be_bytes([
                        bytes[pos + 5],
                        bytes[pos + 6],
                        bytes[pos + 7],
                        bytes[pos + 8],
                    ]);
                    let blen = u32::from_be_bytes([
                        bytes[pos + 9],
                        bytes[pos + 10],
                        bytes[pos + 11],
                        bytes[pos + 12],
                    ]);
                    out.push((*peer, BlockRef { piece, begin, len: blen }));
                }
                pos += len;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 1. DHT CRC32C & BEP-42 tests
// ---------------------------------------------------------------------------

#[test]
fn dht_crc32c_and_bep42_exact_parity() {
    assert_eq!(crc32c(b""), 0x0000_0000);
    assert_eq!(crc32c(b"123456789"), 0xE306_9283);

    let mut rng = Rng::new(0xC0DE_CAFE);
    let mut buf = vec![0u8; 4097];
    for b in &mut buf {
        *b = rng.next_u32() as u8;
    }
    // Check every length 0..=128 and several larger lengths / unaligned offsets.
    for len in 0..=128 {
        assert_eq!(
            crc32c(&buf[..len]),
            ref_crc32c_bitwise(&buf[..len]),
            "len={len}"
        );
    }
    for offset in 0..8 {
        for &len in &[129, 255, 256, 513, 1024, 4089] {
            let slice = &buf[offset..offset + len];
            assert_eq!(
                crc32c(slice),
                ref_crc32c_bitwise(slice),
                "offset={offset} len={len}"
            );
        }
    }

    // BEP-42 IPv4 and IPv6 randomized verification + local exemptions.
    for i in 0..500usize {
        let ip4 = make_addr_v4(i).ip;
        let r = (i * 73) as u8;
        let rand_id = rng.node_id();
        let id = bep42_node_id(&ip4, r, &rand_id);
        assert!(bep42_valid(&id, &ip4));
        if !is_local(&ip4) {
            let mut flipped = id;
            flipped[2] ^= 0x08; // lowest validated bit
            assert!(!bep42_valid(&flipped, &ip4));
            let mut unvalidated_bit = id;
            unvalidated_bit[2] ^= 0x04; // bit 21..23 are free
            assert!(bep42_valid(&unvalidated_bit, &ip4));
        }

        let ip6 = make_addr_v6(i).ip;
        let id6 = bep42_node_id(&ip6, r, &rand_id);
        assert!(bep42_valid(&id6, &ip6));
        if !is_local(&ip6) {
            let mut flipped6 = id6;
            flipped6[1] ^= 0x01;
            assert!(!bep42_valid(&flipped6, &ip6));
        }
    }
    assert!(is_local(&Ip::V4([10, 1, 2, 3])));
    assert!(is_local(&Ip::V4([127, 0, 0, 1])));
    assert!(is_local(&Ip::V4([172, 16, 0, 1])));
    assert!(is_local(&Ip::V4([192, 168, 1, 1])));
    assert!(is_local(&Ip::V4([169, 254, 1, 1])));
    assert!(is_local(&Ip::V6([0xfc, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])));
    assert!(is_local(&Ip::V6([0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])));
    assert!(is_local(&Ip::V6([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])));
}

// ---------------------------------------------------------------------------
// 2. DHT XOR distance, common_prefix, and Routing Table exactness
// ---------------------------------------------------------------------------

#[test]
fn dht_distance_and_common_prefix_exact() {
    let mut rng = Rng::new(0x1234_5678);
    for _ in 0..1000 {
        let t = rng.node_id();
        let a = rng.node_id();
        let b = rng.node_id();
        assert_eq!(distance_cmp(&t, &a, &b), ref_xor(&t, &a).cmp(&ref_xor(&t, &b)));
        assert_eq!(common_prefix(&a, &b), ref_common_prefix(&a, &b));
    }
    // Single-bit differences at every bit position 0..160.
    let base = rng.node_id();
    assert_eq!(common_prefix(&base, &base), 160);
    for bit in 0..160 {
        let mut other = base;
        other[bit / 8] ^= 0x80u8 >> (bit % 8);
        assert_eq!(common_prefix(&base, &other), bit);
        assert_eq!(distance_cmp(&base, &base, &other), core::cmp::Ordering::Less);
        assert_eq!(distance_cmp(&base, &other, &base), core::cmp::Ordering::Greater);
    }
}

#[test]
fn dht_table_closest_matches_bruteforce_over_1000_nodes() {
    let mut table = build_large_table(1_024, 0xBEEF_1024);
    assert!(table.len() >= 1_000, "got {} nodes", table.len());
    assert!(table.bucket_count() >= 100, "got {} buckets", table.bucket_count());

    // Mark some nodes bad (fails >= 2) to verify bad-node filtering matches brute-force.
    let sample: Vec<(NodeId, PeerAddr)> = table
        .nodes()
        .enumerate()
        .filter(|(i, _)| i % 11 == 0)
        .map(|(_, e)| (e.id, e.addr))
        .collect();
    for (id, addr) in sample {
        table.on_timeout(&id, &addr);
        table.on_timeout(&id, &addr);
    }

    let all_good: Vec<(NodeId, PeerAddr)> = table
        .nodes()
        .filter(|e| !e.bad())
        .map(|e| (e.id, e.addr))
        .collect();

    let mut rng = Rng::new(0x9999_AAAA);
    let own = table.own_id();
    let mut targets = Vec::with_capacity(220);
    targets.push(own);
    targets.push([0u8; 20]);
    targets.push([0xffu8; 20]);
    for bit in [0, 1, 7, 8, 15, 63, 64, 127, 128, 159] {
        let mut flipped = own;
        flipped[bit / 8] ^= 0x80u8 >> (bit % 8);
        targets.push(flipped);
    }
    for _ in 0..200 {
        targets.push(rng.node_id());
    }

    for target in &targets {
        let mut brute = all_good.clone();
        brute.sort_by(|a, b| ref_xor(target, &a.0).cmp(&ref_xor(target, &b.0)));
        for &k in &[0usize, 1, 3, K, K * 2, 32, 2000] {
            let got = table.closest(target, k);
            let want = &brute[..k.min(brute.len())];
            assert_eq!(got, want, "mismatch for k={k} target={target:02x?}");
        }
    }
}

// ---------------------------------------------------------------------------
// 3. DHT KRPC codec round-trip & adversarial edge cases
// ---------------------------------------------------------------------------

#[test]
fn dht_krpc_codec_roundtrip_canonical_and_adversarial() {
    let mut rng = Rng::new(0xABCD_EF01);
    let nodes4: Vec<(NodeId, PeerAddr)> = (0..8).map(|i| (rng.node_id(), make_addr_v4(i))).collect();
    let nodes6: Vec<(NodeId, PeerAddr)> = (0..8).map(|i| (rng.node_id(), make_addr_v6(i))).collect();
    let values4: Vec<PeerAddr> = (0..50).map(|i| make_addr_v4(1000 + i)).collect();

    let messages = vec![
        Krpc {
            t: b"p1".to_vec(),
            body: Body::Query {
                id: rng.node_id(),
                query: Query::Ping,
                want_v4: false,
                want_v6: false,
            },
            ro: false,
            ip: None,
            v: Some(b"SX01".to_vec()),
        },
        Krpc {
            t: b"fn".to_vec(),
            body: Body::Query {
                id: rng.node_id(),
                query: Query::FindNode { target: rng.node_id() },
                want_v4: true,
                want_v6: true,
            },
            ro: true,
            ip: None,
            v: None,
        },
        Krpc {
            t: b"gp".to_vec(),
            body: Body::Query {
                id: rng.node_id(),
                query: Query::GetPeers { info_hash: rng.node_id() },
                want_v4: true,
                want_v6: false,
            },
            ro: false,
            ip: Some(make_addr_v6(7)),
            v: Some(b"SX01".to_vec()),
        },
        Krpc {
            t: b"ap".to_vec(),
            body: Body::Query {
                id: rng.node_id(),
                query: Query::AnnouncePeer {
                    info_hash: rng.node_id(),
                    port: 51413,
                    implied_port: true,
                    token: b"tok12345".to_vec(),
                },
                want_v4: false,
                want_v6: true,
            },
            ro: false,
            ip: None,
            v: Some(b"SX01".to_vec()),
        },
        Krpc {
            t: b"rp".to_vec(),
            body: Body::Response(Reply {
                id: rng.node_id(),
                nodes: nodes4,
                nodes6,
                values: values4,
                token: Some(b"8bytetok".to_vec()),
            }),
            ro: false,
            ip: Some(make_addr_v4(42)),
            v: Some(b"SX01".to_vec()),
        },
        Krpc {
            t: b"er".to_vec(),
            body: Body::Error {
                code: ERR_METHOD,
                message: "Method Unknown".to_string(),
            },
            ro: false,
            ip: None,
            v: None,
        },
    ];

    for msg in &messages {
        let enc = msg.encode();
        // Verify canonical bencode.
        let val = bencode::decode(&enc).expect("encoded KRPC must be valid bencode");
        assert!(val.canonical(), "encoded KRPC must be canonical");
        let dec = Krpc::decode(&enc).expect("encoded KRPC must decode");
        assert_eq!(&dec, msg);
        assert_eq!(dec.encode(), enc);

        // Every truncated prefix must fail cleanly without panicking.
        for cut in 0..enc.len() {
            assert!(Krpc::decode(&enc[..cut]).is_err(), "cut={cut}");
        }
        // Trailing byte must fail cleanly.
        let mut with_trail = enc.clone();
        with_trail.push(b'x');
        assert_eq!(Krpc::decode(&with_trail), Err((None, ERR_PROTOCOL)));
    }

    // Crafted adversarial bencode edge cases:
    // 1. Leading zero & negative zero integers
    assert_eq!(
        Krpc::decode(b"d1:eli0201e2:hie1:t2:aa1:y1:ee"),
        Err((None, ERR_PROTOCOL))
    );
    assert_eq!(
        Krpc::decode(b"d1:eli-0e2:hie1:t2:aa1:y1:ee"),
        Err((None, ERR_PROTOCOL))
    );
    // 2. Duplicate keys: first key wins (matching bencode::Value::get).
    let dup_key = b"d1:ad2:id20:aaaaaaaaaaaaaaaaaaaa2:id20:bbbbbbbbbbbbbbbbbbbbe1:q4:ping1:t2:aa1:y1:qe";
    let dec = Krpc::decode(dup_key).unwrap();
    assert_eq!(
        dec.body,
        Body::Query {
            id: *b"aaaaaaaaaaaaaaaaaaaa",
            query: Query::Ping,
            want_v4: false,
            want_v6: false,
        }
    );
    // 3. Unknown key containing deep nesting (> MAX_DEPTH) must still be rejected.
    let mut deep_unknown = b"d1:ad2:id20:aaaaaaaaaaaaaaaaaaaae1:q4:ping1:t2:aa1:x".to_vec();
    deep_unknown.extend(std::iter::repeat_n(b'l', 70));
    deep_unknown.extend(std::iter::repeat_n(b'e', 70));
    deep_unknown.extend_from_slice(b"1:y1:qe");
    assert_eq!(Krpc::decode(&deep_unknown), Err((None, ERR_PROTOCOL)));

    // 4. Duplicate values in response are deduplicated, port 0 ignored.
    let dup_vals = b"d1:rd2:id20:aaaaaaaaaaaaaaaaaaaa6:valuesl6:\x01\x02\x03\x04\x1a\xe16:\x01\x02\x03\x04\x1a\xe16:\x01\x02\x03\x04\x00\x00ee1:t2:aa1:y1:re";
    let dec = Krpc::decode(dup_vals).unwrap();
    let Body::Response(r) = dec.body else { panic!() };
    assert_eq!(
        r.values,
        vec![PeerAddr {
            ip: Ip::V4([1, 2, 3, 4]),
            port: 6881
        }]
    );

    // 5. Oversized packet rejected.
    assert_eq!(Krpc::decode(&vec![b'a'; MAX_PACKET + 1]), Err((None, ERR_PROTOCOL)));

    // 6. AnnouncePeer with implied_port=1 and missing port defaults to port 0.
    let implied_no_port = b"d1:ad2:id20:aaaaaaaaaaaaaaaaaaaa12:implied_porti1e9:info_hash20:bbbbbbbbbbbbbbbbbbbb5:token3:toke1:q13:announce_peer1:t2:aa1:y1:qe";
    let dec = Krpc::decode(implied_no_port).unwrap();
    assert_eq!(
        dec.body,
        Body::Query {
            id: *b"aaaaaaaaaaaaaaaaaaaa",
            query: Query::AnnouncePeer {
                info_hash: *b"bbbbbbbbbbbbbbbbbbbb",
                port: 0,
                implied_port: true,
                token: b"tok".to_vec(),
            },
            want_v4: false,
            want_v6: false,
        }
    );

    // 7. Timestamps near u64::MAX must not overflow/panic in Dht.
    let near_max = u64::MAX - 10;
    let mut dht = Dht::new(Config::default(), [7u8; 32], near_max);
    let peer = make_addr_v4(9);
    let gp = Krpc {
        t: b"t1".to_vec(),
        body: Body::Query {
            id: [3u8; 20],
            query: Query::GetPeers { info_hash: [4u8; 20] },
            want_v4: false,
            want_v6: false,
        },
        ro: false,
        ip: None,
        v: None,
    }
    .encode();
    let out = dht.on_packet(peer, &gp, near_max);
    let Out::Send { bytes, .. } = &out[0] else { panic!() };
    let Body::Response(r) = Krpc::decode(bytes).unwrap().body else { panic!() };
    let ann = Krpc {
        t: b"t2".to_vec(),
        body: Body::Query {
            id: [3u8; 20],
            query: Query::AnnouncePeer {
                info_hash: [4u8; 20],
                port: 6881,
                implied_port: false,
                token: r.token.unwrap(),
            },
            want_v4: false,
            want_v6: false,
        },
        ro: false,
        ip: None,
        v: None,
    }
    .encode();
    let _ = dht.on_packet(peer, &ann, near_max);
    let _ = dht.on_tick(u64::MAX);
    let _ = (PEER_TTL, RPC_TIMEOUT, TOKEN_ROTATE);
}

// ---------------------------------------------------------------------------
// 4. Session / Torrent edge cases & large swarm protocol invariants
// ---------------------------------------------------------------------------

#[test]
fn session_adversarial_bitfields_oob_and_overflow_hardening() {
    // 10 pieces -> ceil(10/8) = 2 bytes; bottom 6 bits of byte 1 are spare bits and MUST be 0.
    let layout = TorrentLayout::single("file.bin", 10 * BLOCK_SIZE as u64, BLOCK_SIZE).unwrap();
    let data = vec![0x42u8; layout.total_length as usize];
    let ih = InfoHashes::V1(InfoHashV1([0x11; 20]));

    let mut params = TorrentParams::new(ih, PeerId([1; 20]));
    params.layout = Some(layout.clone());
    params.verifier = Some(Box::new(Sha1Pieces::of(&data, BLOCK_SIZE)));
    let mut t = Torrent::new(params, 0);
    let _ = t.take_actions();

    // Malformed bitfield with non-zero spare bit -> Close(Peer(BadPiece)).
    let _ = t.add_peer(1, make_addr_v4(1), false, 0);
    let mut wire = make_handshake(ih.wire(), 2, true);
    Message::Bitfield(vec![0xff, 0xc1]).encode_into(&mut wire); // bit 0 of byte 1 is a spare bit!
    let acts = t.on_peer_bytes(1, &wire, 10);
    assert!(
        acts.contains(&Action::Close {
            peer: 1,
            reason: CloseReason::Peer(PeerError::BadPiece),
        }),
        "expected BadPiece close on non-zero spare bit, got {acts:?}"
    );

    // Malformed bitfield with wrong byte length -> Close(Peer(BadPiece)).
    let _ = t.add_peer(2, make_addr_v4(2), false, 10);
    let mut wire = make_handshake(ih.wire(), 3, true);
    Message::Bitfield(vec![0xff]).encode_into(&mut wire);
    let acts = t.on_peer_bytes(2, &wire, 20);
    assert!(acts.contains(&Action::Close {
        peer: 2,
        reason: CloseReason::Peer(PeerError::BadPiece),
    }));

    // OOB Have(10) -> Close(Peer(BadPiece)).
    let _ = t.add_peer(3, make_addr_v4(3), false, 20);
    let mut wire = make_handshake(ih.wire(), 4, true);
    Message::Have(10).encode_into(&mut wire);
    let acts = t.on_peer_bytes(3, &wire, 30);
    assert!(acts.contains(&Action::Close {
        peer: 3,
        reason: CloseReason::Peer(PeerError::BadPiece),
    }));

    // Valid peer sends duplicate Have, OOB block, unaligned block, and overflow Request.
    let _ = t.add_peer(4, make_addr_v4(4), false, 30);
    let mut wire = make_handshake(ih.wire(), 5, true);
    Message::Have(0).encode_into(&mut wire);
    Message::Have(0).encode_into(&mut wire); // duplicate have
    Message::Unchoke.encode_into(&mut wire);
    // Unexpected OOB piece block & unaligned offset block: counted as wasted, no panic.
    Message::Piece {
        piece: 999,
        begin: 0,
        data: vec![1; 16],
    }
    .encode_into(&mut wire);
    Message::Piece {
        piece: 0,
        begin: 13,
        data: vec![2; 16],
    }
    .encode_into(&mut wire);
    Message::Piece {
        piece: 0,
        begin: u32::MAX,
        data: vec![3; 16],
    }
    .encode_into(&mut wire);
    // Overflow Request from peer (begin + len overflows u32).
    Message::Request(BlockRef {
        piece: 0,
        begin: u32::MAX - 4,
        len: 16,
    })
    .encode_into(&mut wire);
    let _ = t.on_peer_bytes(4, &wire, 40);
    assert_eq!(t.num_peers(), 1);
    assert_eq!(t.stats(40).wasted, 48);

    // piece_at overflow and OOB file index safety.
    assert_eq!(t.piece_at(0, u64::MAX), Some(9));
    assert_eq!(t.piece_at(99, 0), None);

    // Near-u64::MAX timestamps do not panic on tick/wakeup.
    let _ = t.on_tick(u64::MAX - 5);
    let _ = t.next_wakeup();

    // Magnet / metadata-less torrent (0 pieces) handles ticks, stats, piece_at, pause/resume cleanly.
    let mut mag = Torrent::new(TorrentParams::new(ih, PeerId([2; 20])), 0);
    assert_eq!(mag.state(), TorrentState::DownloadingMetadata);
    assert_eq!(mag.piece_at(0, 0), None);
    assert_eq!(mag.stats(0).num_pieces, 0);
    assert_eq!(mag.stats(0).progress_ppm, 0);
    let _ = mag.on_tick(1_000);
    let _ = mag.set_sequential(true, 1_000);
    let _ = mag.set_deadline(0, 2_000, 1_000);
    let _ = mag.seek(0, 1_000);
}

#[test]
fn session_large_swarm_rarest_sequential_and_endgame_invariants() {
    let num_pieces: u32 = 4096;
    let piece_len: u32 = BLOCK_SIZE; // 1 block per piece for fast deterministic verification
    let layout = TorrentLayout::single("big.bin", num_pieces as u64 * piece_len as u64, piece_len).unwrap();
    let ih = InfoHashes::V1(InfoHashV1([0x5A; 20]));

    let mut params = TorrentParams::new(ih, PeerId([0xAA; 20]));
    params.layout = Some(layout.clone());
    params.config.max_connections = 80;
    params.config.peer.min_queue = 8;
    params.config.peer.max_queue = 64;
    let mut t = Torrent::new(params, 0);
    let _ = t.take_actions();

    // Connect 64 peers:
    // - Peers 1..=63 all have pieces 16..4096 (high availability = 63).
    // - Only Peer 64 has pieces 0..16 (rarest availability = 1) PLUS everything else.
    let mut common_bf = Bitfield::new(num_pieces);
    for p in 16..num_pieces {
        common_bf.set(p);
    }
    let full_bf = Bitfield::full(num_pieces);

    for k in 1..=63u32 {
        let _ = t.add_peer(k, make_addr_v4(k as usize), true, 100);
        // Send handshake + bitfield WITHOUT unchoke yet so nothing is picked until all bitfields are in.
        let mut pid = [0u8; 20];
        pid[..4].copy_from_slice(&k.to_be_bytes());
        let mut w = Handshake {
            reserved: Reserved::new(true, true, false, false),
            info_hash: ih.wire(),
            peer_id: pid,
        }
        .encode()
        .to_vec();
        Message::Bitfield(common_bf.as_bytes().to_vec()).encode_into(&mut w);
        let _ = t.on_peer_bytes(k, &w, 100);
    }

    // Add peer 64 with full bitfield + unchoke: rarest-first MUST pick pieces from 0..16 first!
    let _ = t.add_peer(64, make_addr_v4(64), true, 200);
    let w64 = make_peer_wire_handshake_bitfield_unchoke(ih.wire(), 64, &full_bf, true);
    let acts = t.on_peer_bytes(64, &w64, 200);
    let reqs = extract_requests(&acts);
    assert_eq!(reqs.len(), 8, "expected min_queue=8 initial requests");
    assert!(
        reqs.iter().all(|(_, b)| b.piece < 16),
        "rarest-first must pick availability-1 pieces 0..16 first, got {reqs:?}"
    );

    // Switch to sequential mode and unchoke peer 1 (which has 16..4096): must pick 16..24 in order!
    let _ = t.set_sequential(true, 300);
    let acts = t.on_peer_bytes(1, &Message::Unchoke.encode(), 300);
    let seq_reqs: Vec<u32> = extract_requests(&acts).into_iter().map(|(_, b)| b.piece).collect();
    assert_eq!(seq_reqs, vec![16, 17, 18, 19, 20, 21, 22, 23]);

    // Streaming playhead seek must prioritize header, footer, and seek window.
    let ph = Playhead {
        first: 0,
        last: num_pieces - 1,
        header: 2,
        footer: 2,
        position: 2000,
        window: 4,
        step: 1000,
    };
    let _ = t.set_playhead(ph, 400);
    let acts = t.on_peer_bytes(2, &Message::Unchoke.encode(), 400);
    let dl_reqs: Vec<u32> = extract_requests(&acts).into_iter().map(|(_, b)| b.piece).collect();
    assert!(
        dl_reqs.contains(&4094) && dl_reqs.contains(&4095) && dl_reqs.contains(&2000),
        "playhead footer & window pieces must be requested immediately, got {dl_reqs:?}"
    );

    // Endgame deduplication & cancellation test on a small 2-piece torrent.
    let small_layout = TorrentLayout::single("endgame.bin", 2 * BLOCK_SIZE as u64, BLOCK_SIZE).unwrap();
    let small_data = vec![0x77u8; 2 * BLOCK_SIZE as usize];
    let small_ih = InfoHashes::V1(InfoHashV1([0x99; 20]));
    let mut sp = TorrentParams::new(small_ih, PeerId([0xBB; 20]));
    sp.layout = Some(small_layout);
    sp.verifier = Some(Box::new(Sha1Pieces::of(&small_data, BLOCK_SIZE)));
    let mut et = Torrent::new(sp, 0);
    let _ = et.take_actions();
    let bf2 = Bitfield::full(2);

    let _ = et.add_peer(10, make_addr_v4(10), true, 0);
    let a1 = et.on_peer_bytes(10, &make_peer_wire_handshake_bitfield_unchoke(small_ih.wire(), 10, &bf2, true), 10);
    let r1 = extract_requests(&a1);
    assert_eq!(r1.len(), 2);

    // Second peer enters endgame and gets duplicate requests for the same 2 blocks.
    let _ = et.add_peer(20, make_addr_v4(20), true, 20);
    let a2 = et.on_peer_bytes(20, &make_peer_wire_handshake_bitfield_unchoke(small_ih.wire(), 20, &bf2, true), 20);
    let r2 = extract_requests(&a2);
    assert_eq!(r2.len(), 2);

    // Third peer gets 0 requests (MAX_REQUESTERS == 2).
    let _ = et.add_peer(30, make_addr_v4(30), true, 30);
    let a3 = et.on_peer_bytes(30, &make_peer_wire_handshake_bitfield_unchoke(small_ih.wire(), 30, &bf2, true), 30);
    assert!(extract_requests(&a3).is_empty());

    // Peer 20 delivers block 0 -> peer 10 MUST receive a Cancel for that block!
    let delivered = r2[0].1;
    let piece_msg = Message::Piece {
        piece: delivered.piece,
        begin: delivered.begin,
        data: vec![0x77u8; BLOCK_SIZE as usize],
    }
    .encode();
    let a_del = et.on_peer_bytes(20, &piece_msg, 40);
    let cancels = extract_cancels(&a_del);
    assert_eq!(cancels, vec![(10, delivered)], "endgame must cancel losing peer");

    // Disconnecting peer 10 frees remaining block if peer 20 also disconnects, so peer 30 picks it up.
    let _ = et.peer_closed(10, 50);
    let _ = et.peer_closed(20, 50);
    let a_tick = et.on_tick(1_050);
    let r3 = extract_requests(&a_tick);
    assert_eq!(r3.len(), 1, "peer 30 should pick up the remaining uncompleted piece");
    assert_ne!(r3[0].1.piece, delivered.piece);
}

#[test]
fn session_remove_cleans_owners_and_aliases() {
    let mut sess = Session::new(SessionConfig {
        max_active_downloads: 10,
        max_active_seeds: 10,
    });
    let layout = TorrentLayout::single("f.bin", BLOCK_SIZE as u64, BLOCK_SIZE).unwrap();
    let ih1 = InfoHashes::V1(InfoHashV1([0x10; 20]));
    let ih2 = InfoHashes::V1(InfoHashV1([0x20; 20]));

    let mut p1 = TorrentParams::new(ih1, PeerId([1; 20]));
    p1.layout = Some(layout.clone());
    let mut p2 = TorrentParams::new(ih2, PeerId([1; 20]));
    p2.layout = Some(layout);

    sess.add(Torrent::new(p1, 0), 0).unwrap();
    sess.add(Torrent::new(p2, 0), 0).unwrap();
    let _ = sess.connected(&ih1.wire(), 100, make_addr_v4(1), 10);
    let _ = sess.connected(&ih2.wire(), 200, make_addr_v4(2), 10);

    let gone = sess.remove(&ih1.wire(), 20);
    assert!(gone
        .iter()
        .any(|a| a.torrent == ih1.wire() && matches!(a.action, Action::Close { peer: 100, .. })));
    // Peer 100 bytes are now ignored; peer 200 is still routed to torrent 2.
    assert!(sess.on_peer_bytes(100, b"junk", 30).is_empty());
    let hs2 = make_handshake(ih2.wire(), 9, true);
    assert!(!sess.on_peer_bytes(200, &hs2, 30).is_empty());
}

#[test]
fn session_sequential_skips_inflight_pieces_across_peers() {
    let num_pieces: u32 = 16;
    let piece_len: u32 = 4 * BLOCK_SIZE; // 4 blocks per piece
    let layout = TorrentLayout::single("seq.bin", num_pieces as u64 * piece_len as u64, piece_len).unwrap();
    let ih = InfoHashes::V1(InfoHashV1([0x77; 20]));

    let mut params = TorrentParams::new(ih, PeerId([0x11; 20]));
    params.layout = Some(layout);
    params.config.peer.min_queue = 8;
    params.config.peer.max_queue = 8;
    let mut t = Torrent::new(params, 0);
    let _ = t.take_actions();
    let _ = t.set_sequential(true, 0);

    let full_bf = Bitfield::full(num_pieces);
    // Peer 1 takes pieces 0 and 1 (4 blocks each = 8 blocks total).
    let _ = t.add_peer(1, make_addr_v4(1), true, 10);
    let a1 = t.on_peer_bytes(1, &make_peer_wire_handshake_bitfield_unchoke(ih.wire(), 1, &full_bf, true), 10);
    let p1_pieces: Vec<u32> = extract_requests(&a1).into_iter().map(|(_, b)| b.piece).collect();
    assert_eq!(p1_pieces, vec![0, 0, 0, 0, 1, 1, 1, 1]);

    // Peer 2 MUST skip fully requested pieces 0 & 1 and pick sequential pieces 2 & 3 (NOT rarest-first).
    let _ = t.add_peer(2, make_addr_v4(2), true, 20);
    let a2 = t.on_peer_bytes(2, &make_peer_wire_handshake_bitfield_unchoke(ih.wire(), 2, &full_bf, true), 20);
    let p2_pieces: Vec<u32> = extract_requests(&a2).into_iter().map(|(_, b)| b.piece).collect();
    assert_eq!(p2_pieces, vec![2, 2, 2, 2, 3, 3, 3, 3]);
}

#[test]
fn dht_table_timeout_repl_skips_duplicate_addr_across_buckets() {
    let own = [0u8; 20];
    let mut table = Table::new(own, 0);

    // Split own bucket so bucket 0 (MSB=1) and bucket 1 (01...) are distinct buckets.
    for i in 0..K as u8 {
        let mut id = [0u8; 20];
        id[0] = 0x80;
        id[19] = i + 1;
        table.insert(id, make_addr_v4(10 + i as usize), 1, true);
    }
    for i in 0..K as u8 {
        let mut id = [0u8; 20];
        id[0] = 0x40;
        id[19] = i + 1;
        table.insert(id, make_addr_v4(100 + i as usize), 1, true);
    }
    assert!(table.bucket_count() >= 2);

    // Add (id_r, shared_addr) to bucket 0's replacement cache (bucket 0 is full).
    let shared_addr = make_addr_v4(999);
    let mut id_r = [0u8; 20];
    id_r[0] = 0x80;
    id_r[19] = 0xfe;
    table.insert(id_r, shared_addr, 2, true);

    // Now insert (id_j, shared_addr) into a different bucket (bucket >= 2, prefix 00...).
    let mut id_j = [0u8; 20];
    id_j[0] = 0x20;
    id_j[19] = 0x01;
    table.insert(id_j, shared_addr, 3, true);

    // Trigger 3 timeouts on a node in bucket 0: id_r MUST NOT be promoted because shared_addr is live in id_j.
    let victim = table.nodes().find(|e| e.id[0] == 0x80).map(|e| (e.id, e.addr)).unwrap();
    for _ in 0..5 {
        table.on_timeout(&victim.0, &victim.1);
    }
    assert!(!table.nodes().any(|e| e.id == id_r), "duplicate addr from repl must not be promoted");

    // Verify no duplicate PeerAddr exists anywhere in the table and len() matches nodes().count().
    let mut seen_addrs = BTreeSet::new();
    for e in table.nodes() {
        assert!(seen_addrs.insert(e.addr), "duplicate addr {:?} in routing table", e.addr);
    }
    assert_eq!(table.len(), table.nodes().count());

    // After id_j times out 5 times, shared_addr is completely removed and can be cleanly re-inserted.
    for _ in 0..5 {
        table.on_timeout(&id_j, &shared_addr);
    }
    assert!(!table.nodes().any(|e| e.addr == shared_addr));
    assert_eq!(table.len(), table.nodes().count());
    table.insert(id_r, shared_addr, 4, true);
    assert!(table.nodes().any(|e| e.id == id_r && e.addr == shared_addr));
    assert_eq!(table.len(), table.nodes().count());
}

// ---------------------------------------------------------------------------
// 5. Ignored Performance Benchmark Harness (run with --release -- --ignored --nocapture)
// ---------------------------------------------------------------------------

fn stats_ns(mut samples: Vec<u128>) -> (u128, u128, u128) {
    samples.sort_unstable();
    let n = samples.len();
    let min = samples[0];
    let p50 = samples[n / 2];
    let p99 = samples[(n * 99) / 100];
    (min, p50, p99)
}

fn bench<F: FnMut()>(name: &str, warmup: usize, iters: usize, mut f: F) {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_nanos());
    }
    let (min, p50, p99) = stats_ns(samples);
    println!(
        "{name:<44} min={:>9.2} us  p50={:>9.2} us  p99={:>9.2} us",
        min as f64 / 1000.0,
        p50 as f64 / 1000.0,
        p99 as f64 / 1000.0
    );
}

#[test]
#[ignore]
fn bench_torrent_session_and_dht() {
    println!("\n=== sex-torrent Session & DHT Benchmark (--release) ===");

    // ---- DHT 1: BEP-42 validation & CRC32C ----
    {
        let mut rng = Rng::new(0x1111_2222);
        let v4_cases: Vec<(NodeId, Ip)> = (0..4096)
            .map(|i| {
                let ip = make_addr_v4(i).ip;
                let id = bep42_node_id(&ip, i as u8, &rng.node_id());
                (id, ip)
            })
            .collect();
        let v6_cases: Vec<(NodeId, Ip)> = (0..4096)
            .map(|i| {
                let ip = make_addr_v6(i).ip;
                let id = bep42_node_id(&ip, i as u8, &rng.node_id());
                (id, ip)
            })
            .collect();
        let payload64k: Vec<u8> = (0..65536).map(|_| rng.next_u32() as u8).collect();

        bench("dht/bep42_valid_4096_v4_and_v6", 10, 60, || {
            let mut ok = 0u32;
            for (id, ip) in &v4_cases {
                ok += bep42_valid(black_box(id), black_box(ip)) as u32;
            }
            for (id, ip) in &v6_cases {
                ok += bep42_valid(black_box(id), black_box(ip)) as u32;
            }
            black_box(ok);
        });

        bench("dht/crc32c_64kib", 10, 60, || {
            black_box(crc32c(black_box(&payload64k)));
        });
    }

    // ---- DHT 2: Routing Table insert + closest-K on 1,024+ nodes ----
    {
        let table = build_large_table(1_024, 0x3333_4444);
        let mut rng = Rng::new(0x5555_6666);
        let targets: Vec<NodeId> = (0..256).map(|_| rng.node_id()).collect();

        bench("dht/table_closest_k8_x256_on_1024_nodes", 10, 60, || {
            let mut sum = 0usize;
            for t in &targets {
                let c = table.closest(black_box(t), K);
                sum += c.len();
                black_box(c);
            }
            black_box(sum);
        });

        bench("dht/table_closest_k16_x256_on_1024_nodes", 10, 60, || {
            let mut sum = 0usize;
            for t in &targets {
                let c = table.closest(black_box(t), K * 2);
                sum += c.len();
                black_box(c);
            }
            black_box(sum);
        });

        let ins_nodes: Vec<(NodeId, PeerAddr)> = (0..1024)
            .map(|i| (rng.node_id(), make_addr_v4(50_000 + i)))
            .collect();
        bench("dht/table_insert_1024_nodes", 5, 40, || {
            let mut tbl = Table::new([0u8; 20], 0);
            for (id, addr) in &ins_nodes {
                tbl.insert(black_box(*id), black_box(*addr), 1_000, true);
            }
            black_box(tbl.len());
        });
    }

    // ---- DHT 3: KRPC encode + decode ----
    {
        let mut rng = Rng::new(0x7777_8888);
        let resp = Krpc {
            t: b"ab".to_vec(),
            body: Body::Response(Reply {
                id: rng.node_id(),
                nodes: (0..8).map(|i| (rng.node_id(), make_addr_v4(i))).collect(),
                nodes6: (0..8).map(|i| (rng.node_id(), make_addr_v6(i))).collect(),
                values: (0..50).map(|i| make_addr_v4(100 + i)).collect(),
                token: Some(b"12345678".to_vec()),
            }),
            ro: false,
            ip: Some(make_addr_v4(999)),
            v: Some(b"SX01".to_vec()),
        };
        let encoded_resp = resp.encode();
        let query = Krpc {
            t: b"q1".to_vec(),
            body: Body::Query {
                id: rng.node_id(),
                query: Query::GetPeers { info_hash: rng.node_id() },
                want_v4: true,
                want_v6: true,
            },
            ro: false,
            ip: None,
            v: Some(b"SX01".to_vec()),
        };
        let encoded_query = query.encode();

        bench("dht/krpc_encode_resp_8n_8n6_50v_x200", 10, 60, || {
            let mut tot = 0usize;
            for _ in 0..200 {
                let b = black_box(&resp).encode();
                tot += b.len();
                black_box(b);
            }
            black_box(tot);
        });

        bench("dht/krpc_decode_resp_8n_8n6_50v_x200", 10, 60, || {
            let mut tot = 0usize;
            for _ in 0..200 {
                let m = Krpc::decode(black_box(&encoded_resp)).unwrap();
                tot += m.t.len();
                black_box(m);
            }
            black_box(tot);
        });

        bench("dht/krpc_roundtrip_query_x500", 10, 60, || {
            let mut tot = 0usize;
            for _ in 0..500 {
                let e = black_box(&query).encode();
                let d = Krpc::decode(black_box(&encoded_query)).unwrap();
                tot += e.len() + d.t.len();
                black_box((e, d));
            }
            black_box(tot);
        });
    }

    // ---- DHT 4: End-to-end Dht::on_packet find_node/get_peers on populated node ----
    {
        let mut rng = Rng::new(0x9999_0001);
        let mut dht = Dht::new(Config { v6: false, ..Config::default() }, [9u8; 32], 0);
        // Populate routing table with incoming pings across deep prefix buckets.
        let own = dht.node_id(false);
        for seq in 0..1_200usize {
            let pref = seq % 140;
            let mut id = own;
            id[pref / 8] ^= 0x80u8 >> (pref % 8);
            let r = rng.node_id();
            for bit in (pref + 1)..160 {
                let byte = bit / 8;
                let mask = 0x80u8 >> (bit % 8);
                id[byte] = (id[byte] & !mask) | (r[byte] & mask);
            }
            let ping = Krpc {
                t: (seq as u16).to_be_bytes().to_vec(),
                body: Body::Query {
                    id,
                    query: Query::Ping,
                    want_v4: false,
                    want_v6: false,
                },
                ro: false,
                ip: None,
                v: None,
            }
            .encode();
            let _ = dht.on_packet(make_addr_v4(seq), &ping, 1_000);
        }
        let queries: Vec<(PeerAddr, Vec<u8>)> = (0..100)
            .map(|i| {
                let pkt = Krpc {
                    t: b"fn".to_vec(),
                    body: Body::Query {
                        id: rng.node_id(),
                        query: Query::FindNode { target: rng.node_id() },
                        want_v4: true,
                        want_v6: false,
                    },
                    ro: true,
                    ip: None,
                    v: None,
                }
                .encode();
                (make_addr_v4(90_000 + i), pkt)
            })
            .collect();

        bench("dht/on_packet_find_node_x100_on_full_dht", 5, 40, || {
            let mut sent = 0usize;
            for (from, pkt) in &queries {
                let out = dht.on_packet(black_box(*from), black_box(pkt), 2_000);
                sent += out.len();
                black_box(out);
            }
            black_box(sent);
        });
    }

    // ---- Session 1: 4,096 pieces x 64 peers bitfield ingestion + rarest-first pick ----
    {
        let num_pieces: u32 = 4096;
        let piece_len: u32 = 4 * BLOCK_SIZE; // 64 KiB pieces, 4 blocks/piece
        let layout = TorrentLayout::single("swarm4k.bin", num_pieces as u64 * piece_len as u64, piece_len).unwrap();
        let ih = InfoHashes::V1(InfoHashV1([0x33; 20]));
        let mut rng = Rng::new(0xAAAA_BBBB);

        // Pre-build 64 peer bitfields (50%-85% random coverage) + wire payloads.
        let peer_wires: Vec<(PeerKey, PeerAddr, Vec<u8>)> = (1..=64u32)
            .map(|k| {
                let mut bf = Bitfield::new(num_pieces);
                let thresh = 50 + (k % 35);
                for p in 0..num_pieces {
                    if (rng.next_u32() % 100) < thresh {
                        bf.set(p);
                    }
                }
                let wire = make_peer_wire_handshake_bitfield_unchoke(ih.wire(), k, &bf, true);
                (k, make_addr_v4(k as usize), wire)
            })
            .collect();

        bench("session/ingest_64_bitfields_4096p_rarest", 3, 25, || {
            let mut p = TorrentParams::new(ih, PeerId([1; 20]));
            p.layout = Some(layout.clone());
            p.config.max_connections = 80;
            p.config.peer.min_queue = 16;
            let mut t = Torrent::new(p, 0);
            let _ = t.take_actions();
            let mut req_cnt = 0usize;
            for (k, addr, wire) in &peer_wires {
                let _ = t.add_peer(*k, *addr, true, 100);
                let acts = t.on_peer_bytes(*k, black_box(wire), 100);
                req_cnt += acts.len();
            }
            black_box(req_cnt);
        });

        // Pre-build swarm and measure steady-state on_tick + unchoke + fill + have ingestion.
        let mut p = TorrentParams::new(ih, PeerId([1; 20]));
        p.layout = Some(layout.clone());
        p.config.max_connections = 80;
        p.config.peer.min_queue = 16;
        p.config.peer.max_queue = 64;
        let mut swarm = Torrent::new(p, 0);
        let _ = swarm.take_actions();
        // Also populate 1,500 known peers to exercise connect_more.
        let known_addrs: Vec<PeerAddr> = (1000..2500).map(make_addr_v4).collect();
        let _ = swarm.add_peers(&known_addrs, 0);
        for (k, addr, wire) in &peer_wires {
            let _ = swarm.add_peer(*k, *addr, true, 100);
            let _ = swarm.on_peer_bytes(*k, wire, 100);
            let _ = swarm.on_peer_bytes(*k, &Message::Interested.encode(), 100);
        }

        // Prepare Have bursts (64 peers x 8 haves).
        let have_wires: Vec<Vec<u8>> = (0..64)
            .map(|k| {
                let mut w = Vec::new();
                for j in 0..8u32 {
                    Message::Have(((k * 61 + j * 17) as u32) % num_pieces).encode_into(&mut w);
                }
                w
            })
            .collect();

        let mut tick_now: Millis = 1_000;
        bench("session/tick_unchoke_fill_64p_4096p_x10", 5, 40, || {
            let mut n = 0usize;
            for _ in 0..10 {
                tick_now += 10_000;
                let a = swarm.on_tick(tick_now);
                n += a.len();
            }
            black_box(n);
        });

        let mut have_now: Millis = tick_now + 100;
        bench("session/have_burst_64p_x8_4096p", 5, 40, || {
            let mut n = 0usize;
            have_now += 10;
            for (idx, w) in have_wires.iter().enumerate() {
                let a = swarm.on_peer_bytes((idx + 1) as u32, black_box(w), have_now);
                n += a.len();
            }
            black_box(n);
        });

        // Sequential + playhead seek picking across 64 peers on 4,096 pieces.
        let _ = swarm.set_sequential(true, have_now);
        let mut seek_pos = 100u32;
        bench("session/seq_seek_fill_64p_4096p", 5, 40, || {
            seek_pos = (seek_pos + 137) % (num_pieces - 64);
            let a = swarm.set_playhead(
                Playhead {
                    first: 0,
                    last: num_pieces - 1,
                    header: 2,
                    footer: 2,
                    position: seek_pos,
                    window: 16,
                    step: 500,
                },
                have_now,
            );
            black_box(a.len());
        });
    }

    // ---- Session 2: Endgame scheduling across 64 peers (8 pieces left, 4 blocks/piece) ----
    {
        let num_pieces: u32 = 4096;
        let piece_len: u32 = 4 * BLOCK_SIZE;
        let layout = TorrentLayout::single("endgame4k.bin", num_pieces as u64 * piece_len as u64, piece_len).unwrap();
        let ih = InfoHashes::V1(InfoHashV1([0x44; 20]));
        let mut have_almost_all = Bitfield::full(num_pieces);
        for p in (num_pieces - 8)..num_pieces {
            have_almost_all.clear(p);
        }
        let peer_bf = Bitfield::full(num_pieces);
        let peer_wires: Vec<(PeerKey, PeerAddr, Vec<u8>)> = (1..=64u32)
            .map(|k| {
                let wire = make_peer_wire_handshake_bitfield_unchoke(ih.wire(), k, &peer_bf, true);
                (k, make_addr_v4(k as usize), wire)
            })
            .collect();

        bench("session/endgame_64p_4096p_8left", 5, 40, || {
            let mut p = TorrentParams::new(ih, PeerId([2; 20]));
            p.layout = Some(layout.clone());
            p.have = Some(have_almost_all.clone());
            p.config.max_connections = 80;
            p.config.peer.min_queue = 16;
            let mut t = Torrent::new(p, 0);
            let _ = t.take_actions();
            let mut total = 0usize;
            for (k, addr, wire) in &peer_wires {
                let _ = t.add_peer(*k, *addr, true, 100);
                let a = t.on_peer_bytes(*k, black_box(wire), 100);
                total += a.len();
            }
            let a = t.on_tick(1_100);
            total += a.len();
            black_box(total);
        });
    }

    let _ = BTreeSet::<u32>::new();
    let _ = DiskOp::DiscardPart { piece: 0 };
    let _ = Event::Peers { lookup: 0, peers: Vec::new() };
    let _ = TorrentState::Downloading;
}
