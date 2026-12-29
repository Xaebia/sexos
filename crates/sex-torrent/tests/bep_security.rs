// SPDX-License-Identifier: GPL-3.0-only
//! Security regression tests for BEP-9 (`ut_metadata`) and BEP-52 (Merkle trees).
use sex_torrent::extension::{
    decode_upload_only, metadata_piece, verify_info, ExtHandshake, MetadataAssembler,
    MetadataMsg, MetadataProgress, PexMsg, RemoteExt, MAX_METADATA, METADATA_PIECE,
};
use sex_torrent::merkle::{
    climb, file_root, leaf_hashes, num_leaves, piece_hash, piece_layer, proof_layers_to_root,
    root_padded, split_hashes, tree_height, verify_hashes, verify_piece_layer, FileHasher,
    HashRequest, Hashes, MerkleTree, MAX_HEIGHT, MAX_REQUEST_HASHES, ZERO,
};
use sex_torrent::{InfoHashV1, InfoHashV2, InfoHashes};
use sha1::Sha1;
use sha2::{Digest, Sha256};

fn make_info(size: usize) -> Vec<u8> {
    let mut info = b"d6:lengthi1e4:name1:x12:piece lengthi16384e6:pieces".to_vec();
    let prefix_and_suffix = info.len() + 8; // generous margin for "<len>:" + "e"
    let pad = size.saturating_sub(prefix_and_suffix);
    info.extend_from_slice(format!("{pad}:").as_bytes());
    info.extend(core::iter::repeat_n(b'a', pad));
    info.push(b'e');
    info
}

fn hashes_of(info: &[u8]) -> (InfoHashV1, InfoHashV2) {
    let mut h1 = [0u8; 20];
    h1.copy_from_slice(&Sha1::digest(info));
    let mut h2 = [0u8; 32];
    h2.copy_from_slice(&Sha256::digest(info));
    (InfoHashV1(h1), InfoHashV2(h2))
}

// ---------------------------------------------------------------- BEP-9 / BEP-10 / BEP-11

#[test]
fn bep9_assembler_rejects_huge_and_uncommitted_sizes() {
    let info = make_info(40_000);
    let (h1, h2) = hashes_of(&info);
    let mut a = MetadataAssembler::new(InfoHashes::Hybrid(h1, h2));

    // Reject impossible announced sizes without mutating state.
    assert!(!a.set_size(0));
    assert!(!a.set_size(MAX_METADATA + 1));
    assert!(!a.set_size(u32::MAX));
    assert_eq!(a.size(), 0);

    // Hostile on_data messages MUST NOT poison self.size before validation passes.
    assert_eq!(
        a.on_data(99, 0, MAX_METADATA + 1, &vec![0u8; METADATA_PIECE as usize]),
        MetadataProgress::Incomplete
    );
    assert_eq!(a.size(), 0);

    assert_eq!(
        a.on_data(99, 0, u32::MAX, &vec![0u8; METADATA_PIECE as usize]),
        MetadataProgress::Incomplete
    );
    assert_eq!(a.size(), 0);

    assert_eq!(
        a.on_data(99, u32::MAX, 1024, &[]),
        MetadataProgress::Incomplete
    );
    assert_eq!(a.size(), 0);

    assert_eq!(
        a.on_data(99, 0, MAX_METADATA, &[1u8]), // wrong piece length
        MetadataProgress::Incomplete
    );
    assert_eq!(a.size(), 0);

    assert_eq!(
        a.on_data(99, 4096, MAX_METADATA, &vec![0u8; METADATA_PIECE as usize]), // piece past end
        MetadataProgress::Incomplete
    );
    assert_eq!(a.size(), 0);

    // Now the honest swarm completes the real metadata seamlessly.
    let mut progress = MetadataProgress::Incomplete;
    for p in 0..info.len().div_ceil(METADATA_PIECE as usize) as u32 {
        if let MetadataMsg::Data { piece, total_size, data } = metadata_piece(&info, p) {
            progress = a.on_data(1 + p, piece, total_size, &data);
        } else {
            panic!("expected metadata data for piece {p}");
        }
    }
    assert_eq!(progress, MetadataProgress::Done(info.clone()));
    assert!(verify_info(&InfoHashes::V1(h1), &info));
    assert!(verify_info(&InfoHashes::V2(h2), &info));
    assert!(verify_info(&InfoHashes::Hybrid(h1, h2), &info));
    assert!(!verify_info(&InfoHashes::Hybrid(h1, InfoHashV2([0xff; 32])), &info));
}

#[test]
fn bep9_metadata_msg_strict_bounds() {
    // Piece index == MAX_METADATA / METADATA_PIECE (4096) is out of range.
    let past_end_piece = MAX_METADATA / METADATA_PIECE;
    assert_eq!(MetadataMsg::decode(&MetadataMsg::Request(past_end_piece).encode()), None);
    assert_eq!(MetadataMsg::decode(&MetadataMsg::Reject(past_end_piece).encode()), None);
    assert_eq!(MetadataMsg::decode(&MetadataMsg::Request(u32::MAX).encode()), None);

    // Trailing garbage on Request / Reject is refused.
    let mut req_junk = MetadataMsg::Request(0).encode();
    req_junk.extend_from_slice(b"junk");
    assert_eq!(MetadataMsg::decode(&req_junk), None);
    let mut rej_junk = MetadataMsg::Reject(0).encode();
    rej_junk.push(0);
    assert_eq!(MetadataMsg::decode(&rej_junk), None);

    // Data message with piece past total_size is refused.
    let bad_piece = MetadataMsg::Data {
        piece: 1,
        total_size: 100,
        data: vec![0u8; 100],
    };
    assert_eq!(MetadataMsg::decode(&bad_piece.encode()), None);

    // Data message with mismatched piece byte length is refused.
    let bad_len = MetadataMsg::Data {
        piece: 0,
        total_size: 20_000,
        data: vec![0u8; 100],
    };
    assert_eq!(MetadataMsg::decode(&bad_len.encode()), None);

    // Data message with total_size > MAX_METADATA or 0 is refused.
    let too_big = MetadataMsg::Data {
        piece: 0,
        total_size: MAX_METADATA + 1,
        data: vec![0u8; METADATA_PIECE as usize],
    };
    assert_eq!(MetadataMsg::decode(&too_big.encode()), None);
    let zero_total = MetadataMsg::Data { piece: 0, total_size: 0, data: vec![] };
    assert_eq!(MetadataMsg::decode(&zero_total.encode()), None);

    // Oversized message bomb is refused before bencode parsing.
    let bomb = vec![b'd'; METADATA_PIECE as usize + 8192];
    assert_eq!(MetadataMsg::decode(&bomb), None);

    // Boundary: last valid piece at exact MAX_METADATA round-trips cleanly.
    let last_piece = past_end_piece - 1;
    let boundary = MetadataMsg::Data {
        piece: last_piece,
        total_size: MAX_METADATA,
        data: vec![0x5a; METADATA_PIECE as usize],
    };
    assert_eq!(MetadataMsg::decode(&boundary.encode()), Some(boundary));

    // metadata_piece handles huge/out-of-range piece indices and oversized info safely.
    assert_eq!(metadata_piece(b"abcd", u32::MAX), MetadataMsg::Reject(u32::MAX));
    assert_eq!(metadata_piece(b"abcd", past_end_piece), MetadataMsg::Reject(past_end_piece));
    assert_eq!(metadata_piece(&[], 0), MetadataMsg::Reject(0));
    let oversized_info = vec![0u8; MAX_METADATA as usize + 1];
    assert_eq!(metadata_piece(&oversized_info, 0), MetadataMsg::Reject(0));
}

#[test]
fn bep10_bep11_bep21_hardening() {
    // Duplicate key in `m`: first entry wins, matching id_of and RemoteExt::update.
    let dup = b"d1:md11:ut_metadatai7e11:ut_metadatai0e0:i3eee";
    let h = ExtHandshake::decode(dup).unwrap();
    assert_eq!(h.id_of("ut_metadata"), Some(7));
    assert_eq!(h.id_of(""), None);
    let mut remote = RemoteExt::default();
    remote.update(&h);
    assert_eq!(remote.ut_metadata, 7);

    // Oversized extended handshake and PEX bombs are refused.
    assert!(ExtHandshake::decode(&vec![b' '; 70_000]).is_none());
    assert!(PexMsg::decode(&vec![b' '; 70_000]).is_none());

    // Strict 1-byte BEP-21 upload_only decoding.
    assert_eq!(decode_upload_only(&[0]), Some(false));
    assert_eq!(decode_upload_only(&[1]), Some(true));
    assert_eq!(decode_upload_only(&[]), None);
    assert_eq!(decode_upload_only(&[0, 1]), None);
}

// ---------------------------------------------------------------- BEP-52 Merkle

#[test]
fn bep52_overflow_and_oom_bounds_do_not_panic() {
    let data = vec![0x42u8; 8 * 16_384];
    let len = data.len() as u64;
    let root = file_root(&data).unwrap();
    let tree = MerkleTree::from_leaves(leaf_hashes(&data), len).unwrap();

    // uncle_count must saturate instead of panicking/wrapping on u32::MAX.
    for proof_layers in [u32::MAX, u32::MAX - 1, 1000] {
        for length in [0, 1, 2, 512, u32::MAX] {
            let req = HashRequest {
                pieces_root: root,
                base_layer: 0,
                index: 0,
                length,
                proof_layers,
            };
            let _ = req.uncle_count();
            assert!(!req.is_valid_for(len));
            assert!(tree.answer(&req).is_none());
        }
    }

    // Specific regression: length = 2, proof_layers = u32::MAX must NOT wrap to 0 uncles.
    let wrap_req = HashRequest {
        pieces_root: root,
        base_layer: 0,
        index: 0,
        length: 2,
        proof_layers: u32::MAX,
    };
    assert_eq!(wrap_req.uncle_count(), u32::MAX - 1);

    // Huge base_layer / index / length / file_length must be rejected cleanly.
    let hostile_reqs = [
        HashRequest { pieces_root: root, base_layer: u32::MAX, index: 0, length: 2, proof_layers: 0 },
        HashRequest { pieces_root: root, base_layer: 64, index: 0, length: 2, proof_layers: 0 },
        HashRequest { pieces_root: root, base_layer: 0, index: u32::MAX, length: 2, proof_layers: 0 },
        HashRequest { pieces_root: root, base_layer: 0, index: u32::MAX - 1, length: 2, proof_layers: 0 },
        HashRequest { pieces_root: root, base_layer: 0, index: 0, length: MAX_REQUEST_HASHES * 2, proof_layers: 0 },
        HashRequest { pieces_root: root, base_layer: 0, index: 0, length: u32::MAX, proof_layers: 0 },
        HashRequest { pieces_root: root, base_layer: 0, index: 0, length: 3, proof_layers: 0 },
        HashRequest { pieces_root: root, base_layer: 0, index: 1, length: 2, proof_layers: 0 },
    ];
    for req in hostile_reqs {
        assert!(!req.is_valid_for(len), "req unexpectedly valid: {req:?}");
        assert!(!req.is_valid_for(u64::MAX), "req unexpectedly valid for u64::MAX: {req:?}");
        assert!(tree.answer(&req).is_none());
        let h = Hashes { request: req, hashes: vec![ZERO; 4] };
        assert!(climb(&h, len).is_none());
        assert!(!verify_hashes(&h, len, &root));
    }

    // MerkleTree::node must not panic on huge layer shift.
    assert!(tree.node(64, 0).is_none());
    assert!(tree.node(u32::MAX, 0).is_none());
    assert!(tree.node(0, u64::MAX).is_none());

    // Hashes::parse enforces MAX_REQUEST_HASHES + MAX_HEIGHT cap.
    let over_cap = vec![0u8; HashRequest::LEN + 32 * (MAX_REQUEST_HASHES as usize + MAX_HEIGHT as usize + 1)];
    assert!(Hashes::parse(&over_cap).is_none());
    let at_cap = vec![0u8; HashRequest::LEN + 32 * (MAX_REQUEST_HASHES as usize + MAX_HEIGHT as usize)];
    assert!(Hashes::parse(&at_cap).is_some());

    // root_padded with non-power-of-two usize::MAX must terminate cleanly without panic/loop.
    let _ = root_padded(&[ZERO], 0, usize::MAX);

    // Huge piece lengths / file lengths must be rejected without shift overflow.
    assert!(piece_layer(&[ZERO], 1u64 << 55).is_none());
    assert!(piece_hash(&[0u8; 16], 1u64 << 55, 1u64 << 56).is_none());
    assert!(FileHasher::new(1u64 << 55).is_none());
    assert!(MerkleTree::from_leaves(vec![ZERO], u64::MAX).is_none());
    assert!(MerkleTree::from_piece_layer(vec![ZERO], 32_768, u64::MAX).is_none());
    assert!(!verify_piece_layer(&[ZERO], 32_768, u64::MAX, &ZERO));
    assert!(split_hashes(&[0u8; 31]).is_none());
}

#[test]
fn bep52_valid_round_trip() {
    let piece_length = 4 * 16_384;
    let data: Vec<u8> = (0..(19 * 16_384 + 321) as u32)
        .map(|i| (i.wrapping_mul(131) ^ (i >> 9)) as u8)
        .collect();
    let len = data.len() as u64;

    let mut hasher = FileHasher::new(piece_length).unwrap();
    for chunk in data.chunks(5_000) {
        hasher.update(chunk);
    }
    let out = hasher.finish();
    let root = out.root.unwrap();
    assert_eq!(Some(root), file_root(&data));
    assert!(verify_piece_layer(&out.piece_layer, piece_length, len, &root));

    let seed = MerkleTree::from_leaves(leaf_hashes(&data), len).unwrap();
    let peer = MerkleTree::from_piece_layer(out.piece_layer.clone(), piece_length, len).unwrap();
    assert_eq!(seed.root(), root);
    assert_eq!(peer.root(), root);

    // Leaf-level proof from seed verifies end-to-end.
    let req = HashRequest {
        pieces_root: root,
        base_layer: 0,
        index: 4,
        length: 4,
        proof_layers: proof_layers_to_root(len, 0),
    };
    let wire = seed.answer(&req).unwrap().encode();
    let parsed = Hashes::parse(&wire).unwrap();
    assert!(verify_hashes(&parsed, len, &root));

    // Tampered hash fails constant-time verification.
    let mut bad = parsed.clone();
    bad.hashes[1][15] ^= 0x80;
    assert!(!verify_hashes(&bad, len, &root));

    // Piece-layer proof from peer matches seed and verifies against root.
    let pl_base = (piece_length / 16_384).trailing_zeros();
    let pl_width = (num_leaves(len) >> pl_base) as u32;
    let pl_req = HashRequest {
        pieces_root: root,
        base_layer: pl_base,
        index: 0,
        length: pl_width,
        proof_layers: proof_layers_to_root(len, pl_base),
    };
    let from_seed = seed.answer(&pl_req).unwrap();
    let from_peer = peer.answer(&pl_req).unwrap();
    assert_eq!(from_seed, from_peer);
    assert!(verify_hashes(&from_peer, len, &root));
    assert_eq!(climb(&from_peer, len).unwrap().0, tree_height(len));
}
