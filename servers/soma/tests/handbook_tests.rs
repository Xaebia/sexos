// SPDX-License-Identifier: GPL-3.0-only
//! Integration tests and `--release` `black_box` benchmark for
//! `servers/soma/src/handbook.rs` (M6-B).

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::hint::black_box;
use std::time::Instant;

use soma::crypto;
use soma::{
    HandbookEntry, HandbookError, HandbookStore, WoodshopRoute, WoodshopRouter,
    HANDBOOK_HEADER_LEN, HANDBOOK_MAGIC,
};

fn build_sexos_1024_dataset() -> Vec<(String, String, String)> {
    let mut rows = Vec::with_capacity(1024);
    let anchors: &[(&str, &str, &str)] = &[
        ("SYS_ENDPOINT", "syscall", "SYS_ENDPOINT=105"),
        ("AWCC_GMODE", "acpi", "AWCC_GMODE=0xAB"),
        ("NV90B5", "nvk", "NV90B5=FERMI_DMA_COPY_A class 0x90B5"),
        ("SXP9_MAGIC", "ipc", "SXP9_MAGIC=0x53585039 (\"SXP9\")"),
        ("X9MS_MAGIC", "cluster", "X9MS_MAGIC=0x58394D53 (\"X9MS\")"),
        ("HUGE_PAGE_2MIB", "pku", "HUGE_PAGE_2MIB=2097152"),
        ("MAX_EPOCH_FLIP_NS", "pku", "MAX_EPOCH_FLIP_NS=10000"),
        ("CAP_BASE_WEIGHTS_READ", "staging", "CAP_BASE_WEIGHTS_READ=1<<0"),
        ("CAP_NET", "staging", "CAP_NET=1<<3 (denied in staging)"),
        ("NVC7C0", "nvk", "NVC7C0=AMPERE_COMPUTE_B class 0xC7C0"),
        ("PCI_BAR0_OFFSET", "pci", "PCI_BAR0_OFFSET=0x10"),
        ("PCI_VENDOR_NVIDIA", "pci", "PCI_VENDOR_NVIDIA=0x10DE"),
        ("PCI_VENDOR_AMD", "pci", "PCI_VENDOR_AMD=0x1002"),
        ("MSR_IA32_PKRS", "cpu", "MSR_IA32_PKRS=0x06E1"),
        ("SOMA_HB1_MAGIC", "handbook", "SOMA_HB1_MAGIC=\"SOMA-HB1\""),
        (
            "soma::crypto::ct_eq_32",
            "api",
            "pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool",
        ),
    ];

    for &(k, ns, v) in anchors {
        rows.push((String::from(k), String::from(ns), String::from(v)));
    }

    // Fill remaining entries to 1,024 with diverse SexOS-style syscall, PCI, NVK, API, and constant specs.
    let namespaces = ["syscall", "acpi", "nvk", "pci", "ipc", "pku", "api", "const"];
    let mut i = rows.len();
    while i < 1024 {
        let idx = i - anchors.len();
        let ns = namespaces[idx % namespaces.len()];
        let (key, verbatim) = match idx % 8 {
            0 => (
                format!("SYS_SEXOS_OP_{idx:04}"),
                format!("SYS_SEXOS_OP_{idx:04}={}", 106 + idx),
            ),
            1 => (
                format!("AWCC_REG_{idx:04}"),
                format!("AWCC_REG_{idx:04}=0x{:04X} (thermal/fan EC register)", 0x0100 + idx),
            ),
            2 => (
                format!("NV{:04X}", 0x9100 + idx),
                format!("NV{:04X}=NVK_ENGINE_DESC class=0x{:04X} dma_align=256", 0x9100 + idx, 0x9100 + idx),
            ),
            3 => (
                format!("PCI_CFG_OFF_{idx:04}"),
                format!("PCI_CFG_OFF_{idx:04}=0x{:04X} size=4 rw=RO", (idx * 4) & 0x0FFF),
            ),
            4 => (
                format!("SXP9_OP_{idx:04}"),
                format!("SXP9_OP_{idx:04}=0x{:04X} flags=SEALED", 0x2000 + idx),
            ),
            5 => (
                format!("PKU_DOMAIN_KEY_{idx:04}"),
                format!("PKU_DOMAIN_KEY_{idx:04}={} pkru_ro=0x{:08X}", 1 + (idx % 15), 2u32 << ((idx % 15) * 2)),
            ),
            6 => (
                format!("soma::mod_{idx:04}::entry_{idx:04}"),
                format!("pub fn entry_{idx:04}(x: u32) -> Result<u64, HandbookError>"),
            ),
            _ => (
                format!("SEXOS_CONST_{idx:04}"),
                format!("SEXOS_CONST_{idx:04}=0x{:08X}", (0xCAFE_0000u32).wrapping_add(idx as u32)),
            ),
        };
        rows.push((key, String::from(ns), verbatim));
        i += 1;
    }
    assert_eq!(rows.len(), 1024);
    rows
}

#[test]
fn handbook_1024_exact_recall_zero_false_hits_and_constant_time_verify() {
    let rows = build_sexos_1024_dataset();
    let mut store = HandbookStore::new();
    let mut rev_store = HandbookStore::new();

    for (k, ns, v) in &rows {
        let digest = store
            .insert(k.as_str(), ns.as_str(), v.as_str())
            .expect("insert forward");
        assert!(crypto::ct_eq_32(&digest, &crypto::blake3_hash(v.as_bytes())));
    }
    for (k, ns, v) in rows.iter().rev() {
        rev_store
            .insert(k.as_str(), ns.as_str(), v.as_str())
            .expect("insert reverse");
    }

    assert_eq!(store.len(), 1024);
    assert!(store.index_capacity() >= 2048);
    assert!(
        store.max_psl() <= 16,
        "Robin-Hood max_psl unexpectedly high: {}",
        store.max_psl()
    );

    // 100.0% exact verbatim recall + constant-time verify on every single entry.
    let mut hits = 0usize;
    for (k, ns, v) in &rows {
        let entry = store.get(k).expect("missing inserted key");
        assert_eq!(entry.key, *k);
        assert_eq!(entry.namespace, *ns);
        assert_eq!(entry.verbatim, *v);
        assert_eq!(store.get_verbatim(k), Some(v.as_str()));
        assert!(store.contains_key(k));
        assert!(store.verify_entry(k));
        hits += 1;
    }
    assert_eq!(hits, 1024);
    assert!(store.verify_all());

    // Anchor spot checks.
    assert_eq!(store.get_verbatim("SYS_ENDPOINT"), Some("SYS_ENDPOINT=105"));
    assert_eq!(store.get_verbatim("AWCC_GMODE"), Some("AWCC_GMODE=0xAB"));
    assert_eq!(
        store.get_verbatim("NV90B5"),
        Some("NV90B5=FERMI_DMA_COPY_A class 0x90B5")
    );
    assert_eq!(
        store.get_verbatim("SXP9_MAGIC"),
        Some("SXP9_MAGIC=0x53585039 (\"SXP9\")")
    );

    // 0 false hits across missing keys, prefixes, case flips, suffixes, and empty key.
    let mut false_hits = 0usize;
    let mut missing = Vec::with_capacity(2048);
    missing.push(String::new());
    missing.push(String::from("sys_endpoint"));
    missing.push(String::from("SYS_ENDPOINT "));
    missing.push(String::from(" SYS_ENDPOINT"));
    missing.push(String::from("AWCC_GMODE2"));
    missing.push(String::from("NV90B"));
    missing.push(String::from("NV90B5_EXTRA"));
    for i in 0..2048 {
        missing.push(format!("MISSING_SEXOS_KEY_{i:04}"));
    }
    for key in &missing {
        if store.get(key).is_some() || store.contains_key(key) || store.verify_entry(key) {
            false_hits += 1;
        }
    }
    assert_eq!(false_hits, 0);

    // Deterministic, insertion-order-independent Merkle/BLAKE3 root & SOMA-HB1 encoding.
    let root_fwd = store.seal_root_digest();
    let root_rev = rev_store.seal_root_digest();
    assert!(crypto::ct_eq_32(&root_fwd, &root_rev));
    assert_eq!(store.encode_bytes(), rev_store.encode_bytes());

    // Reject duplicate keys, empty keys, and tampered pre-built entries.
    assert_eq!(
        store.insert("SYS_ENDPOINT", "syscall", "SYS_ENDPOINT=999"),
        Err(HandbookError::DuplicateKey(String::from("SYS_ENDPOINT")))
    );
    assert_eq!(
        store.insert("", "syscall", "invalid"),
        Err(HandbookError::EmptyKey)
    );
    let mut bad = HandbookEntry::new("TMP_BAD_KEY", "test", "exact");
    bad.verbatim.push('!');
    assert!(!bad.verify());
    assert!(matches!(
        store.insert_entry(bad),
        Err(HandbookError::DigestMismatch { .. })
    ));
    assert!(!store.contains_key("TMP_BAD_KEY"));
}

#[test]
fn soma_hb1_codec_roundtrip_and_single_bit_tamper_rejection() {
    // Empty store round-trip.
    let empty = HandbookStore::new();
    let empty_wire = empty.encode_bytes();
    assert_eq!(empty_wire.len(), HANDBOOK_HEADER_LEN);
    assert_eq!(&empty_wire[..8], &HANDBOOK_MAGIC);
    let decoded_empty = HandbookStore::decode_bytes(&empty_wire).expect("decode empty");
    assert!(decoded_empty.is_empty());
    assert!(crypto::ct_eq_32(
        &empty.seal_root_digest(),
        &decoded_empty.seal_root_digest()
    ));

    // Populated store round-trip.
    let mut store = HandbookStore::with_capacity(8);
    store.insert("SYS_ENDPOINT", "syscall", "SYS_ENDPOINT=105").unwrap();
    store.insert("AWCC_GMODE", "acpi", "AWCC_GMODE=0xAB").unwrap();
    store
        .insert("NV90B5", "nvk", "NV90B5=FERMI_DMA_COPY_A class 0x90B5")
        .unwrap();
    store
        .insert("SXP9_MAGIC", "ipc", "SXP9_MAGIC=0x53585039 (\"SXP9\")")
        .unwrap();
    let wire = store.encode_bytes();
    let decoded = HandbookStore::decode_bytes(&wire).expect("decode valid SOMA-HB1");
    assert_eq!(decoded.len(), store.len());
    assert!(crypto::ct_eq_32(
        &decoded.seal_root_digest(),
        &store.seal_root_digest()
    ));
    for e in store.entries() {
        assert_eq!(decoded.get_verbatim(&e.key), Some(e.verbatim.as_str()));
        assert!(decoded.verify_entry(&e.key));
    }

    // Flip every single bit of every single byte in the entire SOMA-HB1 blob.
    for byte_idx in 0..wire.len() {
        for bit in 0..8 {
            let mut tampered = wire.clone();
            tampered[byte_idx] ^= 1 << bit;
            assert!(
                HandbookStore::decode_bytes(&tampered).is_err(),
                "single-bit tamper at byte={byte_idx} bit={bit} was NOT rejected"
            );
        }
    }

    // Every truncation must fail cleanly without panic.
    for len in 0..wire.len() {
        assert!(
            HandbookStore::decode_bytes(&wire[..len]).is_err(),
            "truncation to len={len} was NOT rejected"
        );
    }

    // Trailing byte must fail cleanly.
    let mut trailing = wire.clone();
    trailing.push(0x00);
    assert_eq!(
        HandbookStore::decode_bytes(&trailing).unwrap_err(),
        HandbookError::TrailingBytes
    );

    // Huge entry_count in header must reject without OOM.
    let mut oom_header = empty_wire.clone();
    oom_header[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        HandbookStore::decode_bytes(&oom_header).unwrap_err(),
        HandbookError::Truncated
    );

    // Invalid UTF-8 in key/namespace/verbatim must be rejected even with matching header root?
    // First confirm raw non-UTF-8 byte is rejected cleanly.
    let mut bad_utf8 = wire.clone();
    let last_idx = bad_utf8.len() - 1;
    bad_utf8[last_idx] = 0xFF;
    assert!(HandbookStore::decode_bytes(&bad_utf8).is_err());

    // Unsupported version & flags.
    let mut bad_ver = empty_wire.clone();
    bad_ver[8..10].copy_from_slice(&2u16.to_le_bytes());
    assert_eq!(
        HandbookStore::decode_bytes(&bad_ver).unwrap_err(),
        HandbookError::UnsupportedVersion(2)
    );
    let mut bad_flags = empty_wire;
    bad_flags[10..12].copy_from_slice(&1u16.to_le_bytes());
    assert_eq!(
        HandbookStore::decode_bytes(&bad_flags).unwrap_err(),
        HandbookError::UnsupportedFlags(1)
    );

    // Full 1,024-entry encode/decode round-trip.
    let rows = build_sexos_1024_dataset();
    let mut big = HandbookStore::with_capacity(rows.len());
    for (k, ns, v) in &rows {
        big.insert(k.as_str(), ns.as_str(), v.as_str()).unwrap();
    }
    let big_wire = big.encode_bytes();
    let big_dec = HandbookStore::decode_bytes(&big_wire).expect("decode 1024-entry SOMA-HB1");
    assert_eq!(big_dec.len(), 1024);
    assert!(crypto::ct_eq_32(
        &big.seal_root_digest(),
        &big_dec.seal_root_digest()
    ));
    assert!(big_dec.verify_all());
}

#[test]
fn woodshop_router_enforces_proof_a_split() {
    let router = WoodshopRouter::new();
    let mut store = HandbookStore::new();
    store.insert("SYS_ENDPOINT", "syscall", "SYS_ENDPOINT=105").unwrap();
    store.insert("AWCC_GMODE", "acpi", "AWCC_GMODE=0xAB").unwrap();
    store
        .insert("NV90B5", "nvk", "NV90B5=FERMI_DMA_COPY_A class 0x90B5")
        .unwrap();

    // 1. Direct store hits always route to HandbookExact (highest priority, zero hallucination).
    let (route, hit) = router.route_with_store(&store, "SYS_ENDPOINT", true);
    assert_eq!(route, WoodshopRoute::HandbookExact);
    assert_eq!(hit.map(|e| e.verbatim.as_str()), Some("SYS_ENDPOINT=105"));
    assert_eq!(
        router.route("anything with handbook hit", true, true),
        WoodshopRoute::HandbookExact
    );

    // 2. Exact register/syscall/hex/constant/API signature queries route to HandbookExact even on miss.
    for q in [
        "what is the value of AWCC_GMODE?",
        "describe register 0xAB",
        "NV90B5 DMA copy engine class",
        "give me the syscall number for IPC send",
        "what is the signature of soma::crypto::ct_eq_32",
        "fn parse_header(buf: &[u8]) -> Result<(), Err>",
        "check SXP9_MAGIC constant",
        "dump BAR0 offset",
        "lookup IRQ11 handler",
        "fix the SYS_ENDPOINT constant",
    ] {
        assert_eq!(
            router.route(q, false, true),
            WoodshopRoute::HandbookExact,
            "expected HandbookExact for query: {q:?}"
        );
    }

    // 3. Procedural coding/repair/phrasing skills route to SpectralCraft.
    assert_eq!(
        router.route("general task", false, true),
        WoodshopRoute::SpectralCraft
    );
    for q in [
        "refactor the frame scheduler loop",
        "debug this intermittent deadlock",
        "patch the off-by-one bug in the ring buffer",
        "rephrase this changelog entry concisely",
        "summarize the design notes",
        "implement a lock-free queue",
        "optimize memory bandwidth in the kernel",
        "draft a release announcement",
    ] {
        assert_eq!(
            router.route(q, false, false),
            WoodshopRoute::SpectralCraft,
            "expected SpectralCraft for query: {q:?}"
        );
    }

    // 4. Associative episodic recall routes to HolographicEngram.
    for q in [
        "remember why we chose Robin-Hood hashing",
        "what did we decide yesterday about caching?",
        "recall the topic from last session",
        "remind me what happened earlier today",
        "have we discussed thermal headroom before?",
    ] {
        assert_eq!(
            router.route(q, false, false),
            WoodshopRoute::HolographicEngram,
            "expected HolographicEngram for query: {q:?}"
        );
    }

    // 5. General open-ended synthesis routes to FallbackSpine (no false keyword triggers).
    for q in [
        "explain the tradeoffs between microkernels and monolithic kernels",
        "brainstorm names for a quiet coastal town",
        "compare hexagon and triangle tilings",
        "tell me about how rain forms over mountains",
        "what makes a good technical book",
        "NVMe SSDs versus spinning disks for archival storage",
    ] {
        assert_eq!(
            router.route(q, false, false),
            WoodshopRoute::FallbackSpine,
            "expected FallbackSpine for query: {q:?}"
        );
    }
}

#[test]
fn bench_m6b_handbook_lookup_ns() {
    let rows = build_sexos_1024_dataset();
    let mut store = HandbookStore::with_capacity(rows.len());
    let keys: Vec<&str> = rows.iter().map(|(k, _, _)| k.as_str()).collect();
    for (k, ns, v) in &rows {
        store.insert(k.as_str(), ns.as_str(), v.as_str()).unwrap();
    }

    // Warmup passes so Robin-Hood index table sits hot in L1/L2 cache.
    let mut sink = 0usize;
    for _ in 0..8 {
        for &key in &keys {
            if let Some(v) = store.get_verbatim(black_box(key)) {
                sink = sink.wrapping_add(v.len());
            }
        }
    }
    black_box(sink);

    // 5 warmed runs over 64 * 1,024 = 65,536 exact lookups each.
    let passes = 64usize;
    let total_lookups = (passes * keys.len()) as f64;
    let mut samples = [0.0f64; 5];
    for sample in &mut samples {
        let mut acc = 0usize;
        let t0 = Instant::now();
        for _ in 0..passes {
            for &key in &keys {
                let v = black_box(store.get_verbatim(black_box(key))).expect("hit");
                acc = acc.wrapping_add(v.len());
            }
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        black_box(acc);
        *sample = elapsed_ns / total_lookups;
    }

    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median_ns = samples[2];
    let min_ns = samples[0];
    let max_ns = samples[4];
    println!(
        "BENCH m6b_handbook: lookup_ns={median_ns:.1} (min={min_ns:.1}, max={max_ns:.1}, target < 1,000 ns!)"
    );
    assert!(
        median_ns < 1000.0,
        "handbook lookup {median_ns:.1} ns exceeded 1,000 ns target"
    );
}
