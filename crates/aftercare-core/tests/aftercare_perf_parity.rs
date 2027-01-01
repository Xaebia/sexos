// SPDX-License-Identifier: GPL-3.0-only
//! Parity, security, and BEFORE -> AFTER performance benchmark suite for `aftercare-core`.

use aftercare_core::*;
use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;
use std::time::Instant;

const PASSWORD: &[u8] = b"aftercare-perf-parity-passphrase";

fn fast_opts() -> InitOptions {
    InitOptions {
        chunker: ChunkerParams { min: 16 * 1024, avg: 64 * 1024, max: 256 * 1024 },
        pack_size: 2 * 1024 * 1024,
        compression: true,
        kdf: KdfParams { m_cost_kib: 64, t_cost: 1, p_cost: 1 },
    }
}

// ---- Verbatim BEFORE baselines for exact parity & honest benchmarking ----

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn top_mask(bits: u32) -> u64 {
    if bits == 0 {
        0
    } else {
        !0u64 << (64 - bits.min(63))
    }
}

struct BaselineChunker {
    gear: [u64; 256],
    min: usize,
    avg: usize,
    max: usize,
    mask_s: u64,
    mask_l: u64,
}

impl BaselineChunker {
    fn new(p: ChunkerParams, seed: u64) -> Self {
        let mut s = seed;
        let mut gear = [0u64; 256];
        for g in gear.iter_mut() {
            *g = splitmix64(&mut s);
        }
        let bits = 31 - p.avg.leading_zeros();
        BaselineChunker {
            gear,
            min: p.min as usize,
            avg: 1usize << bits,
            max: p.max as usize,
            mask_s: top_mask(bits + 2),
            mask_l: top_mask(bits.saturating_sub(2)),
        }
    }

    /// Verbatim original byte-by-byte FastCDC cut loop.
    fn cut(&self, data: &[u8], eof: bool) -> usize {
        debug_assert!(eof || data.len() >= self.max);
        let n = data.len().min(self.max);
        if n <= self.min {
            return n;
        }
        let normal = self.avg.min(n);
        let mut h: u64 = 0;
        let mut i = self.min;
        while i < normal {
            h = (h << 1).wrapping_add(self.gear[data[i] as usize]);
            if h & self.mask_s == 0 {
                return i + 1;
            }
            i += 1;
        }
        while i < n {
            h = (h << 1).wrapping_add(self.gear[data[i] as usize]);
            if h & self.mask_l == 0 {
                return i + 1;
            }
            i += 1;
        }
        n
    }
}

fn baseline_to_hex(id: &Id) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for b in id.0 {
        s.push(H[(b >> 4) as usize] as char);
        s.push(H[(b & 15) as usize] as char);
    }
    s
}

fn baseline_from_hex(s: &str) -> Option<Id> {
    let b = s.as_bytes();
    if b.len() != 64 {
        return None;
    }
    let nib = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = (nib(b[2 * i])? << 4) | nib(b[2 * i + 1])?;
    }
    Some(Id(out))
}

fn baseline_civil(days: i64) -> (i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + (m <= 2) as i64, m)
}

fn baseline_buckets(t: Timestamp, off: i32) -> [i64; 5] {
    let s = t.secs.saturating_add(off as i64);
    let day = s.div_euclid(86_400);
    let (y, m) = baseline_civil(day);
    let monday = day - (day + 3).rem_euclid(7);
    [s.div_euclid(3600), day, monday, y * 12 + m - 1, y]
}

fn baseline_apply_keep_policy(snaps: &[(Id, Snapshot)], p: &KeepPolicy) -> ForgetPlan {
    let mut groups: BTreeMap<(String, Vec<String>), Vec<&(Id, Snapshot)>> = BTreeMap::new();
    for s in snaps {
        groups.entry((s.1.host.clone(), s.1.paths.clone())).or_default().push(s);
    }
    let mut out = ForgetPlan::default();
    for (_, mut g) in groups {
        g.sort_by(|a, b| b.1.time.cmp(&a.1.time).then(b.0.cmp(&a.0)));
        let mut last = p.last;
        let mut counts = [p.hourly, p.daily, p.weekly, p.monthly, p.yearly];
        let mut seen: [Option<i64>; 5] = [None; 5];
        for (id, s) in g {
            let mut keep = false;
            if last > 0 {
                last -= 1;
                keep = true;
            }
            let b = baseline_buckets(s.time, p.utc_offset_secs);
            for i in 0..5 {
                if counts[i] > 0 && seen[i] != Some(b[i]) {
                    seen[i] = Some(b[i]);
                    counts[i] -= 1;
                    keep = true;
                }
            }
            if s.tags.iter().any(|t| p.tags.contains(t)) {
                keep = true;
            }
            if keep { &mut out.keep } else { &mut out.remove }.push(*id);
        }
    }
    out
}

fn make_noise(seed: u64, len: usize) -> Vec<u8> {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let mut v = vec![0u8; len];
    rng.fill_bytes(&mut v);
    v
}

// ---- Minimal in-memory Source & Sink for end-to-end tests ----

#[derive(Clone, Default)]
struct MemTree {
    files: BTreeMap<String, Vec<u8>>,
    dirs: BTreeSet<String>,
}

impl MemTree {
    fn add_file(&mut self, path: &str, data: Vec<u8>) {
        let mut cur = path;
        while let Some(i) = cur.rfind('/') {
            let parent = if i == 0 { "/" } else { &cur[..i] };
            self.dirs.insert(parent.to_string());
            if i == 0 {
                break;
            }
            cur = parent;
        }
        self.files.insert(path.to_string(), data);
    }
}

struct MemSource<'a>(&'a MemTree);

impl Source for MemSource<'_> {
    fn stat(&mut self, path: &str) -> Result<Entry, Error> {
        let name = path.rsplit('/').next().unwrap_or("").to_string();
        if let Some(d) = self.0.files.get(path) {
            Ok(Entry {
                name,
                kind: NodeKind::File,
                size: d.len() as u64,
                mtime: Timestamp::from_secs(1_700_000_000),
                mode: 0o644,
            })
        } else if path == "/" || self.0.dirs.contains(path) {
            Ok(Entry { name, kind: NodeKind::Dir, size: 0, mtime: Timestamp::from_secs(1), mode: 0o755 })
        } else {
            Err(Error::Source(format!("missing: {path}")))
        }
    }

    fn list(&mut self, path: &str) -> Result<Vec<Entry>, Error> {
        let pre = if path == "/" { "/".to_string() } else { format!("{path}/") };
        let mut out = Vec::new();
        for p in &self.0.dirs {
            if p != "/" && p.starts_with(&pre) && !p[pre.len()..].contains('/') {
                out.push(self.stat(p)?);
            }
        }
        for p in self.0.files.keys() {
            if p.starts_with(&pre) && !p[pre.len()..].contains('/') {
                out.push(self.stat(p)?);
            }
        }
        Ok(out)
    }

    fn read(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, Error> {
        let d = self.0.files.get(path).ok_or_else(|| Error::Source(format!("missing: {path}")))?;
        let o = (offset as usize).min(d.len());
        let n = buf.len().min(d.len() - o);
        buf[..n].copy_from_slice(&d[o..o + n]);
        Ok(n)
    }
}

#[derive(Default)]
struct MemSink {
    files: BTreeMap<String, Vec<u8>>,
    cur: Option<(String, Vec<u8>)>,
}

impl Sink for MemSink {
    fn create_dir(&mut self, _path: &str, _node: &Node) -> Result<(), Error> {
        Ok(())
    }
    fn begin_file(&mut self, path: &str, _node: &Node) -> Result<(), Error> {
        self.cur = Some((path.to_string(), Vec::new()));
        Ok(())
    }
    fn write(&mut self, data: &[u8]) -> Result<(), Error> {
        self.cur.as_mut().unwrap().1.extend_from_slice(data);
        Ok(())
    }
    fn end_file(&mut self, path: &str, _node: &Node) -> Result<(), Error> {
        let (p, d) = self.cur.take().unwrap();
        assert_eq!(p, path);
        self.files.insert(p, d);
        Ok(())
    }
}

// ---- 1. Bit-exact CDC chunk boundary parity ----

#[test]
fn chunker_bit_exact_parity_all_regimes() {
    let param_sets = [
        ChunkerParams { min: 64, avg: 256, max: 1024 },
        ChunkerParams { min: 2048, avg: 8192, max: 32768 },
        ChunkerParams { min: 16 * 1024, avg: 64 * 1024, max: 256 * 1024 },
        ChunkerParams::default(),
    ];

    let corpus: Vec<(&str, Vec<u8>)> = vec![
        ("random_2m", make_noise(0x1111, 2 << 20)),
        ("zeros_512k", vec![0u8; 512 * 1024]),
        ("ones_512k", vec![0xFFu8; 512 * 1024]),
        (
            "repeating_text",
            b"aftercare deduplicated encrypted backup stream!\n".repeat(12_000),
        ),
        (
            "ramp_bytes",
            (0..300_007usize).map(|i| ((i * 131 + 17) & 0xFF) as u8).collect(),
        ),
    ];

    for (pi, &params) in param_sets.iter().enumerate() {
        let seed = 0xDEAD_BEEF_CAFE_0000u64 ^ (pi as u64 * 0x9E37_79B9);
        let fast = Chunker::new(params, seed);
        let base = BaselineChunker::new(params, seed);

        for (label, data) in &corpus {
            let mut pos = 0;
            while pos < data.len() {
                let c_fast = fast.cut(&data[pos..], true);
                let c_base = base.cut(&data[pos..], true);
                assert_eq!(
                    c_fast, c_base,
                    "chunk boundary mismatch for {label} params={params:?} at pos={pos}"
                );
                pos += c_fast;
            }
        }

        // Edge lengths around min, avg, max and non-multiples of 8.
        let sample = &corpus[0].1;
        let min = params.min as usize;
        let avg = (1usize << (31 - params.avg.leading_zeros())).min(sample.len());
        let max = (params.max as usize).min(sample.len());
        for len in [
            0,
            1,
            7,
            8,
            min.saturating_sub(1),
            min,
            min + 1,
            min + 7,
            min + 8,
            min + 9,
            avg.saturating_sub(9),
            avg.saturating_sub(1),
            avg,
            avg + 1,
            avg + 7,
            avg + 8,
            max.saturating_sub(1),
            max,
        ] {
            if len <= sample.len() {
                assert_eq!(
                    fast.cut(&sample[..len], true),
                    base.cut(&sample[..len], true),
                    "edge len={len} mismatch for params={params:?}"
                );
            }
        }
    }
}

// ---- 2. Bit-exact Hex & Entry Name & Keep Policy Parity ----

#[test]
fn id_hex_and_path_and_keep_policy_parity() {
    let mut rng = ChaCha20Rng::seed_from_u64(0x5555);
    for i in 0..1024u32 {
        let mut raw = [0u8; 32];
        if i == 0 {
            for (k, b) in raw.iter_mut().enumerate() {
                *b = k as u8;
            }
        } else if i == 1 {
            raw = [0xFF; 32];
        } else {
            rng.fill_bytes(&mut raw);
        }
        let id = Id(raw);
        let fast_hex = id.to_hex();
        let base_hex = baseline_to_hex(&id);
        assert_eq!(fast_hex, base_hex);
        assert_eq!(id.short(), &base_hex[..8]);
        assert_eq!(Id::from_hex(&fast_hex), Some(id));
        assert_eq!(Id::from_hex(&fast_hex), baseline_from_hex(&fast_hex));
        assert_eq!(format!("{id}"), base_hex);
        assert_eq!(format!("{id:?}"), format!("Id({})", &base_hex[..8]));
    }

    // Uppercase, wrong length, invalid ASCII, and non-ASCII must be rejected identically.
    let valid = Id([0xAB; 32]).to_hex();
    let upper = valid.to_ascii_uppercase();
    for bad in [
        upper.as_str(),
        &valid[..63],
        &format!("{valid}0"),
        &format!("{}g", &valid[..63]),
        &format!("{}\0", &valid[..63]),
        &format!("{}é", &valid[..62]),
    ] {
        assert_eq!(Id::from_hex(bad), None, "must reject {bad:?}");
        assert_eq!(baseline_from_hex(bad), None);
    }

    // C1 control characters (U+0080..=U+009F) and C0/DEL/backslash must be rejected by normalize_path.
    for bad_path in [
        "/ok/\u{0080}bad",
        "/ok/\u{0085}nel",
        "/ok/\u{009f}apc",
        "/ok/del\x7fname",
        "/ok/nul\0name",
        "/ok/back\\slash",
        "/ok/../escape",
        "relative/path",
    ] {
        assert!(
            matches!(normalize_path(bad_path), Err(Error::Invalid(_))),
            "normalize_path must reject {bad_path:?}"
        );
    }
    // Valid UTF-8 paths remain accepted.
    assert_eq!(normalize_path("/home//café/./naïve.txt/").unwrap(), "/home/café/naïve.txt");

    // KeepPolicy parity against verbatim baseline.
    let start = 1_704_067_200i64;
    let snaps: Vec<(Id, Snapshot)> = (0..600i64)
        .map(|i| {
            let mut b = [0u8; 32];
            b[..8].copy_from_slice(&i.to_le_bytes());
            (
                Id(b),
                Snapshot {
                    time: Timestamp::from_secs(start + i * 3600 * 5),
                    tree: Id::default(),
                    parent: None,
                    host: format!("host-{}", i % 7),
                    paths: vec![format!("/data/{}", i % 3)],
                    tags: if i % 29 == 0 { vec!["pinned".into()] } else { vec![] },
                    summary: Default::default(),
                },
            )
        })
        .collect();
    for pol in [
        KeepPolicy { last: 5, ..Default::default() },
        KeepPolicy { last: 2, hourly: 3, daily: 7, weekly: 4, monthly: 3, yearly: 1, tags: vec!["pinned".into()], utc_offset_secs: -18_000 },
        KeepPolicy { tags: vec!["pinned".into()], ..Default::default() },
    ] {
        assert_eq!(apply_keep_policy(&snaps, &pol), baseline_apply_keep_policy(&snaps, &pol));
    }
}

// ---- 3. Security, Tamper Detection, AAD Binding & Nonce Uniqueness ----

#[test]
fn security_tamper_wrong_key_corrupt_manifest_and_nonce_uniqueness() {
    let mut rng = ChaCha20Rng::seed_from_u64(0x9999);
    let mut tree = MemTree::default();
    tree.add_file("/vault/secret.bin", make_noise(10, 600_000));
    tree.add_file("/vault/text.log", b"sensitive audit trail line\n".repeat(400));
    tree.add_file("/vault/empty.dat", Vec::new());

    let mut repo = Repository::init(MemBackend::new(), PASSWORD, &mut rng, &fast_opts()).unwrap();
    let bo = BackupOptions { host: "sec".into(), time: Timestamp::from_secs(100), parent: ParentChoice::None, tags: vec![] };
    let (snap_id, _) = repo.backup(&mut MemSource(&tree), &["/vault"], &bo, &mut rng, &mut Quiet).unwrap();
    assert!(repo.check(true).unwrap().is_ok());

    let clean_be = repo.backend().clone();

    // 1. Verify NO 24-byte AEAD nonce is ever reused across all stored packs/snapshots/indexes.
    let mut nonces = BTreeSet::new();
    for ((kind, _), bytes) in &clean_be.files {
        if matches!(kind, FileKind::Config | FileKind::Index | FileKind::Snapshot) {
            assert!(bytes.len() >= 40);
            let nonce: [u8; 24] = bytes[..24].try_into().unwrap();
            assert!(nonces.insert(nonce), "duplicate AEAD nonce detected in {kind:?}");
        }
    }
    // Check pack header nonces too.
    for ((kind, _), bytes) in &clean_be.files {
        if *kind == FileKind::Pack {
            let hl = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap()) as usize;
            let hdr_start = bytes.len() - 4 - hl;
            let hdr_nonce: [u8; 24] = bytes[hdr_start..hdr_start + 24].try_into().unwrap();
            assert!(nonces.insert(hdr_nonce), "duplicate pack header nonce");
            // First blob's 24-byte nonce at offset 0.
            let b0_nonce: [u8; 24] = bytes[..24].try_into().unwrap();
            assert!(nonces.insert(b0_nonce), "duplicate blob nonce");
        }
    }

    // 2. Wrong password and corrupted key file must fail closed.
    assert_eq!(Repository::open(clean_be.clone(), b"wrong-pass").err(), Some(Error::WrongPassword));
    let mut bad_key_be = clean_be.clone();
    for ((kind, _), bytes) in bad_key_be.files.iter_mut() {
        if *kind == FileKind::Key {
            let last = bytes.len() - 1;
            bytes[last] ^= 0x01;
        }
    }
    assert_eq!(Repository::open(bad_key_be, PASSWORD).err(), Some(Error::WrongPassword));

    // 3. Flipping nonce, ciphertext, or Poly1305 tag in a data pack must fail check(true) AND restore.
    let largest_pack_key = clean_be
        .files
        .iter()
        .filter(|((k, _), _)| *k == FileKind::Pack)
        .max_by_key(|(_, v)| v.len())
        .map(|(k, _)| k.clone())
        .unwrap();

    for &(label, pos_fn) in &[
        ("nonce_byte", (|_len: usize| 3usize) as fn(usize) -> usize),
        ("ciphertext_byte", |len: usize| len / 3),
        ("header_tag_byte", |len: usize| len - 6),
    ] {
        let mut be = clean_be.clone();
        let pack = be.files.get_mut(&largest_pack_key).unwrap();
        let p = pos_fn(pack.len());
        pack[p] ^= 0x40;
        let mut r = Repository::open(be, PASSWORD).unwrap();
        let rep = r.check(true).unwrap();
        assert!(!rep.is_ok(), "{label}: check(true) failed to catch tamper");
        if label != "header_tag_byte" {
            let mut sink = MemSink::default();
            assert!(
                matches!(r.restore(&snap_id, "/vault", &mut sink, &mut Quiet), Err(Error::Corrupt(_))),
                "{label}: restore must fail closed with Corrupt"
            );
        }
    }

    // 4. Corrupt manifest (snapshot) must fail snapshot() and check(false).
    let mut bad_snap_be = clean_be.clone();
    for ((kind, _), bytes) in bad_snap_be.files.iter_mut() {
        if *kind == FileKind::Snapshot {
            let mid = bytes.len() / 2;
            bytes[mid] ^= 0x80;
        }
    }
    let mut r = Repository::open(bad_snap_be, PASSWORD).unwrap();
    assert!(matches!(r.snapshot(&snap_id), Err(Error::Corrupt(_))));
    assert!(!r.check(false).unwrap().is_ok());

    // 5. Corrupt index file must fail Repository::open with Error::Corrupt.
    let mut bad_ix_be = clean_be.clone();
    for ((kind, _), bytes) in bad_ix_be.files.iter_mut() {
        if *kind == FileKind::Index {
            bytes[25] ^= 0x01;
        }
    }
    assert!(matches!(Repository::open(bad_ix_be, PASSWORD), Err(Error::Corrupt(_))));

    // 6. Anti-data-loss prune guard: deleting a pack referenced by snapshot causes prune to fail closed.
    let mut missing_pack_be = clean_be.clone();
    missing_pack_be.files.remove(&largest_pack_key);
    let mut r = Repository::open(missing_pack_be, PASSWORD).unwrap();
    assert!(matches!(r.prune(&PruneOptions::default(), &mut rng), Err(Error::Corrupt(_))));
}

// ---- 4. FsSource Cache Freshness Test (same FsSource reused across modified backups) ----

#[cfg(feature = "std")]
#[test]
fn fs_source_reused_across_file_updates_sees_fresh_bytes() {
    let base = std::env::temp_dir().join(format!("aftercare-fssrc-fresh-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let src_dir = base.join("src");
    std::fs::create_dir_all(&src_dir).unwrap();
    let fpath = src_dir.join("big.bin");

    let v1 = make_noise(101, 600_000);
    let v2 = make_noise(202, 620_000);
    std::fs::write(&fpath, &v1).unwrap();

    let mut rng = ChaCha20Rng::seed_from_u64(77);
    let mut repo = Repository::init(MemBackend::new(), PASSWORD, &mut rng, &fast_opts()).unwrap();
    let mut fs_src = FsSource::new(&src_dir);
    let (s1, _) = repo
        .backup(
            &mut fs_src,
            &["/big.bin"],
            &BackupOptions { host: "h".into(), time: Timestamp::from_secs(10), parent: ParentChoice::None, tags: vec![] },
            &mut rng,
            &mut Quiet,
        )
        .unwrap();

    // Overwrite big.bin on disk and back up again with the SAME FsSource instance.
    std::fs::write(&fpath, &v2).unwrap();
    let (s2, _) = repo
        .backup(
            &mut fs_src,
            &["/big.bin"],
            &BackupOptions { host: "h".into(), time: Timestamp::from_secs(20), parent: ParentChoice::None, tags: vec![] },
            &mut rng,
            &mut Quiet,
        )
        .unwrap();

    let mut sk1 = MemSink::default();
    repo.restore(&s1, "/", &mut sk1, &mut Quiet).unwrap();
    assert_eq!(sk1.files.get("big.bin").unwrap(), &v1);

    let mut sk2 = MemSink::default();
    repo.restore(&s2, "/", &mut sk2, &mut Quiet).unwrap();
    assert_eq!(sk2.files.get("big.bin").unwrap(), &v2);

    let _ = std::fs::remove_dir_all(&base);
}

// ---- 5. BEFORE -> AFTER Benchmarks with black_box ----

#[test]
fn bench_aftercare_before_after() {
    // --- Bench 1: FastCDC Gear rolling hash (16 MiB) ---
    let params = ChunkerParams { min: 16 * 1024, avg: 64 * 1024, max: 256 * 1024 };
    let data = make_noise(0xABCD_1234, 16 << 20);
    let base_chunker = BaselineChunker::new(params, 0x7777);
    let fast_chunker = Chunker::new(params, 0x7777);

    let run_base_cdc = |buf: &[u8]| -> usize {
        let mut pos = 0;
        let mut count = 0usize;
        while pos < buf.len() {
            pos += base_chunker.cut(&buf[pos..], true);
            count += 1;
        }
        count
    };
    let run_fast_cdc = |buf: &[u8]| -> usize {
        let mut pos = 0;
        let mut count = 0usize;
        while pos < buf.len() {
            pos += fast_chunker.cut(&buf[pos..], true);
            count += 1;
        }
        count
    };

    let c_base_chk = run_base_cdc(&data);
    let c_fast_chk = run_fast_cdc(&data);
    assert_eq!(c_base_chk, c_fast_chk);

    let iters = if cfg!(debug_assertions) { 1 } else { 8 };
    let t0 = Instant::now();
    let mut acc = 0usize;
    for _ in 0..iters {
        acc ^= black_box(run_base_cdc(black_box(&data)));
    }
    let dt_cdc_before = t0.elapsed();

    let t1 = Instant::now();
    let mut acc2 = 0usize;
    for _ in 0..iters {
        acc2 ^= black_box(run_fast_cdc(black_box(&data)));
    }
    let dt_cdc_after = t1.elapsed();
    assert_eq!(acc, acc2);
    let cdc_speedup = dt_cdc_before.as_secs_f64() / dt_cdc_after.as_secs_f64().max(1e-9);
    let cdc_mbs_before = ((data.len() * iters) as f64 / (1024.0 * 1024.0)) / dt_cdc_before.as_secs_f64().max(1e-9);
    let cdc_mbs_after = ((data.len() * iters) as f64 / (1024.0 * 1024.0)) / dt_cdc_after.as_secs_f64().max(1e-9);

    // --- Bench 2: Hex encode + decode (100k IDs) ---
    let n_hex = if cfg!(debug_assertions) { 2_000 } else { 100_000 };
    let ids: Vec<Id> = (0..n_hex)
        .map(|i| Id(Sha256::digest((i as u64).to_le_bytes()).into()))
        .collect();

    let t0 = Instant::now();
    let mut hex_sum_before = 0usize;
    for id in &ids {
        let h = baseline_to_hex(black_box(id));
        let back = baseline_from_hex(black_box(&h)).unwrap();
        hex_sum_before = hex_sum_before.wrapping_add(back.0[0] as usize);
    }
    let dt_hex_before = t0.elapsed();

    let t1 = Instant::now();
    let mut hex_sum_after = 0usize;
    for id in &ids {
        let h = black_box(id).to_hex();
        let back = Id::from_hex(black_box(&h)).unwrap();
        hex_sum_after = hex_sum_after.wrapping_add(back.0[0] as usize);
    }
    let dt_hex_after = t1.elapsed();
    assert_eq!(hex_sum_before, hex_sum_after);
    let hex_speedup = dt_hex_before.as_secs_f64() / dt_hex_after.as_secs_f64().max(1e-9);

    // --- Bench 3: apply_keep_policy (5,000 snapshots across 50 hosts) ---
    let n_snaps = if cfg!(debug_assertions) { 500i64 } else { 5_000i64 };
    let snaps: Vec<(Id, Snapshot)> = (0..n_snaps)
        .map(|i| {
            let mut b = [0u8; 32];
            b[..8].copy_from_slice(&i.to_le_bytes());
            (
                Id(b),
                Snapshot {
                    time: Timestamp::from_secs(1_704_067_200 + i * 3600),
                    tree: Id::default(),
                    parent: None,
                    host: format!("workstation-node-{:03}", i % 50),
                    paths: vec!["/home/ann".into(), "/var/data".into(), "/etc/config".into()],
                    tags: vec![],
                    summary: Default::default(),
                },
            )
        })
        .collect();
    let policy = KeepPolicy { last: 10, ..Default::default() };
    let kp_iters = if cfg!(debug_assertions) { 2 } else { 30 };

    let t0 = Instant::now();
    let mut kp_before = 0usize;
    for _ in 0..kp_iters {
        let p = baseline_apply_keep_policy(black_box(&snaps), black_box(&policy));
        kp_before ^= p.keep.len();
    }
    let dt_kp_before = t0.elapsed();

    let t1 = Instant::now();
    let mut kp_after = 0usize;
    for _ in 0..kp_iters {
        let p = apply_keep_policy(black_box(&snaps), black_box(&policy));
        kp_after ^= p.keep.len();
    }
    let dt_kp_after = t1.elapsed();
    assert_eq!(kp_before, kp_after);
    let kp_speedup = dt_kp_before.as_secs_f64() / dt_kp_after.as_secs_f64().max(1e-9);

    // --- Bench 4: End-to-End Backup + Check(true) + Restore + Prune (small-blob-heavy pack) ---
    let mut rng = ChaCha20Rng::seed_from_u64(0xCAFE);
    let mut e2e_tree = MemTree::default();
    let n_small = if cfg!(debug_assertions) { 200 } else { 1_500 };
    for i in 0..n_small {
        let payload = if i % 2 == 0 {
            format!("record-{i:05}-{}", "compressible-log-entry-".repeat(40)).into_bytes()
        } else {
            make_noise(0x10000 + i as u64, 1500)
        };
        e2e_tree.add_file(&format!("/app/d{:02}/f{:04}.dat", i % 20, i), payload);
    }
    e2e_tree.add_file("/app/big.bin", make_noise(0x999, if cfg!(debug_assertions) { 512 * 1024 } else { 4 << 20 }));

    let t_b = Instant::now();
    let mut repo = Repository::init(MemBackend::new(), PASSWORD, &mut rng, &fast_opts()).unwrap();
    let bo = BackupOptions { host: "bench".into(), time: Timestamp::from_secs(1000), parent: ParentChoice::Latest, tags: vec![] };
    let (snap_id, snap) = repo.backup(&mut MemSource(&e2e_tree), &["/app"], &bo, &mut rng, &mut Quiet).unwrap();
    let dt_backup = t_b.elapsed();

    let t_c = Instant::now();
    let rep = repo.check(true).unwrap();
    let dt_check = t_c.elapsed();
    assert!(rep.is_ok(), "{:?}", rep.errors);

    let t_r = Instant::now();
    let mut sink = MemSink::default();
    let rsum = repo.restore(&snap_id, "/app", &mut sink, &mut Quiet).unwrap();
    let dt_restore = t_r.elapsed();
    assert_eq!(rsum.files, (n_small + 1) as u64);
    assert_eq!(rsum.bytes, snap.summary.bytes_total);

    let total_mb = snap.summary.bytes_total as f64 / (1024.0 * 1024.0);
    println!(
        "AFTERCARE PERF SUMMARY ({}):\n\
         - CDC Gear 16MiB:  BEFORE {:.2} ms ({:.1} MiB/s) -> AFTER {:.2} ms ({:.1} MiB/s) | {:.2}x\n\
         - Hex enc+dec:     BEFORE {:.2} ms -> AFTER {:.2} ms | {:.2}x\n\
         - KeepPolicy:      BEFORE {:.2} ms -> AFTER {:.2} ms | {:.2}x\n\
         - E2E ({:.2} MiB, {} files): backup {:.2} ms ({:.1} MiB/s), check(true) {:.2} ms ({:.1} MiB/s), restore {:.2} ms ({:.1} MiB/s)",
        if cfg!(debug_assertions) { "debug" } else { "release" },
        dt_cdc_before.as_secs_f64() * 1000.0,
        cdc_mbs_before,
        dt_cdc_after.as_secs_f64() * 1000.0,
        cdc_mbs_after,
        cdc_speedup,
        dt_hex_before.as_secs_f64() * 1000.0,
        dt_hex_after.as_secs_f64() * 1000.0,
        hex_speedup,
        dt_kp_before.as_secs_f64() * 1000.0,
        dt_kp_after.as_secs_f64() * 1000.0,
        kp_speedup,
        total_mb,
        n_small + 1,
        dt_backup.as_secs_f64() * 1000.0,
        total_mb / dt_backup.as_secs_f64().max(1e-9),
        dt_check.as_secs_f64() * 1000.0,
        total_mb / dt_check.as_secs_f64().max(1e-9),
        dt_restore.as_secs_f64() * 1000.0,
        total_mb / dt_restore.as_secs_f64().max(1e-9),
    );
}
