// SPDX-License-Identifier: GPL-3.0-only
//! Exact parity, tampered-hash/anti-rollback security regression tests, and same-process
//! BEFORE->AFTER `--release` `black_box` microbenchmarks for `sex-pkg`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use sex_pkg::blake3_cas::{
    blake3, Blake3CasIndex, Blake3Digest, Blake3Hasher, CasError, CasNamespace, CasRefKey,
};
use sex_pkg::build_cache::{
    sha256 as cache_sha256, BuildArtifactCache, BuildFingerprint, BuildInputs, CacheError,
    CachedArtifact,
};
use sex_pkg::catalogue::{
    sign_catalogue_ed25519, verify_catalogue, verify_package_for_entry, CatalogueEntry,
    CatalogueError, CatalogueManifest, TrustPolicy,
};
use sex_pkg::early_boot_guard::{
    crc32_ieee, load_or_fail_closed, parse_sector, serialize_sector, GuardAction, GuardState,
    LoadDisposition, SectorError, Slot, DEFAULT_EARLY_ATTEMPTS, DEFAULT_WATCHDOG_TIMEOUT_TICKS,
    SECTOR_SIZE,
};
use sex_pkg::index;
use sex_pkg::journal::{BackendError, JournalRecord, StoreBackend, StoreEngine, TxKind, TxState};
use sex_pkg::lockfile_audit::{
    AdvisoryRule, AuditFinding, AuditReport, LicensePolicy, LockedCrate, LockfileAuditor, Severity,
};
use sex_pkg::registry_mirror::{
    hex_decode, hex_encode, sha256 as mirror_sha256, AirGapBundle, AirGapError, DependencySpec,
    LockedPackage, MirrorEndpoint, PackageManifest, RegistryIndex, RegistryMirrorPool,
    ResolveError, ResolvedLockfile, SemVer, VersionReq,
};
use sex_pkg::repo::{self, Have, Pick, Source, MAIN};
use sex_pkg::{
    build, hex, layout, parse_entry_head, parse_head, public_key, target, unhex, verify, Entry,
    Error, Layout, Manifest, Target, Version, ENTRY_HEAD, GRANT_MICROPHONE, GRANT_NETWORK, HEAD,
    PROGRAM_MAX, TRAILER,
};

#[derive(Default)]
struct MemBackend {
    files: BTreeMap<String, Vec<u8>>,
}

impl StoreBackend for MemBackend {
    fn read(&self, path: &str) -> Result<Vec<u8>, BackendError> {
        self.files.get(path).cloned().ok_or(BackendError::NotFound)
    }
    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), BackendError> {
        self.files.insert(path.to_string(), data.to_vec());
        Ok(())
    }
    fn remove(&mut self, path: &str) -> Result<(), BackendError> {
        self.files.remove(path);
        Ok(())
    }
    fn exists(&self, path: &str) -> bool {
        self.files.contains_key(path)
    }
    fn list_prefix(&self, prefix: &str) -> Result<Vec<String>, BackendError> {
        Ok(self
            .files
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect())
    }
}

// ---------------------------------------------------------------------------
// Verbatim BEFORE baseline implementations (pre-optimization) for same-process
// parity checks and apples-to-apples `--release` `black_box` benchmarks.
// ---------------------------------------------------------------------------

mod baseline {
    use super::*;

    pub fn hex_before(bytes: &[u8]) -> String {
        let mut s = String::new();
        for b in bytes {
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    pub fn unhex_before<const N: usize>(s: &[u8]) -> Option<[u8; N]> {
        let s = s.trim_ascii();
        if s.len() != 2 * N {
            return None;
        }
        let mut out = [0u8; N];
        for (i, pair) in s.chunks(2).enumerate() {
            let d = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
            out[i] = d(pair[0])? << 4 | d(pair[1])?;
        }
        Some(out)
    }

    // Verbatim byte-at-a-time IEEE CRC32 from early_boot_guard.rs
    const CRC32_TABLE_BEFORE: [u32; 256] = {
        let mut table = [0u32; 256];
        let mut i = 0usize;
        while i < 256 {
            let mut c = i as u32;
            let mut j = 0;
            while j < 8 {
                if c & 1 != 0 {
                    c = 0xEDB8_8320 ^ (c >> 1);
                } else {
                    c >>= 1;
                }
                j += 1;
            }
            table[i] = c;
            i += 1;
        }
        table
    };

    pub fn crc32_before(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        let mut i = 0usize;
        while i < data.len() {
            let idx = ((crc ^ (data[i] as u32)) & 0xFF) as usize;
            crc = CRC32_TABLE_BEFORE[idx] ^ (crc >> 8);
            i += 1;
        }
        !crc
    }

    // Verbatim pure-Rust BLAKE3-256 with permute() + 54-entry cv_stack init
    const BLAKE3_IV: [u32; 8] = [
        0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB,
        0x5BE0CD19,
    ];
    const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

    #[inline]
    fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
        state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
        state[d] = (state[d] ^ state[a]).rotate_right(16);
        state[c] = state[c].wrapping_add(state[d]);
        state[b] = (state[b] ^ state[c]).rotate_right(12);
        state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
        state[d] = (state[d] ^ state[a]).rotate_right(8);
        state[c] = state[c].wrapping_add(state[d]);
        state[b] = (state[b] ^ state[c]).rotate_right(7);
    }

    #[inline]
    fn round(state: &mut [u32; 16], m: &[u32; 16]) {
        g(state, 0, 4, 8, 12, m[0], m[1]);
        g(state, 1, 5, 9, 13, m[2], m[3]);
        g(state, 2, 6, 10, 14, m[4], m[5]);
        g(state, 3, 7, 11, 15, m[6], m[7]);
        g(state, 0, 5, 10, 15, m[8], m[9]);
        g(state, 1, 6, 11, 12, m[10], m[11]);
        g(state, 2, 7, 8, 13, m[12], m[13]);
        g(state, 3, 4, 9, 14, m[14], m[15]);
    }

    #[inline]
    fn permute(m: &mut [u32; 16]) {
        let mut p = [0u32; 16];
        for i in 0..16 {
            p[i] = m[MSG_PERMUTATION[i]];
        }
        *m = p;
    }

    fn compress(cv: &[u32; 8], bw: &[u32; 16], counter: u64, blen: u32, flags: u32) -> [u32; 16] {
        let mut state = [
            cv[0],
            cv[1],
            cv[2],
            cv[3],
            cv[4],
            cv[5],
            cv[6],
            cv[7],
            BLAKE3_IV[0],
            BLAKE3_IV[1],
            BLAKE3_IV[2],
            BLAKE3_IV[3],
            counter as u32,
            (counter >> 32) as u32,
            blen,
            flags,
        ];
        let mut block = *bw;
        round(&mut state, &block);
        permute(&mut block);
        round(&mut state, &block);
        permute(&mut block);
        round(&mut state, &block);
        permute(&mut block);
        round(&mut state, &block);
        permute(&mut block);
        round(&mut state, &block);
        permute(&mut block);
        round(&mut state, &block);
        permute(&mut block);
        round(&mut state, &block);
        for i in 0..8 {
            state[i] ^= state[i + 8];
            state[i + 8] ^= cv[i];
        }
        state
    }

    fn first8(o: [u32; 16]) -> [u32; 8] {
        [o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]]
    }

    fn words(b: &[u8; 64]) -> [u32; 16] {
        let mut out = [0u32; 16];
        for (i, c) in b.chunks_exact(4).enumerate() {
            out[i] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        out
    }

    pub fn blake3_before(mut input: &[u8]) -> [u8; 32] {
        let mut cv_stack = [[0u32; 8]; 54];
        let mut cv_stack_len = 0usize;
        let mut cv = BLAKE3_IV;
        let mut chunk_counter = 0u64;
        let mut block = [0u8; 64];
        let mut block_len = 0u8;
        let mut blocks_compressed = 0u8;

        while !input.is_empty() {
            if 64 * blocks_compressed as usize + block_len as usize == 1024 {
                let start = if blocks_compressed == 0 { 1 } else { 0 };
                let bw = words(&block);
                let mut new_cv = first8(compress(&cv, &bw, chunk_counter, block_len as u32, start | 2));
                let mut total_chunks = chunk_counter + 1;
                while total_chunks & 1 == 0 {
                    cv_stack_len -= 1;
                    let left = cv_stack[cv_stack_len];
                    let mut pb = [0u32; 16];
                    pb[..8].copy_from_slice(&left);
                    pb[8..].copy_from_slice(&new_cv);
                    new_cv = first8(compress(&BLAKE3_IV, &pb, 0, 64, 4));
                    total_chunks >>= 1;
                }
                cv_stack[cv_stack_len] = new_cv;
                cv_stack_len += 1;
                cv = BLAKE3_IV;
                chunk_counter += 1;
                block = [0u8; 64];
                block_len = 0;
                blocks_compressed = 0;
            }
            let want_chunk = 1024 - (64 * blocks_compressed as usize + block_len as usize);
            let mut take_chunk = &input[..want_chunk.min(input.len())];
            input = &input[take_chunk.len()..];
            while !take_chunk.is_empty() {
                if block_len as usize == 64 {
                    let start = if blocks_compressed == 0 { 1 } else { 0 };
                    let bw = words(&block);
                    cv = first8(compress(&cv, &bw, chunk_counter, 64, start));
                    blocks_compressed += 1;
                    block = [0u8; 64];
                    block_len = 0;
                }
                let want = 64 - block_len as usize;
                let take = want.min(take_chunk.len());
                block[block_len as usize..block_len as usize + take]
                    .copy_from_slice(&take_chunk[..take]);
                block_len += take as u8;
                take_chunk = &take_chunk[take..];
            }
        }
        let start = if blocks_compressed == 0 { 1 } else { 0 };
        let mut out_cv = cv;
        let mut out_bw = words(&block);
        let mut out_cnt = chunk_counter;
        let mut out_blen = block_len as u32;
        let mut out_flags = start | 2;
        while cv_stack_len > 0 {
            cv_stack_len -= 1;
            let right = first8(compress(&out_cv, &out_bw, out_cnt, out_blen, out_flags));
            let mut pb = [0u32; 16];
            pb[..8].copy_from_slice(&cv_stack[cv_stack_len]);
            pb[8..].copy_from_slice(&right);
            out_cv = BLAKE3_IV;
            out_bw = pb;
            out_cnt = 0;
            out_blen = 64;
            out_flags = 4;
        }
        let root = first8(compress(&out_cv, &out_bw, 0, out_blen, out_flags | 8));
        let mut out = [0u8; 32];
        for (i, w) in root.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    // Verbatim O(N^2) package layout()
    pub fn layout_before<E>(
        total: u64,
        mut read: impl FnMut(u64, &mut [u8]) -> Result<(), E>,
    ) -> Result<Layout, Result<Error, E>> {
        if total < (HEAD + TRAILER) as u64 {
            return Err(Ok(Error::Short));
        }
        let body = total - TRAILER as u64;
        let mut head = [0u8; HEAD];
        read(0, &mut head).map_err(Err)?;
        let (mlen, count) = parse_head(&head).map_err(Ok)?;
        if (HEAD + mlen) as u64 > body {
            return Err(Ok(Error::Short));
        }
        let mut text = vec![0u8; mlen];
        read(HEAD as u64, &mut text).map_err(Err)?;
        let text = core::str::from_utf8(&text)
            .map_err(|_| Ok(Error::Manifest("The manifest is not UTF-8.")))?;
        let manifest = Manifest::parse(text).map_err(Ok)?;
        let mut at = (HEAD + mlen) as u64;
        let mut entries: Vec<Entry> = Vec::new();
        let mut seen: Vec<String> = Vec::new();
        for _ in 0..count {
            if at.checked_add(ENTRY_HEAD as u64).is_none_or(|end| end > body) {
                return Err(Ok(Error::Short));
            }
            let mut eh = [0u8; ENTRY_HEAD];
            read(at, &mut eh).map_err(Err)?;
            let (nlen, size) = parse_entry_head(&eh).map_err(Ok)?;
            at += ENTRY_HEAD as u64;
            if at.checked_add(nlen as u64).is_none_or(|end| end > body) {
                return Err(Ok(Error::Short));
            }
            let mut name = vec![0u8; nlen];
            read(at, &mut name).map_err(Err)?;
            at += nlen as u64;
            let name = String::from_utf8(name)
                .map_err(|_| Ok(Error::Entry("A file name in the package is not UTF-8.")))?;
            if seen.contains(&name) {
                return Err(Ok(Error::Entry("The package names one file twice.")));
            }
            let t = target(&name, &manifest).map_err(Ok)?;
            if t == Target::Program && size > PROGRAM_MAX {
                return Err(Ok(Error::TooLarge));
            }
            if at.checked_add(size).is_none_or(|end| end > body) {
                return Err(Ok(Error::Short));
            }
            entries.push(Entry {
                target: t,
                offset: at,
                size,
            });
            seen.push(name);
            at += size;
        }
        if at != body {
            return Err(Ok(Error::Entry("The package has bytes no file accounts for.")));
        }
        if entries.iter().filter(|e| e.target == Target::Program).count() != 1 {
            return Err(Ok(Error::Entry("A package holds exactly one program, bin/PROGRAM.")));
        }
        for e in &entries {
            if let Target::Data(p) = &e.target {
                if entries.iter().any(|o| {
                    matches!(&o.target, Target::Data(q) if q.len() > p.len() && q.starts_with(p.as_str()) && q.as_bytes()[p.len()] == b'/')
                }) {
                    return Err(Ok(Error::Entry("A package file is also another file's folder.")));
                }
            }
        }
        Ok(Layout { manifest, entries })
    }

    // Verbatim O(N) LRU BuildArtifactCache::put
    pub struct BuildCacheBefore {
        entries: BTreeMap<BuildFingerprint, CachedArtifact>,
        max_bytes: usize,
        current_bytes: usize,
        clock: u64,
    }
    impl BuildCacheBefore {
        pub fn new(max_bytes: usize) -> Self {
            Self {
                entries: BTreeMap::new(),
                max_bytes,
                current_bytes: 0,
                clock: 0,
            }
        }
        pub fn put(
            &mut self,
            fingerprint: BuildFingerprint,
            payload: Vec<u8>,
            metadata: impl Into<String>,
        ) -> usize {
            let needed = payload.len();
            if let Some(old) = self.entries.remove(&fingerprint) {
                self.current_bytes = self.current_bytes.saturating_sub(old.payload.len());
            }
            let mut evicted = 0usize;
            while self.current_bytes.saturating_add(needed) > self.max_bytes {
                let victim = self
                    .entries
                    .iter()
                    .min_by_key(|(fp, art)| (art.last_access_tick, **fp))
                    .map(|(fp, _)| *fp);
                match victim {
                    Some(key) => {
                        if let Some(removed) = self.entries.remove(&key) {
                            self.current_bytes =
                                self.current_bytes.saturating_sub(removed.payload.len());
                            evicted += 1;
                        }
                    }
                    None => break,
                }
            }
            self.clock += 1;
            let mut artifact = CachedArtifact::new(fingerprint, payload, metadata);
            artifact.last_access_tick = self.clock;
            self.current_bytes += artifact.payload.len();
            self.entries.insert(fingerprint, artifact);
            evicted
        }
    }

    // Verbatim allocating BuildFingerprint::from_parts
    pub fn build_fp_from_parts_before(
        compiler_version: &str,
        target_triple: &str,
        flags: &[&str],
        source_hashes: &[(&str, [u8; 32])],
        dep_fingerprints: &[BuildFingerprint],
    ) -> BuildFingerprint {
        let inputs = BuildInputs {
            compiler_version: String::from(compiler_version),
            target_triple: String::from(target_triple),
            flags: flags.iter().map(|&f| String::from(f)).collect(),
            source_hashes: source_hashes
                .iter()
                .map(|&(p, d)| (String::from(p), d))
                .collect(),
            dep_fingerprints: dep_fingerprints.to_vec(),
        };
        BuildFingerprint::compute(&inputs)
    }

    // Verbatim allocating CAS named_refs lookup + O(N log N) gc_to_budget
    pub struct CasBefore {
        pub objects: BTreeMap<Blake3Digest, (u64, u32, u64)>, // (size, refcount, tick)
        pub named_refs: BTreeMap<CasRefKey, Blake3Digest>,
        pub total_bytes: u64,
    }
    impl CasBefore {
        pub fn resolve_named(&self, ns: CasNamespace, key: &str) -> Option<Blake3Digest> {
            self.named_refs
                .get(&CasRefKey::new(ns, String::from(key)))
                .copied()
        }
        pub fn gc_to_budget(&mut self, target_bytes: u64) -> usize {
            let mut candidates: Vec<(u64, Blake3Digest)> = self
                .objects
                .iter()
                .filter_map(|(&d, &(_, rc, tick))| (rc == 0).then_some((tick, d)))
                .collect();
            candidates.sort_unstable();
            let mut collected = 0usize;
            for (_, d) in candidates {
                if self.total_bytes <= target_bytes {
                    break;
                }
                if let Some((sz, _, _)) = self.objects.remove(&d) {
                    self.total_bytes = self.total_bytes.saturating_sub(sz);
                    collected += 1;
                }
            }
            collected
        }
    }

    // Verbatim allocating index::search
    pub fn index_search_before<'a>(items: &'a [index::Item], query: &str) -> Vec<&'a index::Item> {
        let q: Vec<String> = query
            .split_ascii_whitespace()
            .map(|w| w.to_ascii_lowercase())
            .collect();
        items
            .iter()
            .filter(|i| {
                let hay = format!("{} {} {} {}", i.name, i.summary, i.category(), i.description)
                    .to_ascii_lowercase();
                q.iter().all(|w| match w.strip_prefix("category:") {
                    Some(c) => i.category() == c,
                    None if w == "is:featured" => i.featured,
                    None => hay.contains(w.as_str()),
                })
            })
            .collect()
    }

    // Verbatim O(N * M) LockfileAuditor::audit
    pub fn audit_before(auditor: &LockfileAuditor, crates: &[LockedCrate]) -> AuditReport {
        let mut report = AuditReport {
            total_crates: crates.len(),
            ..AuditReport::default()
        };
        let mut by_name: BTreeMap<&str, Vec<Version>> = BTreeMap::new();
        for krate in crates {
            by_name
                .entry(krate.name.as_str())
                .or_default()
                .push(krate.version);
            if !auditor.license_policy.is_allowed(&krate.license) {
                report
                    .forbidden_licenses
                    .push(AuditFinding::ForbiddenLicense {
                        crate_name: krate.name.clone(),
                        version: krate.version,
                        license: krate.license.clone(),
                    });
            }
            if krate.yanked {
                report.yanked_crates.push(AuditFinding::YankedCrate {
                    crate_name: krate.name.clone(),
                    version: krate.version,
                });
            }
            for rule in &auditor.advisories {
                if rule.matches(&krate.name, krate.version) {
                    report.advisories.push(AuditFinding::SecurityAdvisory {
                        crate_name: krate.name.clone(),
                        version: krate.version,
                        advisory_id: rule.id.clone(),
                        severity: rule.severity,
                        title: rule.title.clone(),
                    });
                }
            }
        }
        for (name, mut versions) in by_name {
            versions.sort_unstable();
            versions.dedup();
            let mut majors: Vec<(u32, u32)> = versions
                .iter()
                .copied()
                .map(|v| if v.0[0] == 0 { (0, v.0[1]) } else { (v.0[0], 0) })
                .collect();
            majors.sort_unstable();
            majors.dedup();
            if majors.len() > 1 {
                report.duplicate_majors.push(AuditFinding::DuplicateMajor {
                    crate_name: name.to_string(),
                    versions,
                });
            }
        }
        report
    }

    // Verbatim O(|have| * |items|) repo::upgrades
    pub fn upgrades_before(sources: &[Source], have: &[Have]) -> Vec<Pick> {
        have.iter()
            .filter_map(|h| {
                let s = sources.iter().find(|s| s.repo == h.repo)?;
                let i = s
                    .items
                    .iter()
                    .find(|i| i.name == h.name && i.version > h.version)?;
                Some(Pick {
                    repo: s.repo.clone(),
                    url: s.url.clone(),
                    item: i.clone(),
                })
            })
            .collect()
    }

    // Verbatim cloning SemVer solver
    pub struct RegistryBefore {
        packages: BTreeMap<String, Vec<PackageManifest>>,
    }
    impl RegistryBefore {
        pub fn new() -> Self {
            Self {
                packages: BTreeMap::new(),
            }
        }
        pub fn publish(&mut self, manifest: PackageManifest) {
            let entry = self.packages.entry(manifest.name.clone()).or_default();
            if let Some(pos) = entry.iter().position(|m| m.version == manifest.version) {
                entry[pos] = manifest;
            } else {
                entry.push(manifest);
            }
            entry.sort_by(|a, b| b.version.cmp(&a.version));
        }
        pub fn resolve(&self, roots: &[DependencySpec]) -> Result<ResolvedLockfile, ResolveError> {
            let mut constraints: BTreeMap<String, Vec<(String, VersionReq)>> = BTreeMap::new();
            for root in roots {
                constraints
                    .entry(root.name.clone())
                    .or_default()
                    .push((String::from("root"), root.req.clone()));
            }
            let mut selected: BTreeMap<String, PackageManifest> = BTreeMap::new();
            if self.solve_rec(&mut selected, &mut constraints) {
                let mut locked = Vec::with_capacity(selected.len());
                for manifest in selected.values() {
                    let mut deps = Vec::with_capacity(manifest.dependencies.len());
                    for dep in &manifest.dependencies {
                        if let Some(dm) = selected.get(&dep.name) {
                            deps.push((dep.name.clone(), dm.version));
                        }
                    }
                    locked.push(LockedPackage {
                        name: manifest.name.clone(),
                        version: manifest.version,
                        sha256: manifest.sha256,
                        artifact_path: manifest.artifact_path.clone(),
                        dependencies: deps,
                    });
                }
                return Ok(ResolvedLockfile::from_packages(locked));
            }
            Err(ResolveError::NoMatchingVersion {
                name: "unknown".into(),
                req: String::new(),
                required_by: "root".into(),
            })
        }
        fn solve_rec(
            &self,
            selected: &mut BTreeMap<String, PackageManifest>,
            constraints: &mut BTreeMap<String, Vec<(String, VersionReq)>>,
        ) -> bool {
            let next_pkg = constraints
                .keys()
                .find(|name| !selected.contains_key(*name))
                .cloned();
            let Some(pkg_name) = next_pkg else {
                // Match production solver's verbatim cycle check at solution leaf.
                let mut visited = std::collections::BTreeSet::new();
                let mut on_stack = std::collections::BTreeSet::new();
                fn has_cycle<'a>(
                    n: &'a str,
                    sel: &'a BTreeMap<String, PackageManifest>,
                    vis: &mut std::collections::BTreeSet<&'a str>,
                    stk: &mut std::collections::BTreeSet<&'a str>,
                ) -> bool {
                    vis.insert(n);
                    stk.insert(n);
                    if let Some(m) = sel.get(n) {
                        let mut deps: Vec<&str> = m.dependencies.iter().map(|d| d.name.as_str()).collect();
                        deps.sort_unstable();
                        for d in deps {
                            if stk.contains(d) || (!vis.contains(d) && has_cycle(d, sel, vis, stk)) {
                                return true;
                            }
                        }
                    }
                    stk.remove(n);
                    false
                }
                for name in selected.keys() {
                    if !visited.contains(name.as_str())
                        && has_cycle(name.as_str(), selected, &mut visited, &mut on_stack)
                    {
                        return false;
                    }
                }
                return true;
            };
            let active = constraints.get(&pkg_name).cloned().unwrap_or_default();
            let Some(available) = self.packages.get(&pkg_name) else {
                return false;
            };
            let candidates: Vec<&PackageManifest> = available
                .iter()
                .filter(|m| !m.yanked)
                .filter(|m| active.iter().all(|(_, req)| req.matches(m.version)))
                .collect();
            for candidate in candidates {
                let source_label = format!("{}@{}", candidate.name, candidate.version);
                let mut compatible = true;
                for dep in &candidate.dependencies {
                    if let Some(existing) = selected.get(&dep.name) {
                        if !dep.req.matches(existing.version) {
                            compatible = false;
                            break;
                        }
                    }
                }
                if !compatible {
                    continue;
                }
                selected.insert(pkg_name.clone(), candidate.clone());
                let mut added = Vec::new();
                for dep in &candidate.dependencies {
                    constraints
                        .entry(dep.name.clone())
                        .or_default()
                        .push((source_label.clone(), dep.req.clone()));
                    added.push(dep.name.clone());
                }
                if self.solve_rec(selected, constraints) {
                    return true;
                }
                for k in added {
                    if let Some(list) = constraints.get_mut(&k) {
                        list.pop();
                        if list.is_empty() {
                            constraints.remove(&k);
                        }
                    }
                }
                selected.remove(&pkg_name);
            }
            false
        }
    }
}

// ---------------------------------------------------------------------------
// Exact Parity & Security Tests
// ---------------------------------------------------------------------------

#[test]
fn parity_hex_lut_and_invalid_inputs() {
    let all_bytes: Vec<u8> = (0u8..=255).collect();
    let encoded = hex(&all_bytes);
    assert_eq!(encoded, baseline::hex_before(&all_bytes));
    assert_eq!(hex_encode(&all_bytes), encoded);

    for chunk_idx in 0..8 {
        let mut expected = [0u8; 32];
        expected.copy_from_slice(&all_bytes[chunk_idx * 32..(chunk_idx + 1) * 32]);
        let sub = &encoded[chunk_idx * 64..(chunk_idx + 1) * 64];
        assert_eq!(unhex::<32>(sub.as_bytes()), Some(expected));
        assert_eq!(
            unhex::<32>(sub.to_ascii_uppercase().as_bytes()),
            Some(expected)
        );
        let padded = format!("  \t{sub}\r\n ");
        assert_eq!(unhex::<32>(padded.as_bytes()), Some(expected));
        assert_eq!(hex_decode::<32>(sub), Some(expected));
    }

    // Reject every non-hex byte in both high and low nibble positions.
    for bad in 0u8..=255 {
        if bad.is_ascii_hexdigit() {
            continue;
        }
        assert_eq!(unhex::<1>(&[bad, b'0']), None);
        assert_eq!(unhex::<1>(&[b'0', bad]), None);
    }
    assert_eq!(unhex::<4>(b"010203"), None);
    assert_eq!(unhex::<4>(b"0102030405"), None);
}

#[test]
fn parity_blake3_vectors_and_streaming_boundaries() {
    let vectors: &[(usize, &str)] = &[
        (0, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"),
        (1, "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"),
        (63, "e9bc37a594daad83be9470df7f7b3798297c3d834ce80ba85d6e207627b7db7b"),
        (64, "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"),
        (65, "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee"),
        (1024, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"),
        (1025, "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"),
        (2048, "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"),
        (2049, "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030"),
        (3072, "b98cb0ff3623be03326b373de6b9095218513e64f1ee2edd2525c7ad1e5cffd2"),
        (4096, "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969"),
        (102400, "bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085"),
    ];

    for &(len, expected) in vectors {
        let input: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let one_shot = blake3(&input);
        assert_eq!(one_shot.0, baseline::blake3_before(&input), "baseline parity len={len}");
        assert_eq!(one_shot.to_hex(), expected, "vector len={len}");
        assert_eq!(
            Blake3Digest::parse_uri(&one_shot.to_uri()).unwrap(),
            one_shot
        );
        assert_eq!(format!("{one_shot}"), one_shot.to_uri());

        for &step in &[1usize, 7, 63, 64, 65, 1023, 1024, 1025, 2000] {
            if len > 8192 && step < 63 {
                continue;
            }
            let mut h = Blake3Hasher::new();
            for chunk in input.chunks(step) {
                h.update(chunk);
            }
            assert_eq!(h.finalize(), one_shot, "stream len={len} step={step}");
        }
    }
    // Also verify non-aligned boundary lengths (1023, 2047) against baseline & streaming.
    for len in [1023usize, 2047] {
        let input: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let one_shot = blake3(&input);
        assert_eq!(one_shot.0, baseline::blake3_before(&input), "boundary len={len}");
        let mut h = Blake3Hasher::new();
        for chunk in input.chunks(63) {
            h.update(chunk);
        }
        assert_eq!(h.finalize(), one_shot);
    }
}

#[test]
fn parity_crc32_and_early_boot_security() {
    let mut data = Vec::with_capacity(600);
    for len in 0..=600 {
        let got = crc32_ieee(&data);
        let expected = baseline::crc32_before(&data);
        assert_eq!(got, expected, "crc32 mismatch at len={len}");
        data.push(((len * 37 + 13) & 0xFF) as u8);
    }

    // Tampered sector and anti-rollback enforcement.
    let staged = GuardState::staged_trial(Slot::A, Slot::B, 10, 12, DEFAULT_EARLY_ATTEMPTS).unwrap();
    let mut sector = [0u8; SECTOR_SIZE];
    serialize_sector(&staged, &mut sector);
    assert_eq!(parse_sector(&sector).unwrap(), staged);

    // Bitflip in payload must fail closed.
    let mut tampered = sector;
    tampered[25] ^= 0x04;
    let (mut guard, disp) =
        load_or_fail_closed(&tampered, Slot::A, 10, 0, DEFAULT_WATCHDOG_TIMEOUT_TICKS);
    assert!(matches!(
        disp,
        LoadDisposition::FailClosed(SectorError::ChecksumMismatch { .. })
    ));
    assert!(!guard.state().trial_active);
    assert_eq!(guard.state().anti_rollback_epoch, 10);
    assert_eq!(guard.tick(u64::MAX), GuardAction::Continue);

    // Known epoch higher than candidate epoch forces immediate rollback without lowering floor.
    let (mut guard_rb, disp_rb) =
        load_or_fail_closed(&sector, Slot::B, 25, 100, DEFAULT_WATCHDOG_TIMEOUT_TICKS);
    assert_eq!(disp_rb, LoadDisposition::Valid);
    assert_eq!(guard_rb.tick(100), GuardAction::RollbackToStable);
    assert_eq!(guard_rb.state().active_slot, Slot::A);
    assert_eq!(guard_rb.state().anti_rollback_epoch, 25);
}

#[test]
fn security_package_layout_folder_conflict_with_ascii_interleavers_and_tamper() {
    let seed = [0x17; 32];
    let pk = public_key(seed);
    let m = Manifest::new("app", "1.2.3");

    // '-' (45) and '.' (46) sort BEFORE '/' (47) in ASCII, so "a-foo" and "a.txt" sit
    // strictly between "a" and "a/b" in lexicographical order. Must still be rejected!
    let pkg = build(
        &m,
        &[
            ("bin/app", b"\x7fELF"),
            ("data/a", b"file-a"),
            ("data/a-foo", b"sibling-hyphen"),
            ("data/a.txt", b"sibling-dot"),
            ("data/a/b", b"nested-under-a"),
        ],
        seed,
    )
    .unwrap();
    assert_eq!(
        verify(&pkg, &[pk]).unwrap_err(),
        Error::Entry("A package file is also another file's folder.")
    );

    // Valid archive with similar prefixes that do NOT conflict ("a-foo", "a.txt", "a/b").
    let ok_pkg = build(
        &m,
        &[
            ("bin/app", b"\x7fELF"),
            ("data/a-foo", b"1"),
            ("data/a.txt", b"2"),
            ("data/a/b", b"3"),
            ("data/a/c/d", b"4"),
        ],
        seed,
    )
    .unwrap();
    let (lay, signer) = verify(&ok_pkg, &[pk]).unwrap();
    let lay_ref = baseline::layout_before::<()>(ok_pkg.len() as u64, |off, buf| {
        let s = off as usize;
        buf.copy_from_slice(&ok_pkg[s..s + buf.len()]);
        Ok(())
    })
    .unwrap();
    assert_eq!(lay, lay_ref);
    assert_eq!(signer, pk);

    // Tampering any byte fails signature verification.
    let mut bad = ok_pkg.clone();
    bad[ok_pkg.len() - 101] ^= 0x01;
    assert_eq!(verify(&bad, &[pk]).unwrap_err(), Error::Signature);
}

#[test]
fn security_cas_build_cache_catalogue_and_airgap_tamper_and_rollback() {
    // 1. CAS: tamper detection + pin/LRU eviction parity.
    let mut cas = Blake3CasIndex::with_budget(32);
    let d1 = cas.put_named(CasNamespace::Patchwork, "k1", &[1u8; 12]).unwrap();
    let d2 = cas.put_named(CasNamespace::Sexbuild, "k2", &[2u8; 12]).unwrap();
    assert_eq!(cas.resolve_named(CasNamespace::Patchwork, "k1"), Some(d1));
    cas.unbind_named(CasNamespace::Patchwork, "k1").unwrap();
    cas.unbind_named(CasNamespace::Sexbuild, "k2").unwrap();
    // Touch d1 via get() so d1 has newer last_accessed_tick than d2 -> d2 must be evicted first.
    assert_eq!(cas.get(&d1).unwrap(), &[1u8; 12]);
    let d3 = cas.put_named(CasNamespace::SomaCraft, "k3", &[3u8; 16]).unwrap();
    assert!(cas.contains(&d1), "LRU must keep recently accessed d1");
    assert!(!cas.contains(&d2), "LRU must evict older d2");
    assert!(cas.contains(&d3));
    assert!(matches!(
        cas.put_verified(CasNamespace::Kaleidoscope, &d1.to_uri(), b"tampered"),
        Err(CasError::DigestMismatch { .. })
    ));

    // 2. Build cache: from_parts == compute parity + LRU eviction tie-breaking.
    let s1 = cache_sha256(b"src1");
    let s2 = cache_sha256(b"src2");
    let dep1 = BuildFingerprint(cache_sha256(b"dep1"));
    let dep2 = BuildFingerprint(cache_sha256(b"dep2"));
    let inputs = BuildInputs {
        compiler_version: "rustc 1.85".into(),
        target_triple: "x86_64-unknown-sexos".into(),
        flags: vec!["-C".into(), "opt-level=3".into()],
        source_hashes: vec![("b.rs".into(), s2), ("a.rs".into(), s1)],
        dep_fingerprints: vec![dep2, dep1],
    };
    let fp_struct = BuildFingerprint::compute(&inputs);
    let fp_parts = BuildFingerprint::from_parts(
        "rustc 1.85",
        "x86_64-unknown-sexos",
        &["-C", "opt-level=3"],
        &[("a.rs", s1), ("b.rs", s2)],
        &[dep1, dep2],
    );
    assert_eq!(fp_struct, fp_parts);

    let mut cache = BuildArtifactCache::new(30);
    let k1 = BuildFingerprint(cache_sha256(b"k1"));
    let k2 = BuildFingerprint(cache_sha256(b"k2"));
    let k3 = BuildFingerprint(cache_sha256(b"k3"));
    assert_eq!(cache.put(k1, vec![1; 12], "m1"), Ok(0));
    assert_eq!(cache.put(k2, vec![2; 12], "m2"), Ok(0));
    assert!(cache.get(&k1).unwrap().is_some());
    assert_eq!(cache.put(k3, vec![3; 16], "m3"), Ok(1));
    assert!(cache.contains(&k1));
    assert!(!cache.contains(&k2));
    assert!(cache.contains(&k3));
    assert!(matches!(
        cache.put(BuildFingerprint(cache_sha256(b"big")), vec![0; 31], "big"),
        Err(CacheError::ExceedsBudget { .. })
    ));

    // 3. Catalogue: tamper & anti-rollback rejection.
    let seed = [0x61; 32];
    let pk = public_key(seed);
    let mut m = Manifest::new("tool", "2.0.0");
    m.grants = GRANT_NETWORK | GRANT_MICROPHONE;
    let pkg = build(&m, &[("bin/tool", b"\x7fELFtool"), ("data/cfg", b"v2")], seed).unwrap();
    let entry = CatalogueEntry::from_package("tool-2.0.0.sexpkg", &pkg, &[pk]).unwrap();
    let cat = CatalogueManifest::new("thirdparty", 7, pk, vec![entry.clone()]);
    let cat_text = cat.to_canonical_text();
    let sig = sign_catalogue_ed25519(cat_text.as_bytes(), seed);
    let policy = TrustPolicy::ed25519(pk, 7).with_repo("thirdparty");
    assert_eq!(
        verify_catalogue(cat_text.as_bytes(), sig.as_bytes(), &policy).unwrap(),
        cat
    );
    assert!(matches!(
        verify_catalogue(
            cat_text.as_bytes(),
            sig.as_bytes(),
            &TrustPolicy::ed25519(pk, 8).with_repo("thirdparty")
        ),
        Err(CatalogueError::EpochDowngrade {
            seen: 7,
            min_required: 8
        })
    ));
    let mut bad_pkg = pkg.clone();
    bad_pkg[10] ^= 1;
    assert_eq!(
        verify_package_for_entry(&bad_pkg, &entry, &[pk]).unwrap_err(),
        CatalogueError::Sha256Mismatch
    );

    // 4. Mirror quarantine + signed air-gap bundle anti-downgrade.
    let blob = b"signed-airgap-blob".to_vec();
    let digest = mirror_sha256(&blob);
    let mut pool = RegistryMirrorPool::new();
    pool.add_mirror(MirrorEndpoint::new("m1", "https://m1.example", 0));
    pool.add_mirror(MirrorEndpoint::new("m2", "https://m2.example", 1));
    let fetched = pool
        .fetch_verified_blob("packages/a.sexpkg", digest, |ep, _| {
            if ep.id == "m1" {
                Ok(b"tampered".to_vec())
            } else {
                Ok(blob.clone())
            }
        })
        .unwrap();
    assert_eq!(fetched.mirror_id, "m2");
    assert!(pool.get("m1").unwrap().is_quarantined());

    let mut reg = RegistryIndex::new();
    reg.publish(PackageManifest::new("a", SemVer::new(1, 0, 0), digest));
    let lf = reg
        .resolve(&[DependencySpec::parse("a", "^1.0.0").unwrap()])
        .unwrap();
    let mut blobs = BTreeMap::new();
    blobs.insert("a".to_string(), blob);
    let bundle = AirGapBundle::export(lf, &blobs).unwrap();
    let signed = bundle.to_signed_bytes(seed).unwrap();
    let (decoded, signer) = AirGapBundle::from_signed_bytes(&signed, &[pk]).unwrap();
    assert_eq!(signer, pk);
    assert_eq!(decoded, bundle);
    assert_eq!(
        AirGapBundle::from_bytes(&signed),
        Err(AirGapError::SignatureRequired)
    );
    let mut bad_signed = signed.clone();
    bad_signed[20] ^= 0x80;
    assert_eq!(
        AirGapBundle::from_signed_bytes(&bad_signed, &[pk]),
        Err(AirGapError::InvalidSignature)
    );

    // 5. Lockfile auditor: fail-closed SPDX & advisory matching.
    let policy = LicensePolicy::default_permissive();
    assert!(policy.is_allowed("(MIT OR GPL-3.0-only) AND Apache-2.0"));
    assert!(!policy.is_allowed("MIT OR"));
    assert!(!policy.is_allowed("MIT AND (BSD-2-Clause OR )"));
    assert!(!policy.is_allowed("()"));
    assert!(!policy.is_allowed("MIT /"));

    // 6. Journal encode/decode parity + deduplicated atomic install.
    let wal = JournalRecord {
        tx_id: 42,
        kind: TxKind::Install,
        state: TxState::Prepared,
        program: "tool".into(),
        name: "tool".into(),
        touched_paths: vec!["bin/tool".into()],
        backup_files: vec![("bin/tool".into(), blake3(b"old"))],
        added_blobs: vec![blake3(b"new")],
    };
    assert_eq!(JournalRecord::decode(42, &wal.encode()).unwrap(), wal);
    let mut engine = StoreEngine::new(MemBackend::default());
    let receipt = engine
        .install_from_catalogue("thirdparty", 7, &entry, &pkg, None, &[pk], false, true)
        .unwrap();
    assert_eq!(receipt.name, "tool");
    assert_eq!(engine.cas_usage().2, 0);
}

#[test]
fn security_c1_control_chars_stripped_across_manifest_catalogue_and_index() {
    // Unicode C1 control characters U+0085 (NEL) and U+009B (CSI) plus U+007F (DEL)
    // must never bypass char::is_control() sanitization, while valid UTF-8 stays intact.
    let dirty = "caf\u{00e9}\u{0085}ok\u{009b}31m\u{007f}\u{65e5}\u{672c}\u{8a9e}";
    let expected_no_ctrl = "caf\u{00e9}ok31m\u{65e5}\u{672c}\u{8a9e}";

    // 1. Manifest::to_text (`lib.rs` push_clean)
    let mut m = Manifest::new("app", "1.0.0");
    m.summary = dirty.into();
    m.license = format!("MIT\u{009b}0m\u{0085}");
    let m_txt = m.to_text();
    assert!(!m_txt.chars().any(|c| c != '\n' && c.is_control()));
    assert!(m_txt.contains(&format!("summary={expected_no_ctrl}\n")));
    assert!(m_txt.contains("license=MIT0m\n"));

    // 2. CatalogueEntry::format_line_into & CatalogueManifest::parse (`catalogue.rs`)
    let pk = public_key([0x55; 32]);
    let b3 = blake3(b"pkg").to_uri();
    let entry = CatalogueEntry {
        name: "app".into(),
        program: "app".into(),
        version: Version([1, 0, 0, 0]),
        file: "app-1.0.sexpkg".into(),
        bytes: 128,
        sha256: [0x11; 32],
        blake3_uri: b3.clone(),
        grants: 0,
        license: "MIT".into(),
        category: "tools".into(),
        depends: Vec::new(),
        icon: None,
        min_epoch: 1,
        summary: dirty.into(),
    };
    let cat = CatalogueManifest::new("repo", 1, pk, vec![entry]);
    let cat_txt = cat.to_canonical_text();
    assert!(!cat_txt.chars().any(|c| c != '\n' && c.is_control()));
    assert!(cat_txt.contains(&format!("summary={expected_no_ctrl}\n")));

    let raw_cat = format!(
        "repo=repo\nepoch=1\npublisher={}\nentry name=app version=1.0 program=app file=app-1.0.sexpkg bytes=128 sha256={} blake3={} grants=none summary={}\n",
        hex(&pk),
        hex(&[0x11; 32]),
        b3,
        dirty
    );
    let parsed_cat = CatalogueManifest::parse(&raw_cat).unwrap();
    assert_eq!(parsed_cat.entries[0].summary, expected_no_ctrl);

    // 3. index::decode (no '%' fast path) & index::line (`index.rs`)
    let dirty_desc = format!("line1\n{dirty}");
    let expected_desc = format!("line1\n{expected_no_ctrl}");
    assert_eq!(index::decode(&dirty_desc), expected_desc);

    let item = index::Item {
        name: "app".into(),
        version: Version([1, 0, 0, 0]),
        file: "app-1.0.sexpkg".into(),
        bytes: 128,
        sha256: [0x11; 32],
        summary: dirty.into(),
        ..Default::default()
    };
    let idx_line = index::line(&item);
    assert!(!idx_line.chars().any(|c| c != '\n' && c.is_control()));
    assert!(idx_line.contains(&format!("summary={expected_no_ctrl}\n")));
}

#[test]
fn bench_before_after_release_black_box() {
    fn speedup(before_ns: u128, after_ns: u128) -> f64 {
        before_ns as f64 / (after_ns.max(1) as f64)
    }

    // 1. Hex encode + decode (32B digest x 25,000)
    let sample_digest = [0xA5u8; 32];
    let sample_hex = hex(&sample_digest);
    let t0 = Instant::now();
    let mut acc_b = 0usize;
    for i in 0..25_000u32 {
        let mut d = sample_digest;
        d[0] = (i & 0xFF) as u8;
        let s = baseline::hex_before(black_box(&d));
        let back = baseline::unhex_before::<32>(black_box(s.as_bytes())).unwrap();
        acc_b ^= back[0] as usize + s.len();
    }
    let hex_before_ns = t0.elapsed().as_nanos();

    let t0 = Instant::now();
    let mut acc_a = 0usize;
    for i in 0..25_000u32 {
        let mut d = sample_digest;
        d[0] = (i & 0xFF) as u8;
        let s = hex(black_box(&d));
        let back = unhex::<32>(black_box(s.as_bytes())).unwrap();
        acc_a ^= back[0] as usize + s.len();
    }
    let hex_after_ns = t0.elapsed().as_nanos();
    assert_eq!(acc_b, acc_a);

    // 2. BLAKE3-256 small (128B x 20,000) & large (64 KiB x 150)
    let small_buf: Vec<u8> = (0..128).map(|i| (i % 251) as u8).collect();
    let large_buf: Vec<u8> = (0..65_536).map(|i| (i % 251) as u8).collect();

    let t0 = Instant::now();
    let mut b3s_b = 0u8;
    for _ in 0..20_000 {
        b3s_b ^= baseline::blake3_before(black_box(&small_buf))[0];
    }
    let b3s_before_ns = t0.elapsed().as_nanos();

    let t0 = Instant::now();
    let mut b3s_a = 0u8;
    for _ in 0..20_000 {
        b3s_a ^= blake3(black_box(&small_buf)).0[0];
    }
    let b3s_after_ns = t0.elapsed().as_nanos();
    assert_eq!(b3s_b, b3s_a);

    let t0 = Instant::now();
    let mut b3l_b = 0u8;
    for _ in 0..150 {
        b3l_b ^= baseline::blake3_before(black_box(&large_buf))[0];
    }
    let b3l_before_ns = t0.elapsed().as_nanos();

    let t0 = Instant::now();
    let mut b3l_a = 0u8;
    for _ in 0..150 {
        b3l_a ^= blake3(black_box(&large_buf)).0[0];
    }
    let b3l_after_ns = t0.elapsed().as_nanos();
    assert_eq!(b3l_b, b3l_a);

    // 3. Blake3CasIndex resolve_named (20,000 lookups) + gc_to_budget (2,000 objects, 1,000 collectible)
    let mut cas_after = Blake3CasIndex::new();
    let mut cas_before = baseline::CasBefore {
        objects: BTreeMap::new(),
        named_refs: BTreeMap::new(),
        total_bytes: 0,
    };
    let mut keys = Vec::with_capacity(2_000);
    for i in 0..2_000u32 {
        let k = format!("pkg:crate-{i:04}@1.0.0/bin/app");
        let payload = i.to_le_bytes();
        let d = cas_after
            .put_named(CasNamespace::Patchwork, k.clone(), &payload)
            .unwrap();
        cas_before.objects.insert(d, (4, 1, i as u64 + 1));
        cas_before
            .named_refs
            .insert(CasRefKey::new(CasNamespace::Patchwork, k.clone()), d);
        cas_before.total_bytes += 4;
        keys.push(k);
    }
    let t0 = Instant::now();
    let mut cl_b = 0u8;
    for r in 0..10 {
        for k in &keys {
            if let Some(d) = cas_before.resolve_named(CasNamespace::Patchwork, black_box(k.as_str()))
            {
                cl_b ^= d.0[r % 32];
            }
        }
    }
    let cas_lookup_before_ns = t0.elapsed().as_nanos();

    let t0 = Instant::now();
    let mut cl_a = 0u8;
    for r in 0..10 {
        for k in &keys {
            if let Some(d) = cas_after.resolve_named(CasNamespace::Patchwork, black_box(k.as_str()))
            {
                cl_a ^= d.0[r % 32];
            }
        }
    }
    let cas_lookup_after_ns = t0.elapsed().as_nanos();
    assert_eq!(cl_b, cl_a);

    // Release 200 out of 2000 objects, then gc_to_budget freeing 100
    for k in keys.iter().take(200) {
        let d = cas_after.unbind_named(CasNamespace::Patchwork, k).unwrap();
        cas_before.objects.get_mut(&d).unwrap().1 = 0;
    }
    let t0 = Instant::now();
    let gc_b = cas_before.gc_to_budget(black_box(7_600));
    let cas_gc_before_ns = t0.elapsed().as_nanos();
    let t0 = Instant::now();
    let gc_a = cas_after.gc_to_budget(black_box(7_600)).collected_objects;
    let cas_gc_after_ns = t0.elapsed().as_nanos();
    assert_eq!(gc_b, gc_a);

    // 4. BuildFingerprint::from_parts (64 sorted sources, 16 sorted deps x 2,000)
    let src_names: Vec<String> = (0..64).map(|i| format!("src/mod_{i:02}.rs")).collect();
    let src_pairs: Vec<(&str, [u8; 32])> = src_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), cache_sha256(&i.to_le_bytes())))
        .collect();
    let mut dep_fps: Vec<BuildFingerprint> = (0..16u32)
        .map(|i| BuildFingerprint(cache_sha256(&i.to_le_bytes())))
        .collect();
    dep_fps.sort_unstable();
    let flags = ["-C", "opt-level=3", "-C", "lto=thin", "--cfg", "sexos"];

    let t0 = Instant::now();
    let mut fp_b = 0u8;
    for _ in 0..2_000 {
        fp_b ^= baseline::build_fp_from_parts_before(
            black_box("rustc 1.85.0"),
            black_box("x86_64-unknown-sexos"),
            black_box(&flags),
            black_box(&src_pairs),
            black_box(&dep_fps),
        )
        .0[0];
    }
    let build_fp_before_ns = t0.elapsed().as_nanos();

    let t0 = Instant::now();
    let mut fp_a = 0u8;
    for _ in 0..2_000 {
        fp_a ^= BuildFingerprint::from_parts(
            black_box("rustc 1.85.0"),
            black_box("x86_64-unknown-sexos"),
            black_box(&flags),
            black_box(&src_pairs),
            black_box(&dep_fps),
        )
        .0[0];
    }
    let build_fp_after_ns = t0.elapsed().as_nanos();
    assert_eq!(fp_b, fp_a);

    // 5. BuildArtifactCache LRU eviction churn (1,500 inserts into 400-entry budget)
    let cache_fps: Vec<BuildFingerprint> = (0..1_500u32)
        .map(|i| BuildFingerprint(cache_sha256(&i.to_le_bytes())))
        .collect();
    let mut bc_before = baseline::BuildCacheBefore::new(400 * 64);
    let t0 = Instant::now();
    let mut ev_b = 0usize;
    for &fp in &cache_fps {
        ev_b += bc_before.put(black_box(fp), vec![0xAB; 64], "art.rlib");
    }
    let cache_lru_before_ns = t0.elapsed().as_nanos();

    let mut bc_after = BuildArtifactCache::new(400 * 64);
    let t0 = Instant::now();
    let mut ev_a = 0usize;
    for &fp in &cache_fps {
        ev_a += bc_after.put(black_box(fp), vec![0xAB; 64], "art.rlib").unwrap();
    }
    let cache_lru_after_ns = t0.elapsed().as_nanos();
    assert_eq!(ev_b, ev_a);

    // 6. Package archive layout() with 1,000 data files (O(N^2) -> O(N log N))
    let seed = [0x31; 32];
    let manifest = Manifest::new("bigpkg", "1.0.0");
    let entry_names: Vec<String> = (0..1_000)
        .map(|i| format!("data/dir{:02}/sub{:02}/file_{i:04}.dat", i % 20, i % 10))
        .collect();
    let mut pkg_files: Vec<(&str, &[u8])> = Vec::with_capacity(1_001);
    pkg_files.push(("bin/bigpkg", b"\x7fELFbigpkg"));
    for name in &entry_names {
        pkg_files.push((name.as_str(), b"payload-bytes"));
    }
    let big_pkg = build(&manifest, &pkg_files, seed).unwrap();

    let t0 = Instant::now();
    let mut lay_b = 0usize;
    for _ in 0..5 {
        let lay = baseline::layout_before::<()>(big_pkg.len() as u64, |off, buf| {
            let s = off as usize;
            buf.copy_from_slice(&big_pkg[s..s + buf.len()]);
            Ok(())
        })
        .unwrap();
        lay_b += lay.entries.len();
    }
    let layout_before_ns = t0.elapsed().as_nanos();

    let t0 = Instant::now();
    let mut lay_a = 0usize;
    for _ in 0..5 {
        let lay = layout::<()>(big_pkg.len() as u64, |off, buf| {
            let s = off as usize;
            buf.copy_from_slice(&big_pkg[s..s + buf.len()]);
            Ok(())
        })
        .unwrap();
        lay_a += lay.entries.len();
    }
    let layout_after_ns = t0.elapsed().as_nanos();
    assert_eq!(lay_b, lay_a);

    // 7. index::search (500 items x 200 queries)
    let mut idx_text = String::from("# SexOS store\n");
    for i in 0..500u32 {
        let name = format!("pkg{i:04}");
        let mut h = [0u8; 32];
        h[..4].copy_from_slice(&i.to_le_bytes());
        idx_text.push_str(&format!(
            "name={name} version=1.{} file={name}.sexpkg bytes=4096 sha256={} grants=network category=cat{} featured={} summary=Package number {i} for SexOS desktop\n",
            i % 10,
            hex(&h),
            i % 8,
            u8::from(i % 5 == 0),
        ));
    }
    let idx_items = index::parse(&idx_text).unwrap();

    let t0 = Instant::now();
    let mut sr_b = 0usize;
    for _ in 0..200 {
        sr_b += baseline::index_search_before(black_box(&idx_items), "desktop package").len();
        sr_b += baseline::index_search_before(black_box(&idx_items), "category:cat3 is:featured").len();
    }
    let search_before_ns = t0.elapsed().as_nanos();

    let t0 = Instant::now();
    let mut sr_a = 0usize;
    for _ in 0..200 {
        sr_a += index::search(black_box(&idx_items), "desktop package").len();
        sr_a += index::search(black_box(&idx_items), "category:cat3 is:featured").len();
    }
    let search_after_ns = t0.elapsed().as_nanos();
    assert_eq!(sr_b, sr_a);

    // 8. LockfileAuditor::audit (400 crates x 300 advisories x 20)
    let mut auditor = LockfileAuditor::with_default_policy();
    for i in 0..300u32 {
        auditor.add_advisory(AdvisoryRule {
            id: format!("RUSTSEC-2026-{i:04}"),
            crate_name: format!("crate-{:04}", (i * 7) % 400),
            min_affected: Some(Version([1, 0, 0, 0])),
            patched_version: Some(Version([1, 2, 0, 0])),
            max_affected: None,
            severity: Severity::High,
            title: "Advisory".into(),
        });
    }
    let locked_crates: Vec<LockedCrate> = (0..400u32)
        .map(|i| {
            let lic = if i % 4 == 0 {
                "(MIT OR GPL-3.0-only) AND Apache-2.0"
            } else {
                "MIT OR Apache-2.0"
            };
            LockedCrate::new(
                format!("crate-{i:04}"),
                Version([1, i % 4, 0, 0]),
                lic,
                &sample_hex,
            )
            .with_dependencies(vec![format!("crate-{:04}@1.0", (i + 1) % 400)])
        })
        .collect();

    let rep_b = baseline::audit_before(&auditor, &locked_crates);
    let rep_a = auditor.audit(&locked_crates);
    assert_eq!(rep_b, rep_a);

    let t0 = Instant::now();
    let mut au_b = 0usize;
    for _ in 0..20 {
        au_b += baseline::audit_before(&auditor, black_box(&locked_crates)).total_findings();
    }
    let audit_before_ns = t0.elapsed().as_nanos();

    let t0 = Instant::now();
    let mut au_a = 0usize;
    for _ in 0..20 {
        au_a += auditor.audit(black_box(&locked_crates)).total_findings();
    }
    let audit_after_ns = t0.elapsed().as_nanos();
    assert_eq!(au_b, au_a);

    // 9. SemVer backtracking solver (diamond graph with real backtracking x 200)
    // "a-shared" sorts BEFORE "pkg-04", so the solver picks a-shared@1.4.0 first,
    // backtracks through the 4-deep chain (2^4 = 16 combinations per rejected a-shared),
    // and converges deterministically on a-shared@1.1.0!
    let mut reg_before = baseline::RegistryBefore::new();
    let mut reg_after = RegistryIndex::new();
    for i in 0..5u32 {
        let name = format!("pkg-{i:02}");
        for minor in 0..2u32 {
            let mut pm = PackageManifest::new(
                name.clone(),
                SemVer::new(1, minor, 0),
                mirror_sha256(&[i as u8, minor as u8]),
            );
            if i < 4 {
                pm = pm.with_dep(
                    DependencySpec::parse(format!("pkg-{:02}", i + 1), "^1.0.0").unwrap(),
                );
            }
            if i == 4 {
                pm = pm.with_dep(DependencySpec::parse("a-shared", ">=1.0.0, <1.2.0").unwrap());
            } else if i % 2 == 0 {
                pm = pm.with_dep(DependencySpec::parse("a-shared", "^1.0.0").unwrap());
            }
            reg_before.publish(pm.clone());
            reg_after.publish(pm);
        }
    }
    for minor in 0..4u32 {
        let pm = PackageManifest::new(
            "a-shared",
            SemVer::new(1, minor, 0),
            mirror_sha256(&[0xEE, minor as u8]),
        );
        reg_before.publish(pm.clone());
        reg_after.publish(pm);
    }
    let roots = vec![DependencySpec::parse("pkg-00", "^1.0.0").unwrap()];
    assert_eq!(reg_before.resolve(&roots).unwrap(), reg_after.resolve(&roots).unwrap());

    let t0 = Instant::now();
    let mut sl_b = 0u32;
    for _ in 0..200 {
        sl_b += reg_before.resolve(black_box(&roots)).unwrap().get("a-shared").unwrap().version.minor;
    }
    let solver_before_ns = t0.elapsed().as_nanos();

    let t0 = Instant::now();
    let mut sl_a = 0u32;
    for _ in 0..200 {
        sl_a += reg_after.resolve(black_box(&roots)).unwrap().get("a-shared").unwrap().version.minor;
    }
    let solver_after_ns = t0.elapsed().as_nanos();
    assert_eq!(sl_b, sl_a);

    // 10. early_boot_guard::crc32_ieee (508-byte guard sector x 50,000)
    let staged = GuardState::staged_trial(Slot::A, Slot::B, 42, 43, 2).unwrap();
    let mut sector = [0u8; SECTOR_SIZE];
    serialize_sector(&staged, &mut sector);
    let t0 = Instant::now();
    let mut crc_b = 0u32;
    for _ in 0..50_000 {
        crc_b ^= baseline::crc32_before(black_box(&sector[..SECTOR_SIZE - 4]));
    }
    let crc_before_ns = t0.elapsed().as_nanos();

    let t0 = Instant::now();
    let mut crc_a = 0u32;
    for _ in 0..50_000 {
        crc_a ^= crc32_ieee(black_box(&sector[..SECTOR_SIZE - 4]));
    }
    let crc_after_ns = t0.elapsed().as_nanos();
    assert_eq!(crc_b, crc_a);

    // 11. repo::upgrades (200 installed x 4 repos x 300 items x 20)
    let sources: Vec<Source> = (0..4u32)
        .map(|r| Source {
            repo: if r == 0 { MAIN.into() } else { format!("repo{r}") },
            url: format!("https://r{r}.example/"),
            items: (0..300u32)
                .map(|i| index::Item {
                    name: format!("pkg{i:04}"),
                    version: Version([2, i % 5, 0, 0]),
                    file: format!("pkg{i:04}.sexpkg"),
                    ..Default::default()
                })
                .collect(),
        })
        .collect();
    let have: Vec<Have> = (0..200u32)
        .map(|i| Have {
            name: format!("pkg{i:04}"),
            version: Version([1, 0, 0, 0]),
            repo: if i % 4 == 0 {
                MAIN.into()
            } else {
                format!("repo{}", i % 4)
            },
        })
        .collect();
    assert_eq!(
        baseline::upgrades_before(&sources, &have),
        repo::upgrades(&sources, &have)
    );

    let t0 = Instant::now();
    let mut up_b = 0usize;
    for _ in 0..20 {
        up_b += baseline::upgrades_before(black_box(&sources), black_box(&have)).len();
    }
    let upgrades_before_ns = t0.elapsed().as_nanos();

    let t0 = Instant::now();
    let mut up_a = 0usize;
    for _ in 0..20 {
        up_a += repo::upgrades(black_box(&sources), black_box(&have)).len();
    }
    let upgrades_after_ns = t0.elapsed().as_nanos();
    assert_eq!(up_b, up_a);

    // Emit human- and auditor-readable BEFORE -> AFTER summary.
    eprintln!("=== sex-pkg BEFORE -> AFTER (--release black_box) ===");
    eprintln!(
        "hex_roundtrip_32B_25k:  {:>8.2} ms -> {:>8.2} ms ({:.2}x)",
        hex_before_ns as f64 / 1e6,
        hex_after_ns as f64 / 1e6,
        speedup(hex_before_ns, hex_after_ns)
    );
    eprintln!(
        "blake3_128B_20k:        {:>8.2} ms -> {:>8.2} ms ({:.2}x)",
        b3s_before_ns as f64 / 1e6,
        b3s_after_ns as f64 / 1e6,
        speedup(b3s_before_ns, b3s_after_ns)
    );
    eprintln!(
        "blake3_64KiB_150:       {:>8.2} ms -> {:>8.2} ms ({:.2}x)",
        b3l_before_ns as f64 / 1e6,
        b3l_after_ns as f64 / 1e6,
        speedup(b3l_before_ns, b3l_after_ns)
    );
    eprintln!(
        "cas_resolve_named_20k:  {:>8.2} ms -> {:>8.2} ms ({:.2}x)",
        cas_lookup_before_ns as f64 / 1e6,
        cas_lookup_after_ns as f64 / 1e6,
        speedup(cas_lookup_before_ns, cas_lookup_after_ns)
    );
    eprintln!(
        "cas_gc_to_budget_2k:    {:>8.3} ms -> {:>8.3} ms ({:.2}x)",
        cas_gc_before_ns as f64 / 1e6,
        cas_gc_after_ns as f64 / 1e6,
        speedup(cas_gc_before_ns, cas_gc_after_ns)
    );
    eprintln!(
        "build_fp_from_parts_2k: {:>8.2} ms -> {:>8.2} ms ({:.2}x)",
        build_fp_before_ns as f64 / 1e6,
        build_fp_after_ns as f64 / 1e6,
        speedup(build_fp_before_ns, build_fp_after_ns)
    );
    eprintln!(
        "build_cache_lru_1500:   {:>8.2} ms -> {:>8.2} ms ({:.2}x)",
        cache_lru_before_ns as f64 / 1e6,
        cache_lru_after_ns as f64 / 1e6,
        speedup(cache_lru_before_ns, cache_lru_after_ns)
    );
    eprintln!(
        "pkg_layout_1000_x5:     {:>8.2} ms -> {:>8.2} ms ({:.2}x)",
        layout_before_ns as f64 / 1e6,
        layout_after_ns as f64 / 1e6,
        speedup(layout_before_ns, layout_after_ns)
    );
    eprintln!(
        "index_search_500_x400:  {:>8.2} ms -> {:>8.2} ms ({:.2}x)",
        search_before_ns as f64 / 1e6,
        search_after_ns as f64 / 1e6,
        speedup(search_before_ns, search_after_ns)
    );
    eprintln!(
        "lockfile_audit_400x300: {:>8.2} ms -> {:>8.2} ms ({:.2}x)",
        audit_before_ns as f64 / 1e6,
        audit_after_ns as f64 / 1e6,
        speedup(audit_before_ns, audit_after_ns)
    );
    eprintln!(
        "semver_solver_dia_200:  {:>8.2} ms -> {:>8.2} ms ({:.2}x)",
        solver_before_ns as f64 / 1e6,
        solver_after_ns as f64 / 1e6,
        speedup(solver_before_ns, solver_after_ns)
    );
    eprintln!(
        "ebg_crc32_508B_50k:     {:>8.2} ms -> {:>8.2} ms ({:.2}x)",
        crc_before_ns as f64 / 1e6,
        crc_after_ns as f64 / 1e6,
        speedup(crc_before_ns, crc_after_ns)
    );
    eprintln!(
        "repo_upgrades_200x1200: {:>8.2} ms -> {:>8.2} ms ({:.2}x)",
        upgrades_before_ns as f64 / 1e6,
        upgrades_after_ns as f64 / 1e6,
        speedup(upgrades_before_ns, upgrades_after_ns)
    );
}
