// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial edge-case, and paired `--release` microbenchmark suite for
//! `sex_pkg::registry_mirror` and `sex_pkg::journal`.

use sex_pkg::blake3_cas::{blake3, Blake3Digest};
use sex_pkg::journal::{
    BackendError, GcReport, InstalledMeta, JournalRecord, StoreBackend, StoreEngine, StoreError,
    TxKind, TxState,
};
use sex_pkg::registry_mirror::{
    sha256, AirGapBundle, AirGapError, Comparator, DependencySpec, LockedPackage, MirrorEndpoint,
    MirrorFetchError, MirrorPoolError, PackageManifest, QuarantineReason, RegistryIndex,
    RegistryMirrorPool, ResolveError, ResolvedLockfile, SemVer, VersionReq, AIRGAP_MAGIC,
    AIRGAP_MAX_PACKAGES, AIRGAP_SIGNED_MAGIC,
};
use sex_pkg::{build, layout, public_key, Manifest, Version};
use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;
use std::time::Instant;

// ============================================================================
// Verbatim origin/master baselines for strict parity & paired benchmarks
// ============================================================================

mod baseline {
    use super::*;
    use std::fmt::Write as _;

    #[derive(Clone, Copy)]
    enum ConstraintSource<'a> {
        Root,
        Pkg(&'a str, SemVer),
    }

    impl ConstraintSource<'_> {
        fn to_label(self) -> String {
            match self {
                Self::Root => String::from("root"),
                Self::Pkg(name, ver) => format!("{name}@{ver}"),
            }
        }
    }

    fn error_rank(err: Option<&ResolveError>) -> u8 {
        match err {
            None => 0,
            Some(ResolveError::NoMatchingVersion { .. }) => 1,
            Some(ResolveError::MissingPackage { .. }) => 2,
            Some(ResolveError::DiamondConflict { .. }) => 3,
            Some(ResolveError::CycleDetected { .. }) => 4,
        }
    }

    fn record_error(slot: &mut Option<ResolveError>, candidate: ResolveError) {
        if error_rank(Some(&candidate)) > error_rank(slot.as_ref()) {
            *slot = Some(candidate);
        }
    }

    fn detect_cycle(selected: &BTreeMap<&str, &PackageManifest>) -> Option<Vec<String>> {
        let nodes: Vec<(&str, &PackageManifest)> = selected.iter().map(|(&k, &v)| (k, v)).collect();
        let n = nodes.len();
        let mut state = vec![0u8; n];
        let mut stack: Vec<usize> = Vec::with_capacity(n);
        for idx in 0..n {
            if state[idx] == 0 {
                if let Some(cycle) = dfs_cycle(idx, &nodes, &mut state, &mut stack) {
                    return Some(cycle);
                }
            }
        }
        None
    }

    fn dfs_cycle(
        idx: usize,
        nodes: &[(&str, &PackageManifest)],
        state: &mut [u8],
        stack: &mut Vec<usize>,
    ) -> Option<Vec<String>> {
        state[idx] = 1;
        stack.push(idx);
        let deps_slice = &nodes[idx].1.dependencies;
        if deps_slice.len() <= 1 || deps_slice.windows(2).all(|w| w[0].name <= w[1].name) {
            for dep in deps_slice {
                if let Ok(dep_idx) =
                    nodes.binary_search_by_key(&dep.name.as_str(), |&(name, _)| name)
                {
                    if state[dep_idx] == 1 {
                        let start = stack.iter().position(|&k| k == dep_idx).unwrap_or(0);
                        let mut cycle: Vec<String> = stack[start..]
                            .iter()
                            .map(|&k| nodes[k].0.to_string())
                            .collect();
                        cycle.push(nodes[dep_idx].0.to_string());
                        return Some(cycle);
                    }
                    if state[dep_idx] == 0 {
                        if let Some(cycle) = dfs_cycle(dep_idx, nodes, state, stack) {
                            return Some(cycle);
                        }
                    }
                }
            }
        } else {
            let mut dep_names: Vec<&str> = deps_slice.iter().map(|d| d.name.as_str()).collect();
            dep_names.sort_unstable();
            for dep_name in dep_names {
                if let Ok(dep_idx) = nodes.binary_search_by_key(&dep_name, |&(name, _)| name) {
                    if state[dep_idx] == 1 {
                        let start = stack.iter().position(|&k| k == dep_idx).unwrap_or(0);
                        let mut cycle: Vec<String> = stack[start..]
                            .iter()
                            .map(|&k| nodes[k].0.to_string())
                            .collect();
                        cycle.push(nodes[dep_idx].0.to_string());
                        return Some(cycle);
                    }
                    if state[dep_idx] == 0 {
                        if let Some(cycle) = dfs_cycle(dep_idx, nodes, state, stack) {
                            return Some(cycle);
                        }
                    }
                }
            }
        }
        stack.pop();
        state[idx] = 2;
        None
    }

    #[derive(Clone, Default)]
    pub struct RegistryIndexBaseline {
        packages: BTreeMap<String, Vec<PackageManifest>>,
    }

    impl RegistryIndexBaseline {
        pub fn new() -> Self {
            Self::default()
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
            let mut constraints: BTreeMap<&str, Vec<(ConstraintSource<'_>, &VersionReq)>> =
                BTreeMap::new();
            for root in roots {
                constraints
                    .entry(root.name.as_str())
                    .or_default()
                    .push((ConstraintSource::Root, &root.req));
            }
            let mut selected: BTreeMap<&str, &PackageManifest> = BTreeMap::new();
            let mut best_error: Option<ResolveError> = None;

            if self.solve_recursive(&mut selected, &mut constraints, &mut best_error) {
                let mut locked = Vec::with_capacity(selected.len());
                for manifest in selected.values() {
                    let mut resolved_deps = Vec::with_capacity(manifest.dependencies.len());
                    for dep in &manifest.dependencies {
                        if let Some(dep_manifest) = selected.get(dep.name.as_str()) {
                            resolved_deps.push((dep.name.clone(), dep_manifest.version));
                        }
                    }
                    locked.push(LockedPackage {
                        name: manifest.name.clone(),
                        version: manifest.version,
                        sha256: manifest.sha256,
                        artifact_path: manifest.artifact_path.clone(),
                        dependencies: resolved_deps,
                    });
                }
                return Ok(ResolvedLockfile::from_packages(locked));
            }

            Err(best_error.unwrap_or_else(|| ResolveError::NoMatchingVersion {
                name: String::from("unknown"),
                req: String::new(),
                required_by: String::from("root"),
            }))
        }

        fn solve_recursive<'a>(
            &'a self,
            selected: &mut BTreeMap<&'a str, &'a PackageManifest>,
            constraints: &mut BTreeMap<&'a str, Vec<(ConstraintSource<'a>, &'a VersionReq)>>,
            best_error: &mut Option<ResolveError>,
        ) -> bool {
            let next_pkg: Option<&'a str> = constraints
                .keys()
                .copied()
                .find(|name| !selected.contains_key(name));

            let Some(pkg_name) = next_pkg else {
                if let Some(cycle) = detect_cycle(selected) {
                    record_error(best_error, ResolveError::CycleDetected { cycle });
                    return false;
                }
                return true;
            };

            let Some(available) = self.packages.get(pkg_name) else {
                if error_rank(best_error.as_ref()) < 2 {
                    let required_by = constraints
                        .get(pkg_name)
                        .and_then(|list| list.first())
                        .map(|(r, _)| r.to_label())
                        .unwrap_or_else(|| String::from("root"));
                    *best_error = Some(ResolveError::MissingPackage {
                        name: pkg_name.to_string(),
                        required_by,
                    });
                }
                return false;
            };

            let candidates: Vec<&'a PackageManifest> = {
                let active_constraints =
                    constraints.get(pkg_name).map(Vec::as_slice).unwrap_or(&[]);
                available
                    .iter()
                    .filter(|m| !m.yanked)
                    .filter(|m| {
                        active_constraints
                            .iter()
                            .all(|(_, req)| req.matches(m.version))
                    })
                    .collect()
            };

            if candidates.is_empty() {
                let active_constraints =
                    constraints.get(pkg_name).map(Vec::as_slice).unwrap_or(&[]);
                if active_constraints.len() > 1 {
                    if error_rank(best_error.as_ref()) < 3 {
                        let mut pairs: Vec<(String, String)> = active_constraints
                            .iter()
                            .map(|(src, req)| (src.to_label(), req.to_string()))
                            .collect();
                        pairs.sort();
                        *best_error = Some(ResolveError::DiamondConflict {
                            name: pkg_name.to_string(),
                            constraints: pairs,
                        });
                    }
                } else if error_rank(best_error.as_ref()) < 1 {
                    let (required_by, req_str) = active_constraints
                        .first()
                        .map(|(r, q)| (r.to_label(), q.to_string()))
                        .unwrap_or_else(|| (String::from("root"), String::new()));
                    *best_error = Some(ResolveError::NoMatchingVersion {
                        name: pkg_name.to_string(),
                        req: req_str,
                        required_by,
                    });
                }
                return false;
            }

            let mut added_keys: Vec<&'a str> = Vec::new();
            for candidate in candidates {
                let source = ConstraintSource::Pkg(candidate.name.as_str(), candidate.version);
                let mut compatible = true;
                for dep in &candidate.dependencies {
                    if let Some(existing) = selected.get(dep.name.as_str()) {
                        if !dep.req.matches(existing.version) {
                            if error_rank(best_error.as_ref()) < 3 {
                                let mut pairs: Vec<(String, String)> = constraints
                                    .get(dep.name.as_str())
                                    .map(Vec::as_slice)
                                    .unwrap_or(&[])
                                    .iter()
                                    .map(|(src, req)| (src.to_label(), req.to_string()))
                                    .collect();
                                pairs.push((source.to_label(), dep.req.to_string()));
                                pairs.sort();
                                *best_error = Some(ResolveError::DiamondConflict {
                                    name: dep.name.clone(),
                                    constraints: pairs,
                                });
                            }
                            compatible = false;
                            break;
                        }
                    }
                }
                if !compatible {
                    continue;
                }

                selected.insert(pkg_name, candidate);
                added_keys.clear();
                for dep in &candidate.dependencies {
                    let dep_name = dep.name.as_str();
                    constraints
                        .entry(dep_name)
                        .or_default()
                        .push((source, &dep.req));
                    added_keys.push(dep_name);
                }

                if self.solve_recursive(selected, constraints, best_error) {
                    return true;
                }

                for &key in &added_keys {
                    if let Some(list) = constraints.get_mut(key) {
                        list.pop();
                        if list.is_empty() {
                            constraints.remove(key);
                        }
                    }
                }
                selected.remove(pkg_name);
            }
            false
        }
    }

    /// Verbatim origin/master `import_signed_into_store` (calls `from_signed_bytes` + `import_into_store`
    /// which re-verifies every blob + whole-bundle digest and clones every blob a second time).
    pub fn import_signed_into_store_baseline(
        bytes: &[u8],
        trusted: &[[u8; 32]],
    ) -> Result<(BTreeMap<[u8; 32], Vec<u8>>, [u8; 32]), AirGapError> {
        let (bundle, signer) = AirGapBundle::from_signed_bytes(bytes, trusted)?;
        let store = bundle.import_into_store()?;
        Ok((store, signer))
    }

    /// Verbatim origin/master `to_signed_bytes` (calls `verify()` first, then encodes separately).
    pub fn to_signed_bytes_baseline(
        bundle: &AirGapBundle,
        seed: [u8; 32],
    ) -> Result<Vec<u8>, AirGapError> {
        bundle.verify()?;
        let mut body = Vec::new();
        body.extend_from_slice(&AIRGAP_SIGNED_MAGIC);
        body.extend_from_slice(&bundle.lockfile.schema_version.to_le_bytes());
        body.extend_from_slice(&bundle.lockfile.lockfile_sha256);
        body.extend_from_slice(&(bundle.lockfile.packages.len() as u32).to_le_bytes());
        for pkg in &bundle.lockfile.packages {
            body.extend_from_slice(&(pkg.name.len() as u16).to_le_bytes());
            body.extend_from_slice(pkg.name.as_bytes());
            body.extend_from_slice(&pkg.version.major.to_le_bytes());
            body.extend_from_slice(&pkg.version.minor.to_le_bytes());
            body.extend_from_slice(&pkg.version.patch.to_le_bytes());
            body.extend_from_slice(&(pkg.artifact_path.len() as u16).to_le_bytes());
            body.extend_from_slice(pkg.artifact_path.as_bytes());
            body.extend_from_slice(&pkg.sha256);
            body.extend_from_slice(&(pkg.dependencies.len() as u16).to_le_bytes());
            for (dep_name, dep_ver) in &pkg.dependencies {
                body.extend_from_slice(&(dep_name.len() as u16).to_le_bytes());
                body.extend_from_slice(dep_name.as_bytes());
                body.extend_from_slice(&dep_ver.major.to_le_bytes());
                body.extend_from_slice(&dep_ver.minor.to_le_bytes());
                body.extend_from_slice(&dep_ver.patch.to_le_bytes());
            }
            let payload = bundle
                .blobs
                .get(&pkg.name)
                .ok_or_else(|| AirGapError::MissingBlob {
                    package: pkg.name.clone(),
                })?;
            body.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            body.extend_from_slice(payload);
        }
        let mut h = sex_pkg::registry_mirror::Sha256Hasher::new();
        h.update(sex_pkg::registry_mirror::AIRGAP_DOMAIN);
        h.update(&body);
        let digest = h.finalize();
        let kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(seed));
        let sig = kp.sk.sign(digest, None);
        body.extend_from_slice(&sex_pkg::registry_mirror::AIRGAP_SIG_TAG);
        body.extend_from_slice(kp.pk.as_ref());
        body.extend_from_slice(sig.as_ref());
        Ok(body)
    }

    /// Verbatim origin/master `checked_live_cas_refs` + `gc_orphans` using full `InstalledMeta::parse`
    /// and `JournalRecord::decode` + `BTreeSet`.
    pub fn gc_orphans_baseline<B: StoreBackend>(backend: &mut B) -> Result<GcReport, StoreError> {
        let mut live = BTreeSet::new();
        let reg_paths = backend
            .list_prefix("registry/")
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        for p in reg_paths {
            let Some(rest) = p.strip_prefix("registry/") else {
                continue;
            };
            if !(rest.ends_with("/meta.txt") || rest.ends_with("/prev/meta.txt")) {
                continue;
            }
            let bytes = backend
                .read(&p)
                .map_err(|e| StoreError::Backend(e.to_string()))?;
            let text = core::str::from_utf8(&bytes)
                .map_err(|_| StoreError::Backend(format!("non-UTF8 metadata at {p}")))?;
            let meta = InstalledMeta::parse(text)?;
            live.extend(meta.referenced_digests());
        }
        let wal_paths = backend
            .list_prefix("journal/")
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        for p in wal_paths {
            let Some(stem) = p
                .strip_prefix("journal/")
                .and_then(|s| s.strip_suffix(".wal"))
            else {
                continue;
            };
            let tx_id = stem
                .parse::<u64>()
                .ok()
                .filter(|&id| stem == id.to_string())
                .ok_or(StoreError::CorruptJournal { tx_id: 0 })?;
            let bytes = backend
                .read(&p)
                .map_err(|e| StoreError::Backend(e.to_string()))?;
            let wal = JournalRecord::decode(tx_id, &bytes)?;
            if wal.tx_id != tx_id {
                return Err(StoreError::CorruptJournal { tx_id });
            }
            for (_, d) in wal.backup_files {
                live.insert(d);
            }
        }
        let paths = backend
            .list_prefix("cas/")
            .map_err(|e| StoreError::Backend(e.to_string()))?;
        let mut report = GcReport::default();
        for p in paths {
            let Some(hex_name) = p.strip_prefix("cas/") else {
                continue;
            };
            let len = backend.read(&p).map(|b| b.len() as u64).unwrap_or(0);
            let is_live = Blake3Digest::from_hex(hex_name).is_some_and(|d| live.contains(&d));
            if is_live {
                report.remaining_blobs += 1;
                report.remaining_bytes = report.remaining_bytes.saturating_add(len);
            } else {
                backend
                    .remove(&p)
                    .map_err(|e| StoreError::Backend(e.to_string()))?;
                report.removed_blobs += 1;
                report.freed_bytes = report.freed_bytes.saturating_add(len);
            }
        }
        Ok(report)
    }

    fn push_uri_baseline(out: &mut String, d: &Blake3Digest) {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        out.push_str("hash://blake3:");
        let mut buf = [0u8; 64];
        for (i, &b) in d.0.iter().enumerate() {
            buf[i * 2] = HEX[(b >> 4) as usize];
            buf[i * 2 + 1] = HEX[(b & 0x0F) as usize];
        }
        out.push_str(core::str::from_utf8(&buf).unwrap());
    }

    /// Verbatim origin/master `InstalledMeta::to_text` (allocates intermediate `index::encode` strings).
    pub fn meta_to_text_baseline(meta: &InstalledMeta) -> String {
        let mut s = String::with_capacity(320 + meta.data_files.len() * 112);
        s.push_str("name=");
        s.push_str(&meta.name);
        s.push_str("\nprogram=");
        s.push_str(&meta.program);
        let _ = write!(
            s,
            "\nversion={}\nrepo={}\npublisher=",
            meta.version, meta.repo
        );
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut pbuf = [0u8; 64];
        for (i, &b) in meta.publisher.iter().enumerate() {
            pbuf[i * 2] = HEX[(b >> 4) as usize];
            pbuf[i * 2 + 1] = HEX[(b & 0x0F) as usize];
        }
        s.push_str(core::str::from_utf8(&pbuf).unwrap());
        s.push_str("\ngrants=");
        s.push_str(&meta.grant_words());
        s.push('\n');
        if !meta.license.is_empty() {
            s.push_str("license=");
            s.push_str(&sex_pkg::index::encode(&meta.license));
            s.push('\n');
        }
        if !meta.summary.is_empty() {
            s.push_str("summary=");
            s.push_str(&sex_pkg::index::encode(&meta.summary));
            s.push('\n');
        }
        if let Some(icon) = &meta.icon_uri {
            s.push_str("icon_uri=");
            s.push_str(icon);
            s.push('\n');
        }
        if !meta.depends.is_empty() {
            s.push_str("depends=");
            for (idx, dep) in meta.depends.iter().enumerate() {
                if idx > 0 {
                    s.push(',');
                }
                s.push_str(dep);
            }
            s.push('\n');
        }
        let _ = writeln!(s, "epoch={}", meta.epoch);
        s.push_str("pkg_blake3=");
        push_uri_baseline(&mut s, &meta.pkg_blake3);
        s.push_str("\nbin_blake3=");
        push_uri_baseline(&mut s, &meta.bin_blake3);
        s.push('\n');
        for (rel, d) in &meta.data_files {
            s.push_str("data=");
            s.push_str(rel);
            s.push('=');
            push_uri_baseline(&mut s, d);
            s.push('\n');
        }
        s
    }
}

// ============================================================================
// Deterministic in-memory & fault-injecting StoreBackend helpers
// ============================================================================

#[derive(Clone, Default)]
struct MemBackend {
    files: BTreeMap<String, Vec<u8>>,
    fail_write_on: Option<String>,
    fail_remove_on: Option<String>,
}

impl StoreBackend for MemBackend {
    fn read(&self, path: &str) -> Result<Vec<u8>, BackendError> {
        self.files.get(path).cloned().ok_or(BackendError::NotFound)
    }

    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), BackendError> {
        if self.fail_write_on.as_deref() == Some(path) {
            self.fail_write_on = None;
            return Err(BackendError::Io(format!("injected write failure on {path}")));
        }
        self.files.insert(path.to_string(), data.to_vec());
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<(), BackendError> {
        if self.fail_remove_on.as_deref() == Some(path) {
            self.fail_remove_on = None;
            return Err(BackendError::Io(format!(
                "injected remove failure on {path}"
            )));
        }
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

fn make_signed_pkg(
    name: &str,
    version: &str,
    data_count: usize,
    seed: [u8; 32],
) -> (Vec<u8>, sex_pkg::Layout, Blake3Digest) {
    let mut manifest = Manifest::new(name, version);
    manifest.summary = format!("Package {name} v{version} (summary=100% clean)");
    manifest.license = String::from("GPL-3.0-only OR MIT");
    manifest.grants = sex_pkg::GRANT_NETWORK;

    let bin_name = format!("bin/{name}");
    let bin_bytes = format!("\x7fELF-{name}-{version}-payload").into_bytes();
    let data_entries: Vec<(String, Vec<u8>)> = (0..data_count)
        .map(|i| {
            (
                format!("data/assets/file_{i:03}.dat"),
                format!("asset-{name}-{version}-{i:03}-content").into_bytes(),
            )
        })
        .collect();
    let mut files: Vec<(&str, &[u8])> = Vec::with_capacity(1 + data_count);
    files.push((bin_name.as_str(), bin_bytes.as_slice()));
    for (p, b) in &data_entries {
        files.push((p.as_str(), b.as_slice()));
    }
    let pkg_bytes = build(&manifest, &files, seed).expect("build package");
    let lay = layout::<()>(pkg_bytes.len() as u64, |off, buf| {
        let s = off as usize;
        buf.copy_from_slice(&pkg_bytes[s..s + buf.len()]);
        Ok(())
    })
    .expect("layout");
    let digest = blake3(&pkg_bytes);
    (pkg_bytes, lay, digest)
}

/// Deterministic xorshift64* PRNG for repeatable randomized parity fuzzing.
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
    fn usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn median_ns(mut samples: Vec<u128>) -> u128 {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

// ============================================================================
// 1. Parity Tests: SemVer, Solver (SAT + UNSAT), AirGapBundle, Journal & GC
// ============================================================================

#[test]
fn parity_semver_boundary_intervals_and_version_reqs() {
    let boundary_versions = [
        SemVer::new(0, 0, 0),
        SemVer::new(0, 0, 1),
        SemVer::new(0, 1, 0),
        SemVer::new(0, 1, u32::MAX),
        SemVer::new(0, u32::MAX, 0),
        SemVer::new(0, u32::MAX, u32::MAX),
        SemVer::new(1, 0, 0),
        SemVer::new(1, 2, 3),
        SemVer::new(1, 2, u32::MAX),
        SemVer::new(1, u32::MAX, u32::MAX),
        SemVer::new(2, 0, 0),
        SemVer::new(u32::MAX, 0, 0),
        SemVer::new(u32::MAX, u32::MAX, u32::MAX - 1),
        SemVer::new(u32::MAX, u32::MAX, u32::MAX),
    ];

    let req_strs = [
        "<0.0.0",
        "<=0.0.0",
        "=0.0.0",
        "^0.0.0",
        "~0.0.0",
        ">0.0.0",
        ">=0.0.0",
        "^0.1.0",
        "^0.4294967295.0",
        "~1.2.3",
        "~1.4294967295.0",
        "^4294967295.0.0",
        "=4294967295.4294967295.4294967295",
        ">4294967295.4294967295.4294967295",
        "<4294967295.4294967295.4294967295",
        ">=0.1.0, <2.0.0",
        ">=1.2.3, <=1.2.3",
        ">1.2.3, <1.2.3",
        "^1.0.0, ^2.0.0",
    ];

    let mut base = baseline::RegistryIndexBaseline::new();
    let mut opt = RegistryIndex::new();
    for (i, &v) in boundary_versions.iter().enumerate() {
        let pm = PackageManifest::new("edge", v, sha256(&(i as u32).to_le_bytes()));
        base.publish(pm.clone());
        opt.publish(pm);
    }

    for &rs in &req_strs {
        let req = VersionReq::parse(rs).expect("valid req");
        let roots = vec![DependencySpec::new("edge", req)];
        assert_eq!(
            base.resolve(&roots),
            opt.resolve(&roots),
            "mismatch for boundary req '{rs}'"
        );
    }

    // Empty comparators (manually constructed) must also match baseline.
    let empty_req = VersionReq {
        comparators: Vec::new(),
    };
    let roots = vec![DependencySpec::new("edge", empty_req)];
    assert_eq!(base.resolve(&roots), opt.resolve(&roots));

    // Malformed SemVer / comparator rejection checks.
    assert!(SemVer::parse("4294967296.0.0").is_err());
    assert!(SemVer::parse("-1.0.0").is_err());
    assert!(Comparator::parse("!=1.0.0").is_err());
    assert!(VersionReq::parse("   ").is_err());
}

#[test]
fn parity_randomized_sat_and_unsat_dependency_graphs() {
    let mut rng = Rng(0x5E05_2027_CAFE_BABEu64);
    let req_templates = [
        "^1.0.0",
        "^1.1.0",
        "^1.2.0",
        "~1.0.0",
        "~1.1.0",
        ">=1.0.0, <1.2.0",
        ">=1.0.0, <1.3.0",
        ">=1.1.0, <=1.3.0",
        "=1.0.0",
        "=1.2.0",
        "^2.0.0",
    ];
    let pkg_names: Vec<String> = (0..9).map(|i| format!("pkg-{i:02}")).collect();

    let mut sat_count = 0usize;
    let mut unsat_count = 0usize;
    let mut cycle_count = 0usize;
    let mut diamond_count = 0usize;

    for trial in 0..80usize {
        let mut base = baseline::RegistryIndexBaseline::new();
        let mut opt = RegistryIndex::new();

        let num_pkgs = 5 + rng.usize(4);
        for p_idx in 0..num_pkgs {
            let num_vers = 1 + rng.usize(4);
            for v_idx in 0..num_vers {
                let major = if rng.usize(6) == 0 { 2 } else { 1 };
                let minor = v_idx as u32;
                let patch = rng.usize(2) as u32;
                let ver = SemVer::new(major, minor, patch);
                let mut pm = PackageManifest::new(
                    pkg_names[p_idx].clone(),
                    ver,
                    sha256(&[trial as u8, p_idx as u8, v_idx as u8, major as u8]),
                );
                if rng.usize(10) == 0 {
                    pm = pm.with_yanked(true);
                }
                let dep_count = rng.usize(3);
                for _ in 0..dep_count {
                    let target_idx = rng.usize(num_pkgs + 1); // +1 occasionally introduces missing pkg
                    let target_name = if target_idx < num_pkgs {
                        pkg_names[target_idx].clone()
                    } else {
                        String::from("missing-dep")
                    };
                    let req_s = req_templates[rng.usize(req_templates.len())];
                    pm = pm.with_dep(DependencySpec::parse(target_name, req_s).unwrap());
                }
                base.publish(pm.clone());
                opt.publish(pm);
            }
        }

        let root_count = 1 + rng.usize(3);
        let mut roots = Vec::with_capacity(root_count);
        for _ in 0..root_count {
            let target = &pkg_names[rng.usize(num_pkgs)];
            let req_s = req_templates[rng.usize(req_templates.len())];
            roots.push(DependencySpec::parse(target.clone(), req_s).unwrap());
        }

        let res_base = base.resolve(&roots);
        let res_opt = opt.resolve(&roots);
        assert_eq!(
            res_base, res_opt,
            "exact SAT/UNSAT parity mismatch on randomized trial {trial}"
        );
        match &res_opt {
            Ok(_) => sat_count += 1,
            Err(ResolveError::CycleDetected { .. }) => {
                unsat_count += 1;
                cycle_count += 1;
            }
            Err(ResolveError::DiamondConflict { .. }) => {
                unsat_count += 1;
                diamond_count += 1;
            }
            Err(_) => unsat_count += 1,
        }
    }

    assert!(sat_count > 0 && unsat_count > 0);
    assert!(cycle_count + diamond_count > 0);
}

#[test]
fn parity_airgap_bundle_and_signed_store_import() {
    let seed = [0x42u8; 32];
    let pk = public_key(seed);

    let mut idx = RegistryIndex::new();
    let mut blobs = BTreeMap::new();
    for i in 0..12u32 {
        let name = format!("svc-{i:02}");
        let payload = vec![(i as u8).wrapping_mul(17); 4096 + (i as usize) * 137];
        let digest = sha256(&payload);
        let mut pm = PackageManifest::new(name.clone(), SemVer::new(1, i % 4, 0), digest);
        if i > 0 {
            pm = pm.with_dep(
                DependencySpec::parse(format!("svc-{:02}", i - 1), ">=1.0.0, <2.0.0").unwrap(),
            );
        }
        idx.publish(pm);
        blobs.insert(name, payload);
    }

    let lockfile = idx
        .resolve(&[DependencySpec::parse("svc-11", "^1.0.0").unwrap()])
        .expect("resolve chain");
    let bundle = AirGapBundle::export(lockfile, &blobs).expect("export");
    bundle.verify().expect("verify");

    let signed_base = baseline::to_signed_bytes_baseline(&bundle, seed).expect("baseline sign");
    let signed_opt = bundle.to_signed_bytes(seed).expect("opt sign");
    assert_eq!(
        signed_base, signed_opt,
        "signed SEXAIR02 wire bytes must match byte-for-byte"
    );

    let (store_base, pk_base) =
        baseline::import_signed_into_store_baseline(&signed_opt, &[pk]).expect("baseline import");
    let (store_opt, pk_opt) =
        AirGapBundle::import_signed_into_store(&signed_opt, &[pk]).expect("opt import");
    assert_eq!(pk_base, pk_opt);
    assert_eq!(store_base, store_opt);

    // Mutating bundle blob after export must still be rejected by to_signed_bytes!
    let mut tampered = bundle.clone();
    if let Some(b) = tampered.blobs.get_mut("svc-05") {
        b[0] ^= 0xFF;
    }
    assert!(matches!(
        tampered.to_signed_bytes(seed),
        Err(AirGapError::BlobDigestMismatch { .. })
    ));

    // Mutating bundle_sha256 must also be rejected by to_signed_bytes!
    let mut bad_digest_bundle = bundle.clone();
    bad_digest_bundle.bundle_sha256[0] ^= 0x01;
    assert!(matches!(
        bad_digest_bundle.to_signed_bytes(seed),
        Err(AirGapError::BundleDigestMismatch { .. })
    ));
}

#[test]
fn parity_journal_meta_wal_gc_and_recovery_adversarial() {
    let seed = [0x77u8; 32];
    let pk = public_key(seed);

    let mut engine = StoreEngine::new(MemBackend::default());
    engine.trust_key(pk).expect("trust_key");
    assert_eq!(engine.trusted_keys(), vec![pk]);

    // Install v1, upgrade to v2 (keep_previous = true), verify InstalledMeta::to_text byte parity.
    let (pkg1, lay1, d1) = make_signed_pkg("quill", "1.0.0", 8, seed);
    let r1 = engine
        .install_verified_layout(
            "main",
            1,
            &lay1.manifest,
            &lay1.entries,
            &pkg1,
            d1,
            pk,
            None,
            &[String::from("core")],
            false,
            true,
        )
        .expect("install v1");
    assert_eq!(r1.kind, TxKind::Install);

    let meta1 = engine.execution_metadata("quill").expect("meta1");
    assert_eq!(meta1.to_text(), baseline::meta_to_text_baseline(&meta1));
    assert_eq!(InstalledMeta::parse(&meta1.to_text()).unwrap(), meta1);

    let (pkg2, lay2, d2) = make_signed_pkg("quill", "2.0.0", 10, seed);
    let r2 = engine
        .install_verified_layout(
            "main",
            2,
            &lay2.manifest,
            &lay2.entries,
            &pkg2,
            d2,
            pk,
            None,
            &[String::from("core")],
            false,
            true,
        )
        .expect("upgrade v2");
    assert_eq!(r2.kind, TxKind::Upgrade);
    assert_eq!(r2.previous_version, Some(Version([1, 0, 0, 0])));

    // Plant orphan CAS blobs and compare gc_orphans against verbatim baseline on cloned backends.
    let orphan1 = blake3(b"orphan-blob-alpha");
    let orphan2 = blake3(b"orphan-blob-beta-longer");
    engine
        .backend_mut()
        .write_atomic(&format!("cas/{}", orphan1.to_hex()), b"orphan-blob-alpha")
        .unwrap();
    engine
        .backend_mut()
        .write_atomic(
            &format!("cas/{}", orphan2.to_hex()),
            b"orphan-blob-beta-longer",
        )
        .unwrap();

    let mut base_backend = engine.backend().clone();
    let gc_base = baseline::gc_orphans_baseline(&mut base_backend).expect("baseline gc");
    let gc_opt = engine.gc_orphans().expect("opt gc");
    assert_eq!(gc_base, gc_opt);
    assert_eq!(gc_opt.removed_blobs, 2);
    assert_eq!(engine.backend().files, base_backend.files);

    // Rollback to v1 and verify.
    let rb = engine.rollback("quill").expect("rollback");
    assert_eq!(rb.version, Version([1, 0, 0, 0]));
    assert_eq!(
        engine.execution_metadata("quill").unwrap().version,
        Version([1, 0, 0, 0])
    );

    // Adversarial: fault-inject mid-upgrade write failure -> must roll back cleanly to v1!
    engine.backend_mut().fail_write_on = Some(String::from("data/quill/assets/file_005.dat"));
    let err = engine
        .install_verified_layout(
            "main",
            3,
            &lay2.manifest,
            &lay2.entries,
            &pkg2,
            d2,
            pk,
            None,
            &[],
            false,
            true,
        )
        .unwrap_err();
    assert!(matches!(
        err,
        StoreError::ExtractFailed {
            rolled_back: true,
            ..
        }
    ));
    engine.backend_mut().fail_write_on = None;
    assert_eq!(
        engine.execution_metadata("quill").unwrap().version,
        Version([1, 0, 0, 0])
    );

    // Adversarial: corrupt & truncated WALs, leading-zero WAL filename, uppercase checksum,
    // plus valid Prepared and Committed WALs coexisting in journal/.
    let bad_wals: [(&str, &[u8]); 5] = [
        ("journal/01.wal", b"leading-zero-not-canonical"),
        ("journal/99.wal", b"tx_id=99\nkind=install\ntruncated"),
        ("journal/100.wal", &[0xFF, 0xFE, 0x00]),
        (
            "journal/101.wal",
            b"tx_id=101\nkind=install\nstate=prepared\nprogram=bad\nname=bad\nchecksum=AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\n",
        ),
        (
            "journal/102.wal",
            b"tx_id=102\nkind=install\nstate=prepared\nprogram=bad\nname=bad\ntouch=../etc/passwd\nchecksum=0000000000000000000000000000000000000000000000000000000000000000\n",
        ),
    ];
    let mut rec_engine = StoreEngine::new(MemBackend::default());
    for (p, bytes) in bad_wals {
        rec_engine.backend_mut().write_atomic(p, bytes).unwrap();
    }
    // Fail-closed GC must refuse to delete anything while corrupt WALs exist!
    let orphan = blake3(b"protected-orphan");
    rec_engine
        .backend_mut()
        .write_atomic(&format!("cas/{}", orphan.to_hex()), b"protected-orphan")
        .unwrap();
    assert!(rec_engine.gc_orphans().is_err());
    assert!(rec_engine
        .backend()
        .exists(&format!("cas/{}", orphan.to_hex())));

    // Add valid Prepared WAL (creates stale file) + Committed WAL (must be cleaned without rollback).
    rec_engine
        .backend_mut()
        .write_atomic("bin/tempapp", b"stale-binary")
        .unwrap();
    let prep_wal = JournalRecord {
        tx_id: 200,
        kind: TxKind::Install,
        state: TxState::Prepared,
        program: String::from("tempapp"),
        name: String::from("tempapp"),
        touched_paths: vec![String::from("bin/tempapp")],
        backup_files: Vec::new(),
        added_blobs: Vec::new(),
    };
    rec_engine
        .backend_mut()
        .write_atomic("journal/200.wal", &prep_wal.encode())
        .unwrap();
    let comm_wal = JournalRecord {
        tx_id: 201,
        kind: TxKind::Install,
        state: TxState::Committed,
        program: String::from("doneapp"),
        name: String::from("doneapp"),
        touched_paths: vec![String::from("bin/doneapp")],
        backup_files: Vec::new(),
        added_blobs: Vec::new(),
    };
    rec_engine
        .backend_mut()
        .write_atomic("bin/doneapp", b"committed-binary")
        .unwrap();
    rec_engine
        .backend_mut()
        .write_atomic("journal/201.wal", &comm_wal.encode())
        .unwrap();

    let rep = rec_engine.recover_pending().expect("recover_pending");
    assert_eq!(rep.recovered, 1);
    assert_eq!(rep.cleaned_committed, 1);
    assert_eq!(rep.corrupt.len(), 5);
    assert!(!rec_engine.backend().exists("bin/tempapp"));
    assert!(rec_engine.backend().exists("bin/doneapp"));

    // Adversarial: hand-edited meta.txt with duplicate `data=` key must match baseline GC parity!
    let mut dup_engine = StoreEngine::new(MemBackend::default());
    let d_old = blake3(b"old-data");
    let d_new = blake3(b"new-data");
    let d_pkg = blake3(b"pkg");
    let d_bin = blake3(b"bin");
    for (d, b) in [
        (d_old, &b"old-data"[..]),
        (d_new, &b"new-data"[..]),
        (d_pkg, &b"pkg"[..]),
        (d_bin, &b"bin"[..]),
    ] {
        dup_engine
            .backend_mut()
            .write_atomic(&format!("cas/{}", d.to_hex()), b)
            .unwrap();
    }
    let meta_with_dup = format!(
        "name=dupapp\nprogram=dupapp\nversion=1.0\nrepo=main\npublisher={}\ngrants=none\nepoch=1\npkg_blake3={}\nbin_blake3={}\ndata=cfg.txt={}\ndata=cfg.txt={}\n",
        sex_pkg::hex(&pk),
        d_pkg.to_uri(),
        d_bin.to_uri(),
        d_old.to_uri(),
        d_new.to_uri(),
    );
    dup_engine
        .backend_mut()
        .write_atomic("registry/dupapp/meta.txt", meta_with_dup.as_bytes())
        .unwrap();
    let mut dup_base = dup_engine.backend().clone();
    let r_base = baseline::gc_orphans_baseline(&mut dup_base).unwrap();
    let r_opt = dup_engine.gc_orphans().unwrap();
    assert_eq!(r_base, r_opt);
    assert_eq!(r_opt.removed_blobs, 1); // d_old overwritten by d_new -> reclaimed!
    assert_eq!(dup_engine.backend().files, dup_base.files);

    // Prune fault-injection rollback + successful prune.
    engine.backend_mut().fail_remove_on = Some(String::from("registry/quill/meta.txt"));
    let prune_err = engine.prune("quill").unwrap_err();
    assert!(matches!(
        prune_err,
        StoreError::ExtractFailed {
            rolled_back: true,
            ..
        }
    ));
    engine.backend_mut().fail_remove_on = None;
    assert!(engine.execution_metadata("quill").is_some());

    let pruned = engine.prune("quill").expect("prune succeeds");
    assert_eq!(pruned.kind, TxKind::Prune);
    assert!(engine.execution_metadata("quill").is_none());
    assert_eq!(engine.cas_usage(), (0, 0, 0));

    // Regression: corrupt meta.txt and corrupt prev/meta.txt with a valid `data=` line BEFORE
    // an invalid field must NOT leak phantom CAS digests into `live_cas_refs()` or `cas_usage()`.
    let mut leak_engine = StoreEngine::new(MemBackend::default());
    let phantom_a = blake3(b"phantom-meta-data");
    let phantom_b = blake3(b"phantom-prev-data");
    let valid_pkg = blake3(b"valid-pkg-bytes");
    let valid_bin = blake3(b"valid-bin-bytes");
    for (d, bytes) in [
        (phantom_a, &b"phantom-meta-data"[..]),
        (phantom_b, &b"phantom-prev-data"[..]),
        (valid_pkg, &b"valid-pkg-bytes"[..]),
        (valid_bin, &b"valid-bin-bytes"[..]),
    ] {
        leak_engine
            .backend_mut()
            .write_atomic(&format!("cas/{}", d.to_hex()), bytes)
            .unwrap();
    }
    // 1. Corrupt live meta.txt: valid data= line followed by invalid epoch.
    let corrupt_live = format!(
        "name=badlive\nprogram=badlive\nversion=1.0\nrepo=main\npublisher={}\ndata=a.dat={}\nepoch=not_a_number\npkg_blake3={}\nbin_blake3={}\n",
        sex_pkg::hex(&pk),
        phantom_a.to_uri(),
        valid_pkg.to_uri(),
        valid_bin.to_uri(),
    );
    leak_engine
        .backend_mut()
        .write_atomic("registry/badlive/meta.txt", corrupt_live.as_bytes())
        .unwrap();
    // 2. Valid live meta.txt + corrupt prev/meta.txt (valid data= line followed by invalid grant).
    let good_live = format!(
        "name=goodlive\nprogram=goodlive\nversion=2.0\nrepo=main\npublisher={}\ngrants=none\nepoch=2\npkg_blake3={}\nbin_blake3={}\n",
        sex_pkg::hex(&pk),
        valid_pkg.to_uri(),
        valid_bin.to_uri(),
    );
    let corrupt_prev = format!(
        "name=goodlive\nprogram=goodlive\nversion=1.0\nrepo=main\npublisher={}\ndata=prev.dat={}\ngrants=root_bogus\nepoch=1\npkg_blake3={}\nbin_blake3={}\n",
        sex_pkg::hex(&pk),
        phantom_b.to_uri(),
        valid_pkg.to_uri(),
        valid_bin.to_uri(),
    );
    leak_engine
        .backend_mut()
        .write_atomic("registry/goodlive/meta.txt", good_live.as_bytes())
        .unwrap();
    leak_engine
        .backend_mut()
        .write_atomic("registry/goodlive/prev/meta.txt", corrupt_prev.as_bytes())
        .unwrap();

    let live_refs = leak_engine.live_cas_refs();
    assert!(!live_refs.contains(&phantom_a), "corrupt meta.txt leaked digest");
    assert!(!live_refs.contains(&phantom_b), "corrupt prev/meta.txt leaked digest");
    assert!(live_refs.contains(&valid_pkg));
    assert!(live_refs.contains(&valid_bin));
    assert_eq!(live_refs.len(), 2);

    let (cas_count, total_bytes, orphan_bytes) = leak_engine.cas_usage();
    assert_eq!(cas_count, 4);
    let expected_orphans = (b"phantom-meta-data".len() + b"phantom-prev-data".len()) as u64;
    assert_eq!(orphan_bytes, expected_orphans);
    assert_eq!(
        total_bytes,
        expected_orphans + (b"valid-pkg-bytes".len() + b"valid-bin-bytes".len()) as u64
    );
}

#[test]
fn adversarial_mirror_pool_quarantine_and_large_catalog_sync() {
    let payload = b"verified-mirror-artifact-payload".to_vec();
    let digest = sha256(&payload);

    let mut pool = RegistryMirrorPool::new();
    for i in (0..16u16).rev() {
        pool.add_mirror(MirrorEndpoint::new(
            format!("mirror-{i:02}"),
            format!("https://m{i:02}.sexos.org"),
            i * 5,
        ));
    }
    // Re-register mirror-00 with lower priority (100) and verify deterministic ordering.
    pool.add_mirror(MirrorEndpoint::new(
        "mirror-00",
        "https://m00-slow.sexos.org",
        100,
    ));
    assert_eq!(pool.mirrors()[0].id, "mirror-01");
    assert_eq!(pool.mirrors().last().unwrap().id, "mirror-00");

    let res = pool
        .fetch_verified_blob("packages/app.sexpkg", digest, |m, _| match m.id.as_str() {
            "mirror-01" => Ok(b"tampered-evil-bytes".to_vec()),
            "mirror-02" => Err(MirrorFetchError::Timeout),
            "mirror-03" => Err(MirrorFetchError::NotFound),
            "mirror-04" => Err(MirrorFetchError::Transport(String::from("reset"))),
            _ => Ok(payload.clone()),
        })
        .expect("failover to mirror-05");
    assert_eq!(res.mirror_id, "mirror-05");
    assert_eq!(res.attempts.len(), 5);
    assert!(pool.get("mirror-01").unwrap().is_quarantined());

    // Quarantine all remaining mirrors -> must return AllMirrorsQuarantined without calling fetcher.
    let ids: Vec<String> = pool.mirrors().iter().map(|m| m.id.clone()).collect();
    for id in ids {
        assert!(pool.quarantine_mirror(&id, QuarantineReason::Manual));
    }
    let err = pool
        .fetch_verified_blob("packages/app.sexpkg", digest, |_, _| {
            panic!("fetcher must not be called when all mirrors are quarantined")
        })
        .unwrap_err();
    assert_eq!(err, MirrorPoolError::AllMirrorsQuarantined);

    // AirGapBundle OOM bomb & header rejection checks.
    let mut bomb = Vec::new();
    bomb.extend_from_slice(&AIRGAP_MAGIC);
    bomb.extend_from_slice(&1u32.to_le_bytes());
    bomb.extend_from_slice(&[0u8; 32]);
    bomb.extend_from_slice(&((AIRGAP_MAX_PACKAGES as u32) + 1).to_le_bytes());
    let trailer = sha256(&bomb);
    bomb.extend_from_slice(&trailer);
    assert_eq!(
        AirGapBundle::from_bytes(&bomb),
        Err(AirGapError::LimitExceeded)
    );
}

// ============================================================================
// 2. Paired --release Microbenchmarks (Baseline vs Optimized, Median of Trials)
// ============================================================================

#[test]
fn bench_pkg_mirror_journal_before_after() {
    let is_debug = cfg!(debug_assertions);
    let trials = if is_debug { 3 } else { 7 };

    fn speedup(before_ns: u128, after_ns: u128) -> f64 {
        before_ns as f64 / (after_ns.max(1) as f64)
    }

    // ------------------------------------------------------------------------
    // Bench 1: RegistryIndex::publish (mirror catalog sync: pkgs x versions)
    // ------------------------------------------------------------------------
    let sync_pkgs = if is_debug { 30u32 } else { 150u32 };
    let sync_vers = if is_debug { 10u32 } else { 30u32 };
    let manifests: Vec<PackageManifest> = (0..sync_pkgs)
        .flat_map(|p| {
            let name = format!("mirror-pkg-{p:04}");
            (0..sync_vers).map(move |v| {
                PackageManifest::new(
                    name.clone(),
                    SemVer::new(1, v, 0),
                    sha256(&[p as u8, (p >> 8) as u8, v as u8]),
                )
            })
        })
        .collect();

    let mut pub_base_samples = Vec::with_capacity(trials);
    let mut pub_opt_samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let mut b = baseline::RegistryIndexBaseline::new();
        for m in &manifests {
            b.publish(black_box(m.clone()));
        }
        black_box(&b);
        pub_base_samples.push(t0.elapsed().as_nanos());

        let t0 = Instant::now();
        let mut o = RegistryIndex::new();
        for m in &manifests {
            o.publish(black_box(m.clone()));
        }
        black_box(&o);
        pub_opt_samples.push(t0.elapsed().as_nanos());
    }
    let pub_base_ns = median_ns(pub_base_samples);
    let pub_opt_ns = median_ns(pub_opt_samples);

    // ------------------------------------------------------------------------
    // Bench 2: Deep Diamond Backtracking (chain of D pkgs x K versions + shared)
    // ------------------------------------------------------------------------
    let chain_depth = if is_debug { 4usize } else { 5usize };
    let vers_per_pkg = if is_debug { 3u32 } else { 4u32 };
    let mut dm_base = baseline::RegistryIndexBaseline::new();
    let mut dm_opt = RegistryIndex::new();
    for i in 0..chain_depth {
        let name = format!("node-{i:02}");
        for minor in 0..vers_per_pkg {
            let mut pm = PackageManifest::new(
                name.clone(),
                SemVer::new(1, minor, 0),
                sha256(&[i as u8, minor as u8]),
            );
            if i + 1 < chain_depth {
                pm = pm.with_dep(
                    DependencySpec::parse(format!("node-{:02}", i + 1), "^1.0.0").unwrap(),
                );
            }
            if i + 1 == chain_depth {
                pm = pm.with_dep(DependencySpec::parse("a-core", ">=1.0.0, <1.2.0").unwrap());
            } else if i % 2 == 0 {
                pm = pm.with_dep(DependencySpec::parse("a-core", "^1.0.0").unwrap());
            }
            dm_base.publish(pm.clone());
            dm_opt.publish(pm);
        }
    }
    for minor in 0..(vers_per_pkg + 2) {
        let pm = PackageManifest::new("a-core", SemVer::new(1, minor, 0), sha256(&[0xAA, minor as u8]));
        dm_base.publish(pm.clone());
        dm_opt.publish(pm);
    }
    let dm_roots = vec![DependencySpec::parse("node-00", "^1.0.0").unwrap()];
    assert_eq!(
        dm_base.resolve(&dm_roots).unwrap(),
        dm_opt.resolve(&dm_roots).unwrap()
    );

    let dm_iters = if is_debug { 2 } else { 10 };
    let mut dm_base_samples = Vec::with_capacity(trials);
    let mut dm_opt_samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let mut acc = 0u32;
        for _ in 0..dm_iters {
            acc = acc.wrapping_add(
                dm_base
                    .resolve(black_box(&dm_roots))
                    .unwrap()
                    .get("a-core")
                    .unwrap()
                    .version
                    .minor,
            );
        }
        black_box(acc);
        dm_base_samples.push(t0.elapsed().as_nanos());

        let t0 = Instant::now();
        let mut acc = 0u32;
        for _ in 0..dm_iters {
            acc = acc.wrapping_add(
                dm_opt
                    .resolve(black_box(&dm_roots))
                    .unwrap()
                    .get("a-core")
                    .unwrap()
                    .version
                    .minor,
            );
        }
        black_box(acc);
        dm_opt_samples.push(t0.elapsed().as_nanos());
    }
    let dm_base_ns = median_ns(dm_base_samples);
    let dm_opt_ns = median_ns(dm_opt_samples);

    // ------------------------------------------------------------------------
    // Bench 3: Large Mirror Catalog Resolve (many unrelated packages + diamond)
    // ------------------------------------------------------------------------
    let bg_pkgs = if is_debug { 100u32 } else { 1_000u32 };
    let mut cat_base = baseline::RegistryIndexBaseline::new();
    let mut cat_opt = RegistryIndex::new();
    for i in 0..bg_pkgs {
        let name = format!("catalog-{i:04}");
        for v in 0..4u32 {
            let pm = PackageManifest::new(
                name.clone(),
                SemVer::new(1, v, 0),
                sha256(&[i as u8, v as u8]),
            );
            cat_base.publish(pm.clone());
            cat_opt.publish(pm);
        }
    }
    // Add a 16-package reachable DAG inside the large mirror catalog.
    for i in 0..16u32 {
        let name = format!("app-{i:02}");
        for v in 0..12u32 {
            let mut pm = PackageManifest::new(
                name.clone(),
                SemVer::new(1, v, 0),
                sha256(&[0xC0, i as u8, v as u8]),
            );
            if i + 1 < 16 {
                pm = pm.with_dep(
                    DependencySpec::parse(format!("app-{:02}", i + 1), ">=1.0.0, <1.8.0").unwrap(),
                );
            }
            if i + 2 < 16 {
                pm = pm.with_dep(
                    DependencySpec::parse(format!("app-{:02}", i + 2), "^1.0.0").unwrap(),
                );
            }
            cat_base.publish(pm.clone());
            cat_opt.publish(pm);
        }
    }
    let cat_roots = vec![DependencySpec::parse("app-00", "^1.0.0").unwrap()];
    assert_eq!(
        cat_base.resolve(&cat_roots).unwrap(),
        cat_opt.resolve(&cat_roots).unwrap()
    );

    let cat_iters = if is_debug { 5 } else { 100 };
    let mut cat_base_samples = Vec::with_capacity(trials);
    let mut cat_opt_samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..cat_iters {
            acc += cat_base.resolve(black_box(&cat_roots)).unwrap().packages.len();
        }
        black_box(acc);
        cat_base_samples.push(t0.elapsed().as_nanos());

        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..cat_iters {
            acc += cat_opt.resolve(black_box(&cat_roots)).unwrap().packages.len();
        }
        black_box(acc);
        cat_opt_samples.push(t0.elapsed().as_nanos());
    }
    let cat_base_ns = median_ns(cat_base_samples);
    let cat_opt_ns = median_ns(cat_opt_samples);

    // ------------------------------------------------------------------------
    // Bench 4: AirGapBundle to_signed_bytes + import_signed_into_store
    // ------------------------------------------------------------------------
    let seed = [0x91u8; 32];
    let pk = public_key(seed);
    let bundle_pkgs = if is_debug { 4usize } else { 16usize };
    let blob_size = if is_debug { 4096usize } else { 65_536usize };
    let mut ag_idx = RegistryIndex::new();
    let mut ag_blobs = BTreeMap::new();
    for i in 0..bundle_pkgs {
        let name = format!("bundle-{i:02}");
        let mut data = vec![0u8; blob_size];
        for (j, b) in data.iter_mut().enumerate() {
            *b = ((i * 31 + j * 13) & 0xFF) as u8;
        }
        let d = sha256(&data);
        ag_idx.publish(PackageManifest::new(name.clone(), SemVer::new(1, 0, 0), d));
        ag_blobs.insert(name, data);
    }
    let ag_roots: Vec<DependencySpec> = (0..bundle_pkgs)
        .map(|i| DependencySpec::parse(format!("bundle-{i:02}"), "^1.0.0").unwrap())
        .collect();
    let ag_lf = ag_idx.resolve(&ag_roots).unwrap();
    let ag_bundle = AirGapBundle::export(ag_lf, &ag_blobs).unwrap();
    let ag_signed = ag_bundle.to_signed_bytes(seed).unwrap();
    assert_eq!(
        baseline::to_signed_bytes_baseline(&ag_bundle, seed).unwrap(),
        ag_signed
    );
    assert_eq!(
        baseline::import_signed_into_store_baseline(&ag_signed, &[pk]).unwrap(),
        AirGapBundle::import_signed_into_store(&ag_signed, &[pk]).unwrap()
    );

    let ag_iters = if is_debug { 1 } else { 8 };
    let mut ag_base_samples = Vec::with_capacity(trials);
    let mut ag_opt_samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..ag_iters {
            let s = baseline::to_signed_bytes_baseline(black_box(&ag_bundle), seed).unwrap();
            let (st, _) =
                baseline::import_signed_into_store_baseline(black_box(&s), &[pk]).unwrap();
            acc += st.len();
        }
        black_box(acc);
        ag_base_samples.push(t0.elapsed().as_nanos());

        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..ag_iters {
            let s = black_box(&ag_bundle).to_signed_bytes(seed).unwrap();
            let (st, _) = AirGapBundle::import_signed_into_store(black_box(&s), &[pk]).unwrap();
            acc += st.len();
        }
        black_box(acc);
        ag_opt_samples.push(t0.elapsed().as_nanos());
    }
    let ag_base_ns = median_ns(ag_base_samples);
    let ag_opt_ns = median_ns(ag_opt_samples);

    // ------------------------------------------------------------------------
    // Bench 5: StoreEngine gc_orphans (N installed pkgs + prev/ + data files)
    // ------------------------------------------------------------------------
    let gc_pkgs = if is_debug { 10usize } else { 60usize };
    let gc_data_per_pkg = if is_debug { 6usize } else { 20usize };
    let mut gc_template = StoreEngine::new(MemBackend::default());
    for i in 0..gc_pkgs {
        let prog = format!("app{i:03}");
        let (p1, l1, d1) = make_signed_pkg(&prog, "1.0.0", gc_data_per_pkg, seed);
        gc_template
            .install_verified_layout(
                "main",
                1,
                &l1.manifest,
                &l1.entries,
                &p1,
                d1,
                pk,
                None,
                &[],
                false,
                true,
            )
            .unwrap();
        let (p2, l2, d2) = make_signed_pkg(&prog, "2.0.0", gc_data_per_pkg, seed);
        gc_template
            .install_verified_layout(
                "main",
                2,
                &l2.manifest,
                &l2.entries,
                &p2,
                d2,
                pk,
                None,
                &[],
                false,
                true,
            )
            .unwrap();
    }
    let gc_snapshot = gc_template.into_backend();
    {
        let mut b_check = gc_snapshot.clone();
        let mut o_check = StoreEngine::new(gc_snapshot.clone());
        assert_eq!(
            baseline::gc_orphans_baseline(&mut b_check).unwrap(),
            o_check.gc_orphans().unwrap()
        );
    }

    let gc_iters = if is_debug { 2 } else { 15 };
    let mut gc_base_samples = Vec::with_capacity(trials);
    let mut gc_opt_samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let mut b_be = gc_snapshot.clone();
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..gc_iters {
            acc += baseline::gc_orphans_baseline(black_box(&mut b_be))
                .unwrap()
                .remaining_blobs;
        }
        black_box(acc);
        gc_base_samples.push(t0.elapsed().as_nanos());

        let mut o_eng = StoreEngine::new(gc_snapshot.clone());
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..gc_iters {
            acc += o_eng.gc_orphans().unwrap().remaining_blobs;
        }
        black_box(acc);
        gc_opt_samples.push(t0.elapsed().as_nanos());
    }
    let gc_base_ns = median_ns(gc_base_samples);
    let gc_opt_ns = median_ns(gc_opt_samples);

    // ------------------------------------------------------------------------
    // Bench 6: StoreEngine::live_cas_refs (registry scanning, zero-alloc vs parse)
    // ------------------------------------------------------------------------
    let live_refs_baseline = |backend: &MemBackend| -> BTreeSet<Blake3Digest> {
        let mut live = BTreeSet::new();
        let mut paths = backend.list_prefix("registry/").unwrap_or_default();
        paths.sort();
        for p in paths {
            if let Some(rest) = p.strip_prefix("registry/") {
                if let Some(prog) = rest.strip_suffix("/meta.txt") {
                    if !prog.contains('/') {
                        if let Ok(b) = backend.read(&format!("registry/{prog}/meta.txt")) {
                            if let Ok(t) = core::str::from_utf8(&b) {
                                if let Ok(m) = InstalledMeta::parse(t) {
                                    live.extend(m.referenced_digests());
                                    if let Ok(pb) =
                                        backend.read(&format!("registry/{prog}/prev/meta.txt"))
                                    {
                                        if let Ok(pt) = core::str::from_utf8(&pb) {
                                            if let Ok(pm) = InstalledMeta::parse(pt) {
                                                live.extend(pm.referenced_digests());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        live
    };
    let live_eng = StoreEngine::new(gc_snapshot.clone());
    assert_eq!(live_refs_baseline(&gc_snapshot), live_eng.live_cas_refs());

    let lr_iters = if is_debug { 2 } else { 20 };
    let mut lr_base_samples = Vec::with_capacity(trials);
    let mut lr_opt_samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..lr_iters {
            acc += live_refs_baseline(black_box(&gc_snapshot)).len();
        }
        black_box(acc);
        lr_base_samples.push(t0.elapsed().as_nanos());

        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..lr_iters {
            acc += black_box(&live_eng).live_cas_refs().len();
        }
        black_box(acc);
        lr_opt_samples.push(t0.elapsed().as_nanos());
    }
    let lr_base_ns = median_ns(lr_base_samples);
    let lr_opt_ns = median_ns(lr_opt_samples);

    // ------------------------------------------------------------------------
    // Bench 7: InstalledMeta::to_text (baseline intermediate allocs vs zero-temp)
    // ------------------------------------------------------------------------
    let sample_meta = StoreEngine::new(gc_snapshot)
        .execution_metadata("app000")
        .unwrap();
    assert_eq!(
        baseline::meta_to_text_baseline(&sample_meta),
        sample_meta.to_text()
    );
    let meta_iters = if is_debug { 200 } else { 4_000 };
    let mut meta_base_samples = Vec::with_capacity(trials);
    let mut meta_opt_samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..meta_iters {
            acc += baseline::meta_to_text_baseline(black_box(&sample_meta)).len();
        }
        black_box(acc);
        meta_base_samples.push(t0.elapsed().as_nanos());

        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..meta_iters {
            acc += black_box(&sample_meta).to_text().len();
        }
        black_box(acc);
        meta_opt_samples.push(t0.elapsed().as_nanos());
    }
    let meta_base_ns = median_ns(meta_base_samples);
    let meta_opt_ns = median_ns(meta_opt_samples);

    println!(
        "\n=== sex-pkg registry_mirror & journal Benchmarks (mode={}, trials={}) ===",
        if is_debug { "debug" } else { "release" },
        trials
    );
    println!(
        "1. RegistryIndex::publish ({sync_pkgs}x{sync_vers}): baseline={:.3} ms  opt={:.3} ms  speedup={:.2}x",
        pub_base_ns as f64 / 1e6,
        pub_opt_ns as f64 / 1e6,
        speedup(pub_base_ns, pub_opt_ns)
    );
    println!(
        "2. RegistryIndex::resolve deep diamond (d={chain_depth}, k={vers_per_pkg}, x{dm_iters}): baseline={:.3} ms  opt={:.3} ms  speedup={:.2}x",
        dm_base_ns as f64 / 1e6,
        dm_opt_ns as f64 / 1e6,
        speedup(dm_base_ns, dm_opt_ns)
    );
    println!(
        "3. RegistryIndex::resolve large catalog ({bg_pkgs}+16 pkgs, x{cat_iters}): baseline={:.3} ms  opt={:.3} ms  speedup={:.2}x",
        cat_base_ns as f64 / 1e6,
        cat_opt_ns as f64 / 1e6,
        speedup(cat_base_ns, cat_opt_ns)
    );
    println!(
        "4. AirGapBundle sign+import_signed ({bundle_pkgs}x{} KiB, x{ag_iters}): baseline={:.3} ms  opt={:.3} ms  speedup={:.2}x",
        blob_size / 1024,
        ag_base_ns as f64 / 1e6,
        ag_opt_ns as f64 / 1e6,
        speedup(ag_base_ns, ag_opt_ns)
    );
    println!(
        "5. StoreEngine::gc_orphans ({gc_pkgs} pkgs x {gc_data_per_pkg} data, x{gc_iters}): baseline={:.3} ms  opt={:.3} ms  speedup={:.2}x",
        gc_base_ns as f64 / 1e6,
        gc_opt_ns as f64 / 1e6,
        speedup(gc_base_ns, gc_opt_ns)
    );
    println!(
        "6. StoreEngine::live_cas_refs ({gc_pkgs} pkgs x {gc_data_per_pkg} data, x{lr_iters}): baseline={:.3} ms  opt={:.3} ms  speedup={:.2}x",
        lr_base_ns as f64 / 1e6,
        lr_opt_ns as f64 / 1e6,
        speedup(lr_base_ns, lr_opt_ns)
    );
    println!(
        "7. InstalledMeta::to_text (x{meta_iters}): baseline={:.3} ms  opt={:.3} ms  speedup={:.2}x",
        meta_base_ns as f64 / 1e6,
        meta_opt_ns as f64 / 1e6,
        speedup(meta_base_ns, meta_opt_ns)
    );
}
