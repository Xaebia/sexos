// SPDX-License-Identifier: GPL-3.0-only
//! PDX dispatcher and caller authorization policy for Sexshop (`0x31C..=0x31E`).

use crate::transactions::SexshopService;
use crate::{OP_SEXSHOP_GRAFT, OP_SEXSHOP_PRUNE, OP_SEXSHOP_QUERY};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use sex_pkg::catalogue::TrustPolicy;
use sex_pkg::journal::StoreBackend;

/// Caller privilege tier derived strictly from the kernel-stamped `caller_pd`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallerPrivilege {
    /// Ordinary program without `+pkg` authority: mutation ops are always denied.
    Unprivileged,
    /// Read-only auditor: allowed `OP_SEXSHOP_QUERY` only.
    ReadOnlyAudit,
    /// Program explicitly launched by the person with `run +pkg`.
    PkgGranted,
    /// The system's own Patchwork / Sexshop frontend.
    SystemSexshop,
    /// Spindle (the person's terminal).
    Spindle,
}

/// Maps a kernel-stamped `caller_pd` to its privilege tier. Unknown callers are
/// always [`CallerPrivilege::Unprivileged`].
pub fn caller_for_pd(caller_pd: u32, spindle_pd: u32, sexshop_pd: u32) -> CallerPrivilege {
    if caller_pd != 0 && caller_pd == spindle_pd {
        CallerPrivilege::Spindle
    } else if caller_pd != 0 && caller_pd == sexshop_pd {
        CallerPrivilege::SystemSexshop
    } else {
        CallerPrivilege::Unprivileged
    }
}

/// Pure authorization policy checked before EVERY Sexshop PDX opcode.
pub fn authorize_op(op: u64, caller: CallerPrivilege) -> Result<(), &'static str> {
    match op {
        OP_SEXSHOP_GRAFT | OP_SEXSHOP_PRUNE => match caller {
            CallerPrivilege::Spindle
            | CallerPrivilege::SystemSexshop
            | CallerPrivilege::PkgGranted => Ok(()),
            CallerPrivilege::Unprivileged | CallerPrivilege::ReadOnlyAudit => {
                Err("denied: caller lacks +pkg privilege for sexshop mutation")
            }
        },
        OP_SEXSHOP_QUERY => match caller {
            CallerPrivilege::Spindle
            | CallerPrivilege::SystemSexshop
            | CallerPrivilege::PkgGranted
            | CallerPrivilege::ReadOnlyAudit => Ok(()),
            CallerPrivilege::Unprivileged => Err("denied: caller may not query sexshop store"),
        },
        _ => Err("invalid sexshop opcode"),
    }
}

/// Typed request payloads handled by [`dispatch`].
pub enum SexshopRequest<'a> {
    /// `OP_SEXSHOP_GRAFT` (`0x31C`).
    Graft {
        catalogue_bytes: &'a [u8],
        catalogue_sig: &'a [u8],
        policy: TrustPolicy,
        package_name: &'a str,
        pkg_bytes: &'a [u8],
        icon_bytes: Option<&'a [u8]>,
        keep_previous: bool,
    },
    /// `OP_SEXSHOP_PRUNE` (`0x31D`).
    Prune { name_or_program: &'a str },
    /// `OP_SEXSHOP_QUERY` (`0x31E`).
    QueryMetadata { program: &'a str },
    /// `OP_SEXSHOP_QUERY` (`0x31E`).
    QueryStats,
    /// `OP_SEXSHOP_QUERY` (`0x31E`).
    QueryInstalled,
}

impl SexshopRequest<'_> {
    pub fn opcode(&self) -> u64 {
        match self {
            Self::Graft { .. } => OP_SEXSHOP_GRAFT,
            Self::Prune { .. } => OP_SEXSHOP_PRUNE,
            Self::QueryMetadata { .. } | Self::QueryStats | Self::QueryInstalled => OP_SEXSHOP_QUERY,
        }
    }
}

/// Reply returned by [`dispatch`] (`status == 0` means success, negative means error).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SexshopReply {
    pub status: i64,
    pub tx_id: u64,
    pub bytes_freed: u64,
    pub cas_blobs: usize,
    pub cas_bytes: u64,
    pub orphan_bytes: u64,
    pub lines: Vec<String>,
}

impl SexshopReply {
    fn ok(tx_id: u64, bytes_freed: u64, stats: crate::transactions::ServiceStats, lines: Vec<String>) -> Self {
        Self {
            status: 0,
            tx_id,
            bytes_freed,
            cas_blobs: stats.cas_blobs,
            cas_bytes: stats.cas_bytes,
            orphan_bytes: stats.orphan_bytes,
            lines,
        }
    }

    fn err(status: i64, stats: crate::transactions::ServiceStats, msg: String) -> Self {
        Self {
            status,
            tx_id: 0,
            bytes_freed: 0,
            cas_blobs: stats.cas_blobs,
            cas_bytes: stats.cas_bytes,
            orphan_bytes: stats.orphan_bytes,
            lines: alloc::vec![msg],
        }
    }
}

/// Dispatches a Sexshop request after strictly validating opcode and caller privilege.
pub fn dispatch<B: StoreBackend>(
    service: &mut SexshopService<B>,
    caller: CallerPrivilege,
    req: SexshopRequest<'_>,
) -> SexshopReply {
    service.record_op();
    let op = req.opcode();
    if let Err(reason) = authorize_op(op, caller) {
        service.record_denied();
        return SexshopReply::err(-13, service.stats(), reason.to_string());
    }
    match req {
        SexshopRequest::Graft {
            catalogue_bytes,
            catalogue_sig,
            policy,
            package_name,
            pkg_bytes,
            icon_bytes,
            keep_previous,
        } => {
            // Never allow downgrade through the PDX graft RPC.
            match service.graft_from_catalogue(
                catalogue_bytes,
                catalogue_sig,
                policy,
                package_name,
                pkg_bytes,
                icon_bytes,
                false,
                keep_previous,
            ) {
                Ok(receipt) => SexshopReply::ok(
                    receipt.tx_id,
                    receipt.gc.freed_bytes,
                    service.stats(),
                    alloc::vec![format!(
                        "{} {} {} (dedup_reused={} new_blobs={} freed={})",
                        receipt.kind.as_str(),
                        receipt.name,
                        receipt.version,
                        receipt.dedup_blobs_reused,
                        receipt.new_blobs_written,
                        receipt.gc.freed_bytes
                    )],
                ),
                Err(e) => SexshopReply::err(-1, service.stats(), e.to_string()),
            }
        }
        SexshopRequest::Prune { name_or_program } => match service.prune(name_or_program) {
            Ok(receipt) => SexshopReply::ok(
                receipt.tx_id,
                receipt.gc.freed_bytes,
                service.stats(),
                alloc::vec![format!(
                    "pruned {} {} (removed_blobs={} freed={} remaining_bytes={})",
                    receipt.name,
                    receipt.version,
                    receipt.gc.removed_blobs,
                    receipt.gc.freed_bytes,
                    receipt.gc.remaining_bytes
                )],
            ),
            Err(e) => SexshopReply::err(-2, service.stats(), e.to_string()),
        },
        SexshopRequest::QueryMetadata { program } => match service.execution_metadata(program) {
            Some(meta) => SexshopReply::ok(
                0,
                0,
                service.stats(),
                alloc::vec![meta.to_text()],
            ),
            None => SexshopReply::err(-2, service.stats(), format!("not installed: {program}")),
        },
        SexshopRequest::QueryInstalled => {
            let lines = service
                .list_installed()
                .into_iter()
                .map(|m| format!("{} {} {} repo={} grants={}", m.program, m.name, m.version, m.repo, m.grant_words()))
                .collect();
            SexshopReply::ok(0, 0, service.stats(), lines)
        }
        SexshopRequest::QueryStats => {
            let st = service.stats();
            SexshopReply::ok(
                0,
                0,
                st,
                alloc::vec![format!(
                    "ops={} denied={} grafts={} prunes={} rollbacks={} cas_blobs={} cas_bytes={} orphan_bytes={}",
                    st.ops_total,
                    st.denied_ops,
                    st.grafts_committed,
                    st.prunes_committed,
                    st.rollbacks_executed,
                    st.cas_blobs,
                    st.cas_bytes,
                    st.orphan_bytes
                )],
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::WorkspaceBuildCache;
    use crate::storage::MemoryStore;
    use alloc::vec;
    use sex_pkg::build_cache::BuildInputs;
    use sex_pkg::catalogue::{
        sign_catalogue_ed25519, sign_catalogue_hybrid, CatalogueEntry, CatalogueManifest,
    };
    use sex_pkg::{build, public_key, Manifest, GRANT_NETWORK};

    fn make_pkg(name: &str, ver: &str, bin: &[u8], shared: &[u8], seed: [u8; 32]) -> Vec<u8> {
        let mut m = Manifest::new(name, ver);
        m.summary = format!("{name} {ver}");
        m.license = "GPL-3.0-only".into();
        m.grants = GRANT_NETWORK;
        build(&m, &[(&format!("bin/{name}"), bin), ("data/common.bin", shared)], seed).unwrap()
    }

    #[test]
    fn caller_policy_enforces_least_privilege() {
        assert_eq!(caller_for_pd(4, 4, 7), CallerPrivilege::Spindle);
        assert_eq!(caller_for_pd(7, 4, 7), CallerPrivilege::SystemSexshop);
        assert_eq!(caller_for_pd(9, 4, 7), CallerPrivilege::Unprivileged);
        assert_eq!(caller_for_pd(0, 0, 0), CallerPrivilege::Unprivileged);

        for op in [OP_SEXSHOP_GRAFT, OP_SEXSHOP_PRUNE] {
            assert!(authorize_op(op, CallerPrivilege::Spindle).is_ok());
            assert!(authorize_op(op, CallerPrivilege::SystemSexshop).is_ok());
            assert!(authorize_op(op, CallerPrivilege::PkgGranted).is_ok());
            assert!(authorize_op(op, CallerPrivilege::ReadOnlyAudit).is_err());
            assert!(authorize_op(op, CallerPrivilege::Unprivileged).is_err());
        }
        assert!(authorize_op(OP_SEXSHOP_QUERY, CallerPrivilege::ReadOnlyAudit).is_ok());
        assert!(authorize_op(OP_SEXSHOP_QUERY, CallerPrivilege::Unprivileged).is_err());
        assert!(authorize_op(0x999, CallerPrivilege::Spindle).is_err());
    }

    #[test]
    fn pdx_dispatch_pq_graft_upgrade_rollback_and_prune_zero_orphans() {
        let ed_seed = [0x51; 32];
        let mldsa_seed = [0x62; 32];
        let ed_pk = public_key(ed_seed);
        let hybrid_vk = sex_crypt::hybrid::HybridSignKey::from_seeds(ed_seed, mldsa_seed)
            .verifying_key()
            .to_bytes();

        let shared = b"shared-shader-lut";
        let v1_pkg = make_pkg("demo", "1.0", b"\x7fELFdemo-v1", shared, ed_seed);
        let v2_pkg = make_pkg("demo", "2.0", b"\x7fELFdemo-v2-longer", shared, ed_seed);
        let sib_pkg = make_pkg("ally", "1.0", b"\x7fELFally-v1", shared, ed_seed);

        let e_v1 = CatalogueEntry::from_package("demo-1.0.sexpkg", &v1_pkg, &[ed_pk]).unwrap();
        let e_sib = CatalogueEntry::from_package("ally-1.0.sexpkg", &sib_pkg, &[ed_pk]).unwrap();
        let cat1 = CatalogueManifest::new("thirdparty", 1, ed_pk, vec![e_v1, e_sib]);
        let cat1_txt = cat1.to_canonical_text();
        let cat1_sig = sign_catalogue_hybrid(cat1_txt.as_bytes(), ed_seed, mldsa_seed).unwrap();

        let mut svc = SexshopService::new(MemoryStore::new());
        svc.engine_mut().trust_hybrid_key(&hybrid_vk).unwrap();

        // A caller cannot downgrade the suite: an Ed25519-only signature by the trusted
        // publisher is refused even when the caller's policy says `require_pq: false`.
        let ed_only_sig = sign_catalogue_ed25519(cat1_txt.as_bytes(), ed_seed);
        let classical_policy = dispatch(
            &mut svc,
            CallerPrivilege::SystemSexshop,
            SexshopRequest::Graft {
                catalogue_bytes: cat1_txt.as_bytes(),
                catalogue_sig: ed_only_sig.as_bytes(),
                policy: TrustPolicy::ed25519(ed_pk, 0),
                package_name: "demo",
                pkg_bytes: &v1_pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(classical_policy.status, -1);
        assert_eq!(svc.stats().cas_blobs, 0);

        // A caller cannot pair the trusted Ed25519 key with an ML-DSA-87 key of its own.
        let rogue_mldsa = [0x77; 32];
        let rogue_hybrid_vk = sex_crypt::hybrid::HybridSignKey::from_seeds(ed_seed, rogue_mldsa)
            .verifying_key()
            .to_bytes();
        let rogue_hybrid_sig = sign_catalogue_hybrid(cat1_txt.as_bytes(), ed_seed, rogue_mldsa).unwrap();
        let rogue_pq = dispatch(
            &mut svc,
            CallerPrivilege::SystemSexshop,
            SexshopRequest::Graft {
                catalogue_bytes: cat1_txt.as_bytes(),
                catalogue_sig: rogue_hybrid_sig.as_bytes(),
                policy: TrustPolicy::hybrid(ed_pk, rogue_hybrid_vk, 1),
                package_name: "demo",
                pkg_bytes: &v1_pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(rogue_pq.status, -1);
        assert_eq!(svc.stats().cas_blobs, 0);

        // Unprivileged caller refused before any write.
        let denied = dispatch(
            &mut svc,
            CallerPrivilege::Unprivileged,
            SexshopRequest::Graft {
                catalogue_bytes: cat1_txt.as_bytes(),
                catalogue_sig: cat1_sig.as_bytes(),
                policy: TrustPolicy::hybrid(ed_pk, hybrid_vk.clone(), 1).with_repo("thirdparty"),
                package_name: "demo",
                pkg_bytes: &v1_pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(denied.status, -13);
        assert_eq!(svc.stats().cas_blobs, 0);

        // Classical Ed25519 signature rejected under PQ hybrid policy.
        let ed_only = sign_catalogue_ed25519(cat1_txt.as_bytes(), ed_seed);
        let downgrade = dispatch(
            &mut svc,
            CallerPrivilege::SystemSexshop,
            SexshopRequest::Graft {
                catalogue_bytes: cat1_txt.as_bytes(),
                catalogue_sig: ed_only.as_bytes(),
                policy: TrustPolicy::hybrid(ed_pk, hybrid_vk.clone(), 1).with_repo("thirdparty"),
                package_name: "demo",
                pkg_bytes: &v1_pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(downgrade.status, -1);
        assert_eq!(svc.stats().cas_blobs, 0);

        // Caller trying to smuggle an untrusted key via policy.trusted_ed25519 is ignored/refused.
        let rogue_seed = [0x99; 32];
        let rogue_pk = public_key(rogue_seed);
        let rogue_pkg = make_pkg("rogue", "1.0", b"\x7fELFrogue", shared, rogue_seed);
        let rogue_entry = CatalogueEntry::from_package("rogue-1.0.sexpkg", &rogue_pkg, &[rogue_pk]).unwrap();
        let rogue_cat = CatalogueManifest::new("rogue", 1, rogue_pk, vec![rogue_entry]);
        let rogue_txt = rogue_cat.to_canonical_text();
        let rogue_sig = sign_catalogue_hybrid(rogue_txt.as_bytes(), rogue_seed, [0x98; 32]).unwrap();
        let rogue_vk = sex_crypt::hybrid::HybridSignKey::from_seeds(rogue_seed, [0x98; 32])
            .verifying_key()
            .to_bytes();
        let smuggled = dispatch(
            &mut svc,
            CallerPrivilege::SystemSexshop,
            SexshopRequest::Graft {
                catalogue_bytes: rogue_txt.as_bytes(),
                catalogue_sig: rogue_sig.as_bytes(),
                policy: TrustPolicy::hybrid(rogue_pk, rogue_vk, 1),
                package_name: "rogue",
                pkg_bytes: &rogue_pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(smuggled.status, -1);
        assert!(smuggled.lines[0].contains("does not trust"), "unexpected: {:?}", smuggled.lines);

        // Missing package in a trusted catalogue returns explicit "not found" error.
        let missing = dispatch(
            &mut svc,
            CallerPrivilege::SystemSexshop,
            SexshopRequest::Graft {
                catalogue_bytes: cat1_txt.as_bytes(),
                catalogue_sig: cat1_sig.as_bytes(),
                policy: TrustPolicy::hybrid(ed_pk, hybrid_vk.clone(), 1).with_repo("thirdparty"),
                package_name: "absent",
                pkg_bytes: &v1_pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(missing.status, -1);
        assert!(missing.lines[0].contains("not found"), "unexpected: {:?}", missing.lines);

        // Graft demo v1 and ally v1 with PQ hybrid verification.
        assert_eq!(
            dispatch(
                &mut svc,
                CallerPrivilege::SystemSexshop,
                SexshopRequest::Graft {
                    catalogue_bytes: cat1_txt.as_bytes(),
                    catalogue_sig: cat1_sig.as_bytes(),
                    policy: TrustPolicy::hybrid(ed_pk, hybrid_vk.clone(), 1).with_repo("thirdparty"),
                    package_name: "demo",
                    pkg_bytes: &v1_pkg,
                    icon_bytes: None,
                    keep_previous: true,
                },
            )
            .status,
            0
        );
        assert_eq!(
            dispatch(
                &mut svc,
                CallerPrivilege::Spindle,
                SexshopRequest::Graft {
                    catalogue_bytes: cat1_txt.as_bytes(),
                    catalogue_sig: cat1_sig.as_bytes(),
                    policy: TrustPolicy::hybrid(ed_pk, hybrid_vk.clone(), 1).with_repo("thirdparty"),
                    package_name: "ally",
                    pkg_bytes: &sib_pkg,
                    icon_bytes: None,
                    keep_previous: true,
                },
            )
            .status,
            0
        );

        // Upgrade demo v1 -> v2 (epoch 2). First test failed extract rollback!
        let e_v2 = CatalogueEntry::from_package("demo-2.0.sexpkg", &v2_pkg, &[ed_pk]).unwrap();
        let cat2 = CatalogueManifest::new("thirdparty", 2, ed_pk, vec![e_v2]);
        let cat2_txt = cat2.to_canonical_text();
        let cat2_sig = sign_catalogue_hybrid(cat2_txt.as_bytes(), ed_seed, mldsa_seed).unwrap();

        svc.engine_mut().backend_mut().inject_write_failure("bin/demo");
        let failed = dispatch(
            &mut svc,
            CallerPrivilege::SystemSexshop,
            SexshopRequest::Graft {
                catalogue_bytes: cat2_txt.as_bytes(),
                catalogue_sig: cat2_sig.as_bytes(),
                policy: TrustPolicy::hybrid(ed_pk, hybrid_vk.clone(), 1).with_repo("thirdparty"),
                package_name: "demo",
                pkg_bytes: &v2_pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(failed.status, -1);
        assert!(failed.lines[0].contains("rolled_back=false"), "persistent write failure preserves WAL: {:?}", failed.lines);
        svc.engine_mut().backend_mut().clear_write_failure();
        let recovered = svc.recover_pending().unwrap();
        assert_eq!(recovered.recovered, 1);
        assert!(svc.stats().rollbacks_executed >= 1);
        assert_eq!(
            svc.execution_metadata("demo").unwrap().version.to_string(),
            "1.0"
        );
        assert_eq!(svc.stats().orphan_bytes, 0);

        // Now upgrade succeeds cleanly.
        assert_eq!(
            dispatch(
                &mut svc,
                CallerPrivilege::SystemSexshop,
                SexshopRequest::Graft {
                    catalogue_bytes: cat2_txt.as_bytes(),
                    catalogue_sig: cat2_sig.as_bytes(),
                    policy: TrustPolicy::hybrid(ed_pk, hybrid_vk.clone(), 1).with_repo("thirdparty"),
                    package_name: "demo",
                    pkg_bytes: &v2_pkg,
                    icon_bytes: None,
                    keep_previous: true,
                },
            )
            .status,
            0
        );
        let q = dispatch(
            &mut svc,
            CallerPrivilege::ReadOnlyAudit,
            SexshopRequest::QueryMetadata { program: "demo" },
        );
        assert_eq!(q.status, 0);
        assert!(q.lines[0].contains("version=2.0"));

        // Replaying epoch 1 catalogue is refused (persisted epoch floor is 2).
        let stale = dispatch(
            &mut svc,
            CallerPrivilege::SystemSexshop,
            SexshopRequest::Graft {
                catalogue_bytes: cat1_txt.as_bytes(),
                catalogue_sig: cat1_sig.as_bytes(),
                policy: TrustPolicy::hybrid(ed_pk, hybrid_vk, 1).with_repo("thirdparty"),
                package_name: "demo",
                pkg_bytes: &v1_pkg,
                icon_bytes: None,
                keep_previous: true,
            },
        );
        assert_eq!(stale.status, -1);

        // Prune demo: zero orphan bytes, ally untouched.
        let p = dispatch(
            &mut svc,
            CallerPrivilege::PkgGranted,
            SexshopRequest::Prune { name_or_program: "demo" },
        );
        assert_eq!(p.status, 0);
        assert_eq!(p.orphan_bytes, 0);
        assert!(p.bytes_freed > 0);
        assert!(svc.execution_metadata("ally").is_some());

        // Prune ally: zero blobs, zero bytes!
        let p2 = dispatch(
            &mut svc,
            CallerPrivilege::Spindle,
            SexshopRequest::Prune { name_or_program: "ally" },
        );
        assert_eq!(p2.status, 0);
        assert_eq!((p2.cas_blobs, p2.cas_bytes, p2.orphan_bytes), (0, 0, 0));

        // WorkspaceBuildCache smoke check.
        let mut cache = WorkspaceBuildCache::new(1024);
        let fp = WorkspaceBuildCache::fingerprint(&BuildInputs {
            compiler_version: "rustc-1.99".into(),
            target_triple: "x86_64-sex-app".into(),
            flags: vec!["-O".into()],
            source_hashes: vec![("src/main.rs".into(), [7; 32])],
            dep_fingerprints: vec![],
        });
        cache.store(fp, b"artifact".to_vec(), "demo").unwrap();
        assert_eq!(
            cache.fetch(&fp).unwrap().map(|a| a.payload.as_slice()),
            Some(b"artifact".as_slice())
        );
        assert_eq!(cache.stats().hits, 1);
    }
}
