// SPDX-License-Identifier: GPL-3.0-only
//! Release-mode `black_box` micro-benchmarks for `servers/collar` hot paths.
//!
//! Run with:
//! `cargo test --offline --release -p collar --test perf_bench -- --nocapture`

use std::hint::black_box;
use std::time::Instant;

use collar::diary_codec::{decode_jsonl_batch, encode_jsonl_batch};
use collar::live_enforcer::hotswap_state::{
    export_collar_state, hydrate_collar_bytes, CollarLiveState, TaintMarkState,
};
use collar::{
    AgentActionKind, AiAgentGuard, AppProfile, AuditAction, AuditDecision, AuditRing,
    CollarEnforcer, CollarService, ConsentStatus, DeviceKind, FsAccess, FsOp, GrantGuard,
    MemoryDiary, NetRule, SessionBudget, TaintLevel, UndoOperation, AUDIT_RING_CAPACITY,
};
use sex_collar::{DiaryRecord, Effect, Right};

struct NullDiary;
impl collar::DiarySink for NullDiary {
    #[inline]
    fn append(&mut self, encoded_line: &str) -> Result<(), collar::DiaryWriteError> {
        black_box(encoded_line.as_bytes());
        Ok(())
    }
}

fn bench<F: FnMut()>(name: &str, iters: u64, mut f: F) {
    // Warmup
    for _ in 0..(iters / 10).max(1) {
        f();
    }
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed = start.elapsed();
    let ns_per_op = elapsed.as_nanos() as f64 / iters as f64;
    println!("BENCH {:46} {:10.1} ns/op  (iters={})", name, ns_per_op, iters);
}

#[test]
fn collar_hot_path_benchmarks() {
    // 1. CollarService::check_grant with 256 rules + 64 active grants
    {
        let mut rules = String::new();
        for i in 1..=256u64 {
            let right = Right::ALL[(i as usize) % Right::ALL.len()].as_str();
            let effect = if i % 16 == 0 { "deny" } else { "permit" };
            rules.push_str(&format!(
                "{effect} {right} target /apps/svc_{i} run {i} until 999999\n"
            ));
        }
        let mut svc = CollarService::new(NullDiary);
        svc.reload_rules(&rules).unwrap();
        svc.grant_guard_mut().set_rate_limit(0, 0);
        for i in 1..=64u64 {
            let right = Right::ALL[(i as usize) % Right::ALL.len()];
            let target = format!("/apps/svc_{i}");
            let _ = svc.request_grant(
                100 + (i as u32),
                "bench",
                right,
                &target,
                i,
                3600,
                100,
            );
        }
        let mut idx = 1u64;
        let targets: Vec<String> = (1..=64u64).map(|i| format!("/apps/svc_{i}")).collect();
        bench("service_check_grant_256r_64g", 200_000, || {
            let i = ((idx - 1) % 64) + 1;
            let right = Right::ALL[(i as usize) % Right::ALL.len()];
            let ok = svc.check_grant(
                black_box(100 + i as u32),
                black_box(right),
                black_box(&targets[(i - 1) as usize]),
                black_box(i),
                black_box(200),
            );
            black_box(ok);
            idx += 1;
        });

        // 2. CollarService::request_grant (mint/update + diary encode) with 256 rules
        let mut req_i = 1u64;
        bench("service_request_grant_256r_diary", 100_000, || {
            let i = ((req_i - 1) % 63) + 1;
            // Skip multiples of 16 (deny) half the time, test both permit & deny
            let right = Right::ALL[(i as usize) % Right::ALL.len()];
            let st = svc.request_grant(
                black_box(100 + i as u32),
                black_box("pd:123"),
                black_box(right),
                black_box(&targets[(i - 1) as usize]),
                black_box(i),
                black_box(600),
                black_box(250),
            );
            black_box(matches!(st, ConsentStatus::Granted(_)));
            req_i += 1;
        });

        // 3. CollarService::hot_reload_rules (256 rules, 64 active grants)
        bench("service_hot_reload_256r_64g", 2_000, || {
            let r = svc.hot_reload_rules(black_box(&rules), black_box(300)).unwrap();
            black_box(r);
        });
    }

    // 4 & 5 & 6. CollarEnforcer: 64 apps x 64 FS rules, 64 net rules, 256 leases
    {
        let mut enforcer = CollarEnforcer::new();
        for app in 1..=64u32 {
            let mut p = AppProfile::new(app, "bench-app");
            for r in 0..64u32 {
                let path = format!("/home/user/app_{app}/dir_{r}");
                let acc = if r % 8 == 7 {
                    FsAccess::Deny
                } else if r % 2 == 0 {
                    FsAccess::ReadWrite
                } else {
                    FsAccess::ReadOnly
                };
                p.add_fs_rule(&path, acc).unwrap();
                let dom = if r % 2 == 0 {
                    format!("svc{r}.app{app}.sexos.org")
                } else {
                    format!("*.sub{r}.app{app}.sexos.org")
                };
                p.add_net_rule(NetRule::exact_port(&dom, 443).unwrap());
            }
            p.allow_device(DeviceKind::Camera, 3600, false)
                .allow_device(DeviceKind::Microphone, 3600, false)
                .allow_device(DeviceKind::Clipboard, 60, true)
                .allow_device(DeviceKind::UsbRaw, 3600, false);
            enforcer.register_profile(p, 100);
        }

        let canon_paths: Vec<String> = (1..=64u32)
            .map(|a| format!("/home/user/app_{a}/dir_60/file.txt"))
            .collect();
        let dotdot_paths: Vec<String> = (1..=64u32)
            .map(|a| format!("/home/user/app_{a}/dir_10/../dir_63/secret.pem"))
            .collect();

        let mut step = 0u64;
        bench("enforcer_check_path_64a_64r_canon", 50_000, || {
            let a = (step % 64) as usize;
            let d = enforcer.check_path(
                black_box((a + 1) as u32),
                black_box(&canon_paths[a]),
                black_box(FsOp::Write),
                black_box(1_000 + step),
            );
            black_box(d);
            step += 1;
        });

        bench("enforcer_check_path_64a_64r_dotdot", 50_000, || {
            let a = (step % 64) as usize;
            let d = enforcer.check_path(
                black_box((a + 1) as u32),
                black_box(&dotdot_paths[a]),
                black_box(FsOp::Read),
                black_box(100_000 + step),
            );
            black_box(d);
            step += 1;
        });

        let domains: Vec<String> = (1..=64u32)
            .map(|a| format!("Edge.Sub61.App{a}.SexOS.org."))
            .collect();
        bench("enforcer_check_net_64a_64r_wildcard", 50_000, || {
            let a = (step % 64) as usize;
            let d = enforcer.check_network(
                black_box((a + 1) as u32),
                black_box(&domains[a]),
                black_box(443),
                black_box(200_000 + step),
            );
            black_box(d);
            step += 1;
        });

        let mut leases = Vec::new();
        for a in 1..=64u32 {
            for dev in [DeviceKind::Camera, DeviceKind::Microphone, DeviceKind::UsbRaw] {
                let l = enforcer.acquire_device_lease(a, dev, false, 3600, 1_000).unwrap();
                leases.push(l);
            }
        }
        bench("enforcer_use_device_lease_192l", 50_000, || {
            let l = leases[(step as usize) % leases.len()];
            let r = enforcer.use_device_lease(
                black_box(l.app_id),
                black_box(l.lease_id),
                black_box(l.device),
                black_box(2_000),
            );
            black_box(r.is_ok());
            step += 1;
        });
    }

    // 7. AuditRing::<256>::record + verify_chain
    {
        let mut ring = AuditRing::<AUDIT_RING_CAPACITY>::new();
        let mut seq_t = 1_000u64;
        bench("audit_ring_record_256", 100_000, || {
            let e = ring.record(
                black_box(seq_t),
                black_box(42),
                black_box(AuditAction::FsAccess),
                black_box(AuditDecision::Allow),
                black_box(b"fs:read:/home/user/meetings/notes.md:Allow"),
            );
            black_box(e.seq);
            seq_t += 1;
        });

        bench("audit_ring_verify_chain_256", 2_000, || {
            black_box(ring.verify_chain().is_ok());
        });
    }

    // 8. AiAgentGuard: 64 sessions, 128 historical overrides, evaluate_action + posture
    {
        let mut guard = AiAgentGuard::new();
        let budget = SessionBudget::new(u32::MAX, u32::MAX, u32::MAX, 60, u32::MAX);
        let mut sids = Vec::new();
        for pd in 10..74u32 {
            let sid = guard.start_session(pd, budget, 1_000);
            if pd % 2 == 0 {
                guard.record_taint(sid, TaintLevel::UntrustedExternal, "https://ext.example");
            }
            sids.push((pd, sid));
        }
        // Populate 128 consumed historical consent overrides + 128 undo entries
        for i in 0..128usize {
            let (_, sid) = sids[i % sids.len()];
            guard
                .grant_human_consent(
                    collar::SILK_SHELL_PD,
                    sid,
                    AgentActionKind::NetworkEgress,
                    "api.example.com",
                    300,
                    1_010,
                )
                .unwrap();
            let _ = guard.evaluate_action(sid, AgentActionKind::NetworkEgress, "api.example.com", 1_011);
            guard.undo_journal_mut().record(
                sid,
                1_012,
                AgentActionKind::WriteLocal,
                "/tmp/x",
                UndoOperation::RemoveCreated {
                    path: String::from("/tmp/x"),
                },
            );
        }

        let mut step = 0u64;
        bench("ai_guard_eval_64s_128hist_overrides", 100_000, || {
            let (_, sid) = sids[(step as usize) % sids.len()];
            let d = guard.evaluate_action(
                black_box(sid),
                black_box(AgentActionKind::ReadLocal),
                black_box("/home/user/doc.md"),
                black_box(1_050 + (step / 1000)),
            );
            black_box(d);
            step += 1;
        });

        bench("ai_guard_posture_64s_128hist", 50_000, || {
            black_box(guard.posture(black_box(1_050)));
        });
    }

    // 9. diary_codec encode_jsonl_batch + decode_jsonl_batch (256 records)
    {
        let records: Vec<DiaryRecord> = (0..256u64)
            .map(|i| DiaryRecord {
                at: 1_700_000_000 + i,
                effect: if i % 3 == 0 { Effect::Deny } else { Effect::Permit },
                right: Right::ALL[(i as usize) % Right::ALL.len()],
                target: format!("/apps/service_{i}/config\"v2\\item"),
                run: 100 + i,
                expires_at: 1_700_003_600 + i,
                actor: format!("pd:{}:silk-shell", 10 + (i % 64)),
            })
            .collect();
        let encoded = encode_jsonl_batch(&records);
        assert_eq!(decode_jsonl_batch(&encoded).unwrap(), records);

        bench("diary_codec_encode_batch_256", 2_000, || {
            let s = encode_jsonl_batch(black_box(&records));
            black_box(s.len());
        });

        bench("diary_codec_decode_batch_256", 2_000, || {
            let v = decode_jsonl_batch(black_box(&encoded)).unwrap();
            black_box(v.len());
        });
    }

    // 10. hotswap_state export + to_bytes + hydrate_collar_bytes (256 grants, 64 taints)
    {
        let mut live = CollarLiveState::new();
        for i in 1..=256u32 {
            live.grant_cap(10 + (i % 64), 1u64 << ((i % 16) + 1), 50_000 + (i as u64) * 10);
        }
        for s in 1..=64u64 {
            live.escalate_taint(
                s,
                10 + (s as u32 % 64),
                if s % 3 == 0 {
                    TaintMarkState::Tainted
                } else {
                    TaintMarkState::LocalWorkspace
                },
                1_000 + s,
            );
        }
        live.append_audit_event(100, 10, 1, 1, b"init");
        let wire = export_collar_state(&live, 10_000).to_bytes();

        bench("hotswap_export_wire_256g_64t", 1_000, || {
            let w = export_collar_state(black_box(&live), black_box(10_000)).to_bytes();
            black_box(w.len());
        });

        bench("hotswap_hydrate_bytes_256g_64t", 1_000, || {
            let r = hydrate_collar_bytes(black_box(&wire), black_box(10_500), &[]);
            black_box(r.restored_grants);
        });
    }

    // 11. GrantGuard::check + record_grant across 64 PDs
    {
        let mut gg = GrantGuard::new(16, 60);
        for pd in 1..=64u32 {
            for k in 0..8u64 {
                gg.record_grant(pd, 1_000 + k);
            }
        }
        let mut step = 0u64;
        bench("schedule_grant_guard_check_64pds", 200_000, || {
            let pd = ((step % 64) + 1) as u32;
            let r = gg.check(black_box(pd), black_box(1_010 + (step / 4096)));
            black_box(r.is_ok());
            step += 1;
        });
    }

    // Keep MemoryDiary referenced so unused warning never triggers
    let _ = MemoryDiary::new();
}
