// SPDX-License-Identifier: GPL-3.0-only
//! Host unit tests and formal invariant proofs for `pku_callgate_model.rs`.
//! Compiled under `#![forbid(unsafe_code)]` via `#[path]` inclusion in `pku_callgate_model.rs`.

use super::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

/// Builds a well-formed CET/PKU trampoline starting with `ENDBR64`, followed by ERIM-checked
/// `WRPKRU` sequences for each immediate in `imms`, using either short (`0x75`) or near
/// (`0x0F 0x85`) `jne -> ud2`, ending with `ret; ud2`.
fn build_trampoline(imms: &[u32], near_jne: bool) -> (Vec<u8>, Vec<usize>) {
    let mut buf = Vec::new();
    let mut wrpkru_offs = Vec::new();
    let mut patch_sites = Vec::new();
    buf.extend_from_slice(&ENDBR64);
    for &imm in imms {
        buf.push(0xB8); // mov eax, imm32
        buf.extend_from_slice(&imm.to_le_bytes());
        buf.extend_from_slice(&[0x31, 0xC9, 0x31, 0xD2]); // xor ecx, ecx; xor edx, edx
        wrpkru_offs.push(buf.len());
        buf.extend_from_slice(&WRPKRU);
        buf.push(0x3D); // cmp eax, imm32
        buf.extend_from_slice(&imm.to_le_bytes());
        if near_jne {
            buf.extend_from_slice(&[0x0F, 0x85]);
            patch_sites.push((buf.len(), true));
            buf.extend_from_slice(&0i32.to_le_bytes());
        } else {
            buf.push(0x75);
            patch_sites.push((buf.len(), false));
            buf.push(0);
        }
    }
    buf.push(0xC3); // ret
    let ud2_at = buf.len();
    buf.extend_from_slice(&[0x0F, 0x0B]); // ud2
    for (pos, is_near) in patch_sites {
        if is_near {
            let rel = (ud2_at as isize - (pos + 4) as isize) as i32;
            buf[pos..pos + 4].copy_from_slice(&rel.to_le_bytes());
        } else {
            let rel = (ud2_at as isize - (pos + 1) as isize) as i8;
            buf[pos] = rel as u8;
        }
    }
    (buf, wrpkru_offs)
}

fn gate_trampoline(caller: u8, callee: u8, fk: u8, near_jne: bool) -> (Vec<u8>, Vec<usize>) {
    let c = domain_pkru(caller, fk).unwrap();
    let e = domain_pkru(callee, fk).unwrap();
    let imms: Vec<u32> = if fk != 0 {
        let g = gate_pkru(fk).unwrap();
        vec![g, e, g, c]
    } else {
        vec![e, c]
    };
    build_trampoline(&imms, near_jne)
}

#[test]
fn domain_and_gate_pkru_always_protect_key0_and_reject_invalid_keys() {
    assert_eq!(domain_pkru(0, 0), None);
    assert_eq!(domain_pkru(16, 0), None);
    assert_eq!(gate_pkru(0), None);
    assert_eq!(gate_pkru(16), None);
    assert_eq!(CoreState::new(0, 0).err(), Some(GateError::BadDomain));
    assert_eq!(CoreState::new(16, 0).err(), Some(GateError::BadDomain));
    assert_eq!(CoreState::new(5, 5).err(), Some(GateError::BadDomain));

    for d in 1u8..=15 {
        let p = domain_pkru(d, 0).unwrap();
        assert!(wd0_protected(p), "WD0 must be 1 for domain {d}");
        assert_eq!(p & 0b11, 0b10, "Key 0 must be RO (AD0=0, WD0=1) for domain {d}");
        for k in 1u8..=15 {
            let bits = (p >> (2 * k)) & 0b11;
            assert_eq!(bits, if k == d { 0b00 } else { 0b11 }, "domain {d}, key {k}");
        }

        let g = gate_pkru(d).unwrap();
        assert!(wd0_protected(g), "WD0 must be 1 for gate_pkru({d})");
        assert_eq!(g & 0b11, 0b11, "Key 0 must be disabled in gate_pkru({d})");
        for k in 1u8..=15 {
            let bits = (g >> (2 * k)) & 0b11;
            assert_eq!(bits, if k == d { 0b00 } else { 0b11 });
        }

        for fk in 1u8..=15 {
            if fk == d {
                assert_eq!(domain_pkru(d, fk), None);
            } else {
                let pf = domain_pkru(d, fk).unwrap();
                assert!(wd0_protected(pf));
                assert_eq!(pf & 0b11, 0b10);
                assert_eq!((pf >> (2 * fk)) & 0b11, 0b10, "frame key must be RO");
                assert_eq!((pf >> (2 * d)) & 0b11, 0b00, "self domain must be RW");
            }
        }
    }
}

#[test]
fn exhaustive_all_domain_pairs_preserve_wd0_before_during_and_after() {
    let table = GateTable::new();
    for caller in 1u8..=15 {
        for callee in 1u8..=15 {
            if caller == callee {
                let (buf, offs) = build_trampoline(&[domain_pkru(caller, 0).unwrap()], false);
                let t = Trampoline(true, &buf, &offs);
                assert_eq!(table.mint(caller, callee, 0, &t), Err(GateError::BadDomain));
                continue;
            }
            let fk = (1u8..=15).find(|&k| k != caller && k != callee).unwrap();
            let near = (caller + callee) % 2 == 0;
            let (buf, offs) = gate_trampoline(caller, callee, fk, near);
            let t = Trampoline(true, &buf, &offs);
            let h = table.mint(caller, callee, fk, &t).unwrap();

            let mut core = CoreState::new(caller, fk).unwrap();
            let tr_in = core.enter(&table, h, &t, 0).unwrap();
            assert!(wd0_protected(tr_in.0) && wd0_protected(tr_in.1) && wd0_protected(tr_in.2));
            assert_eq!(tr_in.0, domain_pkru(caller, fk).unwrap());
            assert_eq!(tr_in.1, gate_pkru(fk).unwrap());
            assert_eq!(tr_in.2, domain_pkru(callee, fk).unwrap());
            assert_eq!(core.state(), (callee, domain_pkru(callee, fk).unwrap(), 1));

            let tr_out = core.exit(&t).unwrap();
            assert!(wd0_protected(tr_out.0) && wd0_protected(tr_out.1) && wd0_protected(tr_out.2));
            assert_eq!(tr_out.0, domain_pkru(callee, fk).unwrap());
            assert_eq!(tr_out.1, gate_pkru(fk).unwrap());
            assert_eq!(tr_out.2, domain_pkru(caller, fk).unwrap());
            assert_eq!(core.state(), (caller, domain_pkru(caller, fk).unwrap(), 0));

            table.revoke(h).unwrap();
        }
    }
}

#[test]
fn rejects_untrusted_pages_missing_endbr64_mid_stub_jumps_and_stray_key_bytes() {
    let table = GateTable::new();
    let (buf, offs) = gate_trampoline(1, 2, 5, true);
    let good = Trampoline(true, &buf, &offs);
    let h = table.mint(1, 2, 5, &good).unwrap();
    let mut core = CoreState::new(1, 5).unwrap();
    let initial = core.state();

    // 1. Non-kernel-minted / writable / non-key-0 page cannot mint or enter.
    let unminted = Trampoline(false, &buf, &offs);
    assert_eq!(table.mint(1, 2, 5, &unminted), Err(GateError::UntrustedPage));
    assert_eq!(core.enter(&table, h, &unminted, 0), Err(GateError::UntrustedPage));
    assert_eq!(core.state(), initial);

    // 2. Missing ENDBR64 at trampoline offset 0 rejected.
    let mut no_endbr = buf.clone();
    no_endbr[0..4].copy_from_slice(&[0x90, 0x90, 0x90, 0x90]);
    let bad_endbr = Trampoline(true, &no_endbr, &offs);
    assert_eq!(table.mint(1, 2, 5, &bad_endbr), Err(GateError::MissingEndbr64));
    assert_eq!(core.enter(&table, h, &bad_endbr, 0), Err(GateError::MissingEndbr64));
    assert_eq!(core.state(), initial);

    // 3. Mid-trampoline jump bypassing ENDBR64 (offset != 0) rejected.
    for bad_off in [1usize, 4, offs[0], offs[1]] {
        assert_eq!(core.enter(&table, h, &good, bad_off), Err(GateError::MissingEndbr64));
        assert_eq!(core.state(), initial);
    }

    // 4. Stray WRPKRU / XRSTOR / XRSTORS bytes anywhere in trampoline rejected with exact offset.
    for (label, insn) in [
        ("stray WRPKRU", [0x0F, 0x01, 0xEF]),
        ("XRSTOR mem", [0x0F, 0xAE, 0x28]),
        ("XRSTORS mem", [0x0F, 0xC7, 0x18]),
    ] {
        let mut stray = buf.clone();
        let at = stray.len();
        stray.extend_from_slice(&insn);
        let bad = Trampoline(true, &stray, &offs);
        assert_eq!(verify_trampoline(&bad, &[]), Err(GateError::StrayKeyBytes(at)), "{label}");
        assert_eq!(core.enter(&table, h, &bad, 0), Err(GateError::StrayKeyBytes(at)), "{label}");
    }

    // 5. LFENCE (0F AE E8, register form of /5) is NOT a refused key instruction.
    assert!(!is_refused_key_insn(0x0F, 0xAE, 0xE8));
    let mut with_lfence = buf.clone();
    with_lfence.extend_from_slice(&[0x0F, 0xAE, 0xE8]);
    assert!(verify_trampoline(&Trampoline(true, &with_lfence, &offs), &[gate_pkru(5).unwrap()]).is_ok());

    // 6. Unchecked WRPKRU (mismatched cmp immediate or broken jne target) rejected.
    let mut bad_cmp = buf.clone();
    bad_cmp[offs[0] + 4] ^= 0xFF;
    assert_eq!(core.enter(&table, h, &Trampoline(true, &bad_cmp, &offs), 0), Err(GateError::UntrustedPage));

    let mut bad_jne = buf.clone();
    bad_jne[offs[0] + 8] = 0x90;
    assert_eq!(core.enter(&table, h, &Trampoline(true, &bad_jne, &offs), 0), Err(GateError::UntrustedPage));

    // 7. Cross-domain trampoline substitution (valid 1->3 trampoline used for 1->2 gate) rejected.
    let (other_buf, other_offs) = gate_trampoline(1, 3, 5, true);
    let other_t = Trampoline(true, &other_buf, &other_offs);
    assert_eq!(core.enter(&table, h, &other_t, 0), Err(GateError::UntrustedPage));
    assert_eq!(core.state(), initial);
}

#[test]
fn key0_write_enable_rejected_in_trampoline_and_fault_return_fails_closed() {
    let table = GateTable::new();
    let c_pkru = domain_pkru(2, 5).unwrap();
    let e_pkru = domain_pkru(3, 5).unwrap();
    let g_pkru = gate_pkru(5).unwrap();

    // Trampoline embedding an immediate with WD0 = 0 (GodMode or cleared WD0 bit) is rejected.
    for bad_imm in [0x0000_0000u32, e_pkru & !WD0_BIT, g_pkru & !WD0_BIT] {
        let (buf, offs) = build_trampoline(&[g_pkru, bad_imm, g_pkru, c_pkru], false);
        let bad = Trampoline(true, &buf, &offs);
        assert_eq!(verify_trampoline(&bad, &[g_pkru]), Err(GateError::Key0Writable));
        assert_eq!(table.mint(2, 3, 5, &bad), Err(GateError::Key0Writable));
    }

    // Valid call into domain 3, then test fault/exception returns.
    let (buf, offs) = gate_trampoline(2, 3, 5, false);
    let t = Trampoline(true, &buf, &offs);
    let h = table.mint(2, 3, 5, &t).unwrap();
    let mut core = CoreState::new(2, 5).unwrap();
    core.enter(&table, h, &t, 0).unwrap();

    // Non-unwinding fault return keeps callee domain and WD0 == 1.
    let tr_keep = core.fault_return(false, None).unwrap();
    assert!(wd0_protected(tr_keep.0) && wd0_protected(tr_keep.1) && wd0_protected(tr_keep.2));
    assert_eq!(core.state(), (3, e_pkru, 1));

    // Unwinding fault return restores caller domain & PKRU with WD0 == 1.
    let tr_unwind = core.fault_return(true, None).unwrap();
    assert!(wd0_protected(tr_unwind.0) && wd0_protected(tr_unwind.1) && wd0_protected(tr_unwind.2));
    assert_eq!(core.state(), (2, c_pkru, 0));

    // Attempted fault return with WD0 == 0 (e.g. Ring-0 GodMode leak PKRU=0) FAILS CLOSED to DENY_ALL_PKRU!
    assert_eq!(core.fault_return(false, Some(0x0000_0000)), Err(GateError::Key0Writable));
    assert_eq!(core.state().1, DENY_ALL_PKRU);
    assert!(wd0_protected(core.state().1));

    // White-box corrupted pre-transition PKRU (WD0 = 0) fails closed on enter, exit, and fault_return.
    let mut poisoned = CoreState::new(2, 5).unwrap();
    poisoned.1 &= !WD0_BIT;
    assert_eq!(poisoned.enter(&table, h, &t, 0), Err(GateError::Key0Writable));
    assert_eq!(poisoned.state().1, DENY_ALL_PKRU);
    poisoned.1 &= !WD0_BIT;
    assert_eq!(poisoned.fault_return(false, None), Err(GateError::Key0Writable));
    assert_eq!(poisoned.state().1, DENY_ALL_PKRU);
}

#[test]
fn nesting_reentrancy_and_generation_monotonicity_invariants() {
    let table = GateTable::new();
    let fk = 15u8;
    // Build a chain 1 -> 2 -> 3 -> 4 and a cycle gate 4 -> 1.
    let mut gates = Vec::new();
    for (c, e) in [(1, 2), (2, 3), (3, 4), (4, 1)] {
        let (buf, offs) = gate_trampoline(c, e, fk, false);
        let h = table.mint(c, e, fk, &Trampoline(true, &buf, &offs)).unwrap();
        gates.push((h, buf, offs));
    }

    let mut core = CoreState::new(1, fk).unwrap();
    // Empty-stack exit denied.
    assert_eq!(core.exit(&Trampoline(true, &gates[0].1, &gates[0].2)), Err(GateError::StackViolation));
    // Wrong caller (domain 1 invoking 2->3 gate) denied.
    assert_eq!(core.enter(&table, gates[1].0, &Trampoline(true, &gates[1].1, &gates[1].2), 0), Err(GateError::StackViolation));

    // Enter 1 -> 2 -> 3 -> 4 cleanly.
    for i in 0..3 {
        let tr = core.enter(&table, gates[i].0, &Trampoline(true, &gates[i].1, &gates[i].2), 0).unwrap();
        assert!(wd0_protected(tr.0) && wd0_protected(tr.1) && wd0_protected(tr.2));
        assert_eq!(core.state().2, i + 1);
    }
    // Re-entrant cycle 4 -> 1 while 1 is active on stack is denied.
    assert_eq!(core.enter(&table, gates[3].0, &Trampoline(true, &gates[3].1, &gates[3].2), 0), Err(GateError::StackViolation));
    assert_eq!(core.state().0, 4);

    // Unwind 4 -> 3 -> 2 -> 1.
    for i in (0..3).rev() {
        let tr = core.exit(&Trampoline(true, &gates[i].1, &gates[i].2)).unwrap();
        assert!(wd0_protected(tr.0) && wd0_protected(tr.1) && wd0_protected(tr.2));
        assert_eq!(core.state().2, i);
    }
    assert_eq!(core.state(), (1, domain_pkru(1, fk).unwrap(), 0));

    // Revocation + slot reuse increments generation; stale handle NEVER aliases re-minted slot.
    let old_h = gates[0].0;
    table.revoke(old_h).unwrap();
    assert_eq!(table.revoke(old_h), Err(GateError::Revoked));
    assert_eq!(table.lookup(old_h), Err(GateError::Revoked));
    let new_h = table.mint(1, 2, fk, &Trampoline(true, &gates[0].1, &gates[0].2)).unwrap();
    assert_eq!(new_h.0, old_h.0, "reused freed slot");
    assert_eq!(new_h.1, old_h.1 + 1, "strictly monotonic generation");
    assert_eq!(table.lookup(old_h), Err(GateError::Revoked));
    assert_eq!(core.enter(&table, old_h, &Trampoline(true, &gates[0].1, &gates[0].2), 0), Err(GateError::Revoked));
    assert!(table.lookup(new_h).is_ok());

    // Generation exhaustion at u32::MAX is terminal and never wraps.
    let t_exhaust = GateTable::new();
    for slot in &t_exhaust.0 {
        slot.store(u32::MAX as u64, Ordering::Relaxed);
    }
    assert_eq!(t_exhaust.mint(1, 2, fk, &Trampoline(true, &gates[0].1, &gates[0].2)), Err(GateError::Exhausted));
}

#[test]
fn multicore_o1_revocation_fails_closed_immediately_across_all_cores() {
    let table = Arc::new(GateTable::new());
    let (buf, offs) = gate_trampoline(1, 2, 5, true);
    let handle = table.mint(1, 2, 5, &Trampoline(true, &buf, &offs)).unwrap();
    let buf = Arc::new(buf);
    let offs = Arc::new(offs);

    let revoked_published = Arc::new(AtomicBool::new(false));
    let post_revoke_accepts = Arc::new(AtomicUsize::new(0));
    let pre_revoke_calls = Arc::new(AtomicUsize::new(0));
    let post_revoke_denies = Arc::new(AtomicUsize::new(0));

    let mut threads = Vec::new();
    for _core_id in 0..8 {
        let tbl = Arc::clone(&table);
        let b = Arc::clone(&buf);
        let o = Arc::clone(&offs);
        let rev = Arc::clone(&revoked_published);
        let bad = Arc::clone(&post_revoke_accepts);
        let pre = Arc::clone(&pre_revoke_calls);
        let den = Arc::clone(&post_revoke_denies);
        threads.push(thread::spawn(move || {
            let t = Trampoline(true, &b, &o);
            let mut core = CoreState::new(1, 5).unwrap();
            for _ in 0..5_000 {
                let already_revoked = rev.load(Ordering::Acquire);
                match core.enter(&tbl, handle, &t, 0) {
                    Ok(tr_in) => {
                        if already_revoked {
                            bad.fetch_add(1, Ordering::Relaxed);
                        } else {
                            pre.fetch_add(1, Ordering::Relaxed);
                        }
                        assert!(wd0_protected(tr_in.0) && wd0_protected(tr_in.1) && wd0_protected(tr_in.2));
                        // Even if revoked while in-flight, exit safely restores caller & WD0 == 1.
                        let tr_out = core.exit(&t).unwrap();
                        assert!(wd0_protected(tr_out.0) && wd0_protected(tr_out.1) && wd0_protected(tr_out.2));
                        assert_eq!(core.state(), (1, domain_pkru(1, 5).unwrap(), 0));
                    }
                    Err(GateError::Revoked) => {
                        den.fetch_add(1, Ordering::Relaxed);
                        assert_eq!(core.state(), (1, domain_pkru(1, 5).unwrap(), 0));
                    }
                    Err(other) => panic!("unexpected error under concurrent revoke: {other:?}"),
                }
            }
        }));
    }

    // Let workers execute live calls briefly, then execute O(1) revoke and publish barrier.
    while pre_revoke_calls.load(Ordering::Relaxed) < 16 {
        thread::yield_now();
    }
    table.revoke(handle).unwrap();
    revoked_published.store(true, Ordering::Release);

    for th in threads {
        th.join().unwrap();
    }
    assert_eq!(post_revoke_accepts.load(Ordering::Relaxed), 0, "NO core may enter after O(1) revoke");
    assert!(post_revoke_denies.load(Ordering::Relaxed) > 0, "cores must observe fail-closed Revoked");
}
