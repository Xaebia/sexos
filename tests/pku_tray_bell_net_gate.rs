// SPDX-License-Identifier: GPL-3.0-only
//! Standalone host verification suite for the Bell & Net production `SYS_GATE`
//! (syscall 111) Ring-3 Service Fabric routes:
//!   - `silk-shell` (PD 3) & `silkbar` (PD 6) -> `sexbell` (PD 10) on `SLOT_BELL = 12`,
//!     `EXPORT_BELL_STATE = 3` (`sound_mixer::STATE` & `BELL_GENERATION`).
//!   - `silk-shell` (PD 3) -> `sexnet` (PD 13) on `SLOT_NET = 18`,
//!     `EXPORT_NET_WIFI_STATE = 4` (`wifi_status::STATE`).
//!
//! Runs with zero Cargo overhead:
//!   rustc --edition=2021 --test -D warnings tests/pku_tray_bell_net_gate.rs -o /tmp/pku_tray_bell_net_gate && /tmp/pku_tray_bell_net_gate

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[path = "../servers/sexbell/src/gate_state.rs"]
mod bell_callee;

#[path = "../servers/sexnet/src/gate_state.rs"]
mod net_callee;

#[path = "../servers/silkbar/src/bell_gate.rs"]
mod bar_caller;

#[path = "../servers/silk-shell/src/shell/bell_net_gate.rs"]
mod shell_caller;

/// Serializes all tests so `CountingAlloc` and static callee snapshot cells never race.
static TEST_LOCK: Mutex<()> = Mutex::new(());

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

extern "C" fn stub_denied(_a: u64, _b: u64, _c: u64, _d: u64) -> u64 {
    shell_caller::GATE_DENIED
}

extern "C" fn stub_peer_died(_a: u64, _b: u64, _c: u64, _d: u64) -> u64 {
    shell_caller::GATE_PEER_DIED
}

extern "C" fn stub_in_gate(_a: u64, _b: u64, _c: u64, _d: u64) -> u64 {
    shell_caller::GATE_IN_GATE
}

extern "C" fn stub_unavailable(_a: u64, _b: u64, _c: u64, _d: u64) -> u64 {
    shell_caller::GATE_UNAVAILABLE
}

extern "C" fn stub_bad_tag(_a: u64, _b: u64, _c: u64, _d: u64) -> u64 {
    0xDEAD_BEEF_0000_0001
}

#[test]
fn protocol_constants_exports_and_sentinels_match_sex_pdx() {
    let _g = TEST_LOCK.lock().unwrap();

    // Zero export collisions across Ping (1), BlockMeta (2), BellState (3), NetWifiState (4).
    assert_eq!(bell_callee::EXPORT_BELL_STATE, 3);
    assert_eq!(bar_caller::EXPORT_BELL_STATE, 3);
    assert_eq!(shell_caller::EXPORT_BELL_STATE, 3);
    assert_eq!(net_callee::EXPORT_NET_WIFI_STATE, 4);
    assert_eq!(shell_caller::EXPORT_NET_WIFI_STATE, 4);
    assert_ne!(bell_callee::EXPORT_BELL_STATE, 1);
    assert_ne!(bell_callee::EXPORT_BELL_STATE, 2);
    assert_ne!(net_callee::EXPORT_NET_WIFI_STATE, 1);
    assert_ne!(net_callee::EXPORT_NET_WIFI_STATE, 2);
    assert_ne!(bell_callee::EXPORT_BELL_STATE, net_callee::EXPORT_NET_WIFI_STATE);

    // Query selectors match across callee and callers.
    assert_eq!(bell_callee::QUERY_MIXER_STATE, shell_caller::QUERY_MIXER_STATE);
    assert_eq!(bell_callee::QUERY_BELL_GENERATION, bar_caller::QUERY_BELL_GENERATION);
    assert_eq!(net_callee::QUERY_WIFI_STATE, shell_caller::QUERY_WIFI_STATE);

    // Tags and error sentinels match.
    assert_eq!(bell_callee::MIXER_TAG, shell_caller::MIXER_TAG);
    assert_eq!(bell_callee::MIXER_REFUSED, shell_caller::MIXER_REFUSED);
    assert_eq!(net_callee::WIFI_TAG, shell_caller::WIFI_TAG);
    assert_eq!(bell_callee::GATE_UNAVAILABLE, net_callee::GATE_UNAVAILABLE);
    assert_eq!(bell_callee::GATE_UNAVAILABLE, bar_caller::GATE_UNAVAILABLE);
    assert_eq!(bell_callee::GATE_UNAVAILABLE, shell_caller::GATE_UNAVAILABLE);
    assert_eq!(bell_callee::GATE_IN_GATE, net_callee::GATE_IN_GATE);
    assert_eq!(bell_callee::GATE_IN_GATE, bar_caller::GATE_IN_GATE);
    assert_eq!(bell_callee::GATE_IN_GATE, shell_caller::GATE_IN_GATE);
    assert_eq!(bell_callee::GATE_PEER_DIED, net_callee::GATE_PEER_DIED);
    assert_eq!(bell_callee::GATE_PEER_DIED, bar_caller::GATE_PEER_DIED);
    assert_eq!(bell_callee::GATE_PEER_DIED, shell_caller::GATE_PEER_DIED);
    assert_eq!(bell_callee::GATE_DENIED, net_callee::GATE_DENIED);
    assert_eq!(bell_callee::GATE_DENIED, bar_caller::GATE_DENIED);
    assert_eq!(bell_callee::GATE_DENIED, shell_caller::GATE_DENIED);
    assert_eq!(bar_caller::E_FULL, shell_caller::E_FULL);
    assert_eq!(bar_caller::E_CLOSED, shell_caller::E_CLOSED);

    // Cross-check canonical sex-pdx sources verbatim.
    let gate_rs = include_str!("../crates/sex-pdx/src/gate.rs");
    assert!(gate_rs.contains("pub const UNAVAILABLE: u64 = 0xFFFF_FFFF_FFFF_FFE0;"));
    assert!(gate_rs.contains("pub const IN_GATE: u64 = 0xFFFF_FFFF_FFFF_FFE1;"));
    assert!(gate_rs.contains("pub const PEER_DIED: u64 = 0xFFFF_FFFF_FFFF_FFE2;"));
    assert!(gate_rs.contains("pub const DENIED: u64 = u64::MAX;"));
    assert!(gate_rs.contains("pub const EXPORT_PING: u64 = 1;"));
    assert!(gate_rs.contains("pub const EXPORT_BLOCK_META: u64 = 2;"));
    assert!(gate_rs.contains("pub const EXPORT_BELL_STATE: u64 = 3;"));
    assert!(gate_rs.contains("pub const EXPORT_NET_WIFI_STATE: u64 = 4;"));

    let endpoint_rs = include_str!("../crates/sex-pdx/src/endpoint.rs");
    assert!(endpoint_rs.contains("pub const E_RIGHTS: u64 = 0xFFFF_FFFF_FFFF_FFF1;"));
    assert!(endpoint_rs.contains("pub const E_FULL: u64 = 0xFFFF_FFFF_FFFF_FFF2;"));
    assert!(endpoint_rs.contains("pub const E_CLOSED: u64 = 0xFFFF_FFFF_FFFF_FFF3;"));

    let mixer_rs = include_str!("../crates/sex-pdx/src/sound_mixer.rs");
    assert!(mixer_rs.contains("pub const TAG: u64 = 0x4D << 56;"));
    assert!(mixer_rs.contains("pub const REFUSED: u64 = TAG | 1 << 55;"));

    let wifi_rs = include_str!("../crates/sex-pdx/src/wifi_status.rs");
    assert!(wifi_rs.contains("pub const TAG: u64 = 0x57 << 56;"));

    let routes_rs = include_str!("../crates/sex-pdx/src/boot_routes.rs");
    assert!(routes_rs.contains("route(Shell, SLOT_BELL, \"SLOT_BELL\", Bell,"));
    assert!(routes_rs.contains("route(Shell, SLOT_NET, \"SLOT_NET\", Net,"));
    assert!(routes_rs.contains("route(Bar, SLOT_BELL, \"SLOT_BELL\", Bell,"));
    assert!(routes_rs.contains("SLOT_BELL == 12 && SLOT_NET == 18"));
}

#[test]
fn bell_mixer_and_net_wifi_pack_never_collide_with_sentinels() {
    let _g = TEST_LOCK.lock().unwrap();

    for volume in [0u8, 1, 50, 100, 255] {
        for muted in [false, true] {
            for card in [false, true] {
                for mic_vol in [0u8, 37, 100, 255] {
                    for mic_muted in [false, true] {
                        let w = bell_callee::pack_mixer_state(volume, muted, card, mic_vol, mic_muted);
                        assert_eq!(w >> 56, 0x4D);
                        assert_ne!(w, bell_callee::MIXER_REFUSED);
                        assert!(!bell_callee::is_gate_sentinel(w));
                    }
                }
            }
        }
    }

    for phase in 0u8..=15u8 {
        for networks in [0u8, 1, 42, 255] {
            for scans in [0u16, 1, 999, u16::MAX] {
                for channels in [0u8, 13, 67, 255] {
                    let w = net_callee::pack_wifi_state(phase, networks, scans, channels);
                    assert_eq!(w >> 56, 0x57);
                    assert!(!net_callee::is_gate_sentinel(w));
                }
            }
        }
    }
}

#[test]
fn bell_callee_pre_ready_updates_zero_alloc_and_sentinel_guard() {
    let _g = TEST_LOCK.lock().unwrap();
    bell_callee::reset_for_test();

    // Uninitialized reads must return GATE_UNAVAILABLE.
    assert_eq!(
        bell_callee::bell_state_entry(bell_callee::QUERY_MIXER_STATE, 0, 0, 0),
        bell_callee::GATE_UNAVAILABLE
    );
    assert_eq!(
        bell_callee::bell_state_entry(bell_callee::QUERY_BELL_GENERATION, 0, 0, 0),
        bell_callee::GATE_UNAVAILABLE
    );

    // Separate readiness: publishing mixer does not mark generation ready.
    let m1 = bell_callee::pack_mixer_state(72, false, true, 85, false);
    bell_callee::publish_mixer_state(m1);
    assert_eq!(
        bell_callee::bell_state_entry(bell_callee::QUERY_MIXER_STATE, 0, 0, 0),
        m1
    );
    assert_eq!(
        bell_callee::bell_state_entry(bell_callee::QUERY_BELL_GENERATION, 0, 0, 0),
        bell_callee::GATE_UNAVAILABLE
    );

    // Publishing generation enables generation reads.
    bell_callee::publish_generation(2);
    assert_eq!(
        bell_callee::bell_state_entry(bell_callee::QUERY_BELL_GENERATION, 0, 0, 0),
        2
    );

    // Extra args or unknown opcodes fail closed to GATE_UNAVAILABLE.
    assert_eq!(
        bell_callee::bell_state_entry(bell_callee::QUERY_MIXER_STATE, 1, 0, 0),
        bell_callee::GATE_UNAVAILABLE
    );
    assert_eq!(
        bell_callee::bell_state_entry(bell_callee::QUERY_BELL_GENERATION, 0, 1, 0),
        bell_callee::GATE_UNAVAILABLE
    );
    assert_eq!(
        bell_callee::bell_state_entry(bell_callee::QUERY_MIXER_STATE, 0, 0, 1),
        bell_callee::GATE_UNAVAILABLE
    );
    assert_eq!(bell_callee::bell_state_entry(99, 0, 0, 0), bell_callee::GATE_UNAVAILABLE);

    // Wrapping generation colliding with sentinel range returns GATE_UNAVAILABLE.
    for s in [
        bell_callee::GATE_UNAVAILABLE,
        bell_callee::GATE_IN_GATE,
        bell_callee::GATE_PEER_DIED,
        bell_callee::GATE_DENIED,
    ] {
        bell_callee::publish_generation(s);
        assert_eq!(
            bell_callee::bell_state_entry(bell_callee::QUERY_BELL_GENERATION, 0, 0, 0),
            bell_callee::GATE_UNAVAILABLE
        );
    }

    // Wrap back to 0 and 1 succeeds cleanly.
    bell_callee::publish_generation(0);
    assert_eq!(
        bell_callee::bell_state_entry(bell_callee::QUERY_BELL_GENERATION, 0, 0, 0),
        0
    );
    let m2 = bell_callee::pack_mixer_state(40, true, false, 100, true);
    bell_callee::publish_mixer_state(m2);
    bell_callee::publish_generation(7);

    // Zero heap allocations across hot path.
    let before = ALLOC_COUNT.load(Ordering::Relaxed);
    for _ in 0..10_000 {
        assert_eq!(
            bell_callee::bell_state_entry(bell_callee::QUERY_MIXER_STATE, 0, 0, 0),
            m2
        );
        assert_eq!(
            bell_callee::bell_state_entry(bell_callee::QUERY_BELL_GENERATION, 0, 0, 0),
            7
        );
    }
    assert_eq!(ALLOC_COUNT.load(Ordering::Relaxed), before);
}

#[test]
fn net_callee_pre_ready_updates_zero_alloc_and_sentinel_guard() {
    let _g = TEST_LOCK.lock().unwrap();
    net_callee::reset_for_test();

    assert_eq!(
        net_callee::net_state_entry(net_callee::QUERY_WIFI_STATE, 0, 0, 0),
        net_callee::GATE_UNAVAILABLE
    );

    let none = net_callee::pack_wifi_state(0, 0, 0, 0);
    net_callee::publish_wifi_state(none);
    assert_eq!(
        net_callee::net_state_entry(net_callee::QUERY_WIFI_STATE, 0, 0, 0),
        none
    );
    assert_eq!(
        net_callee::net_state_entry(net_callee::QUERY_WIFI_STATE, 1, 0, 0),
        net_callee::GATE_UNAVAILABLE
    );
    assert_eq!(net_callee::net_state_entry(2, 0, 0, 0), net_callee::GATE_UNAVAILABLE);

    // Corrupt sentinel publish still fails closed to GATE_UNAVAILABLE.
    net_callee::publish_wifi_state(net_callee::GATE_DENIED);
    assert_eq!(
        net_callee::net_state_entry(net_callee::QUERY_WIFI_STATE, 0, 0, 0),
        net_callee::GATE_UNAVAILABLE
    );

    let connected = net_callee::pack_wifi_state(10, 8, 3, 67);
    net_callee::publish_wifi_state(connected);

    let before = ALLOC_COUNT.load(Ordering::Relaxed);
    for _ in 0..10_000 {
        assert_eq!(
            net_callee::net_state_entry(net_callee::QUERY_WIFI_STATE, 0, 0, 0),
            connected
        );
    }
    assert_eq!(ALLOC_COUNT.load(Ordering::Relaxed), before);
}

#[test]
fn bar_caller_cas_bind_transient_permanent_and_generation_poller() {
    let _g = TEST_LOCK.lock().unwrap();
    bell_callee::reset_for_test();

    let client = bar_caller::GateClient::new();
    // Transient errors leave stub unbound so retry succeeds once Bell exports.
    for err in [bar_caller::E_CLOSED, bar_caller::E_FULL, bar_caller::GATE_IN_GATE] {
        assert_eq!(
            client.try_query_with(bar_caller::QUERY_BELL_GENERATION, || Err(err)),
            None
        );
        assert_eq!(client.state_raw(), bar_caller::STUB_UNBOUND);
    }

    // Wrong op rejected without binding.
    assert_eq!(
        client.try_query_with(99, || panic!("must not bind on unknown op")),
        None
    );

    // Bind succeeds while Bell is still unready -> returns None, stays bound.
    assert_eq!(
        client.try_query_with(bar_caller::QUERY_BELL_GENERATION, || Ok(bell_callee::bell_state_entry)),
        None
    );
    assert!(client.state_raw() > bar_caller::STUB_UNAVAILABLE);

    // Now simulate SilkBar's steady-state generation check (only LIST when changed).
    bell_callee::publish_generation(2);
    let mut cached = 0u64;
    let mut list_ipcs = 0u32;
    for expected_list in [1u32, 1, 1, 2, 2] {
        if expected_list == 2 {
            bell_callee::publish_generation(3);
        }
        let gen = client
            .try_query_with(bar_caller::QUERY_BELL_GENERATION, || panic!("already bound"))
            .unwrap();
        if gen != cached {
            cached = gen;
            list_ipcs += 1;
        }
        assert_eq!(list_ipcs, expected_list);
    }
    assert_eq!(client.hits(), 5);

    // IN_GATE and UNAVAILABLE keep stub bound.
    let c_in = bar_caller::GateClient::new();
    assert_eq!(c_in.try_query_with(bar_caller::QUERY_BELL_GENERATION, || Ok(stub_in_gate)), None);
    assert!(c_in.state_raw() > bar_caller::STUB_UNAVAILABLE);
    let c_unavail = bar_caller::GateClient::new();
    assert_eq!(
        c_unavail.try_query_with(bar_caller::QUERY_BELL_GENERATION, || Ok(stub_unavailable)),
        None
    );
    assert!(c_unavail.state_raw() > bar_caller::STUB_UNAVAILABLE);

    // DENIED and PEER_DIED unbind so next call rebinds to restarted Bell.
    for stub in [stub_denied, stub_peer_died] {
        let c = bar_caller::GateClient::new();
        assert_eq!(c.try_query_with(bar_caller::QUERY_BELL_GENERATION, || Ok(stub)), None);
        assert_eq!(c.state_raw(), bar_caller::STUB_UNBOUND);
        assert_eq!(
            c.try_query_with(bar_caller::QUERY_BELL_GENERATION, || Ok(bell_callee::bell_state_entry)),
            Some(3)
        );
    }

    // Permanent bind errors latch STUB_UNAVAILABLE and never re-invoke bind.
    for perm in [bar_caller::GATE_UNAVAILABLE, 0xFFFF_FFFF_FFFF_FFF1, 0xDEAD] {
        let c = bar_caller::GateClient::new();
        assert_eq!(c.try_query_with(bar_caller::QUERY_BELL_GENERATION, || Err(perm)), None);
        assert_eq!(c.state_raw(), bar_caller::STUB_UNAVAILABLE);
        assert_eq!(
            c.try_query_with(bar_caller::QUERY_BELL_GENERATION, || panic!("must stay latched")),
            None
        );
    }
}

#[test]
fn shell_caller_handles_both_gates_tags_sentinels_and_rebind() {
    let _g = TEST_LOCK.lock().unwrap();
    bell_callee::reset_for_test();
    net_callee::reset_for_test();

    let mixer_word = bell_callee::pack_mixer_state(63, true, true, 90, false);
    let wifi_word = net_callee::pack_wifi_state(10, 5, 2, 67);
    bell_callee::publish_mixer_state(mixer_word);
    net_callee::publish_wifi_state(wifi_word);

    let bell = shell_caller::GateClient::new();
    let net = shell_caller::GateClient::new();

    // Transient bind error stays unbound.
    assert_eq!(
        net.try_query_with(shell_caller::QUERY_WIFI_STATE, || Err(shell_caller::E_CLOSED)),
        None
    );
    assert_eq!(net.state_raw(), shell_caller::STUB_UNBOUND);

    // Steady-state reads hit both gates with zero IPC and exact reply equivalence.
    assert_eq!(
        bell.try_query_with(shell_caller::QUERY_MIXER_STATE, || Ok(bell_callee::bell_state_entry)),
        Some(mixer_word)
    );
    assert_eq!(
        net.try_query_with(shell_caller::QUERY_WIFI_STATE, || Ok(net_callee::net_state_entry)),
        Some(wifi_word)
    );

    // Bad stub tag returns non-sentinel but Shell's wrapper rejects wrong top byte.
    let bad = shell_caller::GateClient::new();
    let raw = bad
        .try_query_with(shell_caller::QUERY_WIFI_STATE, || Ok(stub_bad_tag))
        .unwrap();
    assert_ne!(raw >> 56, shell_caller::WIFI_TAG >> 56);
    assert_ne!(raw >> 56, shell_caller::MIXER_TAG >> 56);

    // DENIED and PEER_DIED unbind cleanly; IN_GATE and UNAVAILABLE stay bound.
    let c_d = shell_caller::GateClient::new();
    assert_eq!(c_d.try_query_with(shell_caller::QUERY_WIFI_STATE, || Ok(stub_denied)), None);
    assert_eq!(c_d.state_raw(), shell_caller::STUB_UNBOUND);
    let c_p = shell_caller::GateClient::new();
    assert_eq!(c_p.try_query_with(shell_caller::QUERY_WIFI_STATE, || Ok(stub_peer_died)), None);
    assert_eq!(c_p.state_raw(), shell_caller::STUB_UNBOUND);
    let c_i = shell_caller::GateClient::new();
    assert_eq!(c_i.try_query_with(shell_caller::QUERY_WIFI_STATE, || Ok(stub_in_gate)), None);
    assert!(c_i.state_raw() > shell_caller::STUB_UNAVAILABLE);
    let c_u = shell_caller::GateClient::new();
    assert_eq!(c_u.try_query_with(shell_caller::QUERY_WIFI_STATE, || Ok(stub_unavailable)), None);
    assert!(c_u.state_raw() > shell_caller::STUB_UNAVAILABLE);

    // Permanent bind error latches STUB_UNAVAILABLE.
    let c_perm = shell_caller::GateClient::new();
    assert_eq!(
        c_perm.try_query_with(shell_caller::QUERY_MIXER_STATE, || Err(shell_caller::GATE_UNAVAILABLE)),
        None
    );
    assert_eq!(c_perm.state_raw(), shell_caller::STUB_UNAVAILABLE);
    assert_eq!(
        c_perm.try_query_with(shell_caller::QUERY_MIXER_STATE, || panic!("must stay latched")),
        None
    );
}

#[test]
fn concurrent_readers_and_writers_see_valid_words_without_tearing() {
    let _g = TEST_LOCK.lock().unwrap();
    bell_callee::reset_for_test();
    net_callee::reset_for_test();

    let bell_client = Arc::new(shell_caller::GateClient::new());
    let net_client = Arc::new(shell_caller::GateClient::new());
    let done = Arc::new(AtomicBool::new(false));
    let start = Arc::new(std::sync::Barrier::new(5));

    let m_even = bell_callee::pack_mixer_state(25, false, true, 100, false);
    let m_odd = bell_callee::pack_mixer_state(80, true, false, 40, true);
    let w_even = net_callee::pack_wifi_state(3, 4, 1, 67);
    let w_odd = net_callee::pack_wifi_state(10, 9, 2, 67);
    bell_callee::publish_mixer_state(m_even);
    bell_callee::publish_generation(1);
    net_callee::publish_wifi_state(w_even);

    let mut handles = Vec::new();
    for _ in 0..4 {
        let bc = Arc::clone(&bell_client);
        let nc = Arc::clone(&net_client);
        let d = Arc::clone(&done);
        let s = Arc::clone(&start);
        handles.push(std::thread::spawn(move || {
            let mut last_gen = 0u64;
            s.wait();
            while !d.load(Ordering::Relaxed) || last_gen == 0 {
                let m = bc
                    .try_query_with(shell_caller::QUERY_MIXER_STATE, || Ok(bell_callee::bell_state_entry))
                    .unwrap();
                assert!(m == m_even || m == m_odd);
                let g = bell_callee::bell_state_entry(bell_callee::QUERY_BELL_GENERATION, 0, 0, 0);
                assert!(g >= last_gen && !bell_callee::is_gate_sentinel(g));
                last_gen = g;
                let w = nc
                    .try_query_with(shell_caller::QUERY_WIFI_STATE, || Ok(net_callee::net_state_entry))
                    .unwrap();
                assert!(w == w_even || w == w_odd);
            }
        }));
    }

    start.wait();
    for i in 2..=2000u64 {
        bell_callee::publish_mixer_state(if i & 1 == 0 { m_even } else { m_odd });
        bell_callee::publish_generation(i);
        net_callee::publish_wifi_state(if i & 1 == 0 { w_even } else { w_odd });
    }
    done.store(true, Ordering::Release);
    for h in handles {
        h.join().unwrap();
    }
    assert!(bell_client.hits() > 0 && net_client.hits() > 0);
}

#[test]
fn callee_purity_and_wiring_source_invariants() {
    let _g = TEST_LOCK.lock().unwrap();

    for (path, entry_sig) in [
        (
            include_str!("../servers/sexbell/src/gate_state.rs"),
            "pub extern \"C\" fn bell_state_entry(",
        ),
        (
            include_str!("../servers/sexnet/src/gate_state.rs"),
            "pub extern \"C\" fn net_state_entry(",
        ),
    ] {
        let start = path.find(entry_sig).expect("gate entry missing");
        let rest = &path[start..];
        let body_end = rest.find("\n}").expect("gate entry closing brace missing") + 2;
        let body = &rest[..body_end];
        for forbidden in [
            "syscall",
            "asm!",
            "pdx_",
            "serial_",
            "Mutex",
            "RwLock",
            "spin",
            "alloc",
            "Vec",
            "Box",
            "panic!",
            "unwrap(",
            "expect(",
            "read_volatile",
            "write_volatile",
            "f32",
            "f64",
        ] {
            assert!(
                !body.contains(forbidden),
                "forbidden token `{forbidden}` inside {entry_sig}"
            );
        }
    }

    // Callee export and publish wiring.
    let bell_main = include_str!("../servers/sexbell/src/main.rs");
    assert!(bell_main.contains("mod gate_state;"));
    assert!(bell_main.contains("gate_state::publish_generation("));
    assert!(bell_main.contains("gate_state::export();"));

    let bell_sound = include_str!("../servers/sexbell/src/sound.rs");
    assert!(bell_sound.contains("fn publish_mixer_state()"));
    assert!(bell_sound.matches("publish_mixer_state();").count() >= 3);

    let net_main = include_str!("../servers/sexnet/src/main.rs");
    assert!(net_main.contains("mod gate_state;"));
    assert!(net_main.contains("gate_state::publish_wifi_state("));
    assert!(net_main.contains("gate_state::export();"));

    let net_wifi = include_str!("../servers/sexnet/src/wifi.rs");
    assert!(net_wifi.contains("fn publish_state(&self)"));
    assert!(net_wifi.contains("self.publish_state();"));
    assert!(net_wifi.contains("w.publish_state();"));

    // Caller wiring preserves existing IPC fallback paths and reply-slot safety.
    let bar_main = include_str!("../servers/silkbar/src/main.rs");
    assert!(bar_main.contains("mod bell_gate;"));
    assert!(bar_main.contains("bell_gate::try_query_generation()"));
    assert!(bar_main.contains("OP_BELL_SUBSCRIBE"));

    let shell_mod = include_str!("../servers/silk-shell/src/shell/mod.rs");
    assert!(shell_mod.contains("mod bell_net_gate;"));

    let shell_tray = include_str!("../servers/silk-shell/src/shell/tray.rs");
    assert!(shell_tray.contains("super::bell_net_gate::try_query_mixer()"));
    assert!(shell_tray.contains("super::bell_net_gate::try_query_wifi()"));
    assert!(shell_tray.contains("apply_mixer_reply("));
    assert!(shell_tray.contains("apply_wifi_reply(msg.arg0, true)"));
    assert!(shell_tray.contains("apply_wifi_reply(word, false)"));
}
