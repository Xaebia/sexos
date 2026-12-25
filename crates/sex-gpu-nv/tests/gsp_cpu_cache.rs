// SPDX-License-Identifier: GPL-2.0-or-later OR MIT

use sex_gpu_nv::gsp_cpu_cache::{
    bytes_to_kib_sat, is_dynamic_fb_index, is_fb_get_info_cmd, is_host_answered_fb_index,
    is_profile_supported_fb_index, resolve_fb_info, CacheInsert, FbInfoRoute, FbInfoSnapshot,
    RecoveryAction, RecoveryState, RmCtrlCache, RmProfile, CMD_FB_GET_INFO_V1, CMD_FB_GET_INFO_V2,
    CMD_GPU_GET_RECOVERY_ACTION, FB_INFO_INDEX_BAR1_AVAIL_SIZE,
    FB_INFO_INDEX_BAR1_MAX_CONTIGUOUS_AVAIL_SIZE, FB_INFO_INDEX_BAR1_SIZE,
    FB_INFO_INDEX_BUS_WIDTH, FB_INFO_INDEX_FB_TAX_SIZE_KB, FB_INFO_INDEX_HEAP_FREE,
    FB_INFO_INDEX_HEAP_OFFLINE_SIZE, FB_INFO_INDEX_HEAP_RECLAIMABLE, FB_INFO_INDEX_HEAP_SIZE,
    FB_INFO_INDEX_LARGEST_FREE_REGION_BASE_KB, FB_INFO_INDEX_LARGEST_FREE_REGION_SIZE_KB,
    FB_INFO_INDEX_PROTECTED_MEM_SIZE_FREE_KB, FB_INFO_INDEX_RAM_CFG,
    FB_INFO_INDEX_TILE_REGION_FREE_COUNT, MAX_FB_INFO_INDEX_R535, MAX_FB_INFO_INDEX_R580,
    MAX_FB_INFO_INDEX_R615_PLUS,
};

fn sample_snapshot() -> FbInfoSnapshot {
    FbInfoSnapshot {
        heap_size_bytes: 8 * 1024 * 1024 * 1024,       // 8 GiB
        heap_free_bytes: 5 * 1024 * 1024 * 1024 + 512, // 5 GiB + 512 B (floors)
        heap_reclaimable_bytes: 256 * 1024 * 1024,     // 256 MiB
        bar1_total_bytes: 256 * 1024 * 1024,           // 256 MiB
        bar1_avail_bytes: 192 * 1024 * 1024 + 1023,    // 192 MiB + 1023 B (floors)
    }
}

#[test]
fn command_and_index_constants_match_openrm_ctrl2080fb() {
    assert_eq!(CMD_FB_GET_INFO_V1, 0x2080_1301);
    assert_eq!(CMD_FB_GET_INFO_V2, 0x2080_1303);
    assert_eq!(CMD_GPU_GET_RECOVERY_ACTION, 0x2080_01b2);
    assert!(is_fb_get_info_cmd(CMD_FB_GET_INFO_V1));
    assert!(is_fb_get_info_cmd(CMD_FB_GET_INFO_V2));
    assert!(!is_fb_get_info_cmd(CMD_GPU_GET_RECOVERY_ACTION));

    assert_eq!(FB_INFO_INDEX_TILE_REGION_FREE_COUNT, 0x03);
    assert_eq!(FB_INFO_INDEX_BAR1_SIZE, 0x05);
    assert_eq!(FB_INFO_INDEX_HEAP_SIZE, 0x09);
    assert_eq!(FB_INFO_INDEX_BUS_WIDTH, 0x0b);
    assert_eq!(FB_INFO_INDEX_RAM_CFG, 0x0c);
    assert_eq!(FB_INFO_INDEX_FB_TAX_SIZE_KB, 0x10);
    assert_eq!(FB_INFO_INDEX_LARGEST_FREE_REGION_SIZE_KB, 0x12);
    assert_eq!(FB_INFO_INDEX_LARGEST_FREE_REGION_BASE_KB, 0x13);
    assert_eq!(FB_INFO_INDEX_HEAP_FREE, 0x16);
    assert_eq!(FB_INFO_INDEX_BAR1_AVAIL_SIZE, 0x1d);
    assert_eq!(FB_INFO_INDEX_BAR1_MAX_CONTIGUOUS_AVAIL_SIZE, 0x1f);
    assert_eq!(FB_INFO_INDEX_HEAP_OFFLINE_SIZE, 0x27);
    assert_eq!(FB_INFO_INDEX_PROTECTED_MEM_SIZE_FREE_KB, 0x34);
    assert_eq!(MAX_FB_INFO_INDEX_R535, 0x35);
    assert_eq!(MAX_FB_INFO_INDEX_R580, 0x3b);
    assert_eq!(MAX_FB_INFO_INDEX_R615_PLUS, 0x44);
    assert_eq!(FB_INFO_INDEX_HEAP_RECLAIMABLE, 0x44);
}

#[test]
fn r535_and_r580_forward_reclaimable_0x44_while_r615_answers_locally() {
    let snap = sample_snapshot();
    let mut cache = RmCtrlCache::<4>::new();
    let mut out = [0xdead_beef; 1];

    for profile in [RmProfile::R535, RmProfile::R580] {
        assert!(!is_host_answered_fb_index(profile, FB_INFO_INDEX_HEAP_RECLAIMABLE));
        assert!(!is_profile_supported_fb_index(profile, FB_INFO_INDEX_HEAP_RECLAIMABLE));
        let route = resolve_fb_info(
            profile,
            &snap,
            &mut cache,
            &[FB_INFO_INDEX_HEAP_RECLAIMABLE],
            &mut out,
        );
        assert_eq!(
            route,
            FbInfoRoute::ForwardToGsp {
                first_miss_index: FB_INFO_INDEX_HEAP_RECLAIMABLE
            }
        );
        assert_eq!(out, [0xdead_beef]);
    }

    assert!(is_host_answered_fb_index(
        RmProfile::R615Plus,
        FB_INFO_INDEX_HEAP_RECLAIMABLE
    ));
    assert!(is_profile_supported_fb_index(
        RmProfile::R615Plus,
        FB_INFO_INDEX_HEAP_RECLAIMABLE
    ));
    let route = resolve_fb_info(
        RmProfile::R615Plus,
        &snap,
        &mut cache,
        &[FB_INFO_INDEX_HEAP_RECLAIMABLE],
        &mut out,
    );
    assert_eq!(
        route,
        FbInfoRoute::AnsweredOnCpu {
            written: 1,
            host_hits: 1,
            cache_hits: 0,
        }
    );
    assert_eq!(out, [256 * 1024]);
}

#[test]
fn cu_mem_get_info_four_index_batch_resolves_locally_on_r615() {
    let snap = sample_snapshot();
    let mut cache = RmCtrlCache::<4>::new();
    assert_eq!(
        cache.insert(FB_INFO_INDEX_FB_TAX_SIZE_KB, 4096),
        CacheInsert::Inserted
    );

    // Real OpenRM indices: [HEAP_FREE, HEAP_RECLAIMABLE, HEAP_SIZE, FB_TAX_SIZE_KB].
    let indices = [0x16, 0x44, 0x09, 0x10];
    let mut out = [0u32; 4];

    let route = resolve_fb_info(RmProfile::R615Plus, &snap, &mut cache, &indices, &mut out);
    assert_eq!(
        route,
        FbInfoRoute::AnsweredOnCpu {
            written: 4,
            host_hits: 3,
            cache_hits: 1,
        }
    );
    assert_eq!(
        out,
        [5 * 1024 * 1024, 256 * 1024, 8 * 1024 * 1024, 4096]
    );
    assert_eq!(cache.hits(), 1);
    assert_eq!(cache.misses(), 0);
}

#[test]
fn r535_bar1_heap_static_bus_width_ram_cfg_and_tax_resolve_locally() {
    let snap = sample_snapshot();
    let mut cache = RmCtrlCache::<4>::new();
    assert_eq!(
        cache.insert(FB_INFO_INDEX_BUS_WIDTH, 256),
        CacheInsert::Inserted
    );
    assert_eq!(
        cache.insert(FB_INFO_INDEX_RAM_CFG, 0x0042),
        CacheInsert::Inserted
    );
    assert_eq!(
        cache.insert(FB_INFO_INDEX_FB_TAX_SIZE_KB, 2048),
        CacheInsert::Inserted
    );

    let indices = [
        FB_INFO_INDEX_BAR1_SIZE,
        FB_INFO_INDEX_HEAP_SIZE,
        FB_INFO_INDEX_BUS_WIDTH,
        FB_INFO_INDEX_RAM_CFG,
        FB_INFO_INDEX_FB_TAX_SIZE_KB,
        FB_INFO_INDEX_HEAP_FREE,
        FB_INFO_INDEX_BAR1_AVAIL_SIZE,
    ];
    let mut out = [0u32; 7];

    let route = resolve_fb_info(RmProfile::R535, &snap, &mut cache, &indices, &mut out);
    assert_eq!(
        route,
        FbInfoRoute::AnsweredOnCpu {
            written: 7,
            host_hits: 4,
            cache_hits: 3,
        }
    );
    assert_eq!(
        out,
        [
            256 * 1024,
            8 * 1024 * 1024,
            256,
            0x0042,
            2048,
            5 * 1024 * 1024,
            192 * 1024,
        ]
    );
}

#[test]
fn bar1_max_contiguous_avail_0x1f_always_forwards_to_gsp() {
    let snap = sample_snapshot();
    let mut cache = RmCtrlCache::<4>::new();
    assert_eq!(
        cache.insert(FB_INFO_INDEX_BAR1_MAX_CONTIGUOUS_AVAIL_SIZE, 999),
        CacheInsert::RejectedDynamic
    );

    let mut out = [0xfeed_face; 1];
    for profile in [RmProfile::R535, RmProfile::R580, RmProfile::R615Plus] {
        assert!(!is_host_answered_fb_index(
            profile,
            FB_INFO_INDEX_BAR1_MAX_CONTIGUOUS_AVAIL_SIZE
        ));
        assert_eq!(
            resolve_fb_info(
                profile,
                &snap,
                &mut cache,
                &[FB_INFO_INDEX_BAR1_MAX_CONTIGUOUS_AVAIL_SIZE],
                &mut out,
            ),
            FbInfoRoute::ForwardToGsp {
                first_miss_index: FB_INFO_INDEX_BAR1_MAX_CONTIGUOUS_AVAIL_SIZE
            }
        );
        assert_eq!(out, [0xfeed_face]);
    }
}

#[test]
fn unknown_or_uncached_index_forces_full_forward_without_partial_writes() {
    let snap = sample_snapshot();
    let mut cache = RmCtrlCache::<4>::new();
    assert_eq!(
        cache.insert(FB_INFO_INDEX_FB_TAX_SIZE_KB, 1024),
        CacheInsert::Inserted
    );

    let sentinel = [0x1111, 0x2222, 0x3333];
    let mut out = sentinel;
    let route = resolve_fb_info(
        RmProfile::R535,
        &snap,
        &mut cache,
        &[FB_INFO_INDEX_HEAP_SIZE, FB_INFO_INDEX_FB_TAX_SIZE_KB, 0x2a],
        &mut out,
    );
    assert_eq!(
        route,
        FbInfoRoute::ForwardToGsp {
            first_miss_index: 0x2a
        }
    );
    assert_eq!(out, sentinel);
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.hits(), 0);
}

#[test]
fn mixed_r535_batch_with_0x44_forwards_without_partial_writes() {
    let snap = sample_snapshot();
    let mut cache = RmCtrlCache::<4>::new();
    assert_eq!(
        cache.insert(FB_INFO_INDEX_FB_TAX_SIZE_KB, 512),
        CacheInsert::Inserted
    );

    let sentinel = [0xaaaa, 0xbbbb, 0xcccc];
    let mut out = sentinel;
    let route = resolve_fb_info(
        RmProfile::R535,
        &snap,
        &mut cache,
        &[
            FB_INFO_INDEX_HEAP_SIZE,
            FB_INFO_INDEX_FB_TAX_SIZE_KB,
            FB_INFO_INDEX_HEAP_RECLAIMABLE,
        ],
        &mut out,
    );
    assert_eq!(
        route,
        FbInfoRoute::ForwardToGsp {
            first_miss_index: FB_INFO_INDEX_HEAP_RECLAIMABLE
        }
    );
    assert_eq!(out, sentinel);
    assert_eq!(cache.misses(), 0);
}

#[test]
fn empty_index_list_resolves_locally_with_zero_writes() {
    let snap = sample_snapshot();
    let mut cache = RmCtrlCache::<4>::new();
    let mut out: [u32; 0] = [];
    assert_eq!(
        resolve_fb_info(RmProfile::R535, &snap, &mut cache, &[], &mut out),
        FbInfoRoute::AnsweredOnCpu {
            written: 0,
            host_hits: 0,
            cache_hits: 0,
        }
    );
    assert_eq!(cache.hits(), 0);
    assert_eq!(cache.misses(), 0);
}

#[test]
fn length_mismatch_returns_error_without_touching_out_or_stats() {
    let snap = sample_snapshot();
    let mut cache = RmCtrlCache::<4>::new();
    let mut out = [0x5555; 1];

    assert_eq!(
        resolve_fb_info(
            RmProfile::R535,
            &snap,
            &mut cache,
            &[FB_INFO_INDEX_HEAP_SIZE, FB_INFO_INDEX_HEAP_FREE],
            &mut out,
        ),
        FbInfoRoute::LengthMismatch { indices: 2, out: 1 }
    );
    assert_eq!(out, [0x5555]);

    let mut big_out = [0x7777; 3];
    assert_eq!(
        resolve_fb_info(
            RmProfile::R535,
            &snap,
            &mut cache,
            &[FB_INFO_INDEX_HEAP_SIZE],
            &mut big_out,
        ),
        FbInfoRoute::LengthMismatch { indices: 1, out: 3 }
    );
    assert_eq!(big_out, [0x7777; 3]);
    assert_eq!(cache.hits(), 0);
    assert_eq!(cache.misses(), 0);
}

#[test]
fn duplicate_indices_populate_every_slot() {
    let snap = sample_snapshot();
    let mut cache = RmCtrlCache::<4>::new();
    assert_eq!(
        cache.insert(FB_INFO_INDEX_FB_TAX_SIZE_KB, 3072),
        CacheInsert::Inserted
    );

    let indices = [
        FB_INFO_INDEX_HEAP_FREE,
        FB_INFO_INDEX_FB_TAX_SIZE_KB,
        FB_INFO_INDEX_HEAP_FREE,
        FB_INFO_INDEX_FB_TAX_SIZE_KB,
    ];
    let mut out = [0u32; 4];
    let route = resolve_fb_info(RmProfile::R535, &snap, &mut cache, &indices, &mut out);
    assert_eq!(
        route,
        FbInfoRoute::AnsweredOnCpu {
            written: 4,
            host_hits: 2,
            cache_hits: 2,
        }
    );
    assert_eq!(out, [5 * 1024 * 1024, 3072, 5 * 1024 * 1024, 3072]);
    assert_eq!(cache.hits(), 2);
}

#[test]
fn bytes_to_kib_exact_boundary_floors_and_saturates() {
    assert_eq!(bytes_to_kib_sat(0), 0);
    assert_eq!(bytes_to_kib_sat(1023), 0);
    assert_eq!(bytes_to_kib_sat(1024), 1);
    assert_eq!(bytes_to_kib_sat(2047), 1);
    assert_eq!(
        bytes_to_kib_sat(((u32::MAX as u64) << 10) - 1),
        u32::MAX - 1
    );
    assert_eq!(bytes_to_kib_sat((u32::MAX as u64) << 10), u32::MAX);
    assert_eq!(
        bytes_to_kib_sat(((u32::MAX as u64) << 10) + 1023),
        u32::MAX
    );
    assert_eq!(
        bytes_to_kib_sat(((u32::MAX as u64) << 10) + 1024),
        u32::MAX
    );
    assert_eq!(bytes_to_kib_sat(u64::MAX), u32::MAX);

    let huge = FbInfoSnapshot {
        heap_size_bytes: u64::MAX,
        heap_free_bytes: u64::MAX,
        heap_reclaimable_bytes: u64::MAX,
        bar1_total_bytes: u64::MAX,
        bar1_avail_bytes: u64::MAX,
    };
    let mut cache = RmCtrlCache::<1>::new();
    let mut out = [0u32; 5];
    let route = resolve_fb_info(
        RmProfile::R615Plus,
        &huge,
        &mut cache,
        &[
            FB_INFO_INDEX_BAR1_SIZE,
            FB_INFO_INDEX_HEAP_SIZE,
            FB_INFO_INDEX_HEAP_FREE,
            FB_INFO_INDEX_BAR1_AVAIL_SIZE,
            FB_INFO_INDEX_HEAP_RECLAIMABLE,
        ],
        &mut out,
    );
    assert_eq!(
        route,
        FbInfoRoute::AnsweredOnCpu {
            written: 5,
            host_hits: 5,
            cache_hits: 0,
        }
    );
    assert_eq!(out, [u32::MAX; 5]);
}

#[test]
fn all_ten_dynamic_indices_rejected_while_static_0x0b_0x0c_allowed() {
    let mut cache = RmCtrlCache::<16>::new();
    for dynamic_idx in [
        0x03, 0x09, 0x12, 0x13, 0x16, 0x1d, 0x1f, 0x27, 0x34, 0x44,
    ] {
        assert!(is_dynamic_fb_index(dynamic_idx), "expected 0x{dynamic_idx:x} dynamic");
        assert_eq!(cache.insert(dynamic_idx, 1234), CacheInsert::RejectedDynamic);
        assert_eq!(cache.peek(dynamic_idx), None);
    }
    assert!(cache.is_empty());

    assert!(!is_dynamic_fb_index(FB_INFO_INDEX_BUS_WIDTH));
    assert!(!is_dynamic_fb_index(FB_INFO_INDEX_RAM_CFG));
    assert!(!is_dynamic_fb_index(FB_INFO_INDEX_FB_TAX_SIZE_KB));
    assert_eq!(cache.insert(FB_INFO_INDEX_BUS_WIDTH, 256), CacheInsert::Inserted);
    assert_eq!(cache.insert(FB_INFO_INDEX_RAM_CFG, 0x11), CacheInsert::Inserted);
    assert_eq!(
        cache.insert(FB_INFO_INDEX_FB_TAX_SIZE_KB, 4096),
        CacheInsert::Inserted
    );
    assert_eq!(cache.len(), 3);
}

#[test]
fn snapshot_updates_are_immediately_visible_without_cache_invalidation() {
    let mut snap = sample_snapshot();
    let mut cache = RmCtrlCache::<2>::new();
    let mut out = [0u32; 2];

    let _ = resolve_fb_info(
        RmProfile::R615Plus,
        &snap,
        &mut cache,
        &[FB_INFO_INDEX_HEAP_FREE, FB_INFO_INDEX_HEAP_RECLAIMABLE],
        &mut out,
    );
    assert_eq!(out, [5 * 1024 * 1024, 256 * 1024]);

    snap.heap_free_bytes = 2 * 1024 * 1024 * 1024;
    snap.heap_reclaimable_bytes = 64 * 1024 * 1024;
    let _ = resolve_fb_info(
        RmProfile::R615Plus,
        &snap,
        &mut cache,
        &[FB_INFO_INDEX_HEAP_FREE, FB_INFO_INDEX_HEAP_RECLAIMABLE],
        &mut out,
    );
    assert_eq!(out, [2 * 1024 * 1024, 64 * 1024]);
}

#[test]
fn recovery_action_full_non_numeric_precedence_matrix() {
    // Ordered strictly weakest -> strongest: 0 < 3 < 6 < 2 < 7.
    let ordered = [
        RecoveryAction::None,
        RecoveryAction::DrainP2p,
        RecoveryAction::BusReset,
        RecoveryAction::OsReboot,
        RecoveryAction::SystemReboot,
    ];
    assert_eq!(ordered.map(RecoveryAction::as_u32), [0, 3, 6, 2, 7]);

    for (i, &a) in ordered.iter().enumerate() {
        assert_eq!(RecoveryAction::from_raw(a.as_u32()), Some(a));
        for (j, &b) in ordered.iter().enumerate() {
            assert_eq!(a.cmp(&b), i.cmp(&j), "{a:?} vs {b:?}");
            assert_eq!(a < b, i < j);
            assert_eq!(a > b, i > j);
            let expected_max = if i >= j { a } else { b };
            assert_eq!(a.escalate(b), expected_max);
            assert_eq!(b.escalate(a), expected_max);
        }
    }

    assert_eq!(RecoveryAction::from_raw(1), None);
    assert_eq!(RecoveryAction::from_raw(4), None); // DRAIN_AND_RESET not modeled in lattice
    assert_eq!(RecoveryAction::from_raw(5), None);
    assert_eq!(RecoveryAction::from_raw(99), None);
}

#[test]
fn recovery_state_escalates_monotonically_and_never_downgrades() {
    let mut state = RecoveryState::new();
    assert_eq!(state.current_action(), RecoveryAction::None);
    assert_eq!(state.events_observed(), 0);

    // Numeric 3 beats 0.
    assert_eq!(
        state.observe_event(RecoveryAction::DrainP2p),
        RecoveryAction::DrainP2p
    );
    // Numeric 6 (BusReset) beats 3.
    assert_eq!(
        state.observe_event(RecoveryAction::BusReset),
        RecoveryAction::BusReset
    );
    // Numeric 3 does not downgrade 6.
    assert_eq!(
        state.observe_event(RecoveryAction::DrainP2p),
        RecoveryAction::BusReset
    );
    // Non-numeric: OsReboot (2) beats BusReset (6)!
    assert_eq!(
        state.observe_event(RecoveryAction::OsReboot),
        RecoveryAction::OsReboot
    );
    // BusReset (6) MUST NOT downgrade OsReboot (2)!
    assert_eq!(
        state.observe_event(RecoveryAction::BusReset),
        RecoveryAction::OsReboot
    );
    // SystemReboot (7) beats OsReboot (2).
    assert_eq!(
        state.observe_event(RecoveryAction::SystemReboot),
        RecoveryAction::SystemReboot
    );
    // Nothing downgrades SystemReboot (7).
    for lower in [
        RecoveryAction::None,
        RecoveryAction::DrainP2p,
        RecoveryAction::BusReset,
        RecoveryAction::OsReboot,
    ] {
        assert_eq!(state.observe_event(lower), RecoveryAction::SystemReboot);
    }
    assert_eq!(state.events_observed(), 10);
}

#[test]
fn recovery_state_clear_after_full_reset_and_write_reply_bounds() {
    let mut state = RecoveryState::new();
    assert_eq!(state.encode_reply(), 0u32.to_le_bytes());

    state.observe_event(RecoveryAction::BusReset);
    assert_eq!(state.encode_reply(), 6u32.to_le_bytes());

    state.observe_event(RecoveryAction::OsReboot);
    assert_eq!(state.encode_reply(), 2u32.to_le_bytes());

    state.observe_event(RecoveryAction::SystemReboot);
    assert_eq!(state.encode_reply(), 7u32.to_le_bytes());

    let mut empty = [];
    assert_eq!(state.write_reply(&mut empty), None);
    let mut short = [0u8; 3];
    assert_eq!(state.write_reply(&mut short), None);

    let mut exact = [0u8; 4];
    assert_eq!(state.write_reply(&mut exact), Some(4));
    assert_eq!(exact, [7, 0, 0, 0]);

    let mut buf = [0xffu8; 8];
    assert_eq!(state.write_reply(&mut buf), Some(4));
    assert_eq!(&buf[..4], &[7, 0, 0, 0]);
    assert_eq!(&buf[4..], &[0xff; 4]);

    state.clear_after_full_reset();
    assert_eq!(state.current_action(), RecoveryAction::None);
    assert_eq!(state.encode_reply(), [0, 0, 0, 0]);
    assert_eq!(state.events_observed(), 3);
}

#[test]
fn cache_true_fifo_eviction_survives_invalidate_and_reuse() {
    let mut cache = RmCtrlCache::<3>::new();
    assert_eq!(cache.capacity(), 3);
    assert!(cache.is_empty());

    // Insert A (seq 0), B (seq 1), C (seq 2).
    assert_eq!(cache.insert(0x0b, 256), CacheInsert::Inserted);
    assert_eq!(cache.insert(0x0c, 10), CacheInsert::Inserted);
    assert_eq!(cache.insert(0x10, 4096), CacheInsert::Inserted);
    assert_eq!(cache.len(), 3);

    // Updating B preserves its original FIFO position (seq 1 < C's seq 2).
    assert_eq!(cache.insert(0x0c, 20), CacheInsert::Updated);
    assert_eq!(cache.len(), 3);

    // Invalidate A (slot 0), then insert D (seq 3, reuses slot 0).
    // Active entries by insertion age: B (seq 1) < C (seq 2) < D (seq 3).
    assert!(cache.invalidate(0x0b));
    assert!(!cache.invalidate(0x0b));
    assert_eq!(cache.insert(0x20, 99), CacheInsert::Inserted);
    assert_eq!(cache.len(), 3);

    // Next insert MUST evict B (oldest, seq 1), NOT D (newest, slot 0)!
    assert_eq!(
        cache.insert(0x21, 100),
        CacheInsert::Evicted { key: 0x0c, value: 20 }
    );
    assert_eq!(cache.get(0x0c), None);
    assert_eq!(cache.get(0x10), Some(4096));
    assert_eq!(cache.get(0x20), Some(99));
    assert_eq!(cache.get(0x21), Some(100));

    // Next insert MUST evict C (seq 2).
    assert_eq!(
        cache.insert(0x22, 101),
        CacheInsert::Evicted {
            key: 0x10,
            value: 4096
        }
    );
    assert_eq!(cache.hits(), 3);
    assert_eq!(cache.misses(), 1);

    cache.clear();
    assert!(cache.is_empty());
    assert_eq!(cache.get(0x22), None);
    assert_eq!(cache.misses(), 2);
    cache.reset_stats();
    assert_eq!(cache.hits(), 0);
    assert_eq!(cache.misses(), 0);
}

#[test]
fn cache_capacity_one_and_zero_behave_cleanly() {
    let snap = sample_snapshot();
    let mut one = RmCtrlCache::<1>::new();
    assert_eq!(one.insert(0x10, 111), CacheInsert::Inserted);
    assert_eq!(one.insert(0x10, 222), CacheInsert::Updated);
    assert_eq!(one.get(0x10), Some(222));
    assert_eq!(
        one.insert(0x0b, 384),
        CacheInsert::Evicted {
            key: 0x10,
            value: 222
        }
    );
    assert_eq!(one.len(), 1);
    assert_eq!(one.get(0x10), None);
    assert_eq!(one.get(0x0b), Some(384));

    let mut zero = RmCtrlCache::<0>::new();
    assert_eq!(zero.capacity(), 0);
    assert!(zero.is_empty());
    assert_eq!(zero.insert(0x10, 128), CacheInsert::ZeroCapacity);

    let mut out = [0u32; 1];
    assert_eq!(
        resolve_fb_info(
            RmProfile::R535,
            &snap,
            &mut zero,
            &[FB_INFO_INDEX_HEAP_SIZE],
            &mut out,
        ),
        FbInfoRoute::AnsweredOnCpu {
            written: 1,
            host_hits: 1,
            cache_hits: 0,
        }
    );
    assert_eq!(out, [8 * 1024 * 1024]);

    let mut tax_out = [0x9999; 1];
    assert_eq!(
        resolve_fb_info(
            RmProfile::R535,
            &snap,
            &mut zero,
            &[FB_INFO_INDEX_FB_TAX_SIZE_KB],
            &mut tax_out,
        ),
        FbInfoRoute::ForwardToGsp {
            first_miss_index: FB_INFO_INDEX_FB_TAX_SIZE_KB
        }
    );
    assert_eq!(tax_out, [0x9999]);
}

#[test]
fn profile_upper_bounds_gate_r535_r580_and_r615_plus() {
    let snap = sample_snapshot();
    let mut cache = RmCtrlCache::<8>::new();
    // Pre-populate indices across each profile boundary.
    assert_eq!(cache.insert(0x35, 35), CacheInsert::Inserted);
    assert_eq!(cache.insert(0x36, 36), CacheInsert::Inserted);
    assert_eq!(cache.insert(0x3b, 0x3b), CacheInsert::Inserted);
    assert_eq!(cache.insert(0x3c, 0x3c), CacheInsert::Inserted);
    assert_eq!(cache.insert(0x45, 45), CacheInsert::Inserted);

    let mut out = [0x1234; 1];

    // R535: max 0x35; 0x36..=0x3b MUST forward.
    assert!(is_profile_supported_fb_index(RmProfile::R535, 0x35));
    for idx in 0x36..=0x3b {
        assert!(!is_profile_supported_fb_index(RmProfile::R535, idx));
    }
    assert_eq!(
        resolve_fb_info(RmProfile::R535, &snap, &mut cache, &[0x35], &mut out),
        FbInfoRoute::AnsweredOnCpu {
            written: 1,
            host_hits: 0,
            cache_hits: 1,
        }
    );
    assert_eq!(out, [35]);
    out = [0x1234];
    for idx in [0x36, 0x3b, 0x3c, 0x44, 0x45] {
        assert_eq!(
            resolve_fb_info(RmProfile::R535, &snap, &mut cache, &[idx], &mut out),
            FbInfoRoute::ForwardToGsp {
                first_miss_index: idx
            }
        );
        assert_eq!(out, [0x1234]);
    }

    // R580: max 0x3b; accepts 0x36..=0x3b, forwards 0x3c..=0x45.
    assert!(is_profile_supported_fb_index(RmProfile::R580, 0x36));
    assert!(is_profile_supported_fb_index(RmProfile::R580, 0x3b));
    assert!(!is_profile_supported_fb_index(RmProfile::R580, 0x3c));
    assert_eq!(
        resolve_fb_info(RmProfile::R580, &snap, &mut cache, &[0x3b], &mut out),
        FbInfoRoute::AnsweredOnCpu {
            written: 1,
            host_hits: 0,
            cache_hits: 1,
        }
    );
    assert_eq!(out, [0x3b]);
    out = [0x1234];
    for idx in [0x3c, 0x44, 0x45] {
        assert_eq!(
            resolve_fb_info(RmProfile::R580, &snap, &mut cache, &[idx], &mut out),
            FbInfoRoute::ForwardToGsp {
                first_miss_index: idx
            }
        );
        assert_eq!(out, [0x1234]);
    }

    // R615Plus: max 0x44; accepts 0x3c..=0x44, forwards 0x45..=u32::MAX.
    assert!(is_profile_supported_fb_index(RmProfile::R615Plus, 0x3c));
    assert!(is_profile_supported_fb_index(RmProfile::R615Plus, 0x44));
    assert!(!is_profile_supported_fb_index(RmProfile::R615Plus, 0x45));
    assert!(!is_profile_supported_fb_index(RmProfile::R615Plus, u32::MAX));
    assert_eq!(
        resolve_fb_info(RmProfile::R615Plus, &snap, &mut cache, &[0x3c], &mut out),
        FbInfoRoute::AnsweredOnCpu {
            written: 1,
            host_hits: 0,
            cache_hits: 1,
        }
    );
    assert_eq!(out, [0x3c]);
    out = [0x1234];
    assert_eq!(
        resolve_fb_info(RmProfile::R615Plus, &snap, &mut cache, &[0x45], &mut out),
        FbInfoRoute::ForwardToGsp {
            first_miss_index: 0x45
        }
    );
    assert_eq!(out, [0x1234]);
}
