// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
use sex_gpu_nv::{
    display_vram::{DisplayVram, LG_ORACLE_MODESET_ADDR, LG_ORACLE_STARTUP_ADDR},
    layout::Range,
    rm::{StaticInfo, STATIC_INFO_SIZE},
};

fn host_region() -> StaticInfo {
    let mut raw = [0u8; STATIC_INFO_SIZE];
    raw[840..844].copy_from_slice(&1u32.to_le_bytes());
    raw[848..856].copy_from_slice(&0x208_0000u64.to_le_bytes());
    raw[856..864].copy_from_slice(&0x1f28d_ffffu64.to_le_bytes());
    raw[848 + 28] = 1; // compressed
    raw[848 + 29] = 1; // ISO
    raw[1752..1760].copy_from_slice(&0x2_0000_0000u64.to_le_bytes());
    StaticInfo::parse(&raw).unwrap()
}

#[test]
fn exact_lg_4k_and_1080p_surfaces_remain_disjoint_and_retained() {
    let info = host_region();
    let mut owner = DisplayVram::default();
    let low_guard = [Range { addr: 0x208_0000, size: 0x1_0000 }];
    owner.reserve_instance_at(&info, info.fb_length, Some(&low_guard),
        0x1_f262_0000).unwrap();
    let layout = owner.reserve_lg_oracle_two_scanouts(&info, info.fb_length,
        Some(&low_guard)).unwrap();
    assert_eq!(layout.startup_4k, Range { addr: LG_ORACLE_STARTUP_ADDR,
        size: 0x1fb_0000 });
    assert_eq!(layout.modeset_1080, Range { addr: LG_ORACLE_MODESET_ADDR,
        size: 0x7f_0000 });
    assert!(layout.startup_4k.end() <= layout.modeset_1080.addr);
    assert_eq!(owner.lg_startup_layout(),
        Some((layout.startup_4k, 15_360, 3840, 2160)));
    assert!(owner.lg_startup_image(1).is_err()); // not yet staged
    assert!(owner.reserve_lg_oracle_two_scanouts(&info, info.fb_length,
        Some(&low_guard)).is_err());
    let sync = owner.reserve_sync_page(&info, info.fb_length, Some(&low_guard))
        .unwrap().extent();
    assert!(sync.end() <= layout.startup_4k.addr || sync.addr >= layout.startup_4k.end());
    assert!(sync.end() <= layout.modeset_1080.addr || sync.addr >= layout.modeset_1080.end());
}

#[test]
fn exact_pair_rejection_is_atomic() {
    let info = host_region();
    for live in [
        None,
        Some(vec![Range { addr: LG_ORACLE_STARTUP_ADDR, size: 4096 }]),
        Some(vec![Range { addr: LG_ORACLE_MODESET_ADDR, size: 4096 }]),
        Some(vec![Range { addr: 0, size: 0 }]),
        Some(vec![Range { addr: u64::MAX, size: 2 }]),
    ] {
        let mut owner = DisplayVram::default();
        let live_ref = live.as_deref();
        assert!(owner.reserve_lg_oracle_two_scanouts(&info, info.fb_length,
            live_ref).is_err());
        assert_eq!(owner.lg_startup_layout(), None);
        // The normal one-surface path remains usable after any rejected pair.
        assert!(owner.reserve_linear_scanout(&info, info.fb_length, Some(&[]),
            1920, 1080).is_ok());
    }
    let mut owner = DisplayVram::default();
    assert!(owner.reserve_lg_oracle_two_scanouts(&info, LG_ORACLE_MODESET_ADDR,
        Some(&[])).is_err());
    assert_eq!(owner.lg_startup_layout(), None);
}
