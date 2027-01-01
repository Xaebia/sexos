// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]`, zero-heap shadow-state IPC coalescer for SilkBar -> SexDisplay.
//!
//! Eliminates redundant `OP_SILKBAR_UPDATE` Ring-3 -> Ring-0 -> Ring-3 PDX calls
//! (each of which triggers a `sexdisplay` top-strip redraw) by tracking the last
//! acknowledged display state in compact bitmasks/registers:
//! - Workspace active switch: sends only changed bits (`O(popcount(diff))` <= 2
//!   instead of 9; 0 on repeated active click).
//! - Workspace urgent / focus sync: sends only changed bits (`0..=2` instead of 9;
//!   0 at boot because `DEFAULT_SILK_BAR` starts with all workspaces non-urgent).
//! - Bell presence: suppresses identical `(total, redacted, flags)` updates and
//!   prevents steady-state 2-second redraw storms when SexBell is unreachable.
//! - Status chip kinds & selected options: suppresses unchanged updates and only
//!   commits shadow state when `send_update_status(...) == 0` (drop-resilient).
//!
//! Host-testable directly with:
//! `rustc --edition=2021 --test servers/silkbar/src/update_cache.rs -o /tmp/update_cache_test && /tmp/update_cache_test`

#![allow(dead_code)]

/// Must match `silkbar_model::SILKBAR_WORKSPACE_COUNT`.
pub const WORKSPACE_COUNT: usize = 9;
/// Must match `silkbar_model::SILKBAR_CHIP_COUNT`.
pub const CHIP_COUNT: usize = 4;

const ALL_WS_MASK: u16 = (1u16 << WORKSPACE_COUNT) - 1;

/// Default chip kinds matching `silkbar_model::DEFAULT_SILK_BAR.chips`:
/// `[Net (0), Wifi (1), Battery (2), Clock (3)]`.
const DEFAULT_CHIP_KINDS: [u8; CHIP_COUNT] = [0, 1, 2, 3];

/// Shadow cache of the last acknowledged SilkBar state on `sexdisplay`.
///
/// Every `send` closure returns the PDX call status (`0` = accepted, nonzero =
/// dropped/deferred). Shadow state is mutated **only** when `status == 0`, so
/// transient queue-full or `ERR_CAP_INVALID` drops are retried automatically.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UpdateCache {
    /// Bit `i` = workspace `i` active state as last acknowledged by `sexdisplay`.
    ws_active_mask: u16,
    /// Bit `i` = whether workspace `i` active state has been acknowledged at least once.
    ws_active_known: u16,
    /// Bit `i` = workspace `i` urgent state as last acknowledged by `sexdisplay`.
    /// Initialized to `0`, matching `DEFAULT_SILK_BAR` (all workspaces non-urgent).
    ws_urgent_mask: u16,
    /// Last acknowledged `SetSelectedOptions` mask (matches `DEFAULT_SILK_BAR`: 0).
    selected_options: u32,
    /// Last acknowledged packed `SetBellPresence` word (matches `DEFAULT_SILK_BAR`: 0).
    bell_presence: u32,
    /// Last acknowledged `ChipKind` discriminant per chip slot (matches `DEFAULT_SILK_BAR`).
    chip_kinds: [u8; CHIP_COUNT],
    /// Telemetry counters for diagnostics and host verification.
    sent_count: u64,
    suppressed_count: u64,
}

impl UpdateCache {
    /// Construct a fresh shadow cache synchronized with `DEFAULT_SILK_BAR`.
    pub const fn new() -> Self {
        Self {
            ws_active_mask: 0,
            ws_active_known: 0,
            ws_urgent_mask: 0,
            selected_options: 0,
            bell_presence: 0,
            chip_kinds: DEFAULT_CHIP_KINDS,
            sent_count: 0,
            suppressed_count: 0,
        }
    }

    #[inline]
    pub const fn sent_count(&self) -> u64 {
        self.sent_count
    }

    #[inline]
    pub const fn suppressed_count(&self) -> u64 {
        self.suppressed_count
    }

    /// Record an acknowledged deferred boot-init update (`UpdateKind::SetWorkspaceActive == 0`).
    #[inline]
    pub fn note_init_update(&mut self, kind: u32, index: u8, a: u32) {
        if kind == 0 && (index as usize) < WORKSPACE_COUNT {
            let bit = 1u16 << index;
            self.ws_active_known |= bit;
            if a != 0 {
                self.ws_active_mask |= bit;
            } else {
                self.ws_active_mask &= !bit;
            }
        }
    }

    /// Synchronize active workspace `active_ws` using only changed `SetWorkspaceActive`
    /// updates (`0..=2` IPCs after boot init instead of 9).
    ///
    /// Returns `true` if every required update succeeded (`status == 0`).
    pub fn sync_workspace_active<F>(&mut self, active_ws: u8, mut send: F) -> bool
    where
        F: FnMut(u8, u32) -> u64,
    {
        let target: u16 = if (active_ws as usize) < WORKSPACE_COUNT {
            1u16 << active_ws
        } else {
            0
        };
        let mut dirty = ((!self.ws_active_known) & ALL_WS_MASK) | (self.ws_active_mask ^ target);
        let needed = dirty.count_ones() as u64;
        self.suppressed_count = self
            .suppressed_count
            .wrapping_add((WORKSPACE_COUNT as u64).saturating_sub(needed));

        let mut all_ok = true;
        while dirty != 0 {
            let idx = dirty.trailing_zeros() as u8;
            let bit = 1u16 << idx;
            dirty &= dirty - 1;
            let val = if (target & bit) != 0 { 1u32 } else { 0u32 };
            self.sent_count = self.sent_count.wrapping_add(1);
            if send(idx, val) == 0 {
                self.ws_active_known |= bit;
                if val != 0 {
                    self.ws_active_mask |= bit;
                } else {
                    self.ws_active_mask &= !bit;
                }
            } else {
                all_ok = false;
            }
        }
        all_ok
    }

    /// Synchronize urgent workspace highlight (`None` = clear all, `Some(ws)` = single urgent).
    /// Emits only changed `SetWorkspaceUrgent` bits (`0..=2` IPCs instead of 9).
    ///
    /// Returns `true` if every required update succeeded (`status == 0`).
    pub fn sync_workspace_urgent<F>(&mut self, urgent_ws: Option<u8>, mut send: F) -> bool
    where
        F: FnMut(u8, u32) -> u64,
    {
        let target: u16 = match urgent_ws {
            Some(ws) if (ws as usize) < WORKSPACE_COUNT => 1u16 << ws,
            _ => 0,
        };
        let mut dirty = self.ws_urgent_mask ^ target;
        let needed = dirty.count_ones() as u64;
        self.suppressed_count = self
            .suppressed_count
            .wrapping_add((WORKSPACE_COUNT as u64).saturating_sub(needed));

        let mut all_ok = true;
        while dirty != 0 {
            let idx = dirty.trailing_zeros() as u8;
            let bit = 1u16 << idx;
            dirty &= dirty - 1;
            let val = if (target & bit) != 0 { 1u32 } else { 0u32 };
            self.sent_count = self.sent_count.wrapping_add(1);
            if send(idx, val) == 0 {
                self.ws_urgent_mask ^= bit;
            } else {
                all_ok = false;
            }
        }
        all_ok
    }

    /// Send `SetSelectedOptions` only if `mask` differs from the last acknowledged mask.
    /// Returns `true` when an IPC send was attempted (for `[silkbar.selected.options.forward]`).
    #[inline]
    pub fn send_selected_options_if_changed<F>(&mut self, mask: u32, mut send: F) -> bool
    where
        F: FnMut(u32) -> u64,
    {
        if mask == self.selected_options {
            self.suppressed_count = self.suppressed_count.wrapping_add(1);
            return false;
        }
        self.sent_count = self.sent_count.wrapping_add(1);
        if send(mask) == 0 {
            self.selected_options = mask;
        }
        true
    }

    /// Send `SetBellPresence` only if `packed` differs from the last acknowledged value.
    /// Returns `true` when an IPC send was attempted.
    #[inline]
    pub fn send_bell_presence_if_changed<F>(&mut self, packed: u32, mut send: F) -> bool
    where
        F: FnMut(u32) -> u64,
    {
        if packed == self.bell_presence {
            self.suppressed_count = self.suppressed_count.wrapping_add(1);
            return false;
        }
        self.sent_count = self.sent_count.wrapping_add(1);
        if send(packed) == 0 {
            self.bell_presence = packed;
        }
        true
    }

    /// Send `SetChipKind` only if `slot`'s kind differs from the last acknowledged kind.
    /// Returns `true` when an IPC send was attempted.
    #[inline]
    pub fn send_chip_kind_if_changed<F>(&mut self, slot: u8, kind: u32, mut send: F) -> bool
    where
        F: FnMut(u8, u32) -> u64,
    {
        let idx = slot as usize;
        if idx < CHIP_COUNT && kind <= u8::MAX as u32 && self.chip_kinds[idx] == kind as u8 {
            self.suppressed_count = self.suppressed_count.wrapping_add(1);
            return false;
        }
        self.sent_count = self.sent_count.wrapping_add(1);
        if send(slot, kind) == 0 && idx < CHIP_COUNT && kind <= u8::MAX as u32 {
            self.chip_kinds[idx] = kind as u8;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seed_default_init(cache: &mut UpdateCache) {
        for i in 0..WORKSPACE_COUNT as u8 {
            cache.note_init_update(0, i, if i == 2 { 1 } else { 0 });
        }
    }

    #[test]
    fn workspace_active_emits_only_diff_bits_and_suppresses_repeats() {
        let mut cache = UpdateCache::new();
        seed_default_init(&mut cache);

        // Re-selecting already active workspace 2 sends 0 IPCs (9 suppressed).
        let mut sent = Vec::new();
        assert!(cache.sync_workspace_active(2, |idx, val| {
            sent.push((idx, val));
            0
        }));
        assert!(sent.is_empty());
        assert_eq!(cache.suppressed_count(), 9);

        // Switching 2 -> 5 sends exactly 2 IPCs: (2, 0) and (5, 1).
        assert!(cache.sync_workspace_active(5, |idx, val| {
            sent.push((idx, val));
            0
        }));
        assert_eq!(sent, vec![(2, 0), (5, 1)]);
        assert_eq!(cache.sent_count(), 2);

        // Out-of-bounds index clears only currently active workspace 5 (1 IPC).
        sent.clear();
        assert!(cache.sync_workspace_active(99, |idx, val| {
            sent.push((idx, val));
            0
        }));
        assert_eq!(sent, vec![(5, 0)]);
    }

    #[test]
    fn workspace_active_retries_dropped_updates_without_desync() {
        let mut cache = UpdateCache::new();
        seed_default_init(&mut cache);

        // Simulate IPC drop on workspace 4 while workspace 2 succeeds.
        let mut calls = Vec::new();
        let ok = cache.sync_workspace_active(4, |idx, val| {
            calls.push((idx, val));
            if idx == 4 { 0xDEAD } else { 0 }
        });
        assert!(!ok);
        assert_eq!(calls, vec![(2, 0), (4, 1)]);

        // Retry workspace 4: workspace 2 was already committed, so only (4, 1) is sent.
        calls.clear();
        assert!(cache.sync_workspace_active(4, |idx, val| {
            calls.push((idx, val));
            0
        }));
        assert_eq!(calls, vec![(4, 1)]);
    }

    #[test]
    fn workspace_urgent_eliminates_boot_storm_and_emits_only_diff() {
        let mut cache = UpdateCache::new();
        let mut sent = Vec::new();

        // Boot focus_state=0 -> None: 0 IPCs (was 9).
        assert!(cache.sync_workspace_urgent(None, |idx, val| {
            sent.push((idx, val));
            0
        }));
        assert!(sent.is_empty());

        // Focus shell -> ws 0 urgent: 1 IPC (was 9).
        assert!(cache.sync_workspace_urgent(Some(0), |idx, val| {
            sent.push((idx, val));
            0
        }));
        assert_eq!(sent, vec![(0, 1)]);

        // Focus app -> ws 1 urgent: 2 IPCs (was 9).
        sent.clear();
        assert!(cache.sync_workspace_urgent(Some(1), |idx, val| {
            sent.push((idx, val));
            0
        }));
        assert_eq!(sent, vec![(0, 0), (1, 1)]);

        // Transient drop keeps dirty bit until retry succeeds.
        sent.clear();
        assert!(!cache.sync_workspace_urgent(None, |idx, val| {
            sent.push((idx, val));
            1 // drop
        }));
        assert_eq!(sent, vec![(1, 0)]);
        sent.clear();
        assert!(cache.sync_workspace_urgent(None, |idx, val| {
            sent.push((idx, val));
            0
        }));
        assert_eq!(sent, vec![(1, 0)]);
    }

    #[test]
    fn bell_presence_and_chip_kind_and_options_suppress_unchanged() {
        let mut cache = UpdateCache::new();
        let mut bell_calls = 0usize;

        // Default bell_state is 0; fallback 0 sends 0 IPCs.
        assert!(!cache.send_bell_presence_if_changed(0, |_| {
            bell_calls += 1;
            0
        }));
        assert_eq!(bell_calls, 0);

        // First real Bell reply (flags=1, total=0 -> 0x0001_0000) sends once.
        let avail_empty = 1u32 << 16;
        assert!(cache.send_bell_presence_if_changed(avail_empty, |_| {
            bell_calls += 1;
            0
        }));
        assert_eq!(bell_calls, 1);

        // Repeated identical Bell reply suppresses IPC.
        assert!(!cache.send_bell_presence_if_changed(avail_empty, |_| {
            bell_calls += 1;
            0
        }));
        assert_eq!(bell_calls, 1);

        // New notification (total=2) sends.
        let avail_two = 2u32 | (1u32 << 16);
        assert!(cache.send_bell_presence_if_changed(avail_two, |_| {
            bell_calls += 1;
            0
        }));
        assert_eq!(bell_calls, 2);

        // Default chips [Net(0), Wifi(1), Battery(2), Clock(3)]: unchanged sends skipped.
        let mut chip_calls = Vec::new();
        assert!(!cache.send_chip_kind_if_changed(0, 0, |s, k| { chip_calls.push((s, k)); 0 }));
        assert!(!cache.send_chip_kind_if_changed(1, 1, |s, k| { chip_calls.push((s, k)); 0 }));
        assert!(!cache.send_chip_kind_if_changed(2, 2, |s, k| { chip_calls.push((s, k)); 0 }));
        assert!(cache.send_chip_kind_if_changed(0, 1, |s, k| { chip_calls.push((s, k)); 0 }));
        assert_eq!(chip_calls, vec![(0, 1)]);

        // Selected options: drop does not latch; retry sends and latches.
        let mut opt_calls = 0usize;
        assert!(cache.send_selected_options_if_changed(0x5, |_| { opt_calls += 1; 7 }));
        assert!(cache.send_selected_options_if_changed(0x5, |_| { opt_calls += 1; 0 }));
        assert!(!cache.send_selected_options_if_changed(0x5, |_| { opt_calls += 1; 0 }));
        assert_eq!(opt_calls, 2);
    }

    #[test]
    fn desktop_session_ipc_parity_and_reduction() {
        let mut cache = UpdateCache::new();
        seed_default_init(&mut cache);

        let mut model_ws_active = [false; WORKSPACE_COUNT];
        model_ws_active[2] = true;
        let mut model_ws_urgent = [false; WORKSPACE_COUNT];
        let mut model_bell = 0u32;
        let mut model_chips = DEFAULT_CHIP_KINDS;

        let mut naive_ipcs = 0usize;

        // 100 workspace switches + repeated clicks
        let ws_seq = [2u8, 2, 0, 0, 1, 2, 3, 3, 4, 8, 8, 2];
        for _ in 0..10 {
            for &ws in &ws_seq {
                naive_ipcs += WORKSPACE_COUNT;
                cache.sync_workspace_active(ws, |idx, val| {
                    model_ws_active[idx as usize] = val != 0;
                    0
                });
                for i in 0..WORKSPACE_COUNT {
                    assert_eq!(model_ws_active[i], i == ws as usize);
                }
            }
        }

        // 40 focus transitions
        let focus_seq = [None, Some(0u8), Some(1), Some(1), Some(2), None, None, Some(0)];
        for _ in 0..5 {
            for &u in &focus_seq {
                naive_ipcs += WORKSPACE_COUNT;
                cache.sync_workspace_urgent(u, |idx, val| {
                    model_ws_urgent[idx as usize] = val != 0;
                    0
                });
                for i in 0..WORKSPACE_COUNT {
                    assert_eq!(model_ws_urgent[i], u == Some(i as u8));
                }
            }
        }

        // 60 bell polls (mostly unchanged)
        for tick in 0..60u32 {
            naive_ipcs += 1;
            let packed = if tick < 30 { 1 << 16 } else { (1 << 16) | 2 };
            cache.send_bell_presence_if_changed(packed, |val| {
                model_bell = val;
                0
            });
            assert_eq!(model_bell, packed);
        }

        // 16 chip-stub phases (4 full cycles)
        let mut chip0_net = true;
        for phase in 0..16u8 {
            match phase & 3 {
                0 => {
                    naive_ipcs += 2;
                    let k0 = if chip0_net { 0 } else { 1 };
                    cache.send_chip_kind_if_changed(0, k0, |s, k| { model_chips[s as usize] = k as u8; 0 });
                    cache.send_chip_kind_if_changed(1, 1, |s, k| { model_chips[s as usize] = k as u8; 0 });
                    assert_eq!(model_chips[0], k0 as u8);
                    assert_eq!(model_chips[1], 1);
                    chip0_net = !chip0_net;
                }
                1 => {
                    naive_ipcs += 1;
                    cache.send_chip_kind_if_changed(2, 2, |s, k| { model_chips[s as usize] = k as u8; 0 });
                    assert_eq!(model_chips[2], 2);
                }
                2 => {
                    naive_ipcs += 1;
                    cache.send_chip_kind_if_changed(3, 0, |s, k| { model_chips[s as usize] = k as u8; 0 });
                    assert_eq!(model_chips[3], 0);
                }
                _ => {
                    naive_ipcs += 1;
                    cache.send_chip_kind_if_changed(3, 2, |s, k| { model_chips[s as usize] = k as u8; 0 });
                    assert_eq!(model_chips[3], 2);
                }
            }
        }

        // Huge IPC reduction (> 5x fewer IPCs) with 100% state parity!
        assert!(cache.sent_count() * 5 < naive_ipcs as u64);
        assert_eq!(cache.sent_count() + cache.suppressed_count(), naive_ipcs as u64);
    }
}
