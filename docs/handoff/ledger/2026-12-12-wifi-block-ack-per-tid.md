# Wi-Fi: one block-ack session per TID, not one in all (2026-12-12)

## Why

x17 image 384 on 5 GHz (Midnight1, channel 36, Wi-Fi 6, 80 MHz) during a
download: `tid_in=[18639, 0, 1, 0, 0, 0, 53, 0]` but the only block-ack session
was `ba tid=6 ... passed=52`. sex-wifi held one session at a time and declined
every other TID. The AP asked for TID 6 first (a few voice-class frames), so the
TID 0 request that carried the download was declined and every best-effort frame
came unaggregated: one channel access and one ACK per 1.5 KB frame. That caps a
download at a few MB/s whatever the PHY rate.

## What changed

- `crates/sex-wifi/src/ba.rs`: `SESSIONS = 4` receive sessions at once, one per
  TID, as iwlwifi (`iwl_mvm_sta_rx_agg`) keeps one per TID (it allows up to
  `IWL_MAX_BAID`). Four covers the four access categories.
- `crates/sex-wifi/src/link.rs`: `Link::ba` is `[Option<Session>; SESSIONS]`;
  `poll_with` takes `&mut [Slots; SESSIONS]` (session n holds frames in slots n).
  Frames, FRAME_RELEASE/BAR releases, the stuck-window timer and DELBA all work
  per session. ADDBA requests wait per TID (two in one poll no longer overwrite
  each other) and are answered TID 0 and 3 first. `Link::session_of(tid)` and
  `Link::sessions()` for callers. `BaStep::Remove` names its TID.
- `servers/sexnet/src/wifi.rs`: four windows of slots (about 290 KB more static);
  `[wifi.link.now4]` prints one line per session; `[wifi.ba]` prints
  `open=N tids=0xMM` (bit per TID) in place of one tid/window.
- Test `x17_reorders_a_block_ack_session`: a TID 6 session after TID 0 is
  accepted, a fifth is declined, a DELBA ends only its own TID.

## Proof on the x17

`scripts/x17/checks/pr-N.toml`: `wifi` after a 100 MB fetch shows a TID 0
session (`tids=` with bit 0) and the `Saved N bytes in T ms` speed.
No ABI change; no kernel-mode code.

## Second fix: duplicates no longer switch reordering off

x17 v420 (master f4188c5c9), 100 MiB LAN fetch, 4055 KiB/s: the TID 0 session
was up, but `tests: ba=off ... ba_gave_up=1`, `in_a_row=14`, `dropped=36`,
`dup_flagged=37`, `replay_dup=171`. `Session::frame` counted firmware
duplicates (the AP retrying an A-MPDU whose block ack it missed, which is
normal) toward the give-up count of 16, and giving up set `ba_bypass` for the
rest of the boot. From then on frames went up unordered and TCP saw the
reordering as loss.

- `ba::Session::frame`: only frames the firmware marks old count; duplicates
  are dropped without counting (as `iwl_mvm_reorder` drops them).
- `BA_GIVE_UP_DROPS` = 128 old frames in a row (Linux: 10 A-MPDUs with old
  frames, `IWL_MVM_AMPDU_CONSEC_DROPS_DELBA`).
- Giving up no longer bypasses reordering for the boot: the session is removed
  from the firmware and `ba::delba` (recipient, reason 1, as mac80211) tells
  the AP, which sets up a fresh session. `ba_bypass` is only the field-test knob.
- Test `block_ack_duplicates_do_not_end_a_session`.
