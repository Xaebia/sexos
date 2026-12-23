// SPDX-License-Identifier: GPL-3.0-only
//! Host tests for stale-epoch rejection, `PEER_RESTARTED` detection, and
//! automatic client reconnect (`crates/sex-pdx/src/ipc_recv.rs`).

use core::cell::Cell;
use sex_pdx::crash_log::{PeerLife, PeerState, INVALID, PEER_RESTARTED, RETRY};
use sex_pdx::ipc_recv::{
    is_peer_restarted, retry_on_peer_restart_with, AttemptOutcome, ReconnectError,
};
use sex_pdx::PdxMessage;

#[test]
fn peer_state_decode_rejects_zero_epoch_and_unknown_life() {
    assert_eq!(PeerState::decode(0, 1), Err(INVALID));
    assert_eq!(PeerState::decode(1, 0), Err(INVALID));
    assert_eq!(PeerState::decode(1, 8), Err(INVALID));
    let live = PeerState::decode(3, 1).unwrap();
    assert_eq!(live.epoch, 3);
    assert_eq!(live.life, PeerLife::Live);
    assert!(live.live());
    let gave_up = PeerState::decode(4, 6).unwrap();
    assert_eq!(gave_up.life, PeerLife::GaveUp);
    assert!(!gave_up.live());
}

#[test]
fn detects_kernel_synthesized_peer_restarted_from_expected_pd() {
    let msg = PdxMessage {
        type_id: 1,
        arg0: PEER_RESTARTED,
        arg1: 0,
        arg2: 0,
        caller_pd: 2,
        caller_task: 0,
    };
    assert!(is_peer_restarted(&msg, 2));
    assert!(!is_peer_restarted(&msg, 5));
    let normal = PdxMessage { type_id: 1, arg0: 0, ..msg };
    assert!(!is_peer_restarted(&normal, 2));
}

#[test]
fn reconnect_survives_backpressure_and_multi_round_restarts() {
    let tick = Cell::new(100u64);
    let epoch = Cell::new(1u64);
    let life = Cell::new(PeerLife::Live);
    let calls = Cell::new(0u32);

    let res: Result<u64, ReconnectError<u64>> = retry_on_peer_restart_with(
        4,
        5_000,
        || Ok(PeerState { epoch: epoch.get(), life: life.get() }),
        || tick.get(),
        || tick.set(tick.get() + 10),
        || {
            let c = calls.get();
            calls.set(c + 1);
            match c {
                // Transient backpressure while Live at epoch 1 (must NOT consume retry budget).
                0..=5 => AttemptOutcome::NotReady,
                // Mid-request restart of peer -> bumps epoch to 2.
                6 => {
                    epoch.set(2);
                    AttemptOutcome::PeerRestarted
                }
                // Second restart while down -> Ending then Live at epoch 3.
                7 => {
                    life.set(PeerLife::Ending);
                    AttemptOutcome::NotReady
                }
                8 => {
                    life.set(PeerLife::Live);
                    epoch.set(3);
                    AttemptOutcome::Done(42)
                }
                _ => AttemptOutcome::Failed(99),
            }
        },
    );
    assert_eq!(res, Ok(42));
    assert_eq!(epoch.get(), 3);
}

#[test]
fn reconnect_fails_closed_when_peer_gives_up_or_snapshot_contended_past_deadline() {
    let err: Result<(), ReconnectError<u64>> = retry_on_peer_restart_with(
        4,
        1_000,
        || Ok(PeerState { epoch: 9, life: PeerLife::GaveUp }),
        || 0,
        || {},
        || AttemptOutcome::PeerRestarted,
    );
    assert_eq!(err, Err(ReconnectError::GaveUp));

    let tick = Cell::new(0u64);
    let err2: Result<(), ReconnectError<u64>> = retry_on_peer_restart_with(
        4,
        50,
        || Err(RETRY),
        || tick.get(),
        || tick.set(tick.get() + 20),
        || AttemptOutcome::NotReady,
    );
    assert_eq!(err2, Err(ReconnectError::Exhausted));
}
