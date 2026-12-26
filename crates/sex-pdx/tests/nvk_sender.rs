// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The GPU service's sender rule: programs make every NVK v3 call, Spindle only
//! the read-only telemetry call and the forced-reset test, every other sender none.

use sex_pdx::app_catalog::{App, INCARNATIONS};
use sex_pdx::nvidia_gpu::v3::{pd_may, sender_may, Call};

fn every_call() -> [Call; 17] {
    [
        Call::Open,
        Call::Close { epoch: 1 },
        Call::CtxCreate { epoch: 1, engines: 16 },
        Call::CtxPage { context: 1, which: 0 },
        Call::CtxDestroy { context: 1 },
        Call::Kick { context: 1 },
        Call::KickQuiet { context: 1 },
        Call::WaitPoint { context: 1, point: 1 },
        Call::MemPin { epoch: 1, address: 0x1000, pages: 1 },
        Call::MemUnpin { epoch: 1, object: 1 },
        Call::Timestamp { epoch: 1 },
        Call::VramAlloc { epoch: 1, pages: 1 },
        Call::VramFree { epoch: 1, object: 1 },
        Call::VramUsed { epoch: 1 },
        Call::Telemetry { epoch: 0 },
        Call::Telemetry { epoch: 1 },
        Call::Reset { magic: sex_pdx::nvidia_gpu::v3::RESET_FORCED },
    ]
}

#[test]
fn spindle_reaches_only_telemetry_and_reset() {
    for call in every_call() {
        let spindle = matches!(call, Call::Telemetry { .. } | Call::Reset { .. });
        assert_eq!(sender_may(&call, App::Spindle), spindle, "{call:?}");
        assert!(sender_may(&call, App::Program), "{call:?}");
        assert!(!sender_may(&call, App::Quil) && !sender_may(&call, App::Browser), "{call:?}");
    }
}

#[test]
fn every_spindle_incarnation_is_held_to_telemetry_by_its_domain() {
    let spindles: Vec<_> = INCARNATIONS.iter().filter(|i| i.app == App::Spindle).collect();
    assert!(!spindles.is_empty());
    for row in spindles {
        assert!(pd_may(&Call::Telemetry { epoch: 0 }, row.target));
        assert!(!pd_may(&Call::Open, row.target));
        assert!(!pd_may(&Call::MemPin { epoch: 1, address: 0x1000, pages: 1 }, row.target));
    }
    for row in INCARNATIONS.iter().filter(|i| i.app == App::Program) {
        assert!(pd_may(&Call::Open, row.target));
    }
    // A domain that is no app incarnation (a service) is refused.
    assert!(!pd_may(&Call::Telemetry { epoch: 0 }, 53));
}
