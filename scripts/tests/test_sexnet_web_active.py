# SPDX-License-Identifier: GPL-3.0-only
"""Compile actual web.rs active() and Slot::pump() bounds with host stubs."""
from pathlib import Path
import subprocess
import tempfile
import unittest
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_restricted_helper_files import function


class SexnetWebActiveBounds(unittest.TestCase):
    def test_actual_active_and_pump_bounds(self):
        source = (ROOT / 'servers/sexnet/src/web.rs').read_text()
        active_fn = function(source, 'pub fn active(')
        pump_fn = function(source, 'fn pump(')
        rust = r'''
const RESOLVE_HOLD_TICKS: u64 = 5_000;
const TLS_PUMP_CHUNK: usize = 16 * 1024;
static mut TLS_RX_CHUNK: [u8; TLS_PUMP_CHUNK] = [0; TLS_PUMP_CHUNK];
#[derive(Clone, Copy, PartialEq, Eq)] struct Identity { pd: u32, task: u32 }
#[derive(Clone, Copy, PartialEq, Eq)] enum OpenState { Opening, Open, PeerClosed, Closed }
#[derive(Clone, Copy, PartialEq, Eq)] enum Stage { Handshake, Ready, Finished }
#[derive(Clone, Copy, PartialEq, Eq)] enum SecurePhase { Connecting, Handshake, Exchange, Done }
struct SecureResolve { phase: SecurePhase }
struct Session { stage: Stage, wire_room: usize, rx_offered: usize, to_emit: Vec<u8> }
impl Session {
    fn stage(&self) -> Stage { self.stage }
    fn wire_room(&self) -> usize { self.wire_room }
    fn wire_waiting(&self) -> usize { self.to_emit.len() }
    fn offer_wire(&mut self, bytes: &[u8]) { self.rx_offered += bytes.len(); }
    fn peer_closed(&mut self) {}
    fn poll(&mut self) {}
    fn take_wire(&mut self, out: &mut [u8]) -> usize {
        let n = self.to_emit.len().min(out.len());
        out[..n].copy_from_slice(&self.to_emit[..n]);
        self.to_emit.drain(..n);
        n
    }
    fn resumed(&self) -> bool { false }
    fn alpn(&self) -> Option<&[u8]> { None }
    fn agreed(&self) -> Option<(u8, u8, u8)> { None }
}
mod sex_pdx {
    #[macro_export] macro_rules! serial_record { ($($t:tt)*) => {}; }
    pub(crate) use serial_record;
}
struct Engine<'a> {
    states: Vec<OpenState>,
    active: Vec<bool>,
    rx: Vec<u8>,
    send_result: Result<usize, ()>,
    _p: core::marker::PhantomData<&'a ()>,
}
impl Engine<'_> {
    fn open_state(&self, i: usize) -> OpenState { self.states[i] }
    fn open_flow_active(&self, i: usize) -> bool { self.active[i] }
    fn open_receive(&mut self, _i: usize, out: &mut [u8]) -> Result<usize, ()> {
        let n = self.rx.len().min(out.len());
        out[..n].copy_from_slice(&self.rx[..n]);
        self.rx.drain(..n);
        Ok(n)
    }
    fn open_send(&mut self, _i: usize, _bytes: &[u8]) -> Result<usize, ()> { self.send_result }
}
struct Slot {
    owner: Option<(Identity, u8)>,
    tls: Option<Session>,
    told: bool,
    last_active_at: Option<u64>,
    tls_started_at: Option<u64>,
    out: Vec<u8>,
    out_at: usize,
    out_len: usize,
}
impl Slot {
    fn empty() -> Self {
        Self { owner: None, tls: None, told: true, last_active_at: None, tls_started_at: None, out: Vec::new(), out_at: 0, out_len: 0 }
    }
''' + pump_fn + r'''
}
struct Service {
    slots: Vec<Slot>,
    resolving: Option<(Identity, u64)>,
    secure_resolve: Option<SecureResolve>,
}
impl Service {
''' + active_fn + r'''
}
fn id() -> Identity { Identity { pd: 12, task: 1 } }
#[test] fn idle_and_unowned_slots_stay_inactive() {
    let mut s = Slot::empty();
    s.owner = Some((id(), 0));
    let svc = Service { slots: vec![Slot::empty(), s], resolving: None, secure_resolve: None };
    let e = Engine { states: vec![OpenState::Closed, OpenState::Open], active: vec![true, false], rx: vec![], send_result: Ok(0), _p: core::marker::PhantomData };
    assert!(!svc.active(&e, 100));
}
#[test] fn unread_rx_grace_expires_after_resolve_hold_ticks() {
    let mut s = Slot::empty();
    s.owner = Some((id(), 0));
    s.last_active_at = Some(100);
    let svc = Service { slots: vec![s], resolving: None, secure_resolve: None };
    let e = Engine { states: vec![OpenState::Open], active: vec![true], rx: vec![], send_result: Ok(0), _p: core::marker::PhantomData };
    assert!(svc.active(&e, 100));
    assert!(svc.active(&e, 100 + RESOLVE_HOLD_TICKS - 1));
    assert!(!svc.active(&e, 100 + RESOLVE_HOLD_TICKS));
}
#[test] fn stalled_tls_handshake_expires_after_resolve_hold_ticks() {
    let mut s = Slot::empty();
    s.owner = Some((id(), 0));
    s.tls = Some(Session { stage: Stage::Handshake, wire_room: 0, rx_offered: 0, to_emit: vec![] });
    s.tls_started_at = Some(50);
    s.last_active_at = Some(50);
    let svc = Service { slots: vec![s], resolving: None, secure_resolve: None };
    let e = Engine { states: vec![OpenState::Open], active: vec![false], rx: vec![], send_result: Ok(0), _p: core::marker::PhantomData };
    assert!(svc.active(&e, 50 + RESOLVE_HOLD_TICKS - 1));
    assert!(!svc.active(&e, 50 + RESOLVE_HOLD_TICKS));
}
#[test] fn closed_tls_out_is_inactive_and_pump_clears_out_on_send_err() {
    let mut s = Slot::empty();
    s.owner = Some((id(), 0));
    s.tls = Some(Session { stage: Stage::Ready, wire_room: 0, rx_offered: 0, to_emit: vec![] });
    s.last_active_at = Some(100);
    s.out = vec![0; 16];
    s.out_at = 0;
    s.out_len = 16;
    let svc = Service { slots: vec![s], resolving: None, secure_resolve: None };
    for closed in [OpenState::PeerClosed, OpenState::Closed] {
        let e = Engine { states: vec![closed], active: vec![false], rx: vec![], send_result: Err(()), _p: core::marker::PhantomData };
        assert!(!svc.active(&e, 100));
    }
    let e_open = Engine { states: vec![OpenState::Open], active: vec![false], rx: vec![], send_result: Ok(0), _p: core::marker::PhantomData };
    assert!(svc.active(&e_open, 100));
    let mut s2 = svc.slots.into_iter().next().unwrap();
    let mut e_err = Engine { states: vec![OpenState::Closed], active: vec![false], rx: vec![], send_result: Err(()), _p: core::marker::PhantomData };
    s2.pump(0, &mut e_err, 200);
    assert_eq!((s2.out_at, s2.out_len), (0, 0));
    assert_eq!(s2.last_active_at, Some(100), "send error must not refresh last_active_at");
    // Ok(0) backpressure must also not refresh last_active_at.
    s2.out_len = 8;
    let mut e_zero = Engine { states: vec![OpenState::Open], active: vec![false], rx: vec![], send_result: Ok(0), _p: core::marker::PhantomData };
    s2.pump(0, &mut e_zero, 300);
    assert_eq!(s2.last_active_at, Some(100));
    // Progress (>0 bytes sent) refreshes last_active_at.
    let mut e_ok = Engine { states: vec![OpenState::Open], active: vec![false], rx: vec![], send_result: Ok(8), _p: core::marker::PhantomData };
    s2.pump(0, &mut e_ok, 400);
    assert_eq!(s2.last_active_at, Some(400));
}
#[test] fn secure_and_plain_resolve_respect_done_and_resolve_hold_ticks() {
    let e = Engine { states: vec![], active: vec![], rx: vec![], send_result: Ok(0), _p: core::marker::PhantomData };
    let plain = Service { slots: vec![], resolving: Some((id(), 10)), secure_resolve: None };
    assert!(plain.active(&e, 10 + RESOLVE_HOLD_TICKS - 1));
    assert!(!plain.active(&e, 10 + RESOLVE_HOLD_TICKS));

    let sec_live = Service { slots: vec![], resolving: Some((id(), 10)), secure_resolve: Some(SecureResolve { phase: SecurePhase::Handshake }) };
    assert!(sec_live.active(&e, 10 + RESOLVE_HOLD_TICKS - 1));
    assert!(!sec_live.active(&e, 10 + RESOLVE_HOLD_TICKS));

    let sec_done = Service { slots: vec![], resolving: Some((id(), 10)), secure_resolve: Some(SecureResolve { phase: SecurePhase::Done }) };
    assert!(!sec_done.active(&e, 10));

    let sec_orphan = Service { slots: vec![], resolving: None, secure_resolve: Some(SecureResolve { phase: SecurePhase::Exchange }) };
    assert!(!sec_orphan.active(&e, 10));
}
#[test] fn pump_lazily_allocates_out_only_when_wire_waiting() {
    let mut s = Slot::empty();
    s.owner = Some((id(), 0));
    s.tls = Some(Session { stage: Stage::Ready, wire_room: 0, rx_offered: 0, to_emit: vec![] });
    let mut e = Engine { states: vec![OpenState::Open], active: vec![false], rx: vec![], send_result: Ok(4), _p: core::marker::PhantomData };
    s.pump(0, &mut e, 100);
    assert!(s.out.is_empty(), "idle pump must not allocate out buffer");
    assert_eq!(s.last_active_at, None);
    s.tls.as_mut().unwrap().to_emit.extend_from_slice(&[1, 2, 3, 4]);
    s.pump(0, &mut e, 200);
    assert_eq!(s.out.len(), TLS_PUMP_CHUNK);
    assert_eq!((s.out_at, s.out_len), (4, 4));
    assert_eq!(s.last_active_at, Some(200));
}
'''
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'web_active.rs'
            path.write_text(rust)
            binary = Path(d) / 'tests'
            for cmd in (['rustc', '--edition=2021', '--test', str(path), '-o', str(binary)], [str(binary), '--test-threads=1']):
                res = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)


if __name__ == '__main__':
    unittest.main()
