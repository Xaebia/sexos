// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Exhaustive fault-injection, LIFO nesting, and `--release` micro-benchmark suite
//! for [`denim::world_tx::WorldTxCoordinator`].

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

use denim::world_tx::{
    Domain, DomainError, EpochId, EpochParticipant, FaultTelemetry, MAX_DEPTH, TxError, TxState,
    WorldTxCoordinator,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Fork,
    Prepare,
    Commit,
    Rollback,
}

#[derive(Clone)]
struct SharedLog {
    events: Rc<RefCell<Vec<(Domain, Op, EpochId)>>>,
}

impl SharedLog {
    fn new() -> Self {
        Self {
            events: Rc::new(RefCell::new(Vec::new())),
        }
    }

    fn push(&self, domain: Domain, op: Op, epoch_id: EpochId) {
        self.events.borrow_mut().push((domain, op, epoch_id));
    }

    fn take(&self) -> Vec<(Domain, Op, EpochId)> {
        core::mem::take(&mut *self.events.borrow_mut())
    }
}

struct MockDomain {
    domain: Domain,
    log: SharedLog,
    active_forks: Vec<EpochId>,
    committed_epochs: Vec<EpochId>,
    state_value: u64,
    saved_stack: Vec<(EpochId, u64)>,
    fail_fork: Option<DomainError>,
    fail_prepare: Option<DomainError>,
    fail_commit: Option<DomainError>,
    fail_rollback: Option<DomainError>,
}

impl MockDomain {
    fn new(domain: Domain, log: SharedLog, initial_value: u64) -> Self {
        Self {
            domain,
            log,
            active_forks: Vec::new(),
            committed_epochs: Vec::new(),
            state_value: initial_value,
            saved_stack: Vec::new(),
            fail_fork: None,
            fail_prepare: None,
            fail_commit: None,
            fail_rollback: None,
        }
    }
}

impl EpochParticipant for MockDomain {
    fn branch_epoch(&mut self, epoch_id: EpochId) -> Result<(), DomainError> {
        self.log.push(self.domain, Op::Fork, epoch_id);
        if let Some(err) = self.fail_fork {
            return Err(err);
        }
        self.saved_stack.push((epoch_id, self.state_value));
        self.active_forks.push(epoch_id);
        // Simulate mutating domain state inside the forked epoch.
        self.state_value = self.state_value.wrapping_add(epoch_id * 10);
        Ok(())
    }

    fn prepare(&mut self, epoch_id: EpochId) -> Result<(), DomainError> {
        self.log.push(self.domain, Op::Prepare, epoch_id);
        if let Some(err) = self.fail_prepare {
            return Err(err);
        }
        Ok(())
    }

    fn commit(&mut self, epoch_id: EpochId) -> Result<(), DomainError> {
        self.log.push(self.domain, Op::Commit, epoch_id);
        if let Some(err) = self.fail_commit {
            return Err(err);
        }
        self.active_forks.retain(|&id| id != epoch_id);
        self.saved_stack.retain(|&(id, _)| id != epoch_id);
        self.committed_epochs.push(epoch_id);
        Ok(())
    }

    fn rollback(&mut self, epoch_id: EpochId) -> Result<(), DomainError> {
        self.log.push(self.domain, Op::Rollback, epoch_id);
        if let Some(err) = self.fail_rollback {
            // Even on failure, remove from active_forks only if succeeded; here simulate failure.
            return Err(err);
        }
        self.active_forks.retain(|&id| id != epoch_id);
        if let Some(pos) = self.saved_stack.iter().rposition(|&(id, _)| id == epoch_id) {
            let (_, prev) = self.saved_stack.remove(pos);
            self.state_value = prev;
        }
        Ok(())
    }
}

fn make_coord(log: &SharedLog) -> WorldTxCoordinator<MockDomain, MockDomain, MockDomain> {
    WorldTxCoordinator::new(
        MockDomain::new(Domain::Ram, log.clone(), 100),
        MockDomain::new(Domain::Disk, log.clone(), 200),
        MockDomain::new(Domain::Gpu, log.clone(), 300),
    )
}

#[test]
fn happy_path_two_phase_commit_and_deterministic_order() {
    let log = SharedLog::new();
    let mut coord = make_coord(&log);
    assert_eq!(coord.state(), TxState::Idle);
    assert_eq!(coord.depth(), 0);
    assert_eq!(coord.active_epoch(), None);

    let e1 = coord.branch_epoch().expect("fork e1");
    assert_eq!(e1, 1);
    assert_eq!(coord.state(), TxState::Forked);
    assert_eq!(coord.depth(), 1);
    assert_eq!(coord.active_epoch(), Some(1));

    coord.prepare(e1).expect("prepare e1");
    assert_eq!(coord.state(), TxState::Prepared);

    coord.commit(e1).expect("commit e1");
    assert_eq!(coord.state(), TxState::Committed);
    assert_eq!(coord.depth(), 0);
    assert_eq!(coord.active_epoch(), None);
    assert_eq!(coord.next_epoch_id(), 2);

    assert!(coord.ram().active_forks.is_empty());
    assert!(coord.disk().active_forks.is_empty());
    assert!(coord.gpu().active_forks.is_empty());
    assert_eq!(coord.ram().committed_epochs, vec![1]);
    assert_eq!(coord.disk().committed_epochs, vec![1]);
    assert_eq!(coord.gpu().committed_epochs, vec![1]);

    let events = log.take();
    assert_eq!(
        events,
        vec![
            (Domain::Ram, Op::Fork, 1),
            (Domain::Disk, Op::Fork, 1),
            (Domain::Gpu, Op::Fork, 1),
            (Domain::Ram, Op::Prepare, 1),
            (Domain::Disk, Op::Prepare, 1),
            (Domain::Gpu, Op::Prepare, 1),
            // Deterministic commit order: Disk -> RAM -> GPU
            (Domain::Disk, Op::Commit, 1),
            (Domain::Ram, Op::Commit, 1),
            (Domain::Gpu, Op::Commit, 1),
        ]
    );
}

#[test]
fn fork_failure_on_any_domain_leaves_zero_leaked_forks() {
    // Fail Domain 1 (RAM)
    {
        let log = SharedLog::new();
        let mut coord = make_coord(&log);
        let err_val = DomainError::new(101, "ram oom");
        coord.ram_mut().fail_fork = Some(err_val);

        let err = coord.branch_epoch().unwrap_err();
        assert_eq!(
            err,
            TxError::ForkFailed {
                epoch_id: 1,
                failed_domain: Domain::Ram,
                error: err_val,
                rollback_report: denim::world_tx::RollbackReport {
                    gpu: None,
                    ram: None,
                    disk: None,
                },
            }
        );
        assert_eq!(coord.state(), TxState::Idle);
        assert_eq!(coord.depth(), 0);
        assert!(coord.ram().active_forks.is_empty());
        assert!(coord.disk().active_forks.is_empty());
        assert!(coord.gpu().active_forks.is_empty());
        assert_eq!(coord.ram().state_value, 100);
    }

    // Fail Domain 2 (Disk) -> RAM must be rolled back automatically
    {
        let log = SharedLog::new();
        let mut coord = make_coord(&log);
        let err_val = DomainError::new(202, "sexfs full");
        coord.disk_mut().fail_fork = Some(err_val);

        let err = coord.branch_epoch().unwrap_err();
        assert_eq!(
            err,
            TxError::ForkFailed {
                epoch_id: 1,
                failed_domain: Domain::Disk,
                error: err_val,
                rollback_report: denim::world_tx::RollbackReport {
                    gpu: None,
                    ram: Some(Ok(())),
                    disk: None,
                },
            }
        );
        assert_eq!(coord.depth(), 0);
        assert!(coord.ram().active_forks.is_empty());
        assert!(coord.disk().active_forks.is_empty());
        assert!(coord.gpu().active_forks.is_empty());
        assert_eq!(coord.ram().state_value, 100);
    }

    // Fail Domain 3 (GPU) -> Disk and RAM must both be rolled back in reverse order
    {
        let log = SharedLog::new();
        let mut coord = make_coord(&log);
        let err_val = DomainError::new(303, "sexgpu-nv busy");
        coord.gpu_mut().fail_fork = Some(err_val);

        let err = coord.branch_epoch().unwrap_err();
        assert_eq!(
            err,
            TxError::ForkFailed {
                epoch_id: 1,
                failed_domain: Domain::Gpu,
                error: err_val,
                rollback_report: denim::world_tx::RollbackReport {
                    gpu: None,
                    ram: Some(Ok(())),
                    disk: Some(Ok(())),
                },
            }
        );
        assert_eq!(coord.depth(), 0);
        assert!(coord.ram().active_forks.is_empty());
        assert!(coord.disk().active_forks.is_empty());
        assert!(coord.gpu().active_forks.is_empty());
        assert_eq!(coord.ram().state_value, 100);
        assert_eq!(coord.disk().state_value, 200);
        assert_eq!(
            log.take(),
            vec![
                (Domain::Ram, Op::Fork, 1),
                (Domain::Disk, Op::Fork, 1),
                (Domain::Gpu, Op::Fork, 1),
                (Domain::Disk, Op::Rollback, 1),
                (Domain::Ram, Op::Rollback, 1),
            ]
        );
    }
}

#[test]
fn prepare_failure_on_any_domain_rolls_back_all_three_to_pre_fork_state() {
    for fail_on in [Domain::Ram, Domain::Disk, Domain::Gpu] {
        let log = SharedLog::new();
        let mut coord = make_coord(&log);
        let err_val = DomainError::new(404, "prepare rejected");
        match fail_on {
            Domain::Ram => coord.ram_mut().fail_prepare = Some(err_val),
            Domain::Disk => coord.disk_mut().fail_prepare = Some(err_val),
            Domain::Gpu => coord.gpu_mut().fail_prepare = Some(err_val),
        }

        let e1 = coord.branch_epoch().expect("fork succeeds");
        let err = coord.prepare(e1).unwrap_err();
        assert_eq!(
            err,
            TxError::PrepareFailed {
                epoch_id: e1,
                failed_domain: fail_on,
                error: err_val,
                rollback_report: denim::world_tx::RollbackReport {
                    gpu: Some(Ok(())),
                    ram: Some(Ok(())),
                    disk: Some(Ok(())),
                },
            }
        );
        assert_eq!(coord.state(), TxState::RolledBack);
        assert_eq!(coord.depth(), 0);
        assert_eq!(coord.ram().state_value, 100);
        assert_eq!(coord.disk().state_value, 200);
        assert_eq!(coord.gpu().state_value, 300);
        assert!(coord.ram().active_forks.is_empty());
        assert!(coord.disk().active_forks.is_empty());
        assert!(coord.gpu().active_forks.is_empty());
    }
}

#[test]
fn commit_failure_surfaces_exact_telemetry_and_enters_faulted() {
    // Fail on Domain 2 (RAM) after Disk committed
    {
        let log = SharedLog::new();
        let mut coord = make_coord(&log);
        let err_val = DomainError::new(502, "ram page fault");
        coord.ram_mut().fail_commit = Some(err_val);

        let e1 = coord.branch_epoch().unwrap();
        coord.prepare(e1).unwrap();
        let err = coord.commit(e1).unwrap_err();
        match err {
            TxError::CommitFailed(t) => {
                assert_eq!(t.epoch_id, e1);
                assert_eq!(t.failed_domain, Domain::Ram);
                assert_eq!(t.error, err_val);
                assert_eq!(t.disk, Some(Ok(())));
                assert_eq!(t.ram, Some(Err(err_val)));
                assert_eq!(t.gpu, None);
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(coord.state(), TxState::Faulted);
        assert!(matches!(coord.last_fault(), Some(FaultTelemetry::Commit(_))));
        assert_eq!(coord.branch_epoch().unwrap_err(), TxError::CoordinatorFaulted);

        coord.clear_fault();
        assert_eq!(coord.state(), TxState::Idle);
    }

    // Fail on Domain 3 (GPU) after Disk & RAM committed
    {
        let log = SharedLog::new();
        let mut coord = make_coord(&log);
        let err_val = DomainError::new(503, "gpu fence timeout");
        coord.gpu_mut().fail_commit = Some(err_val);

        let e1 = coord.branch_epoch().unwrap();
        let err = coord.two_phase_commit(e1).unwrap_err();
        match err {
            TxError::CommitFailed(t) => {
                assert_eq!(t.failed_domain, Domain::Gpu);
                assert_eq!(t.disk, Some(Ok(())));
                assert_eq!(t.ram, Some(Ok(())));
                assert_eq!(t.gpu, Some(Err(err_val)));
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(coord.state(), TxState::Faulted);
    }
}

#[test]
fn rollback_failure_on_first_domain_still_rolls_back_remaining_domains() {
    let log = SharedLog::new();
    let mut coord = make_coord(&log);
    let gpu_err = DomainError::new(601, "gpu reset stuck");
    coord.gpu_mut().fail_rollback = Some(gpu_err);

    let e1 = coord.branch_epoch().unwrap();
    let err = coord.rollback(e1).unwrap_err();
    match err {
        TxError::RollbackPartialFailure { epoch_id, report } => {
            assert_eq!(epoch_id, e1);
            assert_eq!(report.gpu, Some(Err(gpu_err)));
            assert_eq!(report.ram, Some(Ok(())));
            assert_eq!(report.disk, Some(Ok(())));
            assert!(!report.all_ok());
            assert_eq!(report.first_failure(), Some((Domain::Gpu, gpu_err)));
        }
        other => panic!("unexpected error: {other:?}"),
    }

    // Verify RAM and Disk were still rolled back to exact pre-fork state.
    assert_eq!(coord.ram().state_value, 100);
    assert_eq!(coord.disk().state_value, 200);
    assert!(coord.ram().active_forks.is_empty());
    assert!(coord.disk().active_forks.is_empty());
    assert_eq!(coord.state(), TxState::Faulted);
    assert_eq!(
        log.take(),
        vec![
            (Domain::Ram, Op::Fork, 1),
            (Domain::Disk, Op::Fork, 1),
            (Domain::Gpu, Op::Fork, 1),
            (Domain::Gpu, Op::Rollback, 1),
            (Domain::Ram, Op::Rollback, 1),
            (Domain::Disk, Op::Rollback, 1),
        ]
    );
}

#[test]
fn nested_lifo_enforcement_and_max_depth_cap() {
    let log = SharedLog::new();
    let mut coord = make_coord(&log);

    let mut epochs = Vec::new();
    for i in 0..MAX_DEPTH {
        let id = coord.branch_epoch().expect("nested fork within MAX_DEPTH");
        assert_eq!(id, (i + 1) as u64);
        epochs.push(id);
    }
    assert_eq!(coord.depth(), MAX_DEPTH);
    assert_eq!(
        coord.branch_epoch().unwrap_err(),
        TxError::MaxDepthExceeded { max: MAX_DEPTH }
    );

    // LIFO check: cannot prepare, commit, or rollback an outer epoch while inner is open.
    let outer = epochs[0];
    let top = epochs[MAX_DEPTH - 1];
    assert_eq!(
        coord.prepare(outer).unwrap_err(),
        TxError::NotTopOfStack {
            expected: top,
            got: outer,
        }
    );
    assert_eq!(
        coord.rollback(outer).unwrap_err(),
        TxError::NotTopOfStack {
            expected: top,
            got: outer,
        }
    );

    // Unwind all in LIFO order: commit top half, rollback bottom half.
    for &id in epochs[MAX_DEPTH / 2..].iter().rev() {
        coord.two_phase_commit(id).expect("commit inner");
    }
    for &id in epochs[..MAX_DEPTH / 2].iter().rev() {
        coord.rollback(id).expect("rollback outer");
    }
    assert_eq!(coord.depth(), 0);
    assert!(coord.ram().active_forks.is_empty());
    assert!(coord.disk().active_forks.is_empty());
    assert!(coord.gpu().active_forks.is_empty());
}

#[test]
fn state_machine_guards() {
    let log = SharedLog::new();
    let mut coord = make_coord(&log);

    assert_eq!(coord.prepare(1).unwrap_err(), TxError::NoActiveTransaction);
    assert_eq!(coord.commit(1).unwrap_err(), TxError::NoActiveTransaction);
    assert_eq!(coord.rollback(1).unwrap_err(), TxError::NoActiveTransaction);

    let e1 = coord.branch_epoch().unwrap();
    assert_eq!(
        coord.commit(e1).unwrap_err(),
        TxError::InvalidState {
            expected: TxState::Prepared,
            actual: TxState::Forked,
        }
    );
    coord.prepare(e1).unwrap();
    assert_eq!(
        coord.prepare(e1).unwrap_err(),
        TxError::InvalidState {
            expected: TxState::Forked,
            actual: TxState::Prepared,
        }
    );
    coord.rollback(e1).unwrap();
    assert_eq!(coord.state(), TxState::RolledBack);
}

struct NoopDomain;
impl EpochParticipant for NoopDomain {
    #[inline(always)]
    fn branch_epoch(&mut self, _epoch_id: EpochId) -> Result<(), DomainError> {
        Ok(())
    }
    #[inline(always)]
    fn prepare(&mut self, _epoch_id: EpochId) -> Result<(), DomainError> {
        Ok(())
    }
    #[inline(always)]
    fn commit(&mut self, _epoch_id: EpochId) -> Result<(), DomainError> {
        Ok(())
    }
    #[inline(always)]
    fn rollback(&mut self, _epoch_id: EpochId) -> Result<(), DomainError> {
        Ok(())
    }
}

#[test]
fn bench_world_tx_coordinator_overhead() {
    let mut coord = WorldTxCoordinator::new(NoopDomain, NoopDomain, NoopDomain);
    const ITERS: u64 = 100_000;

    // Warmup
    for _ in 0..1_000 {
        let id = coord.branch_epoch().unwrap();
        coord.two_phase_commit(id).unwrap();
    }

    let start = Instant::now();
    for _ in 0..ITERS {
        let id = coord.branch_epoch().unwrap();
        coord.two_phase_commit(id).unwrap();
    }
    let elapsed = start.elapsed();
    let ns_per_tx = elapsed.as_nanos() as f64 / ITERS as f64;
    println!(
        "world_tx_bench: {ITERS} 3-domain 2PC tx in {:?} ({ns_per_tx:.2} ns/tx)",
        elapsed
    );

    // In release mode, overhead must be strictly < 1 us (1000 ns).
    if !cfg!(debug_assertions) {
        assert!(
            ns_per_tx < 1000.0,
            "coordinator overhead {ns_per_tx:.2} ns/tx exceeded 1000 ns budget"
        );
    }
}
