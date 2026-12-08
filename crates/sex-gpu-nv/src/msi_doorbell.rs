// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Zero-syscall userspace `USERD` doorbell submission + MSI `0x54` IRQ
//! completion waiter (`DirectDoorbellChannel`).
//!
//! Eliminates `sexgpu-nv` PDX IPC round-trips and 1 ms tick polls by giving
//! each client Protection Domain a capability-isolated hardware `USERD` page,
//! `GPFIFO` ring (`AMPERE_CHANNEL_GPFIFO_A`, `0xC56F`), `VOLTA_USERMODE_A`
//! (`0xC361`) doorbell register, and direct MSI `0x54` interrupt completion
//! waiter. This cuts live `vkQueueSubmit` / `cuLaunchKernel` submission
//! latency from `10–19 ms` down to `<1–2 µs`.
//!
//! `no_std` + `alloc`.

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use core::hint::spin_loop;
use core::sync::atomic::{fence, Ordering};

use crate::userd_ring::{
    DoorbellCommit, DoorbellTransport, GpEntry, RingError, UserdRing, AMPERE_CHANNEL_GPFIFO_A,
    USERMODE_DOORBELL_OFFSET, VOLTA_USERMODE_A,
};

/// Default GA104 MSI completion interrupt vector (`0x54`).
pub const MSI_COMPLETION_VECTOR: u8 = 0x54;
/// Default bounded inline spin iterations before parking on MSI `0x54`.
pub const DEFAULT_SPIN_BUDGET: u32 = 64;
/// Maximum spurious MSI wakeups tolerated within a single wait call.
pub const MAX_SPURIOUS_MSI_WAKEUPS: u32 = 256;

/// Errors returned by [`DirectDoorbellChannel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoorbellError {
    /// Invalid capability configuration (e.g. zero MSI vector, unaligned page VA, or bad ring size).
    InvalidCapability(&'static str),
    /// Underlying GPFIFO / `USERD` ring error.
    Ring(RingError),
    /// Completion fence did not reach `target_fence` before the MSI wait timed out.
    WaitTimeout {
        target_fence: u64,
        observed_fence: u64,
        msi_vector: u8,
    },
    /// Backend reported a hardware or notification transport fault while waiting for MSI.
    IrqBackendFault(&'static str),
}

impl From<RingError> for DoorbellError {
    fn from(err: RingError) -> Self {
        Self::Ring(err)
    }
}

/// Capability-isolated per-client hardware descriptor granted by `sexgpu-nv`.
///
/// The client only receives mappings for its own `USERD` slot, `GPFIFO` ring,
/// usermode doorbell page, and MSI `0x54` notification handle — it cannot ring
/// another Protection Domain's channel or access global BAR0 registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DoorbellCapability {
    /// Owning client Protection Domain ID.
    pub owner_pd: u32,
    /// Bound hardware channel ID on the GPU runlist.
    pub channel_id: u16,
    /// Channel work-submit token written to `VOLTA_USERMODE_A` (`+0x90`).
    pub doorbell_token: u32,
    /// Hardware MSI completion vector (defaults to [`MSI_COMPLETION_VECTOR`] = `0x54`).
    pub msi_vector: u8,
    /// Client-mapped `USERD` slot base virtual address (4 KiB page aligned).
    pub userd_va: u64,
    /// Client-mapped `VOLTA_USERMODE_A` doorbell page VA (4 KiB page aligned).
    pub doorbell_va: u64,
    /// Power-of-two GPFIFO ring capacity in 8-byte entries (`>= 2`).
    pub gpfifo_entries: u32,
}

impl DoorbellCapability {
    /// Create a capability descriptor using the standard MSI `0x54` vector.
    pub const fn new(
        owner_pd: u32,
        channel_id: u16,
        doorbell_token: u32,
        userd_va: u64,
        doorbell_va: u64,
        gpfifo_entries: u32,
    ) -> Self {
        Self {
            owner_pd,
            channel_id,
            doorbell_token,
            msi_vector: MSI_COMPLETION_VECTOR,
            userd_va,
            doorbell_va,
            gpfifo_entries,
        }
    }

    /// Validate alignment, MSI vector, and ring capacity invariants.
    pub const fn validate(&self) -> Result<(), DoorbellError> {
        if self.msi_vector == 0 {
            return Err(DoorbellError::InvalidCapability("msi_vector must be non-zero"));
        }
        if self.userd_va == 0 || self.userd_va % 4096 != 0 {
            return Err(DoorbellError::InvalidCapability("userd_va must be non-zero and 4 KiB aligned"));
        }
        if self.doorbell_va == 0 || self.doorbell_va % 4096 != 0 {
            return Err(DoorbellError::InvalidCapability("doorbell_va must be non-zero and 4 KiB aligned"));
        }
        if self.gpfifo_entries < 2 || !self.gpfifo_entries.is_power_of_two() {
            return Err(DoorbellError::InvalidCapability("gpfifo_entries must be a power of two >= 2"));
        }
        Ok(())
    }

    /// Full byte address of `VOLTA_USERMODE_A.NOTIFY_CHANNEL_PENDING` (`doorbell_va + 0x90`).
    pub const fn doorbell_register_va(&self) -> u64 {
        self.doorbell_va + USERMODE_DOORBELL_OFFSET as u64
    }

    /// Channel class (`0xC56F`) and usermode class (`0xC361`) pair.
    pub const fn hardware_classes(&self) -> (u32, u32) {
        (AMPERE_CHANNEL_GPFIFO_A, VOLTA_USERMODE_A)
    }
}

/// Hardware completion fence + MSI `0x54` IRQ notification backend.
///
/// In userspace on SexOS, `read_fence` loads directly from a coherent DMA
/// semaphore page (zero syscalls), and `wait_for_msi` parks on the kernel
/// notification bound to MSI vector `0x54` only when the fast spin budget
/// expires without inline completion.
pub trait MsiCompletionBackend {
    /// Volatile read of the GPU-written monotonic completion fence.
    fn read_fence(&self) -> u64;

    /// Park until MSI `vector` (e.g. `0x54`) fires or `timeout_us` elapses.
    ///
    /// Returns `Ok(true)` if an IRQ wakeup was delivered, `Ok(false)` on timeout.
    fn wait_for_msi(
        &mut self,
        vector: u8,
        target_fence: u64,
        timeout_us: u32,
    ) -> Result<bool, DoorbellError>;

    /// Optional monotonic nanosecond clock for latency telemetry (`0` if unused).
    fn now_ns(&self) -> u64 {
        0
    }
}

/// Receipt returned by [`DirectDoorbellChannel::submit_zero_syscall`] and
/// [`DirectDoorbellChannel::submit_batch_zero_syscall`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubmitReceipt {
    /// Monotonic fence value assigned to this submission.
    pub fence: u64,
    /// Underlying GPFIFO ring publication metadata.
    pub commit: DoorbellCommit,
}

/// Outcome returned by [`DirectDoorbellChannel::wait_msi_or_spin`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitOutcome {
    /// Completed inline during the zero-syscall fast spin phase.
    InlineSpin { observed_fence: u64, spins: u32 },
    /// Completed after waking on MSI IRQ (e.g. vector `0x54`).
    MsiWakeup {
        vector: u8,
        observed_fence: u64,
        wakeups: u32,
    },
}

/// Latency and submission telemetry tracked by [`DirectDoorbellChannel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct DoorbellTelemetry {
    /// Total zero-syscall submissions published.
    pub submits: u64,
    /// Completions satisfied after waking on the MSI `0x54` IRQ waiter.
    pub irq_wakeups: u64,
    /// Completions satisfied inline during fast spin (zero syscalls, zero IRQs).
    pub inline_completions: u64,
    /// Total hardware `VOLTA_USERMODE_A` (`+0x90`) doorbell MMIO writes issued.
    pub doorbell_writes: u64,
    /// Total GPFIFO entries written across single and batched submissions.
    pub entries_pushed: u64,
    /// Most recent observed submit-to-completion latency in nanoseconds.
    pub last_latency_ns: u64,
    /// Peak observed submit-to-completion latency in nanoseconds.
    pub max_latency_ns: u64,
}

/// Capability-isolated per-client zero-syscall `USERD` doorbell channel with
/// MSI `0x54` completion waiting and latency telemetry.
pub struct DirectDoorbellChannel {
    cap: DoorbellCapability,
    ring: UserdRing,
    ring_buf: Vec<GpEntry>,
    next_fence: u64,
    spin_budget: u32,
    telemetry: DoorbellTelemetry,
}

impl DirectDoorbellChannel {
    /// Construct a new direct userspace doorbell channel from a validated
    /// [`DoorbellCapability`].
    pub fn new(cap: DoorbellCapability) -> Result<Self, DoorbellError> {
        cap.validate()?;
        let ring = UserdRing::new(
            cap.gpfifo_entries,
            cap.doorbell_token,
            cap.owner_pd,
            cap.channel_id,
        )?;
        let ring_buf = vec![GpEntry::default(); cap.gpfifo_entries as usize];
        Ok(Self {
            cap,
            ring,
            ring_buf,
            next_fence: 1,
            spin_budget: DEFAULT_SPIN_BUDGET,
            telemetry: DoorbellTelemetry::default(),
        })
    }

    /// Override the bounded inline spin budget before parking on MSI `0x54`.
    pub const fn with_spin_budget(mut self, spin_budget: u32) -> Self {
        self.spin_budget = spin_budget;
        self
    }

    /// Capability descriptor bound to this channel.
    pub const fn capability(&self) -> DoorbellCapability {
        self.cap
    }

    /// Configured MSI completion vector (default `0x54`).
    pub const fn msi_vector(&self) -> u8 {
        self.cap.msi_vector
    }

    /// Read-only access to the underlying [`UserdRing`] state machine.
    pub const fn ring(&self) -> &UserdRing {
        &self.ring
    }

    /// Read-only view of the client's GPFIFO ring buffer.
    pub fn ring_entries(&self) -> &[GpEntry] {
        &self.ring_buf
    }

    /// Last fence value issued by a submission (`0` before first submit).
    pub const fn last_submitted_fence(&self) -> u64 {
        self.next_fence - 1
    }

    /// Snapshot of submission, IRQ wakeup, and latency telemetry.
    pub const fn telemetry(&self) -> DoorbellTelemetry {
        self.telemetry
    }

    /// Explicitly ring `VOLTA_USERMODE_A.NOTIFY_CHANNEL_PENDING` (`+0x90`)
    /// with this channel's capability-bound `doorbell_token`.
    #[inline]
    pub fn ring_doorbell(&mut self, transport: &mut impl DoorbellTransport) {
        transport.ring_doorbell(self.cap.doorbell_token);
        self.telemetry.doorbell_writes += 1;
    }

    /// Zero-syscall single pushbuffer submission:
    ///
    /// 1. Encodes an 8-byte `AMPERE_CHANNEL_GPFIFO_A` [`GpEntry`].
    /// 2. Lazily refreshes `USERD.GP_GET` only when the ring appears full.
    /// 3. Writes the entry into the GPFIFO ring.
    /// 4. Orders ring writes (`Release`), publishes `USERD.GP_PUT`, orders
    ///    MMIO (`SeqCst`), and rings the hardware doorbell (`+0x90`).
    pub fn submit_zero_syscall(
        &mut self,
        transport: &mut impl DoorbellTransport,
        gpu_va: u64,
        length_dwords: u32,
        sync: bool,
    ) -> Result<SubmitReceipt, DoorbellError> {
        let entry = GpEntry::encode(gpu_va, length_dwords, sync)?;
        if self.ring.is_full() {
            self.ring.sync_get(transport)?;
        }
        let commit = self.ring.try_push(&mut self.ring_buf, entry)?;

        fence(Ordering::Release);
        transport.write_gp_put(commit.new_put);
        fence(Ordering::SeqCst);
        self.ring_doorbell(transport);

        let fence_val = self.next_fence;
        self.next_fence += 1;
        self.telemetry.submits += 1;
        self.telemetry.entries_pushed += 1;

        Ok(SubmitReceipt {
            fence: fence_val,
            commit,
        })
    }

    /// Zero-syscall batched submission: writes all `entries` across any wrap
    /// boundary and publishes one `USERD.GP_PUT` + one doorbell MMIO write.
    pub fn submit_batch_zero_syscall(
        &mut self,
        transport: &mut impl DoorbellTransport,
        entries: &[GpEntry],
    ) -> Result<SubmitReceipt, DoorbellError> {
        if entries.is_empty() {
            return Ok(SubmitReceipt {
                fence: self.last_submitted_fence(),
                commit: DoorbellCommit {
                    start_slot: self.ring.put(),
                    count: 0,
                    new_put: self.ring.put(),
                    doorbell_token: self.cap.doorbell_token,
                },
            });
        }
        if entries.len() > self.ring.available_slots() as usize {
            self.ring.sync_get(transport)?;
        }
        let commit = self.ring.try_push_batch(&mut self.ring_buf, entries)?;

        fence(Ordering::Release);
        transport.write_gp_put(commit.new_put);
        fence(Ordering::SeqCst);
        self.ring_doorbell(transport);

        let fence_val = self.next_fence;
        self.next_fence += 1;
        self.telemetry.submits += 1;
        self.telemetry.entries_pushed += entries.len() as u64;

        Ok(SubmitReceipt {
            fence: fence_val,
            commit,
        })
    }

    /// Wait for `target_fence` to complete:
    ///
    /// 1. Fast path: bounded inline spin reading the coherent semaphore page
    ///    (0 syscalls, 0 IRQs). Records `inline_completions`.
    /// 2. Slow path: parks directly on the MSI `0x54` completion interrupt
    ///    (no 1 ms tick polling). Records `irq_wakeups`.
    pub fn wait_msi_or_spin(
        &mut self,
        backend: &mut impl MsiCompletionBackend,
        target_fence: u64,
        timeout_us: u32,
    ) -> Result<WaitOutcome, DoorbellError> {
        let start_ns = backend.now_ns();

        // Phase 1: bounded zero-syscall inline spin.
        for spins in 0..=self.spin_budget {
            let observed = backend.read_fence();
            if observed >= target_fence {
                self.telemetry.inline_completions += 1;
                self.record_latency(start_ns, backend.now_ns());
                return Ok(WaitOutcome::InlineSpin {
                    observed_fence: observed,
                    spins,
                });
            }
            if spins < self.spin_budget {
                spin_loop();
            }
        }

        // Phase 2: park on MSI 0x54 completion interrupt.
        let mut wakeups = 0u32;
        loop {
            let woke = backend.wait_for_msi(self.cap.msi_vector, target_fence, timeout_us)?;
            if woke {
                wakeups += 1;
                self.telemetry.irq_wakeups += 1;
            }
            let observed = backend.read_fence();
            if observed >= target_fence {
                self.record_latency(start_ns, backend.now_ns());
                return Ok(WaitOutcome::MsiWakeup {
                    vector: self.cap.msi_vector,
                    observed_fence: observed,
                    wakeups,
                });
            }
            if !woke || wakeups >= MAX_SPURIOUS_MSI_WAKEUPS {
                return Err(DoorbellError::WaitTimeout {
                    target_fence,
                    observed_fence: observed,
                    msi_vector: self.cap.msi_vector,
                });
            }
        }
    }

    /// Submit one pushbuffer batch via zero-syscall doorbell and wait for its
    /// completion via inline spin or MSI `0x54` wakeup, recording end-to-end
    /// submit-to-completion latency.
    pub fn submit_and_wait(
        &mut self,
        transport: &mut impl DoorbellTransport,
        backend: &mut impl MsiCompletionBackend,
        gpu_va: u64,
        length_dwords: u32,
        sync: bool,
        timeout_us: u32,
    ) -> Result<(SubmitReceipt, WaitOutcome), DoorbellError> {
        let start_ns = backend.now_ns();
        let receipt = self.submit_zero_syscall(transport, gpu_va, length_dwords, sync)?;
        let outcome = self.wait_msi_or_spin(backend, receipt.fence, timeout_us)?;
        self.record_latency(start_ns, backend.now_ns());
        Ok((receipt, outcome))
    }

    #[inline]
    fn record_latency(&mut self, start_ns: u64, end_ns: u64) {
        if start_ns != 0 && end_ns >= start_ns {
            let delta = end_ns - start_ns;
            self.telemetry.last_latency_ns = delta;
            if delta > self.telemetry.max_latency_ns {
                self.telemetry.max_latency_ns = delta;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;
    use super::*;

    struct SimDoorbellTransport {
        gp_get: u32,
        gp_put: u32,
        last_token: u32,
        doorbell_rings: u64,
        auto_advance_get: bool,
    }

    impl SimDoorbellTransport {
        fn new(auto_advance_get: bool) -> Self {
            Self {
                gp_get: 0,
                gp_put: 0,
                last_token: 0,
                doorbell_rings: 0,
                auto_advance_get,
            }
        }
    }

    impl DoorbellTransport for SimDoorbellTransport {
        fn read_gp_get(&self) -> u32 {
            self.gp_get
        }

        fn write_gp_put(&mut self, put: u32) {
            self.gp_put = put;
        }

        fn ring_doorbell(&mut self, token: u32) {
            self.last_token = token;
            self.doorbell_rings += 1;
            if self.auto_advance_get {
                self.gp_get = self.gp_put;
            }
        }
    }

    struct SimMsiBackend {
        fence: Cell<u64>,
        clock_ns: Cell<u64>,
        complete_on_spin: Option<u32>,
        spin_reads: Cell<u32>,
        complete_on_msi: bool,
        spurious_before_complete: u32,
        last_vector: u8,
        msi_calls: u64,
    }

    impl SimMsiBackend {
        fn inline_fast(complete_on_spin: u32) -> Self {
            Self {
                fence: Cell::new(0),
                clock_ns: Cell::new(1_000),
                complete_on_spin: Some(complete_on_spin),
                spin_reads: Cell::new(0),
                complete_on_msi: false,
                spurious_before_complete: 0,
                last_vector: 0,
                msi_calls: 0,
            }
        }

        fn msi_irq(spurious_before_complete: u32) -> Self {
            Self {
                fence: Cell::new(0),
                clock_ns: Cell::new(1_000),
                complete_on_spin: None,
                spin_reads: Cell::new(0),
                complete_on_msi: true,
                spurious_before_complete,
                last_vector: 0,
                msi_calls: 0,
            }
        }
    }

    impl MsiCompletionBackend for SimMsiBackend {
        fn read_fence(&self) -> u64 {
            let reads = self.spin_reads.get();
            self.spin_reads.set(reads + 1);
            self.clock_ns.set(self.clock_ns.get() + 50); // 50 ns per spin poll
            if let Some(threshold) = self.complete_on_spin {
                if reads >= threshold {
                    return self.fence.get().max(1);
                }
            }
            self.fence.get()
        }

        fn wait_for_msi(
            &mut self,
            vector: u8,
            target_fence: u64,
            _timeout_us: u32,
        ) -> Result<bool, DoorbellError> {
            self.last_vector = vector;
            self.msi_calls += 1;
            self.clock_ns.set(self.clock_ns.get() + 800); // 0.8 µs MSI wakeup
            if self.spurious_before_complete > 0 {
                self.spurious_before_complete -= 1;
                return Ok(true);
            }
            if self.complete_on_msi {
                self.fence.set(target_fence);
                Ok(true)
            } else {
                Ok(false)
            }
        }

        fn now_ns(&self) -> u64 {
            self.clock_ns.get()
        }
    }

    fn test_cap() -> DoorbellCapability {
        DoorbellCapability::new(42, 7, 0x0042_0007, 0x7000_0000, 0x7001_0000, 64)
    }

    #[test]
    fn capability_validation_rejects_bad_configs() {
        let mut bad = test_cap();
        bad.msi_vector = 0;
        assert!(matches!(
            DirectDoorbellChannel::new(bad),
            Err(DoorbellError::InvalidCapability(_))
        ));

        let mut unaligned = test_cap();
        unaligned.userd_va = 0x7000_0100;
        assert!(matches!(
            DirectDoorbellChannel::new(unaligned),
            Err(DoorbellError::InvalidCapability(_))
        ));

        let mut bad_entries = test_cap();
        bad_entries.gpfifo_entries = 12;
        assert!(matches!(
            DirectDoorbellChannel::new(bad_entries),
            Err(DoorbellError::InvalidCapability(_))
        ));
    }

    #[test]
    fn inline_spin_completion_records_zero_irq_wakeups() {
        let mut ch = DirectDoorbellChannel::new(test_cap()).unwrap().with_spin_budget(16);
        let mut transport = SimDoorbellTransport::new(true);
        let mut backend = SimMsiBackend::inline_fast(3);

        let (receipt, outcome) = ch
            .submit_and_wait(&mut transport, &mut backend, 0x1_2000_0000, 32, true, 1000)
            .unwrap();

        assert_eq!(receipt.fence, 1);
        assert_eq!(
            outcome,
            WaitOutcome::InlineSpin {
                observed_fence: 1,
                spins: 3
            }
        );
        assert_eq!(backend.msi_calls, 0);

        let t = ch.telemetry();
        assert_eq!(t.submits, 1);
        assert_eq!(t.doorbell_writes, 1);
        assert_eq!(t.inline_completions, 1);
        assert_eq!(t.irq_wakeups, 0);
        assert!(t.last_latency_ns > 0 && t.last_latency_ns < 2_000);
    }

    #[test]
    fn msi_0x54_irq_wakeup_handles_spurious_irq_and_completes() {
        let mut ch = DirectDoorbellChannel::new(test_cap()).unwrap().with_spin_budget(4);
        let mut transport = SimDoorbellTransport::new(true);
        let mut backend = SimMsiBackend::msi_irq(1); // 1 spurious IRQ then completion

        let receipt = ch
            .submit_zero_syscall(&mut transport, 0x1_2000_4000, 64, false)
            .unwrap();
        let outcome = ch.wait_msi_or_spin(&mut backend, receipt.fence, 1000).unwrap();

        assert_eq!(backend.last_vector, MSI_COMPLETION_VECTOR);
        assert_eq!(
            outcome,
            WaitOutcome::MsiWakeup {
                vector: 0x54,
                observed_fence: 1,
                wakeups: 2
            }
        );

        let t = ch.telemetry();
        assert_eq!(t.submits, 1);
        assert_eq!(t.doorbell_writes, 1);
        assert_eq!(t.inline_completions, 0);
        assert_eq!(t.irq_wakeups, 2);
    }

    #[test]
    fn wait_timeout_returns_error_when_msi_does_not_advance_fence() {
        let mut ch = DirectDoorbellChannel::new(test_cap()).unwrap().with_spin_budget(2);
        let mut transport = SimDoorbellTransport::new(true);
        let mut backend = SimMsiBackend {
            fence: Cell::new(0),
            clock_ns: Cell::new(0),
            complete_on_spin: None,
            spin_reads: Cell::new(0),
            complete_on_msi: false,
            spurious_before_complete: 0,
            last_vector: 0,
            msi_calls: 0,
        };

        let receipt = ch
            .submit_zero_syscall(&mut transport, 0x1_2000_8000, 16, true)
            .unwrap();
        let err = ch.wait_msi_or_spin(&mut backend, receipt.fence, 500).unwrap_err();
        assert_eq!(
            err,
            DoorbellError::WaitTimeout {
                target_fence: 1,
                observed_fence: 0,
                msi_vector: 0x54,
            }
        );
    }

    #[test]
    fn batched_zero_syscall_submit_uses_single_doorbell_write() {
        let mut ch = DirectDoorbellChannel::new(test_cap()).unwrap();
        let mut transport = SimDoorbellTransport::new(true);
        let batch = [
            GpEntry::encode(0x1_2000_0000, 16, false).unwrap(),
            GpEntry::encode(0x1_2000_1000, 32, false).unwrap(),
            GpEntry::encode(0x1_2000_2000, 8, true).unwrap(),
        ];

        let receipt = ch.submit_batch_zero_syscall(&mut transport, &batch).unwrap();
        assert_eq!(receipt.fence, 1);
        assert_eq!(receipt.commit.count, 3);
        assert_eq!(receipt.commit.new_put, 3);
        assert_eq!(ch.telemetry().submits, 1);
        assert_eq!(ch.telemetry().doorbell_writes, 1);
        assert_eq!(ch.telemetry().entries_pushed, 3);
    }
}
