# Crossdress: more than one thread in a cell (2026-12-22)

Lane P12 (issue 1557). DXVK starts worker threads with locks and waits before its
first Vulkan call, and a cell ran exactly one thread. This adds threads to
`crates/sex-crossdress`.

## What it is

- `src/threads.rs`: a cell's threads share its one vCPU. The host keeps each thread's
  registers, FXSAVE area, TEB and run state and switches between them when the running
  thread waits, ends, yields, or its time slice ends (the kernel's PREEMPTED and
  EXTERNAL_INTERRUPT exits). Round robin. When every thread waits the host sleeps
  until the nearest timeout; with no timeout among them the run ends with the new
  `Stop::Deadlock`.
- NT calls served: NtCreateThreadEx (stack, TEB, start in Wine's `LdrInitializeThunk`
  then `RtlUserThreadStart`, client id and TEB outputs, create suspended),
  NtTerminateThread, NtSuspendThread, NtResumeThread, NtYieldExecution,
  NtDelayExecution (now really waits), NtCreateEvent, NtSetEvent, NtResetEvent,
  NtClearEvent, NtPulseEvent, NtCreateSemaphore, NtReleaseSemaphore, NtCreateMutant,
  NtReleaseMutant (abandoned on thread end), NtWaitForSingleObject,
  NtWaitForMultipleObjects (any and all, timeouts), NtWaitForAlertByThreadId and
  NtAlertThreadByThreadId (what Wine's critical sections, SRW locks and condition
  variables wait on), NtQueryInformationThread classes 0 and 12.
- `drag_vmm::Vcpu::fx_state()`: the vCPU's FXSAVE area, so a switch swaps the
  floating-point registers. `apps/crossdress` and `apps/crossdress-vk` return theirs.
- `Outcome::Switch`, `Counters.switches`, `Stop::Deadlock`.
- A thread's stack is never under 1 MiB: Wine's thread start clears the 0xF0000 bytes
  below its first frame whatever size the program asked for.
- Threads exist only with Wine's ntdll in the cell. Without it NtCreateThreadEx
  answers STATUS_NOT_SUPPORTED.

## Proof

`test/wine_threads.c` (built by `test/build_wine_threads.sh`, byte-compared by
`scripts/drag_host_gate.sh`): six workers with a critical section, a mutex, a
semaphore, thread-local slots and floating-point sums; a queue with SRW lock and two
condition variables feeding two consumers; sleeps; wait-any and wait-all with
timeouts; a thread created suspended. `tests/native.rs`
`a_program_with_threads_runs_natively`: all 16 checks pass, 12 threads, exit 0
(needs `CROSSDRESS_WINE_DIR`, else SKIP).

## Not covered, named

- The native test vCPU has no time slices, so switches in that test happen only at
  NT calls. Time-slice switches run only on the kernel vCPU and have not run yet.
- `tests/kvm.rs`' vCPU has no `fx_state` (KVM keeps the FPU state itself), so there
  is no KVM threads test.
- One vCPU: a Vulkan call that blocks in the host blocks every thread of the cell.
- No APCs, no alertable waits, no thread priorities, no NtSetInformationThread
  effects, no keyed events, no I/O completion ports.
- The native test vCPU copies all cell memory around each entry, so the test's rounds
  are kept low (about 15 s).
