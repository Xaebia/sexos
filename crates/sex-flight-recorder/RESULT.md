# Moonshot #3 — Flight recorder + replay

Baseline: `origin/master` = `73acfafcb6a5dd554e1c59cd64e7dfa9647b241b` (2026-12-21).
Branch: `moonshot/flight-recorder`, worktree `.worktrees/moon-flight-recorder`.

> **Wave 4 update (2026-12-21):** this crate is now a root-workspace member and
> the kernel links it behind the off-by-default `lab-tsc-trap` feature.  The
> CR4.TSD probe, deterministic oracle and host-checked live log format are in
> `sexwork/moonshots/flight-recorder/W4-RESULT.md`; the "no kernel change"
> and "standalone workspace" statements below describe the original wave-3
> report only.

**Verdict.** Full-machine deterministic replay is still open, and the cheapest
falsifier is already visible: ring-3 code reads `RDTSC` and `RDRAND` directly, so a
ring-3-only recorder cannot see some of the inputs it would need. What is delivered
here is a design for an **input journal** (`FRX1`) plus a host-tested, `no_std`
prototype of its two hard parts: a bounded ordinal-preserving ring that turns into
canonical checksummed bytes, and a strict replay cursor that names the first
divergence. There is **no kernel or device change, no live boot, and no
whole-machine determinism claim**.

---

## 1. What is true today (source pointers)

### The stated boundary

| Pointer | What it says |
|---|---|
| `ARCHITECTURE.md:63-74` | Determinism is scoped to UiIR streams and the Display scene. "Timers, interrupts, IPIs, work stealing and device completion order make kernel state nondeterministic, and the kernel keeps no replay log." Full-system replay is an open goal for a ring-3 recorder server. |
| `spec/architecture.sexspec:747-759` (id `DETERMINISTIC_REPLAY`) | `status: open`, no checks. Gap: "Active code lacks full epoch/input recorder and system replay. ... replay belongs in a server, not the kernel." |
| `spec/architecture.sexspec:867` | One BOOT-granted UiIR stream (Shell to Display, focus transitions) carries contiguous per-sender sequences and non-decreasing epochs; "sex-pdx invocations, replies and kernel notices carry no sequence, and no recorder or replay consumes the stream." |
| `docs/handoff/KERNEL_STUDY_AND_REDESIGN_2026_11_17.md:156-159` | The old "state is a pure function of epoch, input and graph" invariant "is not true with IPIs and timers"; architecture was rewritten to say so. |
| `docs/handoff/DISPLAY_EPOCH_IMPLEMENTATION_PLAN_2026_11_01.md:39` | "Logging only metadata/hashes cannot reconstruct pixels. A replay recorder containing private document/network bytes needs its own sanctioned custody/retention boundary; diagnostic serial is not that authority." |

### Buffers and logs that exist (and are not a flight recorder)

| Existing mechanism | Exact pointers | Why it is not replay input |
|---|---|---|
| Kernel serial log ring | `kernel/src/console.rs:57-67` (`LOG_BYTES = crash_log::LOG_TAIL_BYTES` = 1 MiB, plus a 512 KiB `HEAD`), `console.rs:69-92` (`log_head` / `log_at`), `console.rs:288-300` (`write`, the tee from `kernel/src/serial.rs:56,62`); readers via `SYS_CRASH_LOG` op 6/7 (`crates/sex-pdx/src/crash_log.rs:59-72`, handled at `kernel/src/crash_log.rs:289`) | Text bytes, one global lock, oldest overwritten, a busy lock returns zero bytes, lines interleave from every core/domain. No ordinal, no checksum, no event kind, no guarantee of a total order. Useful as *evidence*, not as a replay journal. |
| Per-line serial record formatting | `crates/sex-pdx/src/serial_record_buffer.rs:7-56` (`CAPACITY = 256`, `emit` formats into a stack buffer, cuts at a character boundary with `...\n`, one transport call) | Bounds a line and avoids tearing; it is a diagnostic line, not a stored ordered stream. Anything over 256 bytes is lost. |
| Crash records / boot identity | `crates/sex-pdx/src/crash_log.rs:96-109` (512-byte record, `KERNEL_CAPACITY = 64`, disk ring at LBA 64..127), `:174-267` (`Record::encode`/`decode`, FNV-1a-64, `same_event`), `:341-351` (`fnv64`); kernel ring `kernel/src/crash_log.rs:26-27,115-120,238-307`; pstore persistence `kernel/src/crash_log.rs:41-70` | Records *why something stopped* (kind, PD, RIP, error, uptime, message), not the inputs that led there. 512-byte sectors, no ordinal/echo of replayable values. |
| UiIR | `crates/sex-pdx/src/uiir.rs:10-26` (sequence/epoch rules, 32-byte record, capacity), `:53-58` (`Record { sequence, epoch, kind, payload }`), `:160-170` (`poll` rejects sequence gaps and epoch regressions); pairing at `kernel/src/boot_memory.rs:575` (`init_uiir`); `KIND_FOCUS` at `uiir.rs:37` | The one ordered, epoch-checked channel. It is one producer→consumer transport (Shell→Display focus), not a system journal; no recorder consumes it; records carry one `u64` payload. |
| Shared rings | `crates/sex-lanes/src/ring.rs` (SPSC ring with head/tail; general transport), `crates/sex-pdx/src/ring.rs` (Vyukov MPMC `AtomicRing`) | Transport primitives. Neither assigns stable event ordinals, records kinds, or survives as canonical bytes. |
| Driver hardware-trace replay | `crates/harness/src/replay.rs:51-74` (`Ev::{Read,Write,CfgRead,CfgWrite,Irq,Time,Dma,Mark}`, `Trace`), `:292` (`Mode::{Strict,Loose}`), `:520` (`Player`); record lines `crates/harness/src/record.rs:63-111` | A host-side register-access player for one driver ("clock readings and DMA replies are handed out at the point of the run where they happened"). Excellent precedent for strict/loose replay semantics, but it is per-driver device I/O, not a whole-machine record. |
| Screen/desktop recording | `crates/sex-pdx/src/desktop_recording.rs`, `desktop_recording_capture.rs`, `recording_frame_bank.rs` | Records pixels/output. Out of scope for deterministic replay (and not interchangeable with it). |
| Test "replay" gates | e.g. `tests/paging_reclaim_replay.rs` | Re-run the same code from a fixture. No capture or playback runtime. |

There is **no epoch/input recorder, no event journal, no replay consumer** in active code.

---

## 2. Nondeterminism inventory (what a recorder must cover)

This is the minimal list implied by the code, not an exhaustive audit. "Record"
means: capture the value at the point it is consumed, keyed by a deterministic anchor.
Direct user/device bytes also need a payload journal (not in this slice).

| Source | Exact pointers at baseline | Replay treatment |
|---|---|---|
| Kernel tick | `kernel/src/interrupts.rs:17` (`TICKS`), `:525-577` (`timer_interrupt_handler`; increment on core 0 at `:543`), `:579-587` (preempt IPI handler), `:589-...` (`reschedule`); `kernel/src/scheduler.rs:685` (`tick_sliced`), `:750` (`should_preempt`) | Record the tick count/value each consumer sees. The handler also calls tick-driven work: `interrupts.rs:565-572` (`poll_self_wait_deadlines`, `program_workers::poll`, `console::tick`, `program_records::poll`). |
| Tick/clock readable from ring 3 | syscall 34 `GET_TICKS` at `kernel/src/syscalls/mod.rs:497-500`, wrapper `crates/sex-pdx/src/lib.rs:477-491`; wait-bound op 70 at `syscalls/mod.rs:533-541` | Every `get_ticks()`/`wait_self_ticks` result must come from the oracle on replay. |
| TSC | kernel: 31 `rdtsc` grep lines in `kernel/src` (e.g. `scheduler.rs:564,1022,1040`, `boot_cost.rs:16`, `cpu_account.rs:19`, `console.rs:251,446`); ring 3 directly: `crates/sex-std/src/sys.rs:314,322`, `crates/sex-media/src/lib.rs:526-538` (`monotonic_us`), `apps/web/src/rtc.rs:69` | **A ring-3 recorder cannot intercept any of these.** Must trap or rewrite: `CR4.TSD` makes ring-3 `RDTSC`/`RDTSCP` #GP (kernel then emulates from the journal), or binary rewriting/vDSO. Not implemented here. |
| Hardware entropy | kernel `kernel/src/entropy_source.rs:8-19` (`RDSEED` sample, CPUID gate), `:21-39` (`invoke`), syscall 72 at `kernel/src/syscalls/mod.rs:486-490`; `crates/sex-pdx/src/entropy_source.rs` (grant ABI). Direct ring-3: `crates/sex-std/src/sys.rs:311-330` and `:347-350` (`sys_read_entropy` = RDRAND else TSC mix), `crates/sex-pdx/src/restricted_helper.rs:524-532`, `crates/moan-plugin/src/nonce.rs:10-24`, `apps/web/src/rtc.rs:63-79`, `apps/settings/src/wink.rs:38`, `apps/sexgate/src/main.rs:45-60`, ... | Record/return the exact words consumed, or the seed before a PRNG. RDRAND/RDSEED have no simple user-trap bit: hide via CPUID + emulate, trap and rewrite instructions, or VM-exit. Must also cover userspace PRNG seeds. |
| Boot/PD identity | `kernel/src/crash_log.rs:41-47` (`boot_id = rdtsc() ^ rdrand()`, `BOOT_ID.store(id | 1)`), `kernel/src/pd/create.rs:41-48` (`rdseed` PD id) | Record as metadata; anything that branches on it must consume the recorded value. Replay bytes include `boot_id` in the header but never compare it. |
| Civil/network time | syscall 76 `kernel/src/syscalls/mod.rs:480-485`; `crates/sex-pdx/src/clock_source.rs:153-159` (`civil::SYS = 76`), `kernel/src/clock_source.rs:53-62` (`civil_ms` = CMOS reading + ticks offset); time-keeper sets it from the network | Record each `civil` result (and set operations); treat it as another `ClockRead`. |
| Interrupt delivery | `kernel/src/interrupts.rs:1013-1023` (`route_interrupt`: posts a fixed inbox message `[0xFF,1,0,0,0,0]` and unparks); `kernel/src/device_irq.rs:525-555` (`fire`: `PENDING` bits, notification, unpark, EOI); timer setup `kernel/src/apic.rs:211`, `:347` | Record vector→delivery order and each parked/unparked wake decision. Delivery is asynchronous and can be coalesced. |
| Scheduler order | per-core schedulers: `scheduler.rs:439` (`tick`), `:481` (`attempt_steal` use), `:685` (`tick_sliced`), `:750` (`should_preempt`), `:783`; `ARCHITECTURE.md:183-194` (one queue per core, work stealing, urgent queue, no preemption inside kernel) | Record every scheduling decision (task chosen), wake and deadline expiry; or constrain to one core + one runnable task initially. Cross-core order is unsolved. |
| PDX/IPC delivery order | `ARCHITECTURE.md:91-94` (per-domain inbound ring, reply credits); `spec/architecture.sexspec:867` (no sequence on invocations/replies/notices); `ARCHITECTURE.md:133-139` (only Shell→Display UiIR has sequence+epochs) | Record the exact sequence in which messages are delivered/woken — that order is itself nondeterministic. Kernel notices are posted from the timer, so tick=0 ordering matters. |
| Device completions / external bytes | driver paths: `servers/sexusb/src/xhci.rs`, `servers/sexnet/src/main.rs`, `servers/sexdrive` (DMA rings and completion events); `kernel/src/device_irq.rs` above | Need a byte/payload journal (`v2`), not just the 3×u64 scalar record. None built. |
| Boot/persistent state | `kernel/src/crash_log.rs` (pstore/adopted previous records), `crates/sex-pdx/src/crash_log.rs:55-58` (`OP_KEEP` retained pages), shell session restore; disk/image contents | The recorded run must start from a declared initial state (image digest + checkpoint). Any changed prior state (crash records, saved session, disks) makes a boot a different input. Not covered. |

Counted baseline (reproducible):

```
grep -rn '_rdtsc()' crates apps servers sex-rt --include='*.rs' | grep -v '/tests/' | wc -l   # 32 lines, 29 files
grep -rn 'rdrand'  crates apps servers sex-rt --include='*.rs' | grep -v '/tests/' | wc -l   # 41 lines, 18 files
grep -rn '_rdtsc\|rdtsc()' kernel/src --include='*.rs' | wc -l                              # 31 lines
```

The grep lines include comments, but even the instruction sites alone make the
point: **whole-machine replay cannot be a ring-3-only observer.**

---

## 3. Design — the smallest useful slice

### The model

**Replay by re-execution of a deterministic machine.** Record only the values
that enter it from outside, at the deterministic point where they are consumed.
On replay, the same code runs again and the journal answers each request. A
`Mark` record asserts a digest of chosen state at a point; a digest mismatch is
the first visible divergence. This is an *input journal*, not an execution trace:
the state is recomputed rather than stored (that is the snapshot-fork moonshot).

**Anchor.** Every record carries `anchor` (u64): a deterministic program point —
the model uses its step number; a real implementation would use a per-task
logical counter incremented at every deterministic boundary (syscall return,
wait wake, IPC receive). A request is matched by the exact next
`(anchor, kind, source)` triple. This is stronger than matching kind alone and
catches reordered or skipped consumption early.

### FRX1 bytes

Little-endian, fixed-size, checksummed. All constants live in
`crates/sex-flight-recorder/src/lib.rs:37-48` (`MAGIC = "SEXFRC01"`, `VERSION = 1`,
`HEADER_BYTES = 64`, `RECORD_BYTES = 56`, `FLAG_PREFIX_LOST = 1`,
`PAGE_RECORDS = 72`). Layout comments: `lib.rs:170-172` (record) and
`lib.rs:364-368` (header).

**Header — 64 bytes**

| Off | Size | Field |
|---|---|---|
| 0 | 8 | magic `SEXFRC01` |
| 8 | 2 | version (1) |
| 10 | 2 | header bytes (64) |
| 12 | 2 | record bytes (56) |
| 14 | 2 | flags (bit 0 = `PREFIX_LOST`) |
| 16 | 8 | boot id (metadata; never compared by replay) |
| 24 | 8 | first ordinal in this trace |
| 32 | 8 | record count |
| 40 | 8 | reserved, must be 0 |
| 48 | 8 | FNV-1a-64 of all record bytes |
| 56 | 8 | FNV-1a-64 of header bytes 0..56 |

**Record — 56 bytes**

| Off | Size | Field |
|---|---|---|
| 0 | 8 | ordinal (assigned by the ring, never reused) |
| 8 | 8 | anchor |
| 16 | 1 | kind (see `Kind`, `lib.rs:54-98`: ClockRead=1, TimerTick=2, Entropy=3, Irq=4, DeviceCompletion=5, IpcDelivery=6, Reschedule=7, Mark=8, Fault=9) |
| 17 | 1 | reserved, must be 0 |
| 18 | 2 | source (recorder-chosen locus: core/domain/label) |
| 20 | 4 | reserved, must be 0 |
| 24 | 8 | a |
| 32 | 8 | b |
| 40 | 8 | c |
| 48 | 8 | FNV-1a-64 of record bytes 0..48 |

`Mark` uses `a` = mark id, `b` = state digest. `Fault` uses `a` = status word
seen, `b` = state digest. Four bytes of reserved fields are checked zero so a
future version can extend without ambiguity. FNV-1a-64 is the checksum
`crates/sex-pdx/src/crash_log.rs:341-351` already uses; it is a corruption
check, **not authentication**.

Why these choices:

- **Fixed 56-byte slots**: the ring is an array; a 4 KiB page holds exactly
  `64 + 72·56 = 4096` bytes. One page is one candidate per-source trace page.
- **No wall-clock field, no creation time**: identical inputs and a fixed boot id
  produce identical bytes (`tests/host.rs:198-228`). Time is a recorded value,
  not metadata.
- **Ordinal is never reused**; when the ring overwrites, `first_ordinal > 0` and
  the header flag says the prefix is gone. A parser rejects a flag that
  disagrees with `first_ordinal`, non-contiguous ordinals, a length that is not
  `64 + count·56`, any record/header/body checksum mismatch, a bad kind, or
  non-zero reserved bytes (`Trace::parse`, `lib.rs:377-444`).

### Ring and replay semantics (the part the prototype proves)

- `Ring<CAP>::push` (`lib.rs:255-267`) assigns the next ordinal, writes slot
  `ordinal % CAP`, and when full overwrites the oldest; `first_ordinal()` /
  `omitted_prefix()` expose exactly what was lost. Capacity `CAP` is const;
  `Ring::new` requires `CAP > 0`.
- `Ring::encode_into` (`lib.rs:304-340`) writes a complete trace. No allocation
  is required: caller passes `&mut [u8]`.
- `Replay::new` (`lib.rs:496-502`) **refuses** a trace with `first_ordinal != 0`
  (`Error::PrefixLost`) — a wrapped ring cannot be replayed from zero without a
  checkpoint (deliberately not in this slice; see risks).
- `Replay::take(anchor, kind, source)` (`lib.rs:513-533`) requires the exact
  next record. Different anchor → `Anchor { index, recorded, requested }`;
  different kind → `KindMismatch`; different source → `SourceMismatch`; no
  record left → `Missing`. The index in the error is the first divergence.
- `Replay::mark` (`lib.rs:535-546`) does the same for a Mark and reports
  `MarkDigest { index, id, recorded, computed }` on a changed state digest.
- `Replay::finish` (`lib.rs:548-558`) returns `Unconsumed` for anything left
  after the boot stops — extra records do not silently pass.
- All errors are a single `Error` enum (`lib.rs:100-129`), total over untrusted
  bytes.

### What a real ring-3 recorder would add (NOT built here)

1. **Source rings / tap points in the kernel.** Per-core (or per-source) BOOT-
   paired pages with the 64-byte header + 72 slots, single writer, drained by a
   recorder server (same shape as `init_uiir`). The kernel currently has no
   such tap. Instrument only the sites in §2. The recorder itself stores no
   policy state; it drains rings and writes FRX via SexFiles (or a dedicated
   ring; the crash-log LBA ring at `crates/sex-pdx/src/crash_log.rs:101-109`
   is one placement precedent).
2. **An oracle for replay.** Clock/entropy/irq/wake answers come from the
   journal instead of hardware. For ring-3 `RDTSC` that means `CR4.TSD` (or
   rewriting), and for `RDRAND/RDSEED` CPUID hiding plus emulation/rewrite or a
   VM exit. Without that, a live replay cannot even be attempted honestly.
3. **Initial state + checkpoint.** Record the image digest (and anything
   mutable at start: crash history, session, disks) and snapshot state at
   chosen marks, so a wrapped ring can resume and a mark can be compared.
4. **A single-core path first.** On one vCPU with one runnable anchored task the
   total order is the anchor order. SMP/IRQ concurrency needs a merge protocol
   (per-core streams + a commit record, or a recorder-assigned global ordinal);
   this is unsolved and must not be claimed.
5. **Payload journal (`v2`).** Today's record is three scalar words. Packet,
   key, disk, file and document bytes need a length-delimited blob store keyed
   by record ordinal, with its own digest and a custody/retention boundary
   (the §1 quote says diagnostic serial is not that authority).

---

## 4. Prototype, tests, commands

Files (all new, all in the worktree):

| File | Lines | Notes |
|---|---|---|
| `crates/sex-flight-recorder/src/lib.rs` | 559 | `#![no_std]`; no dependencies. Format constants `:42-48`; `Kind` `:54-98`; `Error` `:100-129`; `fnv64` `:140-148`; `Record` `:174-233`; `Ring` `:240-340`; `Trace` `:369-480`; `Replay` `:488-558`. |
| `crates/sex-flight-recorder/Cargo.toml` | 20 | Standalone workspace (deliberately not in the root workspace members; no Cargo.lock change). Description says "host prototype". |
| `crates/sex-flight-recorder/tests/host.rs` | 527 | 12 `#[test]`s + the modelled boot; list below. |
| `crates/sex-flight-recorder/examples/boot_mark.rs` | 237 | `boot::<Oracle>` model `:102-138`; `replay` `:147-156`; `main` `:159-237`; marks at steps 20/33. |
| `scripts/flight_recorder_host_gate.sh` | 22 | runs `cargo test --offline ...` (`:14`), then the example to a temp path (`:19-20`), then a PASS line (`:22`). |

`Cargo.lock` is ignored by the root `.gitignore:13`, so the gate does not use
`--locked`; the crate has zero dependencies so `--offline` resolution is local.

### The modelled boot (`tests/host.rs`)

34 steps (0..=33) consume **70 records**, deterministic given the values:

- `TimerTick` every step; `ClockRead` on even steps; `Entropy` every 5;
  `Irq` every 7; `DeviceCompletion` every 11 (steps 0, 11, 22, 33);
- `Mark(READY)` at step 20; the completion at step 33 has a **deliberate
  low-bit fault** (forced by the recording oracle), producing a `Fault` record
  and `Mark(FAULTED)`; the boot stops there;
- state mixes each consumed value; the recorder's `Chaos` is SplitMix64.

Values are keyed by `(step, kind, source)`; recording and replay run the same
`boot()` function with a record oracle and a strict replay oracle.

### Tests (all pass)

| Line (`tests/host.rs`) | Test | What it pins |
|---|---|---|
| 198 | `record_encode_parse_replay_one_boot_to_two_marks` | 70 records, 2 marks, state equal on replay, byte-stable re-record, replay twice equal |
| 231 | `corrupt_bytes_and_bad_lengths_are_rejected_before_replay` | record 0 and record 3 checksum, magic, version, header checksum, body checksum, truncation, small encode buffer |
| 272 | `a_changed_value_diverges_at_the_first_mark` | flip one entropy value (valid re-checksummed trace) → `MarkDigest` at the READY mark index |
| 304 | `dropping_a_record_stops_replay_at_that_record` | missing record → `KindMismatch` at that index |
| 338 | `dropping_an_anchor_moves_the_first_divergence_to_the_anchor_check` | missing whole anchor → `Anchor` mismatch |
| 372 | `a_truncated_valid_trace_is_missing_the_next_value` | valid prefix → `Missing` at the next consume |
| 400 | `an_extra_record_is_unconsumed_at_the_end` | appended record → state OK, then `Unconsumed` |
| 431 | `a_changed_source_is_a_divergence_at_record_zero` | `SourceMismatch` |
| 447 | `a_changed_anchor_is_a_divergence_at_record_zero` | `Anchor` |
| 463 | `the_ring_wraps_by_overwriting_and_replay_refuses_a_lost_prefix` | 20 pushes in ring 8 → ordinals 12..19, flag set, `PrefixLost` refused |
| 488 | `empty_trace_and_page_sizing_hold` | empty trace valid; `64 + 72·56 == 4096`; FNV-1a-64 `"foobar"` vector |
| 506 | `header_flag_must_agree_with_the_first_ordinal_and_reserved_bytes_are_zero` | inconsistent flag, header reserved, unknown flags |

### Commands run (observed)

```
cd /Users/xmacbookm5/Projects/Sex/.worktrees/moon-flight-recorder
./scripts/flight_recorder_host_gate.sh
#   test result: ok. 12 passed; 0 failed; 0 ignored
#   [flight_recorder.boot_mark] trace=.../boot-mark.frx records=70 bytes=3984
#       boot_id=0x5eedb00700000001 marks=2 state=0x184a15a780d97c96 replay=ok
#   [flight_recorder.boot_mark] falsifier=changed_entropy caught=1 first_diverge=mark
#       index=42 id=0x5245414459000001 recorded=0xb1640d4c3dbd913a computed=0xb165790c3dbd913a
#   [gate.flight_recorder_host.result] PASS
#       scope=frx1_format_ring_replay_model_not_kernel_or_live_boot

RUSTFLAGS='-D warnings' cargo test --offline \
  --manifest-path crates/sex-flight-recorder/Cargo.toml     # 12 passed, no warnings
cargo run --offline --manifest-path crates/sex-flight-recorder/Cargo.toml \
  --example boot_mark -- /tmp/boot-mark.frx                   # same output, file readable
```

`cargo clippy` is not installed for the pinned `nightly-2026-07-22` toolchain, so
clippy was not run. No workspace build, kernel build, image build, QEMU boot, or
hardware probe was run. The prebuilt main-checkout ISO is from 2026-11-17, older
than this baseline, so it was not used as evidence.

---

## 5. Concrete probe and first falsifier

### P0 — host probe (done here)

Record one modelled boot to `Mark(READY)`, continue to the deliberate device
fault, encode FRX1, write/read a file, parse, replay, and confirm the digest at
both marks. Then change one recorded value, rebuild a *valid* checksummed trace
with that value, and confirm replay fails at the READY mark (index 42, above).
This is the end-to-end "record → bytes → replay one boot to a mark" slice; it
does not test any SexOS kernel code.

### P1 — the first live probe (designed, NOT run)

1. Single vCPU QEMU boot; kernel taps only the §2 sources, into one per-source
   FRX ring. Start at the same image digest.
2. Record a boot to a first mark, e.g. `boot.mark.ready` when shell ready:
   write `Mark(anchor, digest)` where digest covers a named deterministic state
   (for example a checksum of the ready service set + shell state, defined in
   the probe's own code). Stop at the mark and write the ring as FRX1.
3. Replay the kernel + same inputs with the oracle; every consume is
   `Replay::take`/`mark`. Compare the digest at the mark; any error names the
   first differing index/anchor/kind.
4. Precondition: virtualize ring-3 `RDTSC`/`RDRAND` first (see §2). Without it
   the probe is expected to diverge at the first untrapped read.

**First falsifier (already true today).** A ring-3-only recorder cannot see
ring-3 `RDTSC`/`RDRAND`: with the grep counts above, code such as `sex-std`'s
`sys_read_entropy` (`crates/sex-std/src/sys.rs:311-330`) or `monotonic_us`
(`crates/sex-media/src/lib.rs:528-538`) receives fresh hardware values the
recorder did not record. On a replay, the first such execution makes the next
Mark digest differ while no `ReplayError` was raised — that falsifies "the
journal is complete". The host analogue is the changed-entropy test: it is
caught only because the fake oracle reads from the journal.

**First live falsifier.** Record one boot to the first mark and replay it. If
every recorded value was consumed at the same anchor and the state digest at
the mark still differs (or the replay needs a value that is not in the
journal), the anchor-plus-input-journal model or the source coverage is wrong;
stop and diagnose. If replay finishes and the digest matches, that is the
first positive result, still only for that boot and that mark. Two unrecorded
boots differing is expected and is not a falsifier; it is the reason to record.

---

## 6. Risks / unknowns / non-claims

- **No live or kernel evidence.** Everything here is host-only. No full
  determinism, no coverage of actual boot nondeterminism, no boot-to-mark
  execution of SexOS.
- **Direct ring-3 TSC/RDRAND is the critical blocker.** `CR4.TSD` is a kernel
  change; RDRAND/RDSEED need masking/emulation/rewrite. Any code path using
  them outside the journal invalidates "complete".
- **Ordering on SMP and IRQs is unsolved.** Anchors work for one deterministic
  task sequence; cross-core delivery has no global sequence today
  (`spec/architecture.sexspec:867`). A recorder-assigned global order could
  perturb scheduling; per-core streams need a merge rule.
- **Ring overflow → no replay.** `Replay::new` refuses a lost prefix; resuming
  requires a checkpoint/snapshot (couples to the snapshot-fork moonshot), not
  built here. There is no drop policy beyond "prefix lost".
- **Coverage is scalar only.** No byte payloads (keys, packets, disk, document
  content), no variable-length payload, no compression, no random access, no
  partial replay. `a/b/c` are 64-bit words.
- **Timing-dependent code paths.** Branching on `rdtsc` deltas changes the
  consumed anchor sequence; the journal must supply the value the original
  observed, and replay timing itself will differ. Does not mean the value
  branch reproduces without trapping time. Probe only on the recorded path.
- **Initial state.** Boot input includes disk content, saved session pages
  (`OP_KEEP`), previously adopted crash records/pstore. The prototype has no
  initial-state checkpoint or digest; two nominally identical images can still
  have different boot state.
- **Privacy/custody.** A real trace of inputs may contain private bytes;
  diagnostic serial is explicitly not an appropriate boundary
  (`docs/handoff/DISPLAY_EPOCH_IMPLEMENTATION_PLAN_2026_11_01.md:39`). FNV is
  not tamper-evident authentication. No retention policy is defined.
- **Perturbation.** Draining rings in ring 3, taking locks and writing records
  can change scheduling/timing. Per-source single-writer rings are needed to
  keep this cheap; still unproven.
- **Not wired.** The crate is its own workspace (no root `Cargo.toml`/lock
  change) and the gate is not in CI. It is a reviewable prototype only. A real
  wiring needs a workspace member decision and a kernel-side API.

---

## 7. Next steps (ordered, smallest first)

1. Kernel: define one per-source FRX ring page (64 B header + 72×56 B records)
   with a BOOT-granted drain capability; tap only `GET_TICKS`, timer tick
   delivery, entropy returns, civil time. Reuse the already-specified record
   bytes rather than inventing a second format.
2. Close the TSC/RDRAND hole (`CR4.TSD` + emulated read; RDRAND via CPUID/rewrite
   or trap), or explicitly restrict the first probe to a build with no direct
   ring-3 use.
3. Single-core boot to `boot.mark.ready`: record, write FRX1, replay under the
   oracle, compare the mark digest. This is the first live falsifier from §5.
4. Add initial-state digest and a checkpoint at marks so a wrapped ring can
   resume; only then add SMP ordering.
5. Add the byte-blob journal with digest + custody policy.
6. Wire the existing host gate into CI and move the crate into the root
   workspace once reviewed.
