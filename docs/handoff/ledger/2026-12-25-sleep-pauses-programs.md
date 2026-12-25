# Sleep pauses programs

While the desktop sleeps (`power::CTL_SLEEP` with value 1, sent by Shell for the lid and
the sleep command), programs get no processor time. Services run on, so the lid, the
power button, the fans and a flush to disk still work.

## What the kernel does

- `hal::acpi::sleeping()` reads the flag the `CTL_SLEEP` arm already keeps.
- `scheduler::asleep(pd)` is true for a program row, a program record or the browser
  (`scheduler::untrusted`) while that flag is set.
- Admission (`Scheduler::admit`) puts such a task in `scheduler::FROZEN` in place of a
  run queue. The task keeps its one admission token, as in any other queue.
- A program that is on a core leaves it: at the next timer tick from user mode when
  nothing else is ready (`interrupts.rs`, the branch that already took an ended task
  off its core), at any switch, and at any wait in the kernel
  (`wait_for_local_resume_or_switch`, before the local resume). `scheduler::freeze`
  sends every other core a preempt so this happens at once.
- On `CTL_SLEEP` with value 0, `scheduler::thaw` moves every held task to its home
  core's queue and the kernel prints `[sched.sleep.thaw] programs=N`. A turn of any
  core also thaws what is left once the flag is clear.

## Limits

- A program inside a system call is not stopped there; it leaves at its next wait or at
  its next timer tick in user mode.
- `FROZEN` holds 1,024 tasks. One more is refused and admitted again later, the same
  way a full run queue is handled.
- A program that is told to end while held is ended when the desktop wakes.
- GPU work from programs stops because the programs stop. The desktop's own services
  (Display, the GPU service) are not paused by this change.

## Checks

- `scripts/laptop_power_gate.py` waits for the thaw line after the lid opens.
- x17: a busy program before the lid closes, no output from it while asleep, output
  again after the lid opens.
