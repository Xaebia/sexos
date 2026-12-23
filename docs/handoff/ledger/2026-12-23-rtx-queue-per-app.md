# RTX: a GPU queue per program, and a fault stays with its program (2026-12-23)

Before: every program on the RTX shared one channel and one GPU address space. Mesa gives
each program the same GPU addresses, so two of them mapped over each other: on x17 v621
starting Doom beside Fernbank faulted 3 of 3 times. The service kept the first fault for
good, so one program's fault ended the GPU for all of them until a restart.

Now:
- Seven lanes (program slots 1 to 7), each with its own channel and address space. A new
  program gets an empty one, never a shared one; an eighth program is told BUSY. All lanes
  use one pool of up to 4 GiB of video memory.
- A fault is settled by the channel GSP-RM names. A page fault is announced first and named
  by a second notice; if none comes within 1 s and only one lane still owes work, it is that
  one. The other lanes go on.
- The faulted lane is stopped and freed. Its programs see LOST; when they have left
  and their memory is back, it opens again on the same video memory and DMA.
- A batch that finds the 512-entry GPU ring full is parked and goes on later. The service
  answers the other programs meanwhile. 10 s without progress loses that context.
- A blocked access by any device behind the IOMMU is logged; it used to stop the service.
- `run gpufault` crashes the GPU on purpose and checks that its program is told.

Removed: the `lab-nvk-fault-reset` build. Its retry never completed on the x17.

Reusing a lane's memory comes from the kernel lanes thread's rewrite of drafts #1658 and
#1664 to #1667.

x17 v623: Doom started beside Fernbank 3 of 3 times without a fault, and Fernbank went on
through two faults of another program. The faulted lanes did not come back (2 of 2): GSP-RM
announces one fault several times, and a repeat during the teardown counted as a new one.
Repeats that name a lane under repair are now dropped, and a teardown or reopening fails
only on its own lane's fault. x17 v625: 12 rebuilds in a row, about 600 ms each.

x17 v625 and v627: when `gpufault` crashed its lane, the program drawing on another lane
froze for good. Two causes:
- Doom, every time: `pause_for`, used all through a repair, answered every waiting message
  with a refusal. A KICK sent in those 600 ms was gone, Mesa does not read its answer, and
  the game waited for a point that was never queued (`point=20912 sealed=20911`). Program
  exits and new sessions were refused the same way. While programs are served, messages now
  stay in the inbox. A WAIT_POINT for a point the service has not seen reads the ring again
  (`phase=kick_missed`).
- Fernbank, at the second fault: its channel stuck in a context switch, and later GSP-RM
  stopped answering. The first `phase=schedule` line shows the runlist still switched off by
  GSP-RM's own recovery when this service sent STOP_CHANNEL. Likely cause, not proven. A
  faulted channel is now left alone until that recovery is over (`phase=lane_recovery`) and
  then only freed, as Linux does. RESET_CHANNEL and CLEAR_FAULTED_BIT are gone too.

Closing a session or context now ends the loans of its ring and status pages. Before, a
program could open four sessions in one run and the fifth was refused (its 16 loans were
used up), and it still saw the pages that the lane's next program got.

Also: a lane that owes work and stands still for 1 s gets its doorbell rung again
(`phase=lane_stalled`); after 10 s its programs are told and the lane is rebuilt
(`phase=lane_lost`). `phase=schedule` prints the runlist registers and every lane's channel
state after each step of a repair. The two fixes have not run on the x17 yet.

Checked: host tests and the x86_64-sex build
(`scripts/x17/checks/pr-rtx-queue-per-app.toml`).

x17 v628 (both fixes above): Doom drew on through five faults (303 to 341 fps). Fernbank still
froze at the first one: the engine stood on its channel with the context marked for reload,
and the later STOP_CHANNEL left GSP-RM silent. Two more changes, not run on the x17 yet:

- Every lane asks for compute preemption between thread groups (`phase=preempt_mode`).
  Without it the GPU waits for a whole dispatch, tens of ms for Fernbank's ray tracing. That
  this is why the recovery fails is a guess.
- A lane that stands still for 10 s has its engine reset (`phase=lane_reset`) instead of
  being stopped, so that the other programs keep the GPU. `phase=engine` prints the context
  switcher's registers at that point.

x17 v631: `phase=preempt_mode` is Ok on every lane, Fernbank froze all the same, and the new
engine reset gave the RTX back to the other programs (Doom 345 to 430 fps right after). The
first `phase=schedule` line shows the engine saving Fernbank's context while GSP-RM preempts
the whole runlist; 3 ms later the context is marked for reload and never gets going. Reading
(a guess): GSP-RM resets the engine before a long graphics pass is off it, and that pass is
lost. Compute preemption does not cover graphics passes with ray queries.

- Commands at an address where the program has nothing bound are refused by the service
  (`phase=exec_refused`): only that queue is lost, and the GPU never faults.
- `gpufault` now faults in three ways, 3 s apart: such commands, a write by the graphics
  engine, and a semaphore release by the command fetcher. The last one still reaches the
  GPU, so it can still freeze a program with long graphics passes until the 10 s reset.
- A lane's page tables are used again when its program has left. They ran out after a few
  programs at different addresses ("vram_exhausted", now `page_tables_full`; Zebra on v631
  after Fernbank, elopetest and bobbinsuite). Video memory itself was given back all along.
