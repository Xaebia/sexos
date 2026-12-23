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
- The faulted lane is reset, cleared and freed. Its programs see LOST; when they have left
  and their memory is back, it opens again on the same video memory and DMA.
- A batch that finds the 512-entry GPU ring full is parked and goes on later. The service
  answers the other programs meanwhile. 10 s without progress loses that context.
- A blocked access by any device behind the IOMMU is logged; it used to stop the service.
- `run gpufault` crashes the GPU on purpose and checks that its program is told.

Removed: the `lab-nvk-fault-reset` build. Its retry never completed on the x17.

The reset order and reusing a lane's memory come from the kernel lanes thread's rewrite of
drafts #1658 and #1664 to #1667 (64 forced faults in one boot on the x17, v605).

x17 v623: Doom started beside Fernbank 3 of 3 times without a fault, and Fernbank went on
through two faults of another program. The faulted lanes did not come back (2 of 2): GSP-RM
announces one fault several times, and a repeat during the teardown counted as a new one.
Repeats that name a lane under repair are now dropped, and a teardown or reopening fails
only on its own lane's fault. That fix has not run on the x17 yet

Checked: host tests and the x86_64-sex build
(`scripts/x17/checks/pr-rtx-queue-per-app.toml`).
