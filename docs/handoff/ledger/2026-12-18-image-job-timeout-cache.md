# Image job: 120 min limit, master target cache saved even on timeout

After 1501 (RTX driver fold) changed many crates, PR image builds that started
before master's next target cache was saved (12:47Z) rebuilt nearly everything:
1514's build took 5,250 s (Splicy Studio 2,034 s, sexgpu_nv 853 s) and hit the
image job's 90 minute limit, so the boot never ran. The same applies to a master
push build after a big change: when it timed out, the target cache was never
saved and every following run started cold again.

- `image` job limit 90 -> 120 min; the build step itself stops at 105 min.
- The master target cache is saved with `always()`, so a failed or timed-out
  master build still leaves what compiled for the next run.

Same day, later: in the 1533 group (Organza adds a crate, so Cargo.lock changed)
Proof builds (views) and (app-resource) hit their 80 min limit while runners were
full, and the 145 min waiters of 1540 and 1537 were cancelled while deeper groups
were still running. Proof builds (all and crash) now get 120 min; a merge-queue
waiter gets 300 min.
