# RTX: one program's GPU wait no longer holds up the others (2026-12-23)

Before: a `WAIT_POINT` was answered inside the call, so the GPU service sat in it for up
to 200 ms. Every other program's submit, bind and wait stood still meanwhile, and in the
waiting program itself the NVK client's call lock kept its other threads from submitting.

Now:
- `serve_until_release` keeps a `WAIT_POINT` that must wait in a table (one per client) and
  goes on serving. `Service::finish_waits` answers it on the pass after the completion
  interrupt; `Service::idle` is the loop's sleep while work is in flight (1 ms at most).
- Status page: the word after `lost` (`reserved` in Rust, `flags` in the winsys) now holds flags. Bit 0, `STATUS_LIVE`, says the service
  keeps `completed` current by itself. Same size and offsets; older programs ignore it, and
  a newer program on an older service reads 0 and calls `WAIT_POINT` as before.
- The NVK client watches a live page instead of calling: no call and no lock. After 1 s
  without the point it asks the service once, because only that call reports a GPU fault.
- The 150 us spin at the start of a held wait is gone on this path.

Contains PR 1688 (status pages republished while work is in flight).

Not changed: the diagnostic serve loops (`serve`, `serve_lanes`) and the fault lab still
hold waits. A submit that finds the 512-entry GPU ring full still blocks the service.

x17: Doom and Fernbank frame times and `phase=time` before and after; then both at once.
