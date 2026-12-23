# retire() waits for a run's watchers (why=4)

- x17 v607: Fernbank panicked while the RTX was working. retire() ended the run's loans
  (end_loans, then iommu::end_client unmaps them) once the 31 holders had acked, before the
  GPU service's watched-exit handler had drained and unbound the run's 111 pins. The RTX
  faulted on a page whose loan the kernel had ended (`[iommu.fault] device=01:00.0
  owner_pd=53`), and the NVK service stopped for every program until a restart.
- kernel/src/app_resources.rs retire(): new wait why=4 while a watcher of the ended run has
  not unwatched, up to its fourth notice (tell_watchers' own counter, about 0.25 s while the
  exit scan is busy). It is a courtesy wait, not a safety property: a hung watcher still ends
  in the same contained IOMMU fault as before.
- Effect on program rows: a row with a watcher is released up to ~0.25 s later, so the next
  start on that row can wait that long.
- Host case in tests/app_resources_runtime.rs (scripts/app_resources_host_gate.sh): a watcher
  with three notices holds retire at RETRY; after its fourth it goes through.
