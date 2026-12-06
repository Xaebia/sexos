# sysinfo 0.39.6 for SexOS

Upstream sysinfo 0.39.6 from crates.io (tests, benches, examples, test_bin removed) with a
backend for std's Hermit target (SexOS programs). Changes are marked `SexOS`.

- `src/lib.rs`: `target_os = "hermit"` selects `src/sexos` (before the `unknown` fallback).
- `src/sexos/`: copied from `src/unknown`; `system.rs`, `cpu.rs` and `process.rs` read
  syscall 87 through `sex_std::sex_pdx` (`system_stats` and `mesh_stats`), the numbers
  the system monitor shows:
  - CPUs: one per core, busy share from each core's idle cycles between refreshes
    (all cores show the average on a kernel without per-core answers).
  - Memory: program memory limit and pages lent (`mesh_stats::memory`), else free pages.
  - Processes: each domain that ran or has a name; pid = domain, name = its 16-byte name,
    memory = pages held, CPU % = `tenths_of_core` between refreshes, CPU time from cycles
    over the measured TSC rate; a new run in the same domain starts over.
  - Kill/Term: Shell's `end_program` (only the focused program may ask).
  - No swap, load average, users, disks, networks or temperatures yet.
- `Cargo.toml`: sex-std dependency on Hermit.
