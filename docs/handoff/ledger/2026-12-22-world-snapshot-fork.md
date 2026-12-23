# World snapshot rewritten, with fork and switch, for 346 fewer kernel lines

- `kernel/src/world_snapshot.rs` (syscall 112) now does snapshot, restore, fork, switch and
  drop in about 150 lines; it was 601 with snapshot and restore only. kernel/src 29,179 ->
  28,833 and kernel-mode code -322 (spec/kernel_budget, spec/privileged_budget).
- Entering a world writes the registers `syscall_entry` saved back in place and returns from
  the syscall. The old code built a second task context and switched to it.
- No reference counts: a page is shared exactly when both worlds name the same frame
  (`crates/sex-kernel-rules/src/world_leaf.rs`, tests/world_leaf.rs).
- Fixed: copies came from the program frame pool although a record's pages belong to the
  record pool, so every snapshot moved pages between the two. Both now use the record pool,
  and its free count is the same after `DROP` as before `SNAPSHOT`.
- CI now runs both proofs, which it did not before: `scripts/world_leaf_host_gate.sh` (host
  jobs) and `scripts/world_snapshot_gate.py` (boot job, `spawn worldprobe 1`).
- Limits: program records only, one record with a second world at a time, no app rows. Nothing
  in the system uses it yet.
- Booted in QEMU with 1 and 4 cores, with and without protection keys: every digest right, 1010
  free record pages before and after.
