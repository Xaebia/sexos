# Pager: a repeated exit hint for a row's earlier run is dropped

2026-12-23. Merge queue job 158750265657 ("Programs run programs") ended with
`[sext.fatal] SEXT_APP_RETIRE status=5`.

Cause: the kernel repeats a row's exit hint to the pager until the row is retired
(`app_resources::poll_exit_notifications`). A copy can still be unread when the retire
succeeds. The pager accepts a hint when the row's catalog entry names the hinted task,
which is still true for a retired row. If the Shell begins the row's next run before the
pager asks to retire again, the kernel answers for the new run: LIVE (5) while it runs,
or the new task once it has ended. The pager treated LIVE as fatal and asserted on the
task.

Change: `servers/sext/src/retire_hint.rs` decides what an answer means; LIVE or another
task drops the hint with `[sext.app.hint.stale]`. Any other refusal is still fatal. The
new run gets its own hints when it ends, so nothing is lost. No kernel change, no ABI
change.

Proof: `tests/sext_retire_hint.rs`, run by `scripts/service_custody_host_gate.sh`.
Not proven: the race itself was not reproduced under QEMU; the queue's "Programs run
programs" job covers the path.
