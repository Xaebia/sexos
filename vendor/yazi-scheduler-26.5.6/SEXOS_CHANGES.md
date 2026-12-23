# yazi-scheduler 26.5.6 for SexOS

`src/process/shell.rs`: SexOS has no `sh`; on std's Hermit target an opener's command runs
its words directly (quotes group words; `$@`/`$*` = the selected files, `$0`/`$1`.. one each).
Pipes, `&&` and variables need a shell. Marked `SexOS`.
