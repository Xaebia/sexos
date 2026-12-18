# Merge queue reaper: run when a queue group is created

Date: 2026-12-17
File: .github/workflows/mq-reaper.yml

The reaper (#1468) was scheduled every 10 minutes, but GitHub dropped most scheduled
ticks while the runners were busy: it ran about once every 6 hours from 2026-12-15 to
2026-12-17. It now also runs on `workflow_run` (Rust CI, requested) when that run is a
merge_group run: every new group is the moment older groups may have been dropped.
PR runs skip the job (no runner used). The schedule stays as a backstop.
