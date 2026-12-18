---
trigger: always_on
description: Losslessly prune finished git worktrees and scratch build caches immediately after push/merge (and on a 30-minute sweep) to prevent SSD exhaustion without ever losing unpushed work.
---

# Lossless Worktree & Build-Cache Hygiene

Multi-agent development in `Sex` creates many parallel git worktrees and multi-GiB Rust `target/` directories. Follow this policy on every task to keep disk space healthy without ever losing work:

## 1. Immediate Post-Task Cleanup (Default)
Whenever you (or a subagent you spawned) finish pushing a branch, updating a PR, or merging a PR:
1. Verify the worktree is **100% clean** (`git -C <wt> status --porcelain` is empty).
2. Verify `HEAD` is **safely pushed** to a remote (`git -C <wt> branch -r --contains HEAD` is non-empty, or `HEAD` is an ancestor of `origin/master`).
3. Immediately remove the finished worktree:
   ```bash
   git worktree remove <wt>
   git worktree prune
   ```
4. Delete any temporary `CARGO_TARGET_DIR` created for that task (e.g. `rm -rf /tmp/sexos-*`).

## 2. Never Accumulate Per-Worktree `target/` Directories
- Always pass an ephemeral `CARGO_TARGET_DIR=/tmp/sexos-<short-task>` when running `cargo` inside a worktree, and `rm -rf` it once tests/builds pass and the branch is pushed.
- Never leave multi-GiB `target/` caches inside `.worktrees/*/`.

## 3. 30-Minute Lossless Sweep (Multi-Agent Safety Net)
During heavy multi-agent waves (or whenever free space on `/System/Volumes/Data` drops below `40 GiB`), sweep `.worktrees/` every ~30 minutes using **strictly lossless** guards:
- **Skip active worktrees:** Never touch a worktree with files modified in the last **30 minutes** (avoids racing sibling agents).
- **Skip dirty worktrees:** Never remove a worktree where `git status --porcelain` is non-empty.
- **Skip unpushed commits:** Never remove a worktree unless `HEAD` is reachable from a remote ref (`origin/*` or `surculus/*`).
- **Skip protected build artifacts:** Never delete `.worktrees/perf-streamtube-4k60-zero-drop/target/ffmpeg` (`SEXOS_FFMPEG`) or any explicitly pinned preview/staging directory.
- **Prune safely:** For every worktree that passes all checks above, run `git worktree remove <wt>` (without `--force`) and finish with `git worktree prune`.
