# x17 image trains

One laptop, one OTA thread and a ~25 minute image build made x17 proof the slowest
serial step of every lane: each thread asked for its own build, a newer patch restarted
it, and checks waited for Andreas's eyes. Trains batch every queued change into one
image on a fixed cadence and check it without anyone watching.

## Proof classes

Every slice names the cheapest proof that shows it works. Only P3 needs a train.

| Class | What proves it | x17 image? | Cost |
|---|---|---|---|
| P0 | CI and QEMU gates on the PR | no | the PR's own CI |
| P1 | push one program to `/bin` over the tether (`tether_host.py push-file`), run it | no | minutes |
| P2 | hot-swap one running service (`tether_host.py push-server NAME ELF`) | no | minutes |
| P3 | boot an image: kernel, boot services, firmware, boot entries, ABI changes | **train** | next train (2 h cadence) |
| P4 | Andreas's senses or hands: sound, look, real devices plugged in | train + a note to him | when he is there |

A P1/P2 change never waits for a train; if it later needs the image, it rides the next one.

**Replay.** A driver PR whose `hw_replay` tests run faithfully on every trace filed for
its driver (and that changes no boot image piece) merges on P0 and takes a train slot,
not a dedicated build: see `docs/sdk/HARDWARE_REPLAY.md`.

## Queue a series

A *series* is the set of commits one change needs on the x17.

- **A master PR:** add the label `x17-train` to the PR. The train cherry-picks the PR's
  own commits (merges skipped) onto the x17 tree. Merged PRs stay queued for 14 days, until
  a proven base carries them.
- **An x17-only port** (the x17 tree and master differ; today the patches under
  `/mnt/project-files/*/x17/`): put it on a branch made from the x17 tree and open it as a
  draft PR labelled `x17-train`. `scripts/x17/train.py port PATCH_DIR --branch NAME --push`
  does the `git am` onto the current base for you. The train takes only the commits the
  x17 tree does not have, so the same branch shape works for both kinds.
- **A check:** add `scripts/x17/checks/pr-<N>.toml` in the same PR (format in
  `scripts/x17/run_checks.py`). Without one the result table says "no check" and the
  series counts as unproven.

`scripts/x17/train.toml` is only for series that are not PRs, or for a check file with
another name. Remove the label to take a series out of the next train.

## What a train does

`.github/workflows/x17-train.yml` runs `scripts/x17/train.py build --push` at :17 every
second hour (and on demand, with optional base, extra PRs, force):

1. **Base** = tag `x17-proven`, else the newest hand-made `test/x17-N` (never a train).
2. **Cutoff** = the heads at that moment; order = `train.toml` entries, then PR numbers.
3. Each series' commits are cherry-picked with `-x`. Commits the base already has (by
   cherry-pick trailer or patch id) are skipped; clashes in regenerated files
   (`spec/abi_inputs.d/*.sha256`, plus legacy `spec/abi_inputs.sha256`) keep the train's copy.
4. A series that does not apply is **dropped and named** with the clashing files. It never
   blocks the train.
5. Fixups (`bash scripts/update_abi_hashes.sh`) are committed, then `.x17-train.json`
   (base, cutoff, each series' head, result, check file) as the top commit. The version
   number maps the installed image back to that record.
6. The branch is pushed as `test/x17-N` (N = newest + 1, never overwriting) and
   `x17-image.yml` is dispatched for it. The job summary is the train table.
7. If no head and no base moved since the previous train, nothing is built.

## The OTA thread's part

1. Install the newest built train as usual: `tools/x17_release.py --run RUN --version N`.
2. Run the checks over the tether on the Mac:
   `python3 scripts/x17/run_checks.py --train test/x17-N` (from the Sex checkout). It runs
   `checks/train.toml` (the image booted healthy) and every carried series' check, then
   writes `x17-checks/test-x17-N/results.md`: post that table to the coordinator.
   Steps that type or click need Tether hands (PR 1097) and Full Control on the x17.
3. When the train is accepted, move the base:
   `git push -f origin test/x17-N^{commit}:refs/tags/x17-proven`. The next train then
   carries only what is new, and carried series show "in base".
4. A series that failed its check: tell its thread; it fixes its branch or drops the label.

## Limits

- Series land in PR-number order; a later series that depends on an earlier dropped one
  drops too. Split dependencies into one PR, or stack them and label only the top.
- Merge commits in a PR are skipped, so conflict resolutions made inside them are lost:
  rebase such PRs, or make an x17 port branch.
- The base is the x17 tree, not master, until the two trees converge. Then set
  `x17-proven` to a master commit and every master PR becomes a plain cherry-pick.
- The A14 joins as a second lane (mega wave L14) with its own base tag and checks.

## Micro-trains (P1/P2 hot-swap, ~2 min)

For P1/P2 changes that do not need a 25-minute ISO rebuild, `scripts/x17/micro_train.py`
classifies the PR diff strictly fail-closed and runs a targeted build + Tether push +
check over the live link:

- **Eligible (`MICRO_TRAIN`)**: changes limited to the 11 currently uncoupled Tether-safe
  restartable servers captured in `kernel/src/init.rs` (`sexdisplay`, `sexdrive`,
  `silk-shell`, `sexinput`, `sexusb`, `sexbell`, `sexacpi`, `denim`, `cufflinks`,
  `sexgpu-nv`, `saddle` — 13 are kernel-restartable total; `sexnet` is excluded because
  swapping it drops the active Tether TCP link, and `sexfiles` is currently promoted due
  to its `consumed_inputs` SHA pin on `apps/moanplug`) and/or single-binary, uncoupled
  standalone program ELFs installed to `iso_root/programs/*` (pushed to `/bin/*`),
  plus markdown docs under `docs/` and `scripts/x17/checks/pr-<N>.toml`.
  Note: standalone program pushes overwrite `/bin/<name>` directly (rather than a
  separate `/bin/override/<name>` shadow path), so dirty `/bin/<name>` files persist
  across warm reboots and are always restored from `--baseline-dir` before the next
  PR's check.
- **Auto-promoted to `FULL_TRAIN` (P3)**: any touch to `kernel/`, `kernel-arm64/`,
  `limine`, `spec/abi_inputs.d/`, `crates/sex-pdx/`, `crates/organza/`, bootloader,
  firmware, any `Cargo.lock`/`Cargo.toml`/`rust-toolchain*`/`build.rs`/`.cargo/`/`build/`
  dir, `sexos_build_spec.toml`, `servers/sexnet`, non-hot-restartable servers
  (`silkbar`, `sexuvc`, `linen`, `quil`, `sexstore`, `sext`, ...), boot-embedded
  non-restartable apps (`spindle`, `kaleidoscope`, `purple-scanout`, `hello`),
  multi-binary or `copy_file`-coupled crates (`apps/hum`, `apps/leather-samples`,
  `apps/web`), `consumed_inputs`/SHA-pinned pairs (`servers/sexfiles` / `apps/moanplug`),
  shared crates, unknown/traversal/symlink/submodule paths, or a missing/invalid
  `pr-<N>.toml`.
- **10-swap warm-reboot guard**: tracks consecutive swaps in
  `<tether-dir>/micro_train_state.json`. Before exceeding 10 swaps since boot (or if
  the state file is corrupt), it sends Spindle's `restart` command, waits for tether
  reconnect, clears `dirty_servers`, and resets the counter.
- **Baseline `x17-proven` restore**: before pushing the PR's new ELF(s), dirty servers
  (when no warm reboot just ran) and dirty `/bin` programs (always, since disk persists)
  are restored from `--baseline-dir`. Missing baseline ELFs in live mode promote to
  `FULL_TRAIN`.
- **Fallback on hot-swap failure**: any `push-server` (<= 8 MiB) or `push-file`
  (<= 16 MiB) error, oversized ELF, tether re-attach timeout, or check exit `2`
  (tether dropped) records `decision = "PROMOTE_TO_FULL_TRAIN"` (exit `2`) — never a
  silent pass.

Commands:

```bash
# Classify changed files without touching the x17
python3 scripts/x17/micro_train.py classify --git-diff origin/master HEAD --pr 1234 --json receipt.json

# Dry-run plan (builds nothing, pushes nothing, leaves swap counter untouched)
python3 scripts/x17/micro_train.py run --git-diff origin/master HEAD --pr 1234 --dry-run --json receipt.json

# Live micro-train on a tethered Mac (0=PASS, 1=BUILD/CHECK_FAILED, 2=PROMOTE_TO_FULL_TRAIN)
python3 scripts/x17/micro_train.py run --git-diff origin/master HEAD --pr 1234 \
  --baseline-dir /path/to/x17-proven --target-dir /tmp/sexos-micro-train --json receipt.json
```

`.github/workflows/x17-micro-train.yml` provides a read-only, opt-in
(`workflow_dispatch` or `x17-micro-train` label) dry-run receipt generator that never
interferes with `ci.yml` or the merge queue.
