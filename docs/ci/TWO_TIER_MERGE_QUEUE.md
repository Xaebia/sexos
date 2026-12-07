# 2-Tier Fast / System Merge Queue

Landing PRs is SexOS's primary CI bottleneck: when every `merge_group` batch runs
the full 27-job QEMU/image pipeline (`#1198`), runner contention on the Xaebia
main pool (60 concurrent jobs) pushes queued batches past GitHub's 150-minute
merge-queue timeout.

`scripts/classify_pr_tier.py` splits incoming PRs and merge-queue batches into
two CI execution lanes plus a hardware-receipt gate, keeping fail-closed safety
while lifting throughput well above 30 PRs/day.

## Tiers

| Tier | Target Wall Time | Triggering Paths | Required `ci.yml` Jobs | Hardware Receipt |
| --- | --- | --- | --- | --- |
| `fast-tier` | `< 10 min` (`2 min` docs / `8 min` code) | `docs/**`, `apps/**` (app-only), host-only `crates/**` (not linked by `kernel/` or `servers/`), `fuzz/seeds/**`, A14 host simulators (`scripts/a14/**`, `tools/a14/**`, `sim/a14/**`), `scripts/tests/**` | `changes` (docs-only) or `changes`, `host` | No |
| `system-tier` | `~75 min` (`~95 min` with `llvm-sexos`) | `kernel/**`, `servers/**`, `crates/sex-pdx/**`, `crates/sex-kernel-rules/**`, any crate linked by `kernel/` or `servers/`, `Cargo.toml`, `Cargo.lock`, `.github/workflows/**`, `.github/actions/**`, image build scripts (`tools/sexbuild/**`, `scripts/ci_image_pack.sh`, `scripts/master_runtime_gate.sh`, `scripts/compose_edition.py`, `scripts/build_*.sh`), and **any unknown/empty path (fail-closed)** | Full merge-group suite (`changes`, `host`, `truth`, `image`, `editions`, `boot`, `web`, `desktop`, `devices`, `crossdress-linux`, `programs`, `media`, `editor`, `crash`, `profiles`, `input-payload-proof`, `js-jit`, `recording`, `productivity`, `terminal-editor`, `documents-pictures`, `reading`, `places`, `leaks`, `latency`, `denim-double`, `wild-linker`, `build`, plus `llvm-sexos` when triggered) | No |
| `x17-hardware-tier` | `~90 min` | `kernel/src/hal/**`, `kernel/src/interrupts.rs`, `servers/sexgpu-nv/**`, `servers/sexdisplay/**`, `servers/sexacpi/**`, `servers/sexnet/**` | Full `system-tier` suite | **Yes**: Hardware Replay (`L13`) or `x17-train` receipt (`needs_x17_or_replay=true`) |

### Fail-Closed Escalation Rules

1. **Highest tier wins:** 1 kernel file + 10 doc files escalates to `system-tier`;
   1 live hardware file + 10 doc/app/kernel files escalates to `x17-hardware-tier`.
2. **Unknown or empty diff:** any unclassified path, parent-traversal path, or empty
   diff defaults to `system-tier`.
3. **Nightly backstop:** the scheduled `09:17 UTC` run on `master` continues to run
   every gate regardless of tier, catching cross-PR interactions.

## Wiring into `.github/workflows/ci.yml` and `#1198`

1. **Emit tier outputs in `jobs.changes` (`ci.yml`):**
   Add a step alongside `scripts/ci_scope.sh` and `scripts/ci_paths.sh` that runs
   the classifier on `$base..HEAD` and writes directly to `$GITHUB_OUTPUT`:

   ```yaml
   - id: tier
     run: |
       base=HEAD^1
       if [[ "${{ github.event_name }}" == merge_group ]]; then
         base="${{ github.event.merge_group.base_sha }}"
         git fetch -q --depth=1 origin "$base" || base=unreadable
       fi
       if [[ "$base" == unreadable ]]; then
         python3 scripts/classify_pr_tier.py --format github-output --github-output "$GITHUB_OUTPUT"
       else
         python3 scripts/classify_pr_tier.py --git-diff "$base..HEAD" --format github-output --github-output "$GITHUB_OUTPUT"
       fi
   ```

   Expose `tier`, `needs_x17_or_replay`, and `estimated_minutes` on `jobs.changes.outputs`.

2. **Gate `image` and downstream QEMU jobs on `merge_group`:**
   - When `needs.changes.outputs.tier == 'fast-tier'`, `image` and all `needs: image`
     jobs are skipped (just like `scope == 'docs'`), and `jobs.build` treats those
     skipped jobs as passing once `changes` and `host` succeed.
   - When `needs.changes.outputs.tier` is `system-tier` or `x17-hardware-tier`,
     the full `merge_group` matrix runs.

3. **Hardware receipt check (`x17-hardware-tier`):**
   When `needs.changes.outputs.needs_x17_or_replay == 'true'`, require either a
   green Hardware Replay (`L13`) check or an `x17-train` receipt (see
   `docs/ci/X17_TRAIN.md`) before enabling auto-merge into the queue.

4. **Overflow pool coordination (`fork-gate-queue.yml`):**
   Keep `fast-tier` batches on Xaebia's spare slots (only 2 slots per batch, `< 10 min`),
   and route overflow `system-tier` batches to `xirtus/sexos-surculus` (20 slots)
   whenever Xaebia's 60-slot pool already holds two active system batches.

## Queue Throughput Simulation (`#1198` Proof)

Run the built-in discrete-event simulator for 30 mixed PRs (60% `fast-tier`,
30% `system-tier`, 10% `x17-hardware-tier`) across Xaebia (60 jobs) +
`xirtus/sexos-surculus` (20 jobs) with a 150-minute timeout:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/classify_pr_tier.py --simulate-queue
```

| Metric (30 mixed PRs) | Single-Tier Queue (status quo) | 2-Tier Queue (Xaebia 60 + Fork 20) |
| --- | --- | --- |
| Batches | 8 system batches | 3 fast + 3 system batches |
| Completed PRs before 150-min timeout | 16 / 30 (14 timed out) | **30 / 30 (0 timeouts)** |
| Max batch finish time | `300 min` (**FAIL > 150 min**) | **`86 min` (`8 min` fast lane)** |
| Runner job-minutes | `16,200` | `5,818` (**64.1% saved**) |
| Projected sustainable throughput | Timeout-blocked (`#1198`) | **`502.3 PRs/day` (>= 30 PRs/day target)** |
