# Self-Hosted `sexbuild` CI Runner Provisioning Kit

Provisioning kit for fast, cache-warmed GitHub Actions self-hosted runners targeting `Xaebia/sexos`.

Unlike `tools/ci/mac-runner/` (which runs Rosetta containers on Apple Silicon solely for host-only tests), this kit targets **KVM-capable Ubuntu 26.04 Linux** hosts and containers as well as **macOS** builders with full `sexbuild` Merkle CoW cache reuse, `sccache` acceleration, ephemeral per-job `CARGO_TARGET_DIR` isolation, and automatic disk-quota garbage collection.

## Contents

| File | Purpose |
| --- | --- |
| `setup_runner.sh` | Idempotent Linux/macOS provisioning + disk-quota LRU GC CLI (`--dry-run`, `--json`, `--gc-only`) |
| `sexos-runner.service` | Hardened `systemd` unit with `MemoryMax`, `CPUQuota`, KVM group, and `/tmp/sexos-job-*` cleanup |
| `docker-compose.yml` | Ubuntu 26.04 KVM-ready runner stack (`/dev/kvm`, CoW cache volume, `tmpfs` `/tmp` isolation) |
| `Dockerfile` | Ubuntu 26.04 runner image with Rust nightly, QEMU/KVM tools, `sccache`, and Actions runner |

## Architecture

1. **`sexbuild` Merkle CoW Cache Mount (`SEXBUILD_CACHE_DIR`)**
   - Persists under `<cache-dir>/sexbuild` (`SEXBUILD_RESTORE_MODE=cow-reflink` on Btrfs/XFS/APFS, falling back to `hardlink` on other filesystems).
   - Inspect live telemetry with `sexbuild cache-stats --cache-dir /var/cache/sexos-ci/sexbuild`.
2. **Ephemeral Per-Job Isolation (`CARGO_TARGET_DIR` + `sccache`)**
   - Configures official GitHub Actions hooks (`ACTIONS_RUNNER_HOOK_JOB_STARTED` and `ACTIONS_RUNNER_HOOK_JOB_COMPLETED`).
   - Every job gets a fresh `/tmp/sexos-job-<run>-<attempt>-<pid>/target` directory for `CARGO_TARGET_DIR` and `TMPDIR`, while sharing `SCCACHE_DIR` and `CARGO_HOME`.
   - On job exit (and on service start/stop), `/tmp/sexos-job-*` directories are immediately reaped so build artifacts never leak between jobs or exhaust host disk.
3. **Automatic Disk-Quota GC**
   - Enforces `--max-cache-gib` (default `32` GiB) across `sexbuild/` and `sccache/` using oldest-first (LRU mtime) eviction down to an 80% watermark.
   - Protects `telemetry.txt`, `.keep`, `*.lock`, and any currently active job directory.
4. **Standard Labels**
   - Default labels include `ubuntu-26.04` and `sexos-fast` so workflows can target high-speed KVM runners cleanly.

## Quickstart

### 1. Preview a provisioning plan (`--dry-run --json`)

```bash
tools/ci/selfhosted-runner/setup_runner.sh \
  --platform linux \
  --labels self-hosted,linux,x64,ubuntu-26.04,sexos-fast \
  --cache-dir /var/cache/sexos-ci \
  --max-cache-gib 32 \
  --dry-run \
  --json
```

### 2. Bare-metal Linux + `systemd`

```bash
RUNNER_TOKEN="$(gh api -X POST repos/Xaebia/sexos/actions/runners/registration-token -q .token)" \
  sudo -E tools/ci/selfhosted-runner/setup_runner.sh \
    --platform linux \
    --cache-dir /var/cache/sexos-ci \
    --max-cache-gib 32

sudo systemctl enable --now sexos-runner.service
sudo systemctl status sexos-runner.service
```

If you have a dedicated Btrfs or XFS partition for zero-copy reflinks, pass `SEXBUILD_CACHE_MOUNT_SRC=/dev/disk/by-label/sexbuild-cache` so `setup_runner.sh` mounts it automatically with `noatime,nodiratime`.

### 3. Docker Compose (Ubuntu 26.04 + KVM)

```bash
export RUNNER_TOKEN="$(gh api -X POST repos/Xaebia/sexos/actions/runners/registration-token -q .token)"
docker compose -f tools/ci/selfhosted-runner/docker-compose.yml up -d --build
```

To bind-mount a host Btrfs/XFS CoW directory instead of the default Docker volume:

```bash
SEXOS_CACHE_VOLUME=/var/cache/sexos-ci \
  docker compose -f tools/ci/selfhosted-runner/docker-compose.yml up -d
```

### 4. macOS Host

```bash
RUNNER_TOKEN="$(gh api -X POST repos/Xaebia/sexos/actions/runners/registration-token -q .token)" \
  tools/ci/selfhosted-runner/setup_runner.sh \
    --platform macos \
    --cache-dir "$HOME/Library/Caches/sexos-ci" \
    --max-cache-gib 24
```

### 5. Standalone Cache GC

```bash
tools/ci/selfhosted-runner/setup_runner.sh \
  --gc-only \
  --cache-dir /var/cache/sexos-ci \
  --max-cache-gib 32 \
  --json
```

## CLI Reference (`setup_runner.sh`)

| Flag | Default | Description |
| --- | --- | --- |
| `--platform linux\|macos` | Auto-detected | Target platform defaults and service model |
| `--labels CSV` | `self-hosted,<os>,<arch>,ubuntu-26.04,sexos-fast` | Runner labels registered with GitHub |
| `--cache-dir DIR` | `/var/cache/sexos-ci` (Linux), `~/Library/Caches/sexos-ci` (macOS) | Root for `sexbuild/`, `sccache/`, and `cargo-home/` |
| `--max-cache-gib N` | `32` | Total cache quota in GiB before LRU eviction |
| `--max-cache-bytes N` | Derived from GiB | Exact byte quota override |
| `--runner-dir DIR` | `/opt/sexos-runner` (Linux), `~/sexos-runner` (macOS) | Runner binaries, `.env`, and `hooks/` |
| `--job-tmp-root DIR` | `/tmp` | Parent directory for ephemeral `sexos-job-*` dirs |
| `--stale-job-minutes N` | `60` | Minimum age before reaping orphaned `sexos-job-*` dirs |
| `--gc-only` | Off | Run only stale job sweep + LRU cache GC |
| `--dry-run` | Off | Plan/simulate without mutating files or registering |
| `--json` | Off | Emit machine-readable JSON summary |

## Security

Never route unapproved fork pull requests onto persistent self-hosted runners. Keep **"Require approval for all outside collaborators"** enabled in repository Actions settings and gate workflow dispatch on trusted branches or explicit maintainer approval.
