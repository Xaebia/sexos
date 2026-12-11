#!/usr/bin/env bash
# Self-hosted GitHub Actions runner provisioning kit for SexOS (`sexbuild` CoW cache).
#
# Sets up a Linux or macOS self-hosted runner with:
#   - `sexbuild` Merkle CoW cache mount (`SEXBUILD_CACHE_DIR`, reflink/hardlink fallback)
#   - `sccache` + ephemeral per-job `CARGO_TARGET_DIR` isolation (`/tmp/sexos-job-*`)
#   - Automatic disk-quota LRU garbage collection (protects `telemetry.txt` and active jobs)
#   - Standard `ubuntu-26.04` / `sexos-fast` runner labels
#
# Usage:
#   tools/ci/selfhosted-runner/setup_runner.sh [OPTIONS]
#
# Options:
#   --platform linux|macos      Target host platform (default: auto-detect)
#   --labels CSV                Comma-separated GitHub runner labels
#   --cache-dir DIR             Root directory for sexbuild/sccache/cargo caches
#   --max-cache-gib N           Maximum total cache size in GiB before LRU GC (default: 32)
#   --max-cache-bytes N         Override quota in exact bytes (for fine-grained tuning/tests)
#   --runner-dir DIR            Runner installation directory
#   --runner-name NAME          GitHub Actions runner name
#   --repo OWNER/REPO           Target GitHub repository (default: Xaebia/sexos)
#   --job-tmp-root DIR          Root directory for ephemeral sexos-job-* dirs (default: /tmp)
#   --stale-job-minutes N       Reap sexos-job-* dirs older than N minutes (default: 60)
#   --gc-only                   Run cache disk-quota GC + stale job sweep only
#   --dry-run                   Plan actions without mutating filesystem or registering runner
#   --json                      Emit structured JSON output
#   -h, --help                  Show this help text

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER_VERSION="${RUNNER_VERSION:-2.338.2}"
REPO="${RUNNER_REPO:-Xaebia/sexos}"
RUNNER_NAME="${RUNNER_NAME:-sexos-$(hostname -s 2>/dev/null || echo host)-runner}"

PLATFORM=""
LABELS=""
CACHE_DIR=""
RUNNER_DIR=""
MAX_CACHE_GIB="32"
MAX_CACHE_BYTES=""
JOB_TMP_ROOT="${SEXOS_JOB_TMP_ROOT:-/tmp}"
STALE_JOB_MINUTES="60"
GC_WATERMARK_PCT="80"
GC_ONLY=0
DRY_RUN=0
JSON_OUT=0

usage() {
  sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
  local msg="$1"
  if [[ "$JSON_OUT" -eq 1 ]]; then
    printf '{"ok":false,"error":"%s"}\n' "$(json_escape "$msg")" >&2
  else
    printf 'error: %s\n' "$msg" >&2
  fi
  exit 1
}

json_escape() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//\"/\\\"}"
  s="${s//$'\n'/\\n}"
  s="${s//$'\r'/\\r}"
  s="${s//$'\t'/\\t}"
  printf '%s' "$s"
}

is_positive_int() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

is_nonneg_int() {
  [[ "$1" =~ ^[0-9]+$ ]]
}

detect_host_platform() {
  case "$(uname -s)" in
    Linux)  printf 'linux' ;;
    Darwin) printf 'macos' ;;
    *)      printf 'linux' ;;
  esac
}

detect_host_arch() {
  case "$(uname -m)" in
    x86_64|amd64)   printf 'x64' ;;
    arm64|aarch64)  printf 'arm64' ;;
    *)              printf 'x64' ;;
  esac
}

# Pre-scan for --json so parse errors emit JSON regardless of argument order.
for _arg in "$@"; do
  if [[ "$_arg" == "--json" ]]; then
    JSON_OUT=1
    break
  fi
done

while [[ $# -gt 0 ]]; do
  case "$1" in
    --platform)
      [[ $# -ge 2 ]] || die "--platform requires an argument (linux|macos)"
      PLATFORM="$2"
      shift 2
      ;;
    --labels)
      [[ $# -ge 2 ]] || die "--labels requires a comma-separated value"
      LABELS="$2"
      shift 2
      ;;
    --cache-dir)
      [[ $# -ge 2 ]] || die "--cache-dir requires a directory path"
      CACHE_DIR="$2"
      shift 2
      ;;
    --max-cache-gib)
      [[ $# -ge 2 ]] || die "--max-cache-gib requires a positive integer"
      MAX_CACHE_GIB="$2"
      shift 2
      ;;
    --max-cache-bytes)
      [[ $# -ge 2 ]] || die "--max-cache-bytes requires a positive integer"
      MAX_CACHE_BYTES="$2"
      shift 2
      ;;
    --runner-dir)
      [[ $# -ge 2 ]] || die "--runner-dir requires a directory path"
      RUNNER_DIR="$2"
      shift 2
      ;;
    --runner-name)
      [[ $# -ge 2 ]] || die "--runner-name requires a value"
      RUNNER_NAME="$2"
      shift 2
      ;;
    --repo)
      [[ $# -ge 2 ]] || die "--repo requires OWNER/REPO"
      REPO="$2"
      shift 2
      ;;
    --job-tmp-root)
      [[ $# -ge 2 ]] || die "--job-tmp-root requires a directory path"
      JOB_TMP_ROOT="$2"
      shift 2
      ;;
    --stale-job-minutes)
      [[ $# -ge 2 ]] || die "--stale-job-minutes requires a non-negative integer"
      STALE_JOB_MINUTES="$2"
      shift 2
      ;;
    --gc-only)
      GC_ONLY=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --json)
      JSON_OUT=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1"
      ;;
  esac
done

if [[ -z "$PLATFORM" ]]; then
  PLATFORM="$(detect_host_platform)"
fi

case "$PLATFORM" in
  linux|macos) ;;
  *) die "unsupported --platform '$PLATFORM' (expected linux or macos)" ;;
esac

if ! is_positive_int "$MAX_CACHE_GIB"; then
  die "--max-cache-gib must be a positive integer, got '$MAX_CACHE_GIB'"
fi

if [[ -n "$MAX_CACHE_BYTES" ]]; then
  if ! is_positive_int "$MAX_CACHE_BYTES"; then
    die "--max-cache-bytes must be a positive integer, got '$MAX_CACHE_BYTES'"
  fi
else
  MAX_CACHE_BYTES=$(( MAX_CACHE_GIB * 1024 * 1024 * 1024 ))
fi

if ! is_nonneg_int "$STALE_JOB_MINUTES"; then
  die "--stale-job-minutes must be a non-negative integer, got '$STALE_JOB_MINUTES'"
fi

if [[ -z "$CACHE_DIR" ]]; then
  if [[ "$PLATFORM" == "linux" ]]; then
    CACHE_DIR="/var/cache/sexos-ci"
  else
    CACHE_DIR="${HOME}/Library/Caches/sexos-ci"
  fi
fi

if [[ -z "$RUNNER_DIR" ]]; then
  if [[ "$PLATFORM" == "linux" ]]; then
    RUNNER_DIR="/opt/sexos-runner"
  else
    RUNNER_DIR="${HOME}/sexos-runner"
  fi
fi

if [[ -z "$LABELS" ]]; then
  if [[ "$PLATFORM" == "linux" ]]; then
    LABELS="self-hosted,linux,x64,ubuntu-26.04,sexos-fast"
  else
    LABELS="self-hosted,macos,arm64,ubuntu-26.04,sexos-fast"
  fi
fi

SEXBUILD_CACHE_DIR="${CACHE_DIR}/sexbuild"
SCCACHE_DIR="${CACHE_DIR}/sccache"
CARGO_HOME_DIR="${CACHE_DIR}/cargo-home"
HOOKS_DIR="${RUNNER_DIR}/hooks"
SCCACHE_GIB=$(( MAX_CACHE_GIB / 2 ))
if [[ "$SCCACHE_GIB" -lt 1 ]]; then
  SCCACHE_GIB=1
fi
TARGET_CACHE_BYTES=$(( (MAX_CACHE_BYTES * GC_WATERMARK_PCT) / 100 ))

# Portable file stat returning "<mtime_epoch> <size_bytes>"
file_stat_mtime_size() {
  local path="$1"
  if stat -c '%Y %s' "$path" >/dev/null 2>&1; then
    stat -c '%Y %s' "$path"
  else
    stat -f '%m %z' "$path"
  fi
}

# Portable directory/file mtime epoch
path_mtime_epoch() {
  local path="$1"
  if stat -c '%Y' "$path" >/dev/null 2>&1; then
    stat -c '%Y' "$path"
  else
    stat -f '%m' "$path"
  fi
}

# Detect CoW reflink capability for sexbuild Merkle cache
detect_cow_capability() {
  local probe_dir="$CACHE_DIR"
  while [[ ! -d "$probe_dir" && "$probe_dir" != "/" && "$probe_dir" != "." ]]; do
    probe_dir="$(dirname "$probe_dir")"
  done
  [[ -d "$probe_dir" ]] || probe_dir="/"

  if [[ "$PLATFORM" == "macos" ]]; then
    COW_FS_TYPE="apfs"
    RESTORE_MODE="cow-reflink"
    COW_MOUNT_OPTS="clonefile,noatime"
    return
  fi

  local fs_type=""
  if command -v stat >/dev/null 2>&1 && stat --version >/dev/null 2>&1; then
    fs_type="$(stat -f -c '%T' "$probe_dir" 2>/dev/null || true)"
  elif command -v df >/dev/null 2>&1 && df -T "$probe_dir" >/dev/null 2>&1; then
    fs_type="$(df -T "$probe_dir" 2>/dev/null | awk 'NR==2 {print $2}' || true)"
  fi
  if [[ -z "$fs_type" ]]; then
    fs_type="unknown"
  fi
  COW_FS_TYPE="$fs_type"

  case "$fs_type" in
    btrfs|xfs|bcachefs|zfs|apfs|overlayfs|overlay)
      RESTORE_MODE="cow-reflink"
      COW_MOUNT_OPTS="noatime,nodiratime"
      ;;
    *)
      RESTORE_MODE="hardlink"
      COW_MOUNT_OPTS="bind,noatime"
      ;;
  esac
}

# Check whether a file inside the cache tree is protected metadata
is_protected_cache_file() {
  local f="$1"
  local base
  base="$(basename "$f")"
  case "$base" in
    telemetry.txt|.keep|*.lock) return 0 ;;
    *) return 1 ;;
  esac
}

# Automatic disk-quota LRU garbage collector + stale ephemeral job cleanup
GC_BEFORE_BYTES=0
GC_AFTER_BYTES=0
GC_EVICTED_FILES=0
GC_EVICTED_BYTES=0
GC_STALE_JOB_DIRS=0
GC_TRIGGERED="false"

run_cache_gc() {
  GC_BEFORE_BYTES=0
  GC_AFTER_BYTES=0
  GC_EVICTED_FILES=0
  GC_EVICTED_BYTES=0
  GC_STALE_JOB_DIRS=0
  GC_TRIGGERED="false"

  local now_epoch
  now_epoch="$(date +%s)"
  local stale_cutoff=$(( now_epoch - STALE_JOB_MINUTES * 60 ))
  local active_job_dir=""
  if [[ -f "${RUNNER_DIR}/.active-job-dir" ]]; then
    active_job_dir="$(cat "${RUNNER_DIR}/.active-job-dir" 2>/dev/null || true)"
  fi

  # 1. Sweep stale ephemeral /tmp/sexos-job-* directories
  if [[ -d "$JOB_TMP_ROOT" ]]; then
    local d
    while IFS= read -r d; do
      [[ -n "$d" ]] || continue
      if [[ -n "$active_job_dir" && "$d" == "$active_job_dir" ]]; then
        continue
      fi
      local d_mtime
      d_mtime="$(path_mtime_epoch "$d" 2>/dev/null || echo "$now_epoch")"
      if [[ "$d_mtime" -le "$stale_cutoff" ]]; then
        GC_STALE_JOB_DIRS=$(( GC_STALE_JOB_DIRS + 1 ))
        if [[ "$DRY_RUN" -eq 0 ]]; then
          rm -rf "$d"
        fi
      fi
    done < <(find "$JOB_TMP_ROOT" -mindepth 1 -maxdepth 1 -type d -name 'sexos-job-*' 2>/dev/null | sort)
  fi

  # 2. Inventory evictable files across sexbuild and sccache caches
  local tmp_list
  tmp_list="$(mktemp "${TMPDIR:-/tmp}/sexos-gc-XXXXXX")"
  trap 'rm -f "${tmp_list:-}"' RETURN

  local root
  for root in "$SEXBUILD_CACHE_DIR" "$SCCACHE_DIR"; do
    [[ -d "$root" ]] || continue
    local f
    while IFS= read -r f; do
      [[ -n "$f" ]] || continue
      if is_protected_cache_file "$f"; then
        continue
      fi
      local meta mtime size
      meta="$(file_stat_mtime_size "$f" 2>/dev/null || echo "0 0")"
      mtime="${meta%% *}"
      size="${meta#* }"
      is_nonneg_int "$mtime" || mtime=0
      is_nonneg_int "$size" || size=0
      GC_BEFORE_BYTES=$(( GC_BEFORE_BYTES + size ))
      printf '%015d\t%s\t%s\n' "$mtime" "$size" "$f" >> "$tmp_list"
    done < <(find "$root" -type f 2>/dev/null)
  done

  GC_AFTER_BYTES="$GC_BEFORE_BYTES"

  # 3. Evict oldest entries (LRU by mtime) until under watermark target
  if [[ "$GC_BEFORE_BYTES" -gt "$MAX_CACHE_BYTES" ]]; then
    GC_TRIGGERED="true"
    local remaining="$GC_BEFORE_BYTES"
    local _mtime fsize fpath
    while IFS=$'\t' read -r _mtime fsize fpath; do
      [[ -n "$fpath" ]] || continue
      if [[ "$remaining" -le "$TARGET_CACHE_BYTES" ]]; then
        break
      fi
      if [[ "$DRY_RUN" -eq 0 ]]; then
        rm -f "$fpath"
      fi
      remaining=$(( remaining - fsize ))
      GC_EVICTED_FILES=$(( GC_EVICTED_FILES + 1 ))
      GC_EVICTED_BYTES=$(( GC_EVICTED_BYTES + fsize ))
    done < <(LC_ALL=C sort "$tmp_list")
    GC_AFTER_BYTES="$remaining"

    # Prune empty directories left behind after eviction
    if [[ "$DRY_RUN" -eq 0 ]]; then
      for root in "$SEXBUILD_CACHE_DIR" "$SCCACHE_DIR"; do
        [[ -d "$root" ]] && find "$root" -mindepth 1 -type d -empty -delete 2>/dev/null || true
      done
    fi
  fi

  rm -f "$tmp_list"
  trap - RETURN
}

# Generate ephemeral per-job isolation hook scripts
write_job_hooks() {
  mkdir -p "$HOOKS_DIR"

  cat > "${HOOKS_DIR}/job_started.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
JOB_TMP_ROOT="\${SEXOS_JOB_TMP_ROOT:-${JOB_TMP_ROOT}}"
JOB_ID="\${GITHUB_RUN_ID:-0}-\${GITHUB_RUN_ATTEMPT:-1}-\$\$"
JOB_DIR="\${JOB_TMP_ROOT}/sexos-job-\${JOB_ID}"
mkdir -p "\${JOB_DIR}/target" "\${JOB_DIR}/tmp"
printf '%s\n' "\${JOB_DIR}" > "${RUNNER_DIR}/.active-job-dir"
if [[ -n "\${GITHUB_ENV:-}" ]]; then
  {
    printf 'CARGO_TARGET_DIR=%s\n' "\${JOB_DIR}/target"
    printf 'TMPDIR=%s\n' "\${JOB_DIR}/tmp"
    printf 'RUSTC_WRAPPER=sccache\n'
    printf 'SCCACHE_DIR=%s\n' "${SCCACHE_DIR}"
    printf 'SCCACHE_CACHE_SIZE=%sG\n' "${SCCACHE_GIB}"
    printf 'SEXBUILD_CACHE_DIR=%s\n' "${SEXBUILD_CACHE_DIR}"
    printf 'SEXBUILD_RESTORE_MODE=%s\n' "${RESTORE_MODE}"
    printf 'CARGO_HOME=%s\n' "${CARGO_HOME_DIR}"
  } >> "\$GITHUB_ENV"
fi
EOF
  chmod 0755 "${HOOKS_DIR}/job_started.sh"

  cat > "${HOOKS_DIR}/job_completed.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
if [[ -f "${RUNNER_DIR}/.active-job-dir" ]]; then
  ACTIVE_DIR="\$(cat "${RUNNER_DIR}/.active-job-dir" || true)"
  rm -f "${RUNNER_DIR}/.active-job-dir"
  if [[ -n "\$ACTIVE_DIR" && "\$ACTIVE_DIR" == "${JOB_TMP_ROOT}/sexos-job-"* ]]; then
    rm -rf "\$ACTIVE_DIR"
  fi
fi
"${RUNNER_DIR}/setup_runner.sh" --gc-only \
  --platform "${PLATFORM}" \
  --cache-dir "${CACHE_DIR}" \
  --runner-dir "${RUNNER_DIR}" \
  --job-tmp-root "${JOB_TMP_ROOT}" \
  --max-cache-gib "${MAX_CACHE_GIB}" >/dev/null 2>&1 || true
EOF
  chmod 0755 "${HOOKS_DIR}/job_completed.sh"
}

write_runner_env() {
  cat > "${RUNNER_DIR}/.env" <<EOF
SEXBUILD_CACHE_DIR=${SEXBUILD_CACHE_DIR}
SEXBUILD_CACHE_MAX_GIB=${MAX_CACHE_GIB}
SEXBUILD_RESTORE_MODE=${RESTORE_MODE}
RUSTC_WRAPPER=sccache
SCCACHE_DIR=${SCCACHE_DIR}
SCCACHE_CACHE_SIZE=${SCCACHE_GIB}G
CARGO_HOME=${CARGO_HOME_DIR}
SEXOS_JOB_TMP_ROOT=${JOB_TMP_ROOT}
ACTIONS_RUNNER_HOOK_JOB_STARTED=${HOOKS_DIR}/job_started.sh
ACTIONS_RUNNER_HOOK_JOB_COMPLETED=${HOOKS_DIR}/job_completed.sh
EOF
}

format_labels_json() {
  local IFS=','
  local first=1
  local item
  printf '['
  for item in $LABELS; do
    # Trim leading/trailing spaces
    item="${item#"${item%%[![:space:]]*}"}"
    item="${item%"${item##*[![:space:]]}"}"
    [[ -n "$item" ]] || continue
    if [[ "$first" -eq 0 ]]; then
      printf ','
    fi
    printf '"%s"' "$(json_escape "$item")"
    first=0
  done
  printf ']'
}

STEPS_LIST=()
add_step() {
  STEPS_LIST+=("$1")
}

format_steps_json() {
  local first=1
  local step
  printf '['
  for step in "${STEPS_LIST[@]}"; do
    if [[ "$first" -eq 0 ]]; then
      printf ','
    fi
    printf '"%s"' "$(json_escape "$step")"
    first=0
  done
  printf ']'
}

detect_cow_capability

if [[ "$GC_ONLY" -eq 1 ]]; then
  add_step "sweep_stale_ephemeral_jobs"
  add_step "gc_merkle_and_sccache_quota"
  run_cache_gc
else
  add_step "validate_config_and_platform"
  add_step "prepare_merkle_cow_cache_mount"
  add_step "configure_ephemeral_job_isolation_hooks"
  add_step "write_runner_environment"
  add_step "run_disk_quota_gc"
  add_step "install_and_register_actions_runner"
  if [[ "$PLATFORM" == "linux" ]]; then
    add_step "configure_systemd_service"
  else
    add_step "configure_launchd_agent"
  fi

  if [[ "$DRY_RUN" -eq 0 ]]; then
    mkdir -p "$SEXBUILD_CACHE_DIR" "$SCCACHE_DIR" "$CARGO_HOME_DIR" "$RUNNER_DIR" "$HOOKS_DIR"

    # Optional dedicated block/bind mount for Linux Merkle CoW cache
    if [[ "$PLATFORM" == "linux" && -n "${SEXBUILD_CACHE_MOUNT_SRC:-}" ]]; then
      if command -v mountpoint >/dev/null 2>&1 && ! mountpoint -q "$SEXBUILD_CACHE_DIR"; then
        mount -o "$COW_MOUNT_OPTS" "$SEXBUILD_CACHE_MOUNT_SRC" "$SEXBUILD_CACHE_DIR"
      fi
    fi

    # Copy self into runner dir so post-job GC hook has a stable entrypoint
    if [[ "${SCRIPT_DIR}/setup_runner.sh" != "${RUNNER_DIR}/setup_runner.sh" ]]; then
      cp "${SCRIPT_DIR}/setup_runner.sh" "${RUNNER_DIR}/setup_runner.sh"
      chmod 0755 "${RUNNER_DIR}/setup_runner.sh"
    fi

    write_job_hooks
    write_runner_env
    run_cache_gc

    # Download GitHub Actions runner archive if not yet installed
    if [[ ! -x "${RUNNER_DIR}/config.sh" ]]; then
      arch="$(detect_host_arch)"
      os_slug="linux"
      [[ "$PLATFORM" == "macos" ]] && os_slug="osx"
      tarball="actions-runner-${os_slug}-${arch}-${RUNNER_VERSION}.tar.gz"
      url="https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/${tarball}"
      curl -sSfL "$url" | tar -xz -C "$RUNNER_DIR"
    fi

    # Register runner if token is provided (or obtainable via gh CLI)
    token="${RUNNER_TOKEN:-}"
    if [[ -z "$token" ]] && command -v gh >/dev/null 2>&1; then
      token="$(gh api -X POST "repos/${REPO}/actions/runners/registration-token" -q .token 2>/dev/null || true)"
    fi
    if [[ -n "$token" ]]; then
      (
        cd "$RUNNER_DIR"
        ./config.sh --unattended --replace --disableupdate \
          --url "https://github.com/${REPO}" \
          --token "$token" \
          --name "$RUNNER_NAME" \
          --labels "$LABELS" \
          --work "${RUNNER_DIR}/_work"
      )
    fi

    # Install systemd unit on Linux when running with root privileges
    if [[ "$PLATFORM" == "linux" && "$(id -u)" -eq 0 && -f "${SCRIPT_DIR}/sexos-runner.service" ]]; then
      cp "${SCRIPT_DIR}/sexos-runner.service" /etc/systemd/system/sexos-runner.service
      if command -v systemctl >/dev/null 2>&1; then
        systemctl daemon-reload || true
      fi
    fi
  else
    # In --dry-run provisioning mode, still compute non-destructive GC telemetry
    run_cache_gc
  fi
fi

DRY_RUN_JSON="false"
[[ "$DRY_RUN" -eq 1 ]] && DRY_RUN_JSON="true"
GC_ONLY_JSON="false"
[[ "$GC_ONLY" -eq 1 ]] && GC_ONLY_JSON="true"

if [[ "$JSON_OUT" -eq 1 ]]; then
  cat <<EOF
{
  "ok": true,
  "mode": "$( [[ "$GC_ONLY" -eq 1 ]] && printf 'gc' || printf 'setup' )",
  "dry_run": ${DRY_RUN_JSON},
  "gc_only": ${GC_ONLY_JSON},
  "platform": "$(json_escape "$PLATFORM")",
  "repo": "$(json_escape "$REPO")",
  "runner_name": "$(json_escape "$RUNNER_NAME")",
  "runner_dir": "$(json_escape "$RUNNER_DIR")",
  "runner_version": "$(json_escape "$RUNNER_VERSION")",
  "labels": $(format_labels_json),
  "cache": {
    "root_dir": "$(json_escape "$CACHE_DIR")",
    "sexbuild_dir": "$(json_escape "$SEXBUILD_CACHE_DIR")",
    "sccache_dir": "$(json_escape "$SCCACHE_DIR")",
    "cargo_home": "$(json_escape "$CARGO_HOME_DIR")",
    "max_cache_gib": ${MAX_CACHE_GIB},
    "max_cache_bytes": ${MAX_CACHE_BYTES},
    "target_cache_bytes": ${TARGET_CACHE_BYTES},
    "sccache_size_gib": ${SCCACHE_GIB},
    "filesystem": "$(json_escape "$COW_FS_TYPE")",
    "restore_mode": "$(json_escape "$RESTORE_MODE")",
    "mount_options": "$(json_escape "$COW_MOUNT_OPTS")"
  },
  "ephemeral_isolation": {
    "job_tmp_root": "$(json_escape "$JOB_TMP_ROOT")",
    "job_dir_pattern": "$(json_escape "${JOB_TMP_ROOT}/sexos-job-*")",
    "cargo_target_dir_pattern": "$(json_escape "${JOB_TMP_ROOT}/sexos-job-*/target")",
    "rustc_wrapper": "sccache",
    "hook_job_started": "$(json_escape "${HOOKS_DIR}/job_started.sh")",
    "hook_job_completed": "$(json_escape "${HOOKS_DIR}/job_completed.sh")",
    "stale_job_minutes": ${STALE_JOB_MINUTES}
  },
  "gc": {
    "triggered": ${GC_TRIGGERED},
    "before_bytes": ${GC_BEFORE_BYTES},
    "after_bytes": ${GC_AFTER_BYTES},
    "max_bytes": ${MAX_CACHE_BYTES},
    "target_bytes": ${TARGET_CACHE_BYTES},
    "evicted_files": ${GC_EVICTED_FILES},
    "evicted_bytes": ${GC_EVICTED_BYTES},
    "stale_job_dirs_removed": ${GC_STALE_JOB_DIRS}
  },
  "steps": $(format_steps_json)
}
EOF
else
  printf 'SexOS Self-Hosted Runner Provisioning (%s%s)\n' \
    "$( [[ "$GC_ONLY" -eq 1 ]] && printf 'gc-only' || printf 'setup' )" \
    "$( [[ "$DRY_RUN" -eq 1 ]] && printf ', dry-run' || printf '' )"
  printf '  Platform       : %s\n' "$PLATFORM"
  printf '  Repository     : %s\n' "$REPO"
  printf '  Runner Name    : %s\n' "$RUNNER_NAME"
  printf '  Runner Dir     : %s\n' "$RUNNER_DIR"
  printf '  Labels         : %s\n' "$LABELS"
  printf '  Merkle Cache   : %s (mode=%s, fs=%s)\n' "$SEXBUILD_CACHE_DIR" "$RESTORE_MODE" "$COW_FS_TYPE"
  printf '  sccache Dir    : %s (limit=%sG)\n' "$SCCACHE_DIR" "$SCCACHE_GIB"
  printf '  Cargo Home     : %s\n' "$CARGO_HOME_DIR"
  printf '  Cache Quota    : %s GiB (%s bytes, GC target %s bytes)\n' "$MAX_CACHE_GIB" "$MAX_CACHE_BYTES" "$TARGET_CACHE_BYTES"
  printf '  Job Isolation  : %s/sexos-job-*/target (CARGO_TARGET_DIR)\n' "$JOB_TMP_ROOT"
  printf '  GC Summary     : triggered=%s before=%s after=%s evicted_files=%s evicted_bytes=%s stale_jobs=%s\n' \
    "$GC_TRIGGERED" "$GC_BEFORE_BYTES" "$GC_AFTER_BYTES" "$GC_EVICTED_FILES" "$GC_EVICTED_BYTES" "$GC_STALE_JOB_DIRS"
fi
