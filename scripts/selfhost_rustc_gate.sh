#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Nightly SexOS-builds-SexOS self-hosting verification gate.
#
# Drives the native x86_64-sex-std rustc + cargo + wild + sexbuild toolchain
# introduced in PR #1147 (Paths B3 + B6) end-to-end inside QEMU:
#   1. Cross-build (or reuse cached) static PIE native rustc + stage1 sysroot.
#   2. Boot SexOS in QEMU and verify native `rustc --verbose --version`.
#   3. Compile and extract a `no_std` object file with native rustc in QEMU.
#   4. Cross-build (or reuse cached) static PIE native cargo (zero C code).
#   5. Boot SexOS in QEMU and verify native `cargo --version` / `cargo -vV`.
#   6. Native cargo drives native rustc (offline no_std crate + freshness check).
#   7. Cross-build native wild + native sexbuild and stage the offline std tree.
#   8. SexOS builds, links, and runs a full std program (`selfhello`, including
#      proc-macros and build scripts) on SexOS, then verifies incremental freshness.
#   9. Emit a machine-readable JSON evidence receipt (`selfhost-summary.json`).
#
# Use `--dry-run` (optionally with `--json`) to validate all #1147 script inputs,
# compute the deterministic toolchain Merkle cache key, and inspect the exact
# stage plan without downloading, compiling, or booting QEMU.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

DRY_RUN=0
JSON_OUTPUT=0
SKIP_VERSION_GATES=0
ISO_PATH="$ROOT_DIR/sexos-v1.0.0.iso"
WORK_DIR="${SEXOS_SELFHOST_WORK_DIR:-$ROOT_DIR/target/selfhost-gate}"
OUT_DIR=""
RUSTC_BIN=""
SYSROOT_DIR=""
CARGO_BIN=""
GUEST_CORES="${SEXOS_GATE_CORES:-4}"

usage() {
  cat >&2 <<'EOF'
Usage: scripts/selfhost_rustc_gate.sh [OPTIONS]

Run the nightly SexOS-builds-SexOS verification gate using the native
x86_64-sex-std rustc/cargo/wild/sexbuild toolchain (#1147).

Options:
  --dry-run              Validate inputs, compute toolchain Merkle cache key,
                         and print the exact stage plan without executing.
  --json                 With --dry-run, emit the execution plan as JSON.
  --iso PATH             Bootable SexOS ISO (default: ./sexos-v1.0.0.iso).
  --work-dir DIR         Scratch build directory (default: ./target/selfhost-gate).
  --out-dir DIR          Evidence output directory (default: <work-dir>/evidence).
  --rustc-bin PATH       Reuse a prebuilt native rustc ELF (requires --sysroot).
  --sysroot DIR          Reuse a prebuilt stage1 sysroot directory.
  --cargo-bin PATH       Reuse a prebuilt native cargo ELF.
  --cores N              Guest vCPU count for std program build (default: 4).
  --skip-version-gates   Skip quick rustc/cargo --version smoke gates.
  -h, --help             Show this help message.
EOF
}

while (($#)); do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --json) JSON_OUTPUT=1; shift ;;
    --skip-version-gates) SKIP_VERSION_GATES=1; shift ;;
    --iso)
      [[ $# -ge 2 ]] || { echo "error: --iso requires a value" >&2; usage; exit 2; }
      ISO_PATH="$2"; shift 2 ;;
    --work-dir)
      [[ $# -ge 2 ]] || { echo "error: --work-dir requires a value" >&2; usage; exit 2; }
      WORK_DIR="$2"; shift 2 ;;
    --out-dir)
      [[ $# -ge 2 ]] || { echo "error: --out-dir requires a value" >&2; usage; exit 2; }
      OUT_DIR="$2"; shift 2 ;;
    --rustc-bin)
      [[ $# -ge 2 ]] || { echo "error: --rustc-bin requires a value" >&2; usage; exit 2; }
      RUSTC_BIN="$2"; shift 2 ;;
    --sysroot)
      [[ $# -ge 2 ]] || { echo "error: --sysroot requires a value" >&2; usage; exit 2; }
      SYSROOT_DIR="$2"; shift 2 ;;
    --cargo-bin)
      [[ $# -ge 2 ]] || { echo "error: --cargo-bin requires a value" >&2; usage; exit 2; }
      CARGO_BIN="$2"; shift 2 ;;
    --cores)
      [[ $# -ge 2 ]] || { echo "error: --cores requires a value" >&2; usage; exit 2; }
      GUEST_CORES="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage
      exit 2 ;;
  esac
done

if [[ -n "$RUSTC_BIN" && -z "$SYSROOT_DIR" ]] || [[ -z "$RUSTC_BIN" && -n "$SYSROOT_DIR" ]]; then
  echo "error: --rustc-bin and --sysroot must be provided together" >&2
  exit 2
fi

if ! [[ "$GUEST_CORES" =~ ^[1-9][0-9]*$ ]]; then
  echo "error: --cores must be a positive integer (got '$GUEST_CORES')" >&2
  exit 2
fi

if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="$WORK_DIR/evidence"
fi

# Verify all #1147 self-build scripts and specs exist in this checkout.
REQUIRED_REPO_FILES=(
  "scripts/selfbuild/build_rustc.sh"
  "scripts/selfbuild/build_cargo.sh"
  "scripts/selfbuild/build_wild_sexos.sh"
  "scripts/selfbuild/build_sexbuild.sh"
  "scripts/selfbuild/stage_program_tree.py"
  "scripts/selfbuild/rustc_version_gate.py"
  "scripts/selfbuild/rustc_no_std_gate.py"
  "scripts/selfbuild/cargo_version_gate.py"
  "scripts/selfbuild/cargo_build_gate.py"
  "scripts/selfbuild/cargo_program_gate.py"
  "scripts/selfbuild/rustc_link.py"
  "scripts/sex_std_source.py"
  "x86_64-sex-std.json"
  "rust-toolchain.toml"
)

for rel in "${REQUIRED_REPO_FILES[@]}"; do
  if [[ ! -f "$ROOT_DIR/$rel" ]]; then
    echo "error: required #1147 self-host asset missing: $rel" >&2
    exit 1
  fi
done

PINNED_COMMIT="$(sed -n 's/^SOURCE_COMMIT=//p' "$ROOT_DIR/scripts/selfbuild/build_rustc.sh" | head -n 1)"
PINNED_CHANNEL="$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT_DIR/rust-toolchain.toml" | head -n 1)"

# Compute a deterministic toolchain Merkle key over #1147 inputs using Python stdlib.
TOOLCHAIN_CACHE_KEY="$(python3 - "$ROOT_DIR" <<'PY'
import hashlib, pathlib, struct, sys
root = pathlib.Path(sys.argv[1])
inputs = [
    "scripts/selfbuild/build_rustc.sh",
    "scripts/selfbuild/build_cargo.sh",
    "scripts/selfbuild/build_wild_sexos.sh",
    "scripts/selfbuild/build_sexbuild.sh",
    "scripts/selfbuild/rustc_link.py",
    "scripts/selfbuild/stage_program_tree.py",
    "scripts/sex_std_source.py",
    "scripts/key_bytes.py",
    "x86_64-sex-std.json",
    "x86_64-sex-std-so.json",
    "rust-toolchain.toml",
]
for directory in ("patches/rustc-sexos", "patches/cargo-sexos", "patches/rust-std"):
    p = root / directory
    if p.is_dir():
        for f in sorted(p.rglob("*")):
            if f.is_file():
                inputs.append(f.relative_to(root).as_posix())
entries = []
for rel in sorted(set(inputs)):
    fp = root / rel
    if fp.is_file():
        digest = hashlib.sha256(fp.read_bytes()).digest()
        entries.append((rel, digest))
level = []
for rel, digest in entries:
    rb = rel.encode("utf-8")
    level.append(hashlib.sha256(b"SEXBUILD-MERKLE-LEAF-V1\0" + struct.pack("<Q", len(rb)) + rb + digest).digest())
if not level:
    root_digest = hashlib.sha256(b"SEXBUILD-MERKLE-EMPTY-V1\0").digest()
else:
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            l = level[i]
            r = level[i + 1] if i + 1 < len(level) else l
            nxt.append(hashlib.sha256(b"SEXBUILD-MERKLE-NODE-V1\0" + l + r).digest())
        level = nxt
    root_digest = level[0]
print(f"selfhost-rustc-v1-{root_digest.hex()[:16]}")
PY
)"

# Detect KVM + PKU availability for guest acceleration (mirrors ci.yml native-rustc).
GUEST_ACCEL="tcg"
GUEST_CPU="default"
if [[ -r /dev/kvm && -w /dev/kvm && -r /proc/cpuinfo ]] && grep -qw pku /proc/cpuinfo; then
  GUEST_ACCEL="kvm"
  GUEST_CPU="host"
fi

# Resolve artifact paths.
RUSTC_WORK="$WORK_DIR/rustc"
KEPT_DIR="$WORK_DIR/kept"
TOOLS_DIR="$WORK_DIR/tools"
STAGE_WORK="$WORK_DIR/stage"

EFFECTIVE_RUSTC="${RUSTC_BIN:-$KEPT_DIR/rustc}"
EFFECTIVE_SYSROOT="${SYSROOT_DIR:-$KEPT_DIR/stage1}"
EFFECTIVE_CARGO="${CARGO_BIN:-$RUSTC_WORK/cargo}"
WILD_BIN="$TOOLS_DIR/wild"
SEXBUILD_BIN="$TOOLS_DIR/sexbuild"
STAGE_TAR="$TOOLS_DIR/stage.tar"

# Build ordered list of stages: "ID|TIMEOUT|DESCRIPTION|COMMAND"
STAGES=()

if [[ -z "$RUSTC_BIN" ]]; then
  STAGES+=("build-rustc|125m|Cross-build pinned static native rustc (Path B3)|bash \"$ROOT_DIR/scripts/selfbuild/build_rustc.sh\" --work-dir \"$RUSTC_WORK\"")
else
  STAGES+=("reuse-rustc|1m|Reuse prebuilt native rustc + stage1 sysroot|test -f \"$EFFECTIVE_RUSTC\" && test -d \"$EFFECTIVE_SYSROOT/lib/rustlib/x86_64-sex-std/lib\"")
fi

if ((SKIP_VERSION_GATES == 0)); then
  STAGES+=("rustc-version|15m|Boot SexOS in QEMU and verify native rustc --verbose --version|python3 \"$ROOT_DIR/scripts/selfbuild/rustc_version_gate.py\" --iso \"$ISO_PATH\" --rustc \"$EFFECTIVE_RUSTC\" --out \"$OUT_DIR/rustc-version\"")
fi

STAGES+=("rustc-no-std|30m|Compile and extract native no_std object in QEMU|python3 \"$ROOT_DIR/scripts/selfbuild/rustc_no_std_gate.py\" --iso \"$ISO_PATH\" --rustc \"$EFFECTIVE_RUSTC\" --sysroot \"$EFFECTIVE_SYSROOT\" --out \"$OUT_DIR/rustc-no-std\"")

if [[ -z "$CARGO_BIN" ]]; then
  STAGES+=("build-cargo|35m|Cross-build pinned static native cargo with zero C code (Path B6)|bash \"$ROOT_DIR/scripts/selfbuild/build_cargo.sh\" --work-dir \"$RUSTC_WORK\"")
else
  STAGES+=("reuse-cargo|1m|Reuse prebuilt native cargo ELF|test -f \"$EFFECTIVE_CARGO\"")
fi

if ((SKIP_VERSION_GATES == 0)); then
  STAGES+=("cargo-version|15m|Boot SexOS in QEMU and verify native cargo version paths|python3 \"$ROOT_DIR/scripts/selfbuild/cargo_version_gate.py\" --iso \"$ISO_PATH\" --cargo \"$EFFECTIVE_CARGO\" --out \"$OUT_DIR/cargo-version\"")
fi

STAGES+=("cargo-build-no-std|45m|Native cargo drives native rustc (offline no_std crate + freshness)|python3 \"$ROOT_DIR/scripts/selfbuild/cargo_build_gate.py\" --iso \"$ISO_PATH\" --rustc \"$EFFECTIVE_RUSTC\" --cargo \"$EFFECTIVE_CARGO\" --sysroot \"$EFFECTIVE_SYSROOT\" --out \"$OUT_DIR/cargo-build\"")

STAGES+=("build-wild|20m|Cross-build native wild linker for x86_64-sex-std|bash \"$ROOT_DIR/scripts/selfbuild/build_wild_sexos.sh\" \"$WILD_BIN\"")
STAGES+=("build-sexbuild|20m|Cross-build native sexbuild for x86_64-sex-std|bash \"$ROOT_DIR/scripts/selfbuild/build_sexbuild.sh\" \"$SEXBUILD_BIN\"")
STAGES+=("stage-program-tree|20m|Pack offline std workspace, vendor crates, and sysroot tar|python3 \"$ROOT_DIR/scripts/selfbuild/stage_program_tree.py\" --work \"$STAGE_WORK\" --out \"$STAGE_TAR\"")
STAGES+=("cargo-program-std|170m|SexOS builds, links, and runs std program (selfhello + proc-macros + freshness)|python3 \"$ROOT_DIR/scripts/selfbuild/cargo_program_gate.py\" --iso \"$ISO_PATH\" --rustc \"$EFFECTIVE_RUSTC\" --cargo \"$EFFECTIVE_CARGO\" --wild \"$WILD_BIN\" --sexbuild \"$SEXBUILD_BIN\" --stage \"$STAGE_TAR\" --out \"$OUT_DIR/cargo-program\"")

if ((DRY_RUN)); then
  if ((JSON_OUTPUT)); then
    python3 - \
      "$TOOLCHAIN_CACHE_KEY" "$PINNED_CHANNEL" "$PINNED_COMMIT" \
      "$ISO_PATH" "$WORK_DIR" "$OUT_DIR" "$GUEST_CORES" "$GUEST_ACCEL" "$GUEST_CPU" \
      "${STAGES[@]}" <<'PY'
import json, pathlib, sys
cache_key, channel, commit, iso, work_dir, out_dir, cores, accel, cpu = sys.argv[1:10]
raw_stages = sys.argv[10:]
stages = []
for idx, row in enumerate(raw_stages, 1):
    sid, timeout, desc, cmd = row.split("|", 3)
    stages.append({
        "index": idx,
        "id": sid,
        "timeout": timeout,
        "description": desc,
        "command": cmd,
    })
payload = {
    "schema_version": 1,
    "mode": "dry-run",
    "toolchain_cache_key": cache_key,
    "pinned_channel": channel,
    "pinned_commit": commit,
    "iso": iso,
    "iso_exists": pathlib.Path(iso).is_file(),
    "work_dir": work_dir,
    "out_dir": out_dir,
    "summary_path": str(pathlib.Path(out_dir) / "selfhost-summary.json"),
    "guest": {
        "cores": int(cores),
        "accel": accel,
        "cpu": cpu,
    },
    "stages": stages,
}
print(json.dumps(payload, indent=2, sort_keys=True))
PY
  else
    echo "[selfhost-gate] DRY RUN — nightly SexOS-builds-SexOS verification (#1147)"
    echo "  toolchain_cache_key: $TOOLCHAIN_CACHE_KEY"
    echo "  pinned_channel:      ${PINNED_CHANNEL:-unknown}"
    echo "  pinned_commit:       ${PINNED_COMMIT:-unknown}"
    echo "  iso:                 $ISO_PATH ($([[ -f "$ISO_PATH" ]] && echo present || echo 'not built yet'))"
    echo "  work_dir:            $WORK_DIR"
    echo "  out_dir:             $OUT_DIR"
    echo "  guest_config:        cores=$GUEST_CORES accel=$GUEST_ACCEL cpu=$GUEST_CPU"
    echo "  stages (${#STAGES[@]}):"
    idx=1
    for row in "${STAGES[@]}"; do
      IFS='|' read -r sid timeout desc cmd <<< "$row"
      printf '    %2d. [%s] (%s) %s\n        $ %s\n' "$idx" "$sid" "$timeout" "$desc" "$cmd"
      idx=$((idx + 1))
    done
    echo "  summary_receipt:     $OUT_DIR/selfhost-summary.json"
  fi
  exit 0
fi

# ---------------------------------------------------------------------------
# Live execution preflight
# ---------------------------------------------------------------------------

TIMEOUT_BIN="$(command -v timeout || command -v gtimeout || true)"
for tool in rustc cargo python3 llvm-readelf llvm-strip llvm-nm qemu-system-x86_64; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "error: required host tool missing: $tool" >&2
    exit 1
  fi
done

if [[ ! -f "$ISO_PATH" ]]; then
  echo "error: SexOS ISO not found at '$ISO_PATH' (pass --iso PATH or build image first)" >&2
  exit 1
fi

ACTUAL_COMMIT="$(rustc -vV | sed -n 's/^commit-hash: //p')"
if [[ -n "$PINNED_COMMIT" && "$ACTUAL_COMMIT" != "$PINNED_COMMIT" ]]; then
  echo "error: host rustc commit mismatch: expected $PINNED_COMMIT, found $ACTUAL_COMMIT" >&2
  exit 1
fi

mkdir -p "$WORK_DIR" "$OUT_DIR" "$TOOLS_DIR"
RESULTS_TSV="$OUT_DIR/stages.tsv"
: > "$RESULTS_TSV"

run_timed() {
  local limit="$1"
  shift
  if [[ -n "$TIMEOUT_BIN" ]]; then
    "$TIMEOUT_BIN" --signal=TERM --kill-after=1m "$limit" "$@"
  else
    "$@"
  fi
}

export SEXOS_GATE_CORES="$GUEST_CORES"
if [[ "$GUEST_ACCEL" == "kvm" ]]; then
  export SEXOS_GATE_ACCEL="kvm"
  export SEXOS_GATE_CPU="host"
else
  echo "[selfhost-gate] KVM+PKU unavailable on this host; emulating $GUEST_CORES cores via TCG"
fi

echo "[selfhost-gate] starting nightly self-host verification (key=$TOOLCHAIN_CACHE_KEY)"

GATE_START="$(date +%s)"
OVERALL_STATUS="pass"

for row in "${STAGES[@]}"; do
  IFS='|' read -r sid timeout desc cmd <<< "$row"
  echo "[selfhost-gate] === stage: $sid ($timeout) — $desc ==="
  stage_start="$(date +%s)"

  # Clean stale per-stage output directories (QEMU gates use exist_ok=False).
  case "$sid" in
    rustc-version) rm -rf "$OUT_DIR/rustc-version" ;;
    rustc-no-std) rm -rf "$OUT_DIR/rustc-no-std" ;;
    cargo-version) rm -rf "$OUT_DIR/cargo-version" ;;
    cargo-build-no-std) rm -rf "$OUT_DIR/cargo-build" ;;
    cargo-program-std) rm -rf "$OUT_DIR/cargo-program" ;;
  esac

  if run_timed "$timeout" bash -euo pipefail -c "$cmd"; then
    stage_end="$(date +%s)"
    elapsed=$((stage_end - stage_start))
    printf '%s\tpass\t%s\n' "$sid" "$elapsed" >> "$RESULTS_TSV"
    echo "[selfhost-gate] PASS: $sid (${elapsed}s)"

    # Snapshot stage1 sysroot + rustc ELF immediately after build-rustc (mirrors ci.yml).
    if [[ "$sid" == "build-rustc" ]]; then
      host_triple="$(rustc -vV | sed -n 's/^host: //p')"
      libs="$RUSTC_WORK/rustc-nightly-src/build/$host_triple/stage1/lib/rustlib/x86_64-sex-std/lib"
      if [[ ! -d "$libs" ]]; then
        echo "error: missing stage1 sysroot libs after build-rustc: $libs" >&2
        OVERALL_STATUS="fail"
        break
      fi
      rm -rf "$KEPT_DIR"
      mkdir -p "$KEPT_DIR/stage1/lib/rustlib/x86_64-sex-std"
      cp -a "$libs" "$KEPT_DIR/stage1/lib/rustlib/x86_64-sex-std/lib"
      cp "$RUSTC_WORK/rustc" "$RUSTC_WORK/rustc-link-seed.json" "$KEPT_DIR/"
    fi
  else
    stage_end="$(date +%s)"
    elapsed=$((stage_end - stage_start))
    printf '%s\tfail\t%s\n' "$sid" "$elapsed" >> "$RESULTS_TSV"
    echo "[selfhost-gate] FAIL: $sid (${elapsed}s)" >&2
    OVERALL_STATUS="fail"
    break
  fi
done

GATE_END="$(date +%s)"
TOTAL_ELAPSED=$((GATE_END - GATE_START))

python3 - "$RESULTS_TSV" "$OUT_DIR/selfhost-summary.json" "$TOOLCHAIN_CACHE_KEY" "$OVERALL_STATUS" "$TOTAL_ELAPSED" "$ISO_PATH" <<'PY'
import json, pathlib, sys
tsv, out_path, cache_key, status, elapsed, iso = sys.argv[1:]
stages = []
for line in pathlib.Path(tsv).read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    sid, st, secs = line.split("\t")
    stages.append({"id": sid, "status": st, "elapsed_seconds": int(secs)})
summary = {
    "schema_version": 1,
    "status": status,
    "toolchain_cache_key": cache_key,
    "iso": iso,
    "total_elapsed_seconds": int(elapsed),
    "stages": stages,
}
pathlib.Path(out_path).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"[selfhost-gate] summary written to {out_path} (status={status}, elapsed={elapsed}s)")
PY

[[ "$OVERALL_STATUS" == "pass" ]]
