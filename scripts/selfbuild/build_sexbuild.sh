#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Cross-builds tools/sexbuild as a SexOS std program (static PIE for x86_64-sex-std.json).
# The link goes through rustc_link.py, which tries section layouts until the program
# holds none of the byte sequences the kernel refuses.
#
# Output: ${1:-$ROOT/target/sexbuild/sexos/sexbuild}
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_BIN="${1:-$ROOT/target/sexbuild/sexos/sexbuild}"
TARGET_DIR="${SEXBUILD_TARGET_DIR:-$ROOT/target/sexbuild/build}"

Toolchain="$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml" | head -n1)"
[[ -z "$Toolchain" ]] || export RUSTUP_TOOLCHAIN="$Toolchain"
HOST_TRIPLE="$(rustc -vV | sed -n 's/^host: //p')"
SEXOS_RUSTC_LLD="${SEXOS_RUSTC_LLD:-$(command -v lld || echo "$(rustc --print sysroot)/lib/rustlib/$HOST_TRIPLE/bin/rust-lld")}"
export SEXOS_RUSTC_LLD
export SEXOS_RUSTC_LINK_PROOF="$TARGET_DIR/sexbuild-link-seed.json"
export __CARGO_TESTS_ONLY_SRC_ROOT
__CARGO_TESTS_ONLY_SRC_ROOT="$(cd "$ROOT" && python3 scripts/sex_std_source.py)"

RUSTFLAGS="-C relocation-model=pic -C link-arg=-pie -C linker=$ROOT/scripts/selfbuild/rustc_link.py" \
  cargo build --locked -Z json-target-spec \
    -Z build-std=std,panic_abort -Z build-std-features=compiler-builtins-mem \
    --manifest-path "$ROOT/tools/sexbuild/Cargo.toml" --target "$ROOT/x86_64-sex-std.json" \
    --target-dir "$TARGET_DIR" --release --bin sexbuild

BUILT="$TARGET_DIR/x86_64-sex-std/release/sexbuild"
mkdir -p "$(dirname "$OUT_BIN")"
"${LLVM_STRIP:-llvm-strip}" --strip-all -o "$OUT_BIN" "$BUILT"
python3 "$ROOT/scripts/selfbuild/rustc_link.py" --check "$OUT_BIN"
if llvm-readelf -lW "$OUT_BIN" | grep -q INTERP || llvm-readelf -dW "$OUT_BIN" | grep -q '(NEEDED)'; then
  echo "sexbuild for SexOS needs a loader or a library" >&2; exit 1
fi
echo "SexOS sexbuild: $OUT_BIN ($(wc -c < "$OUT_BIN" | tr -d ' ') bytes)"
