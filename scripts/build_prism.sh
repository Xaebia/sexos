#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Builds Prism (apps/prism): Kaleidoscope's WebKit view, a Rust window around the engine
# that ports/webkit/build_webcore.sh builds. Output: apps/prism/target/x86_64-sex-std/release/prism.
#   SEXOS_WEBKIT_BUILD   WebKit's build folder (default target/webkit/build)
#   SEXOS_SYSROOT        the sysroot the engine was built with (default target/sexos-sysroot)
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD"
export SEXOS_WEBKIT_BUILD="${SEXOS_WEBKIT_BUILD:-$root/target/webkit/build}"
export SEXOS_SYSROOT="${SEXOS_SYSROOT:-$root/target/sexos-sysroot}"
[[ -f "$SEXOS_WEBKIT_BUILD/lib/libsexosengine.a" ]] || { echo "no engine at $SEXOS_WEBKIT_BUILD: run ports/webkit/build_webcore.sh first" >&2; exit 1; }
src="$(python3 scripts/sex_std_source.py)"
bin=apps/prism/target/x86_64-sex-std/release/prism
build() {
  SEX_LAYOUT_SEED="$1" __CARGO_TESTS_ONLY_SRC_ROOT="$src" RUSTFLAGS="-C relocation-model=pic -C link-arg=-pie" cargo build --release \
    -Z build-std=std,panic_abort -Z build-std-features=compiler-builtins-mem \
    --target "$root/x86_64-sex-std.json" --manifest-path apps/prism/Cargo.toml
}
# The loader refuses code holding WRPKRU/XRSTOR bytes (scripts/key_bytes.py). In this much
# code a few call distances hold them by chance in any order: scripts/key_bytes_fix.py
# sends those calls by way of a jump. Only what it cannot mend needs another order.
seed=0
build $seed
while ! python3 scripts/key_bytes_fix.py "$bin"; do
  seed=$((seed + 1)); [[ $seed -le 24 ]] || { echo "no clean layout found" >&2; exit 1; }
  build $seed
done
python3 scripts/key_bytes.py "$bin"
ls -la "$bin"
