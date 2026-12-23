#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Builds Fernbank Island (apps/fernbank, its own workspace) against Mesa NVK and puts it in
# iso_root/programs/fernbank so an x17 image carries it (tools/x17_release.py writes
# iso_root/programs/* to the x17's /bin). The NVK archive comes from the fork branch
# NVK_LIB_BRANCH (default: 009b02e1f = ray queries + NAK env fix + device-local blocks in VRAM, #1691) unless NVK_LIB_DIR is set.
# Links again with SEX_LAYOUT_SEED=1,2,... until scripts/key_bytes.py finds no
# WRPKRU/XRSTOR bytes, then strips it; the program image limit is 32 MiB.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
if [[ -z "${NVK_LIB_DIR:-}" ]]; then
  NVK_LIB_DIR="$(mktemp -d)"
  git -C "$NVK_LIB_DIR" init -q
  # 009b02e1f (#1691) puts wgpu's 64-256 MiB device-local blocks in VRAM; 636fe8519 = 0da2cb89c's ray queries + NAK not reading the environment on SexOS
  # (#1680: the archive's private std never gets an environment table). Until that
  # build is pushed, fall back to 0da2cb89c and say so.
  branch="${NVK_LIB_BRANCH:-vendor/nvk-lib-009b02e1f}"
  if ! git -C "$NVK_LIB_DIR" fetch -q --depth 1 https://github.com/xirtus/sexos-surculus "refs/heads/$branch"; then
    [[ -z "${NVK_LIB_BRANCH:-}" ]] || exit 1
    branch=vendor/nvk-lib-636fe8519
    echo "[fernbank] vendor/nvk-lib-009b02e1f not pushed yet: using $branch"
    git -C "$NVK_LIB_DIR" fetch -q --depth 1 https://github.com/xirtus/sexos-surculus "refs/heads/$branch"
  fi
  echo "[fernbank] NVK archive from $branch"
  git -C "$NVK_LIB_DIR" checkout -q FETCH_HEAD
  (cd "$NVK_LIB_DIR" && sha256sum -c SHA256SUMS)
fi
bin=apps/fernbank/target/x86_64-sex-std/release/fernbank
for seed in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
  (cd apps/fernbank && SEXOS_NVK_LIB_DIR="$NVK_LIB_DIR" SEX_LAYOUT_SEED=$seed cargo build --release \
    --features nvk --target ../../x86_64-sex-std.json -Zbuild-std=std,panic_abort \
    -Zbuild-std-features=compiler-builtins-mem -Zjson-target-spec)
  strip -o "$bin.stripped" "$bin"
  if python3 scripts/key_bytes.py "$bin.stripped"; then
    size=$(stat -c %s "$bin.stripped")
    [[ $size -le 33554432 ]] || { echo "fernbank is $size bytes, over the 32 MiB program image" >&2; exit 1; }
    mkdir -p iso_root/programs
    cp "$bin.stripped" iso_root/programs/fernbank
    echo "[fernbank] seed=$seed bytes=$size sha256=$(sha256sum iso_root/programs/fernbank | cut -c1-64)"
    exit 0
  fi
  echo "[fernbank] seed $seed has key bytes, linking again"
done
echo "[fernbank] no clean layout in 16 seeds" >&2
exit 1
