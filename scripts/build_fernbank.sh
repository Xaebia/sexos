#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Builds Fernbank Island (apps/fernbank, its own workspace) against Mesa NVK and puts it in
# iso_root/programs/fernbank so an x17 image carries it (tools/x17_release.py writes
# iso_root/programs/* to the x17's /bin). The NVK archive comes from the fork branch
# NVK_LIB_BRANCH (default: 455565a09 = 009b02e1f's set (#1680, #1691) plus late steering, #1702) unless NVK_LIB_DIR is set.
# Links again with SEX_LAYOUT_SEED=1,2,... until scripts/key_bytes.py finds no
# WRPKRU/XRSTOR bytes, then strips it; the 32 MiB limit is only for
# sandboxed programs (restricted_load.rs); a file in /bin may be up to 1 GiB on the x17 (sex_pdx::program_store).
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
if [[ -z "${NVK_LIB_DIR:-}" ]]; then
  NVK_LIB_DIR="$(mktemp -d)"
  git -C "$NVK_LIB_DIR" init -q
  branch="${NVK_LIB_BRANCH:-vendor/nvk-lib-455565a09}"
  git -C "$NVK_LIB_DIR" fetch -q --depth 1 https://github.com/xirtus/sexos-surculus "refs/heads/$branch"
  echo "[fernbank] NVK archive from $branch"
  git -C "$NVK_LIB_DIR" checkout -q FETCH_HEAD
  (cd "$NVK_LIB_DIR" && sha256sum -c SHA256SUMS)
fi
bin=apps/fernbank/target/x86_64-sex-std/release/fernbank
# std's own rename, folder listing and so on are refused on this target; ours answer.
src="$(python3 scripts/sex_std_source.py)"
for seed in $(seq 0 399); do
  (cd apps/fernbank && __CARGO_TESTS_ONLY_SRC_ROOT="$src" SEXOS_NVK_LIB_DIR="$NVK_LIB_DIR" SEX_LAYOUT_SEED=$seed cargo build --release \
    --features nvk --target ../../x86_64-sex-std.json -Zbuild-std=std,panic_abort \
    -Zbuild-std-features=compiler-builtins-mem -Zjson-target-spec)
  strip -o "$bin.stripped" "$bin"
  if python3 scripts/key_bytes.py "$bin.stripped"; then
    size=$(stat -c %s "$bin.stripped")
    [[ $size -le 100663296 ]] || { echo "fernbank is $size bytes, over the 96 MiB it may take" >&2; exit 1; }
    mkdir -p iso_root/programs
    cp "$bin.stripped" iso_root/programs/fernbank
    echo "[fernbank] seed=$seed bytes=$size sha256=$(sha256sum iso_root/programs/fernbank | cut -c1-64)"
    exit 0
  fi
  echo "[fernbank] seed $seed has key bytes, linking again"
done
echo "[fernbank] no clean layout in 400 seeds" >&2
exit 1
