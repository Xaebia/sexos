#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later OR MIT
# Vulkan 1.3 C headers (pinned tarball + SHA256) + Satin static compute ICD
# (`$SYSROOT/lib/libsex_satin_vk.a`) in the SexOS sysroot.
#
# Installs ONLY `libsex_satin_vk.a` (never `libvulkan_sexos.a`, `libvulkan.a`, or
# `vulkan.pc`): Mesa NVK builds the full `libvulkan_sexos.a` for DXVK/3D, so
# keeping Satin under `libsex_satin_vk.a` prevents duplicate `vkCreateInstance`
# symbol collisions while letting native compute / smoke consumers link Satin.
#
#   scripts/sysroot_packages/vulkan.sh SYSROOT
set -euo pipefail

mkdir -p "$1"
SYSROOT=$(cd "$1" && pwd)
cd "$(dirname "$0")/../.."
ROOT=$PWD

VK_HEADERS_VERSION=1.3.296
VK_HEADERS_SHA256="e204e0b3c19f622d197df945737f5db913d6621830999b8578d34e80a7c90585"
CACHE_DIR=${SEXOS_PKG_CACHE:-${TMPDIR:-/tmp}/sexos-sysroot-packages}
CARGO_CACHE=${CARGO_TARGET_DIR:-${TMPDIR:-/tmp}/sexos-sysroot-vulkan}
WORK="$CACHE_DIR/vulkan-$VK_HEADERS_VERSION"
mkdir -p "$WORK" "$SYSROOT/include/vulkan" "$SYSROOT/lib"

verify_sha256() {
  local file="$1" expected="$2" got=""
  if command -v sha256sum >/dev/null 2>&1; then
    got=$(sha256sum "$file" | awk '{print $1}')
  else
    got=$(shasum -a 256 "$file" | awk '{print $1}')
  fi
  if [[ "$got" != "$expected" ]]; then
    echo "error: SHA256 mismatch for $file: got $got, expected $expected" >&2
    return 1
  fi
}

# 1. Install Khronos Vulkan C headers from pinned tarball + SHA256 (never unpinned host headers).
TARBALL="$WORK/vk-headers-$VK_HEADERS_VERSION.tgz"
if [[ -n "${SEXOS_VULKAN_HEADERS_TARBALL:-}" ]]; then
  cp "$SEXOS_VULKAN_HEADERS_TARBALL" "$TARBALL"
fi
if [[ ! -f "$TARBALL" ]]; then
  url="https://github.com/KhronosGroup/Vulkan-Headers/archive/refs/tags/v${VK_HEADERS_VERSION}.tar.gz"
  curl -fsSL --retry 4 "$url" -o "$TARBALL"
fi
verify_sha256 "$TARBALL" "$VK_HEADERS_SHA256"

SRC_DIR="$WORK/Vulkan-Headers-$VK_HEADERS_VERSION"
if [[ ! -f "$SRC_DIR/include/vulkan/vulkan_core.h" ]]; then
  tar -xzf "$TARBALL" -C "$WORK"
fi
HDR_SRC="$SRC_DIR/include/vulkan"

for h in vulkan.h vulkan_core.h vk_platform.h vk_icd.h vulkan_beta.h; do
  if [[ -f "$HDR_SRC/$h" ]]; then
    cp "$HDR_SRC/$h" "$SYSROOT/include/vulkan/$h"
  fi
done
if [[ -d "$SRC_DIR/include/vk_video" ]]; then
  cp -R "$SRC_DIR/include/vk_video" "$SYSROOT/include/"
fi

# 2. Build sex-satin-vk (self-contained C-ABI staticlib, no duplicate std or mem* symbols)
#    for x86_64-sex-std.json -> $SYSROOT/lib/libsex_satin_vk.a ONLY.
STD_SRC=$(python3 scripts/sex_std_source.py "${TMPDIR:-/tmp}/sexos-std-src" | tail -1)
__CARGO_TESTS_ONLY_SRC_ROOT="$STD_SRC" \
CARGO_TARGET_DIR="$CARGO_CACHE" \
RUSTFLAGS="-C relocation-model=pic" \
  cargo build --locked -Z build-std=core,alloc \
    -p sex-satin-vk --target x86_64-sex-std.json --release

STATIC_LIB="$CARGO_CACHE/x86_64-sex-std/release/libsex_satin_vk.a"
if [[ ! -f "$STATIC_LIB" ]]; then
  echo "error: missing $STATIC_LIB" >&2
  exit 1
fi

LD_CMD=()
if command -v ld.lld >/dev/null 2>&1; then
  LD_CMD=(ld.lld)
else
  RUSTC_SYSROOT=$(rustc --print sysroot)
  LLD=$(find "$RUSTC_SYSROOT/lib/rustlib" -name rust-lld 2>/dev/null | head -n1 || true)
  if [[ -n "$LLD" ]]; then
    LD_CMD=("$LLD" -flavor gnu)
  fi
fi

AR="${AR:-$(command -v llvm-ar || echo "$SYSROOT/bin/x86_64-sexos-ar")}"
NM="${NM:-$(command -v llvm-nm || command -v nm || true)}"
OBJCOPY="${OBJCOPY:-$(command -v llvm-objcopy || command -v objcopy || true)}"

if [[ ${#LD_CMD[@]} -gt 0 && -n "$NM" && -n "$OBJCOPY" ]]; then
  # Merge staticlib objects so all internal Rust/core/alloc cross-object references resolve,
  # then localize all non-C-ABI symbols so libsex_satin_vk.a has zero symbol collisions with libc.a.
  "$NM" -g --defined-only "$STATIC_LIB" | awk '$2 == "T" && ($3 ~ /^vk/ || $3 == "satin_set_force_sim") { print $3 }' | sort -u > "$WORK/vk_exports.txt"
  "${LD_CMD[@]}" -r --whole-archive "$STATIC_LIB" -o "$WORK/satin_vk.o"
  "$OBJCOPY" --keep-global-symbols="$WORK/vk_exports.txt" "$WORK/satin_vk.o"
  rm -f "$SYSROOT/lib/libsex_satin_vk.a"
  "$AR" rcs "$SYSROOT/lib/libsex_satin_vk.a" "$WORK/satin_vk.o"
else
  cp "$STATIC_LIB" "$SYSROOT/lib/libsex_satin_vk.a"
fi

# 3. Verify zero duplicate vkCreateInstance definitions and zero unresolved Rust SVH alloc symbols.
if [[ -n "$NM" ]]; then
  vk_defs=$("$NM" -g --defined-only "$SYSROOT/lib/libsex_satin_vk.a" | grep -c ' T vkCreateInstance$' || true)
  if [[ "$vk_defs" -ne 1 ]]; then
    echo "error: expected exactly 1 vkCreateInstance definition in libsex_satin_vk.a, found $vk_defs" >&2
    exit 1
  fi
  if "$NM" -u "$SYSROOT/lib/libsex_satin_vk.a" | grep -q '_RNv'; then
    echo "error: libsex_satin_vk.a has unresolved Rust SVH symbols:" >&2
    "$NM" -u "$SYSROOT/lib/libsex_satin_vk.a" | grep '_RNv' | head -20 >&2
    exit 1
  fi
fi

# 4. End-to-end C compile & link test against libsex_satin_vk.a + libc.a (libsex_crt.a).
if [[ "${SEXOS_VULKAN_SKIP_LINK_TEST:-0}" != "1" ]]; then
  LIBC_A="$SYSROOT/lib/libc.a"
  if [[ ! -f "$LIBC_A" ]]; then
    if [[ ! -f "$CARGO_CACHE/x86_64-sex-std/release/libsex_crt.a" ]]; then
      __CARGO_TESTS_ONLY_SRC_ROOT="$STD_SRC" \
      CARGO_TARGET_DIR="$CARGO_CACHE" \
      RUSTFLAGS="-C relocation-model=pic" \
        cargo build --locked -Z build-std=std,panic_abort -Z build-std-features=compiler-builtins-mem \
          --manifest-path crates/sex-crt/Cargo.toml --target x86_64-sex-std.json --release
    fi
    LIBC_A="$CARGO_CACHE/x86_64-sex-std/release/libsex_crt.a"
  fi

  CLANG_BIN="${SEXOS_CLANG:-$(command -v clang || true)}"
  if [[ -x "/opt/homebrew/opt/llvm/bin/clang" ]]; then
    CLANG_BIN="/opt/homebrew/opt/llvm/bin/clang"
  fi

  if [[ -n "$CLANG_BIN" && ${#LD_CMD[@]} -gt 0 ]]; then
    cat > "$WORK/vk_link_test.c" <<'EOF'
#include <stdint.h>
#include <vulkan/vulkan.h>

int main(void) {
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, 0, &inst) != VK_SUCCESS) {
        return 1;
    }
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(inst, &count, 0);
    vkDestroyInstance(inst, 0);
    return 0;
}
EOF
    "$CLANG_BIN" --target=x86_64-unknown-none-elf -D__sexos__ -fPIC -msse2 -mno-avx -mno-red-zone \
      -fno-stack-protector -I"$SYSROOT/include" -c "$WORK/vk_link_test.c" -o "$WORK/vk_link_test.o"
    "${LD_CMD[@]}" -pie --eh-frame-hdr -z noexecstack --gc-sections --no-dependent-libraries --wrap=main \
      "$WORK/vk_link_test.o" --start-group "$SYSROOT/lib/libsex_satin_vk.a" "$LIBC_A" --end-group \
      -o "$WORK/vk_link_test.elf"
    echo "Verified C Vulkan link test -> $WORK/vk_link_test.elf"
  fi
fi

echo "Vulkan 1.3 headers + Satin compute ICD in the sysroot: $SYSROOT/lib/libsex_satin_vk.a"
