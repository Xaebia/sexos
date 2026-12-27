#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# One static archive of the whole NVK driver for Rust std programs
# (x86_64-sex-std): libvulkan_nouveau.a.
#   bundle_nvk.sh <pilot output dir> <SexOS LLVM SDK>
# Run after build_nvk.sh. The archive holds a single relocatable object in
# which every symbol is local except the entry points in KEEP below, so the
# driver's private copies of Mesa, libc++ and Rust std cannot collide with the
# program's own. What it still needs from the program is listed in
# libvulkan_nouveau.undefined.txt: sex-libc, the Hermit-style sys_* calls of
# sex-std, compiler builtins, and the sexos_nvk_platform_* / sexos_nvk_window_*
# calls of ports/mesa/service/nvk_platform.rs (include that file in the program).
set -euo pipefail
out=$(cd "$1" && pwd)
sdk=$(cd "$2" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
build="$out/mesa-build"
work="$out/nvk-bundle"
rm -rf "$work" && mkdir "$work" "$work/archives"
objcopy=$(command -v llvm-objcopy-20 || command -v llvm-objcopy)
ar=$(command -v llvm-ar-20 || command -v llvm-ar)
nm=$(command -v llvm-nm-20 || command -v llvm-nm)
lld=$(command -v ld.lld-20 || command -v ld.lld)

KEEP="vk_icdGetInstanceProcAddr vk_icdGetPhysicalDeviceProcAddr vk_icdNegotiateLoaderICDInterfaceVersion sexos_nvk_wsi_set_ops sexos_nvk_wsi_bind_surface sexos_nvk_wsi_defer_presents sexos_nvk_wsi_show_pending sexos_nvk_wsi_may_skip sexos_nvk_gpu_trace_on sexos_nvk_gpu_trace_take sexos_nvk_memory_trace_take sexos_nvk_late_attach sexos_nvk_late_attach_from sexos_nvk_late_newest sexos_nvk_late_put sexos_nvk_late_pump"

# The archives the device check links are exactly what the driver needs.
ninja -C "$build" -t commands src/nouveau/vulkan/nvk_sexos_device_check | tail -1 > "$work/link-command.txt"
python3 - "$work/link-command.txt" "$build" > "$work/archives.txt" <<'PY'
import shlex, sys, os
seen = []
for tok in shlex.split(open(sys.argv[1]).read()):
    if tok.endswith(('.a', '.rlib')) and not tok.startswith('-'):
        path = tok if os.path.isabs(tok) else os.path.join(sys.argv[2], tok)
        base = os.path.basename(path)
        # The program runtime and the public API shim stay outside the bundle.
        if base in ('libsexos_mesa_crt.a', 'libvulkan_sexos.a', 'libc++.a', 'libc++abi.a'):
            continue
        if os.path.exists(path) and path not in seen:
            seen.append(path)
print('\n'.join(seen))
PY
grep -q '/libnvk\.a$' "$work/archives.txt"

# The program brings the one sex-std, sex-libc and whatever else answers to a
# plain C name (sys_*, malloc, ...). The driver's private Rust std must call
# the program's copies, because a second copy has its own, never initialised,
# state. The runtime crates cannot simply be cut out of Mesa's Rust archives:
# rustc lets Mesa's compiler reuse never-inlined generic functions
# (RawVec::grow_one, assert_failed) that those crates happened to instantiate.
# So their objects stay, and every plain name they define is renamed inside
# them (nvkpriv_...). Nothing outside those objects refers to the new names,
# so std and Mesa reach the program's runtime, and the leftover runtime code
# in the archive is dead weight that only serves those generic functions.
std_family='^(std|core|alloc|compiler_builtins|panic_abort|panic_unwind|unwind|hashbrown|libc|cfg_if|rustc_demangle|rustc_std_workspace_[a-z]+|std_detect|memchr|addr2line|gimli|object|miniz_oxide|adler2?|hermit_abi)$'
crate_of() { sed -nE 's/^(lib)?([A-Za-z0-9_]+)-[0-9a-f]{8,}\..*\.o$/\2/p'; }
crt="$out/rust-build/x86_64-sex-std/release/libsexos_mesa_crt.a"
"$nm" -A --defined-only -g "$crt" 2>/dev/null | awk '$NF !~ /^_(R|ZN)/ {print $1, $NF}' \
    | sed -E 's/^.*\.a:([^:]+): /\1 /' | sort -u > "$work/plain-defs.txt"
: > "$work/runtime-objects.txt"; : > "$work/rename.txt"
while read -r m sym; do
    c=$(echo "$m" | crate_of)
    if [[ -n $c ]] && ! [[ $c =~ $std_family ]]; then
        echo "$m" >> "$work/runtime-objects.txt"; echo "$sym nvkpriv_$sym" >> "$work/rename.txt"
    fi
done < "$work/plain-defs.txt"
sort -u -o "$work/runtime-objects.txt" "$work/runtime-objects.txt"
sort -u -o "$work/rename.txt" "$work/rename.txt"
crate_of < "$work/runtime-objects.txt" | sort -u > "$work/runtime-crates.txt"
"$ar" t "$crt" | crate_of | sort -u | grep -vE "$std_family" >> "$work/runtime-crates.txt" || true
sort -u -o "$work/runtime-crates.txt" "$work/runtime-crates.txt"
echo "plain names of the program runtime kept for the program: $(wc -l < "$work/rename.txt") in $(wc -l < "$work/runtime-objects.txt") objects of $(crate_of < "$work/runtime-objects.txt" | sort -u | tr '\n' ' ')"
n=0; lazy=()
while read -r a; do
    # Meson writes thin archives (member paths, no contents): link those in place.
    if [[ $(head -c 7 "$a") == '!<thin>' ]]; then
        case "$a" in */libnvk.a) nvk="$a" ;; *) lazy+=("$a") ;; esac
        continue
    fi
    n=$((n + 1)); copy="$work/archives/$n-$(basename "$a")"
    cp "$a" "$copy"
    "$ar" d "$copy" lib.rmeta 2>/dev/null || true
    "$ar" t "$copy" | sort -u > "$work/members.txt"
    # Every object of a runtime crate is renamed, also one that only refers to
    # such a name (LLVM promotes private data to names like anon.<hash>.llvm.<n>).
    private=$(while read -r m; do
        c=$(echo "$m" | crate_of)
        if [[ -n $c ]] && grep -qx "$c" "$work/runtime-crates.txt"; then echo "$m"; fi
    done < "$work/members.txt")
    owners=$(grep -Fx -f "$work/runtime-objects.txt" "$work/members.txt" || true)
    if [[ -n $private ]]; then
        rm -rf "$work/x" && mkdir "$work/x"
        # Only names whose definition is in this archive: the rest (sex-libc's,
        # for one) are still the program's.
        echo "$owners" > "$work/private.txt"
        awk 'NR == FNR { keep[$1] = 1; next } ($1 in keep) { print $2, "nvkpriv_" $2 }' \
            "$work/private.txt" "$work/plain-defs.txt" | sort -u > "$work/rename-here.txt"
        (cd "$work/x" && echo "$private" | xargs "$ar" x "$copy" \
            && for o in *.o; do "$objcopy" --redefine-syms="$work/rename-here.txt" "$o"; done \
            && "$ar" r "$copy" *.o 2>/dev/null)
    fi
    echo "$(basename "$a"): $(echo "$private" | grep -c . || true) runtime objects made private"
    lazy+=("$copy")
done < "$work/archives.txt"

cc=(clang --target=x86_64-unknown-none-elf --sysroot="$sdk" -isystem "$sdk/include-c" -mno-red-zone -fPIC -O2)
cat > "$work/service.c" <<'C'
/* The driver asks the program for its GPU service; this is the real one. */
struct sexos_nvk_service;
const struct sexos_nvk_service *sexos_nvk_pdx_service(void);
const struct sexos_nvk_service *sexos_nvk_service_get(void) { return sexos_nvk_pdx_service(); }
C
# NVK names its pipeline caches after the driver build. Programs that link the
# archive have no build-ID note of the driver, so it carries one: the SHA-1 of libnvk.a.
python3 - "$nvk" > "$work/build_id.c" <<'PY'
import hashlib, sys
d = hashlib.sha1(open(sys.argv[1], 'rb').read()).digest()
print('const struct { unsigned namesz, descsz, type; char name[4]; unsigned char digest[20]; }')
print('nvk_sexos_build_id_note = { 4, 20, 3, "GNU", {' + ','.join(str(b) for b in d) + '} };')
PY
"${cc[@]}" -c "$work/service.c" -o "$work/service.o"
"${cc[@]}" -c "$work/build_id.c" -o "$work/build_id.o"

"$lld" -r --why-extract="$work/why-extract.txt" -o "$work/nvk-all.o" --whole-archive "$nvk" --no-whole-archive \
    "$work/service.o" "$work/build_id.o" "$out/asprintf.o" \
    --start-group "${lazy[@]}" "$sdk/libcxx/lib/libc++.a" "$sdk/libcxx/lib/libc++abi.a" --end-group
# For the record: runtime crate objects that came in as private copies.
echo "runtime objects linked as private copies: $(grep -oE '\((lib)?[A-Za-z0-9_]+-[0-9a-f]{8,}\.[^)]*\.o\)' "$work/why-extract.txt" | tr -d '()' | crate_of | grep -vE "$std_family" | sort | uniq -c | tr '\n' ' ')"
if "$nm" -u "$work/nvk-all.o" | grep -q ' nvkpriv_'; then
    echo "a renamed runtime name is asked for but not in the bundle:"; "$nm" -u "$work/nvk-all.o" | grep ' nvkpriv_' | head; exit 1
fi
printf '%s\n' $KEEP > "$work/keep.txt"
# .deplibs: libc++ asks the linker for "pthread" and "dl" by name; SexOS has
# neither as a library (sex-libc has the functions), and lld would stop on it.
"$objcopy" --strip-debug --remove-section=.deplibs --keep-global-symbols="$work/keep.txt" "$work/nvk-all.o" "$work/libvulkan_nouveau.o"
for s in $KEEP; do
    "$nm" --defined-only -g "$work/libvulkan_nouveau.o" | grep -q " $s\$" || { echo "bundle does not export $s"; exit 1; }
done
rm -f "$out/libvulkan_nouveau.a"
"$ar" rcs "$out/libvulkan_nouveau.a" "$work/libvulkan_nouveau.o"
# Weak references (optional entry points) need nothing; list only what must exist.
"$nm" -u "$work/libvulkan_nouveau.o" | awk '$1 != "w" && $1 != "v" {print $NF}' | sort -u > "$out/libvulkan_nouveau.undefined.txt"
if grep -E '^(_(R|ZN)|anon\.)' "$out/libvulkan_nouveau.undefined.txt"; then
    echo "the bundle still needs Rust symbols of another crate (listed above), asked for by:"
    grep -E '^(_(R|ZN)|anon\.)' "$out/libvulkan_nouveau.undefined.txt" | head -40 > "$work/rust-needs.txt"
    for a in "$nvk" "${lazy[@]}"; do
        "$nm" -A -u "$a" 2>/dev/null | grep -F -f "$work/rust-needs.txt" | sed -E 's/ +U +/ needs /' | cut -c1-300 | head -20 || true
    done
    exit 1
fi
echo "libvulkan_nouveau.a: $(stat -c %s "$out/libvulkan_nouveau.a") bytes, $(wc -l < "$out/libvulkan_nouveau.undefined.txt") symbols asked of the program:"
grep -vE '^(sys_|sexos_nvk_)' "$out/libvulkan_nouveau.undefined.txt" | tr '\n' ' '; echo
echo "from sex-std: $(grep -c '^sys_' "$out/libvulkan_nouveau.undefined.txt") sys_* calls; from nvk_platform.rs: $(grep '^sexos_nvk_' "$out/libvulkan_nouveau.undefined.txt" | tr '\n' ' ')"

# Proof: a program that has only the program runtime (sex-std, sex-libc and
# nvk_platform.rs in the pilot crt) links the archive with nothing missing.
cat > "$work/smoke.c" <<'C'
#include <stdio.h>
typedef void (*fn)(void);
fn vk_icdGetInstanceProcAddr(void *instance, const char *name);
int main(void)
{
    fn create = vk_icdGetInstanceProcAddr(0, "vkCreateInstance");
    printf("[nvk.bundle] vkCreateInstance=%s\n", create ? "found" : "missing");
    return create ? 0 : 1;
}
C
python3 "$here/../mesa-nvk/mesa-port/cc.py" "$(command -v clang)" \
    "$out/rust-build/x86_64-sex-std/release/libsexos_mesa_crt.a" "$sdk" \
    -isystem "$sdk/include-c" -mno-red-zone -fPIC -O1 "$work/smoke.c" "$out/libvulkan_nouveau.a" \
    -Wl,--error-limit=0 -o "$out/nvk_bundle_smoke"
echo "libvulkan_nouveau.a links into a SexOS program with nothing missing"
