#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# OpenSSL 3.5.4 LTS (Apache-2.0): libcrypto only, static, in the SexOS sysroot, for
# WebCore's Web Crypto (Kaleidoscope's WebKit port). No libssl, sockets, engines,
# providers as modules, apps or tests: TLS stays with the Rust host. Run by
# scripts/build_sysroot.sh when SEXOS_SYSROOT_PACKAGES names it, or by hand:
# scripts/sysroot_packages/openssl.sh SYSROOT
PKG_SCRIPT=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
source "$(dirname "$0")/common.sh" "$1"
NAME=openssl
VERSION=3.5.4
URL=https://github.com/openssl/openssl/releases/download/openssl-$VERSION/openssl-$VERSION.tar.gz
SHA256=967311f84955316969bdb1d8d4b983718ef42338639c621ec4c34fddef355e99
build() {
  mkdir -p "$WORK/build" "$WORK/install/lib/pkgconfig" "$WORK/install/include"
  # -U_GNU_SOURCE: the sysroot defines it, and OpenSSL then expects the GNU strerror_r
  # (sex-libc has the POSIX one, as musl). Seeds from getentropy, never /dev/urandom. No asm: its AVX paths do not
  # match the -mno-avx target, and the C code is what the key-byte scan has checked.
  (cd "$WORK/build" &&
    CC=$SYSROOT/bin/x86_64-sexos-clang AR=$SYSROOT/bin/x86_64-sexos-ar RANLIB=$SYSROOT/bin/x86_64-sexos-ranlib \
    perl "$SRC/Configure" linux-x86_64 --prefix=/usr --libdir=lib --openssldir=/config/ssl \
      no-shared no-dso no-module no-engine no-sock no-apps no-tests no-docs no-asm no-async \
      no-afalgeng no-ktls no-ui-console no-secure-memory no-ssl no-tls no-dtls no-quic \
      --with-rand-seed=getrandom -O2 -U_GNU_SOURCE >"$WORK/configure.log" &&
    make -j"$JOBS" build_generated >"$WORK/build.log" &&
    make -j"$JOBS" libcrypto.a libcrypto.pc >>"$WORK/build.log")
  cp "$WORK/build/libcrypto.a" "$WORK/install/lib/"
  cp -R "$SRC/include/openssl" "$WORK/install/include/"
  cp "$WORK"/build/include/openssl/*.h "$WORK/install/include/openssl/"
  sed -e 's|^prefix=.*|prefix=/usr|' "$WORK/build/libcrypto.pc" > "$WORK/install/lib/pkgconfig/libcrypto.pc"
}
pkg_run build
