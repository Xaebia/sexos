# WebCore C libraries as sysroot packages

- What: 13 static libraries for WebCore (Kaleidoscope's WebKit port) as sysroot packages,
  group `webcore` (`SEXOS_SYSROOT_PACKAGES="icu webcore"`): zlib, libpng, libjpeg-turbo,
  libwebp, FreeType, HarfBuzz (+ICU), expat, fontconfig, libxml2, SQLite, pixman, cairo
  (image + FreeType only), OpenSSL libcrypto (Web Crypto; TLS stays in the Rust host).
- How: `scripts/sysroot_packages/common.sh` (pinned tarball + sha256, CMake/Meson/autoconf
  with the sysroot's toolchain, install under /usr folded into the sysroot, empty-prefix
  .pc files). Sources from GitHub releases, or Ubuntu's archive for the freedesktop.org
  projects (fontconfig, pixman, cairo).
- Toolchain fixes found on the way: CMake `UNIX` set again after `project()` (projects
  named libraries libzlib.a, liblibpng16_static.a); `PKG_CONFIG_EXECUTABLE` = the
  sysroot's pkg-config.
- libc gaps filled: `initstate`/`setstate` (fontconfig), `syslog` family (OpenSSL's
  BIO, one `[syslog]` serial line per message), `asctime(_r)`/`ctime(_r)` (cairo).
- Proof: `sdk/cmake/packages-smoke` finds every library with find_package/pkg-config and
  links one program (key_bytes clean), in sysroot.yml.
- shm_open/shm_unlink/memfd_create (WebCore's SharedMemoryUnix): memory objects inside the
  program (`crates/sex-libc/src/memobj.rs`), descriptors from 1<<24 up; read/write/pread/
  pwrite/lseek/fstat/ftruncate/dup/fcntl/close work on them; every MAP_SHARED mapping is
  the object's own first-touch memory (64 MiB address space reserved per object, so it
  grows in place; it cannot move while mapped: EFBIG). cxxhello check 49.
