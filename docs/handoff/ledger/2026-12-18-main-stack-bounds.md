# Main task stack bounds for C (pthread_getattr_np)

Asked by the WebKit port (JavaScriptCore's garbage collector scans the main stack).

- `crates/sex-std/src/sys.rs`: `_start` is now a naked two-instruction stub that saves
  the entry stack pointer and jumps to the old start code (`start`). `main_stack()`
  gives (low, bytes): top = entry rsp rounded up to a page; size = the program's own
  PT_GNU_STACK p_memsz read through `__ehdr_start` (0 -> 1 MiB, at most 256 MiB, whole
  pages), the same rule the kernel loader uses (kernel/src/app_resources.rs). No
  kernel call. Only the top pages exist at first; the rest appear on first touch.
  C reaches it as `sys_sexos_main_stack(&low, &bytes)`.
- `crates/sex-libc/src/pthread.rs`: `pthread_getattr_np(pthread_self())` on the main
  task now answers with those bounds instead of ENOSYS (workers unchanged; programs
  without sex-std still get ENOSYS).
- apps/cxxhello checks the main stack holds a local (same check count, 46).

Same PR, also for WebKit (WTF FileSystemPOSIX volume free space): `statvfs` and
`fstatvfs` in sex-libc (posix_ext.rs, musl layout, 4 KiB blocks) over a new
`sys_sexos_statfs` in sex-std and a windowless `sex_app::files::direct::space`
(Files' STATFS). `fstatvfs` answers for the program's folder's disk (one volume).
The LLVM host crate's fake statvfs copies are removed. cxxhello checks it (47).

Then, for ICU's putil.cpp (any ICU-linking program; seen linking jsc): `tzname`,
`timezone`, `daylight` and `tzset` in sex-libc time.rs, all saying UTC, matching
`localtime_r` (SexOS keeps civil time in UTC; `TZ` is not read).
