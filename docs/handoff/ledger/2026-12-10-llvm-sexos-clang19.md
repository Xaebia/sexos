# Native LLVM tools job builds libc++ with clang 19+ (2026-12-10)

Why: "Native LLVM tools cross-build (host proof)" used the runner's plain `clang` (18),
which libc++ 20's headers refuse (`__builtin_ctzg` undeclared; queue run 48599270411 and
#1416's group run 48616232889). The job runs for any PR touching Cargo.lock, ci.yml or the
llvm-sexos paths, so it bounced whole queue groups.

Change: scripts/selfbuild/build_llvm_sexos.sh sources scripts/sexos_clang.sh (the clang
19+ picker the sysroot already uses; clang-20 from the setup action on runners) unless
CLANG_CC is given. Patch by the "Port Rust developer command-line tools" thread (L04/L05).
