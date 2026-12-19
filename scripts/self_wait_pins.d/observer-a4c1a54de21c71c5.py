# SPDX-License-Identifier: GPL-3.0-only
# Host-arch cfg(target_arch=x86_64) guard only around syscall asm; no observer change, 2026-12-19
PIN = ('observer', 'crates/sex-pdx/src/crash_log.rs', '234aed31cefa514e7d78c1413025b76bf7664072aa2247bd8fc554595e0a4bd8')
