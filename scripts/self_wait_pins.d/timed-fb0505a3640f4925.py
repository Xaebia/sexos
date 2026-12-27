# SPDX-License-Identifier: GPL-3.0-only
# Host-arch cfg(target_arch=x86_64) fail-closed guards around syscall0-6; no wait logic change, 2026-12-19
PIN = ('timed', 'crates/sex-pdx/src/lib.rs', 'wait-v1:856f461efe3c31a8ca28bed97ba7a9a46919e7461cdcfa3e213d3db165d301d8')
