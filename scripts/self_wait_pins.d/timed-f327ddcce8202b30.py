# SPDX-License-Identifier: GPL-3.0-only
# Keep load_elf + assert_user_rip_mapped_executable boundary; trim redundant boot_trace calls; no wait change, 2026-12-19
PIN = ('timed', 'kernel/src/pd/create.rs', 'fn-v1:3069fe4c303f21498011161234cd3066109e27b24d80ede3baba14880e8aed8b')
