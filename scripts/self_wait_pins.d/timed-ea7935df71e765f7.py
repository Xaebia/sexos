# SPDX-License-Identifier: GPL-3.0-only
# hang-probe rcx rewind uses in-place regs.rcx -= 2; no wait/park/wake/timer shape changed, 2026-12-28
PIN = ('timed', 'kernel/src/syscalls/mod.rs', 'fn-v1:7c239a8ce7345b99aa110633bc7e3eb1cc724e79027689b07f19bef038362711')
