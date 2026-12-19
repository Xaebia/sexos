# SPDX-License-Identifier: GPL-3.0-only
# boot id reads RDRAND through asm instead of the intrinsic; same instruction, same CPUID guard, no wait or wake changed, 2026-12-19
PIN = ('observer', 'kernel/src/crash_log.rs', 'b0ce70258de17deee7621ffaab22043ba868e15ccf4fc86e913ca17073e56eae')
