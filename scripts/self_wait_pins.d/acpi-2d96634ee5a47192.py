# SPDX-License-Identifier: GPL-3.0-only
# #1563 port: sleep policy, blocker and docked events only set state; only a timed sleep soak (RTC alarm wakes it) commits a sleep from the loop, the Shell's lid sleep stays the kernel's, 2026-12-31
PIN = ('acpi', 'a1f18db81f2155b586172f81f59d914834f14755b71dd0470ec569b972a2430a', '1a98c58ab0642c3d97e975a6156b7c8b234d64c7154a367ba8d87ba283e40c1f')
