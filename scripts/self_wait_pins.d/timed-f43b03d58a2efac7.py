# SPDX-License-Identifier: GPL-3.0-only
# Add tlb_spin_lock helper (IF=0 precondition) pumping tlb::service on contention; no wait/deadline/park logic changed, 2026-12-24
PIN = ('timed', 'kernel/src/smp.rs', '07adb16a9b2ae38c680a4841c3446ae5281c4f8337416dfaa5a2d68dd630f75e')
