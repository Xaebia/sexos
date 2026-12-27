# SPDX-License-Identifier: GPL-3.0-only
# Add tlb_spin_lock helper (IF=0 precondition) pumping tlb::service on contention after master merge; no wait/deadline/park logic changed, 2026-12-27
PIN = ('timed', 'kernel/src/smp.rs', 'a6db7fe963d9a9ab48c7d45412604a871b61c41a5496f843139c350b9a4cf4a8')
