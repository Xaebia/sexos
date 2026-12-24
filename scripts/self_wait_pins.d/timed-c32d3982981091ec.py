# SPDX-License-Identifier: GPL-3.0-only
# Add tlb_spin_lock helper pumping tlb::service on contention; no wait/deadline/park logic changed, 2026-12-24
PIN = ('timed', 'kernel/src/smp.rs', '12bb833bb3df82d1cbceb559427c5e1f709e8d82bc7a01d8847d2dd7dcf78265')
