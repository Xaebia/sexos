# SPDX-License-Identifier: GPL-3.0-only
# Add tlb_spin_lock helper (IF=0 precondition) pumping tlb::service on contention; consolidate views/program_tenancy copies; no wait/deadline/park logic changed, 2026-12-29
PIN = ('timed', 'kernel/src/smp.rs', '1a1c4c99df3676f7e9473fbe03a84b074411fe751837d24f8a532f72ce4da513')
