# SPDX-License-Identifier: GPL-3.0-only
# tlb::request stays local while BOOT builds the system (other cores wait in limine_ap_entry and forget every translation on leaving): no wait added or lengthened, 2026-12-19, 2026-12-19
PIN = ('timed', 'kernel/src/smp.rs', '8547abcd6317a11afbbee336214fa7c255f1f4383c26c06676ae50bc90992e44')
