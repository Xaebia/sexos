# SPDX-License-Identifier: GPL-3.0-only
# Main loop sleeps via bounded sys_wait_self_ticks(1..=64) computed from earliest subsystem timer and wakes immediately on any incoming PDX message, 2026-12-07
PIN = ('timed', 'apps/spindle/src/main.rs', 'f005173b49f0e553d51d9b11cbf61ce979ca1d76925058c6ff53c622df1560d7')
