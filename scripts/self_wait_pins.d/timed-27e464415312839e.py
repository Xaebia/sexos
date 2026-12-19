# SPDX-License-Identifier: GPL-3.0-only
# Idle tether/recorder loop sleeps via bounded sys_wait_self_ticks(10) (keeping TETHER.in_call() on fast path) and wakes immediately on any incoming PDX message, 2026-12-07
PIN = ('timed', 'apps/spindle/src/main.rs', '2732ab771350b7fba1b396d809b1241de32fccd0b82f738115b6c77f9c535634')
