# SPDX-License-Identifier: GPL-3.0-only
# Idle tether/recorder loop sleeps via bounded sys_wait_self_ticks(10) and wakes immediately on any incoming PDX message, 2026-12-07
PIN = ('timed', 'apps/spindle/src/main.rs', 'bf930e96656c92a84e5871b5ac8d2cad77d78ae7b3c427cbe8a98a0a7be08a79')
