# SPDX-License-Identifier: GPL-3.0-only
# timer ISR derives monotonic ticks via tsc_deadline::ticks_now with read-first TICKS fetch_max sync across all cores and 1ms re-arm; wake_handler calls ensure_tick_armed; periodic fallback and poll_self_wait_deadlines shape unchanged, 2026-12-23
PIN = ('timed', 'kernel/src/interrupts.rs', 'fn-v1:777400bc656e8aba4a5b0b179ad29d0d1b0bc99d13eba6c8e41ffd65d4dbc2a5')
