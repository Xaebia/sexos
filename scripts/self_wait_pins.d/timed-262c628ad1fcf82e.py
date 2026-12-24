# SPDX-License-Identifier: GPL-3.0-only
# timer ISR derives monotonic ticks via tsc_deadline::ticks_now with TICKS fetch_max sync and 1ms re-arm; periodic fallback and poll_self_wait_deadlines shape unchanged, 2026-12-23
PIN = ('timed', 'kernel/src/interrupts.rs', 'fn-v1:602843c439bde1ce5de33a9fe7ba4573c1521e738d4e41bb29cf4bd81fb1cb44')
