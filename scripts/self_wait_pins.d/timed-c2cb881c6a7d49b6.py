# SPDX-License-Identifier: GPL-3.0-only
# #1563 port: sleep blocker sync, 200 ms wake-count poll and the soak runner's step are non-blocking; the loop's bounded wait just also counts the soak's next deadline, 2026-12-31
PIN = ('timed', 'apps/spindle/src/main.rs', '8dcdcb4455628a9418d6bc4fca41b18684dc57171dd228c0624aaa9bf9975e78')
