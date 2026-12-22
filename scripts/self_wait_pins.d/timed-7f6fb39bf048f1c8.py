# SPDX-License-Identifier: GPL-3.0-only
# Moonshot #4 L0 (PR #1650): adds the world_snapshot::handle_cow page-fault branch before the pager; no timed wait, park, wake or timer-poll shape changed, 2026-12-21
PIN = ('timed', 'kernel/src/interrupts.rs', 'fn-v1:8a5e3864c766ab85968221d3d2ef2f212af1aeb2927a0457912ff48c9ca98297')
