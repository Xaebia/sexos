# SPDX-License-Identifier: GPL-3.0-only
# retire() gains a why=4 wait (a watcher of the ended run, bounded by tell_watchers' own counter); no new self-wait, no task state touched, 2026-12-22
PIN = ('observer', 'kernel/src/app_resources.rs', 'f04c807f137ca8cd8f778a6cc36d7583987dfc38059999805d0b973e268ca31c')
