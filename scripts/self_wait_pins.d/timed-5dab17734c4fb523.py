# SPDX-License-Identifier: GPL-3.0-only
# PR 1604: the main loop gains two non-blocking calls next to the tether step (one Shell call when tether.active() changes, one queued /system/tether.link record); no wait, deadline or sleep path changes, 2026-12-19
PIN = ('timed', 'apps/spindle/src/main.rs', '4dab2d6e7489fb2ab6a8443b213bfafef4d882980c69885c323beed0bca3da5d')
