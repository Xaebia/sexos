# SPDX-License-Identifier: GPL-3.0-only
# heap_frames takes the shown-by argument and reads pixel frames under the program table lock for GPU compositor pixel loans: same lock order as retire (table, then pixel rows), no wait added, 2026-12-19, 2026-12-19
PIN = ('observer', 'kernel/src/app_resources.rs', 'c41a175282c4f21d6c532909d180ebfab15653daaffccb22a54cc5bf7099d55d')
