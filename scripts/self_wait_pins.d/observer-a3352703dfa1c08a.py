# SPDX-License-Identifier: GPL-3.0-only
# heap_frames takes the shown-by argument and reads pixel frames under the program table lock for GPU compositor pixel loans: same lock order as retire (table, then pixel rows), no wait added, 2026-12-23
PIN = ('observer', 'kernel/src/app_resources.rs', '22e0c5067c7056805bb987c9a6dc1892ae70e4f61f76a23b84786158c843b1b3')
