# SPDX-License-Identifier: GPL-3.0-only
# heap_frames takes the shown-by argument and reads pixel frames under the program table lock for GPU compositor pixel loans: same lock order as retire (table, then pixel rows), no wait added, 2026-12-23
PIN = ('observer', 'kernel/src/app_resources.rs', 'ace563bdf9200d362399b478a25fe9f532be6af79edde4ac432e015ae325696f')
