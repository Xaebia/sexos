# SPDX-License-Identifier: GPL-3.0-only
# Lazy program memory: lazy() takes the program table lock once per RESERVE/DECOMMIT call from the calling run only, no wait and no IPC; first touch reuses stack_fault, 2026-12-19, 2026-12-19
PIN = ('observer', 'kernel/src/app_resources.rs', '7bb3af4a27fd79c13156ba7c3d9a925c29f053fc0eab91dbf5d81548b9c05e4b')
