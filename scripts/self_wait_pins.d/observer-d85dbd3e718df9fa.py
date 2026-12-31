# SPDX-License-Identifier: GPL-3.0-only
# Program pool calls: pool() reads row facts under the program table lock and grants the Shell's pool capability at BOOT; OPEN/CLOSE/LIST never wait, 2026-12-24
PIN = ('observer', 'kernel/src/app_resources.rs', '7ae543ba616162b8e0518b10945cb7aa2454247683c44dcd8319149ec8e10220')
