# SPDX-License-Identifier: GPL-3.0-only
# Program pool calls: pool() reads row facts under the program table lock and grants the Shell's pool capability at BOOT; OPEN/CLOSE/LIST never wait, 2026-12-19, 2026-12-19
PIN = ('observer', 'kernel/src/app_resources.rs', '5711f24202a663ca3424491089d61a139651f790bb41a59899cd3382e6173f82')
