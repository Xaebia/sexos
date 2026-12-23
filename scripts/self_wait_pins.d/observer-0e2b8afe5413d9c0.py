# SPDX-License-Identifier: GPL-3.0-only
# Program pool calls: pool() reads row facts under the program table lock and grants the Shell's pool capability at BOOT; OPEN/CLOSE/LIST never wait, 2026-12-23
PIN = ('observer', 'kernel/src/app_resources.rs', 'b94b8dba2dd635ec93ee0f8ee668d9f1dc3a4a4878ffc82fab4d54c7e47992d1')
