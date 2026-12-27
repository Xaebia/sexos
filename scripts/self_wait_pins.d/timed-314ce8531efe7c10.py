# SPDX-License-Identifier: GPL-3.0-only
# sexgpu-nv joins the services that live away from core 0. Only the home core of one domain changes; on one core logical_home still returns 0 before the list is read, and no wait, park or timer code is touched., 2026-12-26
PIN = ('timed', 'kernel/src/smp.rs', '01e40b623a953464f4ed17482b7a53cd75853e5e3b664f756ff9aa21b58091a6')
