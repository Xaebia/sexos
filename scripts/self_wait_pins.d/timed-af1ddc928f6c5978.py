# SPDX-License-Identifier: GPL-3.0-only
# sexgpu-nv joins the services that live away from core 0, now beside the sleep and resume code of PR 1675. Only the home core of one domain changes; on one core logical_home still returns 0 before the list is read, and no wait, park or timer code is touched., 2026-12-27
PIN = ('timed', 'kernel/src/smp.rs', 'e6d43318b246c576ffea4e9a9680882809f5f69bf3b0a956722522ecc4f2130e')
