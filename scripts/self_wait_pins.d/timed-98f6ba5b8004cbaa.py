# SPDX-License-Identifier: GPL-3.0-only
# PR 1586: media_poll() runs each loop; a card reader present selects the existing 64-tick slow poll (removable-medium polling once a second), wait calls unchanged, 2026-12-19
PIN = ('timed', 'servers/sexusb/src/main.rs', 'a66dc3cca082bd78a1273de1dd1d8f2f90261204997a367c3a74caf7ae8af7a3')
