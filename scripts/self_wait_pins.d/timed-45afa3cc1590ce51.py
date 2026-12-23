# SPDX-License-Identifier: GPL-3.0-only
# syscall entry reads PKRU once; GP report reads the per-core IRET snapshot (no wait change; Gemini #699), 2026-11-26
PIN = ('timed', 'kernel/src/interrupts.rs', 'fn-v1:ed226ed78e3660e073a3dfd8862b6d71bd407826d686cbd19d4f1fb7c268fe62')
