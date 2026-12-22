# SPDX-License-Identifier: GPL-3.0-only
# Lazy program memory: reserved pages are mapped on first touch by the faulting program's own task; no new wait. The per-call [app.program.code] line is gone (a JIT makes thousands of SEAL/OPEN calls)., 2026-12-22
PIN = ('observer', 'kernel/src/app_resources.rs', '4c1da8ae019b73a58ae40a4d3e6a3c9ab7cdc8fd22bcf7d478ce66636f103a57')
