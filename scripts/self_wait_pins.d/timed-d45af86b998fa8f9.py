# SPDX-License-Identifier: GPL-3.0-only
# lab-tsc-trap adds one conditional CR4.TSD set after CoreLocal init on core 1; scheduler wait/idle shapes are unchanged, 2026-12-21
PIN = ('timed', 'kernel/src/smp.rs', '8d01c84db1147542ab075f10510e8c5bc57a97e608d8647250b72717959dcf26')
