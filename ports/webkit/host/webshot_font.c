/* SPDX-License-Identifier: GPL-3.0-only */
/* webshot's one typeface, Geist Regular (assets/fonts/geist, OFL), inside the program. */
__asm__(".section .rodata\n.globl webshot_font\n.globl webshot_font_end\nwebshot_font:\n.incbin \"" WEBSHOT_FONT "\"\nwebshot_font_end:\n.previous\n");
