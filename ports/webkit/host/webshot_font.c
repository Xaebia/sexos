/* SPDX-License-Identifier: GPL-3.0-only */
/* webshot's one typeface, Geist Regular (assets/fonts/geist, OFL), inside the program. */
__asm__(".section .rodata\n.globl webshot_font\n.globl webshot_font_end\nwebshot_font:\n.incbin \"" WEBSHOT_FONT "\"\nwebshot_font_end:\n.previous\n");

/* Room for scripts/key_bytes_fix.py: a call whose distance holds bytes the loader refuses
 * is sent by way of a jump written here. Kept by the linker ("R") though nothing names it. */
__asm__(".pushsection .text.sexos_key_stubs,\"axR\",@progbits\n"
        ".globl sexos_key_stubs\nsexos_key_stubs:\n.fill 1024, 1, 0xcc\n"
        ".globl sexos_key_stubs_end\nsexos_key_stubs_end:\n.popsection\n");
