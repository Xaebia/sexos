// SPDX-License-Identifier: GPL-3.0-only
// Says where jsc gave up. WebKit, ICU and libc++ call abort() without a word in release
// builds; linked with -Wl,--wrap=abort, their calls land here first. The addresses are
// offsets into the program image, which scripts/jsc_gate.py turns into function names.
#include <stdio.h>
#include <stdint.h>

extern char __ehdr_start[];
_Noreturn void __real_abort(void);

_Noreturn void __wrap_abort(void)
{
    uintptr_t base = (uintptr_t)__ehdr_start;
    uintptr_t* frame = (uintptr_t*)__builtin_frame_address(0);
    printf("[jsc.abort] at=0x%lx\n", (unsigned long)((uintptr_t)__builtin_return_address(0) - base));
    fflush(stdout);
    // Callers, while the saved frame pointers still look like a chain up one stack.
    for (int depth = 0; depth < 24 && frame; depth++) {
        uintptr_t* next = (uintptr_t*)frame[0];
        uintptr_t ret = frame[1];
        if (ret < base || ret - base > (1ul << 30))
            break;
        printf("[jsc.abort] from=0x%lx\n", (unsigned long)(ret - base));
        fflush(stdout);
        if (next <= frame || (uintptr_t)next - (uintptr_t)frame > (1ul << 20) || ((uintptr_t)next & 7))
            break;
        frame = next;
    }
    __real_abort();
}
