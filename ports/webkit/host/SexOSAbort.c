// SPDX-License-Identifier: GPL-3.0-only
// Says where the engine gave up. WebKit, ICU, fontconfig and libc++ call abort() without a
// word in release builds; programs that hold the engine link with --wrap=abort, so those
// calls land here first. The addresses are offsets into the program image; the gates
// (scripts/webshot_gate.py, scripts/prism_gate.py) turn them into function names.
#include <stdint.h>
#include <stdio.h>
#include <unwind.h>

extern char __ehdr_start[];
_Noreturn void __real_abort(void);

static _Unwind_Reason_Code sexos_abort_frame(struct _Unwind_Context* context, void* count)
{
    uintptr_t at = (uintptr_t)_Unwind_GetIP(context);
    if (!at || ++*(int*)count > 40)
        return _URC_END_OF_STACK;
    printf("[web.abort] from=0x%lx\n", (unsigned long)(at - (uintptr_t)__ehdr_start));
    fflush(stdout);
    return _URC_NO_REASON;
}

_Noreturn void __wrap_abort(void)
{
    static int once;
    // The caller first: it is right even if walking the stack is not possible.
    printf("[web.abort] at=0x%lx\n", (unsigned long)((uintptr_t)__builtin_return_address(0) - (uintptr_t)__ehdr_start));
    fflush(stdout);
    if (!once++) {
        int count = 0;
        _Unwind_Backtrace(sexos_abort_frame, &count);
    }
    __real_abort();
}
