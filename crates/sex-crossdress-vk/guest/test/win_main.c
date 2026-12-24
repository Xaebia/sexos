// SPDX-License-Identifier: GPL-3.0-only
// vk_triangle.exe: the Windows entry point around vk_triangle.c. No C runtime; the
// three KERNEL32 functions come from kernel32.def (crates/sex-crossdress/test).
#include <stdint.h>
__declspec(dllimport) void *GetStdHandle(uint32_t);
__declspec(dllimport) int WriteFile(void *, const void *, uint32_t, uint32_t *, void *);
__declspec(dllimport) __attribute__((noreturn)) void ExitProcess(unsigned);
int vk_triangle_run(void);

// The linker wants this from any program that uses floating point.
int _fltused = 1;
static void *out;

void vk_test_say(const char *text)
{
    uint32_t n = 0, wrote;
    while (text[n]) n++;
    WriteFile(out, text, n, &wrote, 0);
    WriteFile(out, "\n", 1, &wrote, 0);
}

void start(void)
{
    out = GetStdHandle((uint32_t)-11);
    ExitProcess((unsigned)vk_triangle_run());
}
