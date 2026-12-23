// SPDX-License-Identifier: GPL-3.0-only
// The cell's own SHELL32.dll: the few shell calls programs make at start. The rest of
// what a program imports from SHELL32 are named stubs (make_stubs.py).
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, void *reserved) { (void)instance; (void)reason; (void)reserved; return TRUE; }

// Splits a command line the way Microsoft's C runtime does: blanks separate arguments,
// double quotes keep blanks, 2n backslashes before a quote are n backslashes, 2n+1 are n
// and a literal quote. The program's own name (first argument) takes quotes plainly.
// One LocalAlloc block: the pointer array, then the strings.
LPWSTR *WINAPI CommandLineToArgvW(LPCWSTR line, int *count)
{
    if (!count) { SetLastError(ERROR_INVALID_PARAMETER); return 0; }
    unsigned len = 0;
    while (line && line[len]) len++;
    // At most one argument per two characters, plus the name and the end mark.
    unsigned slots = len / 2 + 3;
    LPWSTR *argv = LocalAlloc(LMEM_FIXED, slots * sizeof(LPWSTR) + (len + 2) * sizeof(WCHAR));
    if (!argv) return 0;
    WCHAR *out = (WCHAR *)(argv + slots);
    int n = 0;
    const WCHAR *p = line ? line : L"";
    argv[n++] = out;
    if (*p == '"') {
        for (p++; *p && *p != '"'; p++) *out++ = *p;
        if (*p) p++;
    } else {
        for (; *p && *p != ' ' && *p != '\t'; p++) *out++ = *p;
    }
    *out++ = 0;
    for (;;) {
        while (*p == ' ' || *p == '\t') p++;
        if (!*p) break;
        argv[n++] = out;
        int quoted = 0;
        for (; *p && (quoted || (*p != ' ' && *p != '\t')); ) {
            unsigned slashes = 0;
            while (*p == '\\') { p++; slashes++; }
            if (*p == '"') {
                for (unsigned i = 0; i < slashes / 2; i++) *out++ = '\\';
                if (slashes & 1) *out++ = '"';
                else if (quoted && p[1] == '"') { *out++ = '"'; p++; }
                else quoted = !quoted;
                p++;
            } else {
                for (unsigned i = 0; i < slashes; i++) *out++ = '\\';
                if (*p && (quoted || (*p != ' ' && *p != '\t'))) *out++ = *p++;
            }
        }
        *out++ = 0;
    }
    argv[n] = 0;
    *count = n;
    return argv;
}
