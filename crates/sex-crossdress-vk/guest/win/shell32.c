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

// The folders a program keeps its own files in (settings, saves). All of them are one
// folder next to the program, `userdata`, so that what a game saves lies in its own
// folder (which is what crossdress-vk writes back to the disk). Made on first ask.
static int user_folder(WCHAR *out)
{
    DWORD n = GetModuleFileNameW(0, out, MAX_PATH - 16);
    if (!n || n >= MAX_PATH - 16) return 0;
    while (n && out[n - 1] != '\\') n--;
    const WCHAR *leaf = L"userdata";
    for (int i = 0; leaf[i]; i++) out[n++] = leaf[i];
    out[n] = 0;
    CreateDirectoryW(out, 0);
    return 1;
}
HRESULT WINAPI SHGetFolderPathW(HWND owner, int folder, HANDLE token, DWORD flags, LPWSTR out)
{
    (void)owner; (void)folder; (void)token; (void)flags;
    return out && user_folder(out) ? S_OK : E_FAIL;
}
HRESULT WINAPI SHGetFolderPathA(HWND owner, int folder, HANDLE token, DWORD flags, LPSTR out)
{
    (void)owner; (void)folder; (void)token; (void)flags;
    WCHAR w[MAX_PATH];
    if (!out || !user_folder(w)) return E_FAIL;
    // A path with a character outside ASCII has no narrow form here.
    int i = 0;
    for (; w[i]; i++) { if (w[i] > 0x7E) return E_FAIL; out[i] = (char)w[i]; }
    out[i] = 0;
    return S_OK;
}
