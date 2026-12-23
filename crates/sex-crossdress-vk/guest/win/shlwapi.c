// SPDX-License-Identifier: GPL-3.0-only
// The cell's SHLWAPI.dll: the path calls games make. The rest of imports.txt are named stubs.
#include <windows.h>

BOOL WINAPI DllMain(HINSTANCE dll, DWORD reason, LPVOID reserved) { (void)dll; (void)reason; (void)reserved; return TRUE; }

// Whether a file or folder of that name is there.
BOOL WINAPI PathFileExistsW(LPCWSTR path)
{
    return path && GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES;
}
