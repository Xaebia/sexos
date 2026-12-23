// SPDX-License-Identifier: GPL-3.0-only
// ADVAPI32.dll for a Crossdress cell: the few registry calls DXVK and VKD3D make (they
// look for HDR and driver settings and carry on without them), answered as an empty
// registry, and AllocateLocallyUniqueId.
#define _ADVAPI32_
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

static volatile LONG64 next_luid = 0x1000;

BOOL WINAPI AllocateLocallyUniqueId(PLUID luid)
{
    if (!luid) { SetLastError(ERROR_INVALID_PARAMETER); return 0; }
    LONG64 v = InterlockedIncrement64(&next_luid);
    luid->LowPart = (DWORD)v;
    luid->HighPart = (LONG)(v >> 32);
    return 1;
}
LSTATUS WINAPI RegOpenKeyExA(HKEY key, LPCSTR sub, DWORD options, REGSAM access, PHKEY out) { (void)key; (void)sub; (void)options; (void)access; if (out) *out = 0; return ERROR_FILE_NOT_FOUND; }
LSTATUS WINAPI RegOpenKeyExW(HKEY key, LPCWSTR sub, DWORD options, REGSAM access, PHKEY out) { (void)key; (void)sub; (void)options; (void)access; if (out) *out = 0; return ERROR_FILE_NOT_FOUND; }
LSTATUS WINAPI RegQueryValueExA(HKEY key, LPCSTR name, LPDWORD reserved, LPDWORD type, LPBYTE data, LPDWORD size) { (void)key; (void)name; (void)reserved; (void)type; (void)data; (void)size; return ERROR_FILE_NOT_FOUND; }
LSTATUS WINAPI RegQueryValueExW(HKEY key, LPCWSTR name, LPDWORD reserved, LPDWORD type, LPBYTE data, LPDWORD size) { (void)key; (void)name; (void)reserved; (void)type; (void)data; (void)size; return ERROR_FILE_NOT_FOUND; }
LSTATUS WINAPI RegNotifyChangeKeyValue(HKEY key, BOOL subtree, DWORD filter, HANDLE event, BOOL async) { (void)key; (void)subtree; (void)filter; (void)event; (void)async; return ERROR_INVALID_HANDLE; }
LSTATUS WINAPI RegCloseKey(HKEY key) { (void)key; return ERROR_SUCCESS; }

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved) { (void)inst; (void)reason; (void)reserved; return 1; }
