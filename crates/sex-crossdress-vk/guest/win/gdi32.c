// SPDX-License-Identifier: GPL-3.0-only
// GDI32.dll for a Crossdress cell. DXVK asks for a device context only to read and set
// gamma ramps through it; there is no GDI drawing here, so there is no context to give.
#define _GDI32_
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

HDC WINAPI CreateCompatibleDC(HDC dc) { (void)dc; return 0; }
BOOL WINAPI DeleteDC(HDC dc) { (void)dc; return 0; }
BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved) { (void)inst; (void)reason; (void)reserved; return 1; }
