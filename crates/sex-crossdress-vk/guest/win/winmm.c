// SPDX-License-Identifier: GPL-3.0-only
// WINMM.dll for a Crossdress cell: the multimedia timer. Sound devices: none yet, so the
// counts are 0 and programs run silent.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved) { (void)inst; (void)reason; (void)reserved; return 1; }
// The cell's clock already has millisecond steps.
unsigned WINAPI timeBeginPeriod(unsigned ms) { (void)ms; return 0; }
unsigned WINAPI timeEndPeriod(unsigned ms) { (void)ms; return 0; }
DWORD WINAPI timeGetTime(void) { return GetTickCount(); }
unsigned WINAPI waveOutGetNumDevs(void) { return 0; }
unsigned WINAPI waveInGetNumDevs(void) { return 0; }
unsigned WINAPI joyGetNumDevs(void) { return 0; }
