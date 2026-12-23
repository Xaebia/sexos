// SPDX-License-Identifier: GPL-3.0-only
// GDI32.dll for a Crossdress cell. There is no GDI drawing here: a program draws with
// Vulkan or Direct3D. Device contexts and objects are handles with nothing behind them,
// except a DIB section's pixels, which are real memory the program writes (SDL builds
// its icons and cursors that way). Compatible contexts stay refused: DXVK asks for one
// only to set gamma ramps.
#define _GDI32_
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

__declspec(dllimport) extern unsigned crossdress_display[3];

HDC WINAPI CreateCompatibleDC(HDC dc) { (void)dc; return 0; }
HDC WINAPI CreateDCW(LPCWSTR driver, LPCWSTR device, LPCWSTR port, const DEVMODEW *dm) { (void)driver; (void)device; (void)port; (void)dm; return (HDC)(ULONG_PTR)0x10041; }
BOOL WINAPI DeleteDC(HDC dc) { return dc != 0; }
int WINAPI GetDeviceCaps(HDC dc, int what)
{
    (void)dc;
    switch (what) {
    case HORZRES: case DESKTOPHORZRES: return (int)crossdress_display[0];
    case VERTRES: case DESKTOPVERTRES: return (int)crossdress_display[1];
    case BITSPIXEL: return 32;
    case PLANES: return 1;
    case LOGPIXELSX: case LOGPIXELSY: return 96;
    case VREFRESH: return (int)crossdress_display[2];
    }
    return 0;
}
HBITMAP WINAPI CreateDIBSection(HDC dc, const BITMAPINFO *info, UINT usage, void **bits, HANDLE section, DWORD offset)
{
    (void)dc; (void)usage; (void)section; (void)offset;
    if (!info || !bits) return 0;
    LONG w = info->bmiHeader.biWidth, h = info->bmiHeader.biHeight;
    if (h < 0) h = -h;
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384) return 0;
    SIZE_T stride = (((SIZE_T)w * info->bmiHeader.biBitCount + 31) / 32) * 4;
    *bits = HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, stride * (SIZE_T)h + 16);
    // The handle is the pixels' address with the low bit set: DeleteObject frees them.
    return *bits ? (HBITMAP)((ULONG_PTR)*bits | 1) : 0;
}
HBITMAP WINAPI CreateCompatibleBitmap(HDC dc, int w, int h) { (void)dc; (void)w; (void)h; return (HBITMAP)(ULONG_PTR)0x10071; }
// Programs ask the screen's pixel format this way (a 1x1 bitmap's header, then its
// colour masks): 32 bits, blue in the low byte.
int WINAPI GetDIBits(HDC dc, HBITMAP bm, UINT start, UINT lines, LPVOID bits, LPBITMAPINFO info, UINT usage)
{
    (void)dc; (void)bm; (void)start; (void)bits; (void)usage;
    if (!info) return 0;
    if (info->bmiHeader.biBitCount == 0) {
        info->bmiHeader.biWidth = 1; info->bmiHeader.biHeight = 1; info->bmiHeader.biPlanes = 1;
        info->bmiHeader.biBitCount = 32; info->bmiHeader.biCompression = BI_BITFIELDS; info->bmiHeader.biSizeImage = 4;
    } else if (info->bmiHeader.biCompression == BI_BITFIELDS) {
        DWORD *masks = (DWORD *)info->bmiColors;
        masks[0] = 0x00FF0000; masks[1] = 0x0000FF00; masks[2] = 0x000000FF;
    }
    return (int)lines;
}
HBITMAP WINAPI CreateBitmap(int w, int h, UINT planes, UINT bpp, const void *bits) { (void)w; (void)h; (void)planes; (void)bpp; (void)bits; return (HBITMAP)(ULONG_PTR)0x10070; }
BOOL WINAPI DeleteObject(HGDIOBJ o)
{
    ULONG_PTR v = (ULONG_PTR)o;
    if (v > 0x100000 && (v & 1)) HeapFree(GetProcessHeap(), 0, (void *)(v & ~(ULONG_PTR)1));
    return o != 0;
}
HGDIOBJ WINAPI SelectObject(HDC dc, HGDIOBJ o) { (void)dc; (void)o; return 0; }
// No gamma ramp to read or set.
BOOL WINAPI GetDeviceGammaRamp(HDC dc, LPVOID ramp) { (void)dc; (void)ramp; return 0; }
BOOL WINAPI SetDeviceGammaRamp(HDC dc, LPVOID ramp) { (void)dc; (void)ramp; return 0; }
BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved) { (void)inst; (void)reason; (void)reserved; return 1; }
