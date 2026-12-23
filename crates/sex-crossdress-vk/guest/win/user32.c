// SPDX-License-Identifier: GPL-3.0-only
// USER32.dll for a Crossdress cell: the window and display calls DXVK and VKD3D make,
// answered inside the cell from a small table. No window system runs in the cell: a
// window here is a rectangle and its window longs; its pixels reach the screen through
// vulkan-1.dll's vkCreateWin32SurfaceKHR, which hands the HWND to the host.
//
// One display, DISPLAY1, with one mode. The host can change that mode before the
// program starts by writing the exported `crossdress_display` (width, height, hertz).
#define _USER32_
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

__declspec(dllexport) unsigned crossdress_display[3] = { 1920, 1080, 60 };

#define WINDOWS 32
struct window { int used; RECT rect; LONG style, exstyle; LONG_PTR longs[4]; LONG_PTR user, proc, instance, id; HWND parent; };
static struct window windows[WINDOWS];
static volatile LONG table_lock;
static HWND foreground;

#define MONITOR ((HMONITOR)(ULONG_PTR)0x10001)

static void lock(void) { while (InterlockedCompareExchange(&table_lock, 1, 0)) YieldProcessor(); }
static void unlock(void) { InterlockedExchange(&table_lock, 0); }
static struct window *find(HWND h)
{
    ULONG_PTR v = (ULONG_PTR)h;
    if (v < 0x20000 || (v & 3) || (v - 0x20000) / 4 >= WINDOWS) return 0;
    struct window *w = &windows[(v - 0x20000) / 4];
    return w->used ? w : 0;
}

HWND WINAPI CreateWindowExW(DWORD exstyle, LPCWSTR cls, LPCWSTR name, DWORD style, int x, int y, int w, int h, HWND parent, HMENU menu, HINSTANCE inst, LPVOID param)
{
    (void)cls; (void)name; (void)param;
    if (x == CW_USEDEFAULT) x = y = 0;
    if (w == CW_USEDEFAULT) { w = (int)crossdress_display[0]; h = (int)crossdress_display[1]; }
    lock();
    for (int i = 0; i < WINDOWS; i++) {
        if (windows[i].used) continue;
        struct window *n = &windows[i];
        n->used = 1; n->style = (LONG)style; n->exstyle = (LONG)exstyle; n->parent = parent;
        n->rect.left = x; n->rect.top = y; n->rect.right = x + w; n->rect.bottom = y + h;
        n->user = n->proc = 0; n->instance = (LONG_PTR)inst; n->id = (LONG_PTR)menu;
        for (int k = 0; k < 4; k++) n->longs[k] = 0;
        HWND hwnd = (HWND)(ULONG_PTR)(0x20000 + 4 * i);
        if (!foreground) foreground = hwnd;
        unlock();
        return hwnd;
    }
    unlock();
    SetLastError(ERROR_NOT_ENOUGH_MEMORY);
    return 0;
}
HWND WINAPI CreateWindowExA(DWORD exstyle, LPCSTR cls, LPCSTR name, DWORD style, int x, int y, int w, int h, HWND parent, HMENU menu, HINSTANCE inst, LPVOID param)
{
    (void)cls; (void)name;
    return CreateWindowExW(exstyle, 0, 0, style, x, y, w, h, parent, menu, inst, param);
}
BOOL WINAPI DestroyWindow(HWND h)
{
    lock();
    struct window *w = find(h);
    if (w) w->used = 0;
    if (foreground == h) foreground = 0;
    unlock();
    if (!w) SetLastError(ERROR_INVALID_WINDOW_HANDLE);
    return w != 0;
}
BOOL WINAPI IsWindow(HWND h) { return find(h) != 0; }
HWND WINAPI GetForegroundWindow(void) { return foreground; }

BOOL WINAPI GetWindowRect(HWND h, LPRECT r)
{
    struct window *w = find(h);
    if (!w || !r) { SetLastError(ERROR_INVALID_WINDOW_HANDLE); return 0; }
    *r = w->rect;
    return 1;
}
// No frame is drawn around a window here: the client area is the whole window.
BOOL WINAPI GetClientRect(HWND h, LPRECT r)
{
    struct window *w = find(h);
    if (!w || !r) { SetLastError(ERROR_INVALID_WINDOW_HANDLE); return 0; }
    r->left = r->top = 0; r->right = w->rect.right - w->rect.left; r->bottom = w->rect.bottom - w->rect.top;
    return 1;
}
BOOL WINAPI AdjustWindowRectEx(LPRECT r, DWORD style, BOOL menu, DWORD exstyle) { (void)style; (void)menu; (void)exstyle; return r != 0; }
BOOL WINAPI MoveWindow(HWND h, int x, int y, int cx, int cy, BOOL repaint)
{
    (void)repaint;
    struct window *w = find(h);
    if (!w) { SetLastError(ERROR_INVALID_WINDOW_HANDLE); return 0; }
    w->rect.left = x; w->rect.top = y; w->rect.right = x + cx; w->rect.bottom = y + cy;
    return 1;
}
BOOL WINAPI SetWindowPos(HWND h, HWND after, int x, int y, int cx, int cy, UINT flags)
{
    (void)after;
    struct window *w = find(h);
    if (!w) { SetLastError(ERROR_INVALID_WINDOW_HANDLE); return 0; }
    int ww = w->rect.right - w->rect.left, wh = w->rect.bottom - w->rect.top;
    if (!(flags & SWP_NOMOVE)) { w->rect.left = x; w->rect.top = y; }
    if (!(flags & SWP_NOSIZE)) { ww = cx; wh = cy; }
    w->rect.right = w->rect.left + ww; w->rect.bottom = w->rect.top + wh;
    return 1;
}
BOOL WINAPI SetRect(LPRECT r, int l, int t, int rr, int b) { if (!r) return 0; r->left = l; r->top = t; r->right = rr; r->bottom = b; return 1; }
BOOL WINAPI OffsetRect(LPRECT r, int dx, int dy) { if (!r) return 0; r->left += dx; r->right += dx; r->top += dy; r->bottom += dy; return 1; }

static LONG_PTR *slot(struct window *w, int index)
{
    switch (index) {
    case GWLP_USERDATA: return &w->user;
    case GWLP_WNDPROC: return &w->proc;
    case GWLP_HINSTANCE: return &w->instance;
    case GWLP_ID: return &w->id;
    default: return index >= 0 && index + 8 <= 32 && index % 8 == 0 ? &w->longs[index / 8] : 0;
    }
}
static LONG_PTR get_long(HWND h, int index)
{
    struct window *w = find(h);
    if (!w) { SetLastError(ERROR_INVALID_WINDOW_HANDLE); return 0; }
    if (index == GWL_STYLE) return w->style;
    if (index == GWL_EXSTYLE) return w->exstyle;
    LONG_PTR *s = slot(w, index);
    if (!s) { SetLastError(ERROR_INVALID_INDEX); return 0; }
    return *s;
}
static LONG_PTR set_long(HWND h, int index, LONG_PTR v)
{
    struct window *w = find(h);
    if (!w) { SetLastError(ERROR_INVALID_WINDOW_HANDLE); return 0; }
    LONG_PTR old;
    if (index == GWL_STYLE) { old = w->style; w->style = (LONG)v; return old; }
    if (index == GWL_EXSTYLE) { old = w->exstyle; w->exstyle = (LONG)v; return old; }
    LONG_PTR *s = slot(w, index);
    if (!s) { SetLastError(ERROR_INVALID_INDEX); return 0; }
    old = *s; *s = v;
    return old;
}
LONG WINAPI GetWindowLongW(HWND h, int i) { return (LONG)get_long(h, i); }
LONG WINAPI GetWindowLongA(HWND h, int i) { return (LONG)get_long(h, i); }
LONG_PTR WINAPI GetWindowLongPtrW(HWND h, int i) { return get_long(h, i); }
LONG_PTR WINAPI GetWindowLongPtrA(HWND h, int i) { return get_long(h, i); }
LONG WINAPI SetWindowLongW(HWND h, int i, LONG v) { return (LONG)set_long(h, i, v); }
LONG WINAPI SetWindowLongA(HWND h, int i, LONG v) { return (LONG)set_long(h, i, v); }
LONG_PTR WINAPI SetWindowLongPtrW(HWND h, int i, LONG_PTR v) { return set_long(h, i, v); }
LONG_PTR WINAPI SetWindowLongPtrA(HWND h, int i, LONG_PTR v) { return set_long(h, i, v); }

// ---- the display ----
static void display_rect(RECT *r) { r->left = r->top = 0; r->right = (LONG)crossdress_display[0]; r->bottom = (LONG)crossdress_display[1]; }
static const WCHAR display_name[] = L"\\\\.\\DISPLAY1";

HMONITOR WINAPI MonitorFromPoint(POINT p, DWORD flags) { (void)p; (void)flags; return MONITOR; }
HMONITOR WINAPI MonitorFromWindow(HWND h, DWORD flags) { (void)h; (void)flags; return MONITOR; }
HMONITOR WINAPI MonitorFromRect(LPCRECT r, DWORD flags) { (void)r; (void)flags; return MONITOR; }
BOOL WINAPI GetMonitorInfoW(HMONITOR m, LPMONITORINFO info)
{
    if (m != MONITOR || !info || info->cbSize < sizeof(MONITORINFO)) { SetLastError(ERROR_INVALID_PARAMETER); return 0; }
    display_rect(&info->rcMonitor);
    display_rect(&info->rcWork);
    info->dwFlags = MONITORINFOF_PRIMARY;
    if (info->cbSize >= sizeof(MONITORINFOEXW)) {
        MONITORINFOEXW *ex = (MONITORINFOEXW *)info;
        unsigned i = 0;
        for (; display_name[i]; i++) ex->szDevice[i] = display_name[i];
        ex->szDevice[i] = 0;
    }
    return 1;
}
BOOL WINAPI EnumDisplayMonitors(HDC dc, LPCRECT clip, MONITORENUMPROC proc, LPARAM param)
{
    (void)dc; (void)clip;
    RECT r;
    display_rect(&r);
    return proc ? proc(MONITOR, 0, &r, param) : 0;
}
// One mode: number 0, which is also the current and the registry one.
BOOL WINAPI EnumDisplaySettingsW(LPCWSTR device, DWORD mode, DEVMODEW *dm)
{
    (void)device;
    if (!dm || (mode != 0 && mode != ENUM_CURRENT_SETTINGS && mode != ENUM_REGISTRY_SETTINGS)) return 0;
    dm->dmSize = sizeof(DEVMODEW);
    dm->dmDriverExtra = 0;
    dm->dmFields = DM_BITSPERPEL | DM_PELSWIDTH | DM_PELSHEIGHT | DM_DISPLAYFLAGS | DM_DISPLAYFREQUENCY | DM_POSITION | DM_DISPLAYORIENTATION;
    dm->dmPosition.x = dm->dmPosition.y = 0;
    dm->dmDisplayOrientation = DMDO_DEFAULT;
    dm->dmBitsPerPel = 32;
    dm->dmPelsWidth = crossdress_display[0];
    dm->dmPelsHeight = crossdress_display[1];
    dm->dmDisplayFlags = 0;
    dm->dmDisplayFrequency = crossdress_display[2];
    return 1;
}
// The display keeps its mode. Asking for the mode it has succeeds; a test or a
// reset (no mode given) succeeds; any other mode is refused as Windows refuses one
// the display cannot do.
LONG WINAPI ChangeDisplaySettingsExW(LPCWSTR device, DEVMODEW *dm, HWND h, DWORD flags, LPVOID param)
{
    (void)device; (void)h; (void)flags; (void)param;
    if (!dm) return DISP_CHANGE_SUCCESSFUL;
    if ((dm->dmFields & DM_PELSWIDTH) && dm->dmPelsWidth != crossdress_display[0]) return DISP_CHANGE_BADMODE;
    if ((dm->dmFields & DM_PELSHEIGHT) && dm->dmPelsHeight != crossdress_display[1]) return DISP_CHANGE_BADMODE;
    return DISP_CHANGE_SUCCESSFUL;
}
// The display-configuration calls (colour and HDR details): not offered.
LONG WINAPI GetDisplayConfigBufferSizes(UINT32 flags, UINT32 *paths, UINT32 *modes) { (void)flags; if (paths) *paths = 0; if (modes) *modes = 0; return ERROR_NOT_SUPPORTED; }
LONG WINAPI QueryDisplayConfig(UINT32 flags, UINT32 *np, DISPLAYCONFIG_PATH_INFO *paths, UINT32 *nm, DISPLAYCONFIG_MODE_INFO *modes, DISPLAYCONFIG_TOPOLOGY_ID *topology) { (void)flags; (void)paths; (void)modes; (void)topology; if (np) *np = 0; if (nm) *nm = 0; return ERROR_NOT_SUPPORTED; }
LONG WINAPI DisplayConfigGetDeviceInfo(DISPLAYCONFIG_DEVICE_INFO_HEADER *packet) { (void)packet; return ERROR_NOT_SUPPORTED; }

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved) { (void)inst; (void)reason; (void)reserved; return 1; }
