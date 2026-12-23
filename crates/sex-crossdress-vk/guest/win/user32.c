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

// The host behind the cell: host callback 30 of the Crossdress process
// (sex_crossdress::process::callback_va(30)). RCX = what is asked, RDX and R8 = arguments.
//   1: the next input message from the host's window into *RDX (struct host_message);
//      1 when there was one
//   3: the display: width << 32 | height << 16 | hertz, or 0 to keep crossdress_display
typedef unsigned long long (*host_call_t)(unsigned long long, unsigned long long, unsigned long long, unsigned long long);
#define HOST ((host_call_t)0x7FF7FFF00250ULL)
#define HOST_NEXT_MESSAGE 1
#define HOST_DISPLAY 3
struct host_message { UINT message; UINT reserved; WPARAM wparam; LPARAM lparam; };

#define WINDOWS 32
struct window { int used, shown; RECT rect; LONG style, exstyle; LONG_PTR longs[4]; LONG_PTR user, proc, instance, id; HWND parent; };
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

// ---- window classes ----
#define CLASSES 32
#define CLASS_NAME 64
struct window_class { int used; WCHAR name[CLASS_NAME]; WNDPROC proc; HINSTANCE instance; };
static struct window_class classes[CLASSES];

static WCHAR lower(WCHAR c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }
static int same_name(const WCHAR *a, const WCHAR *b)
{
    for (int i = 0; i < CLASS_NAME; i++) { if (lower(a[i]) != lower(b[i])) return 0; if (!a[i]) return 1; }
    return 1;
}
static void widen(WCHAR *to, const char *from) { int i = 0; if (from) for (; i < CLASS_NAME - 1 && from[i]; i++) to[i] = (unsigned char)from[i]; to[i] = 0; }
static int is_atom(const void *name) { return (ULONG_PTR)name < 0x10000; }
static struct window_class *find_class(const WCHAR *name)
{
    if (!name) return 0;
    if (is_atom(name)) { ULONG_PTR a = (ULONG_PTR)name; return a >= 0xC000 && a < 0xC000 + CLASSES && classes[a - 0xC000].used ? &classes[a - 0xC000] : 0; }
    for (int i = 0; i < CLASSES; i++) if (classes[i].used && same_name(classes[i].name, name)) return &classes[i];
    return 0;
}
static ATOM add_class(const WCHAR *name, WNDPROC proc, HINSTANCE inst)
{
    if (!name || is_atom(name) || !proc) { SetLastError(ERROR_INVALID_PARAMETER); return 0; }
    lock();
    if (find_class(name)) { unlock(); SetLastError(ERROR_CLASS_ALREADY_EXISTS); return 0; }
    for (int i = 0; i < CLASSES; i++) {
        if (classes[i].used) continue;
        classes[i].used = 1; classes[i].proc = proc; classes[i].instance = inst;
        int k = 0;
        for (; k < CLASS_NAME - 1 && name[k]; k++) classes[i].name[k] = name[k];
        classes[i].name[k] = 0;
        unlock();
        return (ATOM)(0xC000 + i);
    }
    unlock();
    SetLastError(ERROR_NOT_ENOUGH_MEMORY);
    return 0;
}
ATOM WINAPI RegisterClassExW(const WNDCLASSEXW *c) { return c ? add_class(c->lpszClassName, c->lpfnWndProc, c->hInstance) : 0; }
ATOM WINAPI RegisterClassW(const WNDCLASSW *c) { return c ? add_class(c->lpszClassName, c->lpfnWndProc, c->hInstance) : 0; }
ATOM WINAPI RegisterClassExA(const WNDCLASSEXA *c) { WCHAR n[CLASS_NAME]; if (!c || is_atom(c->lpszClassName)) return 0; widen(n, c->lpszClassName); return add_class(n, c->lpfnWndProc, c->hInstance); }
ATOM WINAPI RegisterClassA(const WNDCLASSA *c) { WCHAR n[CLASS_NAME]; if (!c || is_atom(c->lpszClassName)) return 0; widen(n, c->lpszClassName); return add_class(n, c->lpfnWndProc, c->hInstance); }
static BOOL remove_class(const WCHAR *name) { lock(); struct window_class *c = find_class(name); if (c) c->used = 0; unlock(); return c != 0; }
BOOL WINAPI UnregisterClassW(LPCWSTR name, HINSTANCE inst) { (void)inst; return remove_class(name); }
BOOL WINAPI UnregisterClassA(LPCSTR name, HINSTANCE inst) { (void)inst; WCHAR n[CLASS_NAME]; if (is_atom(name)) return remove_class((const WCHAR *)name); widen(n, name); return remove_class(n); }

static LRESULT call_proc(HWND h, UINT m, WPARAM wp, LPARAM lp)
{
    struct window *w = find(h);
    return w && w->proc ? ((WNDPROC)w->proc)(h, m, wp, lp) : 0;
}

// A window of a registered class gets WM_NCCREATE and WM_CREATE as on Windows. A class
// nobody registered still makes a window (no messages reach anyone): enough for a
// program that only needs an HWND to draw into.
HWND WINAPI CreateWindowExW(DWORD exstyle, LPCWSTR cls, LPCWSTR name, DWORD style, int x, int y, int w, int h, HWND parent, HMENU menu, HINSTANCE inst, LPVOID param)
{
    if (x == CW_USEDEFAULT) x = y = 0;
    if (w == CW_USEDEFAULT) { w = (int)crossdress_display[0]; h = (int)crossdress_display[1]; }
    lock();
    struct window_class *c = find_class(cls);
    HWND hwnd = 0;
    for (int i = 0; i < WINDOWS && !hwnd; i++) {
        if (windows[i].used) continue;
        struct window *n = &windows[i];
        n->used = 1; n->shown = 0; n->style = (LONG)style; n->exstyle = (LONG)exstyle; n->parent = parent;
        n->rect.left = x; n->rect.top = y; n->rect.right = x + w; n->rect.bottom = y + h;
        n->user = 0; n->proc = c ? (LONG_PTR)c->proc : 0; n->instance = (LONG_PTR)inst; n->id = (LONG_PTR)menu;
        for (int k = 0; k < 4; k++) n->longs[k] = 0;
        hwnd = (HWND)(ULONG_PTR)(0x20000 + 4 * i);
    }
    unlock();
    if (!hwnd) { SetLastError(ERROR_NOT_ENOUGH_MEMORY); return 0; }
    if (c) {
        CREATESTRUCTW cs = { param, inst, menu, parent, h, w, y, x, (LONG)style, name, cls, exstyle };
        if (!call_proc(hwnd, WM_NCCREATE, 0, (LPARAM)&cs) || call_proc(hwnd, WM_CREATE, 0, (LPARAM)&cs) == -1) {
            lock(); struct window *n = find(hwnd); if (n) n->used = 0; unlock();
            return 0;
        }
    }
    if (!foreground) foreground = hwnd;
    return hwnd;
}
HWND WINAPI CreateWindowExA(DWORD exstyle, LPCSTR cls, LPCSTR name, DWORD style, int x, int y, int w, int h, HWND parent, HMENU menu, HINSTANCE inst, LPVOID param)
{
    WCHAR wide[CLASS_NAME];
    (void)name;
    if (is_atom(cls)) return CreateWindowExW(exstyle, (LPCWSTR)cls, 0, style, x, y, w, h, parent, menu, inst, param);
    widen(wide, cls);
    return CreateWindowExW(exstyle, wide, 0, style, x, y, w, h, parent, menu, inst, param);
}
BOOL WINAPI DestroyWindow(HWND h)
{
    if (!find(h)) { SetLastError(ERROR_INVALID_WINDOW_HANDLE); return 0; }
    call_proc(h, WM_DESTROY, 0, 0);
    call_proc(h, WM_NCDESTROY, 0, 0);
    lock();
    struct window *w = find(h);
    if (w) w->used = 0;
    if (foreground == h) foreground = 0;
    unlock();
    return 1;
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

// ---- messages ----
// One queue for the process (a game pumps its messages on one thread). Input comes
// from the host's window each time the queue is looked at.
#define QUEUE 128
static MSG queue[QUEUE];
static unsigned queue_head, queue_len;
static int quit_posted, quit_code;
static unsigned char keys[256];
static POINT cursor;

static void push(const MSG *m)
{
    lock();
    if (queue_len < QUEUE) { queue[(queue_head + queue_len) % QUEUE] = *m; queue_len++; }
    unlock();
}
static void note_input(const MSG *m)
{
    switch (m->message) {
    case WM_KEYDOWN: case WM_SYSKEYDOWN: keys[m->wParam & 255] = 0x80 | ((keys[m->wParam & 255] ^ 1) & 1); break;
    case WM_KEYUP: case WM_SYSKEYUP: keys[m->wParam & 255] &= 1; break;
    case WM_LBUTTONDOWN: keys[VK_LBUTTON] = 0x80; break;
    case WM_LBUTTONUP: keys[VK_LBUTTON] = 0; break;
    case WM_RBUTTONDOWN: keys[VK_RBUTTON] = 0x80; break;
    case WM_RBUTTONUP: keys[VK_RBUTTON] = 0; break;
    case WM_MBUTTONDOWN: keys[VK_MBUTTON] = 0x80; break;
    case WM_MBUTTONUP: keys[VK_MBUTTON] = 0; break;
    }
    if (m->message >= WM_MOUSEFIRST && m->message <= WM_MBUTTONDBLCLK) { cursor.x = (short)LOWORD(m->lParam); cursor.y = (short)HIWORD(m->lParam); }
}
static void take_host_input(void)
{
    struct host_message hm;
    for (int i = 0; i < 64 && HOST(HOST_NEXT_MESSAGE, (unsigned long long)&hm, 0, 0); i++) {
        MSG m = { foreground, hm.message, hm.wparam, hm.lparam, GetTickCount(), { cursor.x, cursor.y } };
        if (!m.hwnd) continue;
        note_input(&m);
        m.pt = cursor;
        push(&m);
    }
}
static int in_range(const MSG *m, HWND h, UINT lo, UINT hi) { return (!h || m->hwnd == h) && ((!lo && !hi) || (m->message >= lo && m->message <= hi)); }

BOOL WINAPI PeekMessageW(LPMSG out, HWND h, UINT lo, UINT hi, UINT flags)
{
    take_host_input();
    lock();
    for (unsigned i = 0; i < queue_len; i++) {
        MSG *m = &queue[(queue_head + i) % QUEUE];
        if (!in_range(m, h, lo, hi)) continue;
        *out = *m;
        if (flags & PM_REMOVE) {
            for (unsigned k = i; k + 1 < queue_len; k++) queue[(queue_head + k) % QUEUE] = queue[(queue_head + k + 1) % QUEUE];
            queue_len--;
        }
        unlock();
        return 1;
    }
    // WM_QUIT comes once the queue is empty.
    if (quit_posted && !queue_len && ((!lo && !hi) || (lo <= WM_QUIT && WM_QUIT <= hi))) {
        MSG q = { 0, WM_QUIT, (WPARAM)quit_code, 0, GetTickCount(), { cursor.x, cursor.y } };
        *out = q;
        if (flags & PM_REMOVE) quit_posted = 0;
        unlock();
        return 1;
    }
    unlock();
    return 0;
}
BOOL WINAPI PeekMessageA(LPMSG out, HWND h, UINT lo, UINT hi, UINT flags) { return PeekMessageW(out, h, lo, hi, flags); }
BOOL WINAPI GetMessageW(LPMSG out, HWND h, UINT lo, UINT hi)
{
    while (!PeekMessageW(out, h, lo, hi, PM_REMOVE)) Sleep(1);
    return out->message != WM_QUIT;
}
BOOL WINAPI GetMessageA(LPMSG out, HWND h, UINT lo, UINT hi) { return GetMessageW(out, h, lo, hi); }
BOOL WINAPI TranslateMessage(const MSG *m)
{
    // A key that types a character: the host sent its WM_CHAR right behind it.
    (void)m;
    return 0;
}
LRESULT WINAPI DispatchMessageW(const MSG *m) { return m ? call_proc(m->hwnd, m->message, m->wParam, m->lParam) : 0; }
LRESULT WINAPI DispatchMessageA(const MSG *m) { return DispatchMessageW(m); }
LRESULT WINAPI SendMessageW(HWND h, UINT msg, WPARAM wp, LPARAM lp) { return call_proc(h, msg, wp, lp); }
LRESULT WINAPI SendMessageA(HWND h, UINT msg, WPARAM wp, LPARAM lp) { return call_proc(h, msg, wp, lp); }
BOOL WINAPI PostMessageW(HWND h, UINT msg, WPARAM wp, LPARAM lp)
{
    MSG m = { h, msg, wp, lp, GetTickCount(), { cursor.x, cursor.y } };
    if (h && !find(h)) { SetLastError(ERROR_INVALID_WINDOW_HANDLE); return 0; }
    push(&m);
    return 1;
}
BOOL WINAPI PostMessageA(HWND h, UINT msg, WPARAM wp, LPARAM lp) { return PostMessageW(h, msg, wp, lp); }
void WINAPI PostQuitMessage(int code) { quit_code = code; quit_posted = 1; }
LRESULT WINAPI DefWindowProcW(HWND h, UINT msg, WPARAM wp, LPARAM lp)
{
    (void)wp; (void)lp;
    switch (msg) {
    case WM_NCCREATE: return 1;
    case WM_CLOSE: DestroyWindow(h); return 0;
    case WM_ERASEBKGND: return 1;
    default: return 0;
    }
}
LRESULT WINAPI DefWindowProcA(HWND h, UINT msg, WPARAM wp, LPARAM lp) { return DefWindowProcW(h, msg, wp, lp); }
LRESULT WINAPI CallWindowProcW(WNDPROC proc, HWND h, UINT msg, WPARAM wp, LPARAM lp) { return proc ? proc(h, msg, wp, lp) : 0; }
LRESULT WINAPI CallWindowProcA(WNDPROC proc, HWND h, UINT msg, WPARAM wp, LPARAM lp) { return proc ? proc(h, msg, wp, lp) : 0; }

// The first show tells the window what a new window on Windows is told.
BOOL WINAPI ShowWindow(HWND h, int how)
{
    struct window *w = find(h);
    if (!w) return 0;
    int was = w->shown;
    w->shown = how != SW_HIDE;
    if (w->shown && !was) {
        foreground = h;
        call_proc(h, WM_SHOWWINDOW, 1, 0);
        call_proc(h, WM_ACTIVATE, WA_ACTIVE, 0);
        call_proc(h, WM_SETFOCUS, 0, 0);
        call_proc(h, WM_SIZE, SIZE_RESTORED, MAKELPARAM(w->rect.right - w->rect.left, w->rect.bottom - w->rect.top));
        call_proc(h, WM_MOVE, 0, MAKELPARAM(w->rect.left, w->rect.top));
    }
    return was;
}
BOOL WINAPI UpdateWindow(HWND h) { return find(h) != 0; }
BOOL WINAPI SetForegroundWindow(HWND h) { if (!find(h)) return 0; foreground = h; return 1; }
HWND WINAPI SetFocus(HWND h) { HWND old = foreground; if (find(h)) foreground = h; return old; }
HWND WINAPI GetFocus(void) { return foreground; }
HWND WINAPI GetActiveWindow(void) { return foreground; }
HWND WINAPI GetDesktopWindow(void) { return (HWND)(ULONG_PTR)0x10010; }
BOOL WINAPI SetWindowTextW(HWND h, LPCWSTR text) { (void)text; return find(h) != 0; }
BOOL WINAPI SetWindowTextA(HWND h, LPCSTR text) { (void)text; return find(h) != 0; }
BOOL WINAPI IsIconic(HWND h) { (void)h; return 0; }
BOOL WINAPI IsWindowVisible(HWND h) { struct window *w = find(h); return w && w->shown; }
BOOL WINAPI ClientToScreen(HWND h, LPPOINT p) { struct window *w = find(h); if (!w || !p) return 0; p->x += w->rect.left; p->y += w->rect.top; return 1; }
BOOL WINAPI ScreenToClient(HWND h, LPPOINT p) { struct window *w = find(h); if (!w || !p) return 0; p->x -= w->rect.left; p->y -= w->rect.top; return 1; }

// ---- keys, cursor, system values ----
SHORT WINAPI GetKeyState(int key) { unsigned char k = keys[key & 255]; return (SHORT)((k & 0x80 ? 0x8000 : 0) | (k & 1)); }
SHORT WINAPI GetAsyncKeyState(int key) { return (SHORT)(keys[key & 255] & 0x80 ? 0x8000 : 0); }
BOOL WINAPI GetCursorPos(LPPOINT p) { if (!p) return 0; struct window *w = find(foreground); *p = cursor; if (w) { p->x += w->rect.left; p->y += w->rect.top; } return 1; }
BOOL WINAPI SetCursorPos(int x, int y) { (void)x; (void)y; return 1; }
HCURSOR WINAPI SetCursor(HCURSOR c) { (void)c; return 0; }
int WINAPI ShowCursor(BOOL show) { static int count; return show ? ++count : --count; }
BOOL WINAPI ClipCursor(const RECT *r) { (void)r; return 1; }
HCURSOR WINAPI LoadCursorW(HINSTANCE inst, LPCWSTR name) { (void)inst; (void)name; return (HCURSOR)(ULONG_PTR)0x10020; }
HCURSOR WINAPI LoadCursorA(HINSTANCE inst, LPCSTR name) { (void)inst; (void)name; return (HCURSOR)(ULONG_PTR)0x10020; }
HICON WINAPI LoadIconW(HINSTANCE inst, LPCWSTR name) { (void)inst; (void)name; return (HICON)(ULONG_PTR)0x10030; }
HICON WINAPI LoadIconA(HINSTANCE inst, LPCSTR name) { (void)inst; (void)name; return (HICON)(ULONG_PTR)0x10030; }
int WINAPI GetSystemMetrics(int what)
{
    switch (what) {
    case SM_CXSCREEN: case SM_CXFULLSCREEN: case SM_CXVIRTUALSCREEN: return (int)crossdress_display[0];
    case SM_CYSCREEN: case SM_CYFULLSCREEN: case SM_CYVIRTUALSCREEN: return (int)crossdress_display[1];
    case SM_CMONITORS: return 1;
    case SM_CMOUSEBUTTONS: return 3;
    case SM_MOUSEPRESENT: return 1;
    default: return 0;
    }
}
// A message box has nowhere to show: the answer is the default button.
int WINAPI MessageBoxW(HWND h, LPCWSTR text, LPCWSTR title, UINT type) { (void)h; (void)text; (void)title; return (type & 0xF) == MB_YESNO ? IDYES : IDOK; }
int WINAPI MessageBoxA(HWND h, LPCSTR text, LPCSTR title, UINT type) { (void)h; (void)text; (void)title; return (type & 0xF) == MB_YESNO ? IDYES : IDOK; }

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

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved)
{
    (void)inst; (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        unsigned long long d = HOST(HOST_DISPLAY, 0, 0, 0);
        if (d >> 32 && ((d >> 16) & 0xFFFF)) { crossdress_display[0] = (unsigned)(d >> 32); crossdress_display[1] = (unsigned)(d >> 16) & 0xFFFF; if (d & 0xFFFF) crossdress_display[2] = (unsigned)d & 0xFFFF; }
    }
    return 1;
}
