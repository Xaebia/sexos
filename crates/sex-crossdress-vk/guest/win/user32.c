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
#define HOST_TRACE 6
// The first calls that make, move, size, show or end a window or change the display
// mode go to the host's log: what a program does to its window between two frames.
static volatile LONG traced;
static void trace(const char *what, HWND h, int a, int b, int c, int d)
{
    if (traced >= 160) return;
    traced++;
    HOST(HOST_TRACE, (unsigned long long)(ULONG_PTR)what, (unsigned long long)(ULONG_PTR)h << 32 | (unsigned)a, ((unsigned long long)(unsigned short)b << 48) | ((unsigned long long)(unsigned short)c << 32) | (unsigned)d);
}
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

// The host shows the cell in one window, and a Vulkan surface has that window's size.
// So a top-level window with a size is as large as the host's window, whatever the
// program asked for: a program that draws at another size than its window's makes
// Direct3D build a new swap chain for every frame.
static void refresh_display(void)
{
    unsigned long long d = HOST(HOST_DISPLAY, 0, 0, 0);
    if (d >> 32 && ((d >> 16) & 0xFFFF)) { crossdress_display[0] = (unsigned)(d >> 32); crossdress_display[1] = (unsigned)(d >> 16) & 0xFFFF; if (d & 0xFFFF) crossdress_display[2] = (unsigned)d & 0xFFFF; }
}
static void follow_display(void);
static int top_level(DWORD style, HWND parent, int w, int h) { return !parent && !(style & WS_CHILD) && w > 0 && h > 0; }
static void fit(struct window *n)
{
    if (!top_level((DWORD)n->style, n->parent, n->rect.right - n->rect.left, n->rect.bottom - n->rect.top)) return;
    n->rect.left = n->rect.top = 0; n->rect.right = (LONG)crossdress_display[0]; n->rect.bottom = (LONG)crossdress_display[1];
}

static LRESULT call_proc(HWND h, UINT m, WPARAM wp, LPARAM lp)
{
    struct window *w = find(h);
    return w && w->proc ? ((WNDPROC)w->proc)(h, m, wp, lp) : 0;
}

// A program that asked for one size and got the host window's is told so before the
// call returns, as Windows does. Posting it instead is too late: a program that reads
// its size when the message arrives (SDL) would read the host window's next size, see
// no change from what it asked for, and keep drawing for the size it read here.
static void tell_size(HWND h, struct window *n, int asked_w, int asked_h)
{
    WINDOWPOS pos = { 0 };
    int w = n->rect.right - n->rect.left, ht = n->rect.bottom - n->rect.top;
    if ((w == asked_w && ht == asked_h) || !top_level((DWORD)n->style, n->parent, w, ht)) return;
    pos.hwnd = h; pos.cx = w; pos.cy = ht; pos.flags = SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE;
    call_proc(h, WM_WINDOWPOSCHANGED, 0, (LPARAM)&pos);
    call_proc(h, WM_SIZE, SIZE_RESTORED, MAKELPARAM(w, ht));
}

// A window of a registered class gets WM_NCCREATE and WM_CREATE as on Windows. A class
// nobody registered still makes a window (no messages reach anyone): enough for a
// program that only needs an HWND to draw into.
HWND WINAPI CreateWindowExW(DWORD exstyle, LPCWSTR cls, LPCWSTR name, DWORD style, int x, int y, int w, int h, HWND parent, HMENU menu, HINSTANCE inst, LPVOID param)
{
    if (x == CW_USEDEFAULT) x = y = 0;
    // (Through follow_display, so that a size that changed is also told to the windows
    // that exist already.)
    follow_display();
    if (w == CW_USEDEFAULT) { w = (int)crossdress_display[0]; h = (int)crossdress_display[1]; }
    if (top_level(style, parent, w, h)) { x = y = 0; w = (int)crossdress_display[0]; h = (int)crossdress_display[1]; }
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
    trace("CreateWindowEx", hwnd, x, w, h, (int)style);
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
    trace("DestroyWindow", h, 0, 0, 0, 0);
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
    if (top_level((DWORD)w->style, w->parent, w->rect.right - w->rect.left, w->rect.bottom - w->rect.top)) follow_display();
    *r = w->rect;
    return 1;
}
// No frame is drawn around a window here: the client area is the whole window.
BOOL WINAPI GetClientRect(HWND h, LPRECT r)
{
    struct window *w = find(h);
    if (!w || !r) { SetLastError(ERROR_INVALID_WINDOW_HANDLE); return 0; }
    if (top_level((DWORD)w->style, w->parent, w->rect.right - w->rect.left, w->rect.bottom - w->rect.top)) follow_display();
    r->left = r->top = 0; r->right = w->rect.right - w->rect.left; r->bottom = w->rect.bottom - w->rect.top;
    return 1;
}
BOOL WINAPI AdjustWindowRectEx(LPRECT r, DWORD style, BOOL menu, DWORD exstyle) { (void)style; (void)menu; (void)exstyle; return r != 0; }
BOOL WINAPI MoveWindow(HWND h, int x, int y, int cx, int cy, BOOL repaint)
{
    trace("MoveWindow", h, x, cx, cy, y);
    (void)repaint;
    struct window *w = find(h);
    if (!w) { SetLastError(ERROR_INVALID_WINDOW_HANDLE); return 0; }
    w->rect.left = x; w->rect.top = y; w->rect.right = x + cx; w->rect.bottom = y + cy;
    fit(w);
    tell_size(h, w, cx, cy);
    return 1;
}
BOOL WINAPI SetWindowPos(HWND h, HWND after, int x, int y, int cx, int cy, UINT flags)
{
    trace("SetWindowPos", h, x, cx, cy, (int)flags);
    (void)after;
    struct window *w = find(h);
    if (!w) { SetLastError(ERROR_INVALID_WINDOW_HANDLE); return 0; }
    int ww = w->rect.right - w->rect.left, wh = w->rect.bottom - w->rect.top;
    if (!(flags & SWP_NOMOVE)) { w->rect.left = x; w->rect.top = y; }
    if (!(flags & SWP_NOSIZE)) { ww = cx; wh = cy; }
    w->rect.right = w->rect.left + ww; w->rect.bottom = w->rect.top + wh;
    fit(w);
    if (!(flags & SWP_NOSIZE)) tell_size(h, w, cx, cy);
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
    if (index == GWL_STYLE || index == GWL_EXSTYLE) trace("SetWindowLong", h, index, 0, 0, (int)v);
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
// The host's window can change its size while the program runs (a new window is often
// given its final size only after it opened). The top-level windows follow, and each
// is told as Windows tells a window that was resized.
static void follow_display(void)
{
    static WINDOWPOS pos;
    unsigned w0 = crossdress_display[0], h0 = crossdress_display[1];
    refresh_display();
    if (crossdress_display[0] == w0 && crossdress_display[1] == h0) return;
    for (int i = 0; i < WINDOWS; i++) {
        struct window *n = &windows[i];
        if (!n->used || !top_level((DWORD)n->style, n->parent, n->rect.right - n->rect.left, n->rect.bottom - n->rect.top)) continue;
        fit(n);
        HWND h = (HWND)(ULONG_PTR)(0x20000 + i * 4);
        pos.hwnd = h; pos.x = pos.y = 0; pos.cx = (int)crossdress_display[0]; pos.cy = (int)crossdress_display[1]; pos.flags = SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE;
        MSG changed = { h, WM_WINDOWPOSCHANGED, 0, (LPARAM)&pos, GetTickCount(), { cursor.x, cursor.y } };
        MSG sized = { h, WM_SIZE, SIZE_RESTORED, MAKELPARAM(pos.cx, pos.cy), changed.time, changed.pt };
        push(&changed);
        push(&sized);
        trace("HostResize", h, 0, pos.cx, pos.cy, 0);
    }
}
static void take_host_input(void)
{
    struct host_message hm;
    follow_display();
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
    trace("ShowWindow", h, how, 0, 0, 0);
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
    trace("ChangeDisplaySettingsEx", h, dm ? (int)dm->dmPelsWidth : -1, dm ? (int)dm->dmPelsHeight : -1, 0, (int)flags);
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

// ---- what SDL2's Windows video and input drivers ask for (first game: vkQuake) ----
BOOL WINAPI EnumDisplayDevicesW(LPCWSTR device, DWORD index, PDISPLAY_DEVICEW out, DWORD flags)
{
    (void)flags;
    if (!out || index != 0) return 0;
    DWORD cb = out->cb;
    for (unsigned i = sizeof(DWORD); i < cb && i < sizeof(*out); i++) ((char *)out)[i] = 0;
    const WCHAR *name = device ? L"\\\\.\\DISPLAY1\\Monitor0" : display_name;
    const WCHAR *text = device ? L"Crossdress display" : L"Crossdress adapter";
    for (int i = 0; name[i]; i++) out->DeviceName[i] = name[i];
    for (int i = 0; text[i]; i++) out->DeviceString[i] = text[i];
    out->StateFlags = device ? (DISPLAY_DEVICE_ACTIVE | DISPLAY_DEVICE_ATTACHED) : (DISPLAY_DEVICE_ATTACHED_TO_DESKTOP | DISPLAY_DEVICE_PRIMARY_DEVICE);
    return 1;
}
// The ANSI form (DXVK's Direct3D 9 lists its adapters by display with it).
BOOL WINAPI EnumDisplayDevicesA(LPCSTR device, DWORD index, PDISPLAY_DEVICEA out, DWORD flags)
{
    (void)flags;
    if (!out || index != 0) return 0;
    DWORD cb = out->cb;
    for (unsigned i = sizeof(DWORD); i < cb && i < sizeof(*out); i++) ((char *)out)[i] = 0;
    const char *name = device ? "\\\\.\\DISPLAY1\\Monitor0" : "\\\\.\\DISPLAY1";
    const char *text = device ? "Crossdress display" : "Crossdress adapter";
    for (int i = 0; name[i]; i++) out->DeviceName[i] = name[i];
    for (int i = 0; text[i]; i++) out->DeviceString[i] = text[i];
    out->StateFlags = device ? (DISPLAY_DEVICE_ACTIVE | DISPLAY_DEVICE_ATTACHED) : (DISPLAY_DEVICE_ATTACHED_TO_DESKTOP | DISPLAY_DEVICE_PRIMARY_DEVICE);
    return 1;
}
BOOL WINAPI SetProcessDPIAware(void) { return 1; }
UINT WINAPI GetDoubleClickTime(void) { return 500; }
// Scan codes of the main block of a US keyboard (set 1) for virtual keys, and back.
static const unsigned char scan_of_vk[][2] = {
    {VK_ESCAPE,1},{'1',2},{'2',3},{'3',4},{'4',5},{'5',6},{'6',7},{'7',8},{'8',9},{'9',10},{'0',11},{VK_OEM_MINUS,12},{VK_OEM_PLUS,13},{VK_BACK,14},
    {VK_TAB,15},{'Q',16},{'W',17},{'E',18},{'R',19},{'T',20},{'Y',21},{'U',22},{'I',23},{'O',24},{'P',25},{VK_OEM_4,26},{VK_OEM_6,27},{VK_RETURN,28},
    {VK_CONTROL,29},{'A',30},{'S',31},{'D',32},{'F',33},{'G',34},{'H',35},{'J',36},{'K',37},{'L',38},{VK_OEM_1,39},{VK_OEM_7,40},{VK_OEM_3,41},
    {VK_SHIFT,42},{VK_OEM_5,43},{'Z',44},{'X',45},{'C',46},{'V',47},{'B',48},{'N',49},{'M',50},{VK_OEM_COMMA,51},{VK_OEM_PERIOD,52},{VK_OEM_2,53},
    {VK_MENU,56},{VK_SPACE,57},{VK_CAPITAL,58},{VK_F1,59},{VK_F2,60},{VK_F3,61},{VK_F4,62},{VK_F5,63},{VK_F6,64},{VK_F7,65},{VK_F8,66},{VK_F9,67},{VK_F10,68},
    {VK_HOME,71},{VK_UP,72},{VK_PRIOR,73},{VK_LEFT,75},{VK_RIGHT,77},{VK_END,79},{VK_DOWN,80},{VK_NEXT,81},{VK_INSERT,82},{VK_DELETE,83},{VK_F11,87},{VK_F12,88},
};
static const char unshifted[] = "\0\0331234567890-=\b\tqwertyuiop[]\r\0asdfghjkl;'`\0\\zxcvbnm,./\0\0\0 ";
static const char shifted[] = "\0\033!@#$%^&*()_+\b\tQWERTYUIOP{}\r\0ASDFGHJKL:\"~\0|ZXCVBNM<>?\0\0\0 ";
static UINT scan_from_vk(UINT vk) { for (unsigned i = 0; i < sizeof scan_of_vk / 2; i++) if (scan_of_vk[i][0] == vk) return scan_of_vk[i][1]; return 0; }
static UINT vk_from_scan(UINT sc) { for (unsigned i = 0; i < sizeof scan_of_vk / 2; i++) if (scan_of_vk[i][1] == (sc & 0xFF)) return scan_of_vk[i][0]; return 0; }
UINT WINAPI MapVirtualKeyW(UINT code, UINT type)
{
    switch (type) {
    case MAPVK_VK_TO_VSC: case MAPVK_VK_TO_VSC_EX: return scan_from_vk(code);
    case MAPVK_VSC_TO_VK: case MAPVK_VSC_TO_VK_EX: return vk_from_scan(code);
    case MAPVK_VK_TO_CHAR: { UINT sc = scan_from_vk(code); return sc && sc < sizeof unshifted ? (UINT)(unsigned char)shifted[sc] : 0; }
    }
    return 0;
}
int WINAPI ToUnicode(UINT vk, UINT scan, const BYTE *state, LPWSTR out, int n, UINT flags)
{
    (void)flags;
    UINT sc = scan & 0xFF ? scan & 0xFF : scan_from_vk(vk);
    if ((scan & 0x8000) || !out || n < 1 || !sc || sc >= sizeof unshifted) return 0;
    int shift = state && (state[VK_SHIFT] & 0x80);
    if (state && (state[VK_CAPITAL] & 1) && unshifted[sc] >= 'a' && unshifted[sc] <= 'z') shift = !shift;
    char c = shift ? shifted[sc] : unshifted[sc];
    if (!c) return 0;
    out[0] = (WCHAR)c;
    return 1;
}
HKL WINAPI GetKeyboardLayout(DWORD thread) { (void)thread; return (HKL)(ULONG_PTR)0x04090409; }
BOOL WINAPI GetKeyboardState(PBYTE out) { if (!out) return 0; for (int i = 0; i < 256; i++) out[i] = keys[i]; return 1; }
LONG WINAPI GetMessageTime(void) { return (LONG)GetTickCount(); }
LPARAM WINAPI GetMessageExtraInfo(void) { return 0; }
HWND WINAPI GetParent(HWND h) { struct window *w = find(h); return w ? w->parent : 0; }
HMENU WINAPI GetMenu(HWND h) { (void)h; return 0; }
DWORD WINAPI GetWindowThreadProcessId(HWND h, LPDWORD pid) { if (!find(h)) return 0; if (pid) *pid = GetCurrentProcessId(); return GetCurrentThreadId(); }

// Window properties: SDL keeps its own window record under one.
#define PROPS 64
static struct { HWND window; WCHAR name[32]; HANDLE value; } props[PROPS];
static void prop_name(WCHAR *to, LPCWSTR name)
{
    int i = 0;
    if (is_atom(name)) { to[0] = '#'; to[1] = (WCHAR)(ULONG_PTR)name; i = 2; }
    else for (; i < 31 && name[i]; i++) to[i] = name[i];
    to[i] = 0;
}
static int find_prop(HWND h, LPCWSTR name)
{
    WCHAR n[32];
    prop_name(n, name);
    for (int i = 0; i < PROPS; i++) {
        if (props[i].window != h) continue;
        int j = 0;
        while (j < 32 && props[i].name[j] == n[j] && n[j]) j++;
        if (j < 32 && props[i].name[j] == n[j]) return i;
    }
    return -1;
}
BOOL WINAPI SetPropW(HWND h, LPCWSTR name, HANDLE value)
{
    if (!find(h) || !name) return 0;
    lock();
    int i = find_prop(h, name);
    for (int k = 0; i < 0 && k < PROPS; k++) if (!props[k].window) { i = k; props[k].window = h; prop_name(props[k].name, name); }
    if (i >= 0) props[i].value = value;
    unlock();
    return i >= 0;
}
HANDLE WINAPI GetPropW(HWND h, LPCWSTR name) { if (!name) return 0; int i = find_prop(h, name); return i < 0 ? 0 : props[i].value; }
HANDLE WINAPI RemovePropW(HWND h, LPCWSTR name)
{
    if (!name) return 0;
    lock();
    int i = find_prop(h, name);
    HANDLE v = i < 0 ? 0 : props[i].value;
    if (i >= 0) props[i].window = 0;
    unlock();
    return v;
}
BOOL WINAPI GetClassInfoExW(HINSTANCE inst, LPCWSTR name, LPWNDCLASSEXW out)
{
    (void)inst;
    struct window_class *c = find_class(name);
    if (!c || !out) { SetLastError(ERROR_CLASS_DOES_NOT_EXIST); return 0; }
    UINT cb = out->cbSize;
    for (unsigned i = 0; i < sizeof *out; i++) ((char *)out)[i] = 0;
    out->cbSize = cb; out->lpfnWndProc = c->proc; out->hInstance = c->instance; out->lpszClassName = c->name;
    return 1;
}
// There is no device context to draw with: a handle that the GDI32 here knows.
HDC WINAPI GetDC(HWND h) { (void)h; return (HDC)(ULONG_PTR)0x10040; }
int WINAPI ReleaseDC(HWND h, HDC dc) { (void)h; (void)dc; return 1; }
// No timers yet: the id is given, WM_TIMER never comes.
UINT_PTR WINAPI SetTimer(HWND h, UINT_PTR id, UINT ms, TIMERPROC proc) { (void)h; (void)ms; (void)proc; return id ? id : 1; }
BOOL WINAPI KillTimer(HWND h, UINT_PTR id) { (void)h; (void)id; return 1; }
// No raw input devices: programs fall back to window messages for mouse and keys.
BOOL WINAPI RegisterRawInputDevices(PCRAWINPUTDEVICE devices, UINT n, UINT size) { (void)devices; (void)n; (void)size; SetLastError(ERROR_NOT_SUPPORTED); return 0; }
UINT WINAPI GetRawInputDeviceList(PRAWINPUTDEVICELIST list, PUINT count, UINT size) { (void)list; (void)size; if (count) *count = 0; return 0; }
UINT WINAPI GetRawInputData(HRAWINPUT in, UINT what, LPVOID data, PUINT size, UINT header) { (void)in; (void)what; (void)data; (void)size; (void)header; return (UINT)-1; }
UINT WINAPI GetRawInputDeviceInfoA(HANDLE dev, UINT what, LPVOID data, PUINT size) { (void)dev; (void)what; (void)data; (void)size; return (UINT)-1; }
UINT WINAPI RegisterWindowMessageA(LPCSTR name) { (void)name; static LONG next = 0xC100; return (UINT)InterlockedIncrement(&next); }
HDEVNOTIFY WINAPI RegisterDeviceNotificationW(HANDLE to, LPVOID filter, DWORD flags) { (void)to; (void)filter; (void)flags; return (HDEVNOTIFY)(ULONG_PTR)0x10050; }
BOOL WINAPI UnregisterDeviceNotification(HDEVNOTIFY h) { (void)h; return 1; }
static HWND capture;
HWND WINAPI SetCapture(HWND h) { HWND old = capture; capture = h; return old; }
BOOL WINAPI ReleaseCapture(void) { capture = 0; return 1; }
BOOL WINAPI TrackMouseEvent(LPTRACKMOUSEEVENT e) { (void)e; return 1; }
// No settings to read (screen saver, mouse speed, high contrast): the caller keeps its defaults.
BOOL WINAPI SystemParametersInfoW(UINT what, UINT n, PVOID data, UINT flags) { (void)what; (void)n; (void)data; (void)flags; return 0; }
BOOL WINAPI SystemParametersInfoA(UINT what, UINT n, PVOID data, UINT flags) { (void)what; (void)n; (void)data; (void)flags; return 0; }
BOOL WINAPI IntersectRect(LPRECT out, const RECT *a, const RECT *b)
{
    if (!out || !a || !b) return 0;
    RECT r = { a->left > b->left ? a->left : b->left, a->top > b->top ? a->top : b->top, a->right < b->right ? a->right : b->right, a->bottom < b->bottom ? a->bottom : b->bottom };
    if (r.left >= r.right || r.top >= r.bottom) { out->left = out->top = out->right = out->bottom = 0; return 0; }
    *out = r;
    return 1;
}
BOOL WINAPI PtInRect(const RECT *r, POINT p) { return r && p.x >= r->left && p.x < r->right && p.y >= r->top && p.y < r->bottom; }
BOOL WINAPI InvalidateRect(HWND h, const RECT *r, BOOL erase) { (void)h; (void)r; (void)erase; return 1; }
BOOL WINAPI ValidateRect(HWND h, const RECT *r) { (void)h; (void)r; return 1; }
BOOL WINAPI GetUpdateRect(HWND h, LPRECT r, BOOL erase) { (void)h; (void)r; (void)erase; return 0; }
// No other programs' input to hook.
HHOOK WINAPI SetWindowsHookExW(int id, HOOKPROC proc, HINSTANCE mod, DWORD thread) { (void)id; (void)proc; (void)mod; (void)thread; return (HHOOK)(ULONG_PTR)0x10060; }
BOOL WINAPI UnhookWindowsHookEx(HHOOK h) { (void)h; return 1; }
LRESULT WINAPI CallNextHookEx(HHOOK h, int code, WPARAM wp, LPARAM lp) { (void)h; (void)code; (void)wp; (void)lp; return 0; }
// Icons and cursors are not shown: handles only.
HANDLE WINAPI CopyImage(HANDLE h, UINT type, int cx, int cy, UINT flags) { (void)type; (void)cx; (void)cy; (void)flags; return h; }
HICON WINAPI CreateIconIndirect(PICONINFO info) { (void)info; return (HICON)(ULONG_PTR)0x10031; }
HICON WINAPI CreateIconFromResource(PBYTE bits, DWORD size, BOOL icon, DWORD version) { (void)bits; (void)size; (void)icon; (void)version; return (HICON)(ULONG_PTR)0x10032; }
BOOL WINAPI DestroyIcon(HICON h) { (void)h; return 1; }
BOOL WINAPI FlashWindowEx(PFLASHWINFO info) { (void)info; return 0; }
HWND WINAPI SetActiveWindow(HWND h) { HWND old = foreground; if (find(h)) foreground = h; return old; }
BOOL WINAPI AttachThreadInput(DWORD from, DWORD to, BOOL attach) { (void)from; (void)to; (void)attach; return 1; }
BOOL WINAPI SetLayeredWindowAttributes(HWND h, COLORREF key, BYTE alpha, DWORD flags) { (void)h; (void)key; (void)alpha; (void)flags; return 1; }
int WINAPI SetWindowRgn(HWND h, HRGN region, BOOL redraw) { (void)h; (void)region; (void)redraw; return 1; }
int WINAPI GetWindowTextLengthW(HWND h) { (void)h; return 0; }
int WINAPI GetWindowTextW(HWND h, LPWSTR out, int n) { (void)h; if (out && n > 0) out[0] = 0; return 0; }
BOOL WINAPI GetClipCursor(LPRECT r) { if (!r) return 0; display_rect(r); return 1; }
// No clipboard yet.
BOOL WINAPI OpenClipboard(HWND h) { (void)h; return 0; }
BOOL WINAPI CloseClipboard(void) { return 0; }
BOOL WINAPI EmptyClipboard(void) { return 0; }
HANDLE WINAPI GetClipboardData(UINT format) { (void)format; return 0; }
HANDLE WINAPI SetClipboardData(UINT format, HANDLE data) { (void)format; (void)data; return 0; }
BOOL WINAPI IsClipboardFormatAvailable(UINT format) { (void)format; return 0; }
DWORD WINAPI GetClipboardSequenceNumber(void) { return 0; }
// A message for no window (SDL wakes its loop this way).
BOOL WINAPI PostThreadMessageW(DWORD thread, UINT msg, WPARAM wp, LPARAM lp) { (void)thread; MSG m = { 0, msg, wp, lp, GetTickCount(), { 0, 0 } }; lock(); push(&m); unlock(); return 1; }
// Waits for input or the handles: here it looks for input, then sleeps a little.
DWORD WINAPI MsgWaitForMultipleObjects(DWORD n, const HANDLE *handles, BOOL all, DWORD ms, DWORD mask)
{
    (void)all; (void)mask;
    DWORD start = GetTickCount();
    for (;;) {
        take_host_input();
        if (queue_len || quit_posted) return WAIT_OBJECT_0 + n;
        if (n) { DWORD r = WaitForMultipleObjects(n, handles, 0, 0); if (r != WAIT_TIMEOUT) return r; }
        if (ms != INFINITE && GetTickCount() - start >= ms) return WAIT_TIMEOUT;
        Sleep(1);
    }
}

DWORD WINAPI MsgWaitForMultipleObjectsEx(DWORD n, const HANDLE *handles, DWORD ms, DWORD mask, DWORD flags)
{
    (void)flags;
    return MsgWaitForMultipleObjects(n, handles, 0, ms, mask);
}

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved)
{
    (void)inst; (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        refresh_display();
    }
    return 1;
}
