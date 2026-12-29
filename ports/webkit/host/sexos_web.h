/* SPDX-License-Identifier: GPL-3.0-only */
/* WebKit for SexOS, as Kaleidoscope's Rust host sees it (ports/webkit/README.md).
 * One thread owns the engine: every call here is made on it, and every call the engine
 * makes back (the tables below) arrives on it. Nothing here blocks on the network; the
 * host feeds answers in through SexOSNetwork.h and turns the engine's crank with
 * sexos_web_pump(). Strings are UTF-8 and end in 0; the engine's are only good for the
 * length of the call that hands them over. */
#ifndef SEXOS_WEB_H
#define SEXOS_WEB_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sexos_web_view sexos_web_view;

/* Once, before anything else, on the thread that will own the engine. */
void sexos_web_initialize(void);

/* A typeface for pages, from memory: SexOS has no font files. `bytes` must stay where
 * they are for the life of the program. Call after sexos_web_initialize() and before the
 * first view; returns how many faces were taken. Pages find them by family name and
 * through the generic names (sans-serif, serif, monospace). */
int sexos_web_add_font(const uint8_t* bytes, size_t length);

/* Where pages' local storage outlives the program. `origin` is "https://example.org"
 * style text; the bytes are the engine's own packing of that origin's keys and values,
 * to be kept and given back unchanged. `read` copies up to `capacity` bytes and returns
 * the full length (0: nothing kept), and is first called with no room to learn it.
 * `write` is called about a second after a page changed something. Set it before the
 * first view; without it local storage lasts as long as the program. */
struct sexos_web_storage_host {
    void* context;
    size_t (*read)(void* context, const char* origin, uint8_t* out, size_t capacity);
    void (*write)(void* context, const char* origin, const uint8_t* bytes, size_t length);
};
void sexos_web_set_storage(const struct sexos_web_storage_host* host);

/* One step of the engine's own work: timers, script callbacks, queued loads, animation
 * frames. Returns without waiting. Call it after input or a network answer was handed in,
 * and at least every 8 ms while a view is open (a page's timers have no other clock). */
void sexos_web_pump(void);

/* What a view tells its host. Any entry may be null. */
struct sexos_web_view_host {
    void* context;
    /* This part of the view no longer shows what the page would paint now. */
    void (*needs_paint)(void* context, int x, int y, int width, int height);
    void (*title)(void* context, const char* title);
    /* The address the bar should show: a load began, was redirected, committed, or the
     * page changed its own address. */
    void (*address)(void* context, const char* url);
    /* loading 1 from the start of a load to its end; percent 0..100. */
    void (*loading)(void* context, int loading, int percent);
    /* The document at `url` could not be had. The view still shows the page before. */
    void (*failed)(void* context, const char* url, int code, const char* message);
    /* The pointer's shape over the page: SEXOS_WEB_CURSOR_*. */
    void (*cursor)(void* context, int kind);
    /* The link under the pointer; "" when there is none. */
    void (*hover)(void* context, const char* url);
    /* The page asks for `url` in a new tab (a link with a target, window.open). */
    void (*open)(void* context, const char* url);
    /* `url` is not a page (or was marked for download): the host fetches it itself. */
    void (*download)(void* context, const char* url, const char* suggested_name);
    /* A page was visited (for the host's history). */
    void (*visited)(void* context, const char* url);
    /* level: 0 log, 1 warning, 2 error, 3 debug, 4 info. */
    void (*console)(void* context, int level, const char* message, const char* source, int line);
    void (*alert)(void* context, const char* message);
    int (*confirm)(void* context, const char* message);
    /* The page closed itself (window.close on a tab a script opened). */
    void (*close)(void* context);
};

sexos_web_view* sexos_web_view_create(int width, int height);
void sexos_web_view_destroy(sexos_web_view*);
/* The table is copied. Null takes the host away. */
void sexos_web_view_set_host(sexos_web_view*, const struct sexos_web_view_host*);
void sexos_web_view_resize(sexos_web_view*, int width, int height);

/* Go to an address. The document and everything it asks for come through the host's
 * network (SexOSNetwork.h), except data: and about: addresses. */
void sexos_web_view_load_url(sexos_web_view*, const char* url);
/* Show a document the host already holds. `base_url` is what relative addresses and the
 * page's origin are taken from; it may be null. */
void sexos_web_view_load_html(sexos_web_view*, const char* html, size_t length, const char* base_url);
/* Run a script in the page's main frame, as the browser itself (not as the page's own
 * script): what a host needs to drive a page it wrote, such as its own toolbar, or to
 * adjust a site. What the script evaluates to is not returned. */
void sexos_web_view_run_script(sexos_web_view*, const char* script, size_t length);
void sexos_web_view_reload(sexos_web_view*);
void sexos_web_view_stop(sexos_web_view*);
/* History: steps < 0 back, > 0 forward. can_go answers 1 when that many steps exist. */
int sexos_web_view_can_go(const sexos_web_view*, int steps);
void sexos_web_view_go(sexos_web_view*, int steps);

/* 1 while the document or anything it asked for is still arriving. */
int sexos_web_view_is_loading(const sexos_web_view*);
/* The document's title and address into `out` (always end in 0). Return the full length. */
size_t sexos_web_view_title(const sexos_web_view*, char* out, size_t capacity);
size_t sexos_web_view_url(const sexos_web_view*, char* out, size_t capacity);

/* Lay out if needed and paint the visible part into `pixels`: width x height, 4 bytes a
 * pixel in memory order B, G, R, X, `stride` bytes a row. Returns 1 when painted. */
int sexos_web_view_paint(sexos_web_view*, uint8_t* pixels, int width, int height, int stride);
/* Like sexos_web_view_paint, clipped to the dirty rectangle (dx, dy, dw, dh) in view
 * coordinates. Pixels outside that rectangle in `pixels` are left untouched. */
int sexos_web_view_paint_rect(sexos_web_view*, uint8_t* pixels, int width, int height, int stride, int dx, int dy, int dw, int dh);

/* Video and sound. The host decodes and plays; the engine asks how far it is (`state`,
 * about sixty times a second for each open stream) and for the current picture when the
 * page paints. Nothing here may block. Without a host, or in a build without video,
 * pages are told no stream can play. */
struct sexos_web_media_state {
    int ready;        /* 0 nothing yet, 1 size and length known, 2 a picture or sound to show now, 3 enough to play on */
    int failed;       /* 0 no, 1 the stream cannot be played, 2 the network failed */
    int ended;
    int has_video, has_audio;
    int width, height; /* of the pictures `frame` gives */
    double duration;  /* seconds; below 0 for a stream with no end */
    double time;      /* seconds played to */
    double buffered;  /* seconds from the start that are here */
    uint64_t frame;   /* changes with every new picture; 0 before the first */
};
struct sexos_web_media_host {
    void* context;
    /* Opens a stream; 0 when it cannot. It starts paused. */
    uint64_t (*open)(void* context, const char* url, const char* referrer);
    void (*close)(void* context, uint64_t stream);
    void (*play)(void* context, uint64_t stream, int playing);
    void (*seek)(void* context, uint64_t stream, double seconds);
    void (*volume)(void* context, uint64_t stream, float volume, int muted);
    void (*rate)(void* context, uint64_t stream, double rate);
    void (*state)(void* context, uint64_t stream, struct sexos_web_media_state* out);
    /* The current picture as BGRX, `width` x `height` as `state` gave them. 0 when there is none. */
    int (*frame)(void* context, uint64_t stream, uint8_t* pixels, int width, int height, int stride);
};
void sexos_web_set_media(const struct sexos_web_media_host* host);

/* Input, in view coordinates (CSS pixels from the view's top left). */
enum {
    SEXOS_WEB_SHIFT = 1, SEXOS_WEB_CONTROL = 2, SEXOS_WEB_ALT = 4, SEXOS_WEB_SUPER = 8,
    SEXOS_WEB_CAPS_LOCK = 16
};
enum { SEXOS_WEB_BUTTON_NONE = -1, SEXOS_WEB_BUTTON_LEFT = 0, SEXOS_WEB_BUTTON_MIDDLE = 1, SEXOS_WEB_BUTTON_RIGHT = 2 };
/* The pointer moved. `held` is the button kept down during a drag, else BUTTON_NONE. */
void sexos_web_view_mouse_move(sexos_web_view*, int x, int y, int held, int modifiers);
/* A button went down (1) or up (0). `clicks` counts presses in quick succession at one
 * place: 1, 2 for a double click, 3 for a triple one. */
void sexos_web_view_mouse_button(sexos_web_view*, int x, int y, int button, int down, int clicks, int modifiers);
/* The wheel or two fingers, in pixels: positive dy scrolls the page up (shows what is
 * above), as the hardware reports it. Returns 1 when the page took it. */
int sexos_web_view_wheel(sexos_web_view*, int x, int y, float dx, float dy, int modifiers);
/* A key went down (1) or up (0). `virtual_key` is the Windows virtual key code pages see
 * as keyCode (65 for A, 13 for Enter); `key` and `code` are the DOM names ("a", "KeyA",
 * "Enter", "ArrowLeft"); `text` is what the press types ("" for keys that type nothing).
 * Returns 1 when the page or its editing took the key, 0 when the host may use it. */
int sexos_web_view_key(sexos_web_view*, int down, int virtual_key, const char* key, const char* code, const char* text, int modifiers, int repeat);
/* The window gained or lost the keyboard. */
void sexos_web_view_set_focused(sexos_web_view*, int focused);
/* The view became visible (foreground tab / shown window) or hidden (background tab /
 * hidden window), letting WebCore suspend animation frames and throttle timers. */
void sexos_web_view_set_visible(sexos_web_view*, int visible);

/* Pointer shapes, in WebCore's order (the common ones named). */
enum {
    SEXOS_WEB_CURSOR_POINTER = 0, SEXOS_WEB_CURSOR_CROSS = 1, SEXOS_WEB_CURSOR_HAND = 2, SEXOS_WEB_CURSOR_IBEAM = 3,
    SEXOS_WEB_CURSOR_WAIT = 4, SEXOS_WEB_CURSOR_HELP = 5
};

#ifdef __cplusplus
}
#endif

#endif
