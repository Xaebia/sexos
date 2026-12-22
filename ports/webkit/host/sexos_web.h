/* SPDX-License-Identifier: GPL-3.0-only */
/* WebKit for SexOS, as Kaleidoscope's Rust host sees it (ports/webkit/README.md).
 * One thread owns the engine: every call here is made on it. Nothing here blocks on the
 * network; the host feeds answers in through SexOSNetwork.h and turns the engine's crank
 * with sexos_web_pump(). */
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

/* One step of the engine's own work: timers, script callbacks, queued loads. Returns
 * without waiting. Call it whenever input or a network answer was handed in, and at the
 * time sexos_web_next_timer() names. */
void sexos_web_pump(void);

sexos_web_view* sexos_web_view_create(int width, int height);
void sexos_web_view_destroy(sexos_web_view*);
void sexos_web_view_resize(sexos_web_view*, int width, int height);

/* Show a document the host already holds. `base_url` is what relative addresses and the
 * page's origin are taken from; it may be null. */
void sexos_web_view_load_html(sexos_web_view*, const char* html, size_t length, const char* base_url);

/* 1 while the document or anything it asked for is still arriving. */
int sexos_web_view_is_loading(const sexos_web_view*);

/* The document's title as UTF-8 into `out` (always ends in 0). Returns its full length. */
size_t sexos_web_view_title(const sexos_web_view*, char* out, size_t capacity);

/* Lay out if needed and paint the visible part into `pixels`: width x height, 4 bytes a
 * pixel in memory order B, G, R, X, `stride` bytes a row. Returns 1 when painted. */
int sexos_web_view_paint(sexos_web_view*, uint8_t* pixels, int width, int height, int stride);

#ifdef __cplusplus
}
#endif

#endif
