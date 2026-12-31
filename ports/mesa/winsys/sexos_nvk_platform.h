/* SPDX-License-Identifier: MIT */
/* The few SexOS calls the GPU service client needs, as C. On SexOS they are
 * implemented in Rust over sex-pdx (ports/mesa/service/nvk_platform.rs); host
 * tests supply a model of the GPU service behind them. */
#ifndef SEXOS_NVK_PLATFORM_H
#define SEXOS_NVK_PLATFORM_H 1

#include <stdbool.h>
#include <stdint.h>

enum sexos_nvk_platform_result {
   SEXOS_NVK_PLATFORM_OK = 0,
   SEXOS_NVK_PLATFORM_NO_ROUTE,  /* this program was not given the GPU service */
   SEXOS_NVK_PLATFORM_TIMEOUT,   /* no reply in time */
};

/* One request to the GPU service and its one-word reply. Calls are serialized
 * by the platform; other messages that arrive meanwhile are kept for the
 * program's own loop. */
enum sexos_nvk_platform_result
sexos_nvk_platform_call(uint64_t opcode, uint64_t a0, uint64_t a1, uint64_t a2,
                        uint64_t timeout_ms, uint64_t *reply);

/* Offer `bytes` at `pages` to the GPU service's devices, read and write.
 * Replaces this program's earlier offer to it. Nonzero: refused. */
uint64_t sexos_nvk_platform_offer(void *pages, uint64_t bytes);

/* This program's late-input page (sexos_nvk_late.h), read-only, or NULL. */
const void *sexos_nvk_platform_late_page(void);

void sexos_nvk_platform_yield(void);
uint64_t sexos_nvk_platform_now_ms(void);

/* Minimal Silk Shell window presentation bridge (Stage N4, backed by
 * sex_app::Window in ports/mesa/service/nvk_platform.rs). */
bool sexos_nvk_window_open(const char *title, uint32_t *out_w, uint32_t *out_h);
bool sexos_nvk_window_present_bgra(const uint32_t *bgra, uint32_t w, uint32_t h);
void sexos_nvk_window_close(void);
/* Shows the window's page at w x h without copying into it: Display draws the
 * presented GPU image there (present reply SEXOS_NVK_WSI_PRESENT_COMPOSED). */
bool sexos_nvk_window_show_only(uint32_t w, uint32_t h);
/* One swapchain message to Display, waiting briefly for its answer. False when
 * it was not delivered or no answer came: the caller keeps the copy path. */
bool sexos_nvk_display_call(void *user, uint64_t opcode, const uint64_t words[3], uint64_t *out_reply);
/* Sends to Display without waiting; its present answers are counted for
 * sexos_nvk_display_answers (the newest in *last). */
bool sexos_nvk_display_send(uint64_t opcode, const uint64_t words[3]);
uint32_t sexos_nvk_display_answers(uint64_t *last);
/* The same picture without the 16 ms pace: shows it at once if Display has taken the
 * last one. 1 shown, 0 Display is still busy (nothing copied), -1 the window closed. */
int32_t sexos_nvk_window_show_bgra(const uint32_t *bgra, uint32_t w, uint32_t h);
/* True once Display draws the picture shown last. */
bool sexos_nvk_window_shown(void);

#endif
