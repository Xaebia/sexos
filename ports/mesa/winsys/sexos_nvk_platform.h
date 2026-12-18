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

void sexos_nvk_platform_yield(void);
uint64_t sexos_nvk_platform_now_ms(void);

/* Minimal Silk Shell window presentation bridge (Stage N4, backed by
 * sex_app::Window in ports/mesa/service/nvk_platform.rs). */
bool sexos_nvk_window_open(const char *title, uint32_t *out_w, uint32_t *out_h);
bool sexos_nvk_window_present_bgra(const uint32_t *bgra, uint32_t w, uint32_t h);
void sexos_nvk_window_close(void);

/* VK_SEXOS_surface display IPC + zero-copy shared backing helpers. */
enum sexos_nvk_platform_result
sexos_nvk_display_call(uint64_t opcode, uint64_t a0, uint64_t a1, uint64_t a2,
                       uint64_t timeout_ms, uint64_t *reply);
bool sexos_nvk_window_surface_info(uint32_t *out_surface_id,
                                   uint32_t *out_w,
                                   uint32_t *out_h,
                                   uint32_t **out_pixels,
                                   uint64_t *out_bytes);
bool sexos_nvk_window_poll(void);

#endif
