/* SPDX-License-Identifier: MIT */
/* VK_SEXOS_surface / Mesa WSI bridge over sexos_nvk_swapchain + sexdisplay PDX IPC. */
#ifndef SEXOS_NVK_WSI_H
#define SEXOS_NVK_WSI_H 1

#include <stdbool.h>
#include <stdint.h>

#include "sexos_nvk_swapchain.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Injectable transport ops for SexOS (`sexos_nvk_display_call`) or host WSI tests. */
struct sexos_nvk_wsi_ops {
   bool (*display_call)(void *user,
                        uint64_t opcode,
                        uint64_t a0,
                        uint64_t a1,
                        uint64_t a2,
                        uint64_t *reply_out);
   bool (*open_window)(void *user,
                       const char *title,
                       uint32_t *out_surface_id,
                       uint32_t *out_w,
                       uint32_t *out_h,
                       uint32_t **out_pixels,
                       uint64_t *out_bytes);
   bool (*poll_window)(void *user);
   void (*close_window)(void *user);
   void *user;
};

struct sexos_wsi_surface {
   uint32_t surface_id;
   uint32_t width;
   uint32_t height;
   uint32_t *backing_pixels;
   uint64_t backing_bytes;
   struct sexos_surface_caps caps;
   struct sexos_nvk_wsi_ops ops;
};

struct sexos_wsi_swapchain {
   struct sexos_nvk_swapchain sc;
   struct sexos_nvk_swapchain_transport transport;
   struct sexos_wsi_surface *surface;
   enum sexos_swapchain_format format;
   uint32_t width;
   uint32_t height;
   uint32_t stride_bytes;
   uint32_t image_bytes;
   uint8_t image_count;
   uint64_t slot_offsets[SEXOS_SWAPCHAIN_MAX_IMAGES];
   uint64_t last_retired_point;
};

enum sexos_swapchain_status
sexos_nvk_wsi_open_surface(const char *title,
                           const struct sexos_nvk_wsi_ops *ops,
                           struct sexos_wsi_surface *out_surface);

void
sexos_nvk_wsi_close_surface(struct sexos_wsi_surface *surface);

enum sexos_swapchain_status
sexos_nvk_wsi_create_swapchain(struct sexos_wsi_surface *surface,
                               enum sexos_present_mode present_mode,
                               enum sexos_swapchain_format format,
                               uint8_t image_count,
                               struct sexos_wsi_swapchain *out_wsi);

enum sexos_swapchain_status
sexos_nvk_wsi_acquire(struct sexos_wsi_swapchain *wsi,
                      uint8_t *out_image_index,
                      uint32_t **out_pixels,
                      uint32_t *out_stride_bytes);

enum sexos_swapchain_status
sexos_nvk_wsi_present(struct sexos_wsi_swapchain *wsi,
                      uint8_t image_index,
                      uint8_t flags,
                      struct sexos_present_token *out_token);

uint64_t
sexos_nvk_wsi_query_timeline(struct sexos_wsi_swapchain *wsi);

bool
sexos_nvk_wsi_poll_events(struct sexos_wsi_surface *surface);

void
sexos_nvk_wsi_destroy_swapchain(struct sexos_wsi_swapchain *wsi);

#ifdef __cplusplus
}
#endif

#endif
