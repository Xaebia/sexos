/* SPDX-License-Identifier: MIT */
/*
 * SexOS WSI platform bridge (VK_SEXOS_surface + VK_KHR_swapchain) connecting
 * Mesa's wsi_common swapchain images to sexos_nvk_swapchain and Silk Shell /
 * sexdisplay presentation.
 */
#ifndef SEXOS_NVK_WSI_H
#define SEXOS_NVK_WSI_H 1

#include "sexos_nvk_swapchain.h"

#ifdef __cplusplus
extern "C" {
#endif

struct sexos_nvk_wsi_ops {
   bool (*open_window)(const char *title, uint32_t *out_w, uint32_t *out_h);
   bool (*present_bgra)(const uint32_t *bgra, uint32_t w, uint32_t h);
   void (*close_window)(void);
   bool (*display_call)(void *user, uint64_t opcode, const uint64_t words[3], uint64_t *out_reply);
   void *user;
};

struct sexos_nvk_surface {
   uint32_t surface_id;
   uint64_t display_channel;
   struct sexos_surface_caps caps;
   uint32_t width;
   uint32_t height;
   bool owns_window;
};

struct sexos_nvk_wsi_swapchain {
   struct sexos_nvk_swapchain sc;
   struct sexos_nvk_surface *surface;
   uint64_t image_handles[SEXOS_SWAPCHAIN_MAX_IMAGES];
   void *image_ptrs[SEXOS_SWAPCHAIN_MAX_IMAGES];
   uint32_t stride_bytes[SEXOS_SWAPCHAIN_MAX_IMAGES];
};

void sexos_nvk_wsi_set_ops(const struct sexos_nvk_wsi_ops *ops);

enum sexos_swapchain_status
sexos_nvk_wsi_open_surface(uint32_t surface_id,
                           uint64_t display_channel,
                           struct sexos_nvk_surface *out_surface);

void sexos_nvk_wsi_close_surface(struct sexos_nvk_surface *surface);

enum sexos_swapchain_status
sexos_nvk_wsi_create_swapchain(struct sexos_nvk_surface *surface,
                               enum sexos_present_mode mode,
                               enum sexos_swapchain_format fmt,
                               uint16_t width,
                               uint16_t height,
                               uint8_t image_count,
                               const uint64_t *image_handles,
                               void *const *image_cpu_ptrs,
                               const uint32_t *strides,
                               struct sexos_nvk_wsi_swapchain *out_wsi_sc);

enum sexos_swapchain_status
sexos_nvk_wsi_get_swapchain_images(const struct sexos_nvk_wsi_swapchain *wsi_sc,
                                   uint32_t *p_count,
                                   uint64_t *out_images);

enum sexos_swapchain_status
sexos_nvk_wsi_acquire(struct sexos_nvk_wsi_swapchain *wsi_sc,
                      uint32_t *out_index);

enum sexos_swapchain_status
sexos_nvk_wsi_present(struct sexos_nvk_wsi_swapchain *wsi_sc,
                      uint32_t image_index,
                      uint8_t flags,
                      const uint32_t *pixels_override,
                      uint32_t stride_bytes,
                      struct sexos_present_token *out_token);

void sexos_nvk_wsi_destroy_swapchain(struct sexos_nvk_wsi_swapchain *wsi_sc);

#ifdef __cplusplus
}
#endif

#endif
