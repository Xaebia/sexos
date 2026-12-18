/* SPDX-License-Identifier: MIT */
/* VK_SEXOS_surface & Mesa WSI swapchain integration over sexos_nvk_swapchain. */
#include "sexos_nvk_wsi.h"
#include "sexos_nvk_platform.h"

#include <string.h>

#define WSI_IPC_TIMEOUT_MS 200u

static bool
default_display_call(void *user,
                     uint64_t opcode,
                     uint64_t a0,
                     uint64_t a1,
                     uint64_t a2,
                     uint64_t *reply_out)
{
   (void)user;
   uint64_t reply = 0;
   enum sexos_nvk_platform_result r =
      sexos_nvk_display_call(opcode, a0, a1, a2, WSI_IPC_TIMEOUT_MS, &reply);
   if (r != SEXOS_NVK_PLATFORM_OK)
      return false;
   if (reply_out)
      *reply_out = reply;
   return true;
}

static bool
default_open_window(void *user,
                    const char *title,
                    uint32_t *out_surface_id,
                    uint32_t *out_w,
                    uint32_t *out_h,
                    uint32_t **out_pixels,
                    uint64_t *out_bytes)
{
   (void)user;
   uint32_t w = 0, h = 0;
   if (!sexos_nvk_window_open(title, &w, &h))
      return false;
   return sexos_nvk_window_surface_info(out_surface_id, out_w, out_h, out_pixels, out_bytes);
}

static bool
default_poll_window(void *user)
{
   (void)user;
   return sexos_nvk_window_poll();
}

static void
default_close_window(void *user)
{
   (void)user;
   sexos_nvk_window_close();
}

static struct sexos_nvk_wsi_ops
resolve_ops(const struct sexos_nvk_wsi_ops *ops)
{
   struct sexos_nvk_wsi_ops out = {
      .display_call = (ops && ops->display_call) ? ops->display_call : default_display_call,
      .open_window = (ops && ops->open_window) ? ops->open_window : default_open_window,
      .poll_window = (ops && ops->poll_window) ? ops->poll_window : default_poll_window,
      .close_window = (ops && ops->close_window) ? ops->close_window : default_close_window,
      .user = ops ? ops->user : NULL,
   };
   return out;
}

static bool
wsi_transport_send(void *user, uint64_t opcode, const uint64_t words[3])
{
   struct sexos_wsi_swapchain *wsi = (struct sexos_wsi_swapchain *)user;
   if (!wsi || !wsi->surface || !wsi->surface->ops.display_call)
      return false;
   uint64_t status = UINT64_MAX;
   if (!wsi->surface->ops.display_call(
           wsi->surface->ops.user, opcode, words[0], words[1], words[2], &status))
      return false;
   /* STATUS_ERR_FLAG is bit 63; 0 == STATUS_OK. */
   return (status & (UINT64_C(1) << 63)) == 0;
}

static uint64_t
wsi_transport_timeline(void *user)
{
   struct sexos_wsi_swapchain *wsi = (struct sexos_wsi_swapchain *)user;
   return sexos_nvk_wsi_query_timeline(wsi);
}

static uint32_t
align_up_u32(uint32_t value, uint32_t align)
{
   uint32_t rem = value % align;
   return rem == 0u ? value : value + (align - rem);
}

enum sexos_swapchain_status
sexos_nvk_wsi_open_surface(const char *title,
                           const struct sexos_nvk_wsi_ops *ops,
                           struct sexos_wsi_surface *out_surface)
{
   if (!out_surface)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;
   memset(out_surface, 0, sizeof(*out_surface));
   out_surface->ops = resolve_ops(ops);

   if (!out_surface->ops.open_window(
           out_surface->ops.user,
           title,
           &out_surface->surface_id,
           &out_surface->width,
           &out_surface->height,
           &out_surface->backing_pixels,
           &out_surface->backing_bytes))
      return SEXOS_SWAPCHAIN_ERR_TRANSPORT;

   if (out_surface->surface_id == 0 || out_surface->width == 0 || out_surface->height == 0)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;

   uint64_t packed_caps = 0;
   if (!out_surface->ops.display_call(
           out_surface->ops.user,
           SEXOS_SWAPCHAIN_OP_QUERY_CAPS,
           out_surface->surface_id,
           0,
           0,
           &packed_caps))
      return SEXOS_SWAPCHAIN_ERR_TRANSPORT;

   /* Sexdisplay returns SwapchainCaps(u64) matching SexosSurfaceCaps::encode_words()[1]:
    * [63:48] max_refresh_hz, [47:40] min_image_count, [39:32] max_image_count,
    * [31:24] supported_formats_mask, [23:16] supported_present_modes_mask,
    * [15:0]  cap_flags (SURFACE_CAP_*). Bit 63 set => error status code. */
   if ((packed_caps & (UINT64_C(1) << 63)) != 0 || packed_caps == 0)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;
   if (out_surface->width > UINT16_MAX || out_surface->height > UINT16_MAX)
      return SEXOS_SWAPCHAIN_ERR_INVALID_DIMENSIONS;

   uint16_t cap_flags = (uint16_t)(
      (packed_caps >> SEXOS_SURFACE_CAPS_SHIFT_CAP_FLAGS) &
      SEXOS_SURFACE_CAPS_MASK_CAP_FLAGS);
   if ((cap_flags & ~SEXOS_SURFACE_CAPS_VALID_MASK) != 0)
      return SEXOS_SWAPCHAIN_ERR_UNKNOWN_FLAGS;

   out_surface->caps.surface_id = out_surface->surface_id;
   out_surface->caps.max_width = (uint16_t)out_surface->width;
   out_surface->caps.max_height = (uint16_t)out_surface->height;
   out_surface->caps.max_refresh_hz = (uint16_t)(
      (packed_caps >> SEXOS_SURFACE_CAPS_SHIFT_MAX_REFRESH_HZ) &
      SEXOS_SURFACE_CAPS_MASK_MAX_REFRESH_HZ);
   out_surface->caps.min_image_count = (uint8_t)(
      (packed_caps >> SEXOS_SURFACE_CAPS_SHIFT_MIN_IMAGE_COUNT) &
      SEXOS_SURFACE_CAPS_MASK_MIN_IMAGE_COUNT);
   out_surface->caps.max_image_count = (uint8_t)(
      (packed_caps >> SEXOS_SURFACE_CAPS_SHIFT_MAX_IMAGE_COUNT) &
      SEXOS_SURFACE_CAPS_MASK_MAX_IMAGE_COUNT);
   out_surface->caps.supported_formats_mask = (uint8_t)(
      (packed_caps >> SEXOS_SURFACE_CAPS_SHIFT_FORMATS_MASK) &
      SEXOS_SURFACE_CAPS_MASK_FORMATS_MASK);
   out_surface->caps.supported_present_modes_mask = (uint8_t)(
      (packed_caps >> SEXOS_SURFACE_CAPS_SHIFT_PRESENT_MODES_MASK) &
      SEXOS_SURFACE_CAPS_MASK_PRESENT_MODES_MASK);
   out_surface->caps.supports_direct_scanout =
      (cap_flags & SEXOS_SURFACE_CAP_DIRECT_SCANOUT) != 0;
   out_surface->caps.supports_vram_scanout =
      (cap_flags & SEXOS_SURFACE_CAP_VRAM_SCANOUT) != 0;

   return sexos_surface_caps_validate(&out_surface->caps);
}

void
sexos_nvk_wsi_close_surface(struct sexos_wsi_surface *surface)
{
   if (!surface)
      return;
   if (surface->ops.close_window)
      surface->ops.close_window(surface->ops.user);
   memset(surface, 0, sizeof(*surface));
}

enum sexos_swapchain_status
sexos_nvk_wsi_create_swapchain(struct sexos_wsi_surface *surface,
                               enum sexos_present_mode present_mode,
                               enum sexos_swapchain_format format,
                               uint8_t image_count,
                               struct sexos_wsi_swapchain *out_wsi)
{
   if (!surface || !out_wsi || surface->surface_id == 0)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;

   memset(out_wsi, 0, sizeof(*out_wsi));
   out_wsi->surface = surface;
   out_wsi->format = format;
   out_wsi->width = surface->width;
   out_wsi->height = surface->height;

   uint32_t bpp = sexos_swapchain_format_bpp(format);
   if (bpp == 0u)
      return SEXOS_SWAPCHAIN_ERR_UNSUPPORTED_FORMAT;
   if (out_wsi->width > surface->caps.max_width)
      out_wsi->width = surface->caps.max_width;
   if (out_wsi->height > surface->caps.max_height)
      out_wsi->height = surface->caps.max_height;

   out_wsi->stride_bytes = align_up_u32(out_wsi->width * bpp, SEXOS_SWAPCHAIN_STRIDE_ALIGN);
   out_wsi->image_bytes = align_up_u32(
      out_wsi->stride_bytes * out_wsi->height, SEXOS_SWAPCHAIN_PAGE_BYTES);
   out_wsi->image_count = image_count;

   if (surface->backing_bytes < (uint64_t)out_wsi->image_bytes)
      return SEXOS_SWAPCHAIN_ERR_BUFFER_TOO_SMALL;

   out_wsi->transport.send_words = wsi_transport_send;
   out_wsi->transport.timeline_completed = wsi_transport_timeline;
   out_wsi->transport.user = out_wsi;

   enum sexos_swapchain_status st = sexos_nvk_swapchain_init(
      &out_wsi->sc,
      &surface->caps,
      present_mode,
      format,
      (uint16_t)out_wsi->width,
      (uint16_t)out_wsi->height,
      image_count,
      &out_wsi->transport);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;

   for (uint8_t i = 0; i < image_count; i++) {
      uint64_t offset = (uint64_t)i * (uint64_t)out_wsi->image_bytes;
      if (offset + out_wsi->image_bytes > surface->backing_bytes)
         offset = 0u; /* Single-bank shared pixel_region fallback when < N frames. */
      out_wsi->slot_offsets[i] = offset;

      struct sexos_swapchain_image_desc desc = {
         .surface_id = surface->surface_id,
         .image_index = i,
         .backing = SEXOS_IMAGE_BACKING_DMA_LEND,
         .format = format,
         .width = (uint16_t)out_wsi->width,
         .height = (uint16_t)out_wsi->height,
         .stride_bytes = out_wsi->stride_bytes,
         .byte_len = out_wsi->image_bytes,
         .backing_handle = UINT64_C(0x10000000) + offset,
      };
      st = sexos_nvk_swapchain_register_image(&out_wsi->sc, &desc);
      if (st != SEXOS_SWAPCHAIN_OK)
         return st;
   }
   return SEXOS_SWAPCHAIN_OK;
}

uint64_t
sexos_nvk_wsi_query_timeline(struct sexos_wsi_swapchain *wsi)
{
   if (!wsi || !wsi->surface || !wsi->surface->ops.display_call)
      return 0u;
   uint64_t reply = 0u;
   if (!wsi->surface->ops.display_call(
           wsi->surface->ops.user,
           SEXOS_SWAPCHAIN_OP_QUERY_TIMELINE,
           wsi->surface->surface_id,
           0,
           0,
           &reply))
      return wsi->last_retired_point;
   if ((reply & (UINT64_C(1) << 63)) != 0)
      return wsi->last_retired_point;
   if (reply > wsi->last_retired_point)
      wsi->last_retired_point = reply;
   return wsi->last_retired_point;
}

enum sexos_swapchain_status
sexos_nvk_wsi_acquire(struct sexos_wsi_swapchain *wsi,
                      uint8_t *out_image_index,
                      uint32_t **out_pixels,
                      uint32_t *out_stride_bytes)
{
   if (!wsi || !wsi->surface || !out_image_index)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;
   uint8_t idx = 0u;
   enum sexos_swapchain_status st = sexos_nvk_swapchain_acquire(&wsi->sc, &idx);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;
   *out_image_index = idx;
   if (out_pixels) {
      uint8_t *base = (uint8_t *)wsi->surface->backing_pixels;
      *out_pixels = base ? (uint32_t *)(base + wsi->slot_offsets[idx]) : NULL;
   }
   if (out_stride_bytes)
      *out_stride_bytes = wsi->stride_bytes;
   return SEXOS_SWAPCHAIN_OK;
}

enum sexos_swapchain_status
sexos_nvk_wsi_present(struct sexos_wsi_swapchain *wsi,
                      uint8_t image_index,
                      uint8_t flags,
                      struct sexos_present_token *out_token)
{
   if (!wsi)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;
   struct sexos_present_token tok;
   enum sexos_swapchain_status st =
      sexos_nvk_swapchain_present(&wsi->sc, image_index, flags, &tok);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;
   if (wsi->sc.present_mode == SEXOS_PRESENT_MODE_MAILBOX ||
       wsi->sc.present_mode == SEXOS_PRESENT_MODE_FIFO) {
      if (!sexos_nvk_swapchain_commit_next(&wsi->sc, &tok))
         return SEXOS_SWAPCHAIN_ERR_TRANSPORT;
   }
   if (out_token)
      *out_token = tok;
   return SEXOS_SWAPCHAIN_OK;
}

bool
sexos_nvk_wsi_poll_events(struct sexos_wsi_surface *surface)
{
   if (!surface || !surface->ops.poll_window)
      return false;
   return surface->ops.poll_window(surface->ops.user);
}

void
sexos_nvk_wsi_destroy_swapchain(struct sexos_wsi_swapchain *wsi)
{
   if (!wsi)
      return;
   memset(wsi, 0, sizeof(*wsi));
}
