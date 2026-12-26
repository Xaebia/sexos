/* SPDX-License-Identifier: MIT */
/* VK_SEXOS_surface & VK_KHR_swapchain wire codec + ring/mailbox helper. */
#include "sexos_nvk_swapchain.h"

#include <string.h>

#define SLOT_NONE UINT8_MAX

uint32_t
sexos_swapchain_format_bpp(enum sexos_swapchain_format fmt)
{
   switch (fmt) {
   case SEXOS_SWAPCHAIN_FORMAT_XRGB8888:
   case SEXOS_SWAPCHAIN_FORMAT_ARGB8888:
   case SEXOS_SWAPCHAIN_FORMAT_A2RGB10:
      return 4u;
   case SEXOS_SWAPCHAIN_FORMAT_FP16_LINEAR_REC2020:
      return 8u;
   default:
      return 0u;
   }
}

uint8_t
sexos_swapchain_format_bit(enum sexos_swapchain_format fmt)
{
   switch (fmt) {
   case SEXOS_SWAPCHAIN_FORMAT_XRGB8888:
      return (uint8_t)(1u << 0);
   case SEXOS_SWAPCHAIN_FORMAT_ARGB8888:
      return (uint8_t)(1u << 1);
   case SEXOS_SWAPCHAIN_FORMAT_A2RGB10:
      return (uint8_t)(1u << 2);
   case SEXOS_SWAPCHAIN_FORMAT_FP16_LINEAR_REC2020:
      return (uint8_t)(1u << 3);
   default:
      return 0u;
   }
}

bool
sexos_swapchain_format_is_hdr(enum sexos_swapchain_format fmt)
{
   return fmt == SEXOS_SWAPCHAIN_FORMAT_A2RGB10 ||
          fmt == SEXOS_SWAPCHAIN_FORMAT_FP16_LINEAR_REC2020;
}

uint8_t
sexos_present_mode_bit(enum sexos_present_mode mode)
{
   if ((unsigned)mode > (unsigned)SEXOS_PRESENT_MODE_VRR)
      return 0u;
   return (uint8_t)(1u << (unsigned)mode);
}

bool
sexos_present_mode_allows_tearing(enum sexos_present_mode mode)
{
   return mode == SEXOS_PRESENT_MODE_IMMEDIATE ||
          mode == SEXOS_PRESENT_MODE_VRR;
}

static bool
format_from_wire(uint8_t raw, enum sexos_swapchain_format *out)
{
   switch (raw) {
   case 1: *out = SEXOS_SWAPCHAIN_FORMAT_XRGB8888; return true;
   case 2: *out = SEXOS_SWAPCHAIN_FORMAT_ARGB8888; return true;
   case 3: *out = SEXOS_SWAPCHAIN_FORMAT_A2RGB10; return true;
   case 4: *out = SEXOS_SWAPCHAIN_FORMAT_FP16_LINEAR_REC2020; return true;
   default: return false;
   }
}

static bool
present_mode_from_wire(uint8_t raw, enum sexos_present_mode *out)
{
   switch (raw) {
   case 0: *out = SEXOS_PRESENT_MODE_IMMEDIATE; return true;
   case 1: *out = SEXOS_PRESENT_MODE_MAILBOX; return true;
   case 2: *out = SEXOS_PRESENT_MODE_FIFO; return true;
   case 3: *out = SEXOS_PRESENT_MODE_VRR; return true;
   default: return false;
   }
}

static bool
backing_from_wire(uint8_t raw, enum sexos_image_backing *out)
{
   switch (raw) {
   case 1: *out = SEXOS_IMAGE_BACKING_DMA_LEND; return true;
   case 2: *out = SEXOS_IMAGE_BACKING_VRAM_DIRECT; return true;
   case 3: *out = SEXOS_IMAGE_BACKING_NVK_OBJECT; return true;
   default: return false;
   }
}

/* ── SexosSurfaceCaps ───────────────────────────────────────────────────── */

enum sexos_swapchain_status
sexos_surface_caps_validate(const struct sexos_surface_caps *caps)
{
   if (!caps || caps->surface_id == 0)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;
   if (caps->min_image_count < SEXOS_SWAPCHAIN_MIN_IMAGES ||
       caps->max_image_count > SEXOS_SWAPCHAIN_MAX_IMAGES ||
       caps->min_image_count > caps->max_image_count)
      return SEXOS_SWAPCHAIN_ERR_INVALID_IMAGE_COUNT;
   if (caps->max_width == 0 || caps->max_height == 0 ||
       caps->max_width > SEXOS_SWAPCHAIN_MAX_WIDTH ||
       caps->max_height > SEXOS_SWAPCHAIN_MAX_HEIGHT)
      return SEXOS_SWAPCHAIN_ERR_INVALID_DIMENSIONS;
   if (caps->max_refresh_hz == 0 || caps->max_refresh_hz > SEXOS_SWAPCHAIN_MAX_REFRESH_HZ)
      return SEXOS_SWAPCHAIN_ERR_INVALID_REFRESH_RATE;
   if (caps->supported_formats_mask == 0 ||
       (caps->supported_formats_mask & ~SEXOS_SWAPCHAIN_FORMAT_ALL_MASK) != 0)
      return SEXOS_SWAPCHAIN_ERR_UNSUPPORTED_FORMAT;
   if (caps->supported_present_modes_mask == 0 ||
       (caps->supported_present_modes_mask & ~SEXOS_PRESENT_MODE_ALL_MASK) != 0)
      return SEXOS_SWAPCHAIN_ERR_UNSUPPORTED_PRESENT_MODE;
   return SEXOS_SWAPCHAIN_OK;
}

enum sexos_swapchain_status
sexos_surface_caps_encode(const struct sexos_surface_caps *caps, uint64_t words[3])
{
   enum sexos_swapchain_status st = sexos_surface_caps_validate(caps);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;
   uint16_t cap_flags = 0;
   if (caps->supports_direct_scanout)
      cap_flags |= SEXOS_SURFACE_CAP_DIRECT_SCANOUT;
   if (caps->supports_vram_scanout)
      cap_flags |= SEXOS_SURFACE_CAP_VRAM_SCANOUT;

   words[0] = ((uint64_t)caps->surface_id << 32) |
              ((uint64_t)caps->max_width << 16) |
              (uint64_t)caps->max_height;
   words[1] = ((uint64_t)caps->max_refresh_hz << 48) |
              ((uint64_t)caps->min_image_count << 40) |
              ((uint64_t)caps->max_image_count << 32) |
              ((uint64_t)caps->supported_formats_mask << 24) |
              ((uint64_t)caps->supported_present_modes_mask << 16) |
              (uint64_t)cap_flags;
   words[2] = ((uint64_t)SEXOS_SWAPCHAIN_WIRE_VERSION_V1 << 56);
   return SEXOS_SWAPCHAIN_OK;
}

enum sexos_swapchain_status
sexos_surface_caps_decode(const uint64_t words[3], struct sexos_surface_caps *out)
{
   if (!words || !out)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;
   uint8_t version = (uint8_t)(words[2] >> 56);
   if (version != SEXOS_SWAPCHAIN_WIRE_VERSION_V1)
      return SEXOS_SWAPCHAIN_ERR_INVALID_VERSION;
   if ((words[2] & UINT64_C(0x00FFFFFFFFFFFFFF)) != 0)
      return SEXOS_SWAPCHAIN_ERR_RESERVED_BITS;
   uint16_t cap_flags = (uint16_t)(words[1] & 0xFFFFu);
   if ((cap_flags & ~SEXOS_SURFACE_CAPS_VALID_MASK) != 0)
      return SEXOS_SWAPCHAIN_ERR_UNKNOWN_FLAGS;

   struct sexos_surface_caps caps = {
      .surface_id = (uint32_t)(words[0] >> 32),
      .max_width = (uint16_t)((words[0] >> 16) & 0xFFFFu),
      .max_height = (uint16_t)(words[0] & 0xFFFFu),
      .max_refresh_hz = (uint16_t)(words[1] >> 48),
      .min_image_count = (uint8_t)((words[1] >> 40) & 0xFFu),
      .max_image_count = (uint8_t)((words[1] >> 32) & 0xFFu),
      .supported_formats_mask = (uint8_t)((words[1] >> 24) & 0xFFu),
      .supported_present_modes_mask = (uint8_t)((words[1] >> 16) & 0xFFu),
      .supports_direct_scanout = (cap_flags & SEXOS_SURFACE_CAP_DIRECT_SCANOUT) != 0,
      .supports_vram_scanout = (cap_flags & SEXOS_SURFACE_CAP_VRAM_SCANOUT) != 0,
   };
   enum sexos_swapchain_status st = sexos_surface_caps_validate(&caps);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;
   *out = caps;
   return SEXOS_SWAPCHAIN_OK;
}

/* ── SwapchainImageDesc ─────────────────────────────────────────────────── */

enum sexos_swapchain_status
sexos_swapchain_image_validate(const struct sexos_swapchain_image_desc *desc)
{
   if (!desc || desc->surface_id == 0)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;
   if (desc->image_index >= SEXOS_SWAPCHAIN_MAX_IMAGES)
      return SEXOS_SWAPCHAIN_ERR_INVALID_IMAGE_INDEX;
   if (desc->backing != SEXOS_IMAGE_BACKING_DMA_LEND &&
       desc->backing != SEXOS_IMAGE_BACKING_VRAM_DIRECT &&
       desc->backing != SEXOS_IMAGE_BACKING_NVK_OBJECT)
      return SEXOS_SWAPCHAIN_ERR_INVALID_BACKING;
   uint32_t bpp = sexos_swapchain_format_bpp(desc->format);
   if (bpp == 0)
      return SEXOS_SWAPCHAIN_ERR_UNSUPPORTED_FORMAT;
   if (desc->width == 0 || desc->height == 0 ||
       desc->width > SEXOS_SWAPCHAIN_MAX_WIDTH ||
       desc->height > SEXOS_SWAPCHAIN_MAX_HEIGHT)
      return SEXOS_SWAPCHAIN_ERR_INVALID_DIMENSIONS;
   if (desc->stride_bytes == 0 || (desc->stride_bytes % SEXOS_SWAPCHAIN_STRIDE_ALIGN) != 0)
      return SEXOS_SWAPCHAIN_ERR_UNALIGNED_STRIDE;
   uint64_t min_stride = (uint64_t)desc->width * (uint64_t)bpp;
   if ((uint64_t)desc->stride_bytes < min_stride)
      return SEXOS_SWAPCHAIN_ERR_UNALIGNED_STRIDE;
   if (desc->stride_bytes / SEXOS_SWAPCHAIN_STRIDE_ALIGN > UINT16_MAX)
      return SEXOS_SWAPCHAIN_ERR_UNALIGNED_STRIDE;
   if (desc->backing == SEXOS_IMAGE_BACKING_NVK_OBJECT) {
      if ((desc->backing_handle >> 32) == 0)
         return SEXOS_SWAPCHAIN_ERR_UNALIGNED_ADDRESS;
   } else if (desc->backing_handle == 0 || (desc->backing_handle % SEXOS_SWAPCHAIN_PAGE_BYTES) != 0) {
      return SEXOS_SWAPCHAIN_ERR_UNALIGNED_ADDRESS;
   }
   if (desc->byte_len == 0 || (desc->byte_len % SEXOS_SWAPCHAIN_PAGE_BYTES) != 0)
      return SEXOS_SWAPCHAIN_ERR_UNALIGNED_LENGTH;
   uint64_t required = (uint64_t)desc->stride_bytes * (uint64_t)desc->height;
   if (desc->byte_len < required)
      return SEXOS_SWAPCHAIN_ERR_BUFFER_TOO_SMALL;
   uint64_t pages = desc->byte_len / SEXOS_SWAPCHAIN_PAGE_BYTES;
   if (pages > UINT64_C(0x00FFFFFF))
      return SEXOS_SWAPCHAIN_ERR_TRANSFER_OUT_OF_BOUNDS;
   if (desc->backing == SEXOS_IMAGE_BACKING_VRAM_DIRECT) {
      if (desc->backing_handle > SEXOS_SWAPCHAIN_MAX_GPU_VA ||
          desc->byte_len - 1u > SEXOS_SWAPCHAIN_MAX_GPU_VA - desc->backing_handle)
         return SEXOS_SWAPCHAIN_ERR_GPU_VA_OUT_OF_BOUNDS;
   }
   return SEXOS_SWAPCHAIN_OK;
}

enum sexos_swapchain_status
sexos_swapchain_image_validate_caps(const struct sexos_swapchain_image_desc *desc,
                                    const struct sexos_surface_caps *caps)
{
   enum sexos_swapchain_status st = sexos_surface_caps_validate(caps);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;
   st = sexos_swapchain_image_validate(desc);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;
   if (desc->surface_id != caps->surface_id)
      return SEXOS_SWAPCHAIN_ERR_SURFACE_MISMATCH;
   if (desc->image_index >= caps->max_image_count)
      return SEXOS_SWAPCHAIN_ERR_INVALID_IMAGE_INDEX;
   if (desc->width > caps->max_width || desc->height > caps->max_height)
      return SEXOS_SWAPCHAIN_ERR_INVALID_DIMENSIONS;
   if ((caps->supported_formats_mask & sexos_swapchain_format_bit(desc->format)) == 0)
      return SEXOS_SWAPCHAIN_ERR_UNSUPPORTED_FORMAT;
   if (desc->backing == SEXOS_IMAGE_BACKING_VRAM_DIRECT && !caps->supports_vram_scanout)
      return SEXOS_SWAPCHAIN_ERR_INVALID_BACKING;
   return SEXOS_SWAPCHAIN_OK;
}

enum sexos_swapchain_status
sexos_swapchain_image_encode(const struct sexos_swapchain_image_desc *desc, uint64_t words[3])
{
   enum sexos_swapchain_status st = sexos_swapchain_image_validate(desc);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;
   uint64_t stride_units = (uint64_t)(desc->stride_bytes / SEXOS_SWAPCHAIN_STRIDE_ALIGN);
   uint64_t pages = desc->byte_len / SEXOS_SWAPCHAIN_PAGE_BYTES;

   words[0] = ((uint64_t)desc->surface_id << 32) |
              ((uint64_t)desc->width << 16) |
              (uint64_t)desc->height;
   words[1] = desc->backing_handle;
   words[2] = ((uint64_t)SEXOS_SWAPCHAIN_WIRE_VERSION_V1 << 56) |
              ((uint64_t)desc->image_index << 48) |
              (((uint64_t)desc->backing & 0xFu) << 44) |
              (((uint64_t)desc->format & 0xFu) << 40) |
              ((stride_units & 0xFFFFu) << 24) |
              (pages & UINT64_C(0x00FFFFFF));
   return SEXOS_SWAPCHAIN_OK;
}

enum sexos_swapchain_status
sexos_swapchain_image_decode(const uint64_t words[3], struct sexos_swapchain_image_desc *out)
{
   if (!words || !out)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;
   uint8_t version = (uint8_t)(words[2] >> 56);
   if (version != SEXOS_SWAPCHAIN_WIRE_VERSION_V1)
      return SEXOS_SWAPCHAIN_ERR_INVALID_VERSION;

   enum sexos_image_backing backing;
   enum sexos_swapchain_format format;
   if (!backing_from_wire((uint8_t)((words[2] >> 44) & 0xFu), &backing))
      return SEXOS_SWAPCHAIN_ERR_INVALID_BACKING;
   if (!format_from_wire((uint8_t)((words[2] >> 40) & 0xFu), &format))
      return SEXOS_SWAPCHAIN_ERR_UNSUPPORTED_FORMAT;

   uint32_t stride_units = (uint32_t)((words[2] >> 24) & 0xFFFFu);
   uint64_t pages = words[2] & UINT64_C(0x00FFFFFF);

   struct sexos_swapchain_image_desc desc = {
      .surface_id = (uint32_t)(words[0] >> 32),
      .width = (uint16_t)((words[0] >> 16) & 0xFFFFu),
      .height = (uint16_t)(words[0] & 0xFFFFu),
      .image_index = (uint8_t)((words[2] >> 48) & 0xFFu),
      .backing = backing,
      .format = format,
      .stride_bytes = stride_units * SEXOS_SWAPCHAIN_STRIDE_ALIGN,
      .backing_handle = words[1],
      .byte_len = pages * SEXOS_SWAPCHAIN_PAGE_BYTES,
   };
   enum sexos_swapchain_status st = sexos_swapchain_image_validate(&desc);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;
   *out = desc;
   return SEXOS_SWAPCHAIN_OK;
}

/* ── PresentToken ───────────────────────────────────────────────────────── */

enum sexos_swapchain_status
sexos_present_token_validate(const struct sexos_present_token *tok)
{
   if (!tok || tok->surface_id == 0)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;
   if (tok->image_index >= SEXOS_SWAPCHAIN_MAX_IMAGES)
      return SEXOS_SWAPCHAIN_ERR_INVALID_IMAGE_INDEX;
   if (sexos_present_mode_bit(tok->present_mode) == 0)
      return SEXOS_SWAPCHAIN_ERR_UNSUPPORTED_PRESENT_MODE;
   if ((tok->flags & ~SEXOS_PRESENT_FLAGS_VALID_MASK) != 0)
      return SEXOS_SWAPCHAIN_ERR_UNKNOWN_FLAGS;
   if ((tok->flags & SEXOS_PRESENT_FLAG_ALLOW_TEARING) != 0 &&
       !sexos_present_mode_allows_tearing(tok->present_mode))
      return SEXOS_SWAPCHAIN_ERR_TEARING_NOT_ALLOWED;
   if (tok->acquire_timeline_point == 0 ||
       tok->release_timeline_point <= tok->acquire_timeline_point)
      return SEXOS_SWAPCHAIN_ERR_INVALID_TIMELINE_ORDER;
   return SEXOS_SWAPCHAIN_OK;
}

enum sexos_swapchain_status
sexos_present_token_validate_caps(const struct sexos_present_token *tok,
                                  const struct sexos_surface_caps *caps)
{
   enum sexos_swapchain_status st = sexos_surface_caps_validate(caps);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;
   st = sexos_present_token_validate(tok);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;
   if (tok->surface_id != caps->surface_id)
      return SEXOS_SWAPCHAIN_ERR_SURFACE_MISMATCH;
   if (tok->image_index >= caps->max_image_count)
      return SEXOS_SWAPCHAIN_ERR_INVALID_IMAGE_INDEX;
   if ((caps->supported_present_modes_mask & sexos_present_mode_bit(tok->present_mode)) == 0)
      return SEXOS_SWAPCHAIN_ERR_UNSUPPORTED_PRESENT_MODE;
   if ((tok->flags & SEXOS_PRESENT_FLAG_DIRECT_SCANOUT) != 0 && !caps->supports_direct_scanout)
      return SEXOS_SWAPCHAIN_ERR_DIRECT_SCANOUT_UNSUPPORTED;
   return SEXOS_SWAPCHAIN_OK;
}

enum sexos_swapchain_status
sexos_present_token_encode(const struct sexos_present_token *tok, uint64_t words[3])
{
   enum sexos_swapchain_status st = sexos_present_token_validate(tok);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;
   words[0] = ((uint64_t)SEXOS_SWAPCHAIN_WIRE_VERSION_V1 << 56) |
              ((uint64_t)tok->surface_id << 24) |
              ((uint64_t)tok->image_index << 16) |
              ((uint64_t)tok->present_mode << 8) |
              (uint64_t)tok->flags;
   words[1] = tok->acquire_timeline_point;
   words[2] = tok->release_timeline_point;
   return SEXOS_SWAPCHAIN_OK;
}

enum sexos_swapchain_status
sexos_present_token_decode(const uint64_t words[3], struct sexos_present_token *out)
{
   if (!words || !out)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;
   uint8_t version = (uint8_t)(words[0] >> 56);
   if (version != SEXOS_SWAPCHAIN_WIRE_VERSION_V1)
      return SEXOS_SWAPCHAIN_ERR_INVALID_VERSION;

   enum sexos_present_mode mode;
   if (!present_mode_from_wire((uint8_t)((words[0] >> 8) & 0xFFu), &mode))
      return SEXOS_SWAPCHAIN_ERR_UNSUPPORTED_PRESENT_MODE;

   struct sexos_present_token tok = {
      .surface_id = (uint32_t)((words[0] >> 24) & UINT64_C(0xFFFFFFFF)),
      .image_index = (uint8_t)((words[0] >> 16) & 0xFFu),
      .present_mode = mode,
      .flags = (uint8_t)(words[0] & 0xFFu),
      .acquire_timeline_point = words[1],
      .release_timeline_point = words[2],
   };
   enum sexos_swapchain_status st = sexos_present_token_validate(&tok);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;
   *out = tok;
   return SEXOS_SWAPCHAIN_OK;
}

/* ── Ring / Mailbox Swapchain State Machine ─────────────────────────────── */

enum sexos_swapchain_status
sexos_nvk_swapchain_init(struct sexos_nvk_swapchain *sc,
                         const struct sexos_surface_caps *caps,
                         enum sexos_present_mode mode,
                         enum sexos_swapchain_format format,
                         uint16_t width,
                         uint16_t height,
                         uint8_t image_count,
                         const struct sexos_nvk_swapchain_transport *transport)
{
   if (!sc)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;
   enum sexos_swapchain_status st = sexos_surface_caps_validate(caps);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;
   if (image_count < caps->min_image_count || image_count > caps->max_image_count)
      return SEXOS_SWAPCHAIN_ERR_INVALID_IMAGE_COUNT;
   if (width == 0 || height == 0 || width > caps->max_width || height > caps->max_height)
      return SEXOS_SWAPCHAIN_ERR_INVALID_DIMENSIONS;
   if ((caps->supported_formats_mask & sexos_swapchain_format_bit(format)) == 0)
      return SEXOS_SWAPCHAIN_ERR_UNSUPPORTED_FORMAT;
   if ((caps->supported_present_modes_mask & sexos_present_mode_bit(mode)) == 0)
      return SEXOS_SWAPCHAIN_ERR_UNSUPPORTED_PRESENT_MODE;

   memset(sc, 0, sizeof(*sc));
   sc->caps = *caps;
   sc->present_mode = mode;
   sc->format = format;
   sc->width = width;
   sc->height = height;
   sc->image_count = image_count;
   sc->mailbox_slot = SLOT_NONE;
   sc->scanout_slot = SLOT_NONE;
   sc->next_timeline_point = 1u;
   if (transport)
      sc->transport = *transport;
   return SEXOS_SWAPCHAIN_OK;
}

enum sexos_swapchain_status
sexos_nvk_swapchain_register_image(struct sexos_nvk_swapchain *sc,
                                   const struct sexos_swapchain_image_desc *desc)
{
   if (!sc || !desc)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;
   enum sexos_swapchain_status st = sexos_swapchain_image_validate_caps(desc, &sc->caps);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;
   if (desc->image_index >= sc->image_count)
      return SEXOS_SWAPCHAIN_ERR_INVALID_IMAGE_INDEX;
   if (desc->format != sc->format)
      return SEXOS_SWAPCHAIN_ERR_UNSUPPORTED_FORMAT;
   if (desc->width != sc->width || desc->height != sc->height)
      return SEXOS_SWAPCHAIN_ERR_INVALID_DIMENSIONS;

   uint64_t words[3];
   st = sexos_swapchain_image_encode(desc, words);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;
   if (sc->transport.send_words &&
       !sc->transport.send_words(sc->transport.user, SEXOS_SWAPCHAIN_OP_REGISTER_IMAGE, words))
      return SEXOS_SWAPCHAIN_ERR_TRANSPORT;

   struct sexos_swapchain_slot *slot = &sc->slots[desc->image_index];
   slot->desc = *desc;
   slot->state = SEXOS_SLOT_FREE;
   slot->acquire_point = 0;
   slot->release_point = 0;
   slot->present_flags = 0;
   return SEXOS_SWAPCHAIN_OK;
}

uint32_t
sexos_nvk_swapchain_retire(struct sexos_nvk_swapchain *sc, uint64_t completed_point)
{
   if (!sc)
      return 0u;
   uint32_t retired = 0u;
   for (uint8_t i = 0; i < sc->image_count; i++) {
      struct sexos_swapchain_slot *slot = &sc->slots[i];
      if (slot->state == SEXOS_SLOT_SCANOUT && slot->release_point <= completed_point) {
         slot->state = SEXOS_SLOT_FREE;
         if (sc->scanout_slot == i)
            sc->scanout_slot = SLOT_NONE;
         retired++;
      }
   }
   return retired;
}

enum sexos_swapchain_status
sexos_nvk_swapchain_acquire(struct sexos_nvk_swapchain *sc, uint8_t *out_index)
{
   if (!sc || !out_index)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;
   if (sc->transport.timeline_completed) {
      uint64_t done = sc->transport.timeline_completed(sc->transport.user);
      sexos_nvk_swapchain_retire(sc, done);
   }

   for (uint8_t step = 0; step < sc->image_count; step++) {
      uint8_t idx = (uint8_t)((sc->next_acquire_cursor + step) % sc->image_count);
      if (sc->slots[idx].state == SEXOS_SLOT_FREE) {
         sc->slots[idx].state = SEXOS_SLOT_ACQUIRED;
         sc->next_acquire_cursor = (uint8_t)((idx + 1u) % sc->image_count);
         *out_index = idx;
         return SEXOS_SWAPCHAIN_OK;
      }
   }
   return SEXOS_SWAPCHAIN_ERR_OUT_OF_IMAGES;
}

static enum sexos_swapchain_status
commit_slot(struct sexos_nvk_swapchain *sc,
            uint8_t idx,
            struct sexos_present_token *out_token)
{
   struct sexos_swapchain_slot *slot = &sc->slots[idx];
   struct sexos_present_token tok = {
      .surface_id = sc->caps.surface_id,
      .image_index = idx,
      .present_mode = sc->present_mode,
      .flags = slot->present_flags,
      .acquire_timeline_point = slot->acquire_point,
      .release_timeline_point = slot->release_point,
   };
   uint64_t words[3];
   enum sexos_swapchain_status st = sexos_present_token_encode(&tok, words);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;
   if (sc->transport.send_words &&
       !sc->transport.send_words(sc->transport.user, SEXOS_SWAPCHAIN_OP_PRESENT, words))
      return SEXOS_SWAPCHAIN_ERR_TRANSPORT;

   /* If an earlier frame is currently on scanout and tearing/immediate flip
    * replaces it, retire the previous scanout image once its timeline is met;
    * for immediate/VRR tear flips, sexdisplay releases the prior plane now. */
   if (sc->scanout_slot != SLOT_NONE && sc->scanout_slot != idx &&
       (slot->present_flags & SEXOS_PRESENT_FLAG_ALLOW_TEARING) != 0) {
      sc->slots[sc->scanout_slot].state = SEXOS_SLOT_FREE;
   }

   slot->state = SEXOS_SLOT_SCANOUT;
   sc->scanout_slot = idx;
   sc->committed_frames++;
   if (out_token)
      *out_token = tok;
   return SEXOS_SWAPCHAIN_OK;
}

enum sexos_swapchain_status
sexos_nvk_swapchain_present(struct sexos_nvk_swapchain *sc,
                            uint8_t image_index,
                            uint8_t flags,
                            struct sexos_present_token *out_token)
{
   if (!sc)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;
   if (image_index >= sc->image_count)
      return SEXOS_SWAPCHAIN_ERR_INVALID_IMAGE_INDEX;

   struct sexos_swapchain_slot *slot = &sc->slots[image_index];
   if (slot->state == SEXOS_SLOT_UNREGISTERED)
      return SEXOS_SWAPCHAIN_ERR_IMAGE_NOT_REGISTERED;
   if (slot->state != SEXOS_SLOT_ACQUIRED)
      return SEXOS_SWAPCHAIN_ERR_IMAGE_NOT_ACQUIRED;

   uint64_t acquire_pt = sc->next_timeline_point;
   uint64_t release_pt = acquire_pt + 1u;
   struct sexos_present_token tok = {
      .surface_id = sc->caps.surface_id,
      .image_index = image_index,
      .present_mode = sc->present_mode,
      .flags = flags,
      .acquire_timeline_point = acquire_pt,
      .release_timeline_point = release_pt,
   };
   enum sexos_swapchain_status st = sexos_present_token_validate_caps(&tok, &sc->caps);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;

   sc->next_timeline_point = release_pt + 1u;
   slot->acquire_point = acquire_pt;
   slot->release_point = release_pt;
   slot->present_flags = flags;
   sc->presented_frames++;

   if (sc->present_mode == SEXOS_PRESENT_MODE_IMMEDIATE ||
       sc->present_mode == SEXOS_PRESENT_MODE_VRR) {
      return commit_slot(sc, image_index, out_token);
   }

   if (sc->present_mode == SEXOS_PRESENT_MODE_MAILBOX) {
      if (sc->mailbox_slot != SLOT_NONE) {
         /* Supersede the older un-scanned-out frame immediately (zero-stall). */
         sc->slots[sc->mailbox_slot].state = SEXOS_SLOT_FREE;
         sc->dropped_frames++;
      }
      slot->state = SEXOS_SLOT_QUEUED;
      sc->mailbox_slot = image_index;
      if (out_token)
         *out_token = tok;
      return SEXOS_SWAPCHAIN_OK;
   }

   /* FIFO mode: append to bounded ring. */
   uint8_t tail = (uint8_t)((sc->fifo_head + sc->fifo_count) % SEXOS_SWAPCHAIN_MAX_IMAGES);
   sc->fifo_ring[tail] = image_index;
   sc->fifo_count++;
   slot->state = SEXOS_SLOT_QUEUED;
   if (out_token)
      *out_token = tok;
   return SEXOS_SWAPCHAIN_OK;
}

bool
sexos_nvk_swapchain_commit_next(struct sexos_nvk_swapchain *sc,
                                struct sexos_present_token *out_token)
{
   if (!sc)
      return false;

   uint8_t idx = SLOT_NONE;
   if (sc->present_mode == SEXOS_PRESENT_MODE_MAILBOX) {
      if (sc->mailbox_slot == SLOT_NONE)
         return false;
      idx = sc->mailbox_slot;
      sc->mailbox_slot = SLOT_NONE;
   } else if (sc->present_mode == SEXOS_PRESENT_MODE_FIFO) {
      if (sc->fifo_count == 0)
         return false;
      idx = sc->fifo_ring[sc->fifo_head];
      sc->fifo_head = (uint8_t)((sc->fifo_head + 1u) % SEXOS_SWAPCHAIN_MAX_IMAGES);
      sc->fifo_count--;
   } else {
      return false;
   }

   /* Prior scanout image is released when the next vblank flips to `idx`. */
   if (sc->scanout_slot != SLOT_NONE && sc->scanout_slot != idx)
      sc->slots[sc->scanout_slot].state = SEXOS_SLOT_FREE;

   return commit_slot(sc, idx, out_token) == SEXOS_SWAPCHAIN_OK;
}
