/* SPDX-License-Identifier: MIT */
/* SexOS WSI surface, swapchain image enumeration, and presentation bridge. */
#include "sexos_nvk_wsi.h"
#include "sexos_nvk_platform.h"

#include <stdlib.h>
#include <string.h>

#ifdef __sexos__
static struct sexos_nvk_wsi_ops g_ops = {
   .open_window = sexos_nvk_window_open,
   .present_bgra = sexos_nvk_window_present_bgra,
   .close_window = sexos_nvk_window_close,
   .display_call = sexos_nvk_display_call,
   .user = NULL,
   .show_only = sexos_nvk_window_show_only,
   .window_ready = sexos_nvk_window_shown,
   .display_send = sexos_nvk_display_send,
   .display_answers = sexos_nvk_display_answers,
};
#else
static struct sexos_nvk_wsi_ops g_ops = { 0 };
#endif

void
sexos_nvk_wsi_set_ops(const struct sexos_nvk_wsi_ops *ops)
{
   if (ops) {
      g_ops = *ops;
   } else {
      memset(&g_ops, 0, sizeof(g_ops));
   }
}

static struct {
   uint32_t surface_id;
   struct sexos_nvk_wsi_target target;
} g_targets[SEXOS_NVK_WSI_MAX_TARGETS];

bool
sexos_nvk_wsi_bind_surface(uint32_t surface_id, const struct sexos_nvk_wsi_target *target)
{
   if (surface_id == 0u)
      return false;
   if (target && (!target->present || target->width == 0u || target->height == 0u ||
                  target->width > SEXOS_SWAPCHAIN_MAX_WIDTH ||
                  target->height > SEXOS_SWAPCHAIN_MAX_HEIGHT))
      return false;
   unsigned free_slot = SEXOS_NVK_WSI_MAX_TARGETS;
   for (unsigned i = 0; i < SEXOS_NVK_WSI_MAX_TARGETS; i++) {
      if (g_targets[i].surface_id == surface_id) {
         if (target)
            g_targets[i].target = *target;
         else
            memset(&g_targets[i], 0, sizeof(g_targets[i]));
         return true;
      }
      if (g_targets[i].surface_id == 0u && free_slot == SEXOS_NVK_WSI_MAX_TARGETS)
         free_slot = i;
   }
   if (!target)
      return true;
   if (free_slot == SEXOS_NVK_WSI_MAX_TARGETS)
      return false;
   g_targets[free_slot].surface_id = surface_id;
   g_targets[free_slot].target = *target;
   return true;
}

static const struct sexos_nvk_wsi_target *
wsi_target_for(uint32_t surface_id)
{
   if (surface_id == 0u)
      return NULL;
   for (unsigned i = 0; i < SEXOS_NVK_WSI_MAX_TARGETS; i++) {
      if (g_targets[i].surface_id == surface_id)
         return &g_targets[i].target;
   }
   return NULL;
}

/* SEXOS_PRESENT_WAIT set: every present waits for Display's answer, as before
 * presents went out without waiting (for before/after measurements). */
static bool
present_wait(void)
{
   static int wait = -1;
   if (wait < 0)
      wait = getenv("SEXOS_PRESENT_WAIT") != NULL;
   return wait == 1;
}

static bool
wsi_transport_send(void *user, uint64_t opcode, const uint64_t words[3])
{
   struct sexos_nvk_wsi_swapchain *wsi_sc = (struct sexos_nvk_wsi_swapchain *)user;
   if (wsi_sc) {
      wsi_sc->last_reply = 0u;
      /* Display draws nothing of a window the program hands its frames to. */
      if (wsi_sc->surface && wsi_sc->surface->has_target)
         return true;
      if (opcode == SEXOS_SWAPCHAIN_OP_PRESENT && !wsi_sc->ask_display)
         return true;
   }
   /* Display composes this swapchain: don't wait for its answer (about 3 ms);
    * it is read at the next present. */
   if (wsi_sc && opcode == SEXOS_SWAPCHAIN_OP_PRESENT && wsi_sc->composed &&
       g_ops.display_send && g_ops.display_answers && !present_wait()) {
      if (g_ops.display_send(opcode, words)) {
         wsi_sc->last_reply = SEXOS_NVK_WSI_PRESENT_COMPOSED;
         wsi_sc->awaiting = true;
         return true;
      }
      wsi_sc->composed = false;
   }
   if (g_ops.display_call) {
      uint64_t reply = 0;
      /* No Display link (or an old Display): the copy path still shows the frame. */
      if (g_ops.display_call(g_ops.user, opcode, words, &reply) && wsi_sc) {
         wsi_sc->last_reply = reply;
         if (opcode == SEXOS_SWAPCHAIN_OP_PRESENT) {
            wsi_sc->composed = reply == SEXOS_NVK_WSI_PRESENT_COMPOSED;
            wsi_sc->unanswered = 0u;
         }
      }
   }
   return true;
}

static uint64_t
wsi_transport_completed(void *user)
{
   struct sexos_nvk_wsi_swapchain *wsi_sc = (struct sexos_nvk_wsi_swapchain *)user;
   if (!wsi_sc)
      return 0u;
   /* Release the prior scanout frame once the next frame has entered scanout. */
   return wsi_sc->sc.next_timeline_point;
}

enum sexos_swapchain_status
sexos_nvk_wsi_open_surface(uint32_t surface_id,
                           uint64_t display_channel,
                           struct sexos_nvk_surface *out_surface)
{
   if (!out_surface)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;

   memset(out_surface, 0, sizeof(*out_surface));
   uint32_t sid = surface_id ? surface_id : 1u;
   out_surface->surface_id = sid;
   out_surface->display_channel = display_channel;

   uint32_t w = 1280u;
   uint32_t h = 720u;
   const struct sexos_nvk_wsi_target *target = wsi_target_for(surface_id);
   if (target) {
      /* The program's own window: no second one. */
      out_surface->has_target = true;
      out_surface->target = *target;
      w = target->width;
      h = target->height;
   } else if (g_ops.open_window) {
      uint32_t ow = 0u, oh = 0u;
      if (g_ops.open_window("SexOS Vulkan", &ow, &oh)) {
         out_surface->owns_window = true;
         if (ow > 0u && ow <= SEXOS_SWAPCHAIN_MAX_WIDTH)
            w = ow;
         if (oh > 0u && oh <= SEXOS_SWAPCHAIN_MAX_HEIGHT)
            h = oh;
      }
   }
   out_surface->width = w;
   out_surface->height = h;

   out_surface->caps = (struct sexos_surface_caps){
      .surface_id = sid,
      .min_image_count = SEXOS_SWAPCHAIN_MIN_IMAGES,
      .max_image_count = SEXOS_SWAPCHAIN_MAX_IMAGES,
      .max_width = SEXOS_SWAPCHAIN_MAX_WIDTH,
      .max_height = SEXOS_SWAPCHAIN_MAX_HEIGHT,
      .max_refresh_hz = 120u,
      .supported_formats_mask = SEXOS_SWAPCHAIN_FORMAT_ALL_MASK,
      .supported_present_modes_mask = SEXOS_PRESENT_MODE_ALL_MASK,
      .supports_direct_scanout = true,
      .supports_vram_scanout = true,
   };

   if (g_ops.display_call) {
      uint64_t words[3] = { sid, display_channel, 0u };
      uint64_t reply = 0u;
      if (g_ops.display_call(g_ops.user, SEXOS_SWAPCHAIN_OP_QUERY_CAPS, words, &reply) &&
          reply != 0u) {
         /* When display_call encodes wire caps in `words`, decode them into out_surface->caps. */
         struct sexos_surface_caps probed;
         if (sexos_surface_caps_decode(words, &probed) == SEXOS_SWAPCHAIN_OK)
            out_surface->caps = probed;
      }
   }

   return sexos_surface_caps_validate(&out_surface->caps);
}

bool
sexos_nvk_wsi_sync_surface_size(struct sexos_nvk_surface *surface)
{
   if (!surface || !surface->has_target)
      return false;
   const struct sexos_nvk_wsi_target *target = wsi_target_for(surface->surface_id);
   if (!target)
      return false;
   bool changed = (target->width != surface->width || target->height != surface->height);
   surface->target = *target;
   surface->width = target->width;
   surface->height = target->height;
   return changed;
}

void
sexos_nvk_wsi_close_surface(struct sexos_nvk_surface *surface)
{
   if (!surface)
      return;
   if (surface->owns_window && g_ops.close_window) {
      g_ops.close_window();
   }
   memset(surface, 0, sizeof(*surface));
}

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
                               struct sexos_nvk_wsi_swapchain *out_wsi_sc)
{
   if (!surface || !out_wsi_sc || !image_handles)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;

   memset(out_wsi_sc, 0, sizeof(*out_wsi_sc));
   out_wsi_sc->surface = surface;

   struct sexos_nvk_swapchain_transport transport = {
      .send_words = wsi_transport_send,
      .timeline_completed = wsi_transport_completed,
      .user = out_wsi_sc,
   };

   enum sexos_swapchain_status st = sexos_nvk_swapchain_init(
      &out_wsi_sc->sc, &surface->caps, mode, fmt, width, height, image_count, &transport);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;

   uint32_t bpp = sexos_swapchain_format_bpp(fmt);
   uint32_t min_stride = (uint32_t)width * bpp;
   uint32_t aligned_min_stride =
      (min_stride + SEXOS_SWAPCHAIN_STRIDE_ALIGN - 1u) & ~(SEXOS_SWAPCHAIN_STRIDE_ALIGN - 1u);

   for (uint8_t i = 0; i < image_count; i++) {
      uint32_t stride = strides && strides[i] ? strides[i] : aligned_min_stride;
      uint32_t wire_stride =
         (stride + SEXOS_SWAPCHAIN_STRIDE_ALIGN - 1u) & ~(SEXOS_SWAPCHAIN_STRIDE_ALIGN - 1u);
      uint64_t byte_len =
         ((uint64_t)wire_stride * (uint64_t)height + SEXOS_SWAPCHAIN_PAGE_BYTES - 1u) &
         ~(SEXOS_SWAPCHAIN_PAGE_BYTES - 1u);

      /* Align backing handle cleanly to 4 KiB wire contract for sexdisplay scanout registration. */
      uintptr_t raw_ptr = image_cpu_ptrs ? (uintptr_t)image_cpu_ptrs[i] : 0u;
      uint64_t backing_va = raw_ptr
         ? ((uint64_t)raw_ptr & ~(SEXOS_SWAPCHAIN_PAGE_BYTES - 1u))
         : (UINT64_C(0x100000) + ((uint64_t)i * UINT64_C(0x1000000)));
      if (backing_va > SEXOS_SWAPCHAIN_MAX_GPU_VA || backing_va == 0u)
         backing_va = UINT64_C(0x100000) + ((uint64_t)i * UINT64_C(0x1000000));

      struct sexos_swapchain_image_desc desc = {
         .surface_id = surface->surface_id,
         .image_index = i,
         .backing = SEXOS_IMAGE_BACKING_DMA_LEND,
         .format = fmt,
         .width = width,
         .height = height,
         .stride_bytes = wire_stride,
         .backing_handle = backing_va,
         .byte_len = byte_len,
      };
      st = sexos_nvk_swapchain_register_image(&out_wsi_sc->sc, &desc);
      if (st != SEXOS_SWAPCHAIN_OK)
         return st;

      out_wsi_sc->image_handles[i] = image_handles[i];
      out_wsi_sc->image_ptrs[i] = image_cpu_ptrs ? image_cpu_ptrs[i] : NULL;
      out_wsi_sc->stride_bytes[i] = stride;
   }

   return SEXOS_SWAPCHAIN_OK;
}

enum sexos_swapchain_status
sexos_nvk_wsi_get_swapchain_images(const struct sexos_nvk_wsi_swapchain *wsi_sc,
                                   uint32_t *p_count,
                                   uint64_t *out_images)
{
   if (!wsi_sc || !p_count)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;

   uint32_t total = wsi_sc->sc.image_count;
   if (!out_images) {
      *p_count = total;
      return SEXOS_SWAPCHAIN_OK;
   }

   uint32_t n = *p_count < total ? *p_count : total;
   for (uint32_t i = 0; i < n; i++)
      out_images[i] = wsi_sc->image_handles[i];
   *p_count = n;
   return (n < total) ? SEXOS_SWAPCHAIN_ERR_BUFFER_TOO_SMALL : SEXOS_SWAPCHAIN_OK;
}

static bool g_defer;
static bool g_may_skip;

bool
sexos_nvk_wsi_may_skip(void)
{
   return g_may_skip;
}

static struct sexos_nvk_wsi_swapchain *g_pending;

void
sexos_nvk_wsi_defer_presents(bool on)
{
   g_defer = on;
}

static void
unlist(struct sexos_nvk_wsi_swapchain *wsi_sc)
{
   for (struct sexos_nvk_wsi_swapchain **at = &g_pending; *at; at = &(*at)->next_pending) {
      if (*at == wsi_sc) {
         *at = wsi_sc->next_pending;
         wsi_sc->next_pending = NULL;
         return;
      }
   }
}

static void
take_oldest(struct sexos_nvk_wsi_swapchain *wsi_sc)
{
   wsi_sc->pending_count--;
   memmove(wsi_sc->pending, wsi_sc->pending + 1, wsi_sc->pending_count);
   memmove(wsi_sc->pending_flags, wsi_sc->pending_flags + 1, wsi_sc->pending_count);
   if (wsi_sc->pending_count == 0u)
      unlist(wsi_sc);
}

/* Waits for the oldest pending image and shows it. */
static void
show_oldest(struct sexos_nvk_wsi_swapchain *wsi_sc)
{
   const uint8_t image = wsi_sc->pending[0], flags = wsi_sc->pending_flags[0];
   (void)wsi_sc->image_done(wsi_sc->image_done_user, image, true);
   take_oldest(wsi_sc);
   struct sexos_present_token tok;
   const enum sexos_swapchain_status st =
      sexos_nvk_wsi_present(wsi_sc, image, flags, NULL, 0u, &tok);
   if (st != SEXOS_SWAPCHAIN_OK)
      wsi_sc->pending_status = st;
}

bool
sexos_nvk_wsi_show_pending(void)
{
   struct sexos_nvk_wsi_swapchain *next;
   for (struct sexos_nvk_wsi_swapchain *w = g_pending; w; w = next) {
      next = w->next_pending;
      while (w->pending_count && w->image_done(w->image_done_user, w->pending[0], false))
         show_oldest(w);
   }
   return g_pending != NULL;
}

void
sexos_nvk_wsi_drop_pending(struct sexos_nvk_wsi_swapchain *wsi_sc)
{
   while (wsi_sc && wsi_sc->pending_count) {
      (void)wsi_sc->image_done(wsi_sc->image_done_user, wsi_sc->pending[0], true);
      take_oldest(wsi_sc);
   }
}

enum sexos_swapchain_status
sexos_nvk_wsi_present_drawn(struct sexos_nvk_wsi_swapchain *wsi_sc,
                            uint32_t image_index,
                            uint8_t flags)
{
   if (!wsi_sc || image_index >= wsi_sc->sc.image_count)
      return SEXOS_SWAPCHAIN_ERR_INVALID_IMAGE_INDEX;

   if (!wsi_sc->image_done) {
      struct sexos_present_token tok;
      return sexos_nvk_wsi_present(wsi_sc, image_index, flags, NULL, 0u, &tok);
   }
   for (unsigned i = 0; i < wsi_sc->pending_count; i++) {
      if (wsi_sc->pending[i] == image_index)
         return SEXOS_SWAPCHAIN_ERR_INVALID_IMAGE_INDEX;
   }
   if (wsi_sc->pending_count == 0u) {
      wsi_sc->next_pending = g_pending;
      g_pending = wsi_sc;
   }
   wsi_sc->pending[wsi_sc->pending_count] = (uint8_t)image_index;
   wsi_sc->pending_flags[wsi_sc->pending_count++] = flags;

   const unsigned leave = g_defer && wsi_sc->surface && wsi_sc->surface->has_target ? 1u : 0u;
   while (wsi_sc->pending_count > leave)
      show_oldest(wsi_sc);
   if (leave)
      sexos_nvk_wsi_show_pending();

   const enum sexos_swapchain_status st = wsi_sc->pending_status;
   wsi_sc->pending_status = SEXOS_SWAPCHAIN_OK;
   return st;
}

enum sexos_swapchain_status
sexos_nvk_wsi_acquire(struct sexos_nvk_wsi_swapchain *wsi_sc,
                      uint32_t *out_index)
{
   if (!wsi_sc || !out_index)
      return SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID;

   if (wsi_sc->surface) {
      sexos_nvk_wsi_sync_surface_size(wsi_sc->surface);
      if (wsi_sc->surface->width != wsi_sc->sc.width ||
          wsi_sc->surface->height != wsi_sc->sc.height)
         return SEXOS_SWAPCHAIN_ERR_OUT_OF_DATE;
   }

   uint8_t idx = 0u;
   enum sexos_swapchain_status st = sexos_nvk_swapchain_acquire(&wsi_sc->sc, &idx);
   if (st == SEXOS_SWAPCHAIN_ERR_OUT_OF_IMAGES && wsi_sc->pending_count) {
      show_oldest(wsi_sc);
      st = sexos_nvk_swapchain_acquire(&wsi_sc->sc, &idx);
   }
   if (st == SEXOS_SWAPCHAIN_OK)
      *out_index = idx;
   return st;
}

enum sexos_swapchain_status
sexos_nvk_wsi_present(struct sexos_nvk_wsi_swapchain *wsi_sc,
                      uint32_t image_index,
                      uint8_t flags,
                      const uint32_t *pixels_override,
                      uint32_t stride_bytes,
                      struct sexos_present_token *out_token)
{
   if (!wsi_sc || image_index >= wsi_sc->sc.image_count)
      return SEXOS_SWAPCHAIN_ERR_INVALID_IMAGE_INDEX;

   /* Display's answer takes milliseconds and its repaint costs CPU time, so it
    * hears only of frames it can show: not while it still has the last one
    * (that frame is dropped, as on the copy path), and rarely while it
    * leaves the drawing to the copy. */
   /* The answers to presents sent without waiting: any that is not COMPOSED
    * (Display turned images off), or none for a while, goes back to asking. */
   if (wsi_sc->composed && g_ops.display_answers) {
      uint64_t last = 0u;
      if (g_ops.display_answers(&last) > 0u) {
         wsi_sc->unanswered = 0u;
         wsi_sc->awaiting = false;
         if (last != SEXOS_NVK_WSI_PRESENT_COMPOSED)
            wsi_sc->composed = false;
      } else if (wsi_sc->awaiting && ++wsi_sc->unanswered > SEXOS_NVK_WSI_UNANSWERED_MAX) {
         wsi_sc->composed = false;
      }
   }

   const bool ready = !g_ops.window_ready || g_ops.window_ready();
   wsi_sc->ask_display = wsi_sc->gpu_object[image_index] && ready && wsi_sc->ask_in == 0u;
   if (ready && wsi_sc->ask_in > 0u)
      wsi_sc->ask_in--;

   bool out_of_date = false;
   if (wsi_sc->surface) {
      sexos_nvk_wsi_sync_surface_size(wsi_sc->surface);
      out_of_date = (wsi_sc->surface->width != wsi_sc->sc.width ||
                     wsi_sc->surface->height != wsi_sc->sc.height);
   }

   enum sexos_swapchain_status st = sexos_nvk_swapchain_present(
      &wsi_sc->sc, (uint8_t)image_index, flags, out_token);
   if (st != SEXOS_SWAPCHAIN_OK)
      return st;

   if (wsi_sc->sc.present_mode == SEXOS_PRESENT_MODE_MAILBOX ||
       wsi_sc->sc.present_mode == SEXOS_PRESENT_MODE_FIFO) {
      struct sexos_present_token commit_tok;
      if (sexos_nvk_swapchain_commit_next(&wsi_sc->sc, &commit_tok) && out_token)
         *out_token = commit_tok;
   }

   if (wsi_sc->ask_display && wsi_sc->last_reply != SEXOS_NVK_WSI_PRESENT_COMPOSED)
      wsi_sc->ask_in = SEXOS_NVK_WSI_ASK_AGAIN;

   if (out_of_date)
      return SEXOS_SWAPCHAIN_ERR_OUT_OF_DATE;

   const uint32_t *src = pixels_override
      ? pixels_override
      : (const uint32_t *)wsi_sc->image_ptrs[image_index];
   uint32_t pitch = stride_bytes ? stride_bytes : wsi_sc->stride_bytes[image_index];
   uint32_t w = wsi_sc->sc.width;
   uint32_t h = wsi_sc->sc.height;

   const struct sexos_nvk_surface *surface = wsi_sc->surface;
   /* Display draws this image straight from GPU memory: show the window at the
    * image's size without copying (the program's own window only). */
   if (wsi_sc->gpu_object[image_index] && wsi_sc->last_reply == SEXOS_NVK_WSI_PRESENT_COMPOSED &&
       g_ops.show_only && surface && !surface->has_target && w > 0u && h > 0u) {
      if (!g_ops.show_only(w, h))
         return SEXOS_SWAPCHAIN_ERR_TRANSPORT;
      return SEXOS_SWAPCHAIN_OK;
   }
   if (src && surface && surface->has_target && w > 0u && h > 0u) {
      g_may_skip = wsi_sc->sc.present_mode != SEXOS_PRESENT_MODE_FIFO;
      if (!surface->target.present(surface->target.user, src, w, h, pitch ? pitch : w * 4u))
         return SEXOS_SWAPCHAIN_ERR_TRANSPORT;
   } else if (src && g_ops.present_bgra && w > 0u && h > 0u) {
      uint32_t tight_pitch = w * 4u;
      if (pitch == 0u || pitch == tight_pitch) {
         if (!g_ops.present_bgra(src, w, h))
            return SEXOS_SWAPCHAIN_ERR_TRANSPORT;
      } else {
         uint32_t *packed = (uint32_t *)malloc((size_t)tight_pitch * (size_t)h);
         if (!packed)
            return SEXOS_SWAPCHAIN_ERR_BUFFER_TOO_SMALL;
         const uint8_t *row = (const uint8_t *)src;
         for (uint32_t y = 0; y < h; y++)
            memcpy(&packed[(size_t)y * (size_t)w], &row[(size_t)y * (size_t)pitch], tight_pitch);
         bool ok = g_ops.present_bgra(packed, w, h);
         free(packed);
         if (!ok)
            return SEXOS_SWAPCHAIN_ERR_TRANSPORT;
      }
   }

   return SEXOS_SWAPCHAIN_OK;
}

bool
sexos_nvk_wsi_set_image_object(struct sexos_nvk_wsi_swapchain *wsi_sc,
                               uint32_t image_index,
                               uint64_t object,
                               uint64_t offset)
{
   if (!wsi_sc || (wsi_sc->surface && wsi_sc->surface->has_target) ||
       image_index >= wsi_sc->sc.image_count || object == 0u || object > UINT32_MAX ||
       (offset % SEXOS_SWAPCHAIN_PAGE_BYTES) != 0u ||
       offset / SEXOS_SWAPCHAIN_PAGE_BYTES > UINT32_MAX)
      return false;
   uint32_t height = wsi_sc->sc.height;
   uint32_t stride = wsi_sc->stride_bytes[image_index];
   if (stride == 0u || (stride % SEXOS_SWAPCHAIN_STRIDE_ALIGN) != 0u)
      return false;
   struct sexos_swapchain_image_desc desc = {
      .surface_id = wsi_sc->surface ? wsi_sc->surface->surface_id : 0u,
      .image_index = (uint8_t)image_index,
      .backing = SEXOS_IMAGE_BACKING_NVK_OBJECT,
      .format = wsi_sc->sc.format,
      .width = (uint16_t)wsi_sc->sc.width,
      .height = (uint16_t)height,
      .stride_bytes = stride,
      .backing_handle = (object << 32) | (offset / SEXOS_SWAPCHAIN_PAGE_BYTES),
      .byte_len = ((uint64_t)stride * height + SEXOS_SWAPCHAIN_PAGE_BYTES - 1u) &
                  ~(SEXOS_SWAPCHAIN_PAGE_BYTES - 1u),
   };
   if (sexos_nvk_swapchain_register_image(&wsi_sc->sc, &desc) != SEXOS_SWAPCHAIN_OK ||
       wsi_sc->last_reply != 0u)
      return false;
   wsi_sc->gpu_object[image_index] = true;
   return true;
}

void
sexos_nvk_wsi_destroy_swapchain(struct sexos_nvk_wsi_swapchain *wsi_sc)
{
   if (!wsi_sc)
      return;
   sexos_nvk_wsi_drop_pending(wsi_sc);
   memset(wsi_sc, 0, sizeof(*wsi_sc));
}
