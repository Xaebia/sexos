/* SPDX-License-Identifier: MIT */
/* Host unit test for VK_SEXOS_surface / sexos_nvk_wsi swapchain presentation. */
#include "sexos_nvk_wsi.h"
#include "sexos_nvk_platform.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Host stubs for SexOS-only sexos_nvk_platform_* symbols when linked directly. */
enum sexos_nvk_platform_result
sexos_nvk_display_call(uint64_t opcode, uint64_t a0, uint64_t a1, uint64_t a2,
                       uint64_t timeout_ms, uint64_t *reply)
{
   (void)opcode; (void)a0; (void)a1; (void)a2; (void)timeout_ms; (void)reply;
   return SEXOS_NVK_PLATFORM_NO_ROUTE;
}
bool sexos_nvk_window_open(const char *title, uint32_t *out_w, uint32_t *out_h)
{
   (void)title; (void)out_w; (void)out_h;
   return false;
}
bool sexos_nvk_window_present_bgra(const uint32_t *bgra, uint32_t w, uint32_t h)
{
   (void)bgra; (void)w; (void)h;
   return false;
}
void sexos_nvk_window_close(void) {}
bool sexos_nvk_window_surface_info(uint32_t *out_surface_id, uint32_t *out_w, uint32_t *out_h,
                                   uint32_t **out_pixels, uint64_t *out_bytes)
{
   (void)out_surface_id; (void)out_w; (void)out_h; (void)out_pixels; (void)out_bytes;
   return false;
}
bool sexos_nvk_window_poll(void) { return false; }

struct mock_wsi_server {
   uint32_t surface_id;
   uint32_t width;
   uint32_t height;
   uint8_t *backing;
   uint64_t backing_bytes;
   uint32_t register_calls;
   uint32_t present_calls;
   uint64_t retired_timeline;
   uint64_t last_presented_release;
   bool open;
};

static bool
mock_display_call(void *user, uint64_t opcode, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t *reply)
{
   struct mock_wsi_server *srv = (struct mock_wsi_server *)user;
   (void)a1; (void)a2;
   if (opcode == SEXOS_SWAPCHAIN_OP_QUERY_CAPS) {
      assert((uint32_t)a0 == srv->surface_id);
      uint16_t cap_flags = SEXOS_SURFACE_CAP_DIRECT_SCANOUT | SEXOS_SURFACE_CAP_VRAM_SCANOUT;
      *reply = ((uint64_t)120u << SEXOS_SURFACE_CAPS_SHIFT_MAX_REFRESH_HZ) |
               ((uint64_t)2u << SEXOS_SURFACE_CAPS_SHIFT_MIN_IMAGE_COUNT) |
               ((uint64_t)4u << SEXOS_SURFACE_CAPS_SHIFT_MAX_IMAGE_COUNT) |
               ((uint64_t)SEXOS_SWAPCHAIN_FORMAT_ALL_MASK << SEXOS_SURFACE_CAPS_SHIFT_FORMATS_MASK) |
               ((uint64_t)SEXOS_PRESENT_MODE_ALL_MASK << SEXOS_SURFACE_CAPS_SHIFT_PRESENT_MODES_MASK) |
               ((uint64_t)cap_flags << SEXOS_SURFACE_CAPS_SHIFT_CAP_FLAGS);
      return true;
   }
   if (opcode == SEXOS_SWAPCHAIN_OP_REGISTER_IMAGE) {
      srv->register_calls++;
      *reply = 0u;
      return true;
   }
   if (opcode == SEXOS_SWAPCHAIN_OP_PRESENT) {
      uint64_t words[3] = { a0, a1, a2 };
      struct sexos_present_token tok;
      assert(sexos_present_token_decode(words, &tok) == SEXOS_SWAPCHAIN_OK);
      srv->present_calls++;
      srv->last_presented_release = tok.release_timeline_point;
      /* Simulate compositor consuming frame on flip publication. */
      srv->retired_timeline = tok.release_timeline_point;
      *reply = 0u;
      return true;
   }
   if (opcode == SEXOS_SWAPCHAIN_OP_QUERY_TIMELINE) {
      assert((uint32_t)a0 == srv->surface_id);
      *reply = srv->retired_timeline;
      return true;
   }
   return false;
}

static bool
mock_open_window(void *user, const char *title, uint32_t *out_surface_id,
                 uint32_t *out_w, uint32_t *out_h, uint32_t **out_pixels, uint64_t *out_bytes)
{
   struct mock_wsi_server *srv = (struct mock_wsi_server *)user;
   (void)title;
   srv->open = true;
   *out_surface_id = srv->surface_id;
   *out_w = srv->width;
   *out_h = srv->height;
   *out_pixels = (uint32_t *)srv->backing;
   *out_bytes = srv->backing_bytes;
   return true;
}

static bool mock_poll_window(void *user)
{
   return ((struct mock_wsi_server *)user)->open;
}

static void mock_close_window(void *user)
{
   ((struct mock_wsi_server *)user)->open = false;
}

int main(void)
{
   uint8_t *arena = calloc(1u, 1024u * 1024u);
   assert(arena != NULL);

   struct mock_wsi_server srv = {
      .surface_id = 77u,
      .width = 320u,
      .height = 240u,
      .backing = arena,
      .backing_bytes = 1024u * 1024u,
   };
   struct sexos_nvk_wsi_ops ops = {
      .display_call = mock_display_call,
      .open_window = mock_open_window,
      .poll_window = mock_poll_window,
      .close_window = mock_close_window,
      .user = &srv,
   };

   struct sexos_wsi_surface surface;
   assert(sexos_nvk_wsi_open_surface("test", &ops, &surface) == SEXOS_SWAPCHAIN_OK);
   assert(surface.surface_id == 77u);
   assert(surface.caps.max_width == 320u);
   assert(surface.caps.max_height == 240u);
   assert(surface.caps.max_refresh_hz == 120u);
   assert(surface.caps.min_image_count == 2u);
   assert(surface.caps.max_image_count == 4u);
   assert(surface.caps.supported_formats_mask == SEXOS_SWAPCHAIN_FORMAT_ALL_MASK);
   assert(surface.caps.supported_present_modes_mask == SEXOS_PRESENT_MODE_ALL_MASK);
   assert(surface.caps.supports_direct_scanout);
   assert(surface.caps.supports_vram_scanout);

   struct sexos_wsi_swapchain wsi;
   assert(sexos_nvk_wsi_create_swapchain(
             &surface, SEXOS_PRESENT_MODE_MAILBOX, SEXOS_SWAPCHAIN_FORMAT_XRGB8888, 2u, &wsi)
          == SEXOS_SWAPCHAIN_OK);
   assert(srv.register_calls == 2u);
   assert(wsi.stride_bytes == 320u * 4u);

   for (unsigned f = 0; f < 10u; f++) {
      uint8_t idx = 0u;
      uint32_t *px = NULL;
      uint32_t stride = 0u;
      assert(sexos_nvk_wsi_acquire(&wsi, &idx, &px, &stride) == SEXOS_SWAPCHAIN_OK);
      assert(px != NULL && stride == wsi.stride_bytes);
      px[0] = 0x00112233u + f;
      struct sexos_present_token tok;
      assert(sexos_nvk_wsi_present(&wsi, idx, SEXOS_PRESENT_FLAG_DIRECT_SCANOUT, &tok)
             == SEXOS_SWAPCHAIN_OK);
      assert(tok.surface_id == 77u);
      assert(sexos_nvk_wsi_poll_events(&surface));
   }
   assert(srv.present_calls == 10u);
   assert(sexos_nvk_wsi_query_timeline(&wsi) == srv.last_presented_release);

   sexos_nvk_wsi_destroy_swapchain(&wsi);
   sexos_nvk_wsi_close_surface(&surface);
   assert(!srv.open);
   free(arena);
   puts("wsi ok");
   return 0;
}
