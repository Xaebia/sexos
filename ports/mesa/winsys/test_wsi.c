/* SPDX-License-Identifier: MIT */
#include "sexos_nvk_wsi.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static uint32_t g_opened = 0;
static uint32_t g_closed = 0;
static uint32_t g_presented = 0;
static uint32_t g_last_w = 0;
static uint32_t g_last_h = 0;
static uint32_t g_last_pixel = 0;
static uint64_t g_last_display_op = 0;

static bool
mock_open_window(const char *title, uint32_t *out_w, uint32_t *out_h)
{
   (void)title;
   g_opened++;
   *out_w = 64u;
   *out_h = 32u;
   return true;
}

static bool
mock_present_bgra(const uint32_t *bgra, uint32_t w, uint32_t h)
{
   g_presented++;
   g_last_w = w;
   g_last_h = h;
   g_last_pixel = bgra[(size_t)w * 2u + 3u];
   return true;
}

static void
mock_close_window(void)
{
   g_closed++;
}

static bool
mock_display_call(void *user, uint64_t opcode, const uint64_t words[3], uint64_t *out_reply)
{
   (void)user;
   (void)words;
   g_last_display_op = opcode;
   if (out_reply)
      *out_reply = 0u;
   return true;
}

int
main(void)
{
   struct sexos_nvk_wsi_ops ops = {
      .open_window = mock_open_window,
      .present_bgra = mock_present_bgra,
      .close_window = mock_close_window,
      .display_call = mock_display_call,
      .user = NULL,
   };
   sexos_nvk_wsi_set_ops(&ops);

   struct sexos_nvk_surface surface;
   enum sexos_swapchain_status st = sexos_nvk_wsi_open_surface(7u, 0xABCDu, &surface);
   assert(st == SEXOS_SWAPCHAIN_OK);
   assert(g_opened == 1u);
   assert(surface.surface_id == 7u);
   assert(surface.caps.min_image_count == 2u);
   assert(surface.caps.max_image_count == 8u);

   uint32_t fb0[64 * 32];
   uint32_t fb1[64 * 32];
   memset(fb0, 0, sizeof(fb0));
   memset(fb1, 0, sizeof(fb1));
   fb0[64 * 2 + 3] = 0xFF112233u;
   fb1[64 * 2 + 3] = 0xFF445566u;

   uint64_t handles[2] = { 0x1001u, 0x1002u };
   void *ptrs[2] = { fb0, fb1 };
   uint32_t strides[2] = { 64u * 4u, 64u * 4u };

   struct sexos_nvk_wsi_swapchain wsi_sc;
   st = sexos_nvk_wsi_create_swapchain(&surface,
                                       SEXOS_PRESENT_MODE_MAILBOX,
                                       SEXOS_SWAPCHAIN_FORMAT_ARGB8888,
                                       64u, 32u, 2u,
                                       handles, ptrs, strides,
                                       &wsi_sc);
   assert(st == SEXOS_SWAPCHAIN_OK);
   assert(g_last_display_op == SEXOS_SWAPCHAIN_OP_REGISTER_IMAGE);

   /* Verify two-step vkGetSwapchainImagesKHR contract fills image handles. */
   uint32_t count = 0u;
   assert(sexos_nvk_wsi_get_swapchain_images(&wsi_sc, &count, NULL) == SEXOS_SWAPCHAIN_OK);
   assert(count == 2u);
   uint64_t got_handles[2] = { 0 };
   assert(sexos_nvk_wsi_get_swapchain_images(&wsi_sc, &count, got_handles) == SEXOS_SWAPCHAIN_OK);
   assert(got_handles[0] == 0x1001u && got_handles[1] == 0x1002u);

   uint32_t idx = 99u;
   assert(sexos_nvk_wsi_acquire(&wsi_sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(idx == 0u);

   struct sexos_present_token tok;
   assert(sexos_nvk_wsi_present(&wsi_sc, idx, SEXOS_PRESENT_FLAG_DIRECT_SCANOUT, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_OK);
   assert(g_presented == 1u);
   assert(g_last_w == 64u && g_last_h == 32u);
   assert(g_last_pixel == 0xFF112233u);
   assert(g_last_display_op == SEXOS_SWAPCHAIN_OP_PRESENT);
   assert(tok.image_index == 0u);

   assert(sexos_nvk_wsi_acquire(&wsi_sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(idx == 1u);
   assert(sexos_nvk_wsi_present(&wsi_sc, idx, 0u, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_OK);
   assert(g_presented == 2u);
   assert(g_last_pixel == 0xFF445566u);

   sexos_nvk_wsi_destroy_swapchain(&wsi_sc);
   sexos_nvk_wsi_close_surface(&surface);
   assert(g_closed == 1u);
   printf("test_wsi PASS: surface/swapchain images + acquire/present + display ops\n");
   return 0;
}
