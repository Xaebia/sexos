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

/* Display's answer to presents, and the backing of the last registration. */
static uint64_t g_present_reply = 0u;
static uint64_t g_registered_handle = 0u;
static unsigned g_shown_only = 0u;
static unsigned g_display_calls = 0u, g_presents_told = 0u;
static bool g_window_ready = true;

static bool
mock_window_ready(void)
{
   return g_window_ready;
}

static bool
mock_display_call(void *user, uint64_t opcode, const uint64_t words[3], uint64_t *out_reply)
{
   (void)user;
   g_last_display_op = opcode;
   g_display_calls++;
   g_presents_told += opcode == SEXOS_SWAPCHAIN_OP_PRESENT;
   if (opcode == SEXOS_SWAPCHAIN_OP_REGISTER_IMAGE && ((words[2] >> 44) & 0xFu) == SEXOS_IMAGE_BACKING_NVK_OBJECT)
      g_registered_handle = words[1];
   if (out_reply)
      *out_reply = opcode == SEXOS_SWAPCHAIN_OP_PRESENT ? g_present_reply : 0u;
   return true;
}

static bool
mock_show_only(uint32_t w, uint32_t h)
{
   g_shown_only++;
   g_last_w = w;
   g_last_h = h;
   return true;
}

/* An image named by its NVK object is drawn by Display straight from GPU
 * memory when Display answers COMPOSED: the window is shown without a copy.
 * Any other answer keeps the copy path. */
static void
test_gpu_object_present(void)
{
   struct sexos_nvk_surface surface;
   assert(sexos_nvk_wsi_open_surface(9u, 0u, &surface) == SEXOS_SWAPCHAIN_OK);
   static uint32_t fb[2][64 * 32];
   uint64_t handles[2] = { 0x3001u, 0x3002u };
   void *ptrs[2] = { fb[0], fb[1] };
   uint32_t strides[2] = { 64u * 4u, 64u * 4u };
   struct sexos_nvk_wsi_swapchain sc;
   assert(sexos_nvk_wsi_create_swapchain(&surface, SEXOS_PRESENT_MODE_FIFO,
                                         SEXOS_SWAPCHAIN_FORMAT_XRGB8888, 64u, 32u, 2u,
                                         handles, ptrs, strides, &sc) == SEXOS_SWAPCHAIN_OK);
   assert(!sexos_nvk_wsi_set_image_object(&sc, 0u, 0u, 0u));
   assert(!sexos_nvk_wsi_set_image_object(&sc, 0u, 0x51u, 100u));
   assert(sexos_nvk_wsi_set_image_object(&sc, 0u, 0x51u, 2u * 4096u));
   assert(g_registered_handle == ((UINT64_C(0x51) << 32) | 2u));
   assert(sexos_nvk_wsi_set_image_object(&sc, 1u, 0x52u, 0u));

   uint32_t idx = 0u;
   struct sexos_present_token tok;
   unsigned copies = g_presented, shown = g_shown_only;
   g_present_reply = SEXOS_NVK_WSI_PRESENT_COMPOSED;
   assert(sexos_nvk_wsi_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(sexos_nvk_wsi_present(&sc, idx, 0u, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_OK);
   assert(g_shown_only == shown + 1u && g_presented == copies);
   assert(g_last_w == 64u && g_last_h == 32u);

   g_present_reply = 0u;
   assert(sexos_nvk_wsi_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(sexos_nvk_wsi_present(&sc, idx, 0u, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_OK);
   assert(g_shown_only == shown + 1u && g_presented == copies + 1u);

   /* Display declined: the next frames are copied without asking it. */
   unsigned told = g_presents_told;
   g_present_reply = SEXOS_NVK_WSI_PRESENT_COMPOSED;
   for (unsigned i = 0; i < SEXOS_NVK_WSI_ASK_AGAIN; i++) {
      assert(sexos_nvk_wsi_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
      assert(sexos_nvk_wsi_present(&sc, idx, 0u, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_OK);
   }
   assert(g_presents_told == told && g_shown_only == shown + 1u);
   assert(g_presented == copies + 1u + SEXOS_NVK_WSI_ASK_AGAIN);
   /* While Display still has the last picture it hears nothing. */
   g_window_ready = false;
   assert(sexos_nvk_wsi_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(sexos_nvk_wsi_present(&sc, idx, 0u, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_OK);
   assert(g_presents_told == told && g_shown_only == shown + 1u);
   g_window_ready = true;
   assert(sexos_nvk_wsi_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(sexos_nvk_wsi_present(&sc, idx, 0u, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_OK);
   assert(g_presents_told == told + 1u && g_shown_only == shown + 2u);

   sexos_nvk_wsi_destroy_swapchain(&sc);
   sexos_nvk_wsi_close_surface(&surface);
}

/* Presents sent without waiting, and the answers that came back since. */
static unsigned g_sent = 0u, g_answers = 0u;
static uint64_t g_answer = 0u;
static bool
mock_display_send(uint64_t opcode, const uint64_t words[3])
{
   (void)words;
   g_sent += opcode == SEXOS_SWAPCHAIN_OP_PRESENT;
   return true;
}
static uint32_t
mock_display_answers(uint64_t *last)
{
   uint32_t n = g_answers;
   if (n && last)
      *last = g_answer;
   g_answers = 0u;
   return n;
}

/* Once Display composed a present, the next ones go out without waiting for
 * its answer, which is read at the following present. A declining answer, or
 * none for SEXOS_NVK_WSI_UNANSWERED_MAX presents, goes back to asking. */
static void
test_async_present(const struct sexos_nvk_wsi_ops *base)
{
   struct sexos_nvk_wsi_ops ops = *base;
   ops.display_send = mock_display_send;
   ops.display_answers = mock_display_answers;
   sexos_nvk_wsi_set_ops(&ops);

   struct sexos_nvk_surface surface;
   assert(sexos_nvk_wsi_open_surface(11u, 0u, &surface) == SEXOS_SWAPCHAIN_OK);
   static uint32_t fb[2][64 * 32];
   uint64_t handles[2] = { 0x4001u, 0x4002u };
   void *ptrs[2] = { fb[0], fb[1] };
   uint32_t strides[2] = { 64u * 4u, 64u * 4u };
   struct sexos_nvk_wsi_swapchain sc;
   assert(sexos_nvk_wsi_create_swapchain(&surface, SEXOS_PRESENT_MODE_FIFO,
                                         SEXOS_SWAPCHAIN_FORMAT_XRGB8888, 64u, 32u, 2u,
                                         handles, ptrs, strides, &sc) == SEXOS_SWAPCHAIN_OK);
   assert(sexos_nvk_wsi_set_image_object(&sc, 0u, 0x61u, 0u));
   assert(sexos_nvk_wsi_set_image_object(&sc, 1u, 0x62u, 0u));

   uint32_t idx = 0u;
   struct sexos_present_token tok;
   g_window_ready = true;
   g_present_reply = SEXOS_NVK_WSI_PRESENT_COMPOSED;
   unsigned told = g_presents_told, shown = g_shown_only, copies = g_presented;
   /* First present: asked and waited for. */
   assert(sexos_nvk_wsi_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(sexos_nvk_wsi_present(&sc, idx, 0u, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_OK);
   assert(g_presents_told == told + 1u && g_shown_only == shown + 1u && g_sent == 0u);
   /* Then sent without waiting, shown without a copy. */
   for (unsigned i = 0; i < 3u; i++) {
      g_answers = 1u; g_answer = SEXOS_NVK_WSI_PRESENT_COMPOSED;
      assert(sexos_nvk_wsi_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
      assert(sexos_nvk_wsi_present(&sc, idx, 0u, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_OK);
   }
   assert(g_presents_told == told + 1u && g_sent == 3u);
   assert(g_shown_only == shown + 4u && g_presented == copies);

   /* Display turned images off: this frame is asked again, and copied. */
   g_answers = 1u; g_answer = 0u;
   g_present_reply = 0u;
   assert(sexos_nvk_wsi_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(sexos_nvk_wsi_present(&sc, idx, 0u, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_OK);
   assert(g_presents_told == told + 2u && g_sent == 3u && g_presented == copies + 1u);

   /* Composed again, then no answers at all: back to asking after the limit. */
   g_present_reply = SEXOS_NVK_WSI_PRESENT_COMPOSED;
   for (unsigned i = 0; i < SEXOS_NVK_WSI_ASK_AGAIN; i++) {
      assert(sexos_nvk_wsi_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
      assert(sexos_nvk_wsi_present(&sc, idx, 0u, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_OK);
   }
   told = g_presents_told;
   unsigned sent = g_sent;
   assert(sexos_nvk_wsi_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(sexos_nvk_wsi_present(&sc, idx, 0u, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_OK);
   assert(g_presents_told == told + 1u && g_sent == sent);
   for (unsigned i = 0; i <= SEXOS_NVK_WSI_UNANSWERED_MAX; i++) {
      assert(sexos_nvk_wsi_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
      assert(sexos_nvk_wsi_present(&sc, idx, 0u, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_OK);
   }
   assert(g_sent == sent + SEXOS_NVK_WSI_UNANSWERED_MAX + 1u && g_presents_told == told + 1u);
   assert(sexos_nvk_wsi_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(sexos_nvk_wsi_present(&sc, idx, 0u, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_OK);
   assert(g_presents_told == told + 2u);

   g_present_reply = 0u;
   sexos_nvk_wsi_destroy_swapchain(&sc);
   sexos_nvk_wsi_close_surface(&surface);
   sexos_nvk_wsi_set_ops(base);
}

static unsigned g_target_presents;
static uint32_t g_target_pixel, g_target_stride;
static bool
mock_target_present(void *user, const uint32_t *bgra, uint32_t w, uint32_t h, uint32_t stride_bytes)
{
   (void)h;
   g_target_presents += *(unsigned *)user;
   g_target_stride = stride_bytes;
   /* Row 2, column 3, with rows `stride_bytes` apart. */
   g_target_pixel = *(const uint32_t *)((const uint8_t *)bgra + 2u * stride_bytes + 3u * 4u);
   return w == 64u;
}

/* A surface bound to the program's own window opens no window, takes its
 * size from the target and hands frames over with their real row stride. */
static void
test_bound_surface(void)
{
   unsigned one = 1u;
   struct sexos_nvk_wsi_target target = {
      .width = 64u, .height = 32u, .present = mock_target_present, .user = &one,
   };
   assert(!sexos_nvk_wsi_bind_surface(0u, &target));
   struct sexos_nvk_wsi_target bad = target;
   bad.present = NULL;
   assert(!sexos_nvk_wsi_bind_surface(42u, &bad));
   assert(sexos_nvk_wsi_bind_surface(42u, &target));

   unsigned opened_before = g_opened, presented_before = g_presented, closed_before = g_closed;
   struct sexos_nvk_surface surface;
   assert(sexos_nvk_wsi_open_surface(42u, 0u, &surface) == SEXOS_SWAPCHAIN_OK);
   assert(g_opened == opened_before && surface.has_target && !surface.owns_window);
   assert(surface.width == 64u && surface.height == 32u);

   const unsigned calls_before = g_display_calls;
   /* 80 pixels per row in memory, 64 shown. */
   static uint32_t fb[2][80 * 32];
   fb[0][80 * 2 + 3] = 0xFFAA5500u;
   uint64_t handles[2] = { 0x2001u, 0x2002u };
   void *ptrs[2] = { fb[0], fb[1] };
   uint32_t strides[2] = { 80u * 4u, 80u * 4u };
   struct sexos_nvk_wsi_swapchain sc;
   assert(sexos_nvk_wsi_create_swapchain(&surface, SEXOS_PRESENT_MODE_FIFO,
                                         SEXOS_SWAPCHAIN_FORMAT_XRGB8888, 64u, 32u, 2u,
                                         handles, ptrs, strides, &sc) == SEXOS_SWAPCHAIN_OK);
   assert(!sexos_nvk_wsi_set_image_object(&sc, 0u, 0x51u, 0u));
   uint32_t idx = 9u;
   struct sexos_present_token tok;
   assert(sexos_nvk_wsi_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(sexos_nvk_wsi_present(&sc, idx, 0u, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_OK);
   assert(g_target_presents == 1u && g_presented == presented_before);
   assert(g_display_calls == calls_before);
   assert(g_target_stride == 80u * 4u && g_target_pixel == 0xFFAA5500u);

   /* Resize the bound window after the surface and swapchain were created. */
   struct sexos_nvk_wsi_target resized = {
      .width = 96u, .height = 48u, .present = mock_target_present, .user = &one,
   };
   assert(sexos_nvk_wsi_bind_surface(42u, &resized));
   assert(sexos_nvk_wsi_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_ERR_OUT_OF_DATE);
   assert(surface.width == 96u && surface.height == 48u);

   /* A resize observed during present returns OUT_OF_DATE without presenting stale pixels. */
   assert(sexos_nvk_wsi_bind_surface(42u, &target));
   assert(sexos_nvk_wsi_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(sexos_nvk_wsi_bind_surface(42u, &resized));
   assert(sexos_nvk_wsi_present(&sc, idx, 0u, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_ERR_OUT_OF_DATE);
   assert(g_target_presents == 1u);

   sexos_nvk_wsi_destroy_swapchain(&sc);
   sexos_nvk_wsi_close_surface(&surface);
   assert(g_closed == closed_before);

   /* Unbound again, the id gets the default window. */
   assert(sexos_nvk_wsi_bind_surface(42u, NULL));
   assert(sexos_nvk_wsi_open_surface(42u, 0u, &surface) == SEXOS_SWAPCHAIN_OK);
   assert(g_opened == opened_before + 1u && !surface.has_target);
   sexos_nvk_wsi_close_surface(&surface);

   /* The table is finite and says so. */
   for (uint32_t i = 0; i < SEXOS_NVK_WSI_MAX_TARGETS; i++)
      assert(sexos_nvk_wsi_bind_surface(100u + i, &target));
   assert(!sexos_nvk_wsi_bind_surface(999u, &target));
   for (uint32_t i = 0; i < SEXOS_NVK_WSI_MAX_TARGETS; i++)
      assert(sexos_nvk_wsi_bind_surface(100u + i, NULL));
}

static bool g_drawn[4];
static unsigned g_waits = 0u;

static bool
mock_image_done(void *user, uint32_t image, bool wait)
{
   assert(user == g_drawn);
   if (wait && !g_drawn[image]) {
      g_waits++;
      g_drawn[image] = true;
   }
   return g_drawn[image];
}

/* A frame on an image the GPU has not finished; returns the image. */
static uint32_t
draw_and_present(struct sexos_nvk_wsi_swapchain *sc)
{
   uint32_t idx = 9u;
   assert(sexos_nvk_wsi_acquire(sc, &idx) == SEXOS_SWAPCHAIN_OK);
   for (unsigned i = 0; i < sc->pending_count; i++)
      assert(sc->pending[i] != idx); /* never one that is still to be shown */
   g_drawn[idx] = false;
   assert(sexos_nvk_wsi_present_drawn(sc, idx, 0u) == SEXOS_SWAPCHAIN_OK);
   return idx;
}

static void
test_deferred_present(uint8_t images, enum sexos_present_mode mode)
{
   unsigned one = 1u;
   const struct sexos_nvk_wsi_target target = {
      .width = 64u, .height = 32u, .present = mock_target_present, .user = &one,
   };
   assert(sexos_nvk_wsi_bind_surface(43u, &target));
   struct sexos_nvk_surface surface;
   assert(sexos_nvk_wsi_open_surface(43u, 0u, &surface) == SEXOS_SWAPCHAIN_OK);
   static uint32_t fb[4][64 * 32];
   uint64_t handles[4] = { 1u, 2u, 3u, 4u };
   void *ptrs[4];
   for (unsigned i = 0; i < 4; i++) {
      ptrs[i] = fb[i];
      fb[i][64 * 2 + 3] = 0xFF000000u + i;
   }
   uint32_t strides[4] = { 256u, 256u, 256u, 256u };
   struct sexos_nvk_wsi_swapchain sc;
   assert(sexos_nvk_wsi_create_swapchain(&surface, mode,
                                         SEXOS_SWAPCHAIN_FORMAT_XRGB8888, 64u, 32u, images,
                                         handles, ptrs, strides, &sc) == SEXOS_SWAPCHAIN_OK);
   sc.image_done = mock_image_done;
   sc.image_done_user = g_drawn;
   g_waits = 0u;

   /* Not asked for: every present waits for its own image and shows it. */
   unsigned shown = g_target_presents;
   uint32_t first = draw_and_present(&sc);
   assert(g_waits == 1u && g_target_presents == shown + 1u);
   assert(g_target_pixel == 0xFF000000u + first && !sexos_nvk_wsi_show_pending());
   assert(sexos_nvk_wsi_may_skip() == (mode != SEXOS_PRESENT_MODE_FIFO));

   sexos_nvk_wsi_defer_presents(true);
   shown = g_target_presents;
   g_waits = 0u;
   first = draw_and_present(&sc);
   assert(g_waits == 0u && g_target_presents == shown && sexos_nvk_wsi_show_pending());
   /* The next one waits for the one before, and shows that one. */
   uint32_t second = draw_and_present(&sc);
   assert(second != first && g_waits == 1u && g_target_presents == shown + 1u);
   assert(g_target_pixel == 0xFF000000u + first);
   /* Nothing more is presented: the last image still comes, once it is drawn. */
   assert(sexos_nvk_wsi_show_pending() && g_target_presents == shown + 1u);
   g_drawn[second] = true;
   assert(!sexos_nvk_wsi_show_pending() && g_target_presents == shown + 2u);
   assert(g_target_pixel == 0xFF000000u + second && g_waits == 1u);
   for (unsigned i = 0; i < 50; i++)
      draw_and_present(&sc);
   assert(g_target_presents == shown + 2u + 49u);
   /* Gone with an image pending: waited for, not shown, not looked at again. */
   sexos_nvk_wsi_destroy_swapchain(&sc);
   assert(!sexos_nvk_wsi_show_pending() && g_target_presents == shown + 2u + 49u);
   sexos_nvk_wsi_defer_presents(false);
   sexos_nvk_wsi_close_surface(&surface);
   assert(sexos_nvk_wsi_bind_surface(43u, NULL));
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
      .show_only = mock_show_only,
      .window_ready = mock_window_ready,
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
   /* No GPU object is known for it, so Display could not draw it and isn't asked. */
   assert(g_presents_told == 0u);
   assert(tok.image_index == 0u);

   assert(sexos_nvk_wsi_acquire(&wsi_sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(idx == 1u);
   assert(sexos_nvk_wsi_present(&wsi_sc, idx, 0u, NULL, 0u, &tok) == SEXOS_SWAPCHAIN_OK);
   assert(g_presented == 2u);
   assert(g_last_pixel == 0xFF445566u);

   sexos_nvk_wsi_destroy_swapchain(&wsi_sc);
   sexos_nvk_wsi_close_surface(&surface);
   assert(g_closed == 1u);
   test_bound_surface();
   test_deferred_present(2u, SEXOS_PRESENT_MODE_MAILBOX);
   test_deferred_present(3u, SEXOS_PRESENT_MODE_IMMEDIATE);
   test_deferred_present(3u, SEXOS_PRESENT_MODE_FIFO);
   printf("test_wsi PASS: surface/swapchain images + acquire/present + display ops\n");
   test_gpu_object_present();
   test_async_present(&ops);
   return 0;
}
