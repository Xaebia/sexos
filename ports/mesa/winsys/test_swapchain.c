/* SPDX-License-Identifier: MIT */
/* Host test: VK_SEXOS_surface wire codec + ring/mailbox swapchain state machine. */
#include "sexos_nvk_swapchain.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

struct mock_display {
   uint32_t reg_calls;
   uint32_t present_calls;
   uint64_t last_opcode;
   uint64_t last_words[3];
   uint64_t timeline_done;
   bool fail_send;
};

static bool
mock_send(void *user, uint64_t opcode, const uint64_t words[3])
{
   struct mock_display *d = user;
   if (d->fail_send)
      return false;
   d->last_opcode = opcode;
   memcpy(d->last_words, words, sizeof(d->last_words));
   if (opcode == SEXOS_SWAPCHAIN_OP_REGISTER_IMAGE)
      d->reg_calls++;
   else if (opcode == SEXOS_SWAPCHAIN_OP_PRESENT)
      d->present_calls++;
   return true;
}

static uint64_t
mock_timeline(void *user)
{
   struct mock_display *d = user;
   return d->timeline_done;
}

static struct sexos_surface_caps
sample_caps(void)
{
   return (struct sexos_surface_caps){
      .surface_id = 42u,
      .min_image_count = 2u,
      .max_image_count = 4u,
      .max_width = 3840u,
      .max_height = 2160u,
      .max_refresh_hz = 360u,
      .supported_formats_mask = SEXOS_SWAPCHAIN_FORMAT_ALL_MASK,
      .supported_present_modes_mask = SEXOS_PRESENT_MODE_ALL_MASK,
      .supports_direct_scanout = true,
      .supports_vram_scanout = true,
   };
}

static struct sexos_swapchain_image_desc
sample_image(uint8_t idx)
{
   const uint16_t w = 1920u, h = 1080u;
   const uint32_t stride = 1920u * 4u; /* 7680, 64B-aligned */
   const uint64_t len = ((uint64_t)stride * h + 4095u) & ~UINT64_C(4095);
   return (struct sexos_swapchain_image_desc){
      .surface_id = 42u,
      .image_index = idx,
      .backing = SEXOS_IMAGE_BACKING_VRAM_DIRECT,
      .format = SEXOS_SWAPCHAIN_FORMAT_XRGB8888,
      .width = w,
      .height = h,
      .stride_bytes = stride,
      .backing_handle = UINT64_C(0x100000000) + (uint64_t)idx * len,
      .byte_len = len,
   };
}

static void
test_wire_codecs(void)
{
   struct sexos_surface_caps caps = sample_caps();
   uint64_t words[3];
   assert(sexos_surface_caps_encode(&caps, words) == SEXOS_SWAPCHAIN_OK);

   struct sexos_surface_caps decoded_caps;
   assert(sexos_surface_caps_decode(words, &decoded_caps) == SEXOS_SWAPCHAIN_OK);
   assert(memcmp(&caps, &decoded_caps, sizeof(caps)) == 0);

   /* Reject bad version and non-zero reserved bits. */
   uint64_t bad[3] = { words[0], words[1], words[2] | 1u };
   assert(sexos_surface_caps_decode(bad, &decoded_caps) == SEXOS_SWAPCHAIN_ERR_RESERVED_BITS);
   bad[2] = UINT64_C(2) << 56;
   assert(sexos_surface_caps_decode(bad, &decoded_caps) == SEXOS_SWAPCHAIN_ERR_INVALID_VERSION);

   /* Image descriptor round-trip + validation. */
   struct sexos_swapchain_image_desc img = sample_image(1);
   assert(sexos_swapchain_image_validate_caps(&img, &caps) == SEXOS_SWAPCHAIN_OK);
   assert(sexos_swapchain_image_encode(&img, words) == SEXOS_SWAPCHAIN_OK);
   struct sexos_swapchain_image_desc decoded_img;
   assert(sexos_swapchain_image_decode(words, &decoded_img) == SEXOS_SWAPCHAIN_OK);
   assert(memcmp(&img, &decoded_img, sizeof(img)) == 0);

   /* Unaligned stride & out-of-range GPU VA rejected. */
   struct sexos_swapchain_image_desc bad_img = img;
   bad_img.stride_bytes += 4u;
   assert(sexos_swapchain_image_validate(&bad_img) == SEXOS_SWAPCHAIN_ERR_UNALIGNED_STRIDE);
   bad_img = img;
   bad_img.backing_handle = SEXOS_SWAPCHAIN_MAX_GPU_VA + 1u;
   assert(sexos_swapchain_image_validate(&bad_img) == SEXOS_SWAPCHAIN_ERR_GPU_VA_OUT_OF_BOUNDS);

   /* PresentToken round-trip + tearing/timeline guards. */
   struct sexos_present_token tok = {
      .surface_id = 42u,
      .image_index = 2u,
      .present_mode = SEXOS_PRESENT_MODE_MAILBOX,
      .flags = SEXOS_PRESENT_FLAG_DIRECT_SCANOUT,
      .acquire_timeline_point = 10u,
      .release_timeline_point = 11u,
   };
   assert(sexos_present_token_validate_caps(&tok, &caps) == SEXOS_SWAPCHAIN_OK);
   assert(sexos_present_token_encode(&tok, words) == SEXOS_SWAPCHAIN_OK);
   struct sexos_present_token decoded_tok;
   assert(sexos_present_token_decode(words, &decoded_tok) == SEXOS_SWAPCHAIN_OK);
   assert(memcmp(&tok, &decoded_tok, sizeof(tok)) == 0);

   /* Tearing forbidden in MAILBOX/FIFO; allowed in IMMEDIATE/VRR. */
   tok.flags |= SEXOS_PRESENT_FLAG_ALLOW_TEARING;
   assert(sexos_present_token_validate(&tok) == SEXOS_SWAPCHAIN_ERR_TEARING_NOT_ALLOWED);
   tok.present_mode = SEXOS_PRESENT_MODE_VRR;
   assert(sexos_present_token_validate(&tok) == SEXOS_SWAPCHAIN_OK);

   /* Timeline release must strictly follow acquire. */
   tok.release_timeline_point = tok.acquire_timeline_point;
   assert(sexos_present_token_validate(&tok) == SEXOS_SWAPCHAIN_ERR_INVALID_TIMELINE_ORDER);
}

static void
test_mailbox_360fps(void)
{
   struct sexos_surface_caps caps = sample_caps();
   struct mock_display disp = {0};
   struct sexos_nvk_swapchain_transport tr = { mock_send, mock_timeline, &disp };
   struct sexos_nvk_swapchain sc;

   assert(sexos_nvk_swapchain_init(&sc, &caps, SEXOS_PRESENT_MODE_MAILBOX,
                                   SEXOS_SWAPCHAIN_FORMAT_XRGB8888, 1920u, 1080u, 3u, &tr)
          == SEXOS_SWAPCHAIN_OK);
   for (uint8_t i = 0; i < 3u; i++) {
      struct sexos_swapchain_image_desc desc = sample_image(i);
      assert(sexos_nvk_swapchain_register_image(&sc, &desc) == SEXOS_SWAPCHAIN_OK);
   }
   assert(disp.reg_calls == 3u);

   /* Commit frame 0 to scanout so slot 0 is held by display. */
   uint8_t idx = 0;
   struct sexos_present_token tok;
   assert(sexos_nvk_swapchain_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK && idx == 0);
   assert(sexos_nvk_swapchain_present(&sc, idx, SEXOS_PRESENT_FLAG_DIRECT_SCANOUT, &tok)
          == SEXOS_SWAPCHAIN_OK);
   assert(sexos_nvk_swapchain_commit_next(&sc, &tok));
   assert(disp.present_calls == 1u && sc.scanout_slot == 0);

   /* Now render 100 frames without display vblanking: triple-buffered MAILBOX
    * alternates slots 1 & 2 forever with zero stalls, superseding the queued slot. */
   for (unsigned f = 0; f < 100u; f++) {
      assert(sexos_nvk_swapchain_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
      assert(idx == 1u || idx == 2u);
      assert(sexos_nvk_swapchain_present(&sc, idx, SEXOS_PRESENT_FLAG_DIRECT_SCANOUT, &tok)
             == SEXOS_SWAPCHAIN_OK);
   }
   assert(sc.presented_frames == 101u);
   assert(sc.dropped_frames == 99u);
   assert(disp.present_calls == 1u);

   /* Display vblank commits the freshest frame and releases slot 0. */
   assert(sexos_nvk_swapchain_commit_next(&sc, &tok));
   assert(disp.present_calls == 2u);
   assert(sc.slots[0].state == SEXOS_SLOT_FREE);

   /* Verify the wire words sent on OP_SWAPCHAIN_PRESENT decode cleanly. */
   assert(disp.last_opcode == SEXOS_SWAPCHAIN_OP_PRESENT);
   struct sexos_present_token wire_tok;
   assert(sexos_present_token_decode(disp.last_words, &wire_tok) == SEXOS_SWAPCHAIN_OK);
   assert(wire_tok.surface_id == 42u && wire_tok.image_index == tok.image_index);
   assert(wire_tok.acquire_timeline_point == tok.acquire_timeline_point);
   assert(wire_tok.release_timeline_point == tok.release_timeline_point);
}

static void
test_fifo_ordering(void)
{
   struct sexos_surface_caps caps = sample_caps();
   struct mock_display disp = {0};
   struct sexos_nvk_swapchain_transport tr = { mock_send, mock_timeline, &disp };
   struct sexos_nvk_swapchain sc;

   assert(sexos_nvk_swapchain_init(&sc, &caps, SEXOS_PRESENT_MODE_FIFO,
                                   SEXOS_SWAPCHAIN_FORMAT_XRGB8888, 1920u, 1080u, 3u, &tr)
          == SEXOS_SWAPCHAIN_OK);
   for (uint8_t i = 0; i < 3u; i++) {
      struct sexos_swapchain_image_desc desc = sample_image(i);
      assert(sexos_nvk_swapchain_register_image(&sc, &desc) == SEXOS_SWAPCHAIN_OK);
   }

   /* Queue all 3 images in order 0, 1, 2; 4th acquire must block/fail with OUT_OF_IMAGES. */
   uint8_t idx = 0;
   for (uint8_t i = 0; i < 3u; i++) {
      assert(sexos_nvk_swapchain_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK && idx == i);
      assert(sexos_nvk_swapchain_present(&sc, idx, SEXOS_PRESENT_FLAG_DIRECT_SCANOUT, NULL)
             == SEXOS_SWAPCHAIN_OK);
   }
   assert(sexos_nvk_swapchain_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_ERR_OUT_OF_IMAGES);

   /* Commits must preserve strict FIFO order: 0 -> 1 -> 2, zero drops. */
   struct sexos_present_token tok;
   for (uint8_t i = 0; i < 3u; i++) {
      assert(sexos_nvk_swapchain_commit_next(&sc, &tok));
      assert(tok.image_index == i);
   }
   assert(!sexos_nvk_swapchain_commit_next(&sc, &tok));
   assert(sc.dropped_frames == 0u && sc.committed_frames == 3u);

   /* Timeline retirement releases the last scanout slot (2). */
   disp.timeline_done = tok.release_timeline_point;
   assert(sexos_nvk_swapchain_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(sc.slots[2].state == SEXOS_SLOT_FREE || idx == 2u);
}

static void
test_immediate_tearing(void)
{
   struct sexos_surface_caps caps = sample_caps();
   struct mock_display disp = {0};
   struct sexos_nvk_swapchain_transport tr = { mock_send, mock_timeline, &disp };
   struct sexos_nvk_swapchain sc;

   assert(sexos_nvk_swapchain_init(&sc, &caps, SEXOS_PRESENT_MODE_IMMEDIATE,
                                   SEXOS_SWAPCHAIN_FORMAT_XRGB8888, 1920u, 1080u, 2u, &tr)
          == SEXOS_SWAPCHAIN_OK);
   for (uint8_t i = 0; i < 2u; i++) {
      struct sexos_swapchain_image_desc desc = sample_image(i);
      assert(sexos_nvk_swapchain_register_image(&sc, &desc) == SEXOS_SWAPCHAIN_OK);
   }

   /* Immediate mode commits synchronously on present() and retires prior scanout on tear flip. */
   uint8_t idx = 0;
   for (unsigned f = 0; f < 10u; f++) {
      assert(sexos_nvk_swapchain_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
      assert(sexos_nvk_swapchain_present(&sc, idx,
             SEXOS_PRESENT_FLAG_DIRECT_SCANOUT | SEXOS_PRESENT_FLAG_ALLOW_TEARING, NULL)
             == SEXOS_SWAPCHAIN_OK);
   }
   assert(disp.present_calls == 10u && sc.committed_frames == 10u);
}

static void
test_timeline_query_opcode_and_retirement(void)
{
   struct sexos_surface_caps caps = sample_caps();
   struct mock_display disp = {0};
   struct sexos_nvk_swapchain_transport tr = { mock_send, mock_timeline, &disp };
   struct sexos_nvk_swapchain sc;

   assert(SEXOS_SWAPCHAIN_OP_QUERY_TIMELINE == UINT64_C(0x53574334));
   assert(sexos_nvk_swapchain_init(&sc, &caps, SEXOS_PRESENT_MODE_FIFO,
                                   SEXOS_SWAPCHAIN_FORMAT_XRGB8888, 1920u, 1080u, 2u, &tr)
          == SEXOS_SWAPCHAIN_OK);
   for (uint8_t i = 0; i < 2u; i++) {
      struct sexos_swapchain_image_desc desc = sample_image(i);
      assert(sexos_nvk_swapchain_register_image(&sc, &desc) == SEXOS_SWAPCHAIN_OK);
   }
   uint8_t idx = 0;
   struct sexos_present_token tok;
   assert(sexos_nvk_swapchain_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(sexos_nvk_swapchain_present(&sc, idx, SEXOS_PRESENT_FLAG_DIRECT_SCANOUT, NULL)
          == SEXOS_SWAPCHAIN_OK);
   assert(sexos_nvk_swapchain_commit_next(&sc, &tok));
   disp.timeline_done = tok.release_timeline_point;
   assert(sexos_nvk_swapchain_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(sexos_nvk_swapchain_acquire(&sc, &idx) == SEXOS_SWAPCHAIN_OK);
   assert(sc.slots[0].state == SEXOS_SLOT_ACQUIRED);
}

int main(void)
{
   test_wire_codecs();
   test_mailbox_360fps();
   test_fifo_ordering();
   test_immediate_tearing();
   test_timeline_query_opcode_and_retirement();
   puts("swapchain ok");
   return 0;
}
