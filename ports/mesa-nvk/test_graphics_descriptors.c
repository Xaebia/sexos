// SPDX-License-Identifier: MIT
#include "sexos-graphics.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static uint32_t
f32_bits(float f)
{
   uint32_t u = 0;
   memcpy(&u, &f, sizeof(u));
   return u;
}

static void
test_gob_dimensions(void)
{
   assert(nvk_amp_choose_gob_height_log2(1u) == 0u);
   assert(nvk_amp_choose_gob_height_log2(8u) == 0u);
   assert(nvk_amp_choose_gob_height_log2(9u) == 1u);
   assert(nvk_amp_choose_gob_height_log2(16u) == 1u);
   assert(nvk_amp_choose_gob_height_log2(17u) == 2u);
   assert(nvk_amp_choose_gob_height_log2(32u) == 2u);
   assert(nvk_amp_choose_gob_height_log2(33u) == 3u);
   assert(nvk_amp_choose_gob_height_log2(64u) == 3u);
   assert(nvk_amp_choose_gob_height_log2(65u) == 4u);
   assert(nvk_amp_choose_gob_height_log2(1080u) == 4u);

   assert(nvk_amp_choose_gob_depth_log2(1u) == 0u);
   assert(nvk_amp_choose_gob_depth_log2(2u) == 1u);
   assert(nvk_amp_choose_gob_depth_log2(3u) == 2u);
   assert(nvk_amp_choose_gob_depth_log2(4u) == 2u);
   assert(nvk_amp_choose_gob_depth_log2(5u) == 3u);
   assert(nvk_amp_choose_gob_depth_log2(8u) == 3u);
   assert(nvk_amp_choose_gob_depth_log2(9u) == 4u);
   assert(nvk_amp_choose_gob_depth_log2(64u) == 4u);
}

static void
test_block_linear_2d_and_mips(void)
{
   struct nvk_amp_tiling_layout layout;

   /* Invalid inputs */
   assert(!nvk_amp_calc_tiling_layout(true, NVK_AMP_DIM_2D, 4u, 1920u, 1080u, 1u, 1u, 1u, NULL));
   assert(!nvk_amp_calc_tiling_layout(true, NVK_AMP_DIM_2D, 0u, 1920u, 1080u, 1u, 1u, 1u, &layout));
   assert(!nvk_amp_calc_tiling_layout(true, NVK_AMP_DIM_2D, 4u, 0u, 1080u, 1u, 1u, 1u, &layout));

   /* 1920x1080 RGBA8 block-linear render target */
   assert(nvk_amp_calc_tiling_layout(true, NVK_AMP_DIM_2D, 4u, 1920u, 1080u, 1u, 1u, 1u, &layout));
   assert(layout.block_linear);
   assert(layout.gob_height_log2 == 4u);
   assert(layout.gob_depth_log2 == 0u);
   assert(layout.pitch_bytes == 7680u); /* 1920 * 4 = 7680, already 64B aligned */
   assert(layout.levels[0].aligned_height == 1152u); /* ceil(1080 / 128) * 128 */
   assert(layout.levels[0].offset_bytes == 0u);
   assert(layout.levels[0].size_bytes == (uint64_t)7680u * 1152u);
   assert(layout.total_size_bytes % NVK_AMP_GDDR6_PAGE_ALIGN == 0u);
   assert(layout.total_size_bytes == (uint64_t)7680u * 1152u);

   /* 256x256 RGBA8 mipmapped 2D texture (9 mip levels: 256 -> 1) */
   assert(nvk_amp_calc_tiling_layout(true, NVK_AMP_DIM_2D, 4u, 256u, 256u, 1u, 9u, 1u, &layout));
   assert(layout.mip_levels == 9u);
   assert(layout.gob_height_log2 == 4u);

   const uint8_t expected_gh[9] = { 4, 4, 3, 2, 1, 0, 0, 0, 0 };
   uint64_t prev_end = 0;
   for (uint32_t m = 0; m < 9u; m++) {
      assert(layout.levels[m].gob_height_log2 == expected_gh[m]);
      assert(layout.levels[m].offset_bytes % NVK_AMP_GOB_SIZE_B == 0u);
      assert(layout.levels[m].offset_bytes >= prev_end);
      assert(layout.levels[m].pitch_bytes % NVK_AMP_GOB_WIDTH_B == 0u);
      assert(layout.levels[m].size_bytes >= NVK_AMP_GOB_SIZE_B);
      prev_end = layout.levels[m].offset_bytes + layout.levels[m].size_bytes;
   }
   assert(layout.total_size_bytes >= prev_end);
   assert(layout.total_size_bytes % NVK_AMP_GDDR6_PAGE_ALIGN == 0u);
}

static void
test_block_linear_3d_cube_and_pitch(void)
{
   struct nvk_amp_tiling_layout layout;

   /* 3D texture: 64x64x16 RGBA16F (8 BPP, 4 mips) */
   assert(nvk_amp_calc_tiling_layout(true, NVK_AMP_DIM_3D, 8u, 64u, 64u, 16u, 4u, 1u, &layout));
   assert(layout.gob_height_log2 == 3u); /* 64 rows -> 8 GOBs */
   assert(layout.gob_depth_log2 == 4u);  /* 16 slices */
   assert(layout.levels[0].pitch_bytes == 512u);
   assert(layout.levels[0].aligned_height == 64u);
   assert(layout.levels[0].aligned_depth == 16u);
   assert(layout.levels[0].size_bytes == (uint64_t)512u * 64u * 16u);
   assert(layout.levels[1].gob_height_log2 == 2u); /* 32 rows -> 4 GOBs */
   assert(layout.levels[1].gob_depth_log2 == 3u);  /* 8 slices */
   assert(layout.levels[3].gob_height_log2 == 0u); /* 8 rows -> 1 GOB */
   assert(layout.levels[3].gob_depth_log2 == 1u);  /* 2 slices */

   /* Cubemap: 128x128 RGBA8, 4 mips, 6 faces */
   assert(nvk_amp_calc_tiling_layout(true, NVK_AMP_DIM_CUBE, 4u, 128u, 128u, 1u, 4u, 6u, &layout));
   assert(layout.array_layers == 6u);
   assert(layout.gob_height_log2 == 4u);
   assert(layout.layer_stride_bytes % ((uint64_t)NVK_AMP_GOB_SIZE_B << 4u) == 0u);
   assert(nvk_amp_subresource_offset(&layout, 2u, 3u) ==
          3u * layout.layer_stride_bytes + layout.levels[2].offset_bytes);
   assert(layout.total_size_bytes >= 6u * layout.layer_stride_bytes);

   /* Pitch-linear 1920x1080 BGRA8 scanout surface */
   assert(nvk_amp_calc_tiling_layout(false, NVK_AMP_DIM_2D, 4u, 1920u, 1080u, 1u, 1u, 1u, &layout));
   assert(!layout.block_linear);
   assert(layout.gob_height_log2 == 0u);
   assert(layout.pitch_bytes == 7680u); /* 7680 is a multiple of 256 */
   assert(layout.levels[0].aligned_height == 1080u);
   assert(layout.total_size_bytes == (uint64_t)(((7680u * 1080u) + 4095u) & ~4095u));

   /* Depth render target: 1280x720 D16_UNORM (2 BPP) */
   assert(nvk_amp_calc_tiling_layout(true, NVK_AMP_DIM_2D, 2u, 1280u, 720u, 1u, 1u, 1u, &layout));
   assert(layout.gob_height_log2 == 4u);
   assert(layout.pitch_bytes == 2560u);
   assert(layout.levels[0].aligned_height == 768u); /* ceil(720 / 128) * 128 */
}

static void
test_tic_encoding(void)
{
   /* Block-linear 2D R8G8B8A8_SRGB, 49-bit VA, 4x MSAA, mip view [1..4] of 11 */
   const struct nvk_amp_tic_desc bl = {
      .base_va = UINT64_C(0x0001000000800200),
      .format = NVK_AMP_TIC_FMT_R8G8B8A8_SRGB,
      .dim = NVK_AMP_DIM_2D,
      .block_linear = true,
      .width = 1024u,
      .height = 512u,
      .depth = 1u,
      .array_layers = 1u,
      .pitch_bytes = 4096u,
      .gob_height_log2 = 4u,
      .gob_depth_log2 = 0u,
      .base_mip_level = 1u,
      .mip_level_count = 4u,
      .total_mip_levels = 11u,
      .samples = 4u,
      .normalized_coords = true,
   };
   uint32_t tic[NVK_AMP_TIC_WORDS];
   nvk_amp_encode_tic(&bl, tic);

   assert((tic[0] & 0x7fu) == NVK_AMP_TIC_CSZ_R8G8B8A8);
   assert(((tic[0] >> 7) & 0x7u) == NVK_AMP_TIC_TYPE_UNORM);
   assert(((tic[0] >> 19) & 0x7u) == NVK_AMP_TIC_SRC_R);
   assert(((tic[0] >> 22) & 0x7u) == NVK_AMP_TIC_SRC_G);
   assert(((tic[0] >> 25) & 0x7u) == NVK_AMP_TIC_SRC_B);
   assert(((tic[0] >> 28) & 0x7u) == NVK_AMP_TIC_SRC_A);

   assert(tic[1] == UINT32_C(0x00800200));
   assert((tic[2] & 0x1ffffu) == UINT32_C(0x00010000));
   assert(((tic[2] >> 21) & 0x7u) == NVK_AMP_TIC_HDR_BLOCKLINEAR);

   assert(((tic[3] >> 3) & 0x7u) == 4u);
   assert(((tic[3] >> 6) & 0x7u) == 0u);
   assert(((tic[3] >> 21) & 0x3u) == 3u);

   assert((tic[4] & 0xffffu) == 1023u);
   assert(((tic[4] >> 22) & 0x1u) == 1u); /* sRGB */
   assert(((tic[4] >> 23) & 0xfu) == NVK_AMP_DIM_2D);
   assert(((tic[4] >> 27) & 0x1u) == 0u); /* not depth */

   assert((tic[5] & 0xffffu) == 511u);
   assert(((tic[5] >> 16) & 0x3fffu) == 0u);

   assert(((tic[6] >> 3) & 0x1u) == 1u);   /* normalized */
   assert(((tic[6] >> 16) & 0x3fffu) == 4u); /* 4x MSAA */

   assert((tic[7] & 0xfu) == 1u);         /* min_mip = 1 */
   assert(((tic[7] >> 4) & 0xfu) == 4u);  /* max_view_mip = 1 + 4 - 1 = 4 */
   assert(((tic[7] >> 8) & 0xfu) == 10u); /* max_mip = 11 - 1 = 10 */

   /* Pitch-linear BGRA8 UNORM */
   const struct nvk_amp_tic_desc pitch = {
      .base_va = UINT64_C(0x0000000000700000),
      .format = NVK_AMP_TIC_FMT_B8G8R8A8_UNORM,
      .dim = NVK_AMP_DIM_2D,
      .block_linear = false,
      .width = 1920u,
      .height = 1080u,
      .depth = 1u,
      .array_layers = 1u,
      .pitch_bytes = 7680u,
      .total_mip_levels = 1u,
      .mip_level_count = 1u,
      .samples = 1u,
      .normalized_coords = true,
   };
   nvk_amp_encode_tic(&pitch, tic);
   assert(((tic[0] >> 19) & 0x7u) == NVK_AMP_TIC_SRC_B);
   assert(((tic[0] >> 25) & 0x7u) == NVK_AMP_TIC_SRC_R);
   assert(((tic[2] >> 21) & 0x7u) == NVK_AMP_TIC_HDR_PITCH);
   assert((tic[3] & 0x1fffffu) == (7680u >> 5));
   assert(((tic[4] >> 22) & 0x1u) == 0u);

   /* Depth D24_UNORM_S8_UINT */
   const struct nvk_amp_tic_desc depth = {
      .base_va = UINT64_C(0x0000000001000000),
      .format = NVK_AMP_TIC_FMT_D24_UNORM_S8_UINT,
      .dim = NVK_AMP_DIM_2D,
      .block_linear = true,
      .width = 640u,
      .height = 480u,
      .depth = 1u,
      .array_layers = 1u,
      .gob_height_log2 = 4u,
      .total_mip_levels = 1u,
      .mip_level_count = 1u,
      .samples = 1u,
      .normalized_coords = true,
   };
   nvk_amp_encode_tic(&depth, tic);
   assert((tic[0] & 0x7fu) == NVK_AMP_TIC_CSZ_Z24S8);
   assert(((tic[4] >> 27) & 0x1u) == 1u);
}

static void
test_tsc_encoding(void)
{
   /* Anisotropy quantization 1..16x */
   assert(nvk_amp_encode_anisotropy(false, 16.0f) == 0u);
   assert(nvk_amp_encode_anisotropy(true, 1.0f) == 0u);
   assert(nvk_amp_encode_anisotropy(true, 2.0f) == 1u);
   assert(nvk_amp_encode_anisotropy(true, 4.0f) == 2u);
   assert(nvk_amp_encode_anisotropy(true, 6.0f) == 3u);
   assert(nvk_amp_encode_anisotropy(true, 8.0f) == 4u);
   assert(nvk_amp_encode_anisotropy(true, 10.0f) == 5u);
   assert(nvk_amp_encode_anisotropy(true, 12.0f) == 6u);
   assert(nvk_amp_encode_anisotropy(true, 16.0f) == 7u);
   assert(nvk_amp_encode_anisotropy(true, 32.0f) == 7u);

   const uint32_t f_one = f32_bits(1.0f);
   const struct nvk_amp_tsc_desc linear_aniso = {
      .mag_filter = NVK_AMP_TSC_FILTER_LINEAR,
      .min_filter = NVK_AMP_TSC_FILTER_LINEAR,
      .mip_filter = NVK_AMP_TSC_MIP_LINEAR,
      .addr_u = NVK_AMP_TSC_ADDR_WRAP,
      .addr_v = NVK_AMP_TSC_ADDR_MIRROR,
      .addr_w = NVK_AMP_TSC_ADDR_CLAMP_TO_EDGE,
      .anisotropy_enable = true,
      .max_anisotropy = 16.0f,
      .compare_enable = true,
      .compare_op = NVK_AMP_TSC_CMP_LEQUAL,
      .mip_lod_bias = -0.5f,
      .min_lod = 1.0f,
      .max_lod = 12.5f,
      .unnormalized_coords = false,
      .border_color_rgba = { f_one, f_one, f_one, f_one },
   };
   uint32_t tsc[NVK_AMP_TSC_WORDS];
   nvk_amp_encode_tsc(&linear_aniso, tsc);

   assert((tsc[0] & 0x7u) == NVK_AMP_TSC_ADDR_WRAP);
   assert(((tsc[0] >> 3) & 0x7u) == NVK_AMP_TSC_ADDR_MIRROR);
   assert(((tsc[0] >> 6) & 0x7u) == NVK_AMP_TSC_ADDR_CLAMP_TO_EDGE);
   assert(((tsc[0] >> 9) & 0x1u) == 1u);
   assert(((tsc[0] >> 10) & 0x7u) == NVK_AMP_TSC_CMP_LEQUAL);
   assert(((tsc[0] >> 17) & 0x7u) == 7u); /* 16x anisotropy */

   assert((tsc[1] & 0x3u) == NVK_AMP_TSC_FILTER_LINEAR);
   assert(((tsc[1] >> 4) & 0x3u) == NVK_AMP_TSC_FILTER_LINEAR);
   assert(((tsc[1] >> 6) & 0x3u) == NVK_AMP_TSC_MIP_LINEAR);
   assert(((tsc[1] >> 10) & 0x1u) == 0u);
   /* -0.5 in signed 5.8 fixed-point is -128 = 0x1f80 (13 bits) */
   assert(((tsc[1] >> 12) & 0x1fffu) == UINT32_C(0x1f80));

   /* min_lod = 1.0 (0x100), max_lod = 12.5 (0xc80) */
   assert((tsc[2] & 0xfffu) == UINT32_C(0x100));
   assert(((tsc[2] >> 12) & 0xfffu) == UINT32_C(0xc80));

   assert(tsc[4] == f_one && tsc[5] == f_one && tsc[6] == f_one && tsc[7] == f_one);

   /* Nearest + unnormalized + border transparent black */
   const struct nvk_amp_tsc_desc nearest = {
      .mag_filter = NVK_AMP_TSC_FILTER_NEAREST,
      .min_filter = NVK_AMP_TSC_FILTER_NEAREST,
      .mip_filter = NVK_AMP_TSC_MIP_NONE,
      .addr_u = NVK_AMP_TSC_ADDR_BORDER,
      .addr_v = NVK_AMP_TSC_ADDR_BORDER,
      .addr_w = NVK_AMP_TSC_ADDR_BORDER,
      .anisotropy_enable = false,
      .max_anisotropy = 1.0f,
      .compare_enable = false,
      .compare_op = NVK_AMP_TSC_CMP_NEVER,
      .mip_lod_bias = 0.0f,
      .min_lod = 0.0f,
      .max_lod = 0.0f,
      .unnormalized_coords = true,
      .border_color_rgba = { 0u, 0u, 0u, 0u },
   };
   nvk_amp_encode_tsc(&nearest, tsc);
   assert((tsc[0] & 0x7u) == NVK_AMP_TSC_ADDR_BORDER);
   assert(((tsc[0] >> 9) & 0x1u) == 0u);
   assert(((tsc[0] >> 17) & 0x7u) == 0u);
   assert((tsc[1] & 0x3u) == NVK_AMP_TSC_FILTER_NEAREST);
   assert(((tsc[1] >> 6) & 0x3u) == NVK_AMP_TSC_MIP_NONE);
   assert(((tsc[1] >> 10) & 0x1u) == 1u);
   assert(tsc[2] == 0u && tsc[4] == 0u && tsc[7] == 0u);
}

int
main(void)
{
   test_gob_dimensions();
   test_block_linear_2d_and_mips();
   test_block_linear_3d_cube_and_pitch();
   test_tic_encoding();
   test_tsc_encoding();
   puts("ampere graphics descriptors & GOB tiling: ok");
   return 0;
}
