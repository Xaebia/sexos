// SPDX-License-Identifier: MIT
#include "sexos-graphics.h"

#include <string.h>

/* -------------------------------------------------------------------------
 * Pure C11 Ampere (GA104 / 0xC797) GOB / Block-Linear Tiling & TIC/TSC
 * ------------------------------------------------------------------------- */

static inline uint32_t
amp_align_up_u32(uint32_t val, uint32_t align)
{
   if (align <= 1u)
      return val;
   return (val + align - 1u) & ~(align - 1u);
}

static inline uint64_t
amp_align_up_u64(uint64_t val, uint64_t align)
{
   if (align <= 1u)
      return val;
   return (val + align - 1u) & ~(align - 1u);
}

uint8_t
nvk_amp_choose_gob_height_log2(uint32_t height)
{
   if (height <= NVK_AMP_GOB_HEIGHT)
      return 0;

   uint8_t h = NVK_AMP_MAX_GOB_HEIGHT_LOG2;
   while (h > 0 && height <= (NVK_AMP_GOB_HEIGHT << (h - 1u)))
      h--;
   return h;
}

uint8_t
nvk_amp_choose_gob_depth_log2(uint32_t depth)
{
   if (depth <= 1u)
      return 0;

   uint8_t d = NVK_AMP_MAX_GOB_DEPTH_LOG2;
   while (d > 0 && depth <= (UINT32_C(1) << (d - 1u)))
      d--;
   return d;
}

bool
nvk_amp_calc_tiling_layout(bool block_linear,
                           enum nvk_amp_image_dim dim,
                           uint32_t bpp,
                           uint32_t width,
                           uint32_t height,
                           uint32_t depth,
                           uint32_t mip_levels,
                           uint32_t array_layers,
                           struct nvk_amp_tiling_layout *out)
{
   if (out == NULL || bpp == 0 || width == 0 || height == 0 ||
       depth == 0 || mip_levels == 0 || array_layers == 0) {
      return false;
   }

   memset(out, 0, sizeof(*out));

   if (mip_levels > NVK_AMP_MAX_MIP_LEVELS)
      mip_levels = NVK_AMP_MAX_MIP_LEVELS;

   const bool is_1d = (dim == NVK_AMP_DIM_1D || dim == NVK_AMP_DIM_1D_ARRAY);
   const bool is_3d = (dim == NVK_AMP_DIM_3D);
   const bool is_cube = (dim == NVK_AMP_DIM_CUBE || dim == NVK_AMP_DIM_CUBE_ARRAY);

   if (is_1d)
      height = 1u;
   if (!is_3d)
      depth = 1u;
   if (is_cube && array_layers < 6u)
      array_layers = 6u;

   const uint8_t base_gh =
      (block_linear && !is_1d) ? nvk_amp_choose_gob_height_log2(height) : 0u;
   const uint8_t base_gd =
      (block_linear && is_3d) ? nvk_amp_choose_gob_depth_log2(depth) : 0u;

   out->block_linear = block_linear;
   out->dim = dim;
   out->bpp = bpp;
   out->width = width;
   out->height = height;
   out->depth = depth;
   out->mip_levels = mip_levels;
   out->array_layers = array_layers;
   out->gob_height_log2 = base_gh;
   out->gob_depth_log2 = base_gd;

   uint64_t offset = 0;
   for (uint32_t m = 0; m < mip_levels; m++) {
      uint32_t mw = (m < 32u) ? (width >> m) : 0u;
      if (mw == 0)
         mw = 1u;

      uint32_t mh = 1u;
      if (!is_1d) {
         mh = (m < 32u) ? (height >> m) : 0u;
         if (mh == 0)
            mh = 1u;
      }

      uint32_t md = 1u;
      if (is_3d) {
         md = (m < 32u) ? (depth >> m) : 0u;
         if (md == 0)
            md = 1u;
      }

      uint8_t level_gh = base_gh;
      uint8_t level_gd = base_gd;
      uint32_t pitch = 0;
      uint32_t aligned_h = mh;
      uint32_t aligned_d = md;

      if (block_linear) {
         while (level_gh > 0 && mh <= (NVK_AMP_GOB_HEIGHT << (level_gh - 1u)))
            level_gh--;
         while (level_gd > 0 && md <= (UINT32_C(1) << (level_gd - 1u)))
            level_gd--;

         pitch = amp_align_up_u32(mw * bpp, NVK_AMP_GOB_WIDTH_B);
         aligned_h = amp_align_up_u32(mh, NVK_AMP_GOB_HEIGHT << level_gh);
         aligned_d = amp_align_up_u32(md, UINT32_C(1) << level_gd);
         offset = amp_align_up_u64(offset, NVK_AMP_GOB_SIZE_B);
      } else {
         level_gh = 0;
         level_gd = 0;
         pitch = amp_align_up_u32(mw * bpp, NVK_AMP_LINEAR_PITCH_ALIGN);
         offset = amp_align_up_u64(offset, NVK_AMP_LINEAR_PITCH_ALIGN);
      }

      const uint64_t level_size =
         (uint64_t)pitch * (uint64_t)aligned_h * (uint64_t)aligned_d;

      out->levels[m] = (struct nvk_amp_mip_level) {
         .width = mw,
         .height = mh,
         .depth = md,
         .pitch_bytes = pitch,
         .aligned_height = aligned_h,
         .aligned_depth = aligned_d,
         .gob_height_log2 = level_gh,
         .gob_depth_log2 = level_gd,
         .offset_bytes = offset,
         .size_bytes = level_size,
      };

      offset += level_size;
   }

   out->pitch_bytes = out->levels[0].pitch_bytes;

   const uint64_t block_size_bytes =
      block_linear
         ? ((uint64_t)NVK_AMP_GOB_SIZE_B << (base_gh + base_gd))
         : (uint64_t)NVK_AMP_LINEAR_PITCH_ALIGN;

   out->layer_stride_bytes = amp_align_up_u64(offset, block_size_bytes);
   out->total_size_bytes =
      amp_align_up_u64(out->layer_stride_bytes * (uint64_t)array_layers,
                       NVK_AMP_GDDR6_PAGE_ALIGN);
   return true;
}

uint64_t
nvk_amp_subresource_offset(const struct nvk_amp_tiling_layout *layout,
                           uint32_t mip_level,
                           uint32_t array_layer)
{
   if (layout == NULL || mip_level >= layout->mip_levels ||
       array_layer >= layout->array_layers) {
      return 0;
   }
   return layout->layer_stride_bytes * (uint64_t)array_layer +
          layout->levels[mip_level].offset_bytes;
}

struct amp_tic_fmt_info {
   uint32_t csz;
   uint32_t r_type, g_type, b_type, a_type;
   uint32_t x_src, y_src, z_src, w_src;
   bool srgb;
   bool depth;
};

static struct amp_tic_fmt_info
amp_get_tic_fmt_info(enum nvk_amp_tic_format fmt)
{
   switch (fmt) {
   case NVK_AMP_TIC_FMT_R8_UNORM:
      return (struct amp_tic_fmt_info) {
         NVK_AMP_TIC_CSZ_R8,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_ZERO,
         NVK_AMP_TIC_SRC_ZERO, NVK_AMP_TIC_SRC_ONE_FLOAT,
         false, false,
      };
   case NVK_AMP_TIC_FMT_R8G8_UNORM:
      return (struct amp_tic_fmt_info) {
         NVK_AMP_TIC_CSZ_R8G8,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_G,
         NVK_AMP_TIC_SRC_ZERO, NVK_AMP_TIC_SRC_ONE_FLOAT,
         false, false,
      };
   case NVK_AMP_TIC_FMT_R8G8B8A8_UNORM:
      return (struct amp_tic_fmt_info) {
         NVK_AMP_TIC_CSZ_R8G8B8A8,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_G,
         NVK_AMP_TIC_SRC_B, NVK_AMP_TIC_SRC_A,
         false, false,
      };
   case NVK_AMP_TIC_FMT_R8G8B8A8_SRGB:
      return (struct amp_tic_fmt_info) {
         NVK_AMP_TIC_CSZ_R8G8B8A8,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_G,
         NVK_AMP_TIC_SRC_B, NVK_AMP_TIC_SRC_A,
         true, false,
      };
   case NVK_AMP_TIC_FMT_B8G8R8A8_UNORM:
      return (struct amp_tic_fmt_info) {
         NVK_AMP_TIC_CSZ_R8G8B8A8,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_SRC_B, NVK_AMP_TIC_SRC_G,
         NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_A,
         false, false,
      };
   case NVK_AMP_TIC_FMT_B8G8R8A8_SRGB:
      return (struct amp_tic_fmt_info) {
         NVK_AMP_TIC_CSZ_R8G8B8A8,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_SRC_B, NVK_AMP_TIC_SRC_G,
         NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_A,
         true, false,
      };
   case NVK_AMP_TIC_FMT_A2B10G10R10_UNORM:
      return (struct amp_tic_fmt_info) {
         NVK_AMP_TIC_CSZ_A2B10G10R10,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_G,
         NVK_AMP_TIC_SRC_B, NVK_AMP_TIC_SRC_A,
         false, false,
      };
   case NVK_AMP_TIC_FMT_R16G16B16A16_SFLOAT:
      return (struct amp_tic_fmt_info) {
         NVK_AMP_TIC_CSZ_R16G16B16A16,
         NVK_AMP_TIC_TYPE_FLOAT, NVK_AMP_TIC_TYPE_FLOAT,
         NVK_AMP_TIC_TYPE_FLOAT, NVK_AMP_TIC_TYPE_FLOAT,
         NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_G,
         NVK_AMP_TIC_SRC_B, NVK_AMP_TIC_SRC_A,
         false, false,
      };
   case NVK_AMP_TIC_FMT_R32G32B32A32_SFLOAT:
      return (struct amp_tic_fmt_info) {
         NVK_AMP_TIC_CSZ_R32G32B32A32,
         NVK_AMP_TIC_TYPE_FLOAT, NVK_AMP_TIC_TYPE_FLOAT,
         NVK_AMP_TIC_TYPE_FLOAT, NVK_AMP_TIC_TYPE_FLOAT,
         NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_G,
         NVK_AMP_TIC_SRC_B, NVK_AMP_TIC_SRC_A,
         false, false,
      };
   case NVK_AMP_TIC_FMT_R32_SFLOAT:
      return (struct amp_tic_fmt_info) {
         NVK_AMP_TIC_CSZ_R32,
         NVK_AMP_TIC_TYPE_FLOAT, NVK_AMP_TIC_TYPE_FLOAT,
         NVK_AMP_TIC_TYPE_FLOAT, NVK_AMP_TIC_TYPE_FLOAT,
         NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_ZERO,
         NVK_AMP_TIC_SRC_ZERO, NVK_AMP_TIC_SRC_ONE_FLOAT,
         false, false,
      };
   case NVK_AMP_TIC_FMT_D16_UNORM:
      return (struct amp_tic_fmt_info) {
         NVK_AMP_TIC_CSZ_R16,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_R,
         NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_ONE_FLOAT,
         false, true,
      };
   case NVK_AMP_TIC_FMT_D32_SFLOAT:
      return (struct amp_tic_fmt_info) {
         NVK_AMP_TIC_CSZ_R32,
         NVK_AMP_TIC_TYPE_FLOAT, NVK_AMP_TIC_TYPE_FLOAT,
         NVK_AMP_TIC_TYPE_FLOAT, NVK_AMP_TIC_TYPE_FLOAT,
         NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_R,
         NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_ONE_FLOAT,
         false, true,
      };
   case NVK_AMP_TIC_FMT_D24_UNORM_S8_UINT:
      return (struct amp_tic_fmt_info) {
         NVK_AMP_TIC_CSZ_Z24S8,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UINT,
         NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
         NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_R,
         NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_ONE_FLOAT,
         false, true,
      };
   }

   return (struct amp_tic_fmt_info) {
      NVK_AMP_TIC_CSZ_R8G8B8A8,
      NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
      NVK_AMP_TIC_TYPE_UNORM, NVK_AMP_TIC_TYPE_UNORM,
      NVK_AMP_TIC_SRC_R, NVK_AMP_TIC_SRC_G,
      NVK_AMP_TIC_SRC_B, NVK_AMP_TIC_SRC_A,
      false, false,
   };
}

static uint32_t
amp_encode_msaa_samples(uint8_t samples)
{
   switch (samples) {
   case 2: return 2u;
   case 4: return 4u;
   case 8: return 6u;
   default: return 0u; /* 1x */
   }
}

void
nvk_amp_encode_tic(const struct nvk_amp_tic_desc *desc,
                   uint32_t tic_out[NVK_AMP_TIC_WORDS])
{
   memset(tic_out, 0, NVK_AMP_TIC_WORDS * sizeof(uint32_t));
   if (desc == NULL)
      return;

   const struct amp_tic_fmt_info fi = amp_get_tic_fmt_info(desc->format);

   /* Word 0: format component sizes, data types, and RGBA swizzle */
   tic_out[0] = (fi.csz & 0x7fu) |
                ((fi.r_type & 0x7u) << 7) |
                ((fi.g_type & 0x7u) << 10) |
                ((fi.b_type & 0x7u) << 13) |
                ((fi.a_type & 0x7u) << 16) |
                ((fi.x_src & 0x7u) << 19) |
                ((fi.y_src & 0x7u) << 22) |
                ((fi.z_src & 0x7u) << 25) |
                ((fi.w_src & 0x7u) << 28);

   /* Word 1 & Word 2: 49-bit GPU VA and header version (BL vs Pitch) */
   const uint32_t hdr_ver = desc->block_linear
                               ? NVK_AMP_TIC_HDR_BLOCKLINEAR
                               : NVK_AMP_TIC_HDR_PITCH;
   tic_out[1] = (uint32_t)(desc->base_va & UINT32_MAX);
   tic_out[2] = ((uint32_t)((desc->base_va >> 32) & UINT32_C(0x1ffff))) |
                ((hdr_ver & 0x7u) << 21);

   /* Word 3: GOB block dimensions (block-linear) or pitch >> 5 (pitch) */
   if (desc->block_linear) {
      tic_out[3] = ((uint32_t)(desc->gob_height_log2 & 0x7u) << 3) |
                   ((uint32_t)(desc->gob_depth_log2 & 0x7u) << 6) |
                   (UINT32_C(1) << 21) | /* LOD_ANISO_QUALITY = HIGH */
                   (UINT32_C(1) << 22);  /* LOD_ISO_QUALITY = HIGH */
   } else {
      tic_out[3] = (desc->pitch_bytes >> 5) & UINT32_C(0x1fffff);
   }

   /* Word 4: width - 1, sRGB conversion, texture type, depth flag */
   const uint32_t w_minus_1 = (desc->width > 0 ? desc->width - 1u : 0u) & 0xffffu;
   tic_out[4] = w_minus_1 |
                ((fi.srgb ? 1u : 0u) << 22) |
                (((uint32_t)desc->dim & 0xfu) << 23) |
                ((fi.depth ? 1u : 0u) << 27);

   /* Word 5: height - 1, depth/layers - 1 */
   const uint32_t h_minus_1 = (desc->height > 0 ? desc->height - 1u : 0u) & 0xffffu;
   uint32_t d_extent = (desc->dim == NVK_AMP_DIM_3D)
                          ? desc->depth
                          : desc->array_layers;
   if (desc->dim == NVK_AMP_DIM_CUBE || desc->dim == NVK_AMP_DIM_CUBE_ARRAY)
      d_extent = (desc->array_layers >= 6u) ? (desc->array_layers / 6u) : 1u;
   const uint32_t d_minus_1 = (d_extent > 0 ? d_extent - 1u : 0u) & 0x3fffu;
   tic_out[5] = h_minus_1 | (d_minus_1 << 16);

   /* Word 6: normalized coords flag and MSAA sample count */
   tic_out[6] = ((desc->normalized_coords ? 1u : 0u) << 3) |
                (amp_encode_msaa_samples(desc->samples) << 16);

   /* Word 7: resource view min/max mip level and total max mip level */
   const uint32_t min_mip = desc->base_mip_level & 0xfu;
   const uint32_t mip_cnt = desc->mip_level_count > 0 ? desc->mip_level_count : 1u;
   const uint32_t max_view_mip = (desc->base_mip_level + mip_cnt - 1u) & 0xfu;
   const uint32_t total_mips = desc->total_mip_levels > 0 ? desc->total_mip_levels : 1u;
   const uint32_t max_mip = (total_mips - 1u) & 0xfu;
   tic_out[7] = min_mip | (max_view_mip << 4) | (max_mip << 8);
}

uint32_t
nvk_amp_encode_anisotropy(bool enable, float max_anisotropy)
{
   if (!enable || max_anisotropy <= 1.0f)
      return 0u; /* 1x */
   if (max_anisotropy <= 2.0f)
      return 1u; /* 2x */
   if (max_anisotropy <= 4.0f)
      return 2u; /* 4x */
   if (max_anisotropy <= 6.0f)
      return 3u; /* 6x */
   if (max_anisotropy <= 8.0f)
      return 4u; /* 8x */
   if (max_anisotropy <= 10.0f)
      return 5u; /* 10x */
   if (max_anisotropy <= 12.0f)
      return 6u; /* 12x */
   return 7u;    /* 16x */
}

static uint32_t
amp_clamp_fixed_4_8(float val)
{
   if (val < 0.0f)
      val = 0.0f;
   if (val > 15.99609375f)
      val = 15.99609375f;
   return (uint32_t)(val * 256.0f + 0.5f) & 0xfffu;
}

static uint32_t
amp_clamp_signed_5_8(float val)
{
   if (val < -16.0f)
      val = -16.0f;
   if (val > 15.99609375f)
      val = 15.99609375f;
   int32_t fixed = (int32_t)(val * 256.0f);
   return (uint32_t)fixed & 0x1fffu;
}

void
nvk_amp_encode_tsc(const struct nvk_amp_tsc_desc *desc,
                   uint32_t tsc_out[NVK_AMP_TSC_WORDS])
{
   memset(tsc_out, 0, NVK_AMP_TSC_WORDS * sizeof(uint32_t));
   if (desc == NULL)
      return;

   const uint32_t aniso =
      nvk_amp_encode_anisotropy(desc->anisotropy_enable, desc->max_anisotropy);

   /* Word 0: address modes, depth compare, max anisotropy, seamless cubemap */
   tsc_out[0] = ((uint32_t)desc->addr_u & 0x7u) |
                (((uint32_t)desc->addr_v & 0x7u) << 3) |
                (((uint32_t)desc->addr_w & 0x7u) << 6) |
                ((desc->compare_enable ? 1u : 0u) << 9) |
                (((uint32_t)desc->compare_op & 0x7u) << 10) |
                ((aniso & 0x7u) << 17) |
                (UINT32_C(1) << 20); /* CUBEMAP_INTERFACE_FILTERING */

   /* Word 1: mag/min/mip filter, unnormalized coords, signed 5.8 LOD bias */
   const uint32_t mag = desc->mag_filter ? (uint32_t)desc->mag_filter
                                         : (uint32_t)NVK_AMP_TSC_FILTER_NEAREST;
   const uint32_t min = desc->min_filter ? (uint32_t)desc->min_filter
                                         : (uint32_t)NVK_AMP_TSC_FILTER_NEAREST;
   const uint32_t mip = desc->mip_filter ? (uint32_t)desc->mip_filter
                                         : (uint32_t)NVK_AMP_TSC_MIP_NONE;
   tsc_out[1] = (mag & 0x3u) |
                ((min & 0x3u) << 4) |
                ((mip & 0x3u) << 6) |
                (UINT32_C(1) << 8) | /* CUBEMAP_ANISOTROPY */
                ((desc->unnormalized_coords ? 1u : 0u) << 10) |
                (amp_clamp_signed_5_8(desc->mip_lod_bias) << 12);

   /* Word 2: unsigned 4.8 min/max LOD clamps */
   tsc_out[2] = amp_clamp_fixed_4_8(desc->min_lod) |
                (amp_clamp_fixed_4_8(desc->max_lod) << 12);

   /* Word 3: reserved / sRGB border color (zeroed) */
   tsc_out[3] = 0;

   /* Words 4..7: RGBA border color */
   tsc_out[4] = desc->border_color_rgba[0];
   tsc_out[5] = desc->border_color_rgba[1];
   tsc_out[6] = desc->border_color_rgba[2];
   tsc_out[7] = desc->border_color_rgba[3];
}

/* -------------------------------------------------------------------------
 * Mesa / Vulkan 1.3 Graphics Entrypoints (target build)
 * ------------------------------------------------------------------------- */

#ifndef SEXOS_GRAPHICS_HOST_TEST

#include "nvk_entrypoints.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "vk_alloc.h"
#include "vk_log.h"
#include "vk_shader_module.h"
#include "vk_util.h"

static inline uint32_t
amp_float_to_u32(float f)
{
   uint32_t u = 0;
   memcpy(&u, &f, sizeof(u));
   return u;
}

uint32_t
nvk_sexos_vk_format_bpp(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R8_UNORM:
   case VK_FORMAT_R8_SRGB:
   case VK_FORMAT_R8_UINT:
   case VK_FORMAT_R8_SINT:
      return 1u;
   case VK_FORMAT_R8G8_UNORM:
   case VK_FORMAT_R16_UNORM:
   case VK_FORMAT_R16_SFLOAT:
   case VK_FORMAT_D16_UNORM:
      return 2u;
   case VK_FORMAT_R16G16B16A16_SFLOAT:
   case VK_FORMAT_R16G16B16A16_UNORM:
   case VK_FORMAT_R32G32_SFLOAT:
   case VK_FORMAT_D32_SFLOAT_S8_UINT:
      return 8u;
   case VK_FORMAT_R32G32B32A32_SFLOAT:
   case VK_FORMAT_R32G32B32A32_UINT:
   case VK_FORMAT_R32G32B32A32_SINT:
      return 16u;
   default:
      return 4u;
   }
}

enum nvk_amp_tic_format
nvk_sexos_vk_format_to_tic(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R8_UNORM:
      return NVK_AMP_TIC_FMT_R8_UNORM;
   case VK_FORMAT_R8G8_UNORM:
      return NVK_AMP_TIC_FMT_R8G8_UNORM;
   case VK_FORMAT_R8G8B8A8_UNORM:
      return NVK_AMP_TIC_FMT_R8G8B8A8_UNORM;
   case VK_FORMAT_R8G8B8A8_SRGB:
      return NVK_AMP_TIC_FMT_R8G8B8A8_SRGB;
   case VK_FORMAT_B8G8R8A8_UNORM:
      return NVK_AMP_TIC_FMT_B8G8R8A8_UNORM;
   case VK_FORMAT_B8G8R8A8_SRGB:
      return NVK_AMP_TIC_FMT_B8G8R8A8_SRGB;
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
      return NVK_AMP_TIC_FMT_A2B10G10R10_UNORM;
   case VK_FORMAT_R16G16B16A16_SFLOAT:
      return NVK_AMP_TIC_FMT_R16G16B16A16_SFLOAT;
   case VK_FORMAT_R32G32B32A32_SFLOAT:
      return NVK_AMP_TIC_FMT_R32G32B32A32_SFLOAT;
   case VK_FORMAT_R32_SFLOAT:
      return NVK_AMP_TIC_FMT_R32_SFLOAT;
   case VK_FORMAT_D16_UNORM:
      return NVK_AMP_TIC_FMT_D16_UNORM;
   case VK_FORMAT_D32_SFLOAT:
      return NVK_AMP_TIC_FMT_D32_SFLOAT;
   case VK_FORMAT_D24_UNORM_S8_UINT:
      return NVK_AMP_TIC_FMT_D24_UNORM_S8_UINT;
   default:
      return NVK_AMP_TIC_FMT_R8G8B8A8_UNORM;
   }
}

enum nvk_amp_image_dim
nvk_sexos_vk_image_type_to_dim(VkImageType type,
                               VkImageCreateFlags flags,
                               uint32_t array_layers)
{
   if (type == VK_IMAGE_TYPE_1D)
      return array_layers > 1u ? NVK_AMP_DIM_1D_ARRAY : NVK_AMP_DIM_1D;
   if (type == VK_IMAGE_TYPE_3D)
      return NVK_AMP_DIM_3D;
   if (flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT)
      return array_layers > 6u ? NVK_AMP_DIM_CUBE_ARRAY : NVK_AMP_DIM_CUBE;
   return array_layers > 1u ? NVK_AMP_DIM_2D_ARRAY : NVK_AMP_DIM_2D;
}

enum nvk_amp_image_dim
nvk_sexos_vk_view_type_to_dim(VkImageViewType view_type)
{
   switch (view_type) {
   case VK_IMAGE_VIEW_TYPE_1D:         return NVK_AMP_DIM_1D;
   case VK_IMAGE_VIEW_TYPE_2D:         return NVK_AMP_DIM_2D;
   case VK_IMAGE_VIEW_TYPE_3D:         return NVK_AMP_DIM_3D;
   case VK_IMAGE_VIEW_TYPE_CUBE:       return NVK_AMP_DIM_CUBE;
   case VK_IMAGE_VIEW_TYPE_1D_ARRAY:   return NVK_AMP_DIM_1D_ARRAY;
   case VK_IMAGE_VIEW_TYPE_2D_ARRAY:   return NVK_AMP_DIM_2D_ARRAY;
   case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: return NVK_AMP_DIM_CUBE_ARRAY;
   default:                            return NVK_AMP_DIM_2D;
   }
}

void
nvk_sexos_image_view_encode_tic(const struct nvk_sexos_image_view *view,
                                uint32_t tic_out[NVK_AMP_TIC_WORDS])
{
   if (view == NULL || view->image == NULL) {
      memset(tic_out, 0, NVK_AMP_TIC_WORDS * sizeof(uint32_t));
      return;
   }

   const struct nvk_sexos_image *img = view->image;
   const uint32_t total_mips = img->vk.mip_levels ? img->vk.mip_levels : 1u;
   uint32_t level_count = view->subresource_range.levelCount;
   if (level_count == VK_REMAINING_MIP_LEVELS || level_count == 0) {
      level_count = (total_mips > view->subresource_range.baseMipLevel)
                       ? (total_mips - view->subresource_range.baseMipLevel)
                       : 1u;
   }
   uint32_t layer_count = view->subresource_range.layerCount;
   if (layer_count == VK_REMAINING_ARRAY_LAYERS || layer_count == 0) {
      layer_count = (img->vk.array_layers > view->subresource_range.baseArrayLayer)
                       ? (img->vk.array_layers - view->subresource_range.baseArrayLayer)
                       : 1u;
   }

   const struct nvk_amp_tic_desc desc = {
      .base_va = img->addr +
                 img->layer_stride_bytes * view->subresource_range.baseArrayLayer,
      .format = nvk_sexos_vk_format_to_tic(view->format),
      .dim = nvk_sexos_vk_view_type_to_dim(view->view_type),
      .block_linear = img->is_block_linear,
      .width = img->vk.extent.width ? img->vk.extent.width : 1u,
      .height = img->vk.extent.height ? img->vk.extent.height : 1u,
      .depth = img->vk.extent.depth ? img->vk.extent.depth : 1u,
      .array_layers = layer_count,
      .pitch_bytes = img->stride_bytes,
      .gob_height_log2 = img->gob_height_log2,
      .gob_depth_log2 = img->gob_depth_log2,
      .base_mip_level = (uint8_t)view->subresource_range.baseMipLevel,
      .mip_level_count = (uint8_t)level_count,
      .total_mip_levels = (uint8_t)total_mips,
      .samples = (uint8_t)(img->vk.samples ? img->vk.samples : 1u),
      .normalized_coords = true,
   };

   nvk_amp_encode_tic(&desc, tic_out);
}

/* -------------------------------------------------------------------------
 * VkSampler (32-byte Ampere TSC descriptor)
 * ------------------------------------------------------------------------- */

static enum nvk_amp_tsc_address_mode
sexos_vk_addr_mode_to_tsc(VkSamplerAddressMode mode)
{
   switch (mode) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT:
      return NVK_AMP_TSC_ADDR_WRAP;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
      return NVK_AMP_TSC_ADDR_MIRROR;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE:
      return NVK_AMP_TSC_ADDR_CLAMP_TO_EDGE;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
      return NVK_AMP_TSC_ADDR_BORDER;
   case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE:
      return NVK_AMP_TSC_ADDR_MIRROR_ONCE_CLAMP_TO_EDGE;
   default:
      return NVK_AMP_TSC_ADDR_CLAMP_TO_EDGE;
   }
}

static enum nvk_amp_tsc_compare_op
sexos_vk_compare_op_to_tsc(VkCompareOp op)
{
   switch (op) {
   case VK_COMPARE_OP_NEVER:            return NVK_AMP_TSC_CMP_NEVER;
   case VK_COMPARE_OP_LESS:             return NVK_AMP_TSC_CMP_LESS;
   case VK_COMPARE_OP_EQUAL:            return NVK_AMP_TSC_CMP_EQUAL;
   case VK_COMPARE_OP_LESS_OR_EQUAL:    return NVK_AMP_TSC_CMP_LEQUAL;
   case VK_COMPARE_OP_GREATER:          return NVK_AMP_TSC_CMP_GREATER;
   case VK_COMPARE_OP_NOT_EQUAL:        return NVK_AMP_TSC_CMP_NOTEQUAL;
   case VK_COMPARE_OP_GREATER_OR_EQUAL: return NVK_AMP_TSC_CMP_GEQUAL;
   case VK_COMPARE_OP_ALWAYS:           return NVK_AMP_TSC_CMP_ALWAYS;
   default:                             return NVK_AMP_TSC_CMP_NEVER;
   }
}

static void
sexos_vk_border_color_to_rgba(VkBorderColor border, uint32_t out[4])
{
   const uint32_t f_one = amp_float_to_u32(1.0f);
   memset(out, 0, 4u * sizeof(uint32_t));
   switch (border) {
   case VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK:
      out[3] = f_one;
      break;
   case VK_BORDER_COLOR_INT_OPAQUE_BLACK:
      out[3] = 1u;
      break;
   case VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE:
      out[0] = f_one;
      out[1] = f_one;
      out[2] = f_one;
      out[3] = f_one;
      break;
   case VK_BORDER_COLOR_INT_OPAQUE_WHITE:
      out[0] = 1u;
      out[1] = 1u;
      out[2] = 1u;
      out[3] = 1u;
      break;
   default:
      break;
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateSampler(VkDevice _device,
                  const VkSamplerCreateInfo *pCreateInfo,
                  const VkAllocationCallbacks *pAllocator,
                  VkSampler *pSampler)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   *pSampler = VK_NULL_HANDLE;

   struct nvk_sexos_sampler *sampler =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*sampler),
                       VK_OBJECT_TYPE_SAMPLER);
   if (sampler == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   sampler->desc = (struct nvk_amp_tsc_desc) {
      .mag_filter = (pCreateInfo->magFilter == VK_FILTER_LINEAR)
                       ? NVK_AMP_TSC_FILTER_LINEAR
                       : NVK_AMP_TSC_FILTER_NEAREST,
      .min_filter = (pCreateInfo->minFilter == VK_FILTER_LINEAR)
                       ? NVK_AMP_TSC_FILTER_LINEAR
                       : NVK_AMP_TSC_FILTER_NEAREST,
      .mip_filter = (pCreateInfo->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR)
                       ? NVK_AMP_TSC_MIP_LINEAR
                       : NVK_AMP_TSC_MIP_NEAREST,
      .addr_u = sexos_vk_addr_mode_to_tsc(pCreateInfo->addressModeU),
      .addr_v = sexos_vk_addr_mode_to_tsc(pCreateInfo->addressModeV),
      .addr_w = sexos_vk_addr_mode_to_tsc(pCreateInfo->addressModeW),
      .anisotropy_enable = pCreateInfo->anisotropyEnable == VK_TRUE,
      .max_anisotropy = pCreateInfo->maxAnisotropy,
      .compare_enable = pCreateInfo->compareEnable == VK_TRUE,
      .compare_op = sexos_vk_compare_op_to_tsc(pCreateInfo->compareOp),
      .mip_lod_bias = pCreateInfo->mipLodBias,
      .min_lod = pCreateInfo->minLod,
      .max_lod = pCreateInfo->maxLod,
      .unnormalized_coords = pCreateInfo->unnormalizedCoordinates == VK_TRUE,
   };
   sexos_vk_border_color_to_rgba(pCreateInfo->borderColor,
                                 sampler->desc.border_color_rgba);

   nvk_amp_encode_tsc(&sampler->desc, sampler->tsc);

   *pSampler = nvk_sexos_sampler_to_handle(sampler);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroySampler(VkDevice _device,
                   VkSampler _sampler,
                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VK_FROM_HANDLE(nvk_sexos_sampler, sampler, _sampler);

   if (sampler == NULL)
      return;

   vk_object_free(&dev->vk, pAllocator, sampler);
}

/* -------------------------------------------------------------------------
 * Graphics Pipelines: Vertex + Fragment SPIR-V -> NIR -> NAK SM 86 SASS
 * ------------------------------------------------------------------------- */

static int
sexos_gfx_type_size_vec4(const struct glsl_type *type, bool bindless)
{
   (void)bindless;
   return glsl_count_attribute_slots(type, false);
}

static bool
sexos_gfx_lower_descriptors(nir_builder *b,
                            nir_intrinsic_instr *intrin,
                            void *data)
{
   (void)data;
   switch (intrin->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      b->cursor = nir_before_instr(&intrin->instr);
      const uint32_t set = nir_intrinsic_desc_set(intrin);
      const uint32_t binding = nir_intrinsic_binding(intrin);
      const uint32_t flat_idx = set * NVK_SEXOS_MAX_BINDINGS_PER_SET + binding;
      nir_def *idx = nir_imm_intN_t(b, flat_idx, intrin->def.bit_size);
      if (intrin->def.num_components > 1) {
         nir_def *comps[4] = { idx, idx, idx, idx };
         idx = nir_vec(b, comps, intrin->def.num_components);
      }
      nir_def_rewrite_uses(&intrin->def, idx);
      nir_instr_remove(&intrin->instr);
      return true;
   }
   case nir_intrinsic_load_vulkan_descriptor: {
      b->cursor = nir_before_instr(&intrin->instr);
      uint32_t cbuf_offset = 0;
      if (nir_src_is_const(intrin->src[0])) {
         uint32_t flat_idx = nir_src_comp_as_uint(intrin->src[0], 0);
         if ((flat_idx + 1u) * sizeof(uint64_t) <= 256u)
            cbuf_offset = flat_idx * (uint32_t)sizeof(uint64_t);
      }
      nir_def *base = nir_ldc_nv(b, 2, 32,
                                 nir_imm_int(b, 1),
                                 nir_imm_int(b, cbuf_offset),
                                 .align_mul = 8, .align_offset = 0);
      nir_def *desc = nir_vec4(b,
                               nir_channel(b, base, 0),
                               nir_channel(b, base, 1),
                               nir_imm_int(b, 0x1000),
                               nir_imm_int(b, 0));
      if (intrin->def.num_components < 4)
         desc = nir_trim_vector(b, desc, intrin->def.num_components);
      nir_def_rewrite_uses(&intrin->def, desc);
      nir_instr_remove(&intrin->instr);
      return true;
   }
   default:
      return false;
   }
}

static VkResult
sexos_compile_gfx_stage(struct nvk_sexos_device *dev,
                        const VkPipelineShaderStageCreateInfo *stage,
                        gl_shader_stage mesa_stage,
                        struct nak_shader_bin **bin_out)
{
   *bin_out = NULL;

   const uint32_t *spirv_words = NULL;
   size_t spirv_word_count = 0;

   if (stage->module != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(vk_shader_module, mod, stage->module);
      spirv_words = (const uint32_t *)mod->data;
      spirv_word_count = mod->size / sizeof(uint32_t);
   } else {
      const VkShaderModuleCreateInfo *mod_ci =
         vk_find_struct_const(stage->pNext, SHADER_MODULE_CREATE_INFO);
      if (mod_ci != NULL) {
         spirv_words = mod_ci->pCode;
         spirv_word_count = mod_ci->codeSize / sizeof(uint32_t);
      }
   }

   if (spirv_words == NULL || spirv_word_count == 0)
      return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);

   const char *entrypoint = stage->pName ? stage->pName : "main";

   const struct spirv_to_nir_options spirv_opts = {
      .ssbo_addr_format = nir_address_format_64bit_global_32bit_offset,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .ubo_addr_format = nir_address_format_64bit_global_32bit_offset,
      .shared_addr_format = nir_address_format_32bit_offset,
      .min_ssbo_alignment = 16,
      .min_ubo_alignment = 64,
   };

   nir_shader *nir = spirv_to_nir(spirv_words, spirv_word_count,
                                  NULL, 0, mesa_stage, entrypoint,
                                  &spirv_opts, nak_nir_options(dev->nak));
   if (nir == NULL)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);

   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_lower_io_to_temporaries,
            nir_shader_get_entrypoint(nir), true, true);
   NIR_PASS(_, nir, nir_lower_io,
            nir_var_shader_in | nir_var_shader_out,
            sexos_gfx_type_size_vec4, 0);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass,
            sexos_gfx_lower_descriptors, nir_metadata_none, NULL);
   NIR_PASS(_, nir, nir_lower_explicit_io,
            nir_var_mem_ssbo | nir_var_mem_ubo,
            nir_address_format_64bit_global_32bit_offset);
   nak_preprocess_nir(nir, dev->nak);

   struct nak_fs_key fs_key;
   memset(&fs_key, 0, sizeof(fs_key));
   const struct nak_fs_key *fs_key_ptr =
      (mesa_stage == MESA_SHADER_FRAGMENT) ? &fs_key : NULL;

   struct nak_shader_bin *bin =
      nak_compile_shader(nir, false, dev->nak, 0, fs_key_ptr);
   ralloc_free(nir);
   if (bin == NULL || bin->code_size == 0 || bin->code == NULL) {
      if (bin != NULL)
         nak_shader_bin_destroy(bin);
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
   }

   *bin_out = bin;
   return VK_SUCCESS;
}

static VkResult
nvk_sexos_create_graphics_pipeline(struct nvk_sexos_device *dev,
                                   const VkGraphicsPipelineCreateInfo *ci,
                                   const VkAllocationCallbacks *pAllocator,
                                   VkPipeline *pPipeline)
{
   *pPipeline = VK_NULL_HANDLE;

   struct nak_shader_bin *vs_bin = NULL;
   struct nak_shader_bin *fs_bin = NULL;

   for (uint32_t s = 0; s < ci->stageCount; s++) {
      const VkPipelineShaderStageCreateInfo *st = &ci->pStages[s];
      VkResult res = VK_SUCCESS;
      if (st->stage == VK_SHADER_STAGE_VERTEX_BIT) {
         res = sexos_compile_gfx_stage(dev, st, MESA_SHADER_VERTEX, &vs_bin);
      } else if (st->stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
         res = sexos_compile_gfx_stage(dev, st, MESA_SHADER_FRAGMENT, &fs_bin);
      }
      if (res != VK_SUCCESS) {
         if (vs_bin != NULL)
            nak_shader_bin_destroy(vs_bin);
         if (fs_bin != NULL)
            nak_shader_bin_destroy(fs_bin);
         return res;
      }
   }

   struct nvk_sexos_pipeline *pipe =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pipe),
                       VK_OBJECT_TYPE_PIPELINE);
   if (pipe == NULL) {
      if (vs_bin != NULL)
         nak_shader_bin_destroy(vs_bin);
      if (fs_bin != NULL)
         nak_shader_bin_destroy(fs_bin);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   pipe->is_graphics = true;
   pipe->vs_bin = vs_bin;
   pipe->fs_bin = fs_bin;

   if (vs_bin != NULL && vs_bin->code_size >= sizeof(pipe->first_qword))
      memcpy(&pipe->first_qword, vs_bin->code, sizeof(pipe->first_qword));
   else if (fs_bin != NULL && fs_bin->code_size >= sizeof(pipe->first_qword))
      memcpy(&pipe->first_qword, fs_bin->code, sizeof(pipe->first_qword));

   /* Default graphics fixed-function state */
   pipe->gfx.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   pipe->gfx.polygon_mode = VK_POLYGON_MODE_FILL;
   pipe->gfx.cull_mode = VK_CULL_MODE_NONE;
   pipe->gfx.front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
   pipe->gfx.line_width = 1.0f;
   pipe->gfx.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
   pipe->gfx.depth_compare_op = VK_COMPARE_OP_LESS;

   /* Vertex input state */
   if (ci->pVertexInputState != NULL) {
      const VkPipelineVertexInputStateCreateInfo *vi = ci->pVertexInputState;
      uint32_t b_cnt = vi->vertexBindingDescriptionCount;
      if (b_cnt > NVK_SEXOS_MAX_VERTEX_BINDINGS)
         b_cnt = NVK_SEXOS_MAX_VERTEX_BINDINGS;
      pipe->gfx.vertex_binding_count = b_cnt;
      for (uint32_t i = 0; i < b_cnt; i++)
         pipe->gfx.vertex_bindings[i] = vi->pVertexBindingDescriptions[i];

      uint32_t a_cnt = vi->vertexAttributeDescriptionCount;
      if (a_cnt > NVK_SEXOS_MAX_VERTEX_ATTRS)
         a_cnt = NVK_SEXOS_MAX_VERTEX_ATTRS;
      pipe->gfx.vertex_attr_count = a_cnt;
      for (uint32_t i = 0; i < a_cnt; i++)
         pipe->gfx.vertex_attrs[i] = vi->pVertexAttributeDescriptions[i];
   }

   /* Input assembly state */
   if (ci->pInputAssemblyState != NULL) {
      pipe->gfx.topology = ci->pInputAssemblyState->topology;
      pipe->gfx.primitive_restart_enable =
         ci->pInputAssemblyState->primitiveRestartEnable == VK_TRUE;
   }

   /* Rasterization state */
   if (ci->pRasterizationState != NULL) {
      const VkPipelineRasterizationStateCreateInfo *rs = ci->pRasterizationState;
      pipe->gfx.depth_clamp_enable = rs->depthClampEnable == VK_TRUE;
      pipe->gfx.rasterizer_discard_enable = rs->rasterizerDiscardEnable == VK_TRUE;
      pipe->gfx.polygon_mode = rs->polygonMode;
      pipe->gfx.cull_mode = rs->cullMode;
      pipe->gfx.front_face = rs->frontFace;
      pipe->gfx.depth_bias_enable = rs->depthBiasEnable == VK_TRUE;
      pipe->gfx.line_width = rs->lineWidth;
   }

   /* Multisample state */
   if (ci->pMultisampleState != NULL) {
      const VkPipelineMultisampleStateCreateInfo *ms = ci->pMultisampleState;
      pipe->gfx.rasterization_samples = ms->rasterizationSamples;
      pipe->gfx.sample_shading_enable = ms->sampleShadingEnable == VK_TRUE;
      pipe->gfx.alpha_to_coverage_enable = ms->alphaToCoverageEnable == VK_TRUE;
   }

   /* Depth / stencil state */
   if (ci->pDepthStencilState != NULL) {
      const VkPipelineDepthStencilStateCreateInfo *ds = ci->pDepthStencilState;
      pipe->gfx.depth_test_enable = ds->depthTestEnable == VK_TRUE;
      pipe->gfx.depth_write_enable = ds->depthWriteEnable == VK_TRUE;
      pipe->gfx.depth_compare_op = ds->depthCompareOp;
      pipe->gfx.stencil_test_enable = ds->stencilTestEnable == VK_TRUE;
   }

   /* Color blend state */
   if (ci->pColorBlendState != NULL) {
      const VkPipelineColorBlendStateCreateInfo *cb = ci->pColorBlendState;
      pipe->gfx.logic_op_enable = cb->logicOpEnable == VK_TRUE;
      pipe->gfx.logic_op = cb->logicOp;
      uint32_t c_cnt = cb->attachmentCount;
      if (c_cnt > NVK_SEXOS_MAX_COLOR_ATTACHMENTS)
         c_cnt = NVK_SEXOS_MAX_COLOR_ATTACHMENTS;
      pipe->gfx.color_blend_attachment_count = c_cnt;
      for (uint32_t i = 0; i < c_cnt; i++)
         pipe->gfx.color_blend_attachments[i] = cb->pAttachments[i];
      for (uint32_t i = 0; i < 4u; i++)
         pipe->gfx.blend_constants[i] = cb->blendConstants[i];
   }

   *pPipeline = nvk_sexos_pipeline_to_handle(pipe);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateGraphicsPipelines(VkDevice _device,
                            VkPipelineCache pipelineCache,
                            uint32_t createInfoCount,
                            const VkGraphicsPipelineCreateInfo *pCreateInfos,
                            const VkAllocationCallbacks *pAllocator,
                            VkPipeline *pPipelines)
{
   (void)pipelineCache;
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VkResult first_error_or_success = VK_SUCCESS;

   for (uint32_t i = 0; i < createInfoCount; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      VkResult res = nvk_sexos_create_graphics_pipeline(dev, &pCreateInfos[i],
                                                        pAllocator,
                                                        &pPipelines[i]);
      if (res != VK_SUCCESS && first_error_or_success == VK_SUCCESS)
         first_error_or_success = res;
   }

   return first_error_or_success;
}

/* -------------------------------------------------------------------------
 * Ampere 0xC797 3D Dynamic State & Indexed Draw Commands
 * ------------------------------------------------------------------------- */

static uint32_t
sexos_vk_topology_to_hw(VkPrimitiveTopology topo)
{
   switch (topo) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:     return 0u;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:      return 1u;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:     return 3u;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:  return 4u;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: return 5u;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:   return 6u;
   default:                                   return 4u;
   }
}

static uint32_t
sexos_vk_compare_op_to_hw(VkCompareOp op)
{
   return UINT32_C(0x200) | ((uint32_t)sexos_vk_compare_op_to_tsc(op) & 0x7u);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdBindVertexBuffers2(VkCommandBuffer commandBuffer,
                          uint32_t firstBinding,
                          uint32_t bindingCount,
                          const VkBuffer *pBuffers,
                          const VkDeviceSize *pOffsets,
                          const VkDeviceSize *pSizes,
                          const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(nvk_sexos_cmd_buffer, cmd, commandBuffer);
   cmd->has_3d_cmds = true;

   for (uint32_t i = 0; i < bindingCount; i++) {
      const uint32_t b = firstBinding + i;
      if (b >= NVK_SEXOS_MAX_VERTEX_BINDINGS)
         break;

      VK_FROM_HANDLE(nvk_sexos_buffer, buf, pBuffers[i]);
      const uint64_t offset = pOffsets ? pOffsets[i] : 0u;
      const uint64_t va = (buf != NULL) ? (buf->addr + offset) : 0u;
      uint64_t size = 0u;
      if (buf != NULL) {
         if (pSizes != NULL && pSizes[i] != VK_WHOLE_SIZE)
            size = pSizes[i];
         else if (buf->vk.size > offset)
            size = buf->vk.size - offset;
      }
      const uint32_t stride =
         (pStrides != NULL) ? (uint32_t)pStrides[i] : cmd->vertex_buffers[b].stride;

      cmd->vertex_buffers[b] = (struct nvk_sexos_vertex_binding_state) {
         .bound = (buf != NULL),
         .addr = va,
         .size = size,
         .stride = stride,
      };

      const uint64_t limit = (size > 0) ? (va + size - 1u) : va;

      /* NV9097_SET_VERTEX_STREAM_A_FORMAT(b) + LOCATION_A/B */
      nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                               0x1c00u + b * 0x10u, 3u));
      nvk_sexos_push_3d_word(cmd, (stride & 0xfffu) | (buf != NULL ? (UINT32_C(1) << 12) : 0u));
      nvk_sexos_push_3d_word(cmd, (uint32_t)(va >> 32));
      nvk_sexos_push_3d_word(cmd, (uint32_t)(va & UINT32_MAX));

      /* NV9097_SET_VERTEX_STREAM_LIMIT_A_A/B(b) */
      nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                               0x1f00u + b * 0x08u, 2u));
      nvk_sexos_push_3d_word(cmd, (uint32_t)(limit >> 32));
      nvk_sexos_push_3d_word(cmd, (uint32_t)(limit & UINT32_MAX));
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdBindIndexBuffer(VkCommandBuffer commandBuffer,
                       VkBuffer _buffer,
                       VkDeviceSize offset,
                       VkIndexType indexType)
{
   VK_FROM_HANDLE(nvk_sexos_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(nvk_sexos_buffer, buf, _buffer);

   cmd->has_3d_cmds = true;
   cmd->index_buffer_bound = (buf != NULL);
   cmd->index_buffer_va = (buf != NULL) ? (buf->addr + offset) : 0u;
   cmd->index_type = indexType;

   const uint64_t va = cmd->index_buffer_va;
   const uint64_t size =
      (buf != NULL && buf->vk.size > offset) ? (buf->vk.size - offset) : 0u;
   const uint64_t limit = (size > 0) ? (va + size - 1u) : va;

   uint32_t hw_size = 2u; /* UINT32 = 4B */
   if (indexType == VK_INDEX_TYPE_UINT16)
      hw_size = 1u;
   else if (indexType == VK_INDEX_TYPE_UINT8_KHR)
      hw_size = 0u;

   /* NV9097_SET_INDEX_BUFFER_A..E (0x17c8..0x17d8) */
   nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                            0x17c8u, 5u));
   nvk_sexos_push_3d_word(cmd, (uint32_t)(va >> 32));
   nvk_sexos_push_3d_word(cmd, (uint32_t)(va & UINT32_MAX));
   nvk_sexos_push_3d_word(cmd, (uint32_t)(limit >> 32));
   nvk_sexos_push_3d_word(cmd, (uint32_t)(limit & UINT32_MAX));
   nvk_sexos_push_3d_word(cmd, hw_size);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdSetViewportWithCount(VkCommandBuffer commandBuffer,
                            uint32_t viewportCount,
                            const VkViewport *pViewports)
{
   VK_FROM_HANDLE(nvk_sexos_cmd_buffer, cmd, commandBuffer);
   cmd->has_3d_cmds = true;

   uint32_t count = viewportCount;
   if (count > NVK_SEXOS_MAX_VIEWPORTS)
      count = NVK_SEXOS_MAX_VIEWPORTS;
   cmd->viewport_count = count;

   for (uint32_t v = 0; v < count; v++) {
      const VkViewport *vp = &pViewports[v];
      cmd->viewports[v] = *vp;

      const float scale_x = vp->width * 0.5f;
      const float scale_y = vp->height * 0.5f;
      const float scale_z = vp->maxDepth - vp->minDepth;
      const float off_x = vp->x + scale_x;
      const float off_y = vp->y + scale_y;
      const float off_z = vp->minDepth;

      /* NV9097_SET_VIEWPORT_SCALE_X..Z + OFFSET_X..Z (0x0a00 + v * 0x20) */
      nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                               0x0a00u + v * 0x20u, 6u));
      nvk_sexos_push_3d_word(cmd, amp_float_to_u32(scale_x));
      nvk_sexos_push_3d_word(cmd, amp_float_to_u32(scale_y));
      nvk_sexos_push_3d_word(cmd, amp_float_to_u32(scale_z));
      nvk_sexos_push_3d_word(cmd, amp_float_to_u32(off_x));
      nvk_sexos_push_3d_word(cmd, amp_float_to_u32(off_y));
      nvk_sexos_push_3d_word(cmd, amp_float_to_u32(off_z));

      /* NV9097_SET_VIEWPORT_CLIP_HORIZONTAL..MAX_Z (0x0c00 + v * 0x10) */
      const uint32_t cx = (vp->x > 0.0f ? (uint32_t)vp->x : 0u) & 0xffffu;
      const uint32_t cy = (vp->y > 0.0f ? (uint32_t)vp->y : 0u) & 0xffffu;
      const float abs_w = vp->width < 0.0f ? -vp->width : vp->width;
      const float abs_h = vp->height < 0.0f ? -vp->height : vp->height;
      const uint32_t cw = (uint32_t)abs_w & 0xffffu;
      const uint32_t ch = (uint32_t)abs_h & 0xffffu;
      const float min_z = vp->minDepth < vp->maxDepth ? vp->minDepth : vp->maxDepth;
      const float max_z = vp->minDepth < vp->maxDepth ? vp->maxDepth : vp->minDepth;

      nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                               0x0c00u + v * 0x10u, 4u));
      nvk_sexos_push_3d_word(cmd, cx | (cw << 16));
      nvk_sexos_push_3d_word(cmd, cy | (ch << 16));
      nvk_sexos_push_3d_word(cmd, amp_float_to_u32(min_z));
      nvk_sexos_push_3d_word(cmd, amp_float_to_u32(max_z));
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdSetScissorWithCount(VkCommandBuffer commandBuffer,
                           uint32_t scissorCount,
                           const VkRect2D *pScissors)
{
   VK_FROM_HANDLE(nvk_sexos_cmd_buffer, cmd, commandBuffer);
   cmd->has_3d_cmds = true;

   uint32_t count = scissorCount;
   if (count > NVK_SEXOS_MAX_VIEWPORTS)
      count = NVK_SEXOS_MAX_VIEWPORTS;
   cmd->scissor_count = count;

   for (uint32_t s = 0; s < count; s++) {
      const VkRect2D *sc = &pScissors[s];
      cmd->scissors[s] = *sc;

      const uint32_t xmin = (sc->offset.x > 0 ? (uint32_t)sc->offset.x : 0u) & 0xffffu;
      const uint32_t ymin = (sc->offset.y > 0 ? (uint32_t)sc->offset.y : 0u) & 0xffffu;
      const uint32_t xmax = (xmin + sc->extent.width) & 0xffffu;
      const uint32_t ymax = (ymin + sc->extent.height) & 0xffffu;

      /* NV9097_SET_SCISSOR_ENABLE + HORIZONTAL + VERTICAL (0x0e00 + s * 0x10) */
      nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                               0x0e00u + s * 0x10u, 3u));
      nvk_sexos_push_3d_word(cmd, 1u);
      nvk_sexos_push_3d_word(cmd, xmin | (xmax << 16));
      nvk_sexos_push_3d_word(cmd, ymin | (ymax << 16));
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdDrawIndexed(VkCommandBuffer commandBuffer,
                   uint32_t indexCount,
                   uint32_t instanceCount,
                   uint32_t firstIndex,
                   int32_t vertexOffset,
                   uint32_t firstInstance)
{
   VK_FROM_HANDLE(nvk_sexos_cmd_buffer, cmd, commandBuffer);
   cmd->has_3d_cmds = true;
   cmd->draw_count++;

   uint32_t topology = 4u; /* TRIANGLES */
   if (cmd->bound_graphics != NULL && cmd->bound_graphics->is_graphics) {
      const struct nvk_sexos_graphics_state *g = &cmd->bound_graphics->gfx;
      topology = sexos_vk_topology_to_hw(g->topology);

      /* NV9097_SET_CULL_FACE_ENABLE (0x1918), FRONT_FACE (0x191c), CULL_FACE (0x1920) */
      nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                               0x1918u, 3u));
      nvk_sexos_push_3d_word(cmd, g->cull_mode != VK_CULL_MODE_NONE ? 1u : 0u);
      nvk_sexos_push_3d_word(cmd, g->front_face == VK_FRONT_FACE_CLOCKWISE
                                     ? UINT32_C(0x0900)
                                     : UINT32_C(0x0901));
      nvk_sexos_push_3d_word(cmd, g->cull_mode == VK_CULL_MODE_FRONT_BIT
                                     ? UINT32_C(0x0404)
                                     : UINT32_C(0x0405));

      /* NV9097_SET_DEPTH_TEST_ENABLE (0x12cc), DEPTH_WRITE (0x12c8), DEPTH_FUNC (0x130c) */
      nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                               0x12c8u, 2u));
      nvk_sexos_push_3d_word(cmd, g->depth_write_enable ? 1u : 0u);
      nvk_sexos_push_3d_word(cmd, g->depth_test_enable ? 1u : 0u);
      nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                               0x130cu, 1u));
      nvk_sexos_push_3d_word(cmd, sexos_vk_compare_op_to_hw(g->depth_compare_op));
   }

   /* NV9097_SET_GLOBAL_BASE_VERTEX_INDEX (0x114c) + BASE_INSTANCE_INDEX (0x1150) */
   nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                            0x114cu, 2u));
   nvk_sexos_push_3d_word(cmd, (uint32_t)vertexOffset);
   nvk_sexos_push_3d_word(cmd, firstInstance);

   /* Per-instance Ampere 0xC797 indexed draw sequence */
   const uint32_t instances = instanceCount ? instanceCount : 1u;
   for (uint32_t inst = 0; inst < instances; inst++) {
      nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_IMMD, NVK_SUBC_3D,
                                               0x1618u, topology));
      nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                               0x17dcu, 2u));
      nvk_sexos_push_3d_word(cmd, firstIndex);
      nvk_sexos_push_3d_word(cmd, indexCount);
      nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_IMMD, NVK_SUBC_3D,
                                               0x1614u, 0u));
   }
}

#endif /* !SEXOS_GRAPHICS_HOST_TEST */
