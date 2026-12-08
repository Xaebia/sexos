// SPDX-License-Identifier: MIT
#ifndef SEXOS_GRAPHICS_H
#define SEXOS_GRAPHICS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* -------------------------------------------------------------------------
 * Ampere (GA104 / 0xC797) GOB / Block-Linear GDDR6 Tiling Calculator
 *
 * Maxwell through Ampere hardware uses 64B x 8-row GOBs (512 bytes per GOB).
 * A standard maximum 2D tile block is 16 GOBs tall (16 x 8 x 64B = 8 KiB).
 * ------------------------------------------------------------------------- */

#define NVK_AMP_GOB_WIDTH_B            UINT32_C(64)
#define NVK_AMP_GOB_HEIGHT             UINT32_C(8)
#define NVK_AMP_GOB_DEPTH              UINT32_C(1)
#define NVK_AMP_GOB_SIZE_B             UINT32_C(512)
#define NVK_AMP_MAX_GOB_HEIGHT_LOG2    UINT8_C(4) /* 16 GOBs = 128 rows */
#define NVK_AMP_MAX_GOB_DEPTH_LOG2     UINT8_C(4) /* 16 slices */
#define NVK_AMP_MAX_MIP_LEVELS         UINT32_C(16)
#define NVK_AMP_LINEAR_PITCH_ALIGN     UINT32_C(256)
#define NVK_AMP_GDDR6_PAGE_ALIGN       UINT64_C(4096)

enum nvk_amp_image_dim {
   NVK_AMP_DIM_1D         = 0,
   NVK_AMP_DIM_2D         = 1,
   NVK_AMP_DIM_3D         = 2,
   NVK_AMP_DIM_CUBE       = 3,
   NVK_AMP_DIM_1D_ARRAY   = 4,
   NVK_AMP_DIM_2D_ARRAY   = 5,
   NVK_AMP_DIM_CUBE_ARRAY = 8,
};

struct nvk_amp_mip_level {
   uint32_t width;
   uint32_t height;
   uint32_t depth;
   uint32_t pitch_bytes;
   uint32_t aligned_height;
   uint32_t aligned_depth;
   uint8_t gob_height_log2;
   uint8_t gob_depth_log2;
   uint64_t offset_bytes;
   uint64_t size_bytes;
};

struct nvk_amp_tiling_layout {
   bool block_linear;
   enum nvk_amp_image_dim dim;
   uint32_t bpp;
   uint32_t width;
   uint32_t height;
   uint32_t depth;
   uint32_t mip_levels;
   uint32_t array_layers;
   uint8_t gob_height_log2;
   uint8_t gob_depth_log2;
   uint32_t pitch_bytes;
   uint64_t layer_stride_bytes;
   uint64_t total_size_bytes;
   struct nvk_amp_mip_level levels[NVK_AMP_MAX_MIP_LEVELS];
};

uint8_t nvk_amp_choose_gob_height_log2(uint32_t height);
uint8_t nvk_amp_choose_gob_depth_log2(uint32_t depth);

bool nvk_amp_calc_tiling_layout(bool block_linear,
                                enum nvk_amp_image_dim dim,
                                uint32_t bpp,
                                uint32_t width,
                                uint32_t height,
                                uint32_t depth,
                                uint32_t mip_levels,
                                uint32_t array_layers,
                                struct nvk_amp_tiling_layout *out);

uint64_t nvk_amp_subresource_offset(const struct nvk_amp_tiling_layout *layout,
                                    uint32_t mip_level,
                                    uint32_t array_layer);

/* -------------------------------------------------------------------------
 * Ampere TIC (Texture Image Control, 8 x u32 = 32 B) Descriptor Encoder
 * Matches NVB097_TEXHEAD_V2 (Block-Linear and Pitch-Linear variants).
 * ------------------------------------------------------------------------- */

#define NVK_AMP_TIC_WORDS              8u
#define NVK_AMP_TSC_WORDS              8u

/* TIC Word 0 component data types */
#define NVK_AMP_TIC_TYPE_SNORM         UINT32_C(1)
#define NVK_AMP_TIC_TYPE_UNORM         UINT32_C(2)
#define NVK_AMP_TIC_TYPE_SINT          UINT32_C(3)
#define NVK_AMP_TIC_TYPE_UINT          UINT32_C(4)
#define NVK_AMP_TIC_TYPE_FLOAT         UINT32_C(7)

/* TIC Word 0 component swizzle sources */
#define NVK_AMP_TIC_SRC_ZERO           UINT32_C(0)
#define NVK_AMP_TIC_SRC_R              UINT32_C(2)
#define NVK_AMP_TIC_SRC_G              UINT32_C(3)
#define NVK_AMP_TIC_SRC_B              UINT32_C(4)
#define NVK_AMP_TIC_SRC_A              UINT32_C(5)
#define NVK_AMP_TIC_SRC_ONE_INT        UINT32_C(6)
#define NVK_AMP_TIC_SRC_ONE_FLOAT      UINT32_C(7)

/* TIC Word 2 header version */
#define NVK_AMP_TIC_HDR_1D_BUFFER      UINT32_C(0)
#define NVK_AMP_TIC_HDR_PITCH          UINT32_C(1)
#define NVK_AMP_TIC_HDR_BLOCKLINEAR    UINT32_C(2)

/* TIC Word 0 hardware component size codes */
#define NVK_AMP_TIC_CSZ_R32G32B32A32   UINT32_C(0x04)
#define NVK_AMP_TIC_CSZ_R16G16B16A16   UINT32_C(0x0c)
#define NVK_AMP_TIC_CSZ_R32            UINT32_C(0x20)
#define NVK_AMP_TIC_CSZ_A2B10G10R10    UINT32_C(0x26)
#define NVK_AMP_TIC_CSZ_R8G8B8A8       UINT32_C(0x28)
#define NVK_AMP_TIC_CSZ_Z24S8          UINT32_C(0x29)
#define NVK_AMP_TIC_CSZ_R8G8           UINT32_C(0x34)
#define NVK_AMP_TIC_CSZ_R16            UINT32_C(0x35)
#define NVK_AMP_TIC_CSZ_R8             UINT32_C(0x3f)

enum nvk_amp_tic_format {
   NVK_AMP_TIC_FMT_R8_UNORM = 0,
   NVK_AMP_TIC_FMT_R8G8_UNORM,
   NVK_AMP_TIC_FMT_R8G8B8A8_UNORM,
   NVK_AMP_TIC_FMT_R8G8B8A8_SRGB,
   NVK_AMP_TIC_FMT_B8G8R8A8_UNORM,
   NVK_AMP_TIC_FMT_B8G8R8A8_SRGB,
   NVK_AMP_TIC_FMT_A2B10G10R10_UNORM,
   NVK_AMP_TIC_FMT_R16G16B16A16_SFLOAT,
   NVK_AMP_TIC_FMT_R32G32B32A32_SFLOAT,
   NVK_AMP_TIC_FMT_R32_SFLOAT,
   NVK_AMP_TIC_FMT_D16_UNORM,
   NVK_AMP_TIC_FMT_D32_SFLOAT,
   NVK_AMP_TIC_FMT_D24_UNORM_S8_UINT,
};

struct nvk_amp_tic_desc {
   uint64_t base_va;
   enum nvk_amp_tic_format format;
   enum nvk_amp_image_dim dim;
   bool block_linear;
   uint32_t width;
   uint32_t height;
   uint32_t depth;
   uint32_t array_layers;
   uint32_t pitch_bytes;
   uint8_t gob_height_log2;
   uint8_t gob_depth_log2;
   uint8_t base_mip_level;
   uint8_t mip_level_count;
   uint8_t total_mip_levels;
   uint8_t samples;
   bool normalized_coords;
};

void nvk_amp_encode_tic(const struct nvk_amp_tic_desc *desc,
                        uint32_t tic_out[NVK_AMP_TIC_WORDS]);

/* -------------------------------------------------------------------------
 * Ampere TSC (Texture Sampler Control, 8 x u32 = 32 B) Descriptor Encoder
 * Matches NV9097_TEXSAMP.
 * ------------------------------------------------------------------------- */

enum nvk_amp_tsc_filter {
   NVK_AMP_TSC_FILTER_NEAREST = 1,
   NVK_AMP_TSC_FILTER_LINEAR  = 2,
};

enum nvk_amp_tsc_mip_filter {
   NVK_AMP_TSC_MIP_NONE    = 1,
   NVK_AMP_TSC_MIP_NEAREST = 2,
   NVK_AMP_TSC_MIP_LINEAR  = 3,
};

enum nvk_amp_tsc_address_mode {
   NVK_AMP_TSC_ADDR_WRAP                     = 0,
   NVK_AMP_TSC_ADDR_MIRROR                   = 1,
   NVK_AMP_TSC_ADDR_CLAMP_TO_EDGE            = 2,
   NVK_AMP_TSC_ADDR_BORDER                   = 3,
   NVK_AMP_TSC_ADDR_MIRROR_ONCE_CLAMP_TO_EDGE = 5,
};

enum nvk_amp_tsc_compare_op {
   NVK_AMP_TSC_CMP_NEVER    = 0,
   NVK_AMP_TSC_CMP_LESS     = 1,
   NVK_AMP_TSC_CMP_EQUAL    = 2,
   NVK_AMP_TSC_CMP_LEQUAL   = 3,
   NVK_AMP_TSC_CMP_GREATER  = 4,
   NVK_AMP_TSC_CMP_NOTEQUAL = 5,
   NVK_AMP_TSC_CMP_GEQUAL   = 6,
   NVK_AMP_TSC_CMP_ALWAYS   = 7,
};

struct nvk_amp_tsc_desc {
   enum nvk_amp_tsc_filter mag_filter;
   enum nvk_amp_tsc_filter min_filter;
   enum nvk_amp_tsc_mip_filter mip_filter;
   enum nvk_amp_tsc_address_mode addr_u;
   enum nvk_amp_tsc_address_mode addr_v;
   enum nvk_amp_tsc_address_mode addr_w;
   bool anisotropy_enable;
   float max_anisotropy;
   bool compare_enable;
   enum nvk_amp_tsc_compare_op compare_op;
   float mip_lod_bias;
   float min_lod;
   float max_lod;
   bool unnormalized_coords;
   uint32_t border_color_rgba[4];
};

uint32_t nvk_amp_encode_anisotropy(bool enable, float max_anisotropy);

void nvk_amp_encode_tsc(const struct nvk_amp_tsc_desc *desc,
                        uint32_t tsc_out[NVK_AMP_TSC_WORDS]);

/* -------------------------------------------------------------------------
 * Mesa / Vulkan 1.3 Graphics State & Sampler Types (target build only)
 * ------------------------------------------------------------------------- */

#ifndef SEXOS_GRAPHICS_HOST_TEST

#include "sexos-device.h"

struct nvk_sexos_sampler {
   struct vk_object_base base;
   struct nvk_amp_tsc_desc desc;
   uint32_t tsc[NVK_AMP_TSC_WORDS];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_sexos_sampler, base, VkSampler,
                               VK_OBJECT_TYPE_SAMPLER)

uint32_t nvk_sexos_vk_format_bpp(VkFormat format);
enum nvk_amp_tic_format nvk_sexos_vk_format_to_tic(VkFormat format);
enum nvk_amp_image_dim nvk_sexos_vk_image_type_to_dim(VkImageType type,
                                                      VkImageCreateFlags flags,
                                                      uint32_t array_layers);
enum nvk_amp_image_dim nvk_sexos_vk_view_type_to_dim(VkImageViewType view_type);
void nvk_sexos_image_view_encode_tic(const struct nvk_sexos_image_view *view,
                                     uint32_t tic_out[NVK_AMP_TIC_WORDS]);

#endif /* !SEXOS_GRAPHICS_HOST_TEST */

#endif /* SEXOS_GRAPHICS_H */
