// SPDX-License-Identifier: MIT
#ifndef SEXOS_DEVICE_H
#define SEXOS_DEVICE_H

#include "nak.h"
#include "nvkmd/nvkmd.h"
#include "sexos-physical-device.h"
#include "vk_buffer.h"
#include "vk_command_buffer.h"
#include "vk_descriptor_set_layout.h"
#include "vk_device.h"
#include "vk_device_memory.h"
#include "vk_image.h"
#include "vk_queue.h"

#include <stdbool.h>
#include <stdint.h>

#define NVK_SEXOS_FIXTURE_VA            UINT64_C(0x00700000)
#define NVK_SEXOS_FIXTURE_SHADER_OFF    UINT64_C(0x000)
#define NVK_SEXOS_FIXTURE_QMD_OFF       UINT64_C(0x400)
#define NVK_SEXOS_FIXTURE_CBUF1_OFF     UINT64_C(0x800)
#define NVK_SEXOS_FIXTURE_SSBO_OFF      UINT64_C(0xc00)
#define NVK_SEXOS_FIXTURE_SEM_OFF       UINT64_C(0xd00)
#define NVK_SEXOS_FIXTURE_PUSH_OFF      UINT64_C(0xe00)
#define NVK_SEXOS_FIXTURE_INPUT_WORD    UINT32_C(0xa5a55a59)
#define NVK_SEXOS_FIXTURE_OUTPUT_WORD   UINT32_C(0xa5a55a5a)
#define NVK_SEXOS_FIXTURE_EXPECTED_WORD UINT32_C(0x5ec00001)

#define NVK_SEXOS_MAX_SETS              8u
#define NVK_SEXOS_MAX_BINDINGS_PER_SET  16u
#define NVK_SEXOS_MAX_COLOR_ATTACHMENTS 8u
#define NVK_SEXOS_MAX_VERTEX_BINDINGS   16u
#define NVK_SEXOS_MAX_VERTEX_ATTRS      32u
#define NVK_SEXOS_MAX_VIEWPORTS         16u
#define NVK_SEXOS_MAX_PUSH_3D_WORDS     1024u

/* Ampere subchannels, pushbuffer headers, and hardware class IDs */
#define NVK_SUBC_3D                     UINT32_C(0)
#define NVK_SUBC_COMPUTE                UINT32_C(1)
#define NVK_AMPERE_3D_B                 UINT32_C(0xc797)
#define NVK_AMPERE_COMPUTE_B            UINT32_C(0xc7c0)

#define NVK_PUSH_HDR(sec_op, subc, method, count) \
   (((uint32_t)(sec_op) << 29) | ((uint32_t)(count) << 16) | \
    ((uint32_t)(subc) << 13) | ((uint32_t)(method) >> 2))

#define NVK_SEC_OP_INC                  UINT32_C(1)
#define NVK_SEC_OP_IMMD                 UINT32_C(4)

struct nvk_sexos_queue {
   struct vk_queue vk;
};

struct nvk_sexos_device_memory {
   struct vk_device_memory vk;
   struct nvkmd_mem *mem;
   struct nvkmd_va *va;
   void *cpu_map;
   bool bound;
   bool is_fixture;
};

struct nvk_sexos_buffer {
   struct vk_buffer vk;
   struct nvk_sexos_device_memory *mem;
   uint64_t addr;
};

struct nvk_sexos_image {
   struct vk_image vk;
   struct nvk_sexos_device_memory *mem;
   struct nvkmd_mem *owned_mem;
   struct nvkmd_va *owned_va;
   uint64_t addr;
   uint32_t stride_bytes;
   uint64_t size_bytes;
   uint64_t layer_stride_bytes;
   uint32_t bpp;
   uint8_t gob_height_log2;
   uint8_t gob_depth_log2;
   bool is_block_linear;
   bool is_swapchain;
};

struct nvk_sexos_image_view {
   struct vk_object_base base;
   struct nvk_sexos_image *image;
   VkImageViewType view_type;
   VkFormat format;
   VkImageSubresourceRange subresource_range;
   uint32_t tic[8];
};

struct nvk_sexos_descriptor_binding {
   uint32_t binding;
   VkDescriptorType type;
   uint32_t count;
   VkShaderStageFlags stage_flags;
};

struct nvk_sexos_descriptor_set_layout {
   struct vk_descriptor_set_layout vk;
   uint32_t binding_count;
   struct nvk_sexos_descriptor_binding bindings[NVK_SEXOS_MAX_BINDINGS_PER_SET];
};

struct nvk_sexos_descriptor_pool {
   struct vk_object_base base;
   uint32_t max_sets;
   uint32_t allocated_sets;
};

struct nvk_sexos_descriptor_slot {
   bool valid;
   VkDescriptorType type;
   uint64_t buffer_va;
   uint64_t buffer_range;
   bool has_tic;
   bool has_tsc;
   uint32_t tic[8];
   uint32_t tsc[8];
};

struct nvk_sexos_descriptor_set {
   struct vk_object_base base;
   struct nvk_sexos_descriptor_pool *pool;
   struct nvk_sexos_descriptor_set_layout *layout;
   struct nvk_sexos_descriptor_slot slots[NVK_SEXOS_MAX_BINDINGS_PER_SET];
};

struct nvk_sexos_graphics_state {
   /* Vertex input */
   uint32_t vertex_binding_count;
   VkVertexInputBindingDescription vertex_bindings[NVK_SEXOS_MAX_VERTEX_BINDINGS];
   uint32_t vertex_attr_count;
   VkVertexInputAttributeDescription vertex_attrs[NVK_SEXOS_MAX_VERTEX_ATTRS];

   /* Input assembly */
   VkPrimitiveTopology topology;
   bool primitive_restart_enable;

   /* Rasterization */
   bool depth_clamp_enable;
   bool rasterizer_discard_enable;
   VkPolygonMode polygon_mode;
   VkCullModeFlags cull_mode;
   VkFrontFace front_face;
   bool depth_bias_enable;
   float line_width;

   /* Multisample */
   VkSampleCountFlagBits rasterization_samples;
   bool sample_shading_enable;
   bool alpha_to_coverage_enable;

   /* Depth / stencil */
   bool depth_test_enable;
   bool depth_write_enable;
   VkCompareOp depth_compare_op;
   bool stencil_test_enable;

   /* Color blend */
   bool logic_op_enable;
   VkLogicOp logic_op;
   uint32_t color_blend_attachment_count;
   VkPipelineColorBlendAttachmentState color_blend_attachments[NVK_SEXOS_MAX_COLOR_ATTACHMENTS];
   float blend_constants[4];
};

struct nvk_sexos_pipeline {
   struct vk_object_base base;
   bool is_graphics;
   struct nak_shader_bin *bin;
   struct nak_shader_bin *vs_bin;
   struct nak_shader_bin *fs_bin;
   struct nvk_sexos_graphics_state gfx;
   uint32_t qmd[64];
   uint64_t first_qword;
};

struct nvk_sexos_vertex_binding_state {
   bool bound;
   uint64_t addr;
   uint64_t size;
   uint32_t stride;
};

struct nvk_sexos_cmd_buffer {
   struct vk_command_buffer vk;
   struct nvk_sexos_pipeline *bound_compute;
   struct nvk_sexos_pipeline *bound_graphics;
   struct nvk_sexos_descriptor_set *bound_compute_sets[NVK_SEXOS_MAX_SETS];
   struct nvk_sexos_descriptor_set *bound_graphics_sets[NVK_SEXOS_MAX_SETS];
   uint32_t compute_dynamic_offsets[NVK_SEXOS_MAX_SETS][NVK_SEXOS_MAX_BINDINGS_PER_SET];
   bool has_dispatch;
   uint32_t dispatch_groups[3];

   /* Ampere 0xC797 3D dynamic rendering, pipeline & draw state */
   bool in_rendering;
   bool has_3d_cmds;
   VkRect2D render_area;
   uint32_t color_attachment_count;
   struct nvk_sexos_image_view *color_attachments[NVK_SEXOS_MAX_COLOR_ATTACHMENTS];
   VkClearColorValue clear_colors[NVK_SEXOS_MAX_COLOR_ATTACHMENTS];
   bool clear_color_enabled[NVK_SEXOS_MAX_COLOR_ATTACHMENTS];
   struct nvk_sexos_vertex_binding_state vertex_buffers[NVK_SEXOS_MAX_VERTEX_BINDINGS];
   bool index_buffer_bound;
   uint64_t index_buffer_va;
   VkIndexType index_type;
   uint32_t viewport_count;
   VkViewport viewports[NVK_SEXOS_MAX_VIEWPORTS];
   uint32_t scissor_count;
   VkRect2D scissors[NVK_SEXOS_MAX_VIEWPORTS];
   uint32_t draw_count;
   uint32_t push_3d_count;
   uint32_t push_3d[NVK_SEXOS_MAX_PUSH_3D_WORDS];
};

static inline void
nvk_sexos_push_3d_word(struct nvk_sexos_cmd_buffer *cmd, uint32_t word)
{
   if (cmd->push_3d_count < NVK_SEXOS_MAX_PUSH_3D_WORDS)
      cmd->push_3d[cmd->push_3d_count++] = word;
}

struct nvk_sexos_device {
   struct vk_device vk;
   struct nvkmd_dev *nvkmd;
   struct nvkmd_ctx *compute_ctx;
   struct nak_compiler *nak;
   struct nvk_sexos_queue queue;
   bool glsl_types_inited;
   bool fixture_va_used;
   struct nvk_sexos_device_memory *fixture_mem;
};

VK_DEFINE_HANDLE_CASTS(nvk_sexos_device, vk.base, VkDevice,
                       VK_OBJECT_TYPE_DEVICE)
VK_DEFINE_HANDLE_CASTS(nvk_sexos_queue, vk.base, VkQueue,
                       VK_OBJECT_TYPE_QUEUE)
VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_sexos_device_memory, vk.base, VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)
VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_sexos_buffer, vk.base, VkBuffer,
                               VK_OBJECT_TYPE_BUFFER)
VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_sexos_image, vk.base, VkImage,
                               VK_OBJECT_TYPE_IMAGE)
VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_sexos_image_view, base, VkImageView,
                               VK_OBJECT_TYPE_IMAGE_VIEW)
VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_sexos_descriptor_set_layout, vk.base,
                               VkDescriptorSetLayout,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT)
VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_sexos_descriptor_pool, base,
                               VkDescriptorPool,
                               VK_OBJECT_TYPE_DESCRIPTOR_POOL)
VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_sexos_descriptor_set, base,
                               VkDescriptorSet,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET)
VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_sexos_pipeline, base, VkPipeline,
                               VK_OBJECT_TYPE_PIPELINE)
VK_DEFINE_HANDLE_CASTS(nvk_sexos_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

struct nvk_sexos_pipeline_stats {
   uint8_t sm;
   uint32_t code_size;
   uint32_t num_instrs;
   uint8_t num_gprs;
   uint64_t first_qword;
   uint32_t qmd_dw0;
};

bool nvk_sexos_pipeline_get_stats(VkPipeline pipeline,
                                  struct nvk_sexos_pipeline_stats *out);

#endif
