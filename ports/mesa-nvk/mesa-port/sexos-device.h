// SPDX-License-Identifier: MIT
#ifndef SEXOS_DEVICE_H
#define SEXOS_DEVICE_H

#include "nak.h"
#include "nvkmd/nvkmd.h"
#include "sexos-physical-device.h"
#include "vk_buffer.h"
#include "vk_command_buffer.h"
#include "vk_device.h"
#include "vk_device_memory.h"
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

struct nvk_sexos_pipeline {
   struct vk_object_base base;
   struct nak_shader_bin *bin;
   uint32_t qmd[64];
   uint64_t first_qword;
};

struct nvk_sexos_cmd_buffer {
   struct vk_command_buffer vk;
   struct nvk_sexos_pipeline *bound_compute;
   bool has_dispatch;
   uint32_t dispatch_groups[3];
};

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
