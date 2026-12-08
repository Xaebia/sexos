// SPDX-License-Identifier: MIT
#include "sexos-device.h"
#include "sexos-graphics.h"

#include "nvk_entrypoints.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_math.h"
#include "vk_alloc.h"
#include "vk_command_pool.h"
#include "vk_log.h"
#include "vk_shader_module.h"
#include "vk_util.h"

#include <string.h>

static inline struct nvk_sexos_physical_device *
nvk_sexos_device_physical(const struct nvk_sexos_device *dev)
{
   return container_of(dev->vk.physical, struct nvk_sexos_physical_device, vk);
}

/* -------------------------------------------------------------------------
 * Command buffer ops (used by Mesa vk_common command pool)
 * ------------------------------------------------------------------------- */

static VkResult
nvk_sexos_cmd_buffer_create(struct vk_command_pool *pool,
                            VkCommandBufferLevel level,
                            struct vk_command_buffer **cmd_buffer_out)
{
   struct nvk_sexos_cmd_buffer *cmd =
      vk_zalloc(&pool->alloc, sizeof(*cmd), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (cmd == NULL)
      return vk_error(pool, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = vk_command_buffer_init(pool, &cmd->vk,
                                            pool->command_buffer_ops, level);
   if (result != VK_SUCCESS) {
      vk_free(&pool->alloc, cmd);
      return result;
   }

   *cmd_buffer_out = &cmd->vk;
   return VK_SUCCESS;
}

static void
nvk_sexos_cmd_buffer_reset(struct vk_command_buffer *vk_cmd,
                           VkCommandBufferResetFlags flags)
{
   (void)flags;
   struct nvk_sexos_cmd_buffer *cmd =
      container_of(vk_cmd, struct nvk_sexos_cmd_buffer, vk);

   vk_command_buffer_reset(&cmd->vk);
   cmd->bound_compute = NULL;
   cmd->bound_graphics = NULL;
   memset(cmd->bound_compute_sets, 0, sizeof(cmd->bound_compute_sets));
   memset(cmd->bound_graphics_sets, 0, sizeof(cmd->bound_graphics_sets));
   memset(cmd->compute_dynamic_offsets, 0, sizeof(cmd->compute_dynamic_offsets));
   cmd->has_dispatch = false;
   memset(cmd->dispatch_groups, 0, sizeof(cmd->dispatch_groups));
   cmd->in_rendering = false;
   cmd->has_3d_cmds = false;
   memset(&cmd->render_area, 0, sizeof(cmd->render_area));
   cmd->color_attachment_count = 0;
   memset(cmd->color_attachments, 0, sizeof(cmd->color_attachments));
   memset(cmd->clear_colors, 0, sizeof(cmd->clear_colors));
   memset(cmd->clear_color_enabled, 0, sizeof(cmd->clear_color_enabled));
   memset(cmd->vertex_buffers, 0, sizeof(cmd->vertex_buffers));
   cmd->index_buffer_bound = false;
   cmd->index_buffer_va = 0;
   cmd->index_type = VK_INDEX_TYPE_UINT32;
   cmd->viewport_count = 0;
   memset(cmd->viewports, 0, sizeof(cmd->viewports));
   cmd->scissor_count = 0;
   memset(cmd->scissors, 0, sizeof(cmd->scissors));
   cmd->draw_count = 0;
   cmd->push_3d_count = 0;
}

static void
nvk_sexos_cmd_buffer_destroy(struct vk_command_buffer *vk_cmd)
{
   struct nvk_sexos_cmd_buffer *cmd =
      container_of(vk_cmd, struct nvk_sexos_cmd_buffer, vk);
   struct vk_command_pool *pool = cmd->vk.pool;

   vk_command_buffer_finish(&cmd->vk);
   vk_free(&pool->alloc, cmd);
}

static const struct vk_command_buffer_ops nvk_sexos_cmd_buffer_ops = {
   .create = nvk_sexos_cmd_buffer_create,
   .reset = nvk_sexos_cmd_buffer_reset,
   .destroy = nvk_sexos_cmd_buffer_destroy,
};

/* -------------------------------------------------------------------------
 * Ampere 0xC7C0 compute & 0xC797 3D pushbuffer helpers
 * ------------------------------------------------------------------------- */

static inline uint32_t
nvk_sexos_color_format_hw(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_B8G8R8A8_UNORM:
      return UINT32_C(0xcf); /* A8R8G8B8 */
   case VK_FORMAT_R8G8B8A8_UNORM:
      return UINT32_C(0xd5); /* A8B8G8R8 */
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
      return UINT32_C(0xd1); /* A2B10G10R10 */
   default:
      return UINT32_C(0xcf);
   }
}

static void
nvk_sexos_populate_compute_cbuf1(const struct nvk_sexos_cmd_buffer *cmd,
                                 uint64_t fallback_ssbo_va,
                                 uint8_t *cbuf1_dst)
{
   memset(cbuf1_dst, 0, 256);

   bool wrote_any = false;
   for (uint32_t s = 0; s < NVK_SEXOS_MAX_SETS; s++) {
      const struct nvk_sexos_descriptor_set *set = cmd->bound_compute_sets[s];
      if (set == NULL)
         continue;
      for (uint32_t b = 0; b < NVK_SEXOS_MAX_BINDINGS_PER_SET; b++) {
         const struct nvk_sexos_descriptor_slot *slot = &set->slots[b];
         if (!slot->valid)
            continue;
         uint32_t flat_idx = s * NVK_SEXOS_MAX_BINDINGS_PER_SET + b;
         if ((flat_idx + 1u) * sizeof(uint64_t) <= 256u) {
            uint64_t va = slot->buffer_va + cmd->compute_dynamic_offsets[s][b];
            memcpy(cbuf1_dst + flat_idx * sizeof(uint64_t), &va, sizeof(va));
            wrote_any = true;
         }
      }
   }

   if (!wrote_any)
      memcpy(cbuf1_dst, &fallback_ssbo_va, sizeof(fallback_ssbo_va));
}

/* -------------------------------------------------------------------------
 * Queue submission hook (called by Mesa vk_common_QueueSubmit2 / WaitIdle)
 * ------------------------------------------------------------------------- */

static VkResult
nvk_sexos_queue_submit(struct vk_queue *vk_queue,
                       struct vk_queue_submit *submit)
{
   struct nvk_sexos_device *dev =
      container_of(vk_queue->base.device, struct nvk_sexos_device, vk);
   struct nvk_sexos_physical_device *pdev = nvk_sexos_device_physical(dev);
   struct nvkmd_ctx *ctx = dev->compute_ctx;
   VkResult res = VK_SUCCESS;

   if (submit->wait_count > 0) {
      res = ctx->ops->wait(ctx, &vk_queue->base,
                           submit->wait_count, submit->waits);
      if (res != VK_SUCCESS)
         return vk_queue_set_lost(vk_queue, "nvkmd_ctx wait failed");
   }

   bool did_exec = false;
   for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
      struct nvk_sexos_cmd_buffer *cmd =
         container_of(submit->command_buffers[i],
                      struct nvk_sexos_cmd_buffer, vk);
      if (!cmd->has_dispatch)
         continue;

      struct nvk_sexos_pipeline *pipe = cmd->bound_compute;
      if (!pipe || !pipe->bin || !pipe->bin->code || pipe->bin->code_size == 0) {
         return vk_queue_set_lost(vk_queue,
                                  "no compute pipeline bound for dispatch");
      }
      if (pipe->bin->code_size >
          (NVK_SEXOS_FIXTURE_QMD_OFF - NVK_SEXOS_FIXTURE_SHADER_OFF)) {
         return vk_queue_set_lost(vk_queue,
                                  "compute shader exceeds fixture page slot");
      }

      struct nvk_sexos_device_memory *fmem = dev->fixture_mem;
      if (!fmem || !fmem->va || !fmem->mem) {
         return vk_queue_set_lost(vk_queue,
                                  "no fixture device memory bound for dispatch");
      }

      void *cpu = fmem->cpu_map;
      bool temp_map = false;
      if (cpu == NULL) {
         res = fmem->mem->ops->map(fmem->mem, &vk_queue->base,
                                   NVKMD_MEM_MAP_RDWR, NULL, &cpu);
         if (res != VK_SUCCESS || cpu == NULL)
            return vk_queue_set_lost(vk_queue, "fixture memory map failed");
         temp_map = true;
      }

      /* Single 4 KiB page layout at NVK_SEXOS_FIXTURE_VA (0x00700000):
       *   0x000: NAK-compiled GA104 SM 86 SASS binary (256-byte aligned)
       *   0x400: 256-byte Ampere Qmd3_0 (256-byte aligned)
       *   0x800: 256-byte cbuf[1] holding 64-bit ssbo_va at offset 0
       *   0xc00: SSBO (u32 input_value at +0, u32 output_value at +4)
       *   0xd00: C7C0 completion semaphore release word (0x5ec00001)
       *   0xe00: Ampere 0xC7C0 compute dispatch pushbuffer */
      const uint64_t shader_va = fmem->va->addr + NVK_SEXOS_FIXTURE_SHADER_OFF;
      const uint64_t qmd_va    = fmem->va->addr + NVK_SEXOS_FIXTURE_QMD_OFF;
      const uint64_t cbuf1_va  = fmem->va->addr + NVK_SEXOS_FIXTURE_CBUF1_OFF;
      const uint64_t ssbo_va   = fmem->va->addr + NVK_SEXOS_FIXTURE_SSBO_OFF;
      const uint64_t sem_va    = fmem->va->addr + NVK_SEXOS_FIXTURE_SEM_OFF;
      const uint64_t push_va   = fmem->va->addr + NVK_SEXOS_FIXTURE_PUSH_OFF;

      uint8_t *base = (uint8_t *)cpu;
      memcpy(base + NVK_SEXOS_FIXTURE_SHADER_OFF, pipe->bin->code,
             pipe->bin->code_size);

      nvk_sexos_populate_compute_cbuf1(cmd, ssbo_va,
                                       base + NVK_SEXOS_FIXTURE_CBUF1_OFF);

      struct nak_qmd_info qmd_info = {
         .addr = shader_va,
         .smem_size = pipe->bin->info.cs.smem_size,
         .smem_max = 48 * 1024,
         .global_size = {
            cmd->dispatch_groups[0] ? cmd->dispatch_groups[0] : 1,
            cmd->dispatch_groups[1] ? cmd->dispatch_groups[1] : 1,
            cmd->dispatch_groups[2] ? cmd->dispatch_groups[2] : 1,
         },
         .num_cbufs = 2,
         .cbufs = {
            [0] = { .index = 0, .size = 256, .addr = cbuf1_va },
            [1] = { .index = 1, .size = 256, .addr = cbuf1_va },
         },
      };
      uint32_t qmd[64];
      memset(qmd, 0, sizeof(qmd));
      nak_fill_qmd(&pdev->info, &pipe->bin->info, &qmd_info, qmd, sizeof(qmd));
      memcpy(base + NVK_SEXOS_FIXTURE_QMD_OFF, qmd, sizeof(qmd));

      /* Ampere 0xC7C0 compute dispatch pushbuffer (matching sex-satin/push.rs
       * and Mesa 25.0.3 nvk_cmd_dispatch.c): bind C7C0 on subchannel 1,
       * invalidate SKED + shader caches, launch QMD via SEND_PCAS_A +
       * SEND_SIGNALING_PCAS2_B(INVALIDATE_COPY_SCHEDULE=3), WAIT_FOR_IDLE,
       * and flush-release the C7C0 one-word semaphore to sem_va. */
      const uint32_t push[15] = {
         NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_COMPUTE, 0x0000u, 1u),
         NVK_AMPERE_COMPUTE_B,
         NVK_PUSH_HDR(NVK_SEC_OP_IMMD, NVK_SUBC_COMPUTE, 0x0298u, 0u),
         NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_COMPUTE, 0x1698u, 1u),
         UINT32_C(0x1011),
         NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_COMPUTE, 0x02b4u, 1u),
         (uint32_t)(qmd_va >> 8),
         NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_COMPUTE, 0x02c0u, 1u),
         UINT32_C(3),
         NVK_PUSH_HDR(NVK_SEC_OP_IMMD, NVK_SUBC_COMPUTE, 0x0110u, 0u),
         NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_COMPUTE, 0x1b00u, 4u),
         (uint32_t)(sem_va >> 32),
         (uint32_t)(sem_va & UINT32_MAX),
         NVK_SEXOS_FIXTURE_EXPECTED_WORD,
         UINT32_C(1) << 28,
      };

      volatile uint32_t *push_dst =
         (volatile uint32_t *)(base + NVK_SEXOS_FIXTURE_PUSH_OFF);
      for (unsigned w = 0; w < ARRAY_SIZE(push); w++)
         push_dst[w] = push[w];
      *(volatile uint32_t *)(base + NVK_SEXOS_FIXTURE_SEM_OFF) = 0;
      __atomic_thread_fence(__ATOMIC_SEQ_CST);

      if (temp_map)
         fmem->mem->ops->unmap(fmem->mem, NVKMD_MEM_MAP_RDWR, cpu);

      struct nvkmd_ctx_exec exec = {
         .addr = push_va,
         .size_B = (uint32_t)sizeof(push),
         .no_prefetch = false,
      };
      res = ctx->ops->exec(ctx, &vk_queue->base, 1, &exec);
      if (res != VK_SUCCESS)
         return vk_queue_set_lost(vk_queue, "nvkmd_ctx exec failed");

      did_exec = true;
   }

   if (submit->signal_count > 0) {
      res = ctx->ops->signal(ctx, &vk_queue->base,
                             submit->signal_count, submit->signals);
      if (res != VK_SUCCESS)
         return vk_queue_set_lost(vk_queue, "nvkmd_ctx signal failed");
   } else if (did_exec) {
      res = ctx->ops->flush(ctx, &vk_queue->base);
      if (res != VK_SUCCESS)
         return vk_queue_set_lost(vk_queue, "nvkmd_ctx flush failed");
   }

   return VK_SUCCESS;
}

/* -------------------------------------------------------------------------
 * Device creation / destruction
 * ------------------------------------------------------------------------- */

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateDevice(VkPhysicalDevice physicalDevice,
                 const VkDeviceCreateInfo *pCreateInfo,
                 const VkAllocationCallbacks *pAllocator,
                 VkDevice *pDevice)
{
   VK_FROM_HANDLE(nvk_sexos_physical_device, pdev, physicalDevice);
   VkResult result = VK_ERROR_OUT_OF_HOST_MEMORY;

   struct nvk_sexos_device *dev =
      vk_zalloc2(&pdev->vk.instance->alloc, pAllocator, sizeof(*dev), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (dev == NULL)
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_device_dispatch_table dispatch_table;
   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &nvk_device_entrypoints, true);

   result = vk_device_init(&dev->vk, &pdev->vk, &dispatch_table,
                           pCreateInfo, pAllocator);
   if (result != VK_SUCCESS)
      goto fail_alloc;

   dev->vk.command_buffer_ops = &nvk_sexos_cmd_buffer_ops;

   result = pdev->nvkmd->ops->create_dev(pdev->nvkmd, &pdev->vk.base,
                                         &dev->nvkmd);
   if (result != VK_SUCCESS)
      goto fail_init;

   result = dev->nvkmd->ops->create_ctx(dev->nvkmd, &dev->vk.base,
                                        NVKMD_ENGINE_COMPUTE,
                                        &dev->compute_ctx);
   if (result != VK_SUCCESS)
      goto fail_nvkmd;

   glsl_type_singleton_init_or_ref();
   dev->glsl_types_inited = true;

   dev->nak = nak_compiler_create(&pdev->nvkmd->dev_info);
   if (dev->nak == NULL) {
      result = vk_error(pdev, VK_ERROR_INITIALIZATION_FAILED);
      goto fail_glsl;
   }

   const VkDeviceQueueCreateInfo default_qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
   };
   const VkDeviceQueueCreateInfo *qci =
      (pCreateInfo->queueCreateInfoCount > 0 && pCreateInfo->pQueueCreateInfos)
         ? &pCreateInfo->pQueueCreateInfos[0]
         : &default_qci;

   result = vk_queue_init(&dev->queue.vk, &dev->vk, qci, 0);
   if (result != VK_SUCCESS)
      goto fail_nak;

   dev->queue.vk.driver_submit = nvk_sexos_queue_submit;

   *pDevice = nvk_sexos_device_to_handle(dev);
   return VK_SUCCESS;

fail_nak:
   nak_compiler_destroy(dev->nak);
fail_glsl:
   glsl_type_singleton_decref();
   dev->compute_ctx->ops->destroy(dev->compute_ctx);
fail_nvkmd:
   dev->nvkmd->ops->destroy(dev->nvkmd);
fail_init:
   vk_device_finish(&dev->vk);
fail_alloc:
   vk_free2(&pdev->vk.instance->alloc, pAllocator, dev);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   if (dev == NULL)
      return;

   struct nvk_sexos_physical_device *pdev = nvk_sexos_device_physical(dev);

   if (dev->nak != NULL) {
      nak_compiler_destroy(dev->nak);
      dev->nak = NULL;
   }
   if (dev->glsl_types_inited) {
      glsl_type_singleton_decref();
      dev->glsl_types_inited = false;
   }
   if (dev->compute_ctx != NULL) {
      dev->compute_ctx->ops->destroy(dev->compute_ctx);
      dev->compute_ctx = NULL;
   }
   if (dev->nvkmd != NULL) {
      dev->nvkmd->ops->destroy(dev->nvkmd);
      dev->nvkmd = NULL;
   }

   vk_queue_finish(&dev->queue.vk);
   vk_device_finish(&dev->vk);
   vk_free2(&pdev->vk.instance->alloc, pAllocator, dev);
}

/* -------------------------------------------------------------------------
 * Device memory allocation, mapping, and free
 * ------------------------------------------------------------------------- */

VKAPI_ATTR VkResult VKAPI_CALL
nvk_AllocateMemory(VkDevice _device,
                   const VkMemoryAllocateInfo *pAllocateInfo,
                   const VkAllocationCallbacks *pAllocator,
                   VkDeviceMemory *pMem)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   *pMem = VK_NULL_HANDLE;

   struct nvk_sexos_device_memory *mem =
      vk_device_memory_create(&dev->vk, pAllocateInfo, pAllocator,
                              sizeof(*mem));
   if (mem == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   uint64_t alloc_size = pAllocateInfo->allocationSize;
   if (alloc_size == 0)
      alloc_size = 4096;

   VkResult result =
      dev->nvkmd->ops->alloc_mem(dev->nvkmd, &dev->vk.base, alloc_size, 4096,
                                 NVKMD_MEM_LOCAL | NVKMD_MEM_CAN_MAP,
                                 &mem->mem);
   if (result != VK_SUCCESS || mem->mem == NULL) {
      vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
      return result != VK_SUCCESS ? result
                                  : vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   bool use_fixture = !dev->fixture_va_used && mem->mem->size_B == 4096;
   enum nvkmd_va_flags va_flags = use_fixture ? NVKMD_VA_ALLOC_FIXED : 0;
   uint64_t fixed_addr = use_fixture ? NVK_SEXOS_FIXTURE_VA : 0;

   result = dev->nvkmd->ops->alloc_va(dev->nvkmd, &dev->vk.base, va_flags, 0,
                                      mem->mem->size_B, 4096, fixed_addr,
                                      &mem->va);
   if (result != VK_SUCCESS || mem->va == NULL) {
      mem->mem->ops->free(mem->mem);
      vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
      return result != VK_SUCCESS ? result
                                  : vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   result = mem->va->ops->bind_mem(mem->va, &dev->vk.base, 0, mem->mem, 0,
                                   mem->mem->size_B);
   if (result != VK_SUCCESS) {
      mem->va->ops->free(mem->va);
      mem->mem->ops->free(mem->mem);
      vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
      return result;
   }

   mem->bound = true;
   if (use_fixture) {
      mem->is_fixture = true;
      dev->fixture_va_used = true;
      dev->fixture_mem = mem;
   }

   *pMem = nvk_sexos_device_memory_to_handle(mem);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
nvk_FreeMemory(VkDevice _device,
               VkDeviceMemory _mem,
               const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VK_FROM_HANDLE(nvk_sexos_device_memory, mem, _mem);

   if (mem == NULL)
      return;

   if (dev->fixture_mem == mem) {
      dev->fixture_mem = NULL;
      dev->fixture_va_used = false;
   }

   if (mem->cpu_map != NULL && mem->mem != NULL) {
      mem->mem->ops->unmap(mem->mem, NVKMD_MEM_MAP_RDWR, mem->cpu_map);
      mem->cpu_map = NULL;
   }
   if (mem->va != NULL && mem->bound && mem->mem != NULL) {
      (void)mem->va->ops->unbind(mem->va, &dev->vk.base, 0, mem->mem->size_B);
      mem->bound = false;
   }
   if (mem->va != NULL) {
      mem->va->ops->free(mem->va);
      mem->va = NULL;
   }
   if (mem->mem != NULL) {
      mem->mem->ops->free(mem->mem);
      mem->mem = NULL;
   }

   vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_MapMemory2KHR(VkDevice _device,
                  const VkMemoryMapInfoKHR *pMemoryMapInfo,
                  void **ppData)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VK_FROM_HANDLE(nvk_sexos_device_memory, mem, pMemoryMapInfo->memory);

   if (mem == NULL) {
      *ppData = NULL;
      return VK_SUCCESS;
   }

   if (mem->cpu_map != NULL) {
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                       "Memory object already mapped.");
   }

   const VkDeviceSize offset = pMemoryMapInfo->offset;
   const VkDeviceSize size =
      vk_device_memory_range(&mem->vk, offset, pMemoryMapInfo->size);
   if (size == 0 || offset + size > mem->mem->size_B)
      return vk_error(dev, VK_ERROR_MEMORY_MAP_FAILED);

   void *map = NULL;
   VkResult result = mem->mem->ops->map(mem->mem, &mem->vk.base,
                                        NVKMD_MEM_MAP_RDWR, NULL, &map);
   if (result != VK_SUCCESS || map == NULL)
      return result != VK_SUCCESS ? result
                                  : vk_error(dev, VK_ERROR_MEMORY_MAP_FAILED);

   mem->cpu_map = map;
   *ppData = (uint8_t *)map + offset;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_UnmapMemory2KHR(VkDevice _device,
                    const VkMemoryUnmapInfoKHR *pMemoryUnmapInfo)
{
   (void)_device;
   VK_FROM_HANDLE(nvk_sexos_device_memory, mem, pMemoryUnmapInfo->memory);

   if (mem == NULL || mem->cpu_map == NULL)
      return VK_SUCCESS;

   mem->mem->ops->unmap(mem->mem, NVKMD_MEM_MAP_RDWR, mem->cpu_map);
   mem->cpu_map = NULL;
   return VK_SUCCESS;
}

/* -------------------------------------------------------------------------
 * Buffers (vk_common handles GetBufferMemoryRequirements & BindBufferMemory)
 * ------------------------------------------------------------------------- */

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateBuffer(VkDevice _device,
                 const VkBufferCreateInfo *pCreateInfo,
                 const VkAllocationCallbacks *pAllocator,
                 VkBuffer *pBuffer)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);

   struct nvk_sexos_buffer *buffer =
      vk_buffer_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*buffer));
   if (buffer == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   *pBuffer = nvk_sexos_buffer_to_handle(buffer);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroyBuffer(VkDevice _device,
                  VkBuffer _buffer,
                  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VK_FROM_HANDLE(nvk_sexos_buffer, buffer, _buffer);

   if (buffer == NULL)
      return;

   vk_buffer_destroy(&dev->vk, pAllocator, &buffer->vk);
}

VKAPI_ATTR void VKAPI_CALL
nvk_GetDeviceBufferMemoryRequirements(
   VkDevice _device,
   const VkDeviceBufferMemoryRequirements *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   struct nvk_sexos_physical_device *pdev = nvk_sexos_device_physical(dev);
   const uint64_t alignment = 256;

   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements) {
      .size = align64(pInfo->pCreateInfo->size, alignment),
      .alignment = alignment,
      .memoryTypeBits = BITFIELD_MASK(pdev->mem_type_count),
   };

   vk_foreach_struct(ext, pMemoryRequirements->pNext) {
      switch (ext->sType) {
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
         VkMemoryDedicatedRequirements *dedicated = (void *)ext;
         dedicated->prefersDedicatedAllocation = false;
         dedicated->requiresDedicatedAllocation = false;
         break;
      }
      default:
         vk_debug_ignored_stype(ext->sType);
         break;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_BindBufferMemory2(VkDevice _device,
                      uint32_t bindInfoCount,
                      const VkBindBufferMemoryInfo *pBindInfos)
{
   (void)_device;
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(nvk_sexos_buffer, buffer, pBindInfos[i].buffer);
      VK_FROM_HANDLE(nvk_sexos_device_memory, mem, pBindInfos[i].memory);

      buffer->mem = mem;
      buffer->addr = (mem && mem->va)
                        ? mem->va->addr + pBindInfos[i].memoryOffset
                        : 0;
   }
   return VK_SUCCESS;
}

/* -------------------------------------------------------------------------
 * Compute pipelines: SPIR-V -> NIR -> NAK SM 86 SASS + Ampere Qmd3_0
 * ------------------------------------------------------------------------- */

static bool
sexos_lower_descriptors(nir_builder *b,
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
      /* 64-bit SSBO/UBO base address in cbuf 1 at (flat_idx * 8), paired with
       * (size=0x1000, offset=0) for nir_address_format_64bit_global_32bit_offset. */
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
nvk_sexos_create_compute_pipeline(struct nvk_sexos_device *dev,
                                  const VkComputePipelineCreateInfo *pCreateInfo,
                                  const VkAllocationCallbacks *pAllocator,
                                  VkPipeline *pPipeline)
{
   struct nvk_sexos_physical_device *pdev = nvk_sexos_device_physical(dev);
   const VkPipelineShaderStageCreateInfo *stage = &pCreateInfo->stage;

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
                                  NULL, 0, MESA_SHADER_COMPUTE, entrypoint,
                                  &spirv_opts, nak_nir_options(dev->nak));
   if (nir == NULL)
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);

   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_lower_io_to_temporaries,
            nir_shader_get_entrypoint(nir), true, false);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass,
            sexos_lower_descriptors, nir_metadata_none, NULL);
   NIR_PASS(_, nir, nir_lower_explicit_io,
            nir_var_mem_ssbo, nir_address_format_64bit_global_32bit_offset);
   NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
   nak_preprocess_nir(nir, dev->nak);

   struct nak_shader_bin *bin =
      nak_compile_shader(nir, false, dev->nak, 0, NULL);
   ralloc_free(nir);
   if (bin == NULL || bin->code_size == 0 || bin->code == NULL) {
      if (bin != NULL)
         nak_shader_bin_destroy(bin);
      return vk_error(dev, VK_ERROR_INITIALIZATION_FAILED);
   }

   struct nvk_sexos_pipeline *pipe =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pipe),
                       VK_OBJECT_TYPE_PIPELINE);
   if (pipe == NULL) {
      nak_shader_bin_destroy(bin);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   pipe->bin = bin;
   if (bin->code_size >= sizeof(pipe->first_qword))
      memcpy(&pipe->first_qword, bin->code, sizeof(pipe->first_qword));

   struct nak_qmd_info qmd_info = {
      .addr = NVK_SEXOS_FIXTURE_VA,
      .smem_size = bin->info.cs.smem_size,
      .smem_max = 48 * 1024,
      .global_size = { 1, 1, 1 },
   };
   nak_fill_qmd(&pdev->info, &bin->info, &qmd_info,
                pipe->qmd, sizeof(pipe->qmd));

   *pPipeline = nvk_sexos_pipeline_to_handle(pipe);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateComputePipelines(VkDevice _device,
                           VkPipelineCache pipelineCache,
                           uint32_t createInfoCount,
                           const VkComputePipelineCreateInfo *pCreateInfos,
                           const VkAllocationCallbacks *pAllocator,
                           VkPipeline *pPipelines)
{
   (void)pipelineCache;
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VkResult first_error_or_success = VK_SUCCESS;

   for (uint32_t i = 0; i < createInfoCount; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      VkResult res = nvk_sexos_create_compute_pipeline(dev, &pCreateInfos[i],
                                                       pAllocator,
                                                       &pPipelines[i]);
      if (res != VK_SUCCESS && first_error_or_success == VK_SUCCESS)
         first_error_or_success = res;
   }

   return first_error_or_success;
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroyPipeline(VkDevice _device,
                    VkPipeline _pipeline,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VK_FROM_HANDLE(nvk_sexos_pipeline, pipe, _pipeline);

   if (pipe == NULL)
      return;

   if (pipe->bin != NULL) {
      nak_shader_bin_destroy(pipe->bin);
      pipe->bin = NULL;
   }
   if (pipe->vs_bin != NULL) {
      nak_shader_bin_destroy(pipe->vs_bin);
      pipe->vs_bin = NULL;
   }
   if (pipe->fs_bin != NULL) {
      nak_shader_bin_destroy(pipe->fs_bin);
      pipe->fs_bin = NULL;
   }
   vk_object_free(&dev->vk, pAllocator, pipe);
}

bool
nvk_sexos_pipeline_get_stats(VkPipeline _pipeline,
                             struct nvk_sexos_pipeline_stats *out)
{
   if (_pipeline == VK_NULL_HANDLE || out == NULL)
      return false;

   VK_FROM_HANDLE(nvk_sexos_pipeline, pipe, _pipeline);
   if (pipe->bin == NULL)
      return false;

   out->sm = pipe->bin->info.sm;
   out->code_size = pipe->bin->code_size;
   out->num_instrs = pipe->bin->info.num_instrs;
   out->num_gprs = pipe->bin->info.num_gprs;
   out->first_qword = pipe->first_qword;
   out->qmd_dw0 = pipe->qmd[0];
   return true;
}

/* -------------------------------------------------------------------------
 * Command buffer recording entrypoints
 * ------------------------------------------------------------------------- */

VKAPI_ATTR VkResult VKAPI_CALL
nvk_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                       const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(nvk_sexos_cmd_buffer, cmd, commandBuffer);

   nvk_sexos_cmd_buffer_reset(&cmd->vk, 0);
   vk_command_buffer_begin(&cmd->vk, pBeginInfo);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(nvk_sexos_cmd_buffer, cmd, commandBuffer);

   return vk_command_buffer_end(&cmd->vk);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdBindPipeline(VkCommandBuffer commandBuffer,
                    VkPipelineBindPoint pipelineBindPoint,
                    VkPipeline pipeline)
{
   VK_FROM_HANDLE(nvk_sexos_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(nvk_sexos_pipeline, pipe, pipeline);

   if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE)
      cmd->bound_compute = pipe;
   else if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS)
      cmd->bound_graphics = pipe;
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdDispatchBase(VkCommandBuffer commandBuffer,
                    uint32_t baseGroupX,
                    uint32_t baseGroupY,
                    uint32_t baseGroupZ,
                    uint32_t groupCountX,
                    uint32_t groupCountY,
                    uint32_t groupCountZ)
{
   (void)baseGroupX;
   (void)baseGroupY;
   (void)baseGroupZ;
   VK_FROM_HANDLE(nvk_sexos_cmd_buffer, cmd, commandBuffer);

   cmd->has_dispatch = true;
   cmd->dispatch_groups[0] = groupCountX;
   cmd->dispatch_groups[1] = groupCountY;
   cmd->dispatch_groups[2] = groupCountZ;
}

/* -------------------------------------------------------------------------
 * Descriptor sets (dynamic SSBO/UBO VA wiring)
 * ------------------------------------------------------------------------- */

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateDescriptorSetLayout(VkDevice _device,
                              const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                              const VkAllocationCallbacks *pAllocator,
                              VkDescriptorSetLayout *pSetLayout)
{
   (void)pAllocator;
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   *pSetLayout = VK_NULL_HANDLE;

   struct nvk_sexos_descriptor_set_layout *layout =
      vk_descriptor_set_layout_zalloc(&dev->vk, sizeof(*layout));
   if (layout == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   uint32_t count = pCreateInfo->bindingCount;
   if (count > NVK_SEXOS_MAX_BINDINGS_PER_SET)
      count = NVK_SEXOS_MAX_BINDINGS_PER_SET;

   layout->binding_count = count;
   for (uint32_t i = 0; i < count; i++) {
      const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
      layout->bindings[i] = (struct nvk_sexos_descriptor_binding) {
         .binding = b->binding,
         .type = b->descriptorType,
         .count = b->descriptorCount,
         .stage_flags = b->stageFlags,
      };
   }

   *pSetLayout = nvk_sexos_descriptor_set_layout_to_handle(layout);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroyDescriptorSetLayout(VkDevice _device,
                               VkDescriptorSetLayout _setLayout,
                               const VkAllocationCallbacks *pAllocator)
{
   (void)pAllocator;
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VK_FROM_HANDLE(nvk_sexos_descriptor_set_layout, layout, _setLayout);

   if (layout == NULL)
      return;

   vk_descriptor_set_layout_unref(&dev->vk, &layout->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateDescriptorPool(VkDevice _device,
                         const VkDescriptorPoolCreateInfo *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkDescriptorPool *pDescriptorPool)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   *pDescriptorPool = VK_NULL_HANDLE;

   struct nvk_sexos_descriptor_pool *pool =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pool),
                       VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   if (pool == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   pool->max_sets = pCreateInfo->maxSets;
   pool->allocated_sets = 0;

   *pDescriptorPool = nvk_sexos_descriptor_pool_to_handle(pool);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroyDescriptorPool(VkDevice _device,
                          VkDescriptorPool _pool,
                          const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VK_FROM_HANDLE(nvk_sexos_descriptor_pool, pool, _pool);

   if (pool == NULL)
      return;

   vk_object_free(&dev->vk, pAllocator, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_AllocateDescriptorSets(VkDevice _device,
                           const VkDescriptorSetAllocateInfo *pAllocateInfo,
                           VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VK_FROM_HANDLE(nvk_sexos_descriptor_pool, pool, pAllocateInfo->descriptorPool);

   for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; i++)
      pDescriptorSets[i] = VK_NULL_HANDLE;

   if (pool->allocated_sets + pAllocateInfo->descriptorSetCount > pool->max_sets)
      return vk_error(dev, VK_ERROR_OUT_OF_POOL_MEMORY);

   for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      VK_FROM_HANDLE(nvk_sexos_descriptor_set_layout, layout,
                     pAllocateInfo->pSetLayouts[i]);

      struct nvk_sexos_descriptor_set *set =
         vk_object_zalloc(&dev->vk, NULL, sizeof(*set),
                          VK_OBJECT_TYPE_DESCRIPTOR_SET);
      if (set == NULL) {
         for (uint32_t j = 0; j < i; j++) {
            VK_FROM_HANDLE(nvk_sexos_descriptor_set, prev, pDescriptorSets[j]);
            if (prev->layout != NULL)
               vk_descriptor_set_layout_unref(&dev->vk, &prev->layout->vk);
            vk_object_free(&dev->vk, NULL, prev);
            pDescriptorSets[j] = VK_NULL_HANDLE;
            pool->allocated_sets--;
         }
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      set->pool = pool;
      set->layout = layout;
      if (layout != NULL)
         vk_descriptor_set_layout_ref(&layout->vk);
      pool->allocated_sets++;
      pDescriptorSets[i] = nvk_sexos_descriptor_set_to_handle(set);
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_FreeDescriptorSets(VkDevice _device,
                       VkDescriptorPool descriptorPool,
                       uint32_t descriptorSetCount,
                       const VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VK_FROM_HANDLE(nvk_sexos_descriptor_pool, pool, descriptorPool);

   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      VK_FROM_HANDLE(nvk_sexos_descriptor_set, set, pDescriptorSets[i]);
      if (set == NULL)
         continue;
      if (set->layout != NULL)
         vk_descriptor_set_layout_unref(&dev->vk, &set->layout->vk);
      if (pool != NULL && pool->allocated_sets > 0)
         pool->allocated_sets--;
      vk_object_free(&dev->vk, NULL, set);
   }

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
nvk_UpdateDescriptorSets(VkDevice _device,
                         uint32_t descriptorWriteCount,
                         const VkWriteDescriptorSet *pDescriptorWrites,
                         uint32_t descriptorCopyCount,
                         const VkCopyDescriptorSet *pDescriptorCopies)
{
   (void)_device;

   for (uint32_t i = 0; i < descriptorWriteCount; i++) {
      const VkWriteDescriptorSet *w = &pDescriptorWrites[i];
      VK_FROM_HANDLE(nvk_sexos_descriptor_set, set, w->dstSet);
      if (set == NULL)
         continue;

      switch (w->descriptorType) {
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
         for (uint32_t d = 0; d < w->descriptorCount; d++) {
            uint32_t idx = w->dstBinding + w->dstArrayElement + d;
            if (idx >= NVK_SEXOS_MAX_BINDINGS_PER_SET)
               break;
            const VkDescriptorBufferInfo *bi = &w->pBufferInfo[d];
            VK_FROM_HANDLE(nvk_sexos_buffer, buf, bi->buffer);
            if (buf == NULL) {
               set->slots[idx].valid = false;
               set->slots[idx].buffer_va = 0;
               set->slots[idx].buffer_range = 0;
               continue;
            }
            uint64_t range = bi->range;
            if (range == VK_WHOLE_SIZE && buf->vk.size > bi->offset)
               range = buf->vk.size - bi->offset;
            set->slots[idx] = (struct nvk_sexos_descriptor_slot) {
               .valid = true,
               .type = w->descriptorType,
               .buffer_va = buf->addr + bi->offset,
               .buffer_range = range,
            };
         }
         break;
      }
      case VK_DESCRIPTOR_TYPE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
         for (uint32_t d = 0; d < w->descriptorCount; d++) {
            uint32_t idx = w->dstBinding + w->dstArrayElement + d;
            if (idx >= NVK_SEXOS_MAX_BINDINGS_PER_SET)
               break;
            const VkDescriptorImageInfo *ii = &w->pImageInfo[d];
            struct nvk_sexos_descriptor_slot slot;
            memset(&slot, 0, sizeof(slot));
            slot.valid = true;
            slot.type = w->descriptorType;

            if (w->descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER &&
                ii->imageView != VK_NULL_HANDLE) {
               VK_FROM_HANDLE(nvk_sexos_image_view, view, ii->imageView);
               if (view != NULL) {
                  nvk_sexos_image_view_encode_tic(view, slot.tic);
                  slot.has_tic = true;
               }
            }
            if ((w->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
                 w->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) &&
                ii->sampler != VK_NULL_HANDLE) {
               VK_FROM_HANDLE(nvk_sexos_sampler, samp, ii->sampler);
               if (samp != NULL) {
                  memcpy(slot.tsc, samp->tsc, sizeof(slot.tsc));
                  slot.has_tsc = true;
               }
            }
            set->slots[idx] = slot;
         }
         break;
      }
      default:
         break;
      }
   }

   for (uint32_t i = 0; i < descriptorCopyCount; i++) {
      const VkCopyDescriptorSet *c = &pDescriptorCopies[i];
      VK_FROM_HANDLE(nvk_sexos_descriptor_set, src, c->srcSet);
      VK_FROM_HANDLE(nvk_sexos_descriptor_set, dst, c->dstSet);
      if (src == NULL || dst == NULL)
         continue;
      for (uint32_t d = 0; d < c->descriptorCount; d++) {
         uint32_t sidx = c->srcBinding + c->srcArrayElement + d;
         uint32_t didx = c->dstBinding + c->dstArrayElement + d;
         if (sidx >= NVK_SEXOS_MAX_BINDINGS_PER_SET ||
             didx >= NVK_SEXOS_MAX_BINDINGS_PER_SET)
            break;
         dst->slots[didx] = src->slots[sidx];
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdBindDescriptorSets(VkCommandBuffer commandBuffer,
                          VkPipelineBindPoint pipelineBindPoint,
                          VkPipelineLayout layout,
                          uint32_t firstSet,
                          uint32_t descriptorSetCount,
                          const VkDescriptorSet *pDescriptorSets,
                          uint32_t dynamicOffsetCount,
                          const uint32_t *pDynamicOffsets)
{
   (void)layout;
   VK_FROM_HANDLE(nvk_sexos_cmd_buffer, cmd, commandBuffer);

   struct nvk_sexos_descriptor_set **target_sets =
      (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE)
         ? cmd->bound_compute_sets
         : cmd->bound_graphics_sets;

   uint32_t dyn_cursor = 0;
   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      uint32_t set_idx = firstSet + i;
      if (set_idx >= NVK_SEXOS_MAX_SETS)
         break;
      VK_FROM_HANDLE(nvk_sexos_descriptor_set, set, pDescriptorSets[i]);
      target_sets[set_idx] = set;

      if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE && set != NULL) {
         memset(cmd->compute_dynamic_offsets[set_idx], 0,
                sizeof(cmd->compute_dynamic_offsets[set_idx]));
         for (uint32_t b = 0; b < NVK_SEXOS_MAX_BINDINGS_PER_SET; b++) {
            if (!set->slots[b].valid)
               continue;
            if ((set->slots[b].type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                 set->slots[b].type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) &&
                dyn_cursor < dynamicOffsetCount) {
               cmd->compute_dynamic_offsets[set_idx][b] =
                  pDynamicOffsets[dyn_cursor++];
            }
         }
      }
   }
}

/* -------------------------------------------------------------------------
 * Images, image views, and Ampere 3D (0xC797) dynamic rendering / draw
 * ------------------------------------------------------------------------- */

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateImage(VkDevice _device,
                const VkImageCreateInfo *pCreateInfo,
                const VkAllocationCallbacks *pAllocator,
                VkImage *pImage)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   *pImage = VK_NULL_HANDLE;

   struct nvk_sexos_image *img =
      vk_image_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*img));
   if (img == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   uint32_t width = pCreateInfo->extent.width ? pCreateInfo->extent.width : 1u;
   uint32_t height = pCreateInfo->extent.height ? pCreateInfo->extent.height : 1u;
   uint32_t depth = pCreateInfo->extent.depth ? pCreateInfo->extent.depth : 1u;
   uint32_t mips = pCreateInfo->mipLevels ? pCreateInfo->mipLevels : 1u;
   uint32_t layers = pCreateInfo->arrayLayers ? pCreateInfo->arrayLayers : 1u;
   uint32_t bpp = nvk_sexos_vk_format_bpp(pCreateInfo->format);
   bool block_linear = (pCreateInfo->tiling != VK_IMAGE_TILING_LINEAR);
   enum nvk_amp_image_dim dim =
      nvk_sexos_vk_image_type_to_dim(pCreateInfo->imageType,
                                     pCreateInfo->flags, layers);

   struct nvk_amp_tiling_layout layout;
   if (nvk_amp_calc_tiling_layout(block_linear, dim, bpp, width, height, depth,
                                  mips, layers, &layout)) {
      img->is_block_linear = layout.block_linear;
      img->gob_height_log2 = layout.gob_height_log2;
      img->gob_depth_log2 = layout.gob_depth_log2;
      img->bpp = layout.bpp;
      img->stride_bytes = layout.pitch_bytes;
      img->layer_stride_bytes = layout.layer_stride_bytes;
      img->size_bytes = layout.total_size_bytes;
   } else {
      img->bpp = bpp;
      img->stride_bytes = align(width * bpp, 256u);
      img->layer_stride_bytes = (uint64_t)img->stride_bytes * height * depth;
      img->size_bytes =
         align64(img->layer_stride_bytes * layers, 4096u);
   }

   *pImage = nvk_sexos_image_to_handle(img);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroyImage(VkDevice _device,
                 VkImage _image,
                 const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VK_FROM_HANDLE(nvk_sexos_image, img, _image);

   if (img == NULL)
      return;

   vk_image_destroy(&dev->vk, pAllocator, &img->vk);
}

VKAPI_ATTR void VKAPI_CALL
nvk_GetDeviceImageMemoryRequirements(
   VkDevice _device,
   const VkDeviceImageMemoryRequirements *pInfo,
   VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   struct nvk_sexos_physical_device *pdev = nvk_sexos_device_physical(dev);
   const VkImageCreateInfo *ci = pInfo->pCreateInfo;

   uint32_t width = ci->extent.width ? ci->extent.width : 1u;
   uint32_t height = ci->extent.height ? ci->extent.height : 1u;
   uint32_t depth = ci->extent.depth ? ci->extent.depth : 1u;
   uint32_t mips = ci->mipLevels ? ci->mipLevels : 1u;
   uint32_t layers = ci->arrayLayers ? ci->arrayLayers : 1u;
   uint32_t bpp = nvk_sexos_vk_format_bpp(ci->format);
   bool block_linear = (ci->tiling != VK_IMAGE_TILING_LINEAR);
   enum nvk_amp_image_dim dim =
      nvk_sexos_vk_image_type_to_dim(ci->imageType, ci->flags, layers);

   struct nvk_amp_tiling_layout layout;
   uint64_t size = 0;
   if (nvk_amp_calc_tiling_layout(block_linear, dim, bpp, width, height, depth,
                                  mips, layers, &layout)) {
      size = layout.total_size_bytes;
   } else {
      uint32_t stride = align(width * bpp, 256u);
      size = align64((uint64_t)stride * height * depth * layers, 4096u);
   }

   pMemoryRequirements->memoryRequirements = (VkMemoryRequirements) {
      .size = size,
      .alignment = 4096u,
      .memoryTypeBits = BITFIELD_MASK(pdev->mem_type_count),
   };

   vk_foreach_struct(ext, pMemoryRequirements->pNext) {
      switch (ext->sType) {
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: {
         VkMemoryDedicatedRequirements *dedicated = (void *)ext;
         dedicated->prefersDedicatedAllocation = false;
         dedicated->requiresDedicatedAllocation = false;
         break;
      }
      default:
         vk_debug_ignored_stype(ext->sType);
         break;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_BindImageMemory2(VkDevice _device,
                     uint32_t bindInfoCount,
                     const VkBindImageMemoryInfo *pBindInfos)
{
   (void)_device;
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VK_FROM_HANDLE(nvk_sexos_image, img, pBindInfos[i].image);
      VK_FROM_HANDLE(nvk_sexos_device_memory, mem, pBindInfos[i].memory);

      img->mem = mem;
      img->addr = (mem && mem->va)
                     ? mem->va->addr + pBindInfos[i].memoryOffset
                     : 0;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateImageView(VkDevice _device,
                    const VkImageViewCreateInfo *pCreateInfo,
                    const VkAllocationCallbacks *pAllocator,
                    VkImageView *pView)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VK_FROM_HANDLE(nvk_sexos_image, img, pCreateInfo->image);
   *pView = VK_NULL_HANDLE;

   struct nvk_sexos_image_view *view =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*view),
                       VK_OBJECT_TYPE_IMAGE_VIEW);
   if (view == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   view->image = img;
   view->view_type = pCreateInfo->viewType;
   view->format = pCreateInfo->format;
   view->subresource_range = pCreateInfo->subresourceRange;
   nvk_sexos_image_view_encode_tic(view, view->tic);

   *pView = nvk_sexos_image_view_to_handle(view);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
nvk_DestroyImageView(VkDevice _device,
                     VkImageView _view,
                     const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(nvk_sexos_device, dev, _device);
   VK_FROM_HANDLE(nvk_sexos_image_view, view, _view);

   if (view == NULL)
      return;

   vk_object_free(&dev->vk, pAllocator, view);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdBeginRendering(VkCommandBuffer commandBuffer,
                      const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(nvk_sexos_cmd_buffer, cmd, commandBuffer);

   cmd->in_rendering = true;
   cmd->has_3d_cmds = true;
   cmd->render_area = pRenderingInfo->renderArea;

   /* Bind Ampere 3D engine (AMPERE_B = 0xC797) on subchannel 0. */
   nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                            0x0000u, 1u));
   nvk_sexos_push_3d_word(cmd, NVK_AMPERE_3D_B);

   /* Program viewport clip rectangle from renderArea (NV9097_SET_VIEWPORT_CLIP). */
   const uint32_t x = (uint32_t)pRenderingInfo->renderArea.offset.x & 0xffffu;
   const uint32_t y = (uint32_t)pRenderingInfo->renderArea.offset.y & 0xffffu;
   const uint32_t w = pRenderingInfo->renderArea.extent.width & 0xffffu;
   const uint32_t h = pRenderingInfo->renderArea.extent.height & 0xffffu;
   nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                            0x0c00u, 2u));
   nvk_sexos_push_3d_word(cmd, x | (w << 16));
   nvk_sexos_push_3d_word(cmd, y | (h << 16));

   uint32_t att_count = pRenderingInfo->colorAttachmentCount;
   if (att_count > NVK_SEXOS_MAX_COLOR_ATTACHMENTS)
      att_count = NVK_SEXOS_MAX_COLOR_ATTACHMENTS;
   cmd->color_attachment_count = att_count;

   for (uint32_t i = 0; i < att_count; i++) {
      const VkRenderingAttachmentInfo *att = &pRenderingInfo->pColorAttachments[i];
      VK_FROM_HANDLE(nvk_sexos_image_view, view, att->imageView);
      cmd->color_attachments[i] = view;
      cmd->clear_color_enabled[i] = (att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
      cmd->clear_colors[i] = att->clearValue.color;

      if (view != NULL && view->image != NULL) {
         const uint64_t rt_va = view->image->addr;
         const uint32_t rt_base = 0x0800u + i * 0x40u;
         nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                                  rt_base, 6u));
         nvk_sexos_push_3d_word(cmd, (uint32_t)(rt_va >> 32));
         nvk_sexos_push_3d_word(cmd, (uint32_t)(rt_va & UINT32_MAX));
         nvk_sexos_push_3d_word(cmd, view->image->stride_bytes);
         nvk_sexos_push_3d_word(cmd, view->image->vk.extent.height);
         nvk_sexos_push_3d_word(cmd, nvk_sexos_color_format_hw(view->format));
         nvk_sexos_push_3d_word(
            cmd,
            view->image->is_block_linear
               ? ((uint32_t)(view->image->gob_height_log2 & 0x7u) << 4)
               : (UINT32_C(1) << 4)); /* LAYOUT_BLOCKLINEAR vs LAYOUT_PITCH */
      }

      if (att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
         /* NV9097_SET_COLOR_CLEAR_VALUE(0..3) + NV9097_CLEAR_SURFACE */
         nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                                  0x0d80u, 4u));
         for (uint32_t c = 0; c < 4u; c++)
            nvk_sexos_push_3d_word(cmd, att->clearValue.color.uint32[c]);
         nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                                  0x19d0u, 1u));
         nvk_sexos_push_3d_word(cmd, UINT32_C(0x3c) | (i << 6));
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdEndRendering(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(nvk_sexos_cmd_buffer, cmd, commandBuffer);

   if (cmd->in_rendering) {
      /* NV9097_WAIT_FOR_IDLE on subchannel 0. */
      nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_IMMD, NVK_SUBC_3D,
                                               0x0110u, 0u));
      cmd->in_rendering = false;
   }
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdDraw(VkCommandBuffer commandBuffer,
            uint32_t vertexCount,
            uint32_t instanceCount,
            uint32_t firstVertex,
            uint32_t firstInstance)
{
   (void)firstInstance;
   VK_FROM_HANDLE(nvk_sexos_cmd_buffer, cmd, commandBuffer);

   cmd->has_3d_cmds = true;
   cmd->draw_count++;

   /* Record Ampere 0xC797 draw sequence: BEGIN(TRIANGLES=4),
    * SET_VERTEX_ARRAY_START, DRAW_VERTEX_ARRAY, END. */
   const uint32_t instances = instanceCount ? instanceCount : 1u;
   for (uint32_t inst = 0; inst < instances; inst++) {
      nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_IMMD, NVK_SUBC_3D,
                                               0x1618u, 4u));
      nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_INC, NVK_SUBC_3D,
                                               0x0d74u, 2u));
      nvk_sexos_push_3d_word(cmd, firstVertex);
      nvk_sexos_push_3d_word(cmd, vertexCount);
      nvk_sexos_push_3d_word(cmd, NVK_PUSH_HDR(NVK_SEC_OP_IMMD, NVK_SUBC_3D,
                                               0x1614u, 0u));
   }
}
