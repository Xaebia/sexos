// SPDX-License-Identifier: MIT
#include "sexos-device.h"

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
   cmd->has_dispatch = false;
   memset(cmd->dispatch_groups, 0, sizeof(cmd->dispatch_groups));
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
 * Ampere 0xC7C0 compute pushbuffer helpers (clc56f.h / clc7c0.h)
 * ------------------------------------------------------------------------- */

#define NVK_PUSH_HDR(sec_op, subc, method, count) \
   (((uint32_t)(sec_op) << 29) | ((uint32_t)(count) << 16) | \
    ((uint32_t)(subc) << 13) | ((uint32_t)(method) >> 2))

#define NVK_SEC_OP_INC       UINT32_C(1)
#define NVK_SEC_OP_IMMD      UINT32_C(4)
#define NVK_SUBC_COMPUTE     UINT32_C(1)
#define NVK_AMPERE_COMPUTE_B UINT32_C(0xc7c0)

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

      memset(base + NVK_SEXOS_FIXTURE_CBUF1_OFF, 0, 256);
      memcpy(base + NVK_SEXOS_FIXTURE_CBUF1_OFF, &ssbo_va, sizeof(ssbo_va));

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
      nir_def *zero = nir_imm_zero(b, intrin->def.num_components,
                                   intrin->def.bit_size);
      nir_def_rewrite_uses(&intrin->def, zero);
      nir_instr_remove(&intrin->instr);
      return true;
   }
   case nir_intrinsic_load_vulkan_descriptor: {
      b->cursor = nir_before_instr(&intrin->instr);
      /* 64-bit SSBO base address in cbuf 1 offset 0, paired with
       * (size=0x1000, offset=0) for nir_address_format_64bit_global_32bit_offset. */
      nir_def *base = nir_ldc_nv(b, 2, 32,
                                 nir_imm_int(b, 1), nir_imm_int(b, 0),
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
