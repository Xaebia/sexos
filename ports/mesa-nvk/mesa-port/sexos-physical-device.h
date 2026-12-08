// SPDX-License-Identifier: MIT
#ifndef SEXOS_PHYSICAL_DEVICE_H
#define SEXOS_PHYSICAL_DEVICE_H

#include "nvkmd/nvkmd.h"
#include "vk_physical_device.h"

struct vk_instance;

struct nvk_sexos_memory_heap {
   uint64_t size;
   VkMemoryHeapFlags flags;
};

struct nvk_sexos_queue_family {
   VkQueueFlags queue_flags;
   uint32_t queue_count;
};

struct nvk_sexos_physical_device {
   struct vk_physical_device vk;
   struct nvkmd_pdev *nvkmd;
   struct nv_device_info info;

   uint8_t mem_heap_count;
   uint8_t mem_type_count;
   struct nvk_sexos_memory_heap mem_heaps[3];
   VkMemoryType mem_types[4];

   uint8_t queue_family_count;
   struct nvk_sexos_queue_family queue_families[1];
};

VK_DEFINE_HANDLE_CASTS(nvk_sexos_physical_device, vk.base, VkPhysicalDevice,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE)

VkResult nvk_create_sexos_physical_device(struct vk_instance *instance,
                                          struct vk_physical_device **pdev_out);

void nvk_sexos_physical_device_destroy(struct vk_physical_device *vk_pdev);

#endif
