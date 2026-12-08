// SPDX-License-Identifier: MIT
#ifndef VK_SYNC_H
#define VK_SYNC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "vulkan/vulkan_core.h"
#include "util/macros.h"

struct vk_device;
struct vk_sync;
struct vk_sync_wait;

enum vk_sync_features {
   VK_SYNC_FEATURE_BINARY             = (1 << 0),
   VK_SYNC_FEATURE_TIMELINE           = (1 << 1),
   VK_SYNC_FEATURE_GPU_WAIT           = (1 << 2),
   VK_SYNC_FEATURE_GPU_MULTI_WAIT     = (1 << 3),
   VK_SYNC_FEATURE_CPU_WAIT           = (1 << 4),
   VK_SYNC_FEATURE_CPU_RESET          = (1 << 5),
   VK_SYNC_FEATURE_CPU_SIGNAL         = (1 << 6),
   VK_SYNC_FEATURE_WAIT_ANY           = (1 << 7),
   VK_SYNC_FEATURE_WAIT_PENDING       = (1 << 8),
   VK_SYNC_FEATURE_WAIT_BEFORE_SIGNAL = (1 << 9),
};

enum vk_sync_wait_flags {
   VK_SYNC_WAIT_COMPLETE = 0,
   VK_SYNC_WAIT_PENDING  = (1 << 0),
   VK_SYNC_WAIT_ANY      = (1 << 1),
};

enum vk_sync_flags {
   VK_SYNC_IS_TIMELINE  = (1 << 0),
   VK_SYNC_IS_SHAREABLE = (1 << 1),
   VK_SYNC_IS_SHARED    = (1 << 2),
};

struct vk_sync_type {
   size_t size;
   enum vk_sync_features features;
   VkResult (*init)(struct vk_device *device, struct vk_sync *sync,
                    uint64_t initial_value);
   void (*finish)(struct vk_device *device, struct vk_sync *sync);
   VkResult (*signal)(struct vk_device *device, struct vk_sync *sync,
                      uint64_t value);
   VkResult (*get_value)(struct vk_device *device, struct vk_sync *sync,
                         uint64_t *value);
   VkResult (*reset)(struct vk_device *device, struct vk_sync *sync);
   VkResult (*move)(struct vk_device *device, struct vk_sync *dst,
                    struct vk_sync *src);
   VkResult (*wait)(struct vk_device *device, struct vk_sync *sync,
                    uint64_t wait_value, enum vk_sync_wait_flags wait_flags,
                    uint64_t abs_timeout_ns);
   VkResult (*wait_many)(struct vk_device *device, uint32_t wait_count,
                         const struct vk_sync_wait *waits,
                         enum vk_sync_wait_flags wait_flags,
                         uint64_t abs_timeout_ns);
};

struct vk_sync {
   const struct vk_sync_type *type;
   enum vk_sync_flags flags;
};

struct vk_sync_wait {
   struct vk_sync *sync;
   VkPipelineStageFlags2 stage_mask;
   uint64_t wait_value;
};

struct vk_sync_signal {
   struct vk_sync *sync;
   VkPipelineStageFlags2 stage_mask;
   uint64_t signal_value;
};

#endif
