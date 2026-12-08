// SPDX-License-Identifier: MIT
#ifndef VK_LOG_H
#define VK_LOG_H

#include "vulkan/vulkan_core.h"

VkResult __vk_errorf(const void *obj, VkResult error, const char *file,
                     int line, const char *format, ...);

#define vk_error(obj, error) \
   __vk_errorf((obj), (error), __FILE__, __LINE__, NULL)

#define vk_errorf(obj, error, format, ...) \
   __vk_errorf((obj), (error), __FILE__, __LINE__, (format), ##__VA_ARGS__)

#endif
