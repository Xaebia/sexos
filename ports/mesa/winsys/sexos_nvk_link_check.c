// SPDX-License-Identifier: MIT
/*
 * Link check for the whole NVK driver as a SexOS program: every symbol the
 * driver needs must come from the program's C and C++ runtime. The service
 * here answers "no GPU service", so the instance lists no device. The real
 * service (PDX to the GPU service) replaces sexos_nvk_service_get().
 */
#include "sexos_nvk_service.h"

#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

extern PFN_vkVoidFunction vk_icdGetInstanceProcAddr(VkInstance, const char *);

const struct sexos_nvk_service *sexos_nvk_service_get(void)
{
    return NULL;
}

int main(void)
{
    PFN_vkCreateInstance create = (PFN_vkCreateInstance)
        vk_icdGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    VkInstance instance;
    if (!create || create(&info, NULL, &instance) != VK_SUCCESS)
        return 1;
    PFN_vkEnumeratePhysicalDevices enumerate = (PFN_vkEnumeratePhysicalDevices)
        vk_icdGetInstanceProcAddr(instance, "vkEnumeratePhysicalDevices");
    PFN_vkDestroyInstance destroy = (PFN_vkDestroyInstance)
        vk_icdGetInstanceProcAddr(instance, "vkDestroyInstance");
    if (!enumerate || !destroy)
        return 2;
    uint32_t count = UINT32_MAX;
    VkResult result = enumerate(instance, &count, NULL);
    destroy(instance, NULL);
    return result == VK_SUCCESS && count == 0 ? 0 : 3;
}
