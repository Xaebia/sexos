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

const struct sexos_nvk_service *sexos_nvk_service_get(void)
{
    return NULL;
}

/* Through the public Vulkan API (ports/mesa/loader), as a program would. */
int main(void)
{
    uint32_t version = 0;
    if (vkEnumerateInstanceVersion(&version) != VK_SUCCESS || version < VK_API_VERSION_1_3)
        return 1;
    VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    VkInstance instance;
    if (vkCreateInstance(&info, NULL, &instance) != VK_SUCCESS)
        return 2;
    uint32_t count = UINT32_MAX;
    VkResult result = vkEnumeratePhysicalDevices(instance, &count, NULL);
    vkDestroyInstance(instance, NULL);
    return result == VK_SUCCESS && count == 0 ? 0 : 3;
}
