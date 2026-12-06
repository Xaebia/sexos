// SPDX-License-Identifier: MIT
/*
 * First real program for the NVK port: Vulkan through the public API, the
 * whole driver and the real GPU service client. On a system whose GPU
 * service offers this program a GPU it lists the device and creates a
 * logical device with one queue (stage N1); otherwise it says so.
 * Exit: 0 device created, 10 no GPU offered, other values name the step.
 */
#include "sexos_nvk_pdx.h"

#include <stdio.h>
#include <vulkan/vulkan.h>

const struct sexos_nvk_service *sexos_nvk_service_get(void)
{
    return sexos_nvk_pdx_service();
}

int main(void)
{
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "nvk-device-check",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance instance;
    VkResult r = vkCreateInstance(&info, NULL, &instance);
    if (r != VK_SUCCESS) {
        printf("[nvk.check] stopped step=instance result=%d\n", r);
        return 1;
    }
    VkPhysicalDevice gpu;
    uint32_t count = 1;
    r = vkEnumeratePhysicalDevices(instance, &count, &gpu);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
        printf("[nvk.check] stopped step=enumerate result=%d\n", r);
        return 2;
    }
    if (count == 0) {
        printf("[nvk.check] no GPU offered to this program\n");
        vkDestroyInstance(instance, NULL);
        return 10;
    }
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(gpu, &p);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
    printf("[nvk.check] gpu name=\"%s\" vendor=%#x device=%#x api=%u.%u.%u heaps=%u types=%u\n",
           p.deviceName, p.vendorID, p.deviceID, VK_API_VERSION_MAJOR(p.apiVersion),
           VK_API_VERSION_MINOR(p.apiVersion), VK_API_VERSION_PATCH(p.apiVersion),
           mem.memoryHeapCount, mem.memoryTypeCount);

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };
    VkDeviceCreateInfo dinfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queue,
    };
    VkDevice device;
    r = vkCreateDevice(gpu, &dinfo, NULL, &device);
    if (r != VK_SUCCESS) {
        printf("[nvk.check] stopped step=device result=%d\n", r);
        vkDestroyInstance(instance, NULL);
        return 3;
    }
    r = vkDeviceWaitIdle(device);
    printf("[nvk.check] device created idle=%d\n", r);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    printf("[nvk.check] complete\n");
    return r == VK_SUCCESS ? 0 : 4;
}
