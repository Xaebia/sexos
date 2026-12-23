// SPDX-License-Identifier: GPL-3.0-only
// The guest side of the Crossdress Vulkan bridge: what the generated functions
// (vulkan_stubs.c) and the hand-written part (vulkan_guest.c) share.
#ifndef CROSSDRESS_VULKAN_GUEST_H
#define CROSSDRESS_VULKAN_GUEST_H
#include <stdint.h>

// Exports come from vulkan_stubs.def; x64 has one calling convention.
#define CROSSDRESS_VK_EXPORT
#define CROSSDRESS_VK_CALL

// Host call numbers above the command table (src/lib.rs).
#define CROSSDRESS_VK_QUERY_COMMAND 0x80000001ull
#define CROSSDRESS_VK_QUERY_VERSION 0x80000002ull
#define CROSSDRESS_VK_VERSION 1

struct crossdress_vk_name {
    const char *name;
    uint32_t index;
    void (*function)(void);
};
// Sorted by name.
extern const struct crossdress_vk_name crossdress_vk_names[];
extern const uint32_t crossdress_vk_name_count;

// One call to the host: command `index`, its arguments in 8-byte slots.
uint64_t crossdress_vk_call(uint64_t index, const uint64_t *slots);

static inline uint64_t crossdress_vk_float(float f)
{
    union { float f; uint32_t u; } v = { f };
    return v.u;
}

void (*vkGetInstanceProcAddr(uint64_t instance, const char *name))(void);
void (*vkGetDeviceProcAddr(uint64_t device, const char *name))(void);
#endif
