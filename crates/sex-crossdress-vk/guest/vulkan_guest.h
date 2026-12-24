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

// Host call number: nothing but the recorded commands that come with it.
#define CROSSDRESS_VK_FLUSH 0x80000003ull

// One call to the host: command `index`, its arguments in 8-byte slots. The commands
// recorded since the last call go with it and run first.
uint64_t crossdress_vk_call(uint64_t index, const uint64_t *slots);
// A command that waits: the recorded list is sent first, then the command goes without
// the list and without its lock (the host may call it again after other threads ran).
uint64_t crossdress_vk_wait(uint64_t index, const uint64_t *slots);

// A pointer argument of a recorded command: its slot and how many bytes it names.
struct crossdress_vk_copy { uint32_t slot; uint64_t bytes; };
// Records command `index` (`n` slots, pointer arguments `c`) to go with the next call.
void crossdress_vk_defer(uint32_t index, uint64_t *slots, uint32_t n, const struct crossdress_vk_copy *c, uint32_t nc);

static inline uint64_t crossdress_vk_float(float f)
{
    union { float f; uint32_t u; } v = { f };
    return v.u;
}

void (*vkGetInstanceProcAddr(uint64_t instance, const char *name))(void);
void (*vkGetDeviceProcAddr(uint64_t device, const char *name))(void);
#endif
