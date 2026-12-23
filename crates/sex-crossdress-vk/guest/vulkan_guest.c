// SPDX-License-Identifier: GPL-3.0-only
// The hand-written part of the guest vulkan-1.dll: the call to the host and the two
// functions that look commands up by name. No C runtime and no imports.
#include "vulkan_guest.h"

#ifdef CROSSDRESS_VK_HOST_TEST
// Host test (tests/lavapipe.rs): the "cell" is the test process itself.
uint64_t (*crossdress_vk_host)(uint64_t index, const uint64_t *slots);
uint64_t crossdress_vk_call(uint64_t index, const uint64_t *slots)
{
    return crossdress_vk_host(index, slots);
}
#else
// Host callback thunk 31 of the cell (sex_crossdress::process::callback_va(31)):
// `mov eax, CALLBACK|31; out 0xE0, eax; ret`. The host reads RCX and RDX.
#define CROSSDRESS_VK_THUNK 0x00007FF7FFF00260ull
uint64_t crossdress_vk_call(uint64_t index, const uint64_t *slots)
{
    return ((uint64_t (*)(uint64_t, const uint64_t *))CROSSDRESS_VK_THUNK)(index, slots);
}

// The compiler may turn the slot arrays into calls to these.
void *memset(void *d, int c, uint64_t n)
{
    volatile unsigned char *p = d;
    while (n--) *p++ = (unsigned char)c;
    return d;
}
void *memcpy(void *d, const void *s, uint64_t n)
{
    volatile unsigned char *p = d;
    const unsigned char *q = s;
    while (n--) *p++ = *q++;
    return d;
}
#ifdef CROSSDRESS_VK_DLL
// The linker wants this from anything that uses floating point; in a program the
// program's own start file has it.
int _fltused = 1;
#endif
int _DllMainCRTStartup(void *instance, uint32_t reason, void *reserved)
{
    (void)instance; (void)reason; (void)reserved;
    return 1;
}
#endif

static int name_order(const char *a, const char *b)
{
    while (*a && *a == *b) { a++; b++; }
    return (int)(unsigned char)*a - (int)(unsigned char)*b;
}

static void (*lookup(const char *name))(void)
{
    if (!name) return 0;
    if (!name_order(name, "vkGetInstanceProcAddr")) return (void (*)(void))vkGetInstanceProcAddr;
    if (!name_order(name, "vkGetDeviceProcAddr")) return (void (*)(void))vkGetDeviceProcAddr;
    uint32_t lo = 0, hi = crossdress_vk_name_count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        int o = name_order(name, crossdress_vk_names[mid].name);
        if (!o) {
            // Only what the host's driver really has: programs test for NULL.
            uint64_t slot = crossdress_vk_names[mid].index;
            if (crossdress_vk_call(CROSSDRESS_VK_QUERY_VERSION, &slot) != CROSSDRESS_VK_VERSION) return 0;
            return crossdress_vk_call(CROSSDRESS_VK_QUERY_COMMAND, &slot) ? crossdress_vk_names[mid].function : 0;
        }
        if (o < 0) hi = mid; else lo = mid + 1;
    }
    return 0;
}

void (*vkGetInstanceProcAddr(uint64_t instance, const char *name))(void)
{
    (void)instance;
    return lookup(name);
}

void (*vkGetDeviceProcAddr(uint64_t device, const char *name))(void)
{
    (void)device;
    return lookup(name);
}
