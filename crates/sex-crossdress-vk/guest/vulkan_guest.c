// SPDX-License-Identifier: GPL-3.0-only
// The hand-written part of the guest vulkan-1.dll: the call to the host and the two
// functions that look commands up by name. No C runtime and no imports.
#include "vulkan_guest.h"

#ifdef CROSSDRESS_VK_HOST_TEST
// Host test (tests/lavapipe.rs): the "cell" is the test process itself. Nothing is
// recorded there: every command is one call.
uint64_t (*crossdress_vk_host)(uint64_t index, const uint64_t *slots);
uint64_t crossdress_vk_call(uint64_t index, const uint64_t *slots)
{
    return crossdress_vk_host(index, slots);
}
uint64_t crossdress_vk_wait(uint64_t index, const uint64_t *slots)
{
    return crossdress_vk_host(index, slots);
}
void crossdress_vk_defer(uint32_t index, uint64_t *slots, uint32_t n, const struct crossdress_vk_copy *c, uint32_t nc)
{
    (void)n; (void)c; (void)nc;
    crossdress_vk_host(index, slots);
}
#else
// Host callback thunk 31 of the cell (sex_crossdress::process::callback_va(31)):
// `mov eax, CALLBACK|31; out 0xE0, eax; ret`. The host reads RCX, RDX, R8 and R9:
// command, slots, the recorded commands and their length in 8-byte words.
#define CROSSDRESS_VK_THUNK 0x00007FF7FFF00260ull
typedef uint64_t (*host_call)(uint64_t, const uint64_t *, const uint64_t *, uint64_t);

// Leaving the cell costs far more than a call, and a frame is thousands of vkCmd*
// commands that return nothing. They are recorded here, in the order they were made,
// and the host runs them, in that order, before the next command that is not recorded.
// An entry: {index | slot count << 32, entry length in words}, the slots, then the data
// the slots' pointers named (copied: the program may reuse its memory at once).
// One list for all threads, under one lock: the order of the list is an order the
// program's own locking allowed.
#define BATCH_WORDS (64 * 1024)
static uint64_t batch[BATCH_WORDS];
static uint64_t batch_used;
static volatile uint32_t batch_lock;
static void lock(void) { while (__atomic_exchange_n(&batch_lock, 1, __ATOMIC_ACQUIRE)) __builtin_ia32_pause(); }
static void unlock(void) { __atomic_store_n(&batch_lock, 0, __ATOMIC_RELEASE); }

uint64_t crossdress_vk_call(uint64_t index, const uint64_t *slots)
{
    lock();
    uint64_t used = batch_used;
    batch_used = 0;
    uint64_t r = ((host_call)CROSSDRESS_VK_THUNK)(index, slots, batch, used);
    unlock();
    return r;
}

uint64_t crossdress_vk_wait(uint64_t index, const uint64_t *slots)
{
    lock();
    if (batch_used) {
        ((host_call)CROSSDRESS_VK_THUNK)(CROSSDRESS_VK_FLUSH, 0, batch, batch_used);
        batch_used = 0;
    }
    unlock();
    return ((host_call)CROSSDRESS_VK_THUNK)(index, slots, 0, 0);
}

void *memcpy(void *d, const void *s, uint64_t n);
void crossdress_vk_defer(uint32_t index, uint64_t *slots, uint32_t n, const struct crossdress_vk_copy *c, uint32_t nc)
{
    uint64_t need = 2 + n;
    for (uint32_t i = 0; i < nc; i++) if (slots[c[i].slot]) need += (c[i].bytes + 7) / 8;
    // Larger than the whole list (or a size that makes no sense): at once, in order.
    if (need > BATCH_WORDS) { crossdress_vk_call(index, slots); return; }
    lock();
    if (batch_used + need > BATCH_WORDS) {
        ((host_call)CROSSDRESS_VK_THUNK)(CROSSDRESS_VK_FLUSH, 0, batch, batch_used);
        batch_used = 0;
    }
    uint64_t *e = batch + batch_used;
    e[0] = index | (uint64_t)n << 32;
    e[1] = need;
    uint64_t *data = e + 2 + n;
    for (uint32_t i = 0; i < n; i++) e[2 + i] = slots[i];
    for (uint32_t i = 0; i < nc; i++) {
        if (!slots[c[i].slot]) continue;
        memcpy(data, (const void *)slots[c[i].slot], c[i].bytes);
        e[2 + c[i].slot] = (uint64_t)data;
        data += (c[i].bytes + 7) / 8;
    }
    batch_used += need;
    unlock();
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
