// SPDX-License-Identifier: MIT
#include "nvkmd_sexos.h"
#include "sexos-enumerate.h"
#include "runtime.h"
#include <vulkan/vulkan.h>
#include <errno.h>
#include <inttypes.h>
#include <sched.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern PFN_vkVoidFunction vk_icdGetInstanceProcAddr(VkInstance, const char *);

/* Live SexOS PDX v3 & serial receipt helpers provided by crt.rs. */
extern void sexos_nvk_probe_log(const char *msg);
extern uint32_t sexos_nvk_probe_self_owner(void);
extern uint64_t sexos_nvk_probe_gpu_slot(void);
extern uint64_t sexos_nvk_probe_v3_call(uint64_t opcode, uint64_t arg0,
                                        uint64_t arg1, uint64_t arg2);
extern void *sexos_nvk_probe_alloc_pages(size_t pages);
extern void sexos_nvk_probe_yield(void);
extern uint64_t sexos_nvk_probe_ticks_ms(void);

#define NVK_PROBE_FIXTURE_VA UINT64_C(0x00700000)
#define NVK_PROBE_TARGET_OFF UINT64_C(0x800)
#define NVK_PROBE_EXPECTED_WORD UINT32_C(0x5ec00001)

static void probe_logf(const char *fmt, ...)
{
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    sexos_nvk_probe_log(buf);
}

static int parse_argument(const char *text, uint64_t *value)
{
    if (*text < '0' || *text > '9')
        return 0;
    char *end;
    errno = 0;
    *value = strtoull(text, &end, 10);
    return !errno && !*end;
}

static int pump(void *context)
{
    struct sexos_nvk_dispatcher *d = context;
    struct sexos_nvk_message message;
    switch (sexos_nvk_runtime_poll(d, d->owner, &message)) {
    case SEXOS_NVK_PUMP_HANDLED: return 1;
    case SEXOS_NVK_PUMP_EMPTY:
        sexos_nvk_probe_yield();
        return sched_yield() == 0;
    default: return 0; /* This dedicated probe has no other consumers. */
    }
}

static uint64_t live_v3_call(void *ctx, uint64_t opcode,
                             uint64_t arg0, uint64_t arg1, uint64_t arg2)
{
    (void)ctx;
    return sexos_nvk_probe_v3_call(opcode, arg0, arg1, arg2);
}

static int live_alloc_pages(void *ctx, size_t pages, void **addr_out)
{
    (void)ctx;
    void *p = sexos_nvk_probe_alloc_pages(pages);
    if (!p)
        return 0;
    *addr_out = p;
    return 1;
}

static void live_free_pages(void *ctx, void *addr, size_t pages)
{
    (void)ctx;
    (void)addr;
    (void)pages;
}

/* Supports both `nvk_sexos_probe <owner> <slot>` CLI mode and zero-arg
 * `run nvk_sexos_probe` on SexOS (auto-discovering owner & GPU slot). */
int main(int argc, char **argv)
{
    uint64_t owner = 0, slot = 0;
    if (argc == 3) {
        if (!parse_argument(argv[1], &owner) || !owner ||
            owner > UINT32_MAX || !parse_argument(argv[2], &slot)) {
            probe_logf("step=args res=invalid argc=%d", argc);
            return 2;
        }
    } else if (argc < 3) {
        owner = sexos_nvk_probe_self_owner();
        slot = sexos_nvk_probe_gpu_slot();
    } else {
        probe_logf("step=args res=too_many argc=%d", argc);
        return 2;
    }

    probe_logf("step=start owner=%" PRIu64 " slot=%" PRIu64, owner, slot);

    struct sexos_nvk_dispatcher dispatcher = {0};
    struct nvk_sexos_inbox inbox = {&dispatcher, (uint32_t)owner, pump, &dispatcher};
    if (owner && sexos_nvk_dispatcher_init(&dispatcher, (uint32_t)owner, slot))
        nvk_sexos_set_inbox(&inbox);

    struct nvk_sexos_v3_transport transport = {
        .call = live_v3_call,
        .alloc_pages = live_alloc_pages,
        .free_pages = live_free_pages,
        .ctx = NULL,
    };
    nvk_sexos_set_v3_transport(&transport);

    int ok = 0;
    VkInstance instance = VK_NULL_HANDLE;
    struct nvkmd_pdev *pdev = NULL;
    struct nvkmd_dev *dev = NULL;
    struct nvkmd_mem *mem = NULL;
    struct nvkmd_va *va = NULL;
    struct nvkmd_ctx *ctx = NULL;
    void *cpu = NULL;
    bool bound = false;

    /* Step 1: Real Mesa vkCreateInstance via ICD entrypoint. */
    PFN_vkCreateInstance create = (PFN_vkCreateInstance)
        vk_icdGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    VkResult inst_res = create ? create(&info, NULL, &instance)
                               : VK_ERROR_INITIALIZATION_FAILED;
    probe_logf("step=vkCreateInstance res=%d", (int)inst_res);

    /* Step 2: Query authenticated device_info_v2 snapshot from PD53. */
    struct nvkmd_sexos_candidate cand = {0};
    VkResult cand_res = nvkmd_sexos_query_candidate_v2(&cand);
    probe_logf("step=device_info_v2 res=%d missing=0x%x chipset=0x%x dev=0x%x sm=%u gpc=%u tpc=%u vram=%" PRIu64,
               (int)cand_res, cand.missing, cand.info.chipset,
               cand.info.device_id, (unsigned)cand.info.sm,
               (unsigned)cand.info.gpc_count, (unsigned)cand.info.tpc_count,
               cand.info.vram_size_B);

    /* Step 3: Create physical device. */
    VkResult pdev_res = nvkmd_sexos_try_create_pdev(NULL, &pdev);
    probe_logf("step=create_pdev res=%d pdev=%d", (int)pdev_res, pdev != NULL ? 1 : 0);

    /* Step 4: Create logical device (v3 Open). */
    if (pdev != NULL) {
        VkResult dev_res = pdev->ops->create_dev(pdev, NULL, &dev);
        probe_logf("step=create_dev res=%d dev=%d", (int)dev_res, dev != NULL ? 1 : 0);
    }

    /* Step 5: Full N1 lifecycle (alloc_mem -> map -> alloc_va -> bind_mem ->
     * create_ctx -> push Ampere semaphore release -> exec -> sync -> readback). */
    if (dev != NULL) {
        uint64_t t0 = sexos_nvk_probe_ticks_ms();
        VkResult r = dev->ops->alloc_mem(dev, NULL, 4096, 4096,
                                         NVKMD_MEM_LOCAL | NVKMD_MEM_CAN_MAP,
                                         &mem);
        if (r != VK_SUCCESS || !mem) {
            probe_logf("step=alloc_mem res=%d", (int)r);
            goto cleanup;
        }

        r = mem->ops->map(mem, NULL, NVKMD_MEM_MAP_RDWR, NULL, &cpu);
        if (r != VK_SUCCESS || !cpu) {
            probe_logf("step=map res=%d", (int)r);
            goto cleanup;
        }

        r = dev->ops->alloc_va(dev, NULL, NVKMD_VA_ALLOC_FIXED, 0,
                               4096, 4096, NVK_PROBE_FIXTURE_VA, &va);
        if (r != VK_SUCCESS || !va) {
            probe_logf("step=alloc_va res=%d", (int)r);
            goto cleanup;
        }

        r = va->ops->bind_mem(va, NULL, 0, mem, 0, 4096);
        if (r != VK_SUCCESS) {
            probe_logf("step=bind_mem res=%d va=0x%" PRIx64, (int)r, va->addr);
            goto cleanup;
        }
        bound = true;

        r = dev->ops->create_ctx(dev, NULL, NVKMD_ENGINE_COMPUTE, &ctx);
        if (r != VK_SUCCESS || !ctx) {
            probe_logf("step=create_ctx res=%d", (int)r);
            goto cleanup;
        }

        /* 6-word Ampere semaphore release pushbuffer (open-gpu-doc clc56f.h):
         * SEM_ADDR_LO/HI = va->addr + 0x800, PAYLOAD_LO = 0x5ec00001,
         * SEM_EXECUTE = RELEASE (1) | RELEASE_WFI (1 << 20). */
        const uint64_t target = va->addr + NVK_PROBE_TARGET_OFF;
        const uint32_t push[6] = {
            (UINT32_C(1) << 29) | (UINT32_C(3) << 16) | (UINT32_C(0x5c) >> 2),
            (uint32_t)(target & UINT32_MAX),
            (uint32_t)(target >> 32),
            NVK_PROBE_EXPECTED_WORD,
            (UINT32_C(1) << 29) | (UINT32_C(1) << 16) | (UINT32_C(0x6c) >> 2),
            UINT32_C(1) | (UINT32_C(1) << 20),
        };
        volatile uint32_t *words = (volatile uint32_t *)cpu;
        for (unsigned i = 0; i < 6; i++)
            words[i] = push[i];
        words[NVK_PROBE_TARGET_OFF / 4] = 0;
        __atomic_thread_fence(__ATOMIC_SEQ_CST);

        struct nvkmd_ctx_exec exec = {
            .addr = va->addr,
            .size_B = (uint32_t)sizeof(push),
            .no_prefetch = false,
        };
        r = ctx->ops->exec(ctx, NULL, 1, &exec);
        if (r == VK_SUCCESS)
            r = ctx->ops->sync(ctx, NULL);

        uint64_t ms = sexos_nvk_probe_ticks_ms() - t0;
        uint32_t word = *(volatile uint32_t *)((uint8_t *)cpu + NVK_PROBE_TARGET_OFF);
        probe_logf("step=n1_exec res=%d word=0x%08" PRIx32 " expected=0x%08" PRIx32 " ms=%" PRIu64,
                   (int)r, word, NVK_PROBE_EXPECTED_WORD, ms);
        if (inst_res == VK_SUCCESS && r == VK_SUCCESS && word == NVK_PROBE_EXPECTED_WORD)
            ok = 1;
    }

cleanup:
    if (ctx)
        ctx->ops->destroy(ctx);
    if (va && bound)
        (void)va->ops->unbind(va, NULL, 0, 4096);
    if (va)
        va->ops->free(va);
    if (mem && cpu)
        mem->ops->unmap(mem, NVKMD_MEM_MAP_RDWR, cpu);
    if (mem)
        mem->ops->free(mem);
    if (dev)
        dev->ops->destroy(dev);
    if (pdev)
        pdev->ops->destroy(pdev);
    if (instance != VK_NULL_HANDLE) {
        PFN_vkDestroyInstance destroy = (PFN_vkDestroyInstance)
            vk_icdGetInstanceProcAddr(instance, "vkDestroyInstance");
        if (destroy)
            destroy(instance, NULL);
    }
    nvk_sexos_set_v3_transport(NULL);
    nvk_sexos_set_inbox(NULL);
    probe_logf("step=done ok=%d", ok);
    return ok ? 0 : 1;
}
