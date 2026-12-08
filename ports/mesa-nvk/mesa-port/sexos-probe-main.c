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
#include <string.h>

#ifdef __sexos__
#include "compute_add_one_spv.h"
#include "nak.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/macros.h"
#include "util/ralloc.h"
#endif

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

#ifdef __sexos__
static bool probe_lower_descriptors(nir_builder *b,
                                    nir_intrinsic_instr *intrin,
                                    void *data)
{
    (void)data;
    switch (intrin->intrinsic) {
    case nir_intrinsic_vulkan_resource_index: {
        b->cursor = nir_before_instr(&intrin->instr);
        nir_def *zero = nir_imm_zero(b, intrin->def.num_components,
                                     intrin->def.bit_size);
        nir_def_rewrite_uses(&intrin->def, zero);
        nir_instr_remove(&intrin->instr);
        return true;
    }
    case nir_intrinsic_load_vulkan_descriptor: {
        b->cursor = nir_before_instr(&intrin->instr);
        /* 64-bit SSBO base address in cbuf 1 offset 0, paired with
         * (size=0x1000, offset=0) for nir_address_format_64bit_global_32bit_offset. */
        nir_def *base = nir_ldc_nv(b, 2, 32,
                                   nir_imm_int(b, 1), nir_imm_int(b, 0),
                                   .align_mul = 8, .align_offset = 0);
        nir_def *desc = nir_vec4(b,
                                 nir_channel(b, base, 0),
                                 nir_channel(b, base, 1),
                                 nir_imm_int(b, 0x1000),
                                 nir_imm_int(b, 0));
        if (intrin->def.num_components < 4)
            desc = nir_trim_vector(b, desc, intrin->def.num_components);
        nir_def_rewrite_uses(&intrin->def, desc);
        nir_instr_remove(&intrin->instr);
        return true;
    }
    default:
        return false;
    }
}

static VkResult probe_run_nak_compile(const struct nv_device_info *dev_info)
{
    VkResult res = VK_ERROR_INITIALIZATION_FAILED;
    struct nak_compiler *nak = NULL;
    nir_shader *nir = NULL;
    struct nak_shader_bin *bin = NULL;
    uint32_t qmd[64] = {0};
    uint64_t first_qword = 0;
    uint64_t t0 = sexos_nvk_probe_ticks_ms();

    glsl_type_singleton_init_or_ref();
    probe_logf("step=nak_sub phase=create_compiler sm=%u", (unsigned)dev_info->sm);

    nak = nak_compiler_create(dev_info);
    if (!nak)
        goto out;
    probe_logf("step=nak_sub phase=spirv_to_nir words=%u", (unsigned)ARRAY_SIZE(compute_add_one_spv));

    const struct spirv_to_nir_options spirv_opts = {
        .ssbo_addr_format = nir_address_format_64bit_global_32bit_offset,
        .phys_ssbo_addr_format = nir_address_format_64bit_global,
        .ubo_addr_format = nir_address_format_64bit_global_32bit_offset,
        .shared_addr_format = nir_address_format_32bit_offset,
        .min_ssbo_alignment = 16,
        .min_ubo_alignment = 64,
    };
    nir = spirv_to_nir(compute_add_one_spv, ARRAY_SIZE(compute_add_one_spv),
                       NULL, 0, MESA_SHADER_COMPUTE, "main",
                       &spirv_opts, nak_nir_options(nak));
    if (!nir)
        goto out;
    probe_logf("step=nak_sub phase=lower_io");

    NIR_PASS(_, nir, nir_lower_returns);
    NIR_PASS(_, nir, nir_lower_io_to_temporaries,
             nir_shader_get_entrypoint(nir), true, false);
    NIR_PASS(_, nir, nir_shader_intrinsics_pass,
             probe_lower_descriptors, nir_metadata_none, NULL);
    NIR_PASS(_, nir, nir_lower_explicit_io,
             nir_var_mem_ssbo, nir_address_format_64bit_global_32bit_offset);
    NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
    probe_logf("step=nak_sub phase=preprocess_nir");
    nak_preprocess_nir(nir, nak);
    probe_logf("step=nak_sub phase=compile_shader");

    bin = nak_compile_shader(nir, false, nak, 0, NULL);
    if (!bin || bin->code_size == 0 || !bin->code)
        goto out;
    probe_logf("step=nak_sub phase=fill_qmd code_size=%u", bin->code_size);

    if (bin->code_size >= sizeof(first_qword))
        memcpy(&first_qword, bin->code, sizeof(first_qword));

    struct nak_qmd_info qmd_info = {
        .addr = NVK_PROBE_FIXTURE_VA,
        .smem_size = bin->info.cs.smem_size,
        .smem_max = 48 * 1024,
        .global_size = {1, 1, 1},
    };
    nak_fill_qmd(dev_info, &bin->info, &qmd_info, qmd, sizeof(qmd));
    res = VK_SUCCESS;

out:
    probe_logf("step=nak_compile res=%d sm=%u code_size=%u instrs=%u gprs=%u first_qword=0x%016" PRIx64 " qmd_dw0=0x%08" PRIx32 " ms=%" PRIu64,
               (int)res,
               bin ? (unsigned)bin->info.sm : (unsigned)dev_info->sm,
               bin ? bin->code_size : 0u,
               bin ? bin->info.num_instrs : 0u,
               bin ? (unsigned)bin->info.num_gprs : 0u,
               first_qword,
               qmd[0],
               sexos_nvk_probe_ticks_ms() - t0);

    if (bin)
        nak_shader_bin_destroy(bin);
    if (nir)
        ralloc_free(nir);
    if (nak)
        nak_compiler_destroy(nak);
    glsl_type_singleton_decref();
    return res;
}
#endif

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
    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "nvk_sexos_probe",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
    };
    VkResult inst_res = create ? create(&info, NULL, &instance)
                               : VK_ERROR_INITIALIZATION_FAILED;
    probe_logf("step=vkCreateInstance res=%d", (int)inst_res);

    /* Step 1b: Real Vulkan vkEnumeratePhysicalDevices + properties/memory/queue queries. */
    bool vk_enum_ok = false;
    if (inst_res == VK_SUCCESS && instance != VK_NULL_HANDLE) {
        PFN_vkEnumeratePhysicalDevices enum_devs = (PFN_vkEnumeratePhysicalDevices)
            vk_icdGetInstanceProcAddr(instance, "vkEnumeratePhysicalDevices");
        PFN_vkGetPhysicalDeviceProperties get_props = (PFN_vkGetPhysicalDeviceProperties)
            vk_icdGetInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties");
        PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props = (PFN_vkGetPhysicalDeviceMemoryProperties)
            vk_icdGetInstanceProcAddr(instance, "vkGetPhysicalDeviceMemoryProperties");
        PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qprops = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)
            vk_icdGetInstanceProcAddr(instance, "vkGetPhysicalDeviceQueueFamilyProperties");

        uint32_t phys_count = 0;
        VkPhysicalDevice phys_dev = VK_NULL_HANDLE;
        VkPhysicalDeviceProperties props = {0};
        VkPhysicalDeviceMemoryProperties mem_props = {0};
        uint32_t qf_count = 0;
        uint64_t vram_heap = 0;

        VkResult enum_res = enum_devs ? enum_devs(instance, &phys_count, NULL)
                                      : VK_ERROR_INITIALIZATION_FAILED;
        if (enum_res == VK_SUCCESS && phys_count >= 1) {
            uint32_t one = 1;
            enum_res = enum_devs(instance, &one, &phys_dev);
            if ((enum_res == VK_SUCCESS || enum_res == VK_INCOMPLETE) &&
                phys_dev != VK_NULL_HANDLE && get_props && get_mem_props) {
                get_props(phys_dev, &props);
                get_mem_props(phys_dev, &mem_props);
                for (uint32_t i = 0; i < mem_props.memoryHeapCount; i++) {
                    if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                        vram_heap = mem_props.memoryHeaps[i].size;
                        break;
                    }
                }
                if (get_qprops)
                    get_qprops(phys_dev, &qf_count, NULL);
                if (phys_count == 1 && props.vendorID == 0x10de &&
                    props.deviceID != 0 && vram_heap > 0 && qf_count >= 1) {
                    vk_enum_ok = true;
                }
            }
        }
        probe_logf("step=vkEnumeratePhysicalDevices count=%u vendor=0x%04x device=0x%04x api=0x%x vram_heap=%" PRIu64 " name=%s",
                   phys_count, props.vendorID, props.deviceID, props.apiVersion,
                   vram_heap, props.deviceName);
    }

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
        if (inst_res == VK_SUCCESS && vk_enum_ok && r == VK_SUCCESS && word == NVK_PROBE_EXPECTED_WORD)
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
#ifdef __sexos__
    /* Step 6: Run on-device SPIR-V -> NIR -> NAK SM 86 SASS + QMD compilation
     * after releasing the v3 session so any assert never leaks GPU pins. */
    if (ok) {
        if (probe_run_nak_compile(&cand.info) != VK_SUCCESS)
            ok = 0;
    }
#endif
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
