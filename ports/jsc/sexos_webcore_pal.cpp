/* SPDX-License-Identifier: GPL-3.0-only */
#include "sexos_webcore_pal.h"
#include "sexos_jsc_platform.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <pthread.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>

namespace {

std::atomic<bool> g_pal_initialized{false};
SexosWebCorePalHooks g_pal_hooks{};

constexpr size_t kPageSize = 4096;

size_t align_page(size_t bytes) {
    if (bytes == 0)
        return 0;
    return (bytes + (kPageSize - 1)) & ~(kPageSize - 1);
}

void write_status_str(const std::string &s, char *out_buf, size_t out_cap, size_t *out_len) {
    if (out_len)
        *out_len = s.size();
    if (!out_buf || out_cap == 0)
        return;
    size_t n = std::min(out_cap - 1, s.size());
    if (n > 0)
        std::memcpy(out_buf, s.data(), n);
    out_buf[n] = '\0';
}

} // namespace

struct SexosPlatformDisplay {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t scale_pct = 100;
    uint64_t presented_frames = 0;
};

extern "C" {

size_t sexos_wtf_page_size(void) {
    long sz = ::sysconf(_SC_PAGESIZE);
    return sz > 0 ? static_cast<size_t>(sz) : kPageSize;
}

void *sexos_wtf_vm_reserve(size_t bytes) {
    size_t aligned = align_page(bytes);
    if (aligned == 0)
        return nullptr;
    void *ptr = ::mmap(nullptr, aligned, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    return ptr == MAP_FAILED ? nullptr : ptr;
}

int32_t sexos_wtf_vm_commit(void *ptr, size_t bytes) {
    size_t aligned = align_page(bytes);
    if (!ptr || aligned == 0)
        return -22;
    return ::mprotect(ptr, aligned, PROT_READ | PROT_WRITE) == 0 ? 0 : -1;
}

int32_t sexos_wtf_vm_decommit(void *ptr, size_t bytes) {
    size_t aligned = align_page(bytes);
    if (!ptr || aligned == 0)
        return -22;
    return ::mprotect(ptr, aligned, PROT_NONE) == 0 ? 0 : -1;
}

void sexos_wtf_vm_release(void *ptr, size_t bytes) {
    size_t aligned = align_page(bytes);
    if (!ptr || aligned == 0)
        return;
    (void)::munmap(ptr, aligned);
}

int32_t sexos_wtf_thread_stack_bounds(void **out_origin, void **out_end) {
    if (!out_origin || !out_end)
        return -22;
#ifdef __sexos__
    return sexos_jsc_stack_bounds(out_origin, out_end) == 0 ? 0 : -1;
#else
    /* Host-side smoke fallback when sex-libc pthread_ext is not linked. */
    uint8_t stack_anchor = 0;
    uintptr_t sp = reinterpret_cast<uintptr_t>(&stack_anchor);
    *out_origin = reinterpret_cast<void *>(sp + (64 * 1024));
    *out_end = reinterpret_cast<void *>(sp > (8 * 1024 * 1024) ? sp - (8 * 1024 * 1024) : 0);
    return 0;
#endif
}

uint64_t sexos_wtf_current_thread_id(void) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(::pthread_self()));
}

SexosPlatformDisplay *sexos_platform_display_create(uint32_t width, uint32_t height, uint32_t scale_pct) {
    auto *d = new SexosPlatformDisplay();
    d->width = width;
    d->height = height;
    d->scale_pct = scale_pct == 0 ? 100 : scale_pct;
    return d;
}

void sexos_platform_display_resize(SexosPlatformDisplay *display, uint32_t width, uint32_t height, uint32_t scale_pct) {
    if (!display)
        return;
    display->width = width;
    display->height = height;
    if (scale_pct > 0)
        display->scale_pct = scale_pct;
}

void sexos_platform_display_dimensions(const SexosPlatformDisplay *display, uint32_t *out_w, uint32_t *out_h, uint32_t *out_scale_pct) {
    if (!display)
        return;
    if (out_w)
        *out_w = display->width;
    if (out_h)
        *out_h = display->height;
    if (out_scale_pct)
        *out_scale_pct = display->scale_pct;
}

int32_t sexos_platform_display_present(
    SexosPlatformDisplay *display,
    const uint32_t *argb_pixels,
    uint32_t width,
    uint32_t height,
    uint32_t stride_pixels
) {
    if (!display || !argb_pixels || width == 0 || height == 0 || stride_pixels < width)
        return -22;
    /* WebCore graphics PAL delegates frame presentation to Kaleidoscope's window surface. */
    if (!g_pal_initialized.load(std::memory_order_acquire) || !g_pal_hooks.present_frame)
        return -38;
    int32_t rc = g_pal_hooks.present_frame(
        g_pal_hooks.userdata,
        argb_pixels,
        width,
        height,
        stride_pixels
    );
    if (rc == 0)
        display->presented_frames += 1;
    return rc;
}

void sexos_platform_display_destroy(SexosPlatformDisplay *display) {
    delete display;
}

int32_t sexos_webcore_pal_init(const SexosWebCorePalHooks *hooks) {
    if (!hooks)
        return -22;
    g_pal_hooks = *hooks;
    g_pal_initialized.store(true, std::memory_order_release);
    return 0;
}

int32_t sexos_webcore_pal_fetch(
    const char *method,
    const char *url,
    const char *headers,
    char *out_buf,
    size_t out_cap,
    size_t *out_len
) {
    if (!method || !url)
        return -22;
    /* WebCore network PAL delegates HTTP/TLS fetches to Kaleidoscope / sex-fetch. */
    if (!g_pal_initialized.load(std::memory_order_acquire) || !g_pal_hooks.network_fetch)
        return -38;
    return g_pal_hooks.network_fetch(
        g_pal_hooks.userdata,
        method,
        url,
        headers ? headers : "",
        out_buf,
        out_cap,
        out_len
    );
}

uint64_t sexos_webcore_pal_now_ms(void) {
    if (g_pal_initialized.load(std::memory_order_acquire) && g_pal_hooks.now_ms)
        return g_pal_hooks.now_ms(g_pal_hooks.userdata);
    return 0;
}

int32_t sexos_webcore_pal_status(char *out_buf, size_t out_cap, size_t *out_len) {
    const bool ready = g_pal_initialized.load(std::memory_order_acquire);
    std::string status = std::string("wtf+jsc+webcore_pal(init=")
        + (ready ? "1" : "0")
        + ",net_delegate=" + (ready && g_pal_hooks.network_fetch ? "sex-fetch" : "unset")
        + ",gfx_delegate=" + (ready && g_pal_hooks.present_frame ? "kaleidoscope" : "unset")
        + ",full_engine=0)";
    write_status_str(status, out_buf, out_cap, out_len);
    return 0;
}

int32_t sexos_webcore_is_full_engine(void) {
    /* Rule 4: never report 1 until genuine WebCore DOM+Paint renders pixels. */
    return 0;
}

} // extern "C"
