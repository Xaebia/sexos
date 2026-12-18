/* SPDX-License-Identifier: GPL-3.0-only */
/*
 * SexOS host platform helpers for WebKit/JavaScriptCore (not WebCore PAL).
 *
 * Provides:
 *  - WTF OS(SEXOS) threading & VM page allocation helpers over sex-libc/sex-std
 *  - Minimal PlatformDisplay framebuffer surface descriptor
 *  - Explicit delegation hooks where host HTTP/graphics/time calls route back to
 *    Kaleidoscope (apps/web) and sex-fetch.
 *
 * NOTE (Rule 4 honesty): No WebCore source is compiled yet.
 * sexos_webcore_is_full_engine() MUST remain 0 until genuine WebCore DOM+Paint
 * renders pixels on SexOS hardware.
 */
#ifndef SEXOS_HOST_PLATFORM_H
#define SEXOS_HOST_PLATFORM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SexosPlatformDisplay SexosPlatformDisplay;

typedef int32_t (*SexosHostNetworkFetchFn)(
    void *userdata,
    const char *method,
    const char *url,
    const char *headers,
    char *out_buf,
    size_t out_cap,
    size_t *out_len
);

typedef int32_t (*SexosHostPresentFrameFn)(
    void *userdata,
    const uint32_t *argb_pixels,
    uint32_t width,
    uint32_t height,
    uint32_t stride_pixels
);

typedef uint64_t (*SexosHostNowMsFn)(void *userdata);

typedef struct SexosHostPlatformHooks {
    void *userdata;
    /* Delegates network requests to Kaleidoscope / sex-fetch. */
    SexosHostNetworkFetchFn network_fetch;
    /* Delegates RGBA8888 surface presentation to Kaleidoscope's framebuffer. */
    SexosHostPresentFrameFn present_frame;
    /* Monotonic millisecond clock from sex_pdx::get_ticks(). */
    SexosHostNowMsFn now_ms;
} SexosHostPlatformHooks;

/* WTF OS(SEXOS) VM page allocation & threading helpers (no WRPKRU, no fork). */
size_t sexos_wtf_page_size(void);
void *sexos_wtf_vm_reserve(size_t bytes);
int32_t sexos_wtf_vm_commit(void *ptr, size_t bytes);
int32_t sexos_wtf_vm_decommit(void *ptr, size_t bytes);
void sexos_wtf_vm_release(void *ptr, size_t bytes);
int32_t sexos_wtf_thread_stack_bounds(void **out_origin, void **out_end);
uint64_t sexos_wtf_current_thread_id(void);

/* Minimal host display surface descriptor & delegation hooks. */
SexosPlatformDisplay *sexos_platform_display_create(uint32_t width, uint32_t height, uint32_t scale_pct);
void sexos_platform_display_resize(SexosPlatformDisplay *display, uint32_t width, uint32_t height, uint32_t scale_pct);
void sexos_platform_display_dimensions(const SexosPlatformDisplay *display, uint32_t *out_w, uint32_t *out_h, uint32_t *out_scale_pct);
int32_t sexos_platform_display_present(
    SexosPlatformDisplay *display,
    const uint32_t *argb_pixels,
    uint32_t width,
    uint32_t height,
    uint32_t stride_pixels
);
void sexos_platform_display_destroy(SexosPlatformDisplay *display);

int32_t sexos_host_platform_init(const SexosHostPlatformHooks *hooks);
int32_t sexos_host_platform_fetch(
    const char *method,
    const char *url,
    const char *headers,
    char *out_buf,
    size_t out_cap,
    size_t *out_len
);
uint64_t sexos_host_platform_now_ms(void);
int32_t sexos_host_platform_status(char *out_buf, size_t out_cap, size_t *out_len);

/* Always 0 until full WebCore DOM+Paint is genuinely rendering pixels. */
int32_t sexos_webcore_is_full_engine(void);

#ifdef __cplusplus
}
#endif

#endif /* SEXOS_HOST_PLATFORM_H */
