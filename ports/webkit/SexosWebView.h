/* SPDX-License-Identifier: GPL-3.0-only */
#ifndef SEXOS_WEBVIEW_H
#define SEXOS_WEBVIEW_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Matches crates/sex-pdx/src/gpu_direct.rs OP_SWAPCHAIN_* opcodes. */
#define SEXOS_OP_SWAPCHAIN_QUERY_CAPS 0x53574331ULL
#define SEXOS_OP_SWAPCHAIN_REGISTER_IMAGE 0x53574332ULL
#define SEXOS_OP_SWAPCHAIN_PRESENT 0x53574333ULL

#define SEXOS_WEBKIT_MAX_DIRTY_RECTS 8

/* Network bridge status / error codes (matches POSIX negative errno conventions). */
#define SEXOS_NET_OK 0
#define SEXOS_NET_ERR_DENIED -13  /* Missing +net grant or PKU/Shields refusal */
#define SEXOS_NET_ERR_INVALID -22 /* Disallowed scheme or malformed URL */
#define SEXOS_NET_ERR_FAILED -5   /* Transport / TLS failure */

typedef enum SexosPixelFormat {
    SEXOS_PIXEL_XRGB8888 = 0,
    SEXOS_PIXEL_ARGB8888 = 1,
    SEXOS_PIXEL_DMABUF_CAP = 2,
} SexosPixelFormat;

typedef struct SexosDirtyRect {
    int32_t x;
    int32_t y;
    uint32_t w;
    uint32_t h;
} SexosDirtyRect;

typedef struct SexosWebFrame {
    const uint32_t *pixels;
    uint32_t width;
    uint32_t height;
    uint32_t stride_pixels;
    uint32_t format;
    uint64_t sequence;
    uint64_t dmabuf_cap_handle;
    uint32_t swapchain_flags;
    uint32_t dirty_count;
    SexosDirtyRect dirty_rects[SEXOS_WEBKIT_MAX_DIRTY_RECTS];
} SexosWebFrame;

typedef enum SexosInputKind {
    SEXOS_INPUT_KEY_DOWN = 1,
    SEXOS_INPUT_KEY_UP = 2,
    SEXOS_INPUT_POINTER_MOVE = 3,
    SEXOS_INPUT_POINTER_DOWN = 4,
    SEXOS_INPUT_POINTER_UP = 5,
    SEXOS_INPUT_SCROLL = 6,
    SEXOS_INPUT_RESIZE = 7,
} SexosInputKind;

typedef struct SexosInputEvent {
    uint32_t kind;
    uint32_t code;
    uint32_t modifiers;
    uint32_t button;
    int32_t x;
    int32_t y;
    int32_t scroll_dx;
    int32_t scroll_dy;
    uint32_t utf8_len;
    char utf8[8];
} SexosInputEvent;

typedef struct SexosNetResponse {
    int32_t status_code;
    int32_t err_code;
    char *final_url;
    uint8_t *body;
    size_t body_len;
} SexosNetResponse;

typedef struct SexosNetCallbacks {
    void *userdata;
    /*
     * Fetch a URL through Kaleidoscope's sex-fetch / sex-tls pipeline under
     * the caller's SexOS +net & PKU grants. Returns 0 on transport completion
     * (HTTP status in resp->status_code) or negative SEXOS_NET_ERR_*.
     */
    int32_t (*fetch)(void *userdata,
                     const char *method,
                     const char *url,
                     const char *headers_raw,
                     const uint8_t *body,
                     size_t body_len,
                     SexosNetResponse *out_resp);
    void (*free_response)(void *userdata, SexosNetResponse *resp);
} SexosNetCallbacks;

typedef struct SexosPlatformCallbacks {
    void *userdata;
    /* Optional PDX swapchain call bridge (OP_SWAPCHAIN_* to sexdisplay). */
    int32_t (*swapchain_call)(void *userdata,
                              uint64_t opcode,
                              uint64_t arg0,
                              uint64_t arg1,
                              uint64_t arg2,
                              uint64_t *out_val);
    /* Optional PDX IPC channel for WebProcess / NetworkProcess capability messages. */
    int32_t (*pdx_ipc_send)(void *userdata,
                            uint32_t target_pid,
                            uint64_t opcode,
                            uint64_t arg0,
                            uint64_t arg1);
} SexosPlatformCallbacks;

typedef struct SexosWebStatus {
    uint8_t loading;
    uint8_t can_go_back;
    uint8_t can_go_forward;
    uint8_t faulted;
    uint8_t full_engine;
    uint8_t swapchain_ready;
    uint16_t reserved;
    uint32_t progress_pct;
    int32_t web_process_pid;
    int32_t network_process_pid;
    int32_t scroll_y;
    char url[1024];
    char title[256];
    char error[256];
} SexosWebStatus;

typedef struct SexosWebView SexosWebView;

SexosWebView *sexos_webkit_create(uint32_t width,
                                  uint32_t height,
                                  const SexosNetCallbacks *net_cb,
                                  const SexosPlatformCallbacks *plat_cb);
void sexos_webkit_destroy(SexosWebView *view);

int32_t sexos_webkit_navigate(SexosWebView *view, const char *url);
int32_t sexos_webkit_load_html(SexosWebView *view, const char *html, const char *base_url);
int32_t sexos_webkit_go_back(SexosWebView *view);
int32_t sexos_webkit_go_forward(SexosWebView *view);
int32_t sexos_webkit_reload(SexosWebView *view);
void sexos_webkit_stop(SexosWebView *view);

void sexos_webkit_resize(SexosWebView *view, uint32_t width, uint32_t height);
void sexos_webkit_send_input(SexosWebView *view, const SexosInputEvent *ev);
void sexos_webkit_tick(SexosWebView *view, uint64_t now_ms);

int32_t sexos_webkit_acquire_frame(SexosWebView *view, SexosWebFrame *out_frame);
void sexos_webkit_get_status(const SexosWebView *view, SexosWebStatus *out_status);
int32_t sexos_webkit_bind_swapchain(SexosWebView *view, uint64_t dmabuf_cap_handle, uint32_t flags);
int32_t sexos_webkit_webprocess_faulted(const SexosWebView *view);
int32_t sexos_webkit_is_full_engine(void);

#ifdef __cplusplus
}
#endif

#endif /* SEXOS_WEBVIEW_H */
