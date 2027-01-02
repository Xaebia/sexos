/* SPDX-License-Identifier: MIT */
/*
 * SexOS WSI platform bridge (VK_SEXOS_surface + VK_KHR_swapchain) connecting
 * Mesa's wsi_common swapchain images to sexos_nvk_swapchain and Silk Shell /
 * sexdisplay presentation.
 */
#ifndef SEXOS_NVK_WSI_H
#define SEXOS_NVK_WSI_H 1

#include "sexos_nvk_swapchain.h"

#ifdef __cplusplus
extern "C" {
#endif

struct sexos_nvk_wsi_ops {
   bool (*open_window)(const char *title, uint32_t *out_w, uint32_t *out_h);
   bool (*present_bgra)(const uint32_t *bgra, uint32_t w, uint32_t h);
   void (*close_window)(void);
   bool (*display_call)(void *user, uint64_t opcode, const uint64_t words[3], uint64_t *out_reply);
   void *user;
   /* Shows the window's page at w x h without copying pixels into it: Display
    * draws the presented GPU image there instead (present reply COMPOSED). */
   bool (*show_only)(uint32_t w, uint32_t h);
   /* True once Display took the picture shown last. Without it every present
    * asks Display. */
   bool (*window_ready)(void);
   /* Sends a message to Display without waiting for its answer. */
   bool (*display_send)(uint64_t opcode, const uint64_t words[3]);
   /* Display's present answers that came since the last call: their count, and
    * the newest in *last. Never waits. */
   uint32_t (*display_answers)(uint64_t *last);
};

/* Presents in a row without any answer from Display before a composed
 * swapchain goes back to asking (and waiting) on every present. */
#define SEXOS_NVK_WSI_UNANSWERED_MAX 8u

/* Present reply from Display: the desktop compositor draws the image straight
 * from GPU memory, so no CPU copy into the window is needed. */
#define SEXOS_NVK_WSI_PRESENT_COMPOSED UINT64_C(0x5357434300000001)

/* After Display declined to draw an image itself, this many frames it takes
 * are copied before it is asked again. */
#define SEXOS_NVK_WSI_ASK_AGAIN 60u

/* A window the program already owns (an SDL window, a Windows program's
 * window in Crossdress). Bound to a surface id before the surface is created,
 * it receives every presented frame; the surface then opens no window of its
 * own. Rows are `stride_bytes` apart, pixels are B8G8R8A8. */
struct sexos_nvk_wsi_target {
   uint32_t width;
   uint32_t height;
   bool (*present)(void *user, const uint32_t *bgra, uint32_t w, uint32_t h, uint32_t stride_bytes);
   void *user;
};

#define SEXOS_NVK_WSI_MAX_TARGETS 16u

struct sexos_nvk_surface {
   uint32_t surface_id;
   uint64_t display_channel;
   struct sexos_surface_caps caps;
   uint32_t width;
   uint32_t height;
   bool owns_window;
   bool has_target;
   struct sexos_nvk_wsi_target target;
};

struct sexos_nvk_wsi_swapchain {
   struct sexos_nvk_swapchain sc;
   struct sexos_nvk_surface *surface;
   uint64_t image_handles[SEXOS_SWAPCHAIN_MAX_IMAGES];
   void *image_ptrs[SEXOS_SWAPCHAIN_MAX_IMAGES];
   uint32_t stride_bytes[SEXOS_SWAPCHAIN_MAX_IMAGES];
   /* Images registered as NVK objects (sexos_nvk_wsi_set_image_object). */
   bool gpu_object[SEXOS_SWAPCHAIN_MAX_IMAGES];
   /* Display's answer to the last message sent (0 when there is no Display link). */
   uint64_t last_reply;
   /* The present under way is told to Display, which costs a round trip. */
   bool ask_display;
   uint32_t ask_in;
   /* Display composed this swapchain's last answered present: presents go out
    * without waiting, and its answer is read at the next present. */
   bool composed;
   /* A present went out without waiting and no answer has come yet. */
   bool awaiting;
   uint32_t unanswered;
   /* Whether the GPU has finished an image; `wait`: return only once it has. */
   bool (*image_done)(void *user, uint32_t image_index, bool wait);
   void *image_done_user;
   /* Presented images that are not shown yet, oldest first. */
   uint8_t pending[SEXOS_SWAPCHAIN_MAX_IMAGES], pending_count;
   uint8_t pending_flags[SEXOS_SWAPCHAIN_MAX_IMAGES];
   /* What showing one of them said, for the next present. */
   enum sexos_swapchain_status pending_status;
   struct sexos_nvk_wsi_swapchain *next_pending;
};

void sexos_nvk_wsi_set_ops(const struct sexos_nvk_wsi_ops *ops);

/* Bind (or with NULL, unbind) the program's own window to a nonzero surface
 * id; pass that id as VkSexosSurfaceCreateInfo.surfaceId. False when the id is
 * zero, the target has no size or present call, or the table is full. */
bool sexos_nvk_wsi_bind_surface(uint32_t surface_id, const struct sexos_nvk_wsi_target *target);

enum sexos_swapchain_status
sexos_nvk_wsi_open_surface(uint32_t surface_id,
                           uint64_t display_channel,
                           struct sexos_nvk_surface *out_surface);

void sexos_nvk_wsi_close_surface(struct sexos_nvk_surface *surface);

/* Refresh a bound surface's width/height/target from the latest
 * sexos_nvk_wsi_bind_surface call for its surface_id. Returns true if the
 * surface dimensions changed. */
bool sexos_nvk_wsi_sync_surface_size(struct sexos_nvk_surface *surface);

enum sexos_swapchain_status
sexos_nvk_wsi_create_swapchain(struct sexos_nvk_surface *surface,
                               enum sexos_present_mode mode,
                               enum sexos_swapchain_format fmt,
                               uint16_t width,
                               uint16_t height,
                               uint8_t image_count,
                               const uint64_t *image_handles,
                               void *const *image_cpu_ptrs,
                               const uint32_t *strides,
                               struct sexos_nvk_wsi_swapchain *out_wsi_sc);

enum sexos_swapchain_status
sexos_nvk_wsi_get_swapchain_images(const struct sexos_nvk_wsi_swapchain *wsi_sc,
                                   uint32_t *p_count,
                                   uint64_t *out_images);

enum sexos_swapchain_status
sexos_nvk_wsi_acquire(struct sexos_nvk_wsi_swapchain *wsi_sc,
                      uint32_t *out_index);

enum sexos_swapchain_status
sexos_nvk_wsi_present(struct sexos_nvk_wsi_swapchain *wsi_sc,
                      uint32_t image_index,
                      uint8_t flags,
                      const uint32_t *pixels_override,
                      uint32_t stride_bytes,
                      struct sexos_present_token *out_token);

/* Presents an image the GPU may still be drawing. Normally this waits for it
 * and shows it. A program that called sexos_nvk_wsi_defer_presents gets the
 * call back at once, so that it makes its next frame while the GPU draws this
 * one; only one unfinished image is left behind, so the picture is never more
 * than one frame older. */
enum sexos_swapchain_status
sexos_nvk_wsi_present_drawn(struct sexos_nvk_wsi_swapchain *wsi_sc,
                            uint32_t image_index,
                            uint8_t flags);

/* For a program with its own bound window that makes all its Vulkan calls from
 * one thread. It promises to call sexos_nvk_wsi_show_pending from that thread
 * often, also when it presents nothing more: that shows a finished image. */
void sexos_nvk_wsi_defer_presents(bool on);
/* Returns whether images are still waiting. Cheap when there are none. */
bool sexos_nvk_wsi_show_pending(void);

/* For a bound window's `present`, while it runs: the program asked for a present
 * mode in which a newer frame may replace one that was not shown (not FIFO). */
bool sexos_nvk_wsi_may_skip(void);

/* Waits for a swapchain's pending images and forgets them, before the images
 * or their fences go. */
void sexos_nvk_wsi_drop_pending(struct sexos_nvk_wsi_swapchain *wsi_sc);

/* Names image `image_index`'s memory by its NVK object id and byte offset (a
 * whole 4 KiB page), so the desktop compositor can read it straight from GPU
 * memory instead of a CPU copy. False leaves the image on the copy path. */
bool sexos_nvk_wsi_set_image_object(struct sexos_nvk_wsi_swapchain *wsi_sc,
                                    uint32_t image_index,
                                    uint64_t object,
                                    uint64_t offset);

void sexos_nvk_wsi_destroy_swapchain(struct sexos_nvk_wsi_swapchain *wsi_sc);

#ifdef __cplusplus
}
#endif

#endif
