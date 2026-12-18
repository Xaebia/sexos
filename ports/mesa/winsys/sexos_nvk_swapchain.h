/* SPDX-License-Identifier: MIT */
/*
 * VK_SEXOS_surface & VK_KHR_swapchain C-ABI wire contract and ring/mailbox
 * presentation helper for Mesa NVK on SexOS.
 *
 * Mirror of the zero-copy swapchain protocol in crates/sex-pdx/src/gpu_direct.rs
 * (opcodes 0x5357_4331..0x5357_4333); ports/mesa/check_wire.py verifies constant
 * parity against gpu_direct.rs.
 */
#ifndef SEXOS_NVK_SWAPCHAIN_H
#define SEXOS_NVK_SWAPCHAIN_H 1

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* ── VK_SEXOS_surface C-ABI Extension Metadata ────────────────────────────── */

#ifndef VK_SEXOS_SURFACE_EXTENSION_NAME
#define VK_SEXOS_SURFACE_EXTENSION_NAME "VK_SEXOS_surface"
#endif

#ifndef VK_SEXOS_SURFACE_SPEC_VERSION
#define VK_SEXOS_SURFACE_SPEC_VERSION 1u
#endif

#ifndef VK_STRUCTURE_TYPE_SEXOS_SURFACE_CREATE_INFO
#define VK_STRUCTURE_TYPE_SEXOS_SURFACE_CREATE_INFO 1000999000u
#endif

typedef uint32_t VkSexosSurfaceCreateFlags;

typedef struct VkSexosSurfaceCreateInfo {
   uint32_t sType;
   const void *pNext;
   VkSexosSurfaceCreateFlags flags;
   uint32_t surfaceId;
   uint64_t displayChannel;
} VkSexosSurfaceCreateInfo;

/* ── Wire Constants (mirrored from crates/sex-pdx/src/gpu_direct.rs) ────── */

#define SEXOS_SWAPCHAIN_WIRE_VERSION_V1                1u
#define SEXOS_SWAPCHAIN_PAGE_BYTES                     UINT64_C(4096)
#define SEXOS_SWAPCHAIN_MAX_GPU_VA                     ((UINT64_C(1) << 49) - 1u)
#define SEXOS_SWAPCHAIN_STRIDE_ALIGN                   64u
#define SEXOS_SWAPCHAIN_MAX_WIDTH                      8192u
#define SEXOS_SWAPCHAIN_MAX_HEIGHT                     4320u
#define SEXOS_SWAPCHAIN_MAX_IMAGES                     8u
#define SEXOS_SWAPCHAIN_MIN_IMAGES                     2u
#define SEXOS_SWAPCHAIN_MAX_REFRESH_HZ                 360u
#define SEXOS_SWAPCHAIN_DIRECT_SCANOUT_LATENCY_BUDGET_US 3000u

/* PDX opcodes */
#define SEXOS_SWAPCHAIN_OP_QUERY_CAPS                  UINT64_C(0x53574331)
#define SEXOS_SWAPCHAIN_OP_REGISTER_IMAGE              UINT64_C(0x53574332)
#define SEXOS_SWAPCHAIN_OP_PRESENT                     UINT64_C(0x53574333)
#define SEXOS_SWAPCHAIN_OP_QUERY_TIMELINE              UINT64_C(0x53574334)

/* Surface capability flags */
#define SEXOS_SURFACE_CAP_DIRECT_SCANOUT               (1u << 0)
#define SEXOS_SURFACE_CAP_VRAM_SCANOUT                 (1u << 1)
#define SEXOS_SURFACE_CAPS_VALID_MASK                  (SEXOS_SURFACE_CAP_DIRECT_SCANOUT | SEXOS_SURFACE_CAP_VRAM_SCANOUT)

/* Packed SwapchainCaps (OP_SWAPCHAIN_QUERY_CAPS reply / SexosSurfaceCaps arg1) layout */
#define SEXOS_SURFACE_CAPS_SHIFT_MAX_REFRESH_HZ        48u
#define SEXOS_SURFACE_CAPS_MASK_MAX_REFRESH_HZ         0xFFFFu
#define SEXOS_SURFACE_CAPS_SHIFT_MIN_IMAGE_COUNT       40u
#define SEXOS_SURFACE_CAPS_MASK_MIN_IMAGE_COUNT        0xFFu
#define SEXOS_SURFACE_CAPS_SHIFT_MAX_IMAGE_COUNT       32u
#define SEXOS_SURFACE_CAPS_MASK_MAX_IMAGE_COUNT        0xFFu
#define SEXOS_SURFACE_CAPS_SHIFT_FORMATS_MASK          24u
#define SEXOS_SURFACE_CAPS_MASK_FORMATS_MASK           0xFFu
#define SEXOS_SURFACE_CAPS_SHIFT_PRESENT_MODES_MASK    16u
#define SEXOS_SURFACE_CAPS_MASK_PRESENT_MODES_MASK     0xFFu
#define SEXOS_SURFACE_CAPS_SHIFT_CAP_FLAGS             0u
#define SEXOS_SURFACE_CAPS_MASK_CAP_FLAGS              0xFFFFu

/* Present token flags */
#define SEXOS_PRESENT_FLAG_DIRECT_SCANOUT              (1u << 0)
#define SEXOS_PRESENT_FLAG_ALLOW_TEARING               (1u << 1)
#define SEXOS_PRESENT_FLAG_HDR_METADATA_DIRTY          (1u << 2)
#define SEXOS_PRESENT_FLAGS_VALID_MASK                 (SEXOS_PRESENT_FLAG_DIRECT_SCANOUT | SEXOS_PRESENT_FLAG_ALLOW_TEARING | SEXOS_PRESENT_FLAG_HDR_METADATA_DIRTY)

/* ── Wire Enums ─────────────────────────────────────────────────────────── */

enum sexos_swapchain_format {
   SEXOS_SWAPCHAIN_FORMAT_XRGB8888          = 1,
   SEXOS_SWAPCHAIN_FORMAT_ARGB8888          = 2,
   SEXOS_SWAPCHAIN_FORMAT_A2RGB10           = 3,
   SEXOS_SWAPCHAIN_FORMAT_FP16_LINEAR_REC2020 = 4,
};

#define SEXOS_SWAPCHAIN_FORMAT_ALL_MASK 0x0Fu

enum sexos_present_mode {
   SEXOS_PRESENT_MODE_IMMEDIATE = 0,
   SEXOS_PRESENT_MODE_MAILBOX   = 1,
   SEXOS_PRESENT_MODE_FIFO      = 2,
   SEXOS_PRESENT_MODE_VRR       = 3,
};

#define SEXOS_PRESENT_MODE_ALL_MASK 0x0Fu

enum sexos_image_backing {
   SEXOS_IMAGE_BACKING_DMA_LEND    = 1,
   SEXOS_IMAGE_BACKING_VRAM_DIRECT = 2,
};

enum sexos_swapchain_status {
   SEXOS_SWAPCHAIN_OK = 0,
   SEXOS_SWAPCHAIN_ERR_INVALID_VERSION,
   SEXOS_SWAPCHAIN_ERR_RESERVED_BITS,
   SEXOS_SWAPCHAIN_ERR_UNKNOWN_FLAGS,
   SEXOS_SWAPCHAIN_ERR_UNALIGNED_ADDRESS,
   SEXOS_SWAPCHAIN_ERR_UNALIGNED_LENGTH,
   SEXOS_SWAPCHAIN_ERR_UNALIGNED_STRIDE,
   SEXOS_SWAPCHAIN_ERR_TRANSFER_OUT_OF_BOUNDS,
   SEXOS_SWAPCHAIN_ERR_GPU_VA_OUT_OF_BOUNDS,
   SEXOS_SWAPCHAIN_ERR_INVALID_SURFACE_ID,
   SEXOS_SWAPCHAIN_ERR_INVALID_IMAGE_COUNT,
   SEXOS_SWAPCHAIN_ERR_INVALID_DIMENSIONS,
   SEXOS_SWAPCHAIN_ERR_INVALID_REFRESH_RATE,
   SEXOS_SWAPCHAIN_ERR_UNSUPPORTED_FORMAT,
   SEXOS_SWAPCHAIN_ERR_UNSUPPORTED_PRESENT_MODE,
   SEXOS_SWAPCHAIN_ERR_INVALID_IMAGE_INDEX,
   SEXOS_SWAPCHAIN_ERR_INVALID_BACKING,
   SEXOS_SWAPCHAIN_ERR_BUFFER_TOO_SMALL,
   SEXOS_SWAPCHAIN_ERR_INVALID_TIMELINE_ORDER,
   SEXOS_SWAPCHAIN_ERR_TEARING_NOT_ALLOWED,
   SEXOS_SWAPCHAIN_ERR_DIRECT_SCANOUT_UNSUPPORTED,
   SEXOS_SWAPCHAIN_ERR_SURFACE_MISMATCH,
   SEXOS_SWAPCHAIN_ERR_OUT_OF_IMAGES,
   SEXOS_SWAPCHAIN_ERR_IMAGE_NOT_ACQUIRED,
   SEXOS_SWAPCHAIN_ERR_IMAGE_NOT_REGISTERED,
   SEXOS_SWAPCHAIN_ERR_TRANSPORT,
};

/* ── Wire Descriptors ───────────────────────────────────────────────────── */

struct sexos_surface_caps {
   uint32_t surface_id;
   uint8_t min_image_count;
   uint8_t max_image_count;
   uint16_t max_width;
   uint16_t max_height;
   uint16_t max_refresh_hz;
   uint8_t supported_formats_mask;
   uint8_t supported_present_modes_mask;
   bool supports_direct_scanout;
   bool supports_vram_scanout;
};

struct sexos_swapchain_image_desc {
   uint32_t surface_id;
   uint8_t image_index;
   enum sexos_image_backing backing;
   enum sexos_swapchain_format format;
   uint16_t width;
   uint16_t height;
   uint32_t stride_bytes;
   uint64_t backing_handle;
   uint64_t byte_len;
};

struct sexos_present_token {
   uint32_t surface_id;
   uint8_t image_index;
   enum sexos_present_mode present_mode;
   uint8_t flags;
   uint64_t acquire_timeline_point;
   uint64_t release_timeline_point;
};

/* ── Wire Helpers ───────────────────────────────────────────────────────── */

uint32_t sexos_swapchain_format_bpp(enum sexos_swapchain_format fmt);
uint8_t sexos_swapchain_format_bit(enum sexos_swapchain_format fmt);
bool sexos_swapchain_format_is_hdr(enum sexos_swapchain_format fmt);
uint8_t sexos_present_mode_bit(enum sexos_present_mode mode);
bool sexos_present_mode_allows_tearing(enum sexos_present_mode mode);

enum sexos_swapchain_status
sexos_surface_caps_validate(const struct sexos_surface_caps *caps);
enum sexos_swapchain_status
sexos_surface_caps_encode(const struct sexos_surface_caps *caps, uint64_t words[3]);
enum sexos_swapchain_status
sexos_surface_caps_decode(const uint64_t words[3], struct sexos_surface_caps *out);

enum sexos_swapchain_status
sexos_swapchain_image_validate(const struct sexos_swapchain_image_desc *desc);
enum sexos_swapchain_status
sexos_swapchain_image_validate_caps(const struct sexos_swapchain_image_desc *desc,
                                    const struct sexos_surface_caps *caps);
enum sexos_swapchain_status
sexos_swapchain_image_encode(const struct sexos_swapchain_image_desc *desc, uint64_t words[3]);
enum sexos_swapchain_status
sexos_swapchain_image_decode(const uint64_t words[3], struct sexos_swapchain_image_desc *out);

enum sexos_swapchain_status
sexos_present_token_validate(const struct sexos_present_token *tok);
enum sexos_swapchain_status
sexos_present_token_validate_caps(const struct sexos_present_token *tok,
                                  const struct sexos_surface_caps *caps);
enum sexos_swapchain_status
sexos_present_token_encode(const struct sexos_present_token *tok, uint64_t words[3]);
enum sexos_swapchain_status
sexos_present_token_decode(const uint64_t words[3], struct sexos_present_token *out);

/* ── Ring / Mailbox Swapchain State Machine ─────────────────────────────── */

enum sexos_swapchain_slot_state {
   SEXOS_SLOT_UNREGISTERED = 0,
   SEXOS_SLOT_FREE,
   SEXOS_SLOT_ACQUIRED,
   SEXOS_SLOT_QUEUED,
   SEXOS_SLOT_SCANOUT,
};

struct sexos_swapchain_slot {
   enum sexos_swapchain_slot_state state;
   struct sexos_swapchain_image_desc desc;
   uint64_t acquire_point;
   uint64_t release_point;
   uint8_t present_flags;
};

/* Transport callbacks decouple the swapchain state machine from PDX IPC so it
 * can be unit-tested on the host and wired directly to sexdisplay on SexOS. */
struct sexos_nvk_swapchain_transport {
   /* Send a 3-word swapchain PDX message (OP_SWAPCHAIN_*). Return true on OK. */
   bool (*send_words)(void *user, uint64_t opcode, const uint64_t words[3]);
   /* Optional: query the latest timeline value completed by sexdisplay. */
   uint64_t (*timeline_completed)(void *user);
   void *user;
};

struct sexos_nvk_swapchain {
   struct sexos_surface_caps caps;
   enum sexos_present_mode present_mode;
   enum sexos_swapchain_format format;
   uint16_t width;
   uint16_t height;
   uint8_t image_count;
   uint8_t next_acquire_cursor;
   struct sexos_nvk_swapchain_transport transport;

   struct sexos_swapchain_slot slots[SEXOS_SWAPCHAIN_MAX_IMAGES];

   /* FIFO ring (used in FIFO mode). */
   uint8_t fifo_ring[SEXOS_SWAPCHAIN_MAX_IMAGES];
   uint8_t fifo_head;
   uint8_t fifo_count;

   /* Latest queued image (used in MAILBOX mode, UINT8_MAX = empty). */
   uint8_t mailbox_slot;

   /* Currently scanned-out image index (UINT8_MAX = none). */
   uint8_t scanout_slot;

   /* Monotonic timeline point allocator & telemetry counters. */
   uint64_t next_timeline_point;
   uint64_t presented_frames;
   uint64_t committed_frames;
   uint64_t dropped_frames;
};

enum sexos_swapchain_status
sexos_nvk_swapchain_init(struct sexos_nvk_swapchain *sc,
                         const struct sexos_surface_caps *caps,
                         enum sexos_present_mode mode,
                         enum sexos_swapchain_format format,
                         uint16_t width,
                         uint16_t height,
                         uint8_t image_count,
                         const struct sexos_nvk_swapchain_transport *transport);

enum sexos_swapchain_status
sexos_nvk_swapchain_register_image(struct sexos_nvk_swapchain *sc,
                                   const struct sexos_swapchain_image_desc *desc);

/* Retire any SCANOUT images whose release_timeline_point <= completed_point. */
uint32_t sexos_nvk_swapchain_retire(struct sexos_nvk_swapchain *sc,
                                    uint64_t completed_point);

/* Acquire the next FREE swapchain image index. Polls transport->timeline_completed
 * first if provided. */
enum sexos_swapchain_status
sexos_nvk_swapchain_acquire(struct sexos_nvk_swapchain *sc, uint8_t *out_index);

/* Queue or immediately present an ACQUIRED image with `flags` (SEXOS_PRESENT_FLAG_*).
 * In MAILBOX mode, supersedes any un-scanned-out queued frame (zero-stall).
 * In IMMEDIATE / VRR mode, commits directly to scanout via transport->send_words.
 * Outputs the encoded PresentToken in `out_token` (if non-NULL). */
enum sexos_swapchain_status
sexos_nvk_swapchain_present(struct sexos_nvk_swapchain *sc,
                            uint8_t image_index,
                            uint8_t flags,
                            struct sexos_present_token *out_token);

/* Advance the next queued frame (FIFO head or MAILBOX latest) to active scanout,
 * emitting OP_SWAPCHAIN_PRESENT over transport->send_words. Returns true if a
 * frame was committed, false if no queued frame was ready. */
bool sexos_nvk_swapchain_commit_next(struct sexos_nvk_swapchain *sc,
                                     struct sexos_present_token *out_token);

#endif
