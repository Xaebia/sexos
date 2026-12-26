/* SPDX-License-Identifier: MIT */
/* What the NVK back end asks of the SexOS GPU service (PD 53), as plain C
 * calls. On SexOS these become PDX calls and kernel offers (a later file,
 * when the service side exists); host tests supply a model. Everything the
 * hot path does goes through the shared ring instead (sexos_nvk_ring.h). */
#ifndef SEXOS_NVK_SERVICE_H
#define SEXOS_NVK_SERVICE_H 1

#include "sexos_nvk_mem.h"
#include "sexos_nvk_ring.h"

/* Device facts (device info v2, answered from real firmware data). */
struct sexos_nvk_device_facts {
   uint64_t epoch;
   uint16_t device_id, chipset;
   uint16_t pci_domain;
   uint8_t pci_bus, pci_dev, pci_func, pci_revision;
   uint8_t sm, gpc_count, mp_per_tpc, max_warps_per_mp;
   uint16_t tpc_count;
   uint16_t cls_copy, cls_eng2d, cls_eng3d, cls_m2mf, cls_compute;
   uint64_t vram_bytes, bar_bytes;
   /* GPU address ranges this program may use: general and capture/replay. */
   uint64_t va_start, va_end, replay_start, replay_end;
   /* How the card divides its ZCULL memory, which drops hidden pixels a block at
    * a time. has_zcull is false on a service that does not say. */
   bool has_zcull;
   struct {
      uint16_t width_align, height_align, subregion_count;
      uint16_t subregion_width_align, subregion_height_align;
      uint32_t pixel_squares_by_aliquots, aliquot_total;
      uint16_t region_byte_multiplier, region_header_size, subregion_header_size;
   } zcull;
   char device_name[64];
};

enum sexos_nvk_wait {
   SEXOS_NVK_WAIT_DONE,
   SEXOS_NVK_WAIT_TIMEOUT,
   SEXOS_NVK_WAIT_LOST,
};

struct sexos_nvk_service {
   /* Opens this program's GPU session: one GPU address space. SEXOS_NVK_BUSY
    * when the GPU is asleep or given to another program (hybrid graphics). */
   enum sexos_nvk_status (*open)(void *user, struct sexos_nvk_device_facts *facts);
   void (*close)(void *user);
   /* A context: `engines` is Mesa's nvkmd engine mask (COPY=1, 2D=2, 3D=4,
    * M2MF=8, COMPUTE=16, BIND=32). Lends the ring and status pages. */
   enum sexos_nvk_status (*ctx_create)(void *user, uint32_t engines,
                                       struct sexos_nvk3_ring **ring,
                                       const struct sexos_nvk3_status **status);
   /* The pages are taken back; the caller made the context idle first. */
   void (*ctx_destroy)(void *user, const struct sexos_nvk3_status *status);
   /* Blocks until the context has completed `point`, `timeout_ns` passes
    * (UINT64_MAX = forever) or the context is lost. May return early with
    * TIMEOUT; callers re-check. */
   enum sexos_nvk_wait (*wait_point)(void *user, uint64_t context, uint64_t point,
                                     uint64_t timeout_ns);
   void (*kick)(void *user, const struct sexos_nvk3_status *status);
   void (*yield)(void *user);
   uint64_t (*gpu_timestamp)(void *user);
   struct sexos_nvk_mem_port mem;
   void *user;
   /* Optional GDDR6 DEVICE_LOCAL VRAM allocator (contract v3.1). */
   enum sexos_nvk_status (*vram_alloc)(void *user, uint64_t bytes, uint64_t *handle);
   enum sexos_nvk_status (*vram_free)(void *user, uint64_t handle);
   uint64_t (*vram_used)(void *user);
   /* Optional: `done` is the context's done word (sexos_nvk_ctx_use_done), so
    * wait_point can read it. NULL takes it back. */
   void (*ctx_done)(void *user, const struct sexos_nvk3_status *status, const uint64_t *done);
};

/* The platform's service, or NULL when this system has no NVK service. */
const struct sexos_nvk_service *sexos_nvk_service_get(void);

#endif
