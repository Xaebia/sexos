// SPDX-License-Identifier: MIT
#ifndef NVK_SEXOS_ENUMERATE_H
#define NVK_SEXOS_ENUMERATE_H
#include "device_info_v2.h"
#include "dispatcher.h"
#include "v3_ring.h"

/* The caller's normal inbox pump must route messages through this dispatcher
 * and retain/dispatch unrelated messages. Return zero to interrupt the query.
 * Bind on the owner thread before Vulkan enumeration and clear before teardown.
 * Do not call back into the same VkInstance while its enumeration lock is held. */
struct nvk_sexos_inbox {
    struct sexos_nvk_dispatcher *dispatcher;
    uint32_t task;
    int (*pump)(void *);
    void *context;
};
void nvk_sexos_set_inbox(const struct nvk_sexos_inbox *inbox);
enum nvk_sexos_probe { NVK_SEXOS_ERROR, NVK_SEXOS_EMPTY, NVK_SEXOS_ELIGIBLE };
/* Read only a complete domain-owner snapshot. Clear output on any failure. */
int nvk_sexos_read_discovery(struct sexos_nvk_discovery *out);

enum nvk_sexos_probe nvk_sexos_probe_inbox(void);

/* v2 device-info & v3 PDX transport binding for Milestone N1+. */
void nvk_sexos_set_v3_transport(const struct nvk_sexos_v3_transport *transport);
const struct nvk_sexos_v3_transport *nvk_sexos_get_v3_transport(void);
/* Read a complete epoch-bracketed device_info_v2 snapshot (selectors 0..=16).
 * Clear output on any failure. */
int nvk_sexos_read_device_info_v2(struct sexos_nvk_device_info_v2 *out);
#endif
