// SPDX-License-Identifier: MIT
#ifndef SEXOS_NVK_IDENTITY_H
#define SEXOS_NVK_IDENTITY_H

#include <stdint.h>

struct sexos_nvk_identity {
    uint16_t vendor, device, chipset;
    uint8_t bus, slot, function;
};

enum sexos_nvk_reply {
    SEXOS_NVK_UNRELATED, SEXOS_NVK_UNAVAILABLE,
    SEXOS_NVK_PROTOCOL_ERROR, SEXOS_NVK_OBSERVED
};

enum sexos_nvk_capability_selector {
    SEXOS_NVK_CAP_VERSION = 0,
    SEXOS_NVK_CAP_EPOCH = 1,
    SEXOS_NVK_CAP_ENGINES = 2,
    SEXOS_NVK_CAP_SYNC = 3,
    SEXOS_NVK_CAP_VRAM_BYTES = 4,
    SEXOS_NVK_CAP_HOST_BYTES = 5,
    SEXOS_NVK_CAP_VA_BITS = 6
};

#define SEXOS_NVK_ENGINE_GRAPHICS UINT64_C(1)
#define SEXOS_NVK_ENGINE_COMPUTE UINT64_C(2)
#define SEXOS_NVK_ENGINE_COPY UINT64_C(4)
#define SEXOS_NVK_SYNC_TIMELINE UINT64_C(1)

struct sexos_nvk_discovery {
    struct sexos_nvk_identity identity;
    uint64_t epoch, engines, sync, vram_bytes, host_bytes, va_bits;
    uint64_t version;
};

// Returns the native enqueue status. Await the service reply via the domain's
// inbox dispatcher, serializing inquiries with other PD53 one-word requests.
uint64_t sexos_nvk_request_identity(uint64_t endpoint_slot);
uint64_t sexos_nvk_request_capability(uint64_t endpoint_slot, uint64_t selector);

enum sexos_nvk_reply sexos_nvk_read_identity(uint64_t message_type,
    uint32_t sender_pd, uint64_t word, struct sexos_nvk_identity *out);

enum sexos_nvk_reply sexos_nvk_read_capability(uint64_t message_type,
    uint32_t sender_pd, uint64_t selector, uint64_t word, uint64_t *out);

// Gate for Mesa's instance enumeration before nvkmd physical-device creation.
// Keep false until the service reports an implemented backend, memory and sync.
int sexos_nvk_discovery_ready(const struct sexos_nvk_discovery *discovery);

#endif
