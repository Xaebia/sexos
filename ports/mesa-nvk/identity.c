// SPDX-License-Identifier: MIT
#include "identity.h"

enum sexos_nvk_reply
sexos_nvk_read_identity(uint64_t message_type, uint32_t sender_pd,
                        uint64_t word, struct sexos_nvk_identity *out)
{
    if (message_type != 1 || sender_pd != 53)
        return SEXOS_NVK_UNRELATED;
    if (!word)
        return SEXOS_NVK_UNAVAILABLE;
    if (word >> 57 != 0x4e || !out)
        return SEXOS_NVK_PROTOCOL_ERROR;

    out->device = (uint16_t)word;
    out->vendor = (uint16_t)(word >> 16);
    uint8_t devfn = (uint8_t)(word >> 32);
    out->slot = devfn >> 3;
    out->function = devfn & 7;
    out->bus = (uint8_t)(word >> 40);
    out->chipset = (word >> 48) & 0x1ff;
    return SEXOS_NVK_OBSERVED;
}

enum sexos_nvk_reply
sexos_nvk_read_capability(uint64_t message_type, uint32_t sender_pd,
                         uint64_t selector, uint64_t word, uint64_t *out)
{
    if (message_type != 1 || sender_pd != 53)
        return SEXOS_NVK_UNRELATED;
    if (word == 0)
        return SEXOS_NVK_UNAVAILABLE;
    if (!out || selector > SEXOS_NVK_CAP_VA_BITS || word >> 56 != 0x4b ||
        ((word >> 48) & 0xff) != selector)
        return SEXOS_NVK_PROTOCOL_ERROR;
    *out = word & UINT64_C(0x0000ffffffffffff);
    return SEXOS_NVK_OBSERVED;
}

int
sexos_nvk_discovery_ready(const struct sexos_nvk_discovery *d)
{
    return d && d->version == 1 && d->epoch != 0 &&
        d->identity.vendor == 0x10de && d->identity.device != 0 &&
        d->identity.chipset != 0 &&
        (d->engines & (SEXOS_NVK_ENGINE_GRAPHICS | SEXOS_NVK_ENGINE_COMPUTE |
                       SEXOS_NVK_ENGINE_COPY)) ==
            (SEXOS_NVK_ENGINE_GRAPHICS | SEXOS_NVK_ENGINE_COMPUTE |
             SEXOS_NVK_ENGINE_COPY) &&
        (d->sync & SEXOS_NVK_SYNC_TIMELINE) != 0 &&
        d->vram_bytes != 0 && d->host_bytes != 0 &&
        d->va_bits >= 32 && d->va_bits <= 48;
}
