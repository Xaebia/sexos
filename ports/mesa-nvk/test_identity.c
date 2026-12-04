// SPDX-License-Identifier: MIT
#include "identity.h"
#include <assert.h>

int main(void)
{
    struct sexos_nvk_identity id = {0};
    uint64_t fixture = UINT64_C(0x9d74010010de24dd);
    assert(sexos_nvk_read_identity(1, 52, fixture, &id) == SEXOS_NVK_UNRELATED);
    assert(sexos_nvk_read_identity(2, 53, fixture, &id) == SEXOS_NVK_UNRELATED);
    assert(sexos_nvk_read_identity(1, 53, UINT64_MAX, &id) == SEXOS_NVK_PROTOCOL_ERROR);
    assert(sexos_nvk_read_identity(1, 53, 0, &id) == SEXOS_NVK_UNAVAILABLE);
    assert(id.chipset == 0);
    assert(sexos_nvk_read_identity(1, 53, fixture, &id) == SEXOS_NVK_OBSERVED);
    assert(id.vendor == 0x10de && id.device == 0x24dd && id.chipset == 0x174);
    assert(id.bus == 1 && id.slot == 0 && id.function == 0);
    fixture |= UINT64_C(0xab) << 32;
    assert(sexos_nvk_read_identity(1, 53, fixture, &id) == SEXOS_NVK_OBSERVED);
    assert(id.slot == 21 && id.function == 3);

    uint64_t value = UINT64_MAX;
    const uint64_t version_reply = UINT64_C(0x4b00000000000001);
    assert(sexos_nvk_read_capability(1, 52, SEXOS_NVK_CAP_VERSION,
                                    version_reply, &value) == SEXOS_NVK_UNRELATED);
    assert(sexos_nvk_read_capability(1, 53, SEXOS_NVK_CAP_VERSION,
                                    0, &value) == SEXOS_NVK_UNAVAILABLE);
    assert(sexos_nvk_read_capability(1, 53, SEXOS_NVK_CAP_EPOCH,
                                    version_reply, &value) == SEXOS_NVK_PROTOCOL_ERROR);
    assert(sexos_nvk_read_capability(1, 53, SEXOS_NVK_CAP_VERSION,
                                    UINT64_MAX, &value) == SEXOS_NVK_PROTOCOL_ERROR);
    assert(sexos_nvk_read_capability(1, 53, SEXOS_NVK_CAP_VERSION,
                                    version_reply, &value) == SEXOS_NVK_OBSERVED);
    assert(value == 1);
    assert(sexos_nvk_read_capability(1, 53, SEXOS_NVK_CAP_ENGINES,
                                    UINT64_C(0x4b02000000000000), &value) == SEXOS_NVK_OBSERVED);
    assert(value == 0);

    struct sexos_nvk_discovery discovery = {0};
    discovery.identity = id;
    discovery.version = 1;
    discovery.epoch = 123;
    discovery.engines = SEXOS_NVK_ENGINE_GRAPHICS | SEXOS_NVK_ENGINE_COMPUTE |
                        SEXOS_NVK_ENGINE_COPY;
    discovery.sync = SEXOS_NVK_SYNC_TIMELINE;
    discovery.vram_bytes = UINT64_C(1) << 30;
    discovery.host_bytes = UINT64_C(1) << 28;
    discovery.va_bits = 40;
    assert(sexos_nvk_discovery_ready(&discovery));
    discovery.sync = 0;
    assert(!sexos_nvk_discovery_ready(&discovery));
    discovery.sync = SEXOS_NVK_SYNC_TIMELINE;
    discovery.host_bytes = 0;
    assert(!sexos_nvk_discovery_ready(&discovery));
    discovery.host_bytes = UINT64_C(1) << 28;
    discovery.epoch = 0;
    assert(!sexos_nvk_discovery_ready(&discovery));
}
