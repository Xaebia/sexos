// SPDX-License-Identifier: MIT
#include "sexos-enumerate.h"

static _Thread_local const struct nvk_sexos_inbox *current;
static _Thread_local const struct nvk_sexos_v3_transport *current_v3;

void nvk_sexos_set_inbox(const struct nvk_sexos_inbox *inbox)
{
    current = inbox;
}

void nvk_sexos_set_v3_transport(const struct nvk_sexos_v3_transport *transport)
{
    current_v3 = transport;
}

const struct nvk_sexos_v3_transport *nvk_sexos_get_v3_transport(void)
{
    return current_v3;
}

int nvk_sexos_read_device_info_v2(struct sexos_nvk_device_info_v2 *out)
{
    if (!out)
        return 0;
    *out = (struct sexos_nvk_device_info_v2){0};

    const struct nvk_sexos_v3_transport *t = current_v3;
    if (!t || !t->call)
        return 0;

    struct sexos_nvk_info_reader r = {0};
    for (unsigned i = 0; i <= SEXOS_NVK_INFO_FIELD_COUNT; i++) {
        struct sexos_nvk_info_request q;
        if (!sexos_nvk_info_next(&r, &q))
            return 0;
        uint64_t word = t->call(t->ctx, q.opcode, q.version, q.selector,
                                q.expected_epoch);
        enum sexos_nvk_info_status st = sexos_nvk_info_receive(&r, 1, 53, word);
        if (st == SEXOS_NVK_INFO_COMPLETE)
            return sexos_nvk_info_snapshot(&r, out) ? 1 : 0;
        if (st != SEXOS_NVK_INFO_MORE)
            return 0;
    }
    return 0;
}

int nvk_sexos_read_discovery(struct sexos_nvk_discovery *out)
{
    if (!out)
        return 0;
    *out = (struct sexos_nvk_discovery){0};
    const struct nvk_sexos_inbox *inbox = current;
    if (!inbox || !inbox->dispatcher || !inbox->pump)
        return 0;
    struct sexos_nvk_dispatcher *d = inbox->dispatcher;
    if (!inbox->task || inbox->task != d->owner || d->lost)
        return 0;

    for (unsigned i = 0; i < 4096; i++) {
        if (d->pending == SEXOS_NVK_ROUTE_IDLE) {
            if (sexos_nvk_dispatcher_send(d, inbox->task, SEXOS_NVK_ROUTE_QUERY) != SEXOS_NVK_SENT)
                return 0;
        } else if (d->pending != SEXOS_NVK_ROUTE_QUERY) {
            return 0;
        }
        if (!inbox->pump(inbox->context) || d->lost)
            return 0;
        if (d->pending != SEXOS_NVK_ROUTE_IDLE)
            continue;
        if (d->query_status == SEXOS_NVK_QUERY_COMPLETE)
            return sexos_nvk_query_snapshot(&d->query, out);
        if (d->query_status != SEXOS_NVK_QUERY_SEND)
            return 0;
    }
    return 0;
}

enum nvk_sexos_probe nvk_sexos_probe_inbox(void)
{
    struct sexos_nvk_discovery d;
    if (!nvk_sexos_read_discovery(&d))
        return NVK_SEXOS_ERROR;
    return sexos_nvk_discovery_ready(&d) ? NVK_SEXOS_ELIGIBLE : NVK_SEXOS_EMPTY;
}
