// SPDX-License-Identifier: GPL-3.0-only
// SexOS port of WebKit (ports/webkit). Names are looked up by the host when it connects;
// WebCore only hears that it has no resolver of its own.

#pragma once

#include "DNSResolveQueue.h"

namespace WebCore {

class DNSResolveQueueSexOS final : public DNSResolveQueue {
    WTF_MAKE_TZONE_ALLOCATED(DNSResolveQueueSexOS);
    WTF_OVERRIDE_DELETE_FOR_CHECKED_PTR(DNSResolveQueueSexOS);
public:
    DNSResolveQueueSexOS() = default;
    void resolve(const String& hostname, uint64_t identifier, DNSCompletionHandler&&) final;
    void stopResolve(uint64_t) final { }

private:
    void updateIsUsingProxy() final { }
    // A look-ahead lookup for a link the pointer rests on. The host's connection cache
    // does that work; counting the name as done keeps the queue moving.
    void platformResolve(const String&) final { decrementRequestCount(); }
};

using DNSResolveQueuePlatform = DNSResolveQueueSexOS;

} // namespace WebCore
