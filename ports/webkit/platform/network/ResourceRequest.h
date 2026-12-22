// SPDX-License-Identifier: GPL-3.0-only
// SexOS port of WebKit (ports/webkit). The network itself is the host's: these are only
// the value types WebCore passes around.

#pragma once

#include <WebCore/ResourceRequestBase.h>

namespace WebCore {

class ResourceRequest : public ResourceRequestBase {
public:
    explicit ResourceRequest(String&& url)
        : ResourceRequestBase(URL({ }, WTF::move(url)), ResourceRequestCachePolicy::UseProtocolCachePolicy)
    {
    }

    ResourceRequest(URL&& url)
        : ResourceRequestBase(WTF::move(url), ResourceRequestCachePolicy::UseProtocolCachePolicy)
    {
    }

    ResourceRequest(URL&& url, const String& referrer, ResourceRequestCachePolicy policy = ResourceRequestCachePolicy::UseProtocolCachePolicy)
        : ResourceRequestBase(WTF::move(url), policy)
    {
        setHTTPReferrer(referrer);
    }

    ResourceRequest()
        : ResourceRequestBase(URL(), ResourceRequestCachePolicy::UseProtocolCachePolicy)
    {
    }

    ResourceRequest(ResourceRequestBase&& base)
        : ResourceRequestBase(WTF::move(base))
    {
    }

    WEBCORE_EXPORT static ResourceRequest fromResourceRequestData(ResourceRequestBase::RequestData&&);
    WEBCORE_EXPORT ResourceRequestBase::RequestData getRequestDataToSerialize() const;

    WEBCORE_EXPORT void updateFromDelegatePreservingOldProperties(const ResourceRequest&);

private:
    friend class ResourceRequestBase;

    // There is no second, platform form of a request to keep in step.
    void doUpdatePlatformRequest() { }
    void doUpdateResourceRequest() { }
    void doUpdatePlatformHTTPBody() { }
    void doUpdateResourceHTTPBody() { }

    void doPlatformSetAsIsolatedCopy(const ResourceRequest&) { }
};

} // namespace WebCore

namespace WTF {

template<> struct MarkableTraits<WebCore::ResourceRequest> {
    static bool isEmptyValue(const WebCore::ResourceRequest& request) { return request.isNull(); }
    static WebCore::ResourceRequest emptyValue() { return WebCore::ResourceRequest { }; }
};

} // namespace WTF
