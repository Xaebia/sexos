// SPDX-License-Identifier: GPL-3.0-only
// SexOS port of WebKit (ports/webkit). The network itself is the host's: these are only
// the value types WebCore passes around.

#include "config.h"

#include "HTTPParsers.h"
#include "ResourceError.h"
#include "ResourceRequest.h"
#include "ResourceResponse.h"
#include "CertificateInfo.h"
#include "WebCorePersistentCoders.h"
#include <wtf/persistence/PersistentCoders.h>
#include <wtf/persistence/PersistentDecoder.h>
#include <wtf/persistence/PersistentEncoder.h>
#include <wtf/NeverDestroyed.h>

namespace WebCore {

void ResourceRequest::updateFromDelegatePreservingOldProperties(const ResourceRequest& delegateProvidedRequest)
{
    // What a willSendRequest answer may not change.
    auto oldPriority = priority();
    RefPtr<FormData> oldHTTPBody = httpBody();
    bool isHiddenFromInspector = hiddenFromInspector();
    auto oldRequester = requester();
    auto oldInitiatorIdentifier = initiatorIdentifier();
    auto oldInspectorInitiatorNodeIdentifier = inspectorInitiatorNodeIdentifier();

    *this = delegateProvidedRequest;

    setPriority(oldPriority);
    setHTTPBody(WTF::move(oldHTTPBody));
    setHiddenFromInspector(isHiddenFromInspector);
    setRequester(oldRequester);
    setInitiatorIdentifier(oldInitiatorIdentifier);
    if (oldInspectorInitiatorNodeIdentifier)
        setInspectorInitiatorNodeIdentifier(*oldInspectorInitiatorNodeIdentifier);
}

ResourceRequest ResourceRequest::fromResourceRequestData(ResourceRequestBase::RequestData&& requestData)
{
    return ResourceRequest(WTF::move(requestData));
}

ResourceRequestBase::RequestData ResourceRequest::getRequestDataToSerialize() const
{
    return m_requestData;
}

ResourceResponse::ResourceResponse(URL&& url, int status, const Vector<String>& headerLines)
    : ResourceResponseBase()
{
    setURL(WTF::move(url));
    setHTTPStatusCode(status);
    for (auto& line : headerLines) {
        auto colon = line.find(':');
        if (colon == notFound)
            continue;
        // A header sent twice joins with a comma, the form every reader of it expects.
        addHTTPHeaderField(line.left(colon).trim(deprecatedIsSpaceOrNewline), line.substring(colon + 1).trim(deprecatedIsSpaceOrNewline));
    }
    auto contentType = httpHeaderField(HTTPHeaderName::ContentType);
    setMimeType(extractMIMETypeFromMediaType(contentType).convertToASCIILowercase());
    setTextEncodingName(extractCharsetFromMediaType(contentType).toString());
    if (auto length = parseContentLength(httpHeaderField(HTTPHeaderName::ContentLength)))
        setExpectedContentLength(*length);
    setSource(ResourceResponse::Source::Network);
}

String ResourceResponse::platformSuggestedFilename() const
{
    StringView name = filenameFromHTTPContentDisposition(httpHeaderField(HTTPHeaderName::ContentDisposition));
    if (name.is8Bit())
        return String::fromUTF8WithLatin1Fallback(name.span8());
    return name.toString();
}

const String& ResourceError::hostDomain()
{
    static NeverDestroyed<const String> domain(MAKE_STATIC_STRING_IMPL("SexOSNetworkDomain"));
    return domain;
}

ResourceError ResourceError::fromHost(int hostCode, const URL& failingURL, const String& description, Type type)
{
    return { hostDomain(), hostCode, failingURL, description, type };
}

ResourceError ResourceError::fromIPCData(std::optional<IPCData>&& data)
{
    if (!data)
        return { };
    return { data->domain, data->errorCode, data->failingURL, data->localizedDescription, data->type, data->isSanitized };
}

auto ResourceError::ipcData() const -> std::optional<IPCData>
{
    if (isNull())
        return std::nullopt;
    return IPCData { type(), domain(), errorCode(), failingURL(), localizedDescription(), m_isSanitized };
}

bool ResourceError::isCertificationVerificationError() const
{
    return domain() == hostDomain() && errorCode() == hostCertificateRefused;
}

} // namespace WebCore

#include "DNSResolveQueueSexOS.h"
#include <wtf/CompletionHandler.h>
#include <wtf/TZoneMallocInlines.h>

namespace WebCore {

WTF_MAKE_TZONE_ALLOCATED_IMPL(DNSResolveQueueSexOS);

void DNSResolveQueueSexOS::resolve(const String&, uint64_t, DNSCompletionHandler&& completionHandler)
{
    completionHandler(makeUnexpected(DNSError::CannotResolve));
}

} // namespace WebCore

// Kept with cached answers: the host's verdict and the chain it saw.
namespace WTF::Persistence {

void Coder<WebCore::CertificateInfo>::encodeForPersistence(Encoder& encoder, const WebCore::CertificateInfo& info)
{
    encoder << info.verificationError();
    encoder << info.certificateChain();
}

std::optional<WebCore::CertificateInfo> Coder<WebCore::CertificateInfo>::decodeForPersistence(Decoder& decoder)
{
    std::optional<int> verificationError;
    decoder >> verificationError;
    if (!verificationError)
        return std::nullopt;
    std::optional<WebCore::CertificateInfo::CertificateChain> chain;
    decoder >> chain;
    if (!chain)
        return std::nullopt;
    return WebCore::CertificateInfo(*verificationError, WTF::move(*chain));
}

}
