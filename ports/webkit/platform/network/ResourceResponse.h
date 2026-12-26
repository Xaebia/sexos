// SPDX-License-Identifier: GPL-3.0-only
// SexOS port of WebKit (ports/webkit). The network itself is the host's: these are only
// the value types WebCore passes around.

#pragma once

#include <WebCore/HTTPStatusCodes.h>
#include <WebCore/ResourceResponseBase.h>

namespace WebCore {

class ResourceResponse : public ResourceResponseBase {
public:
    ResourceResponse()
        : ResourceResponseBase()
    {
    }

    ResourceResponse(URL&& url, String&& mimeType, long long expectedLength, String&& textEncodingName)
        : ResourceResponseBase(WTF::move(url), WTF::move(mimeType), expectedLength, WTF::move(textEncodingName))
    {
    }

    ResourceResponse(ResourceResponseBase&& base)
        : ResourceResponseBase(WTF::move(base))
    {
    }

    // What the host answered: the final address, the status line's number and the header
    // lines as "Name: value". MIME type and text encoding are read from Content-Type.
    WEBCORE_EXPORT ResourceResponse(URL&&, int status, const Vector<String>& headerLines);

    bool isMovedPermanently() const { return httpStatusCode() == httpStatus301MovedPermanently; }
    bool isFound() const { return httpStatusCode() == httpStatus302Found; }
    bool isSeeOther() const { return httpStatusCode() == httpStatus303SeeOther; }
    bool isUnauthorized() const { return httpStatusCode() == httpStatus401Unauthorized; }

private:
    friend class ResourceResponseBase;

    String platformSuggestedFilename() const;
};

} // namespace WebCore
