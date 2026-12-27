// SPDX-License-Identifier: GPL-3.0-only
// SexOS port of WebKit (ports/webkit). The network itself is the host's: these are only
// the value types WebCore passes around.

#pragma once

#include <WebCore/ResourceErrorBase.h>

namespace WebCore {

class ResourceError : public ResourceErrorBase {
public:
    ResourceError(Type type = Type::Null)
        : ResourceErrorBase(type)
    {
    }

    ResourceError(const String& domain, int errorCode, const URL& failingURL, const String& localizedDescription, Type type = Type::General, IsSanitized isSanitized = IsSanitized::No)
        : ResourceErrorBase(domain, errorCode, failingURL, localizedDescription, type, isSanitized)
    {
    }

    struct IPCData {
        Type type;
        String domain;
        int errorCode;
        URL failingURL;
        String localizedDescription;
        IsSanitized isSanitized;
    };
    WEBCORE_EXPORT static ResourceError fromIPCData(std::optional<IPCData>&&);
    WEBCORE_EXPORT std::optional<IPCData> ipcData() const;

    // A failure the host reported, by its own code (ports/webkit/host).
    WEBCORE_EXPORT static ResourceError fromHost(int hostCode, const URL& failingURL, const String& description, Type = Type::General);
    WEBCORE_EXPORT static const String& hostDomain();
    static constexpr int hostCertificateRefused = 60;

    WEBCORE_EXPORT bool isCertificationVerificationError() const;

    ErrorRecoveryMethod errorRecoveryMethod() const { return ErrorRecoveryMethod::NoRecovery; }

    static bool platformCompare(const ResourceError&, const ResourceError&) { return true; }

private:
    friend class ResourceErrorBase;

    void doPlatformIsolatedCopy(const ResourceError&) { }
};

} // namespace WebCore
