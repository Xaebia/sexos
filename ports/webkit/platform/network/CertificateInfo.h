// SPDX-License-Identifier: GPL-3.0-only
// SexOS port of WebKit (ports/webkit). The network itself is the host's: these are only
// the value types WebCore passes around.

#pragma once

#include <WebCore/CertificateSummary.h>
#include <wtf/TZoneMallocInlines.h>
#include <wtf/Vector.h>
#include <wtf/text/WTFString.h>

namespace WebCore {

// The server's certificates as the host's TLS saw them (DER, leaf first), and the host's
// verdict. WebCore never checks a certificate itself here.
class CertificateInfo {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(CertificateInfo);
public:
    using Certificate = Vector<uint8_t>;
    using CertificateChain = Vector<Certificate>;

    CertificateInfo() = default;
    CertificateInfo(int verificationError, CertificateChain&& chain)
        : m_verificationError(verificationError)
        , m_certificateChain(WTF::move(chain))
    {
    }

    CertificateInfo isolatedCopy() const { return { m_verificationError, CertificateChain { m_certificateChain } }; }

    int verificationError() const { return m_verificationError; }
    const CertificateChain& certificateChain() const LIFETIME_BOUND { return m_certificateChain; }

    bool containsNonRootSHA1SignedCertificate() const { return false; }

    // Subject, validity and the rest are shown by the host's own certificate view.
    std::optional<CertificateSummary> summary() const { return std::nullopt; }

    bool isEmpty() const { return m_certificateChain.isEmpty(); }

    friend bool operator==(const CertificateInfo&, const CertificateInfo&) = default;

private:
    int m_verificationError { 0 };
    CertificateChain m_certificateChain;
};

} // namespace WebCore
