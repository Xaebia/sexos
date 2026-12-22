// SPDX-License-Identifier: GPL-3.0-only
// SexOS port of WebKit (ports/webkit): cookies. The jar is the host's (SexOSNetwork.h): it
// puts cookies on the requests it sends and keeps what answers set, with all the rules of
// who may see what. WebCore only reads and writes it for page scripts.

#include "config.h"
#include "NetworkStorageSession.h"

#include "Cookie.h"
#include "NetworkingContext.h"
#include "SexOSNetwork.h"
#include <wtf/URL.h>
#include <wtf/text/CString.h>
#include <wtf/text/MakeString.h>

namespace WebCore {

NetworkStorageSession::NetworkStorageSession(PAL::SessionID sessionID, NetworkingContext* context)
    : m_sessionID(sessionID)
    , m_context(context)
{
}

NetworkStorageSession::~NetworkStorageSession() = default;

NetworkingContext* NetworkStorageSession::context() const
{
    return m_context.get();
}

static String hostCookies(const URL& firstParty, const URL& url, bool forScript)
{
    auto* host = sexos_network_host();
    if (!host || !host->cookies)
        return { };
    auto address = url.string().utf8();
    auto first = firstParty.string().utf8();
    size_t length = host->cookies(host->context, address.data(), first.data(), forScript, nullptr, 0);
    if (!length)
        return { };
    Vector<char> buffer;
    buffer.grow(length + 1);
    size_t got = host->cookies(host->context, address.data(), first.data(), forScript, buffer.mutableSpan().data(), buffer.size());
    return String::fromUTF8(buffer.span().first(std::min(got, length)));
}

static void hostSetCookie(const URL& firstParty, const URL& url, const String& line, bool fromScript)
{
    auto* host = sexos_network_host();
    if (!host || !host->set_cookie)
        return;
    host->set_cookie(host->context, url.string().utf8().data(), firstParty.string().utf8().data(), line.utf8().data(), fromScript);
}

void NetworkStorageSession::setCookiesFromDOM(const URL& firstParty, const SameSiteInfo&, const URL& url, std::optional<FrameIdentifier>, std::optional<PageIdentifier>, ApplyTrackingPrevention, RequiresScriptTrackingPrivacy, const String& cookieString, ShouldRelaxThirdPartyCookieBlocking, IsKnownCrossSiteTracker) const
{
    hostSetCookie(firstParty, url, cookieString, true);
}

std::pair<String, bool> NetworkStorageSession::cookiesForDOM(const URL& firstParty, const SameSiteInfo&, const URL& url, std::optional<FrameIdentifier>, std::optional<PageIdentifier>, IncludeSecureCookies, ApplyTrackingPrevention, ShouldRelaxThirdPartyCookieBlocking, IsKnownCrossSiteTracker) const
{
    return { hostCookies(firstParty, url, true), false };
}

std::pair<String, bool> NetworkStorageSession::cookieRequestHeaderFieldValue(const URL& firstParty, const SameSiteInfo&, const URL& url, std::optional<FrameIdentifier>, std::optional<PageIdentifier>, IncludeSecureCookies, ApplyTrackingPrevention, ShouldRelaxThirdPartyCookieBlocking, IsKnownCrossSiteTracker) const
{
    return { hostCookies(firstParty, url, false), false };
}

void NetworkStorageSession::setCookie(const Cookie& cookie)
{
    if (cookie.name.isNull() || cookie.domain.isEmpty())
        return;
    StringView domain = cookie.domain;
    bool wholeDomain = domain.startsWith('.');
    if (wholeDomain)
        domain = domain.substring(1);
    URL url { makeString(cookie.secure ? "https://"_s : "http://"_s, domain, cookie.path.isEmpty() ? "/"_s : cookie.path) };
    auto line = makeString(cookie.name, '=', cookie.value,
        "; Path="_s, cookie.path.isEmpty() ? "/"_s : cookie.path,
        wholeDomain ? "; Domain="_s : ""_s, wholeDomain ? domain : StringView(),
        cookie.secure ? "; Secure"_s : ""_s, cookie.httpOnly ? "; HttpOnly"_s : ""_s,
        cookie.expires ? makeString("; Max-Age="_s, static_cast<int64_t>(std::max(0.0, *cookie.expires / 1000.0 - WallTime::now().secondsSinceEpoch().seconds()))) : String());
    hostSetCookie(url, url, line, false);
}

void NetworkStorageSession::deleteCookie(const URL& firstParty, const URL& url, const String& name, CompletionHandler<void()>&& completionHandler) const
{
    hostSetCookie(firstParty, url, makeString(name, "=; Max-Age=0"_s), false);
    completionHandler();
}

bool NetworkStorageSession::getRawCookies(const URL&, const SameSiteInfo&, const URL&, std::optional<FrameIdentifier>, std::optional<PageIdentifier>, ApplyTrackingPrevention, ShouldRelaxThirdPartyCookieBlocking, Vector<Cookie>&) const
{
    // Cookie by cookie (the Cookie Store API, the inspector): the host's jar gives the
    // name=value view only, so this says "not available" rather than a partial list.
    return false;
}

}
