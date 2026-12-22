// SPDX-License-Identifier: GPL-3.0-only
// SexOS port of WebKit (ports/webkit). ResourceHandle over the host's network
// (SexOSNetwork.h): one host request per hop, redirects decided here.

#include "config.h"
#include "ResourceHandle.h"

#include "FormData.h"
#include "HTTPParsers.h"
#include "NetworkLoadMetrics.h"
#include "ResourceError.h"
#include "ResourceHandleClient.h"
#include "ResourceHandleInternal.h"
#include "ResourceRequest.h"
#include "ResourceResponse.h"
#include "SexOSNetwork.h"
#include "SharedBuffer.h"
#include "SynchronousLoaderClient.h"
#include <wtf/Deque.h>
#include <wtf/HashMap.h>
#include <wtf/NeverDestroyed.h>
#include <wtf/text/CString.h>
#include <wtf/text/StringBuilder.h>

namespace WebCore {

namespace {

constexpr unsigned maximumRedirects = 20;
constexpr int errorNoNetwork = 1;
constexpr int errorTooManyRedirects = 47;

// What the host said and WebCore has not heard yet: answers wait while the client is
// still deciding about the response, and while loading is deferred.
struct Answer {
    enum class Kind : uint8_t { Response, Data, Finish };
    Kind kind;
    int number { 0 }; // status, or the finish error
    String text; // header lines, or the finish message
    Vector<uint8_t> bytes;
};

struct Load {
    WTF_DEPRECATED_MAKE_STRUCT_FAST_ALLOCATED(Load);
    uint64_t identifier { 0 };
    RefPtr<ResourceHandle> handle;
    ResourceRequest request;
    Deque<Answer> waiting;
    bool deferred { false };
    bool clientIsDeciding { false };
};

const SexOSNetworkHost* s_host;
uint64_t s_nextLoad = 1;

HashMap<uint64_t, std::unique_ptr<Load>>& loads()
{
    static NeverDestroyed<HashMap<uint64_t, std::unique_ptr<Load>>> map;
    return map;
}

HashMap<ResourceHandle*, uint64_t>& loadOfHandle()
{
    static NeverDestroyed<HashMap<ResourceHandle*, uint64_t>> map;
    return map;
}

Load* loadFor(ResourceHandle& handle)
{
    auto identifier = loadOfHandle().getOptional(&handle);
    return identifier ? loads().get(*identifier) : nullptr;
}

void forget(uint64_t identifier, bool tellHost)
{
    auto load = loads().take(identifier);
    if (!load)
        return;
    loadOfHandle().remove(load->handle.get());
    if (tellHost && s_host && s_host->cancel)
        s_host->cancel(s_host->context, identifier);
}

bool startOnHost(ResourceHandle& handle, const ResourceRequest& request, bool deferred)
{
    if (!s_host || !s_host->start)
        return false;

    StringBuilder headers;
    for (auto& field : request.httpHeaderFields())
        headers.append(field.key, ": "_s, field.value, '\n');
    Vector<uint8_t> body;
    if (RefPtr form = request.httpBody())
        body = form->flatten();

    auto load = makeUnique<Load>();
    auto identifier = s_nextLoad++;
    load->identifier = identifier;
    load->handle = &handle;
    load->request = request;
    load->deferred = deferred;
    loads().add(identifier, WTF::move(load));
    loadOfHandle().set(&handle, identifier);

    if (!s_host->start(s_host->context, identifier, request.httpMethod().utf8().data(), request.url().string().utf8().data(), headers.toString().utf8().data(), body.span().data(), body.size())) {
        forget(identifier, false);
        return false;
    }
    return true;
}

bool isRedirect(int status)
{
    return status == 301 || status == 302 || status == 303 || status == 307 || status == 308;
}

void deliver(uint64_t identifier);

void fail(uint64_t identifier, int code, const String& message)
{
    auto* load = loads().get(identifier);
    if (!load)
        return;
    RefPtr handle = load->handle;
    auto url = load->request.url();
    forget(identifier, true);
    if (auto* client = handle->client())
        client->didFail(handle.get(), ResourceError::fromHost(code, url, message));
}

void heardResponse(uint64_t identifier, int status, const String& headerText)
{
    auto* load = loads().get(identifier);
    RefPtr handle = load->handle;
    auto* client = handle->client();
    if (!client) {
        forget(identifier, true);
        return;
    }

    ResourceResponse response(URL { load->request.url() }, status, headerText.split('\n'));
    auto location = response.httpHeaderField(HTTPHeaderName::Location);
    if (!isRedirect(status) || location.isEmpty()) {
        load->clientIsDeciding = true;
        handle->didReceiveResponse(WTF::move(response), [identifier] {
            if (auto* load = loads().get(identifier)) {
                load->clientIsDeciding = false;
                deliver(identifier);
            }
        });
        return;
    }

    // One hop ends here; the next one is a new host request if WebCore agrees to it.
    if (handle->redirectCount() >= maximumRedirects) {
        fail(identifier, errorTooManyRedirects, "too many redirects"_s);
        return;
    }
    handle->incrementRedirectCount();

    ResourceRequest next = load->request;
    URL target { load->request.url(), location };
    bool crossOrigin = !protocolHostAndPortAreEqual(load->request.url(), target);
    next.setURL(WTF::move(target));
    bool wasPost = equalLettersIgnoringASCIICase(next.httpMethod(), "post"_s);
    if (status == 303 || ((status == 301 || status == 302) && wasPost)) {
        if (!equalLettersIgnoringASCIICase(next.httpMethod(), "head"_s))
            next.setHTTPMethod("GET"_s);
        next.setHTTPBody(nullptr);
        next.clearHTTPContentType();
        next.removeHTTPHeaderField(HTTPHeaderName::ContentLength);
    }
    if (crossOrigin) {
        next.clearHTTPAuthorization();
        next.clearHTTPOrigin();
        handle->markAsHavingCrossOriginRedirect();
    }
    bool deferred = load->deferred;
    forget(identifier, true);

    client->willSendRequestAsync(handle.get(), WTF::move(next), WTF::move(response), [handle, deferred](ResourceRequest&& accepted) {
        if (accepted.isNull() || !handle->client())
            return;
        auto url = accepted.url();
        if (!startOnHost(*handle, accepted, deferred))
            handle->client()->didFail(handle.get(), ResourceError::fromHost(errorNoNetwork, url, "the request could not start"_s));
    });
}

void deliver(uint64_t identifier)
{
    while (true) {
        auto* load = loads().get(identifier);
        if (!load || load->deferred || load->clientIsDeciding || load->waiting.isEmpty())
            return;
        auto answer = load->waiting.takeFirst();
        RefPtr handle = load->handle;
        switch (answer.kind) {
        case Answer::Kind::Response:
            heardResponse(identifier, answer.number, answer.text);
            break;
        case Answer::Kind::Data:
            if (auto* client = handle->client()) {
                auto length = answer.bytes.size();
                client->didReceiveBuffer(handle.get(), SharedBuffer::create(WTF::move(answer.bytes)), length);
            }
            break;
        case Answer::Kind::Finish:
            if (answer.number) {
                fail(identifier, answer.number, answer.text);
                return;
            }
            forget(identifier, false);
            if (auto* client = handle->client())
                client->didFinishLoading(handle.get(), NetworkLoadMetrics { });
            return;
        }
    }
}

void heard(uint64_t identifier, Answer&& answer)
{
    auto* load = loads().get(identifier);
    if (!load)
        return;
    load->waiting.append(WTF::move(answer));
    deliver(identifier);
}

} // namespace

ResourceHandleInternal::~ResourceHandleInternal() = default;

ResourceHandle::~ResourceHandle()
{
    ASSERT(!loadOfHandle().contains(this));
}

bool ResourceHandle::start()
{
    if (!startOnHost(*this, firstRequest(), d->m_defersLoading)) {
        // Told through the client a moment later, as for an address that cannot be shown.
        scheduleFailure(InvalidURLFailure);
    }
    return true;
}

void ResourceHandle::cancel()
{
    if (auto identifier = loadOfHandle().getOptional(this))
        forget(*identifier, true);
}

void ResourceHandle::platformSetDefersLoading(bool defers)
{
    auto* load = loadFor(*this);
    if (!load)
        return;
    load->deferred = defers;
    if (!defers)
        deliver(load->identifier);
}

void ResourceHandle::platformLoadResourceSynchronously(NetworkingContext* context, const ResourceRequest& request, StoredCredentialsPolicy, SecurityOrigin* sourceOrigin, ResourceError& error, ResourceResponse& response, Vector<uint8_t>& data)
{
    if (!s_host || !s_host->start || !s_host->wait) {
        error = ResourceError::fromHost(errorNoNetwork, request.url(), "no network for a synchronous load"_s);
        return;
    }
    SynchronousLoaderClient client;
    Ref handle = adoptRef(*new ResourceHandle(context, request, &client, false, false, ContentEncodingSniffingPolicy::Default, sourceOrigin, false));
    if (!startOnHost(handle, request, false)) {
        error = ResourceError::fromHost(errorNoNetwork, request.url(), "the request could not start"_s);
        return;
    }
    while (!client.messageQueue().killed() && client.error().isNull() && loadFor(handle))
        s_host->wait(s_host->context);
    handle->cancel();
    handle->clearClient();
    error = client.error();
    response = client.response();
    data = WTF::move(client.mutableData());
}

// Passwords for a site (401 with WWW-Authenticate) reach the page as a plain 401 until the
// host has a prompt and a keychain entry for them.
bool ResourceHandle::shouldUseCredentialStorage()
{
    return false;
}

void ResourceHandle::didReceiveAuthenticationChallenge(const AuthenticationChallenge&) { }
void ResourceHandle::receivedCredential(const AuthenticationChallenge&, const Credential&) { }
void ResourceHandle::receivedRequestToContinueWithoutCredential(const AuthenticationChallenge&) { }
void ResourceHandle::receivedCancellation(const AuthenticationChallenge&) { }
void ResourceHandle::receivedRequestToPerformDefaultHandling(const AuthenticationChallenge&) { }
void ResourceHandle::receivedChallengeRejection(const AuthenticationChallenge&) { }

void SynchronousLoaderClient::didReceiveAuthenticationChallenge(ResourceHandle*, const AuthenticationChallenge&) { }

ResourceError SynchronousLoaderClient::platformBadResponseError()
{
    return ResourceError::fromHost(errorNoNetwork, URL(), "a synchronous load may not leave its origin"_s);
}

} // namespace WebCore

using namespace WebCore;

void sexos_network_set_host(const SexOSNetworkHost* host)
{
    s_host = host;
}

const SexOSNetworkHost* sexos_network_host(void)
{
    return s_host;
}

void sexos_network_response(uint64_t load, int status, const char* headers)
{
    heard(load, Answer { Answer::Kind::Response, status, String::fromUTF8(headers ? headers : ""), { } });
}

void sexos_network_data(uint64_t load, const uint8_t* bytes, size_t length)
{
    heard(load, Answer { Answer::Kind::Data, 0, { }, Vector<uint8_t>(std::span { bytes, length }) });
}

void sexos_network_finish(uint64_t load, int error, const char* message)
{
    heard(load, Answer { Answer::Kind::Finish, error, String::fromUTF8(message ? message : ""), { } });
}
