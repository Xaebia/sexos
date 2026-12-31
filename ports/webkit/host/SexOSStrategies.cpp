// SPDX-License-Identifier: GPL-3.0-only
// The engine's process-wide strategies. Loading starts every ResourceLoader at once on
// its ResourceHandle (the host's network queues per site); the clipboard has no
// strategy calls on this port; blobs are WebCore's own in-memory registry.

#include "config.h"
#include "SexOSStrategies.h"

#include <WebCore/BlobDataFileReference.h>
#include <WebCore/BlobPart.h>
#include <WebCore/BlobRegistry.h>
#include <WebCore/BlobRegistryImpl.h>
#include <WebCore/CachedResource.h>
#include <WebCore/DocumentLoader.h>
#include <WebCore/FrameLoader.h>
#include <WebCore/LoaderStrategy.h>
#include <WebCore/LocalFrameInlines.h>
#include <WebCore/MediaStrategy.h>
#include <WebCore/PasteboardCustomData.h>
#include <WebCore/PasteboardItemInfo.h>
#include <WebCore/PasteboardStrategy.h>
#include <WebCore/PolicyContainer.h>
#include <WebCore/PlatformStrategies.h>
#include <WebCore/ResourceError.h>
#include <WebCore/ResourceHandle.h>
#include <WebCore/ResourceLoader.h>
#include <WebCore/ResourceRequest.h>
#include <WebCore/ResourceResponse.h>
#include <WebCore/SubresourceLoader.h>
#include <wtf/HashSet.h>
#include <wtf/NeverDestroyed.h>
#include <wtf/TZoneMallocInlines.h>

namespace SexOSWeb {
using namespace WebCore;

namespace {

// Error codes of the engine's own refusals (the host's network errors have their own
// domain, ResourceError::hostDomain()).
constexpr auto engineDomain = "SexOSWebDomain"_s;
enum : int { Cancelled = 1, Blocked, BlockedByContentBlocker, CannotShowURL, InterruptedForPolicyChange, CannotShowMIMEType, FileDoesNotExist, HTTPSUpgradeLoop, HTTPSOnly, PluginWillHandleLoad };

ResourceError engineError(int code, const URL& url, ASCIILiteral text, ResourceError::Type type = ResourceError::Type::General)
{
    return ResourceError(engineDomain, code, url, text, type);
}

class Loading final : public LoaderStrategy {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(Loading);
public:
    void loadResource(LocalFrame& frame, CachedResource& resource, ResourceRequest&& request, const ResourceLoaderOptions& options, CompletionHandler<void(RefPtr<SubresourceLoader>&&)>&& completionHandler) final
    {
        SubresourceLoader::create(frame, resource, WTF::move(request), options, [this, completionHandler = WTF::move(completionHandler)](RefPtr<SubresourceLoader>&& loader) mutable {
            if (loader) {
                m_active.add(loader.get());
                loader->start();
            }
            completionHandler(WTF::move(loader));
        });
    }

    void loadResourceSynchronously(FrameLoader& frameLoader, ResourceLoaderIdentifier, const ResourceRequest& request, ClientCredentialPolicy, const FetchOptions& options, const HTTPHeaderMap&, ResourceError& error, ResourceResponse& response, Vector<uint8_t>& data) final
    {
        RefPtr document = frameLoader.frame().document();
        ResourceHandle::loadResourceSynchronously(frameLoader.networkingContext(), request, options.credentials == FetchOptions::Credentials::Omit ? StoredCredentialsPolicy::DoNotUse : StoredCredentialsPolicy::Use, document ? &document->securityOrigin() : nullptr, error, response, data);
    }

    void pageLoadCompleted(Page&) final { }
    void browsingContextRemoved(LocalFrame&) final { }

    void remove(ResourceLoader* loader) final { m_active.remove(loader); }
    void setDefersLoading(ResourceLoader&, bool) final { }
    void crossOriginRedirectReceived(ResourceLoader*, const URL&) final { }

    void servePendingRequests(ResourceLoadPriority) final { }
    void suspendPendingRequests() final { }
    void resumePendingRequests() final { }

    // Beacons and link pings: not sent yet. Saying so beats pretending they went out.
    void startPingLoad(LocalFrame&, ResourceRequest& request, const HTTPHeaderMap&, const FetchOptions&, ContentSecurityPolicyImposition, PingLoadCompletionHandler&& completionHandler) final
    {
        if (completionHandler)
            completionHandler(engineError(CannotShowURL, request.url(), "pings are not sent yet"_s), { });
    }

    void preconnectTo(FrameLoader&, ResourceRequest&&, StoredCredentialsPolicy, ShouldPreconnectAsFirstParty, PreconnectCompletionHandler&& completionHandler) final
    {
        if (completionHandler)
            completionHandler({ });
    }

    void setCaptureExtraNetworkLoadMetricsEnabled(bool) final { }

    bool isOnLine() const final { return true; }
    void addOnlineStateChangeListener(Function<void(bool)>&&) final { }

    void isResourceLoadFinished(CachedResource& resource, CompletionHandler<void(bool)>&& callback) final
    {
        callback(!resource.loader() || !m_active.contains(resource.loader()));
    }

    ResourceError cancelledError(const ResourceRequest& request) const final { return engineError(Cancelled, request.url(), "cancelled"_s, ResourceError::Type::Cancellation); }
    ResourceError blockedError(const ResourceRequest& request) const final { return engineError(Blocked, request.url(), "blocked"_s, ResourceError::Type::AccessControl); }
    bool isBlockedError(const ResourceError& error) const final { return error.domain() == engineDomain && error.errorCode() == Blocked; }
    ResourceError blockedByContentBlockerError(const ResourceRequest& request) const final { return engineError(BlockedByContentBlocker, request.url(), "blocked by a content rule"_s, ResourceError::Type::AccessControl); }
    ResourceError cannotShowURLError(const ResourceRequest& request) const final { return engineError(CannotShowURL, request.url(), "this address cannot be shown"_s); }
    ResourceError interruptedForPolicyChangeError(const ResourceRequest& request) const final { return engineError(InterruptedForPolicyChange, request.url(), "the load was handed elsewhere"_s); }
    ResourceError cannotShowMIMETypeError(const ResourceResponse& response) const final { return engineError(CannotShowMIMEType, response.url(), "this kind of content cannot be shown"_s); }
    ResourceError fileDoesNotExistError(const ResourceResponse& response) const final { return engineError(FileDoesNotExist, response.url(), "no such file"_s); }
    ResourceError httpsUpgradeRedirectLoopError(const ResourceRequest& request) const final { return engineError(HTTPSUpgradeLoop, request.url(), "the site keeps sending the secure address back"_s); }
    ResourceError httpNavigationWithHTTPSOnlyError(const ResourceRequest& request) const final { return engineError(HTTPSOnly, request.url(), "only secure addresses are allowed"_s); }
    bool isHttpNavigationWithHTTPSOnlyError(const ResourceError& error) const final { return error.domain() == engineDomain && error.errorCode() == HTTPSOnly; }
    ResourceError pluginWillHandleLoadError(const ResourceResponse& response) const final { return engineError(PluginWillHandleLoad, response.url(), "a plug-in would handle this"_s); }

private:
    HashSet<ResourceLoader*> m_active;
};

// The clipboard the page's scripts see. Empty until the host's clipboard is wired in:
// reads find nothing and writes are dropped (copy and paste by keys do not go this way).
class Clipboard final : public PasteboardStrategy {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(Clipboard);
    String readStringFromPasteboard(size_t, const String&, const String&, const PasteboardContext*) final { return { }; }
    RefPtr<SharedBuffer> readBufferFromPasteboard(std::optional<size_t>, const String&, const String&, const PasteboardContext*) final { return nullptr; }
    URL readURLFromPasteboard(size_t, const String&, String&, const PasteboardContext*) final { return { }; }
    std::optional<PasteboardItemInfo> informationForItemAtIndex(size_t, const String&, int64_t, const PasteboardContext*) final { return std::nullopt; }
    std::optional<Vector<PasteboardItemInfo>> allPasteboardItemInfo(const String&, int64_t, const PasteboardContext*) final { return std::nullopt; }
    int getPasteboardItemsCount(const String&, const PasteboardContext*) final { return 0; }
    Vector<String> typesSafeForDOMToReadAndWrite(const String&, const String&, const PasteboardContext*) final { return { }; }
    int64_t writeCustomData(const Vector<PasteboardCustomData>&, const String&, const PasteboardContext*) final { return 0; }
    bool containsStringSafeForDOMToReadForType(const String&, const String&, const PasteboardContext*) final { return false; }
};

// WebCore's own in-memory blob store behind the interface the rest of WebCore calls.
class Blobs final : public BlobRegistry {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(Blobs);
    void registerInternalFileBlobURL(const URL& url, Ref<BlobDataFileReference>&& file, const String&, const String& contentType) final { m_store.registerInternalFileBlobURL(url, WTF::move(file), contentType); }
    void registerInternalBlobURL(const URL& url, Vector<BlobPart>&& parts, const String& contentType) final { m_store.registerInternalBlobURL(url, WTF::move(parts), contentType); }
    void registerBlobURL(const URL& url, const URL& source, const PolicyContainer& policy, const std::optional<SecurityOriginData>& topOrigin) final { m_store.registerBlobURL(url, source, policy, topOrigin); }
    void registerInternalBlobURLOptionallyFileBacked(const URL& url, const URL& source, RefPtr<BlobDataFileReference>&& file, const String& contentType) final { m_store.registerInternalBlobURLOptionallyFileBacked(url, source, WTF::move(file), contentType, { }); }
    void registerInternalBlobURLForSlice(const URL& url, const URL& source, long long start, long long end, const String& contentType) final { m_store.registerInternalBlobURLForSlice(url, source, start, end, contentType); }
    void unregisterBlobURL(const URL& url, const std::optional<SecurityOriginData>& topOrigin) final { m_store.unregisterBlobURL(url, topOrigin); }
    void registerBlobURLHandle(const URL& url, const std::optional<SecurityOriginData>& topOrigin) final { m_store.registerBlobURLHandle(url, topOrigin); }
    void unregisterBlobURLHandle(const URL& url, const std::optional<SecurityOriginData>& topOrigin) final { m_store.unregisterBlobURLHandle(url, topOrigin); }
    String blobType(const URL& url) final { return m_store.blobType(url); }
    unsigned long long blobSize(const URL& url) final { return m_store.blobSize(url); }
    void writeBlobsToTemporaryFilesForIndexedDB(const Vector<String>& urls, CompletionHandler<void(Vector<String>&&)>&& completionHandler) final { m_store.writeBlobsToTemporaryFilesForIndexedDB(urls, WTF::move(completionHandler)); }
    BlobRegistryImpl* blobRegistryImpl() final { return &m_store; }

    BlobRegistryImpl m_store;
};

class Media final : public MediaStrategy {
    WTF_MAKE_TZONE_ALLOCATED_INLINE(Media);
};

class Strategies final : public PlatformStrategies {
    LoaderStrategy* createLoaderStrategy() final { return new Loading; }
    PasteboardStrategy* createPasteboardStrategy() final { return new Clipboard; }
    MediaStrategy* createMediaStrategy() final { return new Media; }
    BlobRegistry* createBlobRegistry() final { return new Blobs; }
};

} // namespace

void installStrategies()
{
    static NeverDestroyed<Strategies> strategies;
    setPlatformStrategies(&strategies.get());
}

} // namespace SexOSWeb
