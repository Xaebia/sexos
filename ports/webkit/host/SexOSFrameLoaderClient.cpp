// SPDX-License-Identifier: GPL-3.0-only AND BSD-2-Clause
// WebKit for SexOS (ports/webkit). The list of what WebCore asks of this client, and the
// answers that do nothing, are taken from WebKit's own empty clients
// (Source/WebCore/loader/EmptyClients.cpp, EmptyFrameLoaderClient.h):
//   Copyright (C) 2006 Eric Seidel <eric@webkit.org>
//   Copyright (C) 2008-2025 Apple Inc. All rights reserved.
//   Copyright (C) Research In Motion Limited 2011. All rights reserved.
// Redistribution and use in source and binary forms, with or without modification, are
// permitted provided that the following conditions are met: 1. Redistributions of source
// code must retain the above copyright notice, this list of conditions and the following
// disclaimer. 2. Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation and/or other
// materials provided with the distribution. THIS SOFTWARE IS PROVIDED BY APPLE INC. ``AS
// IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES ARE DISCLAIMED; IN NO EVENT SHALL APPLE INC.
// OR CONTRIBUTORS BE LIABLE FOR ANY DAMAGES ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE. The answers that do something are ours.

#include "config.h"
#include "SexOSFrameLoaderClient.h"

#include "SexOSWebViewPrivate.h"
#include <WebCore/BackForwardController.h>
#include <WebCore/CachedFrame.h>
#include <WebCore/DocumentLoader.h>
#include <WebCore/DocumentPage.h>
#include <WebCore/DocumentView.h>
#include <WebCore/FormState.h>
#include <WebCore/FrameLoader.h>
#include <WebCore/FrameNetworkingContext.h>
#include <WebCore/FrameTree.h>
#include <WebCore/FrameTreeSyncData.h>
#include <WebCore/HTMLFrameOwnerElement.h>
#include <WebCore/HTMLPlugInElement.h>
#include <WebCore/HistoryController.h>
#include <WebCore/HistoryItem.h>
#include <WebCore/HitTestResult.h>
#include <WebCore/LocalFrameInlines.h>
#include <WebCore/LocalFrameView.h>
#include <WebCore/MIMETypeRegistry.h>
#include <WebCore/NavigationAction.h>
#include <WebCore/NetworkStorageSession.h>
#include <WebCore/Page.h>
#include <WebCore/ProgressTracker.h>
#include <WebCore/ResourceError.h>
#include <WebCore/ResourceRequest.h>
#include <WebCore/ResourceResponse.h>
#include <WebCore/ScriptController.h>
#include <WebCore/SharedBuffer.h>
#include <WebCore/StringWithDirection.h>
#include <WebCore/Widget.h>
#include <wtf/NeverDestroyed.h>
#include <wtf/text/CString.h>

namespace SexOSWeb {

// One cookie and storage session for the whole engine: the host's jar stands behind it.
NetworkStorageSession& storageSession()
{
    static NeverDestroyed<NetworkStorageSession> session(PAL::SessionID::defaultSessionID(), nullptr);
    return session;
}

namespace {

class NetworkingContextSexOS final : public FrameNetworkingContext {
public:
    static Ref<NetworkingContextSexOS> create(LocalFrame* frame) { return adoptRef(*new NetworkingContextSexOS(frame)); }

private:
    explicit NetworkingContextSexOS(LocalFrame* frame)
        : FrameNetworkingContext(frame)
    {
    }

    NetworkStorageSession* storageSession() const final { return &SexOSWeb::storageSession(); }
};

}

FrameLoaderClientSexOS::FrameLoaderClientSexOS(sexos_web_view& view, LocalFrame& frame, FrameLoader& loader)
    : LocalFrameLoaderClient(loader)
    , m_view(view)
    , m_frame(frame)
{
}

bool FrameLoaderClientSexOS::isMainFrame() const
{
    return m_frame->isMainFrame();
}

Ref<DocumentLoader> FrameLoaderClientSexOS::createDocumentLoader(ResourceRequest&& request, SubstituteData&& substituteData, ResourceRequest&& originalRequest)
{
    return DocumentLoader::create(WTF::move(request), WTF::move(substituteData), WTF::move(originalRequest));
}

Ref<DocumentLoader> FrameLoaderClientSexOS::createDocumentLoader(ResourceRequest&& request, SubstituteData&& substituteData)
{
    return DocumentLoader::create(WTF::move(request), WTF::move(substituteData), { });
}

void FrameLoaderClientSexOS::dispatchDecidePolicyForNewWindowAction(const NavigationAction&, const ResourceRequest& request, FormState*, const String&, std::optional<HitTestResult>&&, FramePolicyFunction&& function)
{
    // A link or form aimed at a new window: the host opens a tab for the address. The new
    // tab is a fresh view, so the opener relation (window.opener) is not kept.
    if (m_view.host.open)
        m_view.host.open(m_view.host.context, request.url().string().utf8().data());
    function(PolicyAction::Ignore);
}

void FrameLoaderClientSexOS::dispatchDecidePolicyForNavigationAction(const NavigationAction&, const ResourceRequest&, const ResourceResponse&, FormState*, const String&, std::optional<NavigationIdentifier>, std::optional<HitTestResult>&&, bool, NavigationUpgradeToHTTPSBehavior, SandboxFlags, PolicyDecisionMode, FramePolicyFunction&& function)
{
    // Every navigation a page or its user starts may go ahead; WebCore has already applied
    // the web's own rules (sandbox, content security policy) before asking.
    function(PolicyAction::Use);
}

void FrameLoaderClientSexOS::updateSandboxFlags(SandboxFlags)
{
}

void FrameLoaderClientSexOS::updateOpener(std::optional<FrameIdentifier>)
{
}

void FrameLoaderClientSexOS::setPrinting(bool, FloatSize, FloatSize, float, AdjustViewSize)
{
}

void FrameLoaderClientSexOS::dispatchWillSendSubmitEvent(Ref<FormState>&&)
{
}

void FrameLoaderClientSexOS::dispatchWillSubmitForm(FormState&, URL&&, String&&, CompletionHandler<void()>&& completionHandler)
{
    completionHandler();
}

RefPtr<LocalFrame> FrameLoaderClientSexOS::createFrame(const AtomString& name, HTMLFrameOwnerElement& owner)
{
    RefPtr page = m_frame->page();
    if (!page)
        return nullptr;
    auto* view = &m_view;
    Ref subframe = LocalFrame::createSubframe(*page, [view](auto& frame, auto& loader) -> UniqueRef<LocalFrameLoaderClient> {
        return makeUniqueRefWithoutRefCountedCheck<FrameLoaderClientSexOS>(*view, frame, loader);
    }, generateFrameIdentifier(), owner.sandboxFlags(), owner.referrerPolicy(), owner, FrameTreeSyncData::create());
    subframe->tree().setSpecifiedName(name);
    subframe->init();
    // Scripts run by init() may already have taken the frame out again.
    if (!subframe->page())
        return nullptr;
    return subframe;
}

RefPtr<Widget> FrameLoaderClientSexOS::createPlugin(HTMLPlugInElement&, const URL&, const Vector<AtomString>&, const Vector<AtomString>&, const String&, bool)
{
    return nullptr;
}

bool FrameLoaderClientSexOS::hasWebView() const
{
    return true;
}

void FrameLoaderClientSexOS::makeRepresentation(DocumentLoader*)
{
}

void FrameLoaderClientSexOS::forceLayoutForNonHTML()
{
}

void FrameLoaderClientSexOS::setCopiesOnScroll()
{
}

void FrameLoaderClientSexOS::detachedFromParent2()
{
}

void FrameLoaderClientSexOS::detachedFromParent3()
{
}

void FrameLoaderClientSexOS::convertMainResourceLoadToDownload(DocumentLoader*, const ResourceRequest& request, const ResourceResponse& response)
{
    if (m_view.host.download)
        m_view.host.download(m_view.host.context, request.url().string().utf8().data(), response.suggestedFilename().utf8().data());
}

void FrameLoaderClientSexOS::assignIdentifierToInitialRequest(ResourceLoaderIdentifier, DocumentLoader*, const ResourceRequest&)
{
}

bool FrameLoaderClientSexOS::shouldUseCredentialStorage(DocumentLoader*, ResourceLoaderIdentifier)
{
    return false;
}

void FrameLoaderClientSexOS::dispatchWillSendRequest(DocumentLoader*, ResourceLoaderIdentifier, ResourceRequest&, const ResourceResponse&)
{
}

void FrameLoaderClientSexOS::dispatchDidReceiveAuthenticationChallenge(DocumentLoader*, ResourceLoaderIdentifier, const AuthenticationChallenge&)
{
}

void FrameLoaderClientSexOS::dispatchDidReceiveResponse(DocumentLoader*, ResourceLoaderIdentifier, const ResourceResponse&)
{
}

void FrameLoaderClientSexOS::dispatchDidReceiveContentLength(DocumentLoader*, ResourceLoaderIdentifier, int)
{
}

void FrameLoaderClientSexOS::dispatchDidFinishLoading(DocumentLoader*, ResourceLoaderIdentifier)
{
}

void FrameLoaderClientSexOS::dispatchDidFailLoading(DocumentLoader*, ResourceLoaderIdentifier, const ResourceError&)
{
}

bool FrameLoaderClientSexOS::dispatchDidLoadResourceFromMemoryCache(DocumentLoader*, const ResourceRequest&, const ResourceResponse&, int)
{
    return false;
}

void FrameLoaderClientSexOS::dispatchDidDispatchOnloadEvents()
{
}

void FrameLoaderClientSexOS::dispatchDidReceiveServerRedirectForProvisionalLoad()
{
    if (isMainFrame() && m_frame->loader().provisionalDocumentLoader())
        m_view.tellAddress(m_frame->loader().provisionalDocumentLoader()->url());
}

void FrameLoaderClientSexOS::dispatchDidCancelClientRedirect()
{
}

void FrameLoaderClientSexOS::dispatchWillPerformClientRedirect(const URL&, double, WallTime, LockBackForwardList)
{
}

void FrameLoaderClientSexOS::dispatchDidChangeLocationWithinPage()
{
    // The address changed with no new document (a fragment, or the page's own history calls).
    if (isMainFrame() && m_frame->document())
        m_view.tellAddress(m_frame->document()->url());
}

void FrameLoaderClientSexOS::dispatchDidPushStateWithinPage()
{
    // The address changed with no new document (a fragment, or the page's own history calls).
    if (isMainFrame() && m_frame->document())
        m_view.tellAddress(m_frame->document()->url());
}

void FrameLoaderClientSexOS::dispatchDidReplaceStateWithinPage()
{
    // The address changed with no new document (a fragment, or the page's own history calls).
    if (isMainFrame() && m_frame->document())
        m_view.tellAddress(m_frame->document()->url());
}

void FrameLoaderClientSexOS::dispatchDidPopStateWithinPage()
{
    // The address changed with no new document (a fragment, or the page's own history calls).
    if (isMainFrame() && m_frame->document())
        m_view.tellAddress(m_frame->document()->url());
}

void FrameLoaderClientSexOS::dispatchWillClose()
{
}

void FrameLoaderClientSexOS::dispatchDidStartProvisionalLoad()
{
    if (isMainFrame())
        m_view.tellAddress(m_frame->loader().provisionalDocumentLoader() ? m_frame->loader().provisionalDocumentLoader()->url() : URL());
}

void FrameLoaderClientSexOS::dispatchDidReceiveTitle(const StringWithDirection& title)
{
    if (isMainFrame())
        m_view.tellTitle(title.string);
}

void FrameLoaderClientSexOS::dispatchDidCommitLoad(std::optional<HasInsecureContent>, std::optional<UsedLegacyTLS>, std::optional<WasPrivateRelayed>)
{
    if (!isMainFrame())
        return;
    m_view.tellAddress(m_frame->document() ? m_frame->document()->url() : URL());
    m_view.tellTitle(emptyString());
    m_view.invalidate(IntRect({ }, m_view.size));
}

void FrameLoaderClientSexOS::dispatchDidFailProvisionalLoad(const ResourceError& error, WillContinueLoading, WillInternallyHandleFailure)
{
    if (isMainFrame())
        m_view.tellFailed(error);
}

void FrameLoaderClientSexOS::dispatchDidFailLoad(const ResourceError& error)
{
    if (isMainFrame())
        m_view.tellFailed(error);
}

void FrameLoaderClientSexOS::dispatchDidFinishDocumentLoad()
{
}

void FrameLoaderClientSexOS::dispatchDidFinishLoad()
{
    if (isMainFrame())
        m_view.invalidate(IntRect({ }, m_view.size));
}

void FrameLoaderClientSexOS::dispatchDidReachLayoutMilestone(OptionSet<LayoutMilestone>)
{
}

void FrameLoaderClientSexOS::dispatchDidReachVisuallyNonEmptyState()
{
    if (isMainFrame())
        m_view.invalidate(IntRect({ }, m_view.size));
}

LocalFrame* FrameLoaderClientSexOS::dispatchCreatePage(const NavigationAction&, NewFrameOpenerPolicy, const String&)
{
    return nullptr;
}

void FrameLoaderClientSexOS::dispatchShow()
{
}

void FrameLoaderClientSexOS::dispatchDecidePolicyForResponse(const ResourceResponse& response, const ResourceRequest& request, const String&, FramePolicyFunction&& function)
{
    if (response.isAttachment() || !canShowMIMEType(response.mimeType())) {
        // Not a page: the host downloads the address itself, with its own network.
        if (m_view.host.download)
            m_view.host.download(m_view.host.context, request.url().string().utf8().data(), response.suggestedFilename().utf8().data());
        function(PolicyAction::Ignore);
        return;
    }
    function(PolicyAction::Use);
}

void FrameLoaderClientSexOS::cancelPolicyCheck()
{
}

void FrameLoaderClientSexOS::dispatchUnableToImplementPolicy(const ResourceError&)
{
}

void FrameLoaderClientSexOS::revertToProvisionalState(DocumentLoader*)
{
}

void FrameLoaderClientSexOS::setMainDocumentError(DocumentLoader*, const ResourceError&)
{
}

void FrameLoaderClientSexOS::setMainFrameDocumentReady(bool)
{
}

void FrameLoaderClientSexOS::startDownload(const ResourceRequest& request, const String& suggestedName, FromDownloadAttribute)
{
    if (m_view.host.download)
        m_view.host.download(m_view.host.context, request.url().string().utf8().data(), suggestedName.utf8().data());
}

void FrameLoaderClientSexOS::willChangeTitle(DocumentLoader*)
{
}

void FrameLoaderClientSexOS::didChangeTitle(DocumentLoader*)
{
}

void FrameLoaderClientSexOS::willReplaceMultipartContent()
{
}

void FrameLoaderClientSexOS::didReplaceMultipartContent()
{
}

void FrameLoaderClientSexOS::committedLoad(DocumentLoader* loader, const SharedBuffer& data)
{
    loader->commitData(data);
}

void FrameLoaderClientSexOS::finishedLoading(DocumentLoader*)
{
}

bool FrameLoaderClientSexOS::shouldFallBack(const ResourceError& error) const
{
    // <object> shows its fallback content for any failure but a cancelled load.
    return !error.isCancellation();
}

void FrameLoaderClientSexOS::loadStorageAccessQuirksIfNeeded()
{
}

bool FrameLoaderClientSexOS::canHandleRequest(const ResourceRequest&) const
{
    return true;
}

bool FrameLoaderClientSexOS::canShowMIMEType(const String& type) const
{
    return type.isEmpty() || MIMETypeRegistry::canShowMIMEType(type);
}

bool FrameLoaderClientSexOS::canShowMIMETypeAsHTML(const String&) const
{
    return false;
}

bool FrameLoaderClientSexOS::representationExistsForURLScheme(StringView) const
{
    return false;
}

String FrameLoaderClientSexOS::generatedMIMETypeForURLScheme(StringView) const
{
    return emptyString();
}

void FrameLoaderClientSexOS::frameLoadCompleted()
{
}

void FrameLoaderClientSexOS::restoreViewState()
{
}

void FrameLoaderClientSexOS::provisionalLoadStarted()
{
}

void FrameLoaderClientSexOS::didFinishLoad()
{
}

void FrameLoaderClientSexOS::prepareForDataSourceReplacement()
{
}

void FrameLoaderClientSexOS::updateCachedDocumentLoader(DocumentLoader&)
{
}

void FrameLoaderClientSexOS::setTitle(const StringWithDirection&, const URL&)
{
}

String FrameLoaderClientSexOS::userAgent(const URL&) const
{
    return userAgentString();
}

void FrameLoaderClientSexOS::savePlatformDataToCachedFrame(CachedFrame*)
{
}

void FrameLoaderClientSexOS::transitionToCommittedFromCachedFrame(CachedFrame*)
{
}

void FrameLoaderClientSexOS::transitionToCommittedForNewPage(InitializingIframe)
{
    Ref frame = m_frame.get();
    RefPtr oldView = frame->view();
    auto size = isMainFrame() || !oldView ? m_view.size : oldView->size();
    frame->createView(size, Color::white, { }, false);
    if (isMainFrame() && frame->view())
        frame->view()->setTransparent(false);
}

void FrameLoaderClientSexOS::didRestoreFromBackForwardCache()
{
}

void FrameLoaderClientSexOS::updateGlobalHistory()
{
    if (isMainFrame() && m_view.host.visited && m_frame->loader().documentLoader())
        m_view.host.visited(m_view.host.context, m_frame->loader().documentLoader()->url().string().utf8().data());
}

void FrameLoaderClientSexOS::updateGlobalHistoryRedirectLinks()
{
}

ShouldGoToHistoryItem FrameLoaderClientSexOS::shouldGoToHistoryItem(HistoryItem&, IsSameDocumentNavigation) const
{
    return ShouldGoToHistoryItem::Yes;
}

bool FrameLoaderClientSexOS::supportsAsyncShouldGoToHistoryItem() const
{
    return false;
}

void FrameLoaderClientSexOS::shouldGoToHistoryItemAsync(HistoryItem&, CompletionHandler<void(ShouldGoToHistoryItem)>&&) const
{
    RELEASE_ASSERT_NOT_REACHED();
}

void FrameLoaderClientSexOS::dispatchGoToBackForwardItemAtIndex(int)
{
}

void FrameLoaderClientSexOS::dispatchEnqueueHistoryTraversalDelta(int)
{
}

void FrameLoaderClientSexOS::saveViewStateToItem(HistoryItem&)
{
}

bool FrameLoaderClientSexOS::canCachePage() const
{
    // Going back reloads from the host's cache; whole live pages are not kept (yet).
    return false;
}

ObjectContentType FrameLoaderClientSexOS::objectContentType(const URL& url, const String& typeIn)
{
    String type = typeIn;
    if (type.isEmpty()) {
        auto path = url.path();
        auto dot = path.reverseFind('.');
        if (dot == notFound)
            return ObjectContentType::Frame;
        type = MIMETypeRegistry::mimeTypeForExtension(path.substring(dot + 1));
        if (type.isEmpty())
            return ObjectContentType::Frame;
    }
    if (MIMETypeRegistry::isSupportedImageMIMEType(type))
        return ObjectContentType::Image;
    if (MIMETypeRegistry::isSupportedNonImageMIMEType(type))
        return ObjectContentType::Frame;
    return ObjectContentType::None;
}

AtomString FrameLoaderClientSexOS::overrideMediaType() const
{
    return nullAtom();
}

void FrameLoaderClientSexOS::redirectDataToPlugin(Widget&)
{
}

void FrameLoaderClientSexOS::dispatchDidClearWindowObjectInWorld(DOMWrapperWorld&)
{
}

bool FrameLoaderClientSexOS::isEmptyFrameLoaderClient() const
{
    return false;
}

void FrameLoaderClientSexOS::prefetchDNS(const String&)
{
}

RefPtr<HistoryItem> FrameLoaderClientSexOS::createHistoryItemTree(bool clipAtTarget, BackForwardItemIdentifier item) const
{
    Ref frame = m_frame.get();
    return frame->loader().history().createItemTree(frame, clipAtTarget, item);
}

bool FrameLoaderClientSexOS::hasFrameSpecificStorageAccess()
{
    return false;
}

void FrameLoaderClientSexOS::revokeFrameSpecificStorageAccess()
{
}

void FrameLoaderClientSexOS::dispatchLoadEventToOwnerElementInAnotherProcess()
{
}

Ref<FrameNetworkingContext> FrameLoaderClientSexOS::createNetworkingContext()
{
    return NetworkingContextSexOS::create(m_frame.ptr());
}

void FrameLoaderClientSexOS::sendH2Ping(const URL& url, CompletionHandler<void(Expected<Seconds, ResourceError>&&)>&& completionHandler)
{
    ASSERT_NOT_REACHED();
    completionHandler(makeUnexpected(internalError(url)));
}

}
