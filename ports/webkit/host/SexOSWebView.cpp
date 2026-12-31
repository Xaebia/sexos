// SPDX-License-Identifier: GPL-3.0-only
// sexos_web.h over WebCore: one Page per view with our own clients (loading, window,
// editing, history), painted by cairo into the host's pixels.

#include "config.h"
#include "sexos_web.h"

#include "SexOSChromeClient.h"
#include "SexOSEditorClient.h"
#include "SexOSFrameLoaderClient.h"
#include "SexOSStrategies.h"
#include "SexOSPopupMenu.h"
#include "SexOSStorage.h"
#include <WebCore/ScriptController.h>
#include <WebCore/DatabaseProvider.h>
#include <WebCore/StorageNamespaceProvider.h>
#include "SexOSWebViewPrivate.h"
#include <JavaScriptCore/InitializeThreading.h>
#include <WebCore/BackForwardClient.h>
#include <WebCore/BackForwardController.h>
#include <WebCore/CommonVM.h>
#include <WebCore/CookieJar.h>
#include <WebCore/Document.h>
#include <WebCore/DocumentLoader.h>
#include <WebCore/DocumentView.h>
#include <WebCore/EmptyClients.h>
#include <WebCore/EventHandler.h>
#include <WebCore/FocusController.h>
#include <WebCore/FrameLoadRequest.h>
#include <WebCore/FrameLoader.h>
#include <WebCore/GraphicsContextCairo.h>
#include <WebCore/HandleUserInputEventResult.h>
#include <WebCore/HistoryItem.h>
#include <WebCore/LocalFrameInlines.h>
#include <WebCore/LocalFrameView.h>
#include <WebCore/NetworkStorageSession.h>
#include <WebCore/Page.h>
#include <WebCore/PageConfiguration.h>
#include <WebCore/PlatformKeyboardEvent.h>
#include <WebCore/PlatformMouseEvent.h>
#include <WebCore/PlatformWheelEvent.h>
#include <WebCore/ProgressTracker.h>
#include <WebCore/ProgressTrackerClient.h>
#include <WebCore/RefPtrCairo.h>
#include <WebCore/ResourceError.h>
#include <WebCore/ResourceRequest.h>
#include <WebCore/ResourceResponse.h>
#include <WebCore/ScrollingCoordinatorTypes.h>
#include <WebCore/Settings.h>
#include <WebCore/SexOSPlatform.h>
#include <WebCore/SharedBuffer.h>
#include <WebCore/StorageSessionProvider.h>
#include <WebCore/SubstituteData.h>
#include <WebCore/WebCoreJITOperations.h>
#include <cairo.h>
#include <pal/SessionID.h>
#include <wtf/MainThread.h>
#include <wtf/RunLoop.h>
#include <wtf/text/CString.h>
#include <wtf/text/MakeString.h>

using namespace WebCore;

namespace WebCore {
void setCurrentModifiersSexOS(OptionSet<PlatformEvent::Modifier>);
}

// ---- what the view tells its host -------------------------------------------------------

void sexos_web_view::invalidate(const IntRect& rect)
{
    auto visible = intersection(rect, IntRect({ }, size));
    if (!visible.isEmpty() && host.needs_paint)
        host.needs_paint(host.context, visible.x(), visible.y(), visible.width(), visible.height());
}

void sexos_web_view::tellTitle(const String& title)
{
    if (host.title)
        host.title(host.context, title.utf8().data());
}

void sexos_web_view::tellAddress(const URL& url)
{
    if (url.string() == toldAddress)
        return;
    toldAddress = url.string();
    if (host.address)
        host.address(host.context, toldAddress.utf8().data());
}

void sexos_web_view::tellLoading(bool loading, double progress)
{
    int percent = std::clamp(static_cast<int>(progress * 100), 0, 100);
    if (loading == toldLoading && percent == toldPercent)
        return;
    toldLoading = loading;
    toldPercent = percent;
    if (host.loading)
        host.loading(host.context, loading, percent);
}

void sexos_web_view::tellFailed(const ResourceError& error)
{
    // Stopping a load, or one load replacing another, is not a failure to show.
    if (error.isCancellation() || !host.failed)
        return;
    host.failed(host.context, error.failingURL().string().utf8().data(), error.errorCode(), error.localizedDescription().utf8().data());
}

// ---- the page's clients that are small enough to live here ---------------------------------

namespace SexOSWeb {

String userAgentString()
{
    // What sites expect of a WebKit browser on a free desktop; the engine version is the
    // one WebKit itself reports and keeps frozen.
    return "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Safari/605.1.15"_s;
}

namespace {

// The view's own history: what Back and Forward walk.
class BackForwardList final : public BackForwardClient {
public:
    static Ref<BackForwardList> create() { return adoptRef(*new BackForwardList); }

private:
    void addItem(Ref<HistoryItem>&& item) final
    {
        // A new page from the middle of the list drops what was ahead of it.
        if (m_current + 1 < static_cast<int>(m_items.size()))
            m_items.shrink(m_current + 1);
        if (m_items.size() >= 200) {
            m_items.removeAt(0);
            --m_current;
        }
        m_items.append(WTF::move(item));
        m_current = static_cast<int>(m_items.size()) - 1;
    }
    void setChildItem(BackForwardFrameItemIdentifier, Ref<HistoryItem>&&) final { }
    void goToItem(HistoryItem& item) final
    {
        for (unsigned i = 0; i < m_items.size(); ++i) {
            if (m_items[i].ptr() == &item) {
                m_current = static_cast<int>(i);
                return;
            }
        }
    }
    Vector<Ref<HistoryItem>> allItems(FrameIdentifier) final { return m_items; }
    RefPtr<HistoryItem> itemAtIndex(int offset, FrameIdentifier) final
    {
        int index = m_current + offset;
        if (index < 0 || index >= static_cast<int>(m_items.size()))
            return nullptr;
        return m_items[index].ptr();
    }
    unsigned backListCount() const final { return m_current > 0 ? m_current : 0; }
    unsigned forwardListCount() const final { return m_current < 0 ? 0 : m_items.size() - m_current - 1; }
    bool containsItem(const HistoryItem& item) const final
    {
        return m_items.containsIf([&](auto& held) { return held.ptr() == &item; });
    }
    void close() final
    {
        m_items.clear();
        m_current = -1;
    }

    Vector<Ref<HistoryItem>> m_items;
    int m_current { -1 };
};

class ProgressClient final : public ProgressTrackerClient {
    WTF_DEPRECATED_MAKE_FAST_ALLOCATED(ProgressClient);
public:
    explicit ProgressClient(sexos_web_view& view)
        : m_view(view)
    {
    }

private:
    double progress() const { return m_view.page ? m_view.page->progress().estimatedProgress() : 0; }
    void progressStarted(LocalFrame&) final { m_view.tellLoading(true, progress()); }
    void progressEstimateChanged(LocalFrame&) final { m_view.tellLoading(true, progress()); }
    void progressFinished(LocalFrame&) final { m_view.tellLoading(false, 1); }

    sexos_web_view& m_view;
};

class SessionProvider final : public StorageSessionProvider {
    NetworkStorageSession* storageSession() const final { return &SexOSWeb::storageSession(); }
};

}

PageConfiguration pageConfiguration(sexos_web_view& view)
{
    // WebCore's empty set for the many clients a browser view does not need (speech,
    // payment, model players); ours for the ones that make a page live.
    auto configuration = pageConfigurationWithEmptyClients(PageIdentifier::generate(), PAL::SessionID::defaultSessionID());
    // (A page without an identifier gets no media session manager, and play() never starts.)
    configuration.chromeClient = makeUniqueRef<ChromeClientSexOS>(view);
    configuration.editorClient = makeUniqueRef<EditorClientSexOS>(view);
    configuration.progressTrackerClient = makeUniqueRef<ProgressClient>(view);
    configuration.backForwardClient = BackForwardList::create();
    configuration.cookieJar = CookieJar::create(adoptRef(*new SessionProvider));
    configuration.storageNamespaceProvider = SexOSWeb::createStorageProvider();
#if defined(SEXOS_WEB_INDEXED_DATABASE)
    configuration.databaseProvider = SexOSWeb::createDatabaseProvider();
#endif
    auto* held = &view;
    configuration.mainFrameCreationParameters = PageConfiguration::LocalMainFrameCreationParameters {
        CompletionHandler<UniqueRef<LocalFrameLoaderClient>(LocalFrame&, FrameLoader&)> { [held](auto& frame, auto& loader) -> UniqueRef<LocalFrameLoaderClient> {
            return makeUniqueRefWithoutRefCountedCheck<FrameLoaderClientSexOS>(*held, frame, loader);
        } },
        SandboxFlags { },
        ReferrerPolicy::EmptyString
    };
    return configuration;
}

}

// ---- sexos_web.h -----------------------------------------------------------------------

static RefPtr<LocalFrame> mainFrame(const sexos_web_view* view)
{
    return view && view->page ? view->page->localMainFrame() : nullptr;
}

extern "C" void sexos_web_prepare_fonts(void);

void sexos_web_initialize(void)
{
    static bool done;
    if (done)
        return;
    done = true;
    sexos_web_prepare_fonts();
    JSC::initialize();
    // Also makes this thread's run loop the main one (a second RunLoop::initializeMain() is a crash).
    WTF::initializeMainThread();
    WebCore::populateJITOperations();
    SexOSWeb::installStrategies();
}

void sexos_web_pump(void)
{
    RunLoop::cycle();
    SexOSWeb::saveStorage();
}

sexos_web_view* sexos_web_view_create(int width, int height)
{
    auto* view = new sexos_web_view;
    view->size = IntSize(width, height);
    view->page = Page::create(SexOSWeb::pageConfiguration(*view));

    auto& settings = view->page->settings();
    settings.setScriptEnabled(true);
    settings.setAcceleratedCompositingEnabled(false);
    settings.setJavaScriptCanOpenWindowsAutomatically(false);
    settings.setDefaultFontSize(16);
    settings.setDefaultFixedFontSize(13);
    // Bare WebCore leaves these off; every browser built on it turns them on.
    settings.setLoadsImagesAutomatically(true);
    settings.setLocalStorageEnabled(true);
    settings.setSessionStorageEnabled(true);
    settings.setLazyImageLoadingEnabled(true);
    settings.setLazyIframeLoadingEnabled(true);
    settings.setDownloadAttributeEnabled(true);
    settings.setInteractiveFormValidationEnabled(true);
    settings.setNeedsSiteSpecificQuirks(true);
    settings.setTextAreasAreResizable(true);
    settings.setUserActivationAPIEnabled(true);
    settings.setVisualViewportAPIEnabled(true);
    settings.setCompressionStreamEnabled(true);
    settings.setMediaCapabilitiesEnabled(true);

    RefPtr frame = view->page->localMainFrame();
    frame->createView(view->size, Color::white, { }, false);
    frame->init();

    // A view is a shown, active window until the host says otherwise: timers and animation
    // frames run at full rate. Said once the frame has its first document: the focus
    // controller tells that document's selection.
    view->page->setActivityState({ ActivityState::IsVisible, ActivityState::IsInWindow, ActivityState::WindowIsActive, ActivityState::IsFocused });
    return view;
}

void sexos_web_view_destroy(sexos_web_view* view)
{
    if (!view)
        return;
    view->host = { };
    if (RefPtr frame = mainFrame(view))
        frame->loader().detachFromParent();
    if (view->page)
        SexOSWeb::forgetSessionStorage(*view->page);
    view->page = nullptr;
    delete view;
}

void sexos_web_view_set_host(sexos_web_view* view, const sexos_web_view_host* host)
{
    view->host = host ? *host : sexos_web_view_host { };
}

void sexos_web_view_resize(sexos_web_view* view, int width, int height)
{
    view->size = IntSize(width, height);
    if (RefPtr frame = mainFrame(view); frame && frame->view())
        frame->view()->resize(view->size);
    view->invalidate(IntRect({ }, view->size));
}

void sexos_web_view_load_url(sexos_web_view* view, const char* url)
{
    RefPtr frame = mainFrame(view);
    if (!frame || !url)
        return;
    frame->loader().load(FrameLoadRequest(*frame, ResourceRequest(URL { String::fromUTF8(url) })));
}

void sexos_web_view_load_html(sexos_web_view* view, const char* html, size_t length, const char* baseURL)
{
    RefPtr frame = mainFrame(view);
    if (!frame)
        return;
    URL base { baseURL ? String::fromUTF8(baseURL) : "about:blank"_s };
    // WebKit only loads the about: pages it knows (blank, srcdoc). A host's own about:NAME page
    // is about:blank#NAME to the engine.
    if (base.protocolIsAbout() && !base.isAboutBlank() && !base.isAboutSrcDoc())
        base = URL { makeString("about:blank#"_s, base.path()) };
    ResourceResponse response(URL { base }, "text/html"_s, static_cast<long long>(length), "UTF-8"_s);
    SubstituteData data(SharedBuffer::create(std::span { reinterpret_cast<const uint8_t*>(html), length }), URL { base }, WTF::move(response), SubstituteData::SessionHistoryVisibility::Visible);
    frame->loader().load(FrameLoadRequest(*frame, ResourceRequest(WTF::move(base)), WTF::move(data)));
}

void sexos_web_view_run_script(sexos_web_view* view, const char* script, size_t length)
{
    RefPtr frame = mainFrame(view);
    if (!frame || !script)
        return;
    frame->script().executeScriptIgnoringException(String::fromUTF8(std::span { script, length }), JSC::SourceTaintedOrigin::Untainted, true);
}

void sexos_web_view_reload(sexos_web_view* view)
{
    if (RefPtr frame = mainFrame(view))
        frame->loader().reload();
}

void sexos_web_view_stop(sexos_web_view* view)
{
    if (RefPtr frame = mainFrame(view))
        frame->loader().stopForUserCancel();
}

int sexos_web_view_can_go(const sexos_web_view* view, int steps)
{
    return view && view->page && steps && view->page->backForward().canGoBackOrForward(steps);
}

void sexos_web_view_go(sexos_web_view* view, int steps)
{
    if (sexos_web_view_can_go(view, steps))
        view->page->backForward().goBackOrForward(steps);
}

int sexos_web_view_is_loading(const sexos_web_view* view)
{
    RefPtr frame = mainFrame(view);
    if (!frame)
        return 0;
    RefPtr document = frame->document();
    return document && (document->parsing() || frame->loader().isLoading()) ? 1 : 0;
}

size_t sexos_web_view_title(const sexos_web_view* view, char* out, size_t capacity)
{
    CString title;
    if (RefPtr frame = mainFrame(view); frame && frame->document())
        title = frame->document()->title().utf8();
    if (capacity) {
        size_t copied = std::min(title.length(), capacity - 1);
        memcpy(out, title.data(), copied);
        out[copied] = 0;
    }
    return title.length();
}

static size_t copyOut(const CString& text, char* out, size_t capacity)
{
    if (capacity) {
        size_t copied = std::min(text.length(), capacity - 1);
        memcpy(out, text.data(), copied);
        out[copied] = 0;
    }
    return text.length();
}

size_t sexos_web_view_url(const sexos_web_view* view, char* out, size_t capacity)
{
    CString url;
    if (RefPtr frame = mainFrame(view); frame && frame->document())
        url = frame->document()->url().string().utf8();
    return copyOut(url, out, capacity);
}

int sexos_web_view_paint_rect(sexos_web_view* view, uint8_t* pixels, int width, int height, int stride, int dx, int dy, int dw, int dh)
{
    RefPtr frame = mainFrame(view);
    RefPtr frameView = frame ? frame->view() : nullptr;
    if (!frameView || !pixels || width <= 0 || height <= 0)
        return 0;

    IntRect dirty = intersection(IntRect(dx, dy, dw, dh), IntRect(0, 0, width, height));
    if (dirty.isEmpty())
        return 1;

    view->page->isolatedUpdateRendering();
    frameView->updateLayoutAndStyleIfNeededRecursive();

    RefPtr<cairo_surface_t> surface = adoptRef(cairo_image_surface_create_for_data(pixels, CAIRO_FORMAT_RGB24, width, height, stride));
    if (cairo_surface_status(surface.get()) != CAIRO_STATUS_SUCCESS)
        return 0;
    {
        GraphicsContextCairo context(surface.get());
        context.save();
        context.clip(dirty);
        context.fillRect(dirty, Color::white);
        frameView->paint(context, dirty);
        if (view->popup)
            view->popup->paint(context);
        context.restore();
    }
    cairo_surface_flush(surface.get());
    return 1;
}

int sexos_web_view_paint(sexos_web_view* view, uint8_t* pixels, int width, int height, int stride)
{
    return sexos_web_view_paint_rect(view, pixels, width, height, stride, 0, 0, width, height);
}

// ---- input ----------------------------------------------------------------------------

static OptionSet<PlatformEvent::Modifier> modifiersOf(int modifiers)
{
    OptionSet<PlatformEvent::Modifier> set;
    if (modifiers & SEXOS_WEB_SHIFT)
        set.add(PlatformEvent::Modifier::ShiftKey);
    if (modifiers & SEXOS_WEB_CONTROL)
        set.add(PlatformEvent::Modifier::ControlKey);
    if (modifiers & SEXOS_WEB_ALT)
        set.add(PlatformEvent::Modifier::AltKey);
    if (modifiers & SEXOS_WEB_SUPER)
        set.add(PlatformEvent::Modifier::MetaKey);
    if (modifiers & SEXOS_WEB_CAPS_LOCK)
        set.add(PlatformEvent::Modifier::CapsLockKey);
    setCurrentModifiersSexOS(set);
    return set;
}

static MouseButton buttonOf(int button)
{
    switch (button) {
    case SEXOS_WEB_BUTTON_LEFT:
        return MouseButton::Left;
    case SEXOS_WEB_BUTTON_MIDDLE:
        return MouseButton::Middle;
    case SEXOS_WEB_BUTTON_RIGHT:
        return MouseButton::Right;
    default:
        return MouseButton::None;
    }
}

static PlatformMouseEvent mouseEvent(PlatformEvent::Type type, int x, int y, int button, int clicks, int modifiers)
{
    DoublePoint at(x, y);
    return PlatformMouseEvent(at, at, buttonOf(button), type, clicks, modifiersOf(modifiers), MonotonicTime::now(), ForceAtClick, SyntheticClickType::NoTap, MouseEventInputSource::UserDriven);
}

void sexos_web_view_mouse_move(sexos_web_view* view, int x, int y, int held, int modifiers)
{
    if (view && view->popup && view->popup->mouseMoved(IntPoint(x, y)))
        return;
    if (RefPtr frame = mainFrame(view))
        frame->eventHandler().mouseMoved(mouseEvent(PlatformEvent::Type::MouseMoved, x, y, held, 0, modifiers));
}

void sexos_web_view_mouse_button(sexos_web_view* view, int x, int y, int button, int down, int clicks, int modifiers)
{
    RefPtr frame = mainFrame(view);
    if (!frame)
        return;
    if (view->popup && view->popup->mouseButton(IntPoint(x, y), down))
        return;
    if (down)
        frame->eventHandler().handleMousePressEvent(mouseEvent(PlatformEvent::Type::MousePressed, x, y, button, std::max(clicks, 1), modifiers));
    else
        frame->eventHandler().handleMouseReleaseEvent(mouseEvent(PlatformEvent::Type::MouseReleased, x, y, button, std::max(clicks, 1), modifiers));
}

int sexos_web_view_wheel(sexos_web_view* view, int x, int y, float dx, float dy, int modifiers)
{
    RefPtr frame = mainFrame(view);
    if (!frame)
        return 0;
    if (view->popup && view->popup->wheel(IntPoint(x, y), dy))
        return 1;
    modifiersOf(modifiers);
    // One notch of a wheel is 40 pixels to pages that count notches.
    PlatformWheelEvent event(IntPoint(x, y), IntPoint(x, y), dx, dy, dx / 40, dy / 40, PlatformWheelEventGranularity::ScrollByPixelWheelEvent,
        modifiers & SEXOS_WEB_SHIFT, modifiers & SEXOS_WEB_CONTROL, modifiers & SEXOS_WEB_ALT, modifiers & SEXOS_WEB_SUPER);
    auto result = frame->eventHandler().handleWheelEvent(event, { WheelEventProcessingSteps::SynchronousScrolling, WheelEventProcessingSteps::BlockingDOMEventDispatch });
    return result.first.wasHandled();
}

int sexos_web_view_key(sexos_web_view* view, int down, int virtualKey, const char* key, const char* code, const char* text, int modifiers, int repeat)
{
    if (!view || !view->page)
        return 0;
    if (view->popup) {
        // An open list has the keys: presses move in it, releases are swallowed with them.
        if (down)
            view->popup->key(virtualKey);
        return 1;
    }
    // Keys go to the frame that holds the focus (an inner frame's text field, say).
    RefPtr frame = view->page->focusController().focusedOrMainFrame();
    if (!frame)
        return 0;
    auto typed = String::fromUTF8(text ? text : "");
    auto keyName = String::fromUTF8(key ? key : "");
    // Enter types a carriage return as far as key press events go.
    if (typed.isEmpty() && virtualKey == 13)
        typed = "\r"_s;
    PlatformKeyboardEvent event(down ? PlatformEvent::Type::KeyDown : PlatformEvent::Type::KeyUp, typed, typed, keyName, String::fromUTF8(code ? code : ""),
        keyName, virtualKey, repeat, false, false, modifiersOf(modifiers), MonotonicTime::now());
    return frame->eventHandler().keyEvent(event);
}

void sexos_web_view_set_focused(sexos_web_view* view, int focused)
{
    if (!view || !view->page)
        return;
    auto state = view->page->activityState();
    auto next = state;
    if (focused) {
        next.add(ActivityState::WindowIsActive);
        next.add(ActivityState::IsFocused);
    } else {
        next.remove(ActivityState::WindowIsActive);
        next.remove(ActivityState::IsFocused);
    }
    if (next != state)
        view->page->setActivityState(next);
    view->page->focusController().setActive(focused);
    view->page->focusController().setFocused(focused);
}

void sexos_web_view_set_visible(sexos_web_view* view, int visible)
{
    if (!view || !view->page)
        return;
    auto state = view->page->activityState();
    auto next = state;
    if (visible) {
        next.add(ActivityState::IsVisible);
        next.add(ActivityState::IsInWindow);
    } else {
        next.remove(ActivityState::IsVisible);
        next.remove(ActivityState::IsInWindow);
        next.remove(ActivityState::WindowIsActive);
        next.remove(ActivityState::IsFocused);
    }
    if (next != state)
        view->page->setActivityState(next);
}
