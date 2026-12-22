// SPDX-License-Identifier: GPL-3.0-only
// sexos_web.h over WebCore: one Page per view, painted by cairo into the host's pixels.
// The page's clients are still WebCore's empty ones: enough to parse, run script, lay out
// and paint a document the host hands in. Navigation, windows and input come next.

#include "config.h"
#include "sexos_web.h"

#include "SexOSStrategies.h"
#include <JavaScriptCore/InitializeThreading.h>
#include <WebCore/CommonVM.h>
#include <WebCore/Document.h>
#include <WebCore/DocumentLoader.h>
#include <WebCore/DocumentView.h>
#include <WebCore/DocumentWriter.h>
#include <WebCore/EmptyClients.h>
#include <WebCore/FrameLoader.h>
#include <WebCore/GraphicsContextCairo.h>
#include <WebCore/LocalFrameInlines.h>
#include <WebCore/LocalFrameView.h>
#include <WebCore/Page.h>
#include <WebCore/PageConfiguration.h>
#include <WebCore/ProcessWarming.h>
#include <WebCore/RefPtrCairo.h>
#include <WebCore/Settings.h>
#include <WebCore/SharedBuffer.h>
#include <WebCore/WebCoreJITOperations.h>
#include <cairo.h>
#include <pal/SessionID.h>
#include <wtf/MainThread.h>
#include <wtf/RunLoop.h>
#include <wtf/text/CString.h>

using namespace WebCore;

struct sexos_web_view {
    WTF_DEPRECATED_MAKE_STRUCT_FAST_ALLOCATED(sexos_web_view);
    RefPtr<Page> page;
    IntSize size;
};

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
    WTF::initializeMainThread();
    RunLoop::initializeMain();
    WebCore::populateJITOperations();
    SexOSWeb::installStrategies();
}

void sexos_web_pump(void)
{
    RunLoop::cycle();
}

sexos_web_view* sexos_web_view_create(int width, int height)
{
    auto* view = new sexos_web_view;
    view->size = IntSize(width, height);

    auto configuration = pageConfigurationWithEmptyClients(std::nullopt, PAL::SessionID::defaultSessionID());
    view->page = Page::create(WTF::move(configuration));
    auto& settings = view->page->settings();
    settings.setScriptEnabled(true);
    settings.setAcceleratedCompositingEnabled(false);

    RefPtr frame = view->page->localMainFrame();
    frame->setView(LocalFrameView::create(*frame, view->size));
    frame->init();
    return view;
}

void sexos_web_view_destroy(sexos_web_view* view)
{
    delete view;
}

void sexos_web_view_resize(sexos_web_view* view, int width, int height)
{
    view->size = IntSize(width, height);
    if (RefPtr frame = mainFrame(view); frame && frame->view())
        frame->view()->resize(view->size);
}

void sexos_web_view_load_html(sexos_web_view* view, const char* html, size_t length, const char* baseURL)
{
    RefPtr frame = mainFrame(view);
    if (!frame)
        return;
    RefPtr loader = frame->loader().activeDocumentLoader();
    if (!loader)
        return;
    auto& writer = loader->writer();
    writer.setMIMEType("text/html"_s);
    writer.begin(baseURL ? URL { String::fromUTF8(baseURL) } : URL());
    writer.addData(SharedBuffer::create(std::span { reinterpret_cast<const uint8_t*>(html), length }));
    writer.end();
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

int sexos_web_view_paint(sexos_web_view* view, uint8_t* pixels, int width, int height, int stride)
{
    RefPtr frame = mainFrame(view);
    RefPtr frameView = frame ? frame->view() : nullptr;
    if (!frameView || width <= 0 || height <= 0)
        return 0;

    frameView->updateLayoutAndStyleIfNeededRecursive();

    RefPtr<cairo_surface_t> surface = adoptRef(cairo_image_surface_create_for_data(pixels, CAIRO_FORMAT_RGB24, width, height, stride));
    if (cairo_surface_status(surface.get()) != CAIRO_STATUS_SUCCESS)
        return 0;
    {
        GraphicsContextCairo context(surface.get());
        IntRect visible(0, 0, width, height);
        context.fillRect(visible, Color::white);
        frameView->paint(context, visible);
    }
    cairo_surface_flush(surface.get());
    return 1;
}
