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
#include "SexOSChromeClient.h"

#include "SexOSWebViewPrivate.h"
#include <JavaScriptCore/ConsoleTypes.h>
#include <WebCore/ColorChooser.h>
#include <WebCore/Cursor.h>
#include <WebCore/DataListSuggestionPicker.h>
#include <WebCore/DateTimeChooser.h>
#include <WebCore/DisplayRefreshMonitorFactory.h>
#include <WebCore/FileChooser.h>
#include <WebCore/HitTestResult.h>
#include <WebCore/Icon.h>
#include <WebCore/LocalFrameInlines.h>
#include <WebCore/NavigationAction.h>
#include <WebCore/Page.h>
#include <WebCore/PopupMenu.h>
#include <WebCore/SearchPopupMenu.h>
#include <WebCore/ShareData.h>
#include <WebCore/TextIndicator.h>
#include <WebCore/WindowFeatures.h>
#include <wtf/TZoneMallocInlines.h>
#include <wtf/text/CString.h>

namespace SexOSWeb {

WTF_MAKE_TZONE_ALLOCATED_IMPL(ChromeClientSexOS);

namespace {

// KNOWN GAP: <select> lists do not open yet. The host has to draw them (a list at a place
// on screen, an answer back); until then the control keeps its value and the keyboard
// still changes it.
class NoPopupMenu final : public PopupMenu {
    void show(const IntRect&, LocalFrameView&, int) final { }
    void hide() final { }
    void updateFromElement() final { }
    void disconnectClient() final { }
};

class NoSearchPopupMenu final : public SearchPopupMenu {
    PopupMenu* popupMenu() final { return m_popup.ptr(); }
    void saveRecentSearches(const AtomString&, const Vector<RecentSearch>&) final { }
    void loadRecentSearches(const AtomString&, Vector<RecentSearch>&) final { }
    bool enabled() final { return false; }

    Ref<NoPopupMenu> m_popup { adoptRef(*new NoPopupMenu) };
};

}

FloatRect ChromeClientSexOS::windowRect() const
{
    return FloatRect(0, 0, m_view.size.width(), m_view.size.height());
}

FloatRect ChromeClientSexOS::pageRect() const
{
    return FloatRect(0, 0, m_view.size.width(), m_view.size.height());
}

bool ChromeClientSexOS::canTakeFocus(FocusDirection) const
{
    // Tab past the last control stays in the page (wraps): the host's bar has its own key.
    return false;
}

RefPtr<Page> ChromeClientSexOS::createWindow(LocalFrame&, const String&, const WindowFeatures&, const NavigationAction& action)
{
    // window.open(): the host opens a tab for the address; the script gets no window back.
    if (m_view.host.open)
        m_view.host.open(m_view.host.context, action.url().string().utf8().data());
    return nullptr;
}

void ChromeClientSexOS::addMessageToConsole(JSC::MessageSource, JSC::MessageLevel level, const String& message, unsigned line, unsigned, const String& source)
{
    if (m_view.host.console)
        m_view.host.console(m_view.host.context, static_cast<int>(level), message.utf8().data(), source.utf8().data(), static_cast<int>(line));
}

void ChromeClientSexOS::closeWindow()
{
    if (m_view.host.close)
        m_view.host.close(m_view.host.context);
}

void ChromeClientSexOS::runJavaScriptAlert(LocalFrame&, const String& message)
{
    if (m_view.host.alert)
        m_view.host.alert(m_view.host.context, message.utf8().data());
}

bool ChromeClientSexOS::runJavaScriptConfirm(LocalFrame&, const String& message)
{
    return m_view.host.confirm && m_view.host.confirm(m_view.host.context, message.utf8().data());
}

RefPtr<PopupMenu> ChromeClientSexOS::createPopupMenu(PopupMenuClient&) const
{
    return adoptRef(*new NoPopupMenu);
}

RefPtr<SearchPopupMenu> ChromeClientSexOS::createSearchPopupMenu(PopupMenuClient&) const
{
    return adoptRef(*new NoSearchPopupMenu);
}

bool ChromeClientSexOS::hoverSupportedByPrimaryPointingDevice() const
{
    return true;
}

bool ChromeClientSexOS::hoverSupportedByAnyAvailablePointingDevice() const
{
    return true;
}

std::optional<PointerCharacteristics> ChromeClientSexOS::pointerCharacteristicsOfPrimaryPointingDevice() const
{
    return PointerCharacteristics::Fine;
}

OptionSet<PointerCharacteristics> ChromeClientSexOS::pointerCharacteristicsOfAllAvailablePointingDevices() const
{
    return PointerCharacteristics::Fine;
}

void ChromeClientSexOS::invalidateRootView(const IntRect& rect)
{
    m_view.invalidate(rect);
}

void ChromeClientSexOS::invalidateContentsAndRootView(const IntRect& rect)
{
    m_view.invalidate(rect);
}

void ChromeClientSexOS::invalidateContentsForSlowScroll(const IntRect& rect)
{
    m_view.invalidate(rect);
}

void ChromeClientSexOS::scroll(const IntSize&, const IntRect& scrolled, const IntRect&)
{
    // No pixels are moved: the scrolled part is painted again.
    m_view.invalidate(scrolled);
}

void ChromeClientSexOS::mouseDidMoveOverElement(const HitTestResult& result, OptionSet<PlatformEventModifier>, const String&, TextDirection)
{
    auto link = result.absoluteLinkURL().string();
    if (link == m_view.hoveredLink)
        return;
    m_view.hoveredLink = link;
    if (m_view.host.hover)
        m_view.host.hover(m_view.host.context, link.utf8().data());
}

DisplayRefreshMonitorFactory* ChromeClientSexOS::displayRefreshMonitorFactory() const
{
    // None: WebCore paces animation frames with its own timer (60 a second).
    return nullptr;
}

void ChromeClientSexOS::setCursor(const Cursor& cursor)
{
    int kind = static_cast<int>(cursor.type());
    if (kind == m_view.cursor)
        return;
    m_view.cursor = kind;
    if (m_view.host.cursor)
        m_view.host.cursor(m_view.host.context, kind);
}

void ChromeClientSexOS::triggerRenderingUpdate()
{
    // The step of the page's frame: animation callbacks, observers, style and layout. What
    // it changed on screen arrives through the invalidate calls above.
    if (RefPtr page = m_view.page) {
        page->updateRendering();
        page->finalizeRenderingUpdate({ });
    }
}

RefPtr<ColorChooser> ChromeClientSexOS::createColorChooser(ColorChooserClient&, const Color&)
{
    return nullptr;
}

RefPtr<DataListSuggestionPicker> ChromeClientSexOS::createDataListSuggestionPicker(DataListSuggestionsClient&)
{
    return nullptr;
}

RefPtr<DateTimeChooser> ChromeClientSexOS::createDateTimeChooser(DateTimeChooserClient&)
{
    return nullptr;
}

void ChromeClientSexOS::setTextIndicator(RefPtr<TextIndicator>&&) const
{
}

void ChromeClientSexOS::updateTextIndicator(RefPtr<TextIndicator>&&) const
{
}

void ChromeClientSexOS::runOpenPanel(LocalFrame&, FileChooser&)
{
}

void ChromeClientSexOS::showShareSheet(ShareDataWithParsedURL&&, CompletionHandler<void(bool)>&&)
{
}

RefPtr<Icon> ChromeClientSexOS::createIconForFiles(const Vector<String>& /* filenames */)
{
    return nullptr;
}

}
