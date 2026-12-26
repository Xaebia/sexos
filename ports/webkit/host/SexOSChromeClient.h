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

#pragma once

#include <WebCore/ChromeClient.h>
#include <WebCore/FocusOptions.h>

struct sexos_web_view;

namespace SexOSWeb {
using namespace WebCore;

// The window around a page, as WebCore sees it: where to repaint, which cursor, what the
// page says to its user.
class ChromeClientSexOS final : public ChromeClient {
    WTF_MAKE_TZONE_ALLOCATED(ChromeClientSexOS);
public:
    explicit ChromeClientSexOS(sexos_web_view& view)
        : m_view(view)
    {
    }

private:
    sexos_web_view& m_view;


    void chromeDestroyed() final { }

    void setWindowRect(const FloatRect&) final { }
    FloatRect windowRect() const final;

    FloatRect pageRect() const final;

    void focus() final { }
    void unfocus() final { }

    bool canTakeFocus(FocusDirection) const final;
    void takeFocus(FocusDirection) final { }

    void focusedElementChanged(Element*, LocalFrame*, FocusOptions, BroadcastFocusedElement) final { }
    void focusedFrameChanged(Frame*) final { }

    RefPtr<Page> createWindow(LocalFrame&, const String&, const WindowFeatures&, const NavigationAction&) final;
    void show() final { }

    bool canRunModal() const final { return false; }
    void runModal() final { }

    bool isPopup() const final { return false; }

    void setResizable(bool) final { }

    void addMessageToConsole(JSC::MessageSource, JSC::MessageLevel, const String&, unsigned, unsigned, const String&) final;

    bool canRunBeforeUnloadConfirmPanel() final { return false; }
    bool runBeforeUnloadConfirmPanel(String&&, LocalFrame&) final { return true; }

    void closeWindow() final;

    void rootFrameAdded(const LocalFrame&) final { }
    void rootFrameRemoved(const LocalFrame&) final { }

    void runJavaScriptAlert(LocalFrame&, const String&) final;
    bool runJavaScriptConfirm(LocalFrame&, const String&) final;
    bool runJavaScriptPrompt(LocalFrame&, const String&, const String&, String&) final { return false; }

    RefPtr<PopupMenu> createPopupMenu(PopupMenuClient&) const final;
    RefPtr<SearchPopupMenu> createSearchPopupMenu(PopupMenuClient&) const final;

    KeyboardUIMode keyboardUIMode() final { return KeyboardAccessDefault; }

    bool hasAccessoryMousePointingDevice() const final { return false; }
    bool hoverSupportedByPrimaryPointingDevice() const final;
    bool hoverSupportedByAnyAvailablePointingDevice() const final;
    std::optional<PointerCharacteristics> pointerCharacteristicsOfPrimaryPointingDevice() const final;
    OptionSet<PointerCharacteristics> pointerCharacteristicsOfAllAvailablePointingDevices() const final;

    void invalidateRootView(const IntRect&) final;
    void invalidateContentsAndRootView(const IntRect&) final;
    void invalidateContentsForSlowScroll(const IntRect&) final;
    void scroll(const IntSize&, const IntRect&, const IntRect&) final;

    IntPoint screenToRootView(const IntPoint& p) const final { return p; }
    IntPoint rootViewToScreen(const IntPoint& p) const final { return p; }
    IntRect rootViewToScreen(const IntRect& r) const final { return r; }
    IntPoint accessibilityScreenToRootView(const IntPoint& p) const final { return p; };
    IntRect rootViewToAccessibilityScreen(const IntRect& r) const final { return r; };

    void didFinishLoadingImageForElement(HTMLImageElement&) final { }

    PlatformPageClient platformPageClient() const final { return 0; }
    void contentsSizeChanged(LocalFrame&, const IntSize&) const final { }
    void intrinsicContentsSizeChanged(const IntSize&) const final { }

    void mouseDidMoveOverElement(const HitTestResult&, OptionSet<PlatformEventModifier>, const String&, TextDirection) final;

    void print(LocalFrame&, const StringWithDirection&) final { }

    void exceededDatabaseQuota(LocalFrame&, const String&, DatabaseDetails) final { }

    RefPtr<ColorChooser> createColorChooser(ColorChooserClient&, const Color&) final;

    RefPtr<DataListSuggestionPicker> createDataListSuggestionPicker(DataListSuggestionsClient&) final;
    bool canShowDataListSuggestionLabels() const final { return false; }

    RefPtr<DateTimeChooser> createDateTimeChooser(DateTimeChooserClient&) final;

    void setTextIndicator(RefPtr<TextIndicator>&&) const final;
    void updateTextIndicator(RefPtr<TextIndicator>&&) const final;

    DisplayRefreshMonitorFactory* displayRefreshMonitorFactory() const final;

    void runOpenPanel(LocalFrame&, FileChooser&) final;
    void showShareSheet(ShareDataWithParsedURL&&, CompletionHandler<void(bool)>&&) final;
    void loadIconForFiles(const Vector<String>&, FileIconLoader&) final { }

    void elementDidFocus(Element&, const FocusOptions&) final { }
    void elementDidBlur(Element&) final { }

    void setCursor(const Cursor&) final;
    void setCursorHiddenUntilMouseMoves(bool) final { }

    void scrollContainingScrollViewsToRevealRect(const IntRect&) const final { }
    void scrollMainFrameToRevealRect(const IntRect&) const final { }

    void attachRootGraphicsLayer(LocalFrame&, GraphicsLayer*) final { }
    void attachViewOverlayGraphicsLayer(GraphicsLayer*) final { }
    void setNeedsOneShotDrawingSynchronization() final { }
    void triggerRenderingUpdate() final;








    void wheelEventHandlersChanged(bool) final { }
    

    void didAssociateFormControls(const Vector<Ref<Element>>&, LocalFrame&) final { }
    bool shouldNotifyOnFormChanges() final { return false; }

    RefPtr<Icon> createIconForFiles(const Vector<String>& /* filenames */) final;
};

}
