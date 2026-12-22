// SPDX-License-Identifier: GPL-3.0-only
// The list a <select> opens, for the SexOS port: drawn by the view itself over the page,
// since the engine has one surface and no windows of its own.

#pragma once

#include <WebCore/IntRect.h>
#include <WebCore/PopupMenu.h>
#include <wtf/Ref.h>

struct sexos_web_view;

namespace WebCore {
class GraphicsContext;
class PopupMenuClient;
}

namespace SexOSWeb {

class PopupMenuSexOS final : public WebCore::PopupMenu {
public:
    static Ref<PopupMenuSexOS> create(sexos_web_view& view, WebCore::PopupMenuClient& client) { return adoptRef(*new PopupMenuSexOS(view, client)); }
    ~PopupMenuSexOS();

    // What the view asks while this list is the one open on it.
    void paint(WebCore::GraphicsContext&);
    // True when the list took the event (the page must not see it).
    bool mouseMoved(WebCore::IntPoint);
    bool mouseButton(WebCore::IntPoint, bool down);
    bool wheel(WebCore::IntPoint, float deltaY);
    bool key(int virtualKey);

private:
    PopupMenuSexOS(sexos_web_view& view, WebCore::PopupMenuClient& client)
        : m_view(&view)
        , m_client(&client)
    {
    }

    void show(const WebCore::IntRect&, WebCore::LocalFrameView&, int selectedIndex) final;
    void hide() final;
    void updateFromElement() final;
    void disconnectClient() final { m_client = nullptr; close(false); }

    void close(bool tellClient);
    void choose(int index);
    int rowAt(WebCore::IntPoint) const;
    int step(int from, int by) const;
    void reveal(int index);
    int rows() const;

    sexos_web_view* m_view;
    WebCore::PopupMenuClient* m_client;
    WebCore::IntRect m_box; // in the view's pixels
    int m_rowHeight { 24 };
    int m_first { 0 }; // the row at the top of the box
    int m_marked { -1 };
    bool m_open { false };
};

}
