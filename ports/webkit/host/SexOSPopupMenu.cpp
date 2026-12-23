// SPDX-License-Identifier: GPL-3.0-only
// The list a <select> opens. It lives inside the view: painted after the page, given the
// pointer and the keys before the page while it is open, closed by a choice, by Escape or
// by a press anywhere else.

#include "config.h"
#include "SexOSPopupMenu.h"

#include "SexOSWebViewPrivate.h"
#include <WebCore/Color.h>
#include <WebCore/FontCascade.h>
#include <WebCore/FontCascadeInlines.h>
#include <WebCore/GraphicsContext.h>
#include <WebCore/LocalFrameView.h>
#include <WebCore/PopupMenuClient.h>
#include <WebCore/PopupMenuStyle.h>
#include <WebCore/TextRun.h>

using namespace WebCore;

namespace SexOSWeb {

constexpr int mostRows = 14;
constexpr int textInset = 10;

PopupMenuSexOS::~PopupMenuSexOS()
{
    if (m_view && m_view->popup == this)
        m_view->popup = nullptr;
}

int PopupMenuSexOS::rows() const
{
    return m_client ? m_client->listSize() : 0;
}

void PopupMenuSexOS::show(const IntRect& rect, LocalFrameView& frameView, int selectedIndex)
{
    if (!m_client || !m_view || !rows()) {
        if (m_client)
            m_client->popupDidHide();
        return;
    }
    if (m_view->popup && m_view->popup != this)
        m_view->popup->close(true);

    // The style is a value: its font lives only as long as this copy.
    PopupMenuStyle menuStyle = m_client->menuStyle();
    auto& font = menuStyle.font();
    m_rowHeight = std::max(22, static_cast<int>(font.metricsOfPrimaryFont().height() * 1.5f));
    float widest = rect.width();
    for (int i = 0; i < rows(); ++i)
        widest = std::max(widest, font.width(TextRun(m_client->itemText(i))) + 2 * textInset);

    IntRect anchor(frameView.contentsToRootView(rect.location()), rect.size());
    int shown = std::min(rows(), mostRows);
    int height = shown * m_rowHeight + 2;
    int width = std::min(static_cast<int>(widest) + 2, std::max(m_view->size.width(), 1));
    int x = std::clamp(anchor.x(), 0, std::max(m_view->size.width() - width, 0));
    // Under the control when it fits, over it when there is more room there.
    int below = m_view->size.height() - anchor.maxY();
    int y = anchor.maxY();
    if (height > below && anchor.y() > below) {
        height = std::min(height, std::max(anchor.y() / m_rowHeight, 1) * m_rowHeight + 2);
        y = anchor.y() - height;
    } else if (height > below)
        height = std::max(below / m_rowHeight, 1) * m_rowHeight + 2;
    m_box = IntRect(x, y, width, height);
    m_marked = selectedIndex;
    m_first = 0;
    reveal(selectedIndex);
    m_open = true;
    m_view->popup = this;
    m_view->invalidate(m_box);
}

void PopupMenuSexOS::close(bool tellClient)
{
    if (!m_open)
        return;
    m_open = false;
    if (m_view) {
        if (m_view->popup == this)
            m_view->popup = nullptr;
        m_view->invalidate(m_box);
    }
    if (tellClient && m_client)
        m_client->popupDidHide();
}

void PopupMenuSexOS::hide()
{
    close(true);
}

void PopupMenuSexOS::updateFromElement()
{
    if (m_open && m_view)
        m_view->invalidate(m_box);
}

void PopupMenuSexOS::choose(int index)
{
    Ref protectedThis { *this };
    auto* client = m_client;
    close(true);
    if (client && index >= 0 && index < client->listSize()) {
        client->setTextFromItem(index);
        client->valueChanged(index);
    }
}

int PopupMenuSexOS::rowAt(IntPoint point) const
{
    if (!m_box.contains(point))
        return -1;
    int row = m_first + (point.y() - m_box.y() - 1) / m_rowHeight;
    return row >= 0 && row < rows() ? row : -1;
}

// The next row a person can choose, going `by` (1 or -1) from `from`; `from` when none.
int PopupMenuSexOS::step(int from, int by) const
{
    for (int i = from + by; i >= 0 && i < rows(); i += by) {
        if (m_client->itemIsEnabled(i) && !m_client->itemIsSeparator(i) && !m_client->itemIsLabel(i))
            return i;
    }
    return from;
}

void PopupMenuSexOS::reveal(int index)
{
    int shown = std::max((m_box.height() - 2) / m_rowHeight, 1);
    if (index < 0)
        return;
    if (index < m_first)
        m_first = index;
    else if (index >= m_first + shown)
        m_first = index - shown + 1;
    m_first = std::clamp(m_first, 0, std::max(rows() - shown, 0));
}

void PopupMenuSexOS::paint(GraphicsContext& context)
{
    if (!m_open || !m_client)
        return;
    auto style = m_client->menuStyle();
    auto& font = style.font();
    Color background = style.backgroundColor().isVisible() ? style.backgroundColor() : Color::white;
    Color foreground = style.foregroundColor().isVisible() ? style.foregroundColor() : Color::black;
    context.save();
    context.fillRect(m_box, Color(SRGBA<uint8_t> { 120, 120, 130 }));
    IntRect inside(m_box.x() + 1, m_box.y() + 1, m_box.width() - 2, m_box.height() - 2);
    context.fillRect(inside, background);
    context.clip(inside);
    int shown = inside.height() / m_rowHeight;
    float ascent = font.metricsOfPrimaryFont().ascent();
    float lineHeight = font.metricsOfPrimaryFont().height();
    for (int row = m_first; row < rows() && row < m_first + shown; ++row) {
        IntRect line(inside.x(), inside.y() + (row - m_first) * m_rowHeight, inside.width(), m_rowHeight);
        if (m_client->itemIsSeparator(row)) {
            context.fillRect(IntRect(line.x() + 4, line.y() + m_rowHeight / 2, line.width() - 8, 1), Color(SRGBA<uint8_t> { 200, 200, 205 }));
            continue;
        }
        bool enabled = m_client->itemIsEnabled(row) && !m_client->itemIsLabel(row);
        bool marked = row == m_marked && enabled;
        if (marked)
            context.fillRect(line, Color(SRGBA<uint8_t> { 255, 79, 163 }));
        context.setFillColor(marked ? Color::white : (enabled ? foreground : Color(SRGBA<uint8_t> { 150, 150, 155 })));
        auto text = m_client->itemText(row);
        context.drawText(font, TextRun(text), FloatPoint(line.x() + textInset, line.y() + (m_rowHeight - lineHeight) / 2 + ascent));
    }
    context.restore();
}

bool PopupMenuSexOS::mouseMoved(IntPoint point)
{
    if (!m_open)
        return false;
    int row = rowAt(point);
    if (row >= 0 && row != m_marked && m_client && m_client->itemIsEnabled(row) && !m_client->itemIsSeparator(row) && !m_client->itemIsLabel(row)) {
        m_marked = row;
        m_view->invalidate(m_box);
    }
    // The page under an open list does not hear the pointer.
    return true;
}

bool PopupMenuSexOS::mouseButton(IntPoint point, bool down)
{
    if (!m_open)
        return false;
    if (!m_box.contains(point)) {
        // A press elsewhere closes the list and is not a click on the page.
        if (down)
            close(true);
        return true;
    }
    if (down)
        return true;
    int row = rowAt(point);
    if (row >= 0 && m_client && m_client->itemIsEnabled(row) && !m_client->itemIsSeparator(row) && !m_client->itemIsLabel(row))
        choose(row);
    return true;
}

bool PopupMenuSexOS::wheel(IntPoint, float deltaY)
{
    if (!m_open)
        return false;
    int shown = std::max((m_box.height() - 2) / m_rowHeight, 1);
    int by = deltaY > 0 ? -3 : 3;
    m_first = std::clamp(m_first + by, 0, std::max(rows() - shown, 0));
    m_view->invalidate(m_box);
    return true;
}

bool PopupMenuSexOS::key(int virtualKey)
{
    if (!m_open || !m_client)
        return false;
    switch (virtualKey) {
    case 0x26: // up
        m_marked = step(m_marked < 0 ? rows() : m_marked, -1);
        break;
    case 0x28: // down
        m_marked = step(m_marked, 1);
        break;
    case 0x24: // home
        m_marked = step(-1, 1);
        break;
    case 0x23: // end
        m_marked = step(rows(), -1);
        break;
    case 0x0D: // enter
    case 0x20: // space
        choose(m_marked);
        return true;
    case 0x1B: // escape
    case 0x09: // tab
        close(true);
        return true;
    default:
        // Every other key stays with the open list.
        return true;
    }
    reveal(m_marked);
    m_view->invalidate(m_box);
    return true;
}

}
