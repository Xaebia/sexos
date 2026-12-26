// SPDX-License-Identifier: GPL-3.0-only
// Typing and editing in a page. The table of which key does what follows the desktop's own
// keys (Ctrl for commands, as in KDE): the shape of the table is WebKit's, used by its
// ports that have no system key bindings to ask.

#include "config.h"
#include "SexOSEditorClient.h"

#include "SexOSWebViewPrivate.h"
#include <WebCore/Document.h>
#include <WebCore/Editor.h>
#include <WebCore/EventNames.h>
#include <WebCore/FocusController.h>
#include <WebCore/FrameDestructionObserverInlines.h>
#include <WebCore/KeyboardEvent.h>
#include <WebCore/LocalFrameInlines.h>
#include <WebCore/Node.h>
#include <WebCore/NodeDocument.h>
#include <WebCore/NodeInlines.h>
#include <WebCore/PlatformKeyboardEvent.h>
#include <WebCore/TextCheckerClient.h>
#include <WebCore/WindowsKeyboardCodes.h>
#include <wtf/TZoneMallocInlines.h>

namespace SexOSWeb {

WTF_MAKE_TZONE_ALLOCATED_IMPL(EditorClientSexOS);

namespace {

constexpr unsigned Ctrl = 1, Alt = 2, Shift = 4;

struct KeyCommand {
    unsigned key;
    unsigned modifiers;
    ASCIILiteral command;
};

constexpr KeyCommand keyDownCommands[] = {
    { VK_LEFT, 0, "MoveLeft"_s }, { VK_LEFT, Shift, "MoveLeftAndModifySelection"_s },
    { VK_LEFT, Ctrl, "MoveWordLeft"_s }, { VK_LEFT, Ctrl | Shift, "MoveWordLeftAndModifySelection"_s },
    { VK_RIGHT, 0, "MoveRight"_s }, { VK_RIGHT, Shift, "MoveRightAndModifySelection"_s },
    { VK_RIGHT, Ctrl, "MoveWordRight"_s }, { VK_RIGHT, Ctrl | Shift, "MoveWordRightAndModifySelection"_s },
    { VK_UP, 0, "MoveUp"_s }, { VK_UP, Shift, "MoveUpAndModifySelection"_s },
    { VK_DOWN, 0, "MoveDown"_s }, { VK_DOWN, Shift, "MoveDownAndModifySelection"_s },
    { VK_UP, Ctrl | Shift, "MoveParagraphBackwardAndModifySelection"_s },
    { VK_DOWN, Ctrl | Shift, "MoveParagraphForwardAndModifySelection"_s },
    { VK_PRIOR, 0, "MovePageUp"_s }, { VK_PRIOR, Shift, "MovePageUpAndModifySelection"_s },
    { VK_NEXT, 0, "MovePageDown"_s }, { VK_NEXT, Shift, "MovePageDownAndModifySelection"_s },
    { VK_HOME, 0, "MoveToBeginningOfLine"_s }, { VK_HOME, Shift, "MoveToBeginningOfLineAndModifySelection"_s },
    { VK_HOME, Ctrl, "MoveToBeginningOfDocument"_s }, { VK_HOME, Ctrl | Shift, "MoveToBeginningOfDocumentAndModifySelection"_s },
    { VK_END, 0, "MoveToEndOfLine"_s }, { VK_END, Shift, "MoveToEndOfLineAndModifySelection"_s },
    { VK_END, Ctrl, "MoveToEndOfDocument"_s }, { VK_END, Ctrl | Shift, "MoveToEndOfDocumentAndModifySelection"_s },
    { VK_BACK, 0, "DeleteBackward"_s }, { VK_BACK, Shift, "DeleteBackward"_s }, { VK_BACK, Ctrl, "DeleteWordBackward"_s },
    { VK_DELETE, 0, "DeleteForward"_s }, { VK_DELETE, Ctrl, "DeleteWordForward"_s },
    { 'B', Ctrl, "ToggleBold"_s }, { 'I', Ctrl, "ToggleItalic"_s }, { 'U', Ctrl, "ToggleUnderline"_s },
    { VK_TAB, 0, "InsertTab"_s }, { VK_TAB, Shift, "InsertBacktab"_s },
    { VK_RETURN, 0, "InsertNewline"_s }, { VK_RETURN, Ctrl, "InsertNewline"_s }, { VK_RETURN, Alt, "InsertNewline"_s },
    { VK_RETURN, Shift, "InsertLineBreak"_s },
    { VK_INSERT, Ctrl, "Copy"_s }, { VK_INSERT, Shift, "Paste"_s }, { VK_DELETE, Shift, "Cut"_s },
    { 'C', Ctrl, "Copy"_s }, { 'V', Ctrl, "Paste"_s }, { 'V', Ctrl | Shift, "PasteAndMatchStyle"_s }, { 'X', Ctrl, "Cut"_s },
    { 'A', Ctrl, "SelectAll"_s }, { 'Z', Ctrl, "Undo"_s }, { 'Z', Ctrl | Shift, "Redo"_s }, { 'Y', Ctrl, "Redo"_s },
};

constexpr KeyCommand keyPressCommands[] = {
    { '\t', 0, "InsertTab"_s }, { '\t', Shift, "InsertBacktab"_s },
    { '\r', 0, "InsertNewline"_s }, { '\r', Ctrl, "InsertNewline"_s }, { '\r', Alt, "InsertNewline"_s },
    { '\r', Shift, "InsertLineBreak"_s },
};

ASCIILiteral commandFor(const KeyboardEvent& event)
{
    unsigned modifiers = (event.shiftKey() ? Shift : 0) | (event.altKey() ? Alt : 0) | (event.ctrlKey() ? Ctrl : 0);
    if (event.type() == eventNames().keydownEvent) {
        for (auto& entry : keyDownCommands) {
            if (entry.key == static_cast<unsigned>(event.keyCode()) && entry.modifiers == modifiers)
                return entry.command;
        }
        return { };
    }
    for (auto& entry : keyPressCommands) {
        if (entry.key == static_cast<unsigned>(event.charCode()) && entry.modifiers == modifiers)
            return entry.command;
    }
    return { };
}

}

void EditorClientSexOS::handleKeyboardEvent(KeyboardEvent& event)
{
    RefPtr node = dynamicDowncast<Node>(event.target());
    if (!node)
        return;
    RefPtr frame = node->document().frame();
    auto* platformEvent = event.underlyingPlatformEvent();
    if (!frame || !platformEvent)
        return;

    auto name = commandFor(event);
    auto command = name.isNull() ? Editor::Command() : frame->editor().command(String { name });

    if (platformEvent->type() == PlatformEvent::Type::RawKeyDown) {
        // Commands that would type text wait for the key press that follows, so a page's
        // own keydown handler can still say no. The others act now.
        if (!command.isSupported() || command.isTextInsertion() || !command.isEnabled())
            return;
        if (command.execute(&event))
            event.setDefaultHandled();
        return;
    }

    if (!frame->editor().canEdit())
        return;
    if (command.isSupported()) {
        if (command.execute(&event))
            event.setDefaultHandled();
        return;
    }
    // Plain typing. Nothing below a space, and nothing while a command key is held.
    if (event.charCode() < ' ' || platformEvent->controlKey() || platformEvent->altKey() || platformEvent->metaKey())
        return;
    if (frame->editor().insertText(platformEvent->text(), &event))
        event.setDefaultHandled();
}

void EditorClientSexOS::registerUndoStep(UndoStep& step)
{
    // A fresh edit ends what could be done again; an edit made by redoing does not.
    if (!m_redoing && !m_undoing)
        m_redo.clear();
    if (m_undo.size() >= 1000)
        m_undo.removeAt(0);
    m_undo.append(step);
}

void EditorClientSexOS::registerRedoStep(UndoStep& step)
{
    m_redo.append(step);
}

void EditorClientSexOS::clearUndoRedoOperations()
{
    m_undo.clear();
    m_redo.clear();
}

void EditorClientSexOS::undo()
{
    if (m_undo.isEmpty())
        return;
    Ref step = m_undo.takeLast();
    m_undoing = true;
    step->unapply();
    m_undoing = false;
}

void EditorClientSexOS::redo()
{
    if (m_redo.isEmpty())
        return;
    Ref step = m_redo.takeLast();
    m_redoing = true;
    step->reapply();
    m_redoing = false;
}

void EditorClientSexOS::NoTextChecker::requestCheckingOfString(TextCheckingRequest&, const VisibleSelection&)
{
}

void EditorClientSexOS::NoTextChecker::requestExtendedCheckingOfString(TextCheckingRequest&, const VisibleSelection&)
{
}

}
