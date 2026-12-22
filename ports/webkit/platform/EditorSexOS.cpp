// SPDX-License-Identifier: GPL-3.0-only
// SexOS port of WebKit (ports/webkit): copy and paste between a page and the clipboard.

#include "config.h"
#include "Editor.h"

#include "DocumentFragment.h"
#include "FrameDestructionObserverInlines.h"
#include "FrameSelection.h"
#include "LocalFrameInlines.h"
#include "Pasteboard.h"
#include "Settings.h"
#include "SimpleRange.h"
#include "markup.h"

namespace WebCore {

static RefPtr<DocumentFragment> fragmentFromClipboard(Pasteboard& pasteboard, LocalFrame& frame, const SimpleRange& range, bool allowPlainText, bool& chosePlainText)
{
    chosePlainText = false;
    auto types = pasteboard.typesForLegacyUnsafeBindings();
    if (types.contains("text/html"_s) && frame.document())
        return createFragmentFromMarkup(*frame.document(), pasteboard.readString("text/html"_s), emptyString(), { });
    if (allowPlainText && types.contains("text/plain"_s)) {
        chosePlainText = true;
        return createFragmentFromText(range, pasteboard.readString("text/plain"_s));
    }
    return nullptr;
}

void Editor::writeSelectionToPasteboard(Pasteboard& pasteboard)
{
    // Plain text first: it starts a new clipboard content, the markup then joins it.
    pasteboard.writePlainText(selectedTextForDataTransfer(), Pasteboard::SmartReplaceOption::CannotSmartReplace);
    pasteboard.writeMarkup(serializePreservingVisualAppearance(document().selection().selection(), ResolveURLs::YesExcludingURLsForPrivacy, SerializeComposedTree::Yes, IgnoreUserSelectNone::Yes));
}

void Editor::writeImageToPasteboard(Pasteboard& pasteboard, Element&, const URL& url, const String&)
{
    // The picture's address, until the host's clipboard takes pictures.
    if (!url.isEmpty())
        pasteboard.writePlainText(url.string(), Pasteboard::SmartReplaceOption::CannotSmartReplace);
}

void Editor::pasteWithPasteboard(Pasteboard* pasteboard, OptionSet<PasteOption> options)
{
    auto range = selectedRange();
    if (!range || !document().frame())
        return;

    bool chosePlainText;
    auto fragment = fragmentFromClipboard(*pasteboard, *document().frame(), *range, options.contains(PasteOption::AllowPlainText), chosePlainText);
    if (fragment && options.contains(PasteOption::AsQuotation))
        quoteFragmentForPasting(*fragment);
    if (fragment && shouldInsertFragment(*fragment, *range, EditorInsertAction::Pasted))
        pasteAsFragment(fragment.releaseNonNull(), canSmartReplaceWithPasteboard(*pasteboard), chosePlainText, options.contains(PasteOption::IgnoreMailBlockquote) ? MailBlockquoteHandling::IgnoreBlockquote : MailBlockquoteHandling::RespectBlockquote);
}

void Editor::platformCopyFont()
{
}

void Editor::platformPasteFont()
{
}

}
