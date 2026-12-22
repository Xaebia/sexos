// SPDX-License-Identifier: GPL-3.0-only
// SexOS port of WebKit (ports/webkit): the clipboard as pages and editing see it. It holds
// plain text and, beside it, the same selection as HTML; the host keeps the real one.

#include "config.h"
#include "Pasteboard.h"

#include "PasteboardCustomData.h"
#include "SexOSPlatform.h"
#include <wtf/NeverDestroyed.h>
#include <wtf/text/CString.h>

namespace WebCore {

static const SexOSPlatformHost* s_host;

namespace SexOSDesktop {

const SexOSPlatformHost* host() { return s_host; }

// Used while no host is there: one clipboard for the engine itself.
static String& ownText() { static NeverDestroyed<String> text; return text; }
static String& ownMarkup() { static NeverDestroyed<String> markup; return markup; }

String clipboardRead(ASCIILiteral type)
{
    bool plain = type == "text/plain"_s;
    if (!s_host || !s_host->clipboard_read)
        return plain ? ownText() : ownMarkup();
    size_t length = s_host->clipboard_read(s_host->context, type.characters(), nullptr, 0);
    if (!length)
        return { };
    Vector<char> buffer;
    buffer.grow(length + 1);
    size_t got = s_host->clipboard_read(s_host->context, type.characters(), buffer.mutableSpan().data(), buffer.size());
    return String::fromUTF8(buffer.span().first(std::min(got, length)));
}

void clipboardWrite(ASCIILiteral type, const String& value)
{
    bool plain = type == "text/plain"_s;
    if (!s_host || !s_host->clipboard_write) {
        if (plain) {
            ownText() = value;
            ownMarkup() = String();
        } else
            ownMarkup() = value;
        return;
    }
    auto utf8 = value.utf8();
    s_host->clipboard_write(s_host->context, type.characters(), utf8.data(), utf8.length());
}

}

static ASCIILiteral kindOf(const String& type)
{
    if (type == "text/html"_s)
        return "text/html"_s;
    if (type == "text/plain"_s || type == "text"_s || type.startsWith("text/plain;"_s))
        return "text/plain"_s;
    return { };
}

std::unique_ptr<Pasteboard> Pasteboard::createForCopyAndPaste(std::unique_ptr<PasteboardContext>&& context)
{
    return makeUnique<Pasteboard>(WTF::move(context));
}

Pasteboard::Pasteboard(std::unique_ptr<PasteboardContext>&& context)
    : m_context(WTF::move(context))
{
}

bool Pasteboard::hasData()
{
    return !typesForLegacyUnsafeBindings().isEmpty();
}

Vector<String> Pasteboard::typesSafeForBindings(const String&)
{
    return typesForLegacyUnsafeBindings();
}

Vector<String> Pasteboard::typesForLegacyUnsafeBindings()
{
    Vector<String> types;
    if (!SexOSDesktop::clipboardRead("text/plain"_s).isEmpty())
        types.append("text/plain"_s);
    if (!SexOSDesktop::clipboardRead("text/html"_s).isEmpty())
        types.append("text/html"_s);
    return types;
}

String Pasteboard::readOrigin()
{
    return { };
}

String Pasteboard::readString(const String& type)
{
    auto kind = kindOf(type);
    return kind.isNull() ? String() : SexOSDesktop::clipboardRead(kind);
}

String Pasteboard::readStringInCustomData(const String&)
{
    return { };
}

void Pasteboard::writeString(const String& type, const String& text)
{
    auto kind = kindOf(type);
    if (!kind.isNull())
        SexOSDesktop::clipboardWrite(kind, text);
}

void Pasteboard::clear()
{
    SexOSDesktop::clipboardWrite("text/plain"_s, emptyString());
}

void Pasteboard::clear(const String& type)
{
    auto kind = kindOf(type);
    if (!kind.isNull())
        SexOSDesktop::clipboardWrite(kind, emptyString());
}

void Pasteboard::read(PasteboardPlainText& text, PlainTextURLReadingPolicy, std::optional<size_t>)
{
    text.text = SexOSDesktop::clipboardRead("text/plain"_s);
}

void Pasteboard::read(PasteboardWebContentReader&, WebContentReadingPolicy, std::optional<size_t>)
{
    // Pasting goes through Editor::pasteWithPasteboard (EditorSexOS.cpp), which reads the
    // two kinds itself.
}

void Pasteboard::read(PasteboardFileReader&, std::optional<size_t>)
{
}

void Pasteboard::write(const PasteboardURL& url)
{
    SexOSDesktop::clipboardWrite("text/plain"_s, url.url.string());
}

void Pasteboard::writeTrustworthyWebURLsPboardType(const PasteboardURL&)
{
}

void Pasteboard::write(const PasteboardImage&)
{
    // Pictures on the clipboard come with the host's picture clipboard (not there yet).
}

void Pasteboard::write(const PasteboardBuffer&)
{
}

void Pasteboard::write(const PasteboardWebContent&)
{
    // Editor::writeSelectionToPasteboard writes the text and the markup itself.
}

Pasteboard::FileContentState Pasteboard::fileContentState()
{
    return FileContentState::NoFileOrImageData;
}

bool Pasteboard::canSmartReplace()
{
    return false;
}

void Pasteboard::writeMarkup(const String& markup)
{
    SexOSDesktop::clipboardWrite("text/html"_s, markup);
}

void Pasteboard::writePlainText(const String& text, SmartReplaceOption)
{
    SexOSDesktop::clipboardWrite("text/plain"_s, text);
}

void Pasteboard::writeCustomData(const Vector<PasteboardCustomData>& data)
{
    // What a page's copy handler put there: the two kinds the clipboard holds are kept.
    for (auto& item : data) {
        item.forEachPlatformString([](auto& type, auto& value) {
            auto kind = kindOf(type);
            if (!kind.isNull())
                SexOSDesktop::clipboardWrite(kind, value);
        });
    }
}

void Pasteboard::write(const Color&)
{
}

}

void sexos_platform_set_host(const SexOSPlatformHost* host)
{
    WebCore::s_host = host;
}
