// SPDX-License-Identifier: GPL-3.0-only
// SexOS port of WebKit (ports/webkit): the screen, the modifier keys, the system font and
// file kinds, as WebCore asks its platform for them.

#include "config.h"

#include "DestinationColorSpace.h"
#include "FloatRect.h"
#include "MIMETypeRegistry.h"
#include "PlatformKeyboardEvent.h"
#include "PlatformScreen.h"
#include "SexOSPlatform.h"
#include "SystemFontDatabase.h"
#include "WebKitFontFamilyNames.h"

namespace WebCore {

int screenDepth(Widget*) { return 24; }
int screenDepthPerComponent(Widget*) { return 8; }
bool screenIsMonochrome(Widget*) { return false; }
bool screenHasInvertedColors() { return false; }
bool screenSupportsExtendedColor(Widget*) { return false; }
DestinationColorSpace screenColorSpace(Widget*) { return DestinationColorSpace::SRGB(); }

FloatRect screenRect(Widget*)
{
    auto* host = SexOSDesktop::host();
    if (host && host->screen_width > 0 && host->screen_height > 0)
        return { 0, 0, static_cast<float>(host->screen_width), static_cast<float>(host->screen_height) };
    return { 0, 0, 1920, 1080 };
}

FloatRect screenAvailableRect(Widget* widget)
{
    auto* host = SexOSDesktop::host();
    if (host && host->available_width > 0 && host->available_height > 0)
        return { static_cast<float>(host->available_x), static_cast<float>(host->available_y), static_cast<float>(host->available_width), static_cast<float>(host->available_height) };
    return screenRect(widget);
}

// The host hands every key and pointer event over with its modifiers; this is asked only
// when WebCore makes an event of its own between two of them, so the last state serves.
static OptionSet<PlatformEvent::Modifier> s_modifiers;

void setCurrentModifiersSexOS(OptionSet<PlatformEvent::Modifier> modifiers)
{
    s_modifiers = modifiers;
}

OptionSet<PlatformEvent::Modifier> PlatformKeyboardEvent::currentStateOfModifierKeys()
{
    return s_modifiers;
}

// The host sends one "key down" with the key and the text it types; WebCore splits it into
// the keydown and the keypress pages expect.
void PlatformKeyboardEvent::disambiguateKeyDownEvent(Type type, bool backwardCompatibilityMode)
{
    m_type = type;
    if (backwardCompatibilityMode)
        return;
    if (type == Type::RawKeyDown) {
        m_text = String();
        m_unmodifiedText = String();
    } else {
        m_keyIdentifier = String();
        m_windowsVirtualKeyCode = 0;
    }
}

// CSS `font: caption` and its kin: the desktop's interface font is the page's standard one.
auto SystemFontDatabase::platformSystemFontShorthandInfo(FontShorthand shorthand) -> SystemFontShorthandInfo
{
    float size = 16;
    switch (shorthand) {
    case FontShorthand::SmallCaption:
    case FontShorthand::WebkitMiniControl:
        size = 11;
        break;
    case FontShorthand::WebkitSmallControl:
        size = 13;
        break;
    case FontShorthand::StatusBar:
    case FontShorthand::Menu:
    case FontShorthand::MessageBox:
    case FontShorthand::Caption:
    case FontShorthand::Icon:
    case FontShorthand::WebkitControl:
        size = 14;
        break;
    default:
        break;
    }
    return { WebKitFontFamilyNames::standardFamily, size, normalWeightValue() };
}

void SystemFontDatabase::platformInvalidate()
{
}

struct KindOfFile {
    ASCIILiteral extension;
    ASCIILiteral type;
};

static const KindOfFile kinds[] = {
    { "html"_s, "text/html"_s }, { "htm"_s, "text/html"_s }, { "xhtml"_s, "application/xhtml+xml"_s },
    { "css"_s, "text/css"_s }, { "js"_s, "text/javascript"_s }, { "mjs"_s, "text/javascript"_s },
    { "json"_s, "application/json"_s }, { "xml"_s, "text/xml"_s }, { "txt"_s, "text/plain"_s }, { "text"_s, "text/plain"_s },
    { "md"_s, "text/markdown"_s }, { "csv"_s, "text/csv"_s }, { "svg"_s, "image/svg+xml"_s },
    { "png"_s, "image/png"_s }, { "jpg"_s, "image/jpeg"_s }, { "jpeg"_s, "image/jpeg"_s }, { "gif"_s, "image/gif"_s },
    { "webp"_s, "image/webp"_s }, { "bmp"_s, "image/bmp"_s }, { "ico"_s, "image/x-icon"_s }, { "avif"_s, "image/avif"_s },
    { "woff"_s, "font/woff"_s }, { "woff2"_s, "font/woff2"_s }, { "ttf"_s, "font/ttf"_s }, { "otf"_s, "font/otf"_s },
    { "pdf"_s, "application/pdf"_s }, { "zip"_s, "application/zip"_s }, { "wasm"_s, "application/wasm"_s },
    { "mp3"_s, "audio/mpeg"_s }, { "ogg"_s, "audio/ogg"_s }, { "wav"_s, "audio/wav"_s }, { "flac"_s, "audio/flac"_s },
    { "mp4"_s, "video/mp4"_s }, { "webm"_s, "video/webm"_s }, { "mkv"_s, "video/x-matroska"_s },
};

String MIMETypeRegistry::mimeTypeForExtension(StringView extension)
{
    for (auto& kind : kinds) {
        if (equalIgnoringASCIICase(extension, kind.extension))
            return kind.type;
    }
    return emptyString();
}

bool MIMETypeRegistry::isApplicationPluginMIMEType(const String&)
{
    return false;
}

}
