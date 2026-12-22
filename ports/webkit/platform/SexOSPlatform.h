// SPDX-License-Identifier: GPL-3.0-only
// SexOS port of WebKit (ports/webkit). What WebCore asks of the desktop around it, kept by
// Kaleidoscope's Rust host: the clipboard and the screen. All on the engine's thread.

#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

struct SexOSPlatformHost {
    void* context;
    // The clipboard's content of one kind ("text/plain" or "text/html") as UTF-8 into
    // `out`. Returns its full length, 0 when the clipboard holds nothing of that kind.
    size_t (*clipboard_read)(void* context, const char* type, char* out, size_t capacity);
    // Replace the clipboard's content of one kind. A write of "text/plain" starts a new
    // clipboard content: what was there of other kinds is gone.
    void (*clipboard_write)(void* context, const char* type, const char* text, size_t length);
    // The screen the window is on, in CSS pixels, and the part free for windows.
    int screen_width, screen_height;
    int available_x, available_y, available_width, available_height;
    // The Public Suffix List is the host's (it needs it for cookies anyway): how many
    // bytes at the end of `domain` (lower case, no leading dot) are a registry's, such
    // as 5 for "example.co.uk" and 9 for "name.github.io"; 0 when the list has no rule
    // for it. May be null: the engine then goes by a rule of thumb.
    size_t (*public_suffix)(void* context, const char* domain);
};

// The table must outlive the engine. Without one, copy and paste work inside the engine
// only, and the screen is reported as 1920 x 1080.
void sexos_platform_set_host(const struct SexOSPlatformHost*);

#ifdef __cplusplus
}

#include <wtf/text/WTFString.h>

namespace WebCore {
namespace SexOSDesktop {
String clipboardRead(ASCIILiteral type);
void clipboardWrite(ASCIILiteral type, const String&);
const SexOSPlatformHost* host();
}
}
#endif
