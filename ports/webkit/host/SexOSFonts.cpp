// SPDX-License-Identifier: GPL-3.0-only
// Fonts for the engine with no font files: SexOS keeps its typefaces inside programs
// (crates/sex-font), so the host hands their bytes over and fontconfig is told about each
// face from memory. Pages then find them by family name, weight and slant, and by the
// usual generic names (the aliases below), exactly as they find installed fonts elsewhere.
#include <fontconfig/fontconfig.h>
#include <fontconfig/fcfreetype.h>
#include <ft2build.h>
#include FT_FREETYPE_H
#include <stdio.h>
#include <string.h>

#include "sexos_web.h"

extern "C" void sexos_web_prepare_fonts(void);

namespace {

// What a page means by a generic family. First family the host gave wins; fontconfig falls
// back to the closest face it has when none of these is there.
const char aliases[] =
    "<?xml version=\"1.0\"?><!DOCTYPE fontconfig SYSTEM \"fonts.dtd\"><fontconfig>"
    "<alias><family>sans-serif</family><prefer><family>Geist</family><family>Noto Sans</family></prefer></alias>"
    "<alias><family>serif</family><prefer><family>Noto Serif</family><family>Geist</family></prefer></alias>"
    "<alias><family>monospace</family><prefer><family>Geist Mono</family><family>JetBrains Mono</family><family>Noto Sans Mono</family></prefer></alias>"
    "<alias><family>system-ui</family><prefer><family>Geist</family></prefer></alias>"
    "<alias><family>cursive</family><prefer><family>Geist</family></prefer></alias>"
    "<alias><family>fantasy</family><prefer><family>Geist</family></prefer></alias>"
    "</fontconfig>";

FcConfig* configuration()
{
    static FcConfig* config;
    if (config)
        return config;
    // Our own configuration, made current before WebCore asks for one: nothing is read
    // from disk and nothing is scanned.
    config = FcConfigCreate();
    FcConfigParseAndLoadFromMemory(config, reinterpret_cast<const FcChar8*>(aliases), FcTrue);
    FcConfigSetCurrent(config);
    return config;
}

FT_Library library()
{
    static FT_Library lib;
    if (!lib)
        FT_Init_FreeType(&lib);
    return lib;
}

}

void sexos_web_prepare_fonts(void)
{
    configuration();
}

int sexos_web_add_font(const uint8_t* bytes, size_t length)
{
    FcConfig* config = configuration();
    FT_Library lib = library();
    if (!config || !lib || !bytes || !length)
        return 0;

    // The application font set appears with the first FcConfigAppFontAdd* call, whether or
    // not that call finds a file; fontconfig has no other public way to make it.
    FcFontSet* set = FcConfigGetFonts(config, FcSetApplication);
    if (!set) {
        FcConfigAppFontAddFile(config, reinterpret_cast<const FcChar8*>("/sexos-web-no-such-font"));
        set = FcConfigGetFonts(config, FcSetApplication);
        if (!set)
            return 0;
    }

    static unsigned serial;
    int added = 0;
    for (FT_Long index = 0, faces = 1; index < faces; ++index) {
        FT_Face face;
        if (FT_New_Memory_Face(lib, bytes, static_cast<FT_Long>(length), index, &face))
            break;
        faces = face->num_faces;
        // The name stands where a file path would: it only has to differ per face.
        char name[48];
        snprintf(name, sizeof name, "sexos-memory-font-%u-%ld", serial, static_cast<long>(index));
        FcPattern* pattern = FcFreeTypeQueryFace(face, reinterpret_cast<const FcChar8*>(name), static_cast<unsigned>(index), nullptr);
        if (!pattern) {
            FT_Done_Face(face);
            continue;
        }
        // With the face itself in the pattern, cairo draws from memory and never opens the name.
        FcPatternDel(pattern, FC_FT_FACE);
        FcPatternAddFTFace(pattern, FC_FT_FACE, face);
        if (FcFontSetAdd(set, pattern))
            ++added;
        else {
            FcPatternDestroy(pattern);
            FT_Done_Face(face);
        }
    }
    ++serial;
    return added;
}
