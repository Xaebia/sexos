#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Adds the SexOS port to a WebKit checkout that ports/jsc/sexos.py has already edited:
the port's CMake files (ports/webkit/cmake), its platform sources (ports/webkit/platform,
copied to Source/WebCore/platform/sexos) and the few edits to WebKit's own files. Run
again safely.

  sexos_port.py WEBKIT_DIR
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "jsc"))
from sexos import edit, edit_all  # noqa: E402

CMAKE = {
    "OptionsSexOS.cmake": "Source/cmake/OptionsSexOS.cmake",
    "WTF.PlatformSexOS.cmake": "Source/WTF/wtf/PlatformSexOS.cmake",
    "JavaScriptCore.PlatformSexOS.cmake": "Source/JavaScriptCore/PlatformSexOS.cmake",
    "PAL.PlatformSexOS.cmake": "Source/WebCore/PAL/pal/PlatformSexOS.cmake",
    "WebCore.PlatformSexOS.cmake": "Source/WebCore/PlatformSexOS.cmake",
}


def put(src, dst):
    if dst.exists() and dst.read_bytes() == src.read_bytes():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    print(f"[webkit.sexos] wrote {dst}")


def main():
    wk = Path(sys.argv[1])
    for name, where in CMAKE.items():
        put(HERE / "cmake" / name, wk / where)
    platform = HERE / "platform"
    if platform.is_dir():
        for src in sorted(platform.rglob("*")):
            if src.is_file():
                put(src, wk / "Source/WebCore/platform/sexos" / src.relative_to(platform))
    # The port is one CMake knows by name, and PLATFORM(SEXOS) in the sources.
    edit(wk / "Source/cmake/WebKitCommon.cmake", "        PlayStation\n        WPE\n",
         "        PlayStation\n        SexOS\n        WPE\n", "        SexOS\n")
    edit(wk / "Source/WTF/wtf/PlatformLegacy.h", "#elif defined(BUILDING_WPE__)\n",
         "#elif defined(BUILDING_SEXOS__)\n#define WTF_PLATFORM_SEXOS 1\n#elif defined(BUILDING_WPE__)\n",
         "WTF_PLATFORM_SEXOS 1")
    edit(wk / "Source/bmalloc/bmalloc/BPlatform.h", "#elif defined(BUILDING_WPE__)\n",
         "#elif defined(BUILDING_SEXOS__)\n#define BPLATFORM_SEXOS 1\n#elif defined(BUILDING_WPE__)\n",
         "BPLATFORM_SEXOS 1")
    # No OpenGL: the page is painted by cairo into memory the host lends.
    edit(wk / "Source/WebCore/CMakeLists.txt",
         "    list(APPEND WebCore_LIBRARIES Epoxy::Epoxy)\nelse ()\n",
         "    list(APPEND WebCore_LIBRARIES Epoxy::Epoxy)\nelseif (NOT PORT STREQUAL \"SexOS\")\n",
         'elseif (NOT PORT STREQUAL "SexOS")')
    # Accessibility objects carry a plain reference-counted wrapper, as on PlayStation and
    # Haiku, until SexOS has an accessibility service to hand them to.
    edit_all(wk / "Source/WebCore/accessibility/AXCoreObject.h", "#elif PLATFORM(PLAYSTATION) || PLATFORM(HAIKU)\n",
             "#elif PLATFORM(PLAYSTATION) || PLATFORM(HAIKU) || PLATFORM(SEXOS)\n", "|| PLATFORM(SEXOS)", 2)
    # OpenSSL 3 hands out the RSA key of an EVP_PKEY as const.
    rsa = wk / "Source/WebCore/crypto/openssl/CryptoKeyRSAOpenSSL.cpp"
    edit_all(rsa, "    RSA* rsa = EVP_PKEY_get0_RSA(", "    const RSA* rsa = EVP_PKEY_get0_RSA(", "const RSA* rsa = EVP_PKEY_get0_RSA(", 3)
    edit(rsa, "static size_t getRSAModulusLength(RSA* rsa)", "static size_t getRSAModulusLength(const RSA* rsa)",
         "getRSAModulusLength(const RSA* rsa)")
    edit(wk / "Source/WebCore/platform/network/DNSResolveQueue.cpp", "#elif USE(CF)\n",
         "#elif PLATFORM(SEXOS)\n#include \"DNSResolveQueueSexOS.h\"\n#elif USE(CF)\n", "DNSResolveQueueSexOS.h")
    # A name for the media player whose decoders are the host's (ports/webkit/host/SexOSMedia.cpp).
    edit(wk / "Source/WebCore/platform/graphics/MediaPlayerEnums.h", "    HolePunch,\n", "    HolePunch,\n    SexOS,\n", "    SexOS,\n")
    edit(wk / "Source/WebCore/platform/graphics/MediaPlayer.h", "    HolePunch,\n", "    HolePunch,\n    SexOS,\n", "    SexOS,\n")
    # A font list that was never filled says so by name (abort() prints the callers on SexOS)
    # instead of a bare null read.
    edit(wk / "Source/WebCore/platform/graphics/FontCascadeInlines.h",
         "inline const Font& FontCascade::primaryFont() const\n{\n",
         "inline const Font& FontCascade::primaryFont() const\n{\n    RELEASE_ASSERT(m_fonts); // SexOS: a FontCascade used before update()\n",
         "SexOS: a FontCascade used before update()")
    # The engine's face to the host and its first program build with WebKit.
    # Media controls: the portable theme reads its button pictures from GLib resources or a
    # Windows bundle and gives none otherwise, so the controls are there but cannot be seen.
    # Here the pictures are part of the engine.
    icons = wk / "Source/WebCore/Modules/modern-media-controls/images/adwaita"
    if icons.is_dir():
        lines = ["// Written by ports/webkit/sexos_port.py from Modules/modern-media-controls/images/adwaita.",
                 '#include "config.h"', "#include <cstring>", "#include <span>", "", "namespace WebCore {", ""]
        table = []
        for i, f in enumerate(sorted(icons.iterdir())):
            if not f.is_file():
                continue
            data = f.read_bytes()
            lines.append(f"static const unsigned char icon{i}[] = {{" + ",".join(str(b) for b in data) + "};")
            table.append(f'    {{ "{f.name}", icon{i}, {len(data)} }},')
        lines += ["", "static const struct { const char* name; const unsigned char* bytes; size_t size; } icons[] = {", *table, "};", "",
                  "std::span<const uint8_t> sexosMediaControlIcon(const char* name)", "{",
                  "    for (auto& icon : icons) {", "        if (!strcmp(icon.name, name))",
                  "            return std::span<const uint8_t>(icon.bytes, icon.size);", "    }", "    return { };", "}", "", "} // namespace WebCore", ""]
        out = wk / "Source/WebCore/platform/sexos/MediaControlIconsSexOS.cpp"
        text = "\n".join(lines)
        if not out.exists() or out.read_text() != text:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text)
            print(f"[webkit.sexos] wrote {out}")
    theme = wk / "Source/WebCore/rendering/adwaita/RenderThemeAdwaita.cpp"
    edit(theme, "namespace WebCore {\nusing namespace CSS::Literals;\n",
         "namespace WebCore {\nusing namespace CSS::Literals;\n#if OS(SEXOS)\nstd::span<const uint8_t> sexosMediaControlIcon(const char*);\n#endif\n", "sexosMediaControlIcon(const char*);")
    edit(theme, "    return SharedBuffer::create(WTF::move(*data));\n#else\n    return nullptr;\n",
         "    return SharedBuffer::create(WTF::move(*data));\n#elif OS(SEXOS)\n    auto data = sexosMediaControlIcon(makeString(iconName, '.', iconType).latin1().data());\n    if (data.empty())\n        return nullptr;\n    return SharedBuffer::create(data);\n#else\n    return nullptr;\n",
         "SharedBuffer::create(data);\n#else")
    edit(theme, "    return base64EncodeToString(data->span());\n#else\n    return { };\n",
         "    return base64EncodeToString(data->span());\n#elif OS(SEXOS)\n    auto data = sexosMediaControlIcon(makeString(iconName, '.', iconType).latin1().data());\n    if (data.empty())\n        return { };\n    return base64EncodeToString(data);\n#else\n    return { };\n",
         "base64EncodeToString(data);\n#else")
    edit(wk / "Source/CMakeLists.txt", "if (ENABLE_WEBKIT_LEGACY)\n",
         "if (SEXOS_WEB_HOST_DIR)\n    add_subdirectory(${SEXOS_WEB_HOST_DIR} ${CMAKE_BINARY_DIR}/SexOSWeb)\nendif ()\n\nif (ENABLE_WEBKIT_LEGACY)\n",
         "SEXOS_WEB_HOST_DIR")


if __name__ == "__main__":
    main()
