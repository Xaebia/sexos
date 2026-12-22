# SPDX-License-Identifier: GPL-3.0-only
# The engine as Kaleidoscope links it (libsexosweb.a over WebCore) and webshot, the first
# program that runs it. Added to WebKit's build by ports/webkit/sexos_port.py.
add_library(sexosweb STATIC
    SexOSChromeClient.cpp
    SexOSEditorClient.cpp
    SexOSFonts.cpp
    SexOSFrameLoaderClient.cpp
    SexOSPopupMenu.cpp
    SexOSStorage.cpp
    SexOSStrategies.cpp
    SexOSWebView.cpp
)
target_include_directories(sexosweb PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(sexosweb PRIVATE ${CMAKE_BINARY_DIR})
target_compile_definitions(sexosweb PRIVATE BUILDING_WITH_CMAKE=1 HAVE_CONFIG_H=1)
target_link_libraries(sexosweb PUBLIC WebCore)
# What the static libraries need from each other and CMake's find modules do not say:
# cairo draws with pixman, fontconfig reads its rules with expat, libwebp uses sharpyuv.
foreach (inner pixman-1 expat sharpyuv)
    find_library(SEXOS_LIB_${inner} ${inner} REQUIRED)
    target_link_libraries(sexosweb PUBLIC ${SEXOS_LIB_${inner}})
endforeach ()
target_link_options(sexosweb PUBLIC -Wl,--error-limit=0)

add_executable(webshot webshot.cpp webshot_font.c)
get_filename_component(SEXOS_REPO ${CMAKE_CURRENT_SOURCE_DIR}/../../.. ABSOLUTE)
set_source_files_properties(webshot_font.c PROPERTIES COMPILE_DEFINITIONS "WEBSHOT_FONT=\"${SEXOS_REPO}/assets/fonts/geist/Geist-Regular.ttf\""
    OBJECT_DEPENDS ${SEXOS_REPO}/assets/fonts/geist/Geist-Regular.ttf)
target_link_libraries(webshot PRIVATE sexosweb)

# Everything above as ONE archive, for a host that is not linked by CMake (Prism is a Rust
# program: apps/prism/build.rs). WebKit keeps parts of WebCore and JavaScriptCore as loose
# object sets that only a CMake link would pick up; this names them all.
set(SEXOS_ENGINE_OBJECTS)
foreach (part sexosweb WebCore WebCoreDOMAndRendering WebCoreInspector WebCoreJSBindings WebCoreStyle
              JavaScriptCore JavaScriptCoreJIT LowLevelInterpreterLib PAL WTF bmalloc)
    if (TARGET ${part})
        list(APPEND SEXOS_ENGINE_OBJECTS $<TARGET_OBJECTS:${part}>)
    endif ()
endforeach ()
add_library(sexosengine STATIC ${SEXOS_ENGINE_OBJECTS})
set_target_properties(sexosengine PROPERTIES LINKER_LANGUAGE CXX)
add_dependencies(webshot sexosengine)
