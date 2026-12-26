# SPDX-License-Identifier: GPL-3.0-only
# The engine as Kaleidoscope links it (libsexosweb.a over WebCore) and webshot, the first
# program that runs it. Added to WebKit's build by ports/webkit/sexos_port.py.
add_library(sexosweb STATIC
    SexOSChromeClient.cpp
    SexOSEditorClient.cpp
    SexOSFonts.cpp
    SexOSFrameLoaderClient.cpp
    SexOSMedia.cpp
    SexOSPopupMenu.cpp
    SexOSStorage.cpp
    SexOSStrategies.cpp
    SexOSWebView.cpp
)
# IndexedDB's server in this process, on its own queue: WebKit's own, from the port that
# has no second process either. It needs `sendfile` from the C library (libc++'s copy_file,
# reached from the server's SQLite store).
option(SEXOS_WEB_INDEXED_DATABASE "IndexedDB through WebKit's in-process server" ON)
if (SEXOS_WEB_INDEXED_DATABASE)
    target_sources(sexosweb PRIVATE ${CMAKE_SOURCE_DIR}/Source/WebKitLegacy/Storage/InProcessIDBServer.cpp)
    target_compile_definitions(sexosweb PUBLIC SEXOS_WEB_INDEXED_DATABASE=1)
endif ()
# That file is built with a prefix header where it comes from; here it is told the same.
set_source_files_properties(${CMAKE_SOURCE_DIR}/Source/WebKitLegacy/Storage/InProcessIDBServer.cpp PROPERTIES COMPILE_OPTIONS "-include;config.h")
target_include_directories(sexosweb PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(sexosweb PRIVATE ${CMAKE_BINARY_DIR} ${CMAKE_SOURCE_DIR}/Source/WebKitLegacy/Storage)
target_compile_definitions(sexosweb PRIVATE BUILDING_WITH_CMAKE=1 HAVE_CONFIG_H=1)
target_link_libraries(sexosweb PUBLIC WebCore)
# What the static libraries need from each other and CMake's find modules do not say:
# cairo draws with pixman, fontconfig reads its rules with expat, libwebp uses sharpyuv.
foreach (inner pixman-1 expat sharpyuv)
    find_library(SEXOS_LIB_${inner} ${inner} REQUIRED)
    target_link_libraries(sexosweb PUBLIC ${SEXOS_LIB_${inner}})
endforeach ()
target_link_options(sexosweb PUBLIC -Wl,--error-limit=0)
# abort() says where it was called from (SexOSAbort.c).
target_sources(sexosweb PRIVATE SexOSAbort.c)
set_source_files_properties(SexOSAbort.c PROPERTIES COMPILE_OPTIONS "-fexceptions;-funwind-tables")
target_link_options(sexosweb PUBLIC -Wl,--wrap=abort)

add_executable(webshot webshot.cpp webshot_font.c)
get_filename_component(SEXOS_REPO ${CMAKE_CURRENT_SOURCE_DIR}/../../.. ABSOLUTE)
set_source_files_properties(webshot_font.c PROPERTIES COMPILE_DEFINITIONS "WEBSHOT_FONT=\"${SEXOS_REPO}/assets/fonts/geist/Geist-Regular.ttf\""
    OBJECT_DEPENDS ${SEXOS_REPO}/assets/fonts/geist/Geist-Regular.ttf)
target_link_libraries(webshot PRIVATE sexosweb)
# A reference to a symbol nobody defines (WebKit's optional start-up hooks of thread-local
# values) is settled as "absent" at link time: SexOS programs have no run-time linker, and
# the loader refuses a program that still asks for one.
target_link_options(webshot PRIVATE -Wl,--no-dynamic-linker)
if (ENABLE_VIDEO)
    target_compile_definitions(webshot PRIVATE SEXOS_WEB_VIDEO=1)
endif ()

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
