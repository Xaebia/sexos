# SPDX-License-Identifier: GPL-3.0-only
# The engine as Kaleidoscope links it (libsexosweb.a over WebCore) and webshot, the first
# program that runs it. Added to WebKit's build by ports/webkit/sexos_port.py.
add_library(sexosweb STATIC
    SexOSStrategies.cpp
    SexOSWebView.cpp
)
target_include_directories(sexosweb PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(sexosweb PRIVATE ${CMAKE_BINARY_DIR})
target_compile_definitions(sexosweb PRIVATE BUILDING_WITH_CMAKE=1 HAVE_CONFIG_H=1)
target_link_libraries(sexosweb PUBLIC WebCore)

add_executable(webshot webshot.cpp)
target_link_libraries(webshot PRIVATE sexosweb)
