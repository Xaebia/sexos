# SPDX-License-Identifier: GPL-3.0-only
include(platform/ImageDecoders.cmake)
include(platform/OpenSSL.cmake)
include(platform/Cairo.cmake)
include(platform/FreeType.cmake)
include(platform/Adwaita.cmake)

list(APPEND WebCore_PRIVATE_INCLUDE_DIRECTORIES
    ${WEBCORE_DIR}/platform
    ${WEBCORE_DIR}/platform/generic
    ${WEBCORE_DIR}/platform/mediacapabilities
    ${WEBCORE_DIR}/platform/sexos
    ${WEBCORE_DIR}/platform/sexos/network
)

list(APPEND WebCore_SOURCES
    platform/ScrollAnimationKinetic.cpp
    platform/ScrollAnimationSmooth.cpp

    platform/generic/KeyedDecoderGeneric.cpp
    platform/generic/KeyedEncoderGeneric.cpp

    platform/text/Hyphenation.cpp
    platform/text/LocaleICU.cpp

    platform/sexos/AccessibilitySexOS.cpp
    platform/sexos/DesktopSexOS.cpp
    platform/sexos/EditorSexOS.cpp
    platform/sexos/GraphicsLayerSexOS.cpp
    platform/sexos/MediaControlIconsSexOS.cpp
    platform/sexos/PasteboardSexOS.cpp
    platform/sexos/PublicSuffixStoreSexOS.cpp

    platform/sexos/network/NetworkStorageSessionSexOS.cpp
    platform/sexos/network/NetworkTypesSexOS.cpp
    platform/sexos/network/ResourceHandleSexOS.cpp

    platform/unix/LoggingUnix.cpp
    platform/unix/SharedMemoryUnix.cpp
)

list(APPEND WebCore_PRIVATE_FRAMEWORK_HEADERS
    platform/sexos/network/AuthenticationChallenge.h
    platform/sexos/network/CertificateInfo.h
    platform/sexos/network/ResourceError.h
    platform/sexos/network/ResourceRequest.h
    platform/sexos/network/ResourceResponse.h
    platform/sexos/network/SexOSNetwork.h

    platform/sexos/SexOSPlatform.h
)
