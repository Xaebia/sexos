// SPDX-License-Identifier: GPL-3.0-only
// What a view is inside the engine: the Page, its size, and the host's table.

#pragma once

#include "sexos_web.h"
#include <WebCore/IntRect.h>
#include <WebCore/IntSize.h>
#include <WebCore/Page.h>
#include <wtf/Forward.h>
#include <wtf/RefPtr.h>
#include <wtf/URL.h>
#include <wtf/text/WTFString.h>

namespace WebCore {
class NetworkStorageSession;
class ResourceError;
}

namespace SexOSWeb {
class PopupMenuSexOS;
}

struct sexos_web_view {
    WTF_DEPRECATED_MAKE_STRUCT_FAST_ALLOCATED(sexos_web_view);

    RefPtr<WebCore::Page> page;
    WebCore::IntSize size;
    sexos_web_view_host host { };
    String hoveredLink;
    String toldAddress;
    int cursor { 0 };
    int toldPercent { -1 };
    bool toldLoading { false };
    // The <select> list open over the page, if any (it takes itself out when it closes).
    SexOSWeb::PopupMenuSexOS* popup { nullptr };

    void invalidate(const WebCore::IntRect&);
    void tellTitle(const String&);
    void tellAddress(const URL&);
    void tellLoading(bool loading, double progress);
    void tellFailed(const WebCore::ResourceError&);
};

namespace SexOSWeb {

WebCore::NetworkStorageSession& storageSession();
// What pages are told the browser is.
String userAgentString();
WebCore::PageConfiguration pageConfiguration(sexos_web_view&);

}
