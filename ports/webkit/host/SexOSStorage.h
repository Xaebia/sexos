// SPDX-License-Identifier: GPL-3.0-only
// Web Storage for the SexOS port: localStorage and sessionStorage kept inside the engine,
// local storage saved and read back through the host (sexos_web_set_storage).

#pragma once

#include <wtf/Forward.h>
#include <wtf/Ref.h>

namespace WebCore {
class Page;
class StorageNamespaceProvider;
}

namespace SexOSWeb {

Ref<WebCore::StorageNamespaceProvider> createStorageProvider();
// A page is going away: its session storage goes with it.
void forgetSessionStorage(WebCore::Page&);
// Hands changed local storage to the host. Cheap when nothing changed.
void saveStorage();

}
