// SPDX-License-Identifier: GPL-3.0-only
// Web Storage for the SexOS port. One engine, one process: an origin's local storage is
// one area every page shares, so a change is seen at once everywhere and the storage
// event goes to the other windows from here. Session storage is one set of areas per
// page. Local storage is read from the host the first time an origin asks, and handed
// back a moment after it changed.

#include "config.h"
#include "SexOSStorage.h"

#if defined(SEXOS_WEB_INDEXED_DATABASE)
#include "InProcessIDBServer.h"
#endif
#include <WebCore/DatabaseProvider.h>
#include <pal/SessionID.h>
#include <wtf/NeverDestroyed.h>

#include "sexos_web.h"
#include <WebCore/Document.h>
#include <WebCore/LocalFrame.h>
#include <WebCore/LocalFrameInlines.h>
#include <WebCore/Page.h>
#include <WebCore/SecurityOrigin.h>
#include <WebCore/SecurityOriginData.h>
#include <WebCore/SecurityOriginHash.h>
#include <WebCore/Storage.h>
#include <WebCore/StorageArea.h>
#include <WebCore/StorageEventDispatcher.h>
#include <WebCore/StorageNamespace.h>
#include <WebCore/StorageNamespaceProvider.h>
#include <WebCore/StorageType.h>
#include <pal/SessionID.h>
#include <wtf/Function.h>
#include <wtf/HashMap.h>
#include <wtf/HashSet.h>
#include <wtf/MonotonicTime.h>
#include <wtf/NeverDestroyed.h>
#include <wtf/Vector.h>
#include <wtf/text/CString.h>
#include <wtf/text/StringHash.h>

using namespace WebCore;

namespace {

// What browsers give an origin: five million UTF-16 units, about 10 MB.
constexpr size_t localQuota = 10 * 1024 * 1024;

sexos_web_storage_host s_host;
bool s_haveHost;

class Area;
HashSet<Area*>& changedAreas()
{
    static NeverDestroyed<HashSet<Area*>> set;
    return set;
}

class Area final : public StorageArea {
public:
    static Ref<Area> create(StorageType type, const SecurityOriginData& origin, size_t quota, Page* page) { return adoptRef(*new Area(type, origin, quota, page)); }
    ~Area() { changedAreas().remove(this); }

    Ref<Area> copy(Page& page) const
    {
        auto other = create(m_type, m_origin, m_quota, &page);
        other->m_keys = m_keys;
        other->m_items = m_items;
        other->m_bytes = m_bytes;
        return other;
    }

    // key, value, key, value: each as a 32-bit little-endian length and UTF-8 bytes.
    Vector<uint8_t> packed() const
    {
        Vector<uint8_t> out;
        auto put = [&](const String& text) {
            auto utf8 = text.utf8();
            uint32_t length = utf8.length();
            for (int shift = 0; shift < 32; shift += 8)
                out.append(static_cast<uint8_t>(length >> shift));
            out.append(utf8.span());
        };
        for (auto& key : m_keys) {
            put(key);
            put(m_items.get(key));
        }
        return out;
    }

    void unpack(std::span<const uint8_t> bytes)
    {
        size_t at = 0;
        auto take = [&](String& text) {
            if (bytes.size() - at < 4)
                return false;
            uint32_t length = bytes[at] | bytes[at + 1] << 8 | bytes[at + 2] << 16 | static_cast<uint32_t>(bytes[at + 3]) << 24;
            at += 4;
            if (bytes.size() - at < length)
                return false;
            text = String::fromUTF8(bytes.subspan(at, length));
            at += length;
            return !text.isNull();
        };
        String key, value;
        while (take(key) && take(value)) {
            if (key.isEmpty() && value.isNull())
                break;
            if (m_items.add(key, value).isNewEntry) {
                m_keys.append(key);
                m_bytes += size(key) + size(value);
            }
        }
    }

    const SecurityOriginData& origin() const { return m_origin; }
    bool takeChanged() { return std::exchange(m_changed, false); }

private:
    Area(StorageType type, const SecurityOriginData& origin, size_t quota, Page* page)
        : m_type(type)
        , m_origin(origin)
        , m_quota(quota)
        , m_page(page)
    {
    }

    static size_t size(const String& text) { return text.length() * sizeof(char16_t); }

    unsigned length() final { return m_keys.size(); }
    String key(unsigned index) final { return index < m_keys.size() ? m_keys[index] : String(); }
    String item(const String& key) final { return m_items.get(key); }
    bool contains(const String& key) final { return m_items.contains(key); }
    StorageType storageType() const final { return m_type; }
    size_t memoryBytesUsedByCache() final { return m_bytes; }

    void setItem(LocalFrame& source, const String& key, const String& value, bool& quotaException) final
    {
        auto old = m_items.get(key);
        if (old == value && !old.isNull())
            return;
        size_t without = m_bytes - (old.isNull() ? 0 : size(key) + size(old));
        if (m_quota && without + size(key) + size(value) > m_quota) {
            quotaException = true;
            return;
        }
        if (old.isNull())
            m_keys.append(key);
        m_items.set(key, value);
        m_bytes = without + size(key) + size(value);
        changed(source, key, old, value);
    }

    void removeItem(LocalFrame& source, const String& key) final
    {
        auto old = m_items.take(key);
        if (old.isNull())
            return;
        m_keys.removeFirst(key);
        m_bytes -= size(key) + size(old);
        changed(source, key, old, String());
    }

    void clear(LocalFrame& source) final
    {
        if (m_keys.isEmpty())
            return;
        m_keys.clear();
        m_items.clear();
        m_bytes = 0;
        changed(source, String(), String(), String());
    }

    void changed(LocalFrame& source, const String& key, const String& old, const String& value)
    {
        if (m_type == StorageType::Local) {
            m_changed = true;
            changedAreas().add(this);
        }
        auto origin = m_origin.securityOrigin();
        RefPtr document = source.document();
        auto url = document ? document->url().string() : String();
        Function<bool(Storage&)> isSource = [&](Storage& storage) { return storage.frame() == &source; };
        if (isLocalStorage(m_type))
            StorageEventDispatcher::dispatchLocalStorageEvents(key, old, value, nullptr, origin, url, isSource);
        else if (m_page)
            StorageEventDispatcher::dispatchSessionStorageEvents(key, old, value, *m_page, origin, url, isSource);
    }

    StorageType m_type;
    SecurityOriginData m_origin;
    size_t m_quota;
    Page* m_page; // session storage only; forgetSessionStorage() drops the area before the page dies
    Vector<String> m_keys;
    HashMap<String, String> m_items;
    size_t m_bytes { 0 };
    bool m_changed { false };
};

class Namespace final : public StorageNamespace {
public:
    static Ref<Namespace> create(StorageType type, size_t quota, PAL::SessionID session, Page* page) { return adoptRef(*new Namespace(type, quota, session, page)); }

private:
    Namespace(StorageType type, size_t quota, PAL::SessionID session, Page* page)
        : m_type(type)
        , m_quota(quota)
        , m_session(session)
        , m_page(page)
    {
    }

    Ref<StorageArea> storageArea(const SecurityOrigin& origin) final
    {
        auto data = origin.data();
        if (auto* area = m_areas.get(data))
            return *area;
        auto area = Area::create(m_type, data, m_quota, m_page);
        if (m_type == StorageType::Local && s_haveHost && s_host.read) {
            auto name = data.toString().utf8();
            size_t length = s_host.read(s_host.context, name.data(), nullptr, 0);
            if (length && length <= 4 * localQuota) {
                Vector<uint8_t> bytes(length);
                if (s_host.read(s_host.context, name.data(), bytes.mutableSpan().data(), length) == length)
                    area->unpack(bytes.span());
            }
        }
        m_areas.set(data, area.ptr());
        return area;
    }

    const SecurityOrigin* topLevelOrigin() const final { return nullptr; }

    Ref<StorageNamespace> copy(Page& page) final
    {
        auto other = create(m_type, m_quota, m_session, &page);
        for (auto& [origin, area] : m_areas)
            other->m_areas.set(origin, area->copy(page));
        return other;
    }

    PAL::SessionID sessionID() const final { return m_session; }
    void setSessionIDForTesting(PAL::SessionID session) final { m_session = session; }

    StorageType m_type;
    size_t m_quota;
    PAL::SessionID m_session;
    Page* m_page;
    HashMap<SecurityOriginData, RefPtr<Area>> m_areas;
};

HashMap<Page*, RefPtr<StorageNamespace>>& sessionNamespaces()
{
    static NeverDestroyed<HashMap<Page*, RefPtr<StorageNamespace>>> map;
    return map;
}

class Provider final : public StorageNamespaceProvider {
    RefPtr<StorageNamespace> sessionStorageNamespace(const SecurityOrigin&, Page& page, ShouldCreateNamespace create) final
    {
        auto& map = sessionNamespaces();
        if (auto found = map.get(&page))
            return found;
        if (create == ShouldCreateNamespace::No)
            return nullptr;
        RefPtr<StorageNamespace> made = Namespace::create(StorageType::Session, sessionStorageQuota(), page.sessionID(), &page);
        map.set(&page, made);
        return made;
    }

    void cloneSessionStorageNamespaceForPage(Page& from, Page& to) final
    {
        if (auto found = sessionNamespaces().get(&from))
            sessionNamespaces().set(&to, found->copy(to));
    }

    Ref<StorageNamespace> createLocalStorageNamespace(unsigned, PAL::SessionID session) final { return Namespace::create(StorageType::Local, localQuota, session, nullptr); }
    Ref<StorageNamespace> createTransientLocalStorageNamespace(SecurityOrigin&, unsigned, PAL::SessionID session) final { return Namespace::create(StorageType::TransientLocal, localQuota, session, nullptr); }
};

MonotonicTime s_lastSave;

}

namespace SexOSWeb {

Ref<StorageNamespaceProvider> createStorageProvider()
{
    // One for every page: an origin's local storage is the same in all of them.
    static NeverDestroyed<Ref<Provider>> provider = [] {
        auto made = adoptRef(*new Provider);
        made->setSessionStorageQuota(localQuota);
        return made;
    }();
    return provider.get().get();
}

void forgetSessionStorage(Page& page)
{
    sessionNamespaces().remove(&page);
}

void saveStorage()
{
    auto& changed = changedAreas();
    if (changed.isEmpty())
        return;
    // A page that writes on every key press costs one save a second, not one each.
    auto now = MonotonicTime::now();
    if (now - s_lastSave < 1_s)
        return;
    s_lastSave = now;
    for (auto* area : std::exchange(changed, { })) {
        if (!area->takeChanged() || !s_haveHost || !s_host.write)
            continue;
        auto bytes = area->packed();
        s_host.write(s_host.context, area->origin().toString().utf8().data(), bytes.span().data(), bytes.size());
    }
}

#if defined(SEXOS_WEB_INDEXED_DATABASE)
namespace {

// KNOWN GAP: databases live in memory and end with the program. Keeping them needs a
// folder for SQLite's files, which a program has (its own folder in Files); not done yet.
class DatabaseProviderSexOS final : public DatabaseProvider {
    IDBClient::IDBConnectionToServer& idbConnectionToServerForSession(PAL::SessionID session) final
    {
        return m_servers.ensure(session, [&] {
            return InProcessIDBServer::create(session, String());
        }).iterator->value->connectionToServer();
    }

    HashMap<PAL::SessionID, RefPtr<InProcessIDBServer>> m_servers;
};

}

Ref<DatabaseProvider> createDatabaseProvider()
{
    static NeverDestroyed<Ref<DatabaseProvider>> provider = adoptRef(*new DatabaseProviderSexOS);
    return provider.get().copyRef();
}
#endif

}

void sexos_web_set_storage(const sexos_web_storage_host* host)
{
    s_haveHost = host;
    s_host = host ? *host : sexos_web_storage_host { };
}
