// SPDX-License-Identifier: GPL-3.0-only
//! Unified WebDAV / CalDAV / CardDAV Server Router & X9 Remote VFS Mount Coordinator.
//!
//! Bridges existing SexOS crates (`sex-dav`, `sex-calendar`, `sex-vcard`) into a single
//! capability-scoped personal cloud router (`PROPFIND`, `MKCOL`, `GET`, `PUT`, `DELETE`,
//! `REPORT`, `OPTIONS`) plus the `zima` <-> `narwal` X9 zero-copy remote mount policy
//! coordinator (replacing Nextcloud DAV + NFSv3/v4).

use crate::util::sha256_hex;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;
use sex_dav::dav::{APPLE, CALDAV, CARDDAV, CS, DAV};
use sex_dav::{unpercent, xml};

/// Capability token scoping what a caller may access in the DAV tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DavCapability {
    pub principal: String,
    /// Path prefix the caller is confined to (e.g. `"/dav/alice/"`).
    pub scope_prefix: String,
    pub read: bool,
    pub write: bool,
    pub delete: bool,
    pub mkcol: bool,
    pub caldav: bool,
    pub carddav: bool,
}

impl DavCapability {
    pub fn full_access(principal: &str, scope_prefix: &str) -> Self {
        Self {
            principal: String::from(principal),
            scope_prefix: normalize_dir_path(scope_prefix),
            read: true,
            write: true,
            delete: true,
            mkcol: true,
            caldav: true,
            carddav: true,
        }
    }

    pub fn read_only(principal: &str, scope_prefix: &str) -> Self {
        Self {
            principal: String::from(principal),
            scope_prefix: normalize_dir_path(scope_prefix),
            read: true,
            write: false,
            delete: false,
            mkcol: false,
            caldav: true,
            carddav: true,
        }
    }

    fn allows_path(&self, path: &str) -> bool {
        let norm = normalize_path(path);
        let prefix_no_slash = self.scope_prefix.trim_end_matches('/');
        norm == prefix_no_slash || norm.starts_with(&self.scope_prefix)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DavMethod {
    Options,
    Propfind,
    Mkcol,
    Get,
    Put,
    Delete,
    Report,
}

impl DavMethod {
    pub fn parse(method: &str) -> Option<Self> {
        match method.to_ascii_uppercase().as_str() {
            "OPTIONS" => Some(Self::Options),
            "PROPFIND" => Some(Self::Propfind),
            "MKCOL" => Some(Self::Mkcol),
            "GET" => Some(Self::Get),
            "PUT" => Some(Self::Put),
            "DELETE" => Some(Self::Delete),
            "REPORT" => Some(Self::Report),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollectionKind {
    Files,
    Calendar,
    AddressBook,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DavRequest {
    pub method: DavMethod,
    pub path: String,
    /// RFC 4918 `Depth` header: `0` (resource only) or `1` (resource + immediate children).
    pub depth: u8,
    pub content_type: String,
    pub if_match: Option<String>,
    pub if_none_match: Option<String>,
    pub body: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DavReply {
    pub status: u16,
    pub etag: Option<String>,
    pub content_type: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl DavReply {
    fn status_only(status: u16) -> Self {
        Self {
            status,
            etag: None,
            content_type: String::new(),
            headers: Vec::new(),
            body: Vec::new(),
        }
    }
}

#[derive(Clone, Debug)]
struct DavResource {
    href: String,
    content_type: String,
    etag: String,
    data: Vec<u8>,
    sync_rev: u64,
}

#[derive(Clone, Debug)]
struct DavCollection {
    path: String,
    kind: CollectionKind,
    display_name: String,
    color: Option<String>,
    rev: u64,
    resources: BTreeMap<String, DavResource>,
    /// Deleted resource hrefs mapped to the revision at which they were removed (RFC 6578).
    tombstones: BTreeMap<String, u64>,
}

impl DavCollection {
    fn ctag(&self) -> String {
        format!("ctag-{}", self.rev)
    }

    fn sync_token(&self) -> String {
        format!("urn:sexos:sync:{}", self.rev)
    }

    fn parse_sync_rev(token: &str) -> Option<u64> {
        token.trim().strip_prefix("urn:sexos:sync:")?.parse().ok()
    }
}

fn normalize_path(raw: &str) -> String {
    let decoded = unpercent(raw);
    let mut out = String::new();
    if !decoded.starts_with('/') {
        out.push('/');
    }
    let mut prev_slash = false;
    for c in decoded.chars() {
        if c == '/' {
            if !prev_slash {
                out.push('/');
                prev_slash = true;
            }
        } else {
            out.push(c);
            prev_slash = false;
        }
    }
    if out.is_empty() {
        out.push('/');
    }
    out
}

fn normalize_dir_path(raw: &str) -> String {
    let mut p = normalize_path(raw);
    if !p.ends_with('/') {
        p.push('/');
    }
    p
}

fn make_etag(data: &[u8]) -> String {
    let h = sha256_hex(data);
    format!("\"{}\"", &h[..24])
}

/// Capability-scoped unified WebDAV / CalDAV / CardDAV server router.
#[derive(Default)]
pub struct DavRouter {
    collections: BTreeMap<String, DavCollection>,
}

impl DavRouter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn collection_count(&self) -> usize {
        self.collections.len()
    }

    pub fn resource_count(&self) -> usize {
        self.collections.values().map(|c| c.resources.len()).sum()
    }

    /// Pre-register a WebDAV, CalDAV, or CardDAV collection.
    pub fn register_collection(
        &mut self,
        path: &str,
        kind: CollectionKind,
        display_name: &str,
        color: Option<&str>,
    ) {
        let norm = normalize_dir_path(path);
        self.collections.insert(
            norm.clone(),
            DavCollection {
                path: norm,
                kind,
                display_name: String::from(display_name),
                color: color.map(String::from),
                rev: 1,
                resources: BTreeMap::new(),
                tombstones: BTreeMap::new(),
            },
        );
    }

    /// Dispatch a DAV request under the caller's [`DavCapability`].
    pub fn handle(&mut self, cap: &DavCapability, req: &DavRequest) -> DavReply {
        let norm = normalize_path(&req.path);
        if !cap.allows_path(&norm) {
            return DavReply::status_only(403);
        }

        match req.method {
            DavMethod::Options => DavReply {
                status: 200,
                etag: None,
                content_type: String::new(),
                headers: alloc::vec![
                    (
                        String::from("DAV"),
                        String::from("1, 2, calendar-access, addressbook, sync-collection"),
                    ),
                    (
                        String::from("Allow"),
                        String::from("OPTIONS, PROPFIND, MKCOL, GET, PUT, DELETE, REPORT"),
                    ),
                ],
                body: Vec::new(),
            },
            DavMethod::Mkcol => self.handle_mkcol(cap, &norm),
            DavMethod::Put => self.handle_put(cap, &norm, req),
            DavMethod::Get => self.handle_get(cap, &norm),
            DavMethod::Delete => self.handle_delete(cap, &norm, req),
            DavMethod::Propfind => self.handle_propfind(cap, &norm, req),
            DavMethod::Report => self.handle_report(cap, &norm, req),
        }
    }

    fn find_collection_for_resource(&self, resource_path: &str) -> Option<String> {
        if resource_path.ends_with('/') {
            return None;
        }
        let slash = resource_path.rfind('/')?;
        let parent = format!("{}/", &resource_path[..slash]);
        let parent = normalize_dir_path(&parent);
        self.collections.contains_key(&parent).then_some(parent)
    }

    fn check_collection_cap(cap: &DavCapability, kind: CollectionKind) -> bool {
        match kind {
            CollectionKind::Files => true,
            CollectionKind::Calendar => cap.caldav,
            CollectionKind::AddressBook => cap.carddav,
        }
    }

    fn handle_mkcol(&mut self, cap: &DavCapability, norm: &str) -> DavReply {
        if !cap.mkcol {
            return DavReply::status_only(403);
        }
        let dir = normalize_dir_path(norm);
        if self.collections.contains_key(&dir) {
            return DavReply::status_only(405);
        }
        let display = dir
            .trim_end_matches('/')
            .rsplit('/')
            .next()
            .unwrap_or("collection");
        self.register_collection(&dir, CollectionKind::Files, display, None);
        DavReply::status_only(201)
    }

    fn handle_put(&mut self, cap: &DavCapability, norm: &str, req: &DavRequest) -> DavReply {
        if !cap.write {
            return DavReply::status_only(403);
        }
        let Some(col_key) = self.find_collection_for_resource(norm) else {
            return DavReply::status_only(409);
        };
        let Some(col) = self.collections.get_mut(&col_key) else {
            return DavReply::status_only(404);
        };
        if !Self::check_collection_cap(cap, col.kind) {
            return DavReply::status_only(403);
        }

        // Validate CalDAV (.ics) and CardDAV (.vcf) payloads using SexOS parsers!
        match col.kind {
            CollectionKind::Calendar => {
                let Ok(text) = core::str::from_utf8(&req.body) else {
                    return DavReply::status_only(400);
                };
                if sex_calendar::ics::import(text).is_err() {
                    return DavReply::status_only(400);
                }
            }
            CollectionKind::AddressBook => {
                let Ok(text) = core::str::from_utf8(&req.body) else {
                    return DavReply::status_only(400);
                };
                match sex_vcard::parse(text) {
                    Ok(cards) if !cards.is_empty() => {}
                    _ => return DavReply::status_only(400),
                }
            }
            CollectionKind::Files => {}
        }

        let existing = col.resources.get(norm);
        if let Some(inm) = &req.if_none_match {
            if inm.trim() == "*" && existing.is_some() {
                return DavReply::status_only(412);
            }
        }
        if let Some(im) = &req.if_match {
            let Some(res) = existing else {
                return DavReply::status_only(412);
            };
            if im.trim() != "*" && im.trim().trim_matches('"') != res.etag.trim_matches('"') {
                return DavReply::status_only(412);
            }
        }

        let created = existing.is_none();
        col.rev += 1;
        let rev = col.rev;
        let etag = make_etag(&req.body);
        let default_ct = match col.kind {
            CollectionKind::Calendar => "text/calendar; charset=utf-8",
            CollectionKind::AddressBook => "text/vcard; charset=utf-8",
            CollectionKind::Files => "application/octet-stream",
        };
        let ct = if req.content_type.is_empty() {
            String::from(default_ct)
        } else {
            req.content_type.clone()
        };

        col.tombstones.remove(norm);
        col.resources.insert(
            String::from(norm),
            DavResource {
                href: String::from(norm),
                content_type: ct,
                etag: etag.clone(),
                data: req.body.clone(),
                sync_rev: rev,
            },
        );

        DavReply {
            status: if created { 201 } else { 204 },
            etag: Some(etag),
            content_type: String::new(),
            headers: Vec::new(),
            body: Vec::new(),
        }
    }

    fn handle_get(&self, cap: &DavCapability, norm: &str) -> DavReply {
        if !cap.read {
            return DavReply::status_only(403);
        }
        let Some(col_key) = self.find_collection_for_resource(norm) else {
            return DavReply::status_only(404);
        };
        let Some(col) = self.collections.get(&col_key) else {
            return DavReply::status_only(404);
        };
        if !Self::check_collection_cap(cap, col.kind) {
            return DavReply::status_only(403);
        }
        let Some(res) = col.resources.get(norm) else {
            return DavReply::status_only(404);
        };
        DavReply {
            status: 200,
            etag: Some(res.etag.clone()),
            content_type: res.content_type.clone(),
            headers: Vec::new(),
            body: res.data.clone(),
        }
    }

    fn handle_delete(&mut self, cap: &DavCapability, norm: &str, req: &DavRequest) -> DavReply {
        if !cap.delete {
            return DavReply::status_only(403);
        }
        // Deleting a collection directly?
        let dir = normalize_dir_path(norm);
        if self.collections.contains_key(&dir) {
            self.collections.remove(&dir);
            return DavReply::status_only(204);
        }

        let Some(col_key) = self.find_collection_for_resource(norm) else {
            return DavReply::status_only(404);
        };
        let Some(col) = self.collections.get_mut(&col_key) else {
            return DavReply::status_only(404);
        };
        if !Self::check_collection_cap(cap, col.kind) {
            return DavReply::status_only(403);
        }
        let Some(res) = col.resources.get(norm) else {
            return DavReply::status_only(404);
        };
        if let Some(im) = &req.if_match {
            if im.trim() != "*" && im.trim().trim_matches('"') != res.etag.trim_matches('"') {
                return DavReply::status_only(412);
            }
        }
        col.resources.remove(norm);
        col.rev += 1;
        col.tombstones.insert(String::from(norm), col.rev);
        DavReply::status_only(204)
    }

    fn handle_propfind(&self, cap: &DavCapability, norm: &str, req: &DavRequest) -> DavReply {
        if !cap.read {
            return DavReply::status_only(403);
        }
        // Validate non-empty XML body if provided.
        if !req.body.is_empty() {
            let Ok(text) = core::str::from_utf8(&req.body) else {
                return DavReply::status_only(400);
            };
            if xml::parse(text).is_err() {
                return DavReply::status_only(400);
            }
        }

        let dir = normalize_dir_path(norm);
        let mut out = format!(
            "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<D:multistatus xmlns:D=\"{DAV}\" xmlns:C=\"{CALDAV}\" xmlns:CR=\"{CARDDAV}\" xmlns:CS=\"{CS}\" xmlns:A=\"{APPLE}\">"
        );

        if let Some(col) = self.collections.get(&dir) {
            if !Self::check_collection_cap(cap, col.kind) {
                return DavReply::status_only(403);
            }
            write_collection_response(&mut out, col);
            if req.depth >= 1 {
                for res in col.resources.values() {
                    write_resource_response(&mut out, res, false);
                }
            }
        } else {
            // Check if `dir` is a parent prefix containing child collections (discovery).
            let children: Vec<&DavCollection> = self
                .collections
                .values()
                .filter(|c| {
                    c.path.starts_with(&dir)
                        && c.path != dir
                        && Self::check_collection_cap(cap, c.kind)
                })
                .collect();
            if children.is_empty() {
                // Single resource PROPFIND?
                let Some(col_key) = self.find_collection_for_resource(norm) else {
                    return DavReply::status_only(404);
                };
                let Some(col) = self.collections.get(&col_key) else {
                    return DavReply::status_only(404);
                };
                let Some(res) = col.resources.get(norm) else {
                    return DavReply::status_only(404);
                };
                write_resource_response(&mut out, res, false);
            } else {
                // Emit virtual parent collection + child collections when Depth >= 1.
                let _ = write!(
                    out,
                    "<D:response><D:href>{}</D:href><D:propstat><D:prop><D:resourcetype><D:collection/></D:resourcetype></D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response>",
                    xml::escape(&dir)
                );
                if req.depth >= 1 {
                    for c in children {
                        write_collection_response(&mut out, c);
                    }
                }
            }
        }

        out.push_str("</D:multistatus>");
        DavReply {
            status: 207,
            etag: None,
            content_type: String::from("application/xml; charset=utf-8"),
            headers: Vec::new(),
            body: out.into_bytes(),
        }
    }

    fn handle_report(&self, cap: &DavCapability, norm: &str, req: &DavRequest) -> DavReply {
        if !cap.read {
            return DavReply::status_only(403);
        }
        let dir = normalize_dir_path(norm);
        let Some(col) = self.collections.get(&dir) else {
            return DavReply::status_only(404);
        };
        if !Self::check_collection_cap(cap, col.kind) {
            return DavReply::status_only(403);
        }

        let Ok(text) = core::str::from_utf8(&req.body) else {
            return DavReply::status_only(400);
        };
        let Ok(root) = xml::parse(text) else {
            return DavReply::status_only(400);
        };

        let mut out = format!(
            "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<D:multistatus xmlns:D=\"{DAV}\" xmlns:C=\"{CALDAV}\" xmlns:CR=\"{CARDDAV}\">"
        );

        if root.is(DAV, "sync-collection") {
            let since_rev = root
                .child(DAV, "sync-token")
                .map(|t| t.text())
                .and_then(|s| DavCollection::parse_sync_rev(&s))
                .unwrap_or(0);

            for res in col.resources.values() {
                if res.sync_rev > since_rev {
                    write_resource_response(&mut out, res, true);
                }
            }
            for (href, &del_rev) in &col.tombstones {
                if del_rev > since_rev {
                    let _ = write!(
                        out,
                        "<D:response><D:href>{}</D:href><D:status>HTTP/1.1 404 Not Found</D:status></D:response>",
                        xml::escape(href)
                    );
                }
            }
            let _ = write!(
                out,
                "<D:sync-token>{}</D:sync-token>",
                xml::escape(&col.sync_token())
            );
        } else if root.is(CALDAV, "calendar-query") || root.is(CARDDAV, "addressbook-query") {
            for res in col.resources.values() {
                write_resource_response(&mut out, res, true);
            }
        } else {
            return DavReply::status_only(400);
        }

        out.push_str("</D:multistatus>");
        DavReply {
            status: 207,
            etag: None,
            content_type: String::from("application/xml; charset=utf-8"),
            headers: Vec::new(),
            body: out.into_bytes(),
        }
    }
}

fn write_collection_response(out: &mut String, col: &DavCollection) {
    let rtype = match col.kind {
        CollectionKind::Files => "<D:collection/>",
        CollectionKind::Calendar => "<D:collection/><C:calendar/>",
        CollectionKind::AddressBook => "<D:collection/><CR:addressbook/>",
    };
    let _ = write!(
        out,
        "<D:response><D:href>{}</D:href><D:propstat><D:prop><D:resourcetype>{rtype}</D:resourcetype><D:displayname>{}</D:displayname><CS:getctag>{}</CS:getctag><D:sync-token>{}</D:sync-token>",
        xml::escape(&col.path),
        xml::escape(&col.display_name),
        xml::escape(&col.ctag()),
        xml::escape(&col.sync_token())
    );
    if let Some(color) = &col.color {
        let _ = write!(out, "<A:calendar-color>{}</A:calendar-color>", xml::escape(color));
    }
    out.push_str("</D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response>");
}

fn write_resource_response(out: &mut String, res: &DavResource, include_data: bool) {
    let _ = write!(
        out,
        "<D:response><D:href>{}</D:href><D:propstat><D:prop><D:getetag>{}</D:getetag><D:getcontenttype>{}</D:getcontenttype>",
        xml::escape(&res.href),
        xml::escape(&res.etag),
        xml::escape(&res.content_type)
    );
    if include_data {
        if let Ok(text) = core::str::from_utf8(&res.data) {
            if res.content_type.starts_with("text/calendar") {
                let _ = write!(out, "<C:calendar-data>{}</C:calendar-data>", xml::escape(text));
            } else if res.content_type.starts_with("text/vcard") {
                let _ = write!(out, "<CR:address-data>{}</CR:address-data>", xml::escape(text));
            }
        }
    }
    out.push_str("</D:prop><D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response>");
}

// ---------------------------------------------------------------------------
// X9 Remote VFS Mount Coordinator (`zima` <-> `narwal` zero-copy share policy)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X9ShareMode {
    ReadOnly,
    ReadWrite,
    AppendOnly,
}

/// Zero-copy data-plane policy for X9 remote mounts over `sex-wg` + `sexfiles`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X9ZeroCopyPolicy {
    /// Use `sex_pdx::dma_lend` page-lending instead of copying buffers.
    pub dma_lend: bool,
    /// Verify block hashes end-to-end with BLAKE3.
    pub blake3_verify: bool,
    /// Require encrypted WireGuard (`sex-wg`) peer tunnel (refuse cleartext LAN/WAN).
    pub wireguard_required: bool,
    /// Maximum concurrent in-flight bytes over `sex-io-ring`.
    pub max_inflight_bytes: u64,
    /// Metadata dentry cache TTL in milliseconds.
    pub cache_ttl_ms: u32,
}

impl Default for X9ZeroCopyPolicy {
    fn default() -> Self {
        Self {
            dma_lend: true,
            blake3_verify: true,
            wireguard_required: true,
            max_inflight_bytes: 32 * 1024 * 1024, // 32 MiB ring window
            cache_ttl_ms: 2_000,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct X9MountDescriptor {
    pub mount_id: String,
    pub local_path: String,
    pub remote_node: String,
    pub remote_export: String,
    pub capability_token: String,
    pub mode: X9ShareMode,
    pub policy: X9ZeroCopyPolicy,
    pub active: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X9Error {
    MountExists,
    MountNotFound,
    MountInactive,
    ReadOnlyMount,
    WireGuardRequired,
    InvalidCapability,
}

/// Coordinates capability-scoped X9 remote mounts between SexOS server nodes (`zima` <-> `narwal`).
#[derive(Default)]
pub struct X9MountCoordinator {
    mounts: BTreeMap<String, X9MountDescriptor>,
}

impl X9MountCoordinator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_mount(&mut self, mut desc: X9MountDescriptor) -> Result<(), X9Error> {
        if desc.capability_token.is_empty() {
            return Err(X9Error::InvalidCapability);
        }
        desc.local_path = normalize_dir_path(&desc.local_path);
        if self.mounts.contains_key(&desc.mount_id) {
            return Err(X9Error::MountExists);
        }
        self.mounts.insert(desc.mount_id.clone(), desc);
        Ok(())
    }

    /// Standard `zima` -> `narwal` zero-copy media share preset (replaces NFSv3).
    pub fn zima_narwal_media_mount(
        capability_token: &str,
        mode: X9ShareMode,
    ) -> X9MountDescriptor {
        X9MountDescriptor {
            mount_id: String::from("zima-media"),
            local_path: String::from("/srv/media/"),
            remote_node: String::from("zima.tailnet"),
            remote_export: String::from("/tank/media"),
            capability_token: String::from(capability_token),
            mode,
            policy: X9ZeroCopyPolicy::default(),
            active: true,
        }
    }

    pub fn set_active(&mut self, mount_id: &str, active: bool) -> Result<(), X9Error> {
        let m = self.mounts.get_mut(mount_id).ok_or(X9Error::MountNotFound)?;
        m.active = active;
        Ok(())
    }

    pub fn list_mounts(&self) -> Vec<&X9MountDescriptor> {
        self.mounts.values().collect()
    }

    /// Authorize a path access against registered X9 mounts, enforcing WireGuard and share mode.
    pub fn authorize_access(
        &self,
        local_path: &str,
        write: bool,
        over_wireguard: bool,
    ) -> Result<&X9MountDescriptor, X9Error> {
        let norm = normalize_path(local_path);
        // Longest matching mount prefix wins.
        let mount = self
            .mounts
            .values()
            .filter(|m| {
                let p_no_slash = m.local_path.trim_end_matches('/');
                norm == p_no_slash || norm.starts_with(&m.local_path)
            })
            .max_by_key(|m| m.local_path.len())
            .ok_or(X9Error::MountNotFound)?;

        if !mount.active {
            return Err(X9Error::MountInactive);
        }
        if mount.policy.wireguard_required && !over_wireguard {
            return Err(X9Error::WireGuardRequired);
        }
        if write && mount.mode == X9ShareMode::ReadOnly {
            return Err(X9Error::ReadOnlyMount);
        }
        Ok(mount)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_and_carddav_query_and_validation() {
        let mut r = DavRouter::new();
        r.register_collection("/dav/u/ab/", CollectionKind::AddressBook, "People", None);
        let cap = DavCapability::full_access("u", "/dav/u/");

        let opt = r.handle(
            &cap,
            &DavRequest {
                method: DavMethod::Options,
                path: String::from("/dav/u/ab/"),
                depth: 0,
                content_type: String::new(),
                if_match: None,
                if_none_match: None,
                body: Vec::new(),
            },
        );
        assert_eq!(opt.status, 200);
        assert!(opt.headers.iter().any(|(k, v)| k == "DAV" && v.contains("addressbook")));

        // Invalid vCard rejected with 400.
        let bad = r.handle(
            &cap,
            &DavRequest {
                method: DavMethod::Put,
                path: String::from("/dav/u/ab/bad.vcf"),
                depth: 0,
                content_type: String::from("text/vcard"),
                if_match: None,
                if_none_match: None,
                body: b"not a vcard".to_vec(),
            },
        );
        assert_eq!(bad.status, 400);

        // Valid vCard stored and returned by addressbook-query REPORT.
        let vcf = b"BEGIN:VCARD\r\nVERSION:4.0\r\nUID:u-1\r\nFN:Grace Hopper\r\nEND:VCARD\r\n";
        let ok = r.handle(
            &cap,
            &DavRequest {
                method: DavMethod::Put,
                path: String::from("/dav/u/ab/grace.vcf"),
                depth: 0,
                content_type: String::from("text/vcard; charset=utf-8"),
                if_match: None,
                if_none_match: None,
                body: vcf.to_vec(),
            },
        );
        assert_eq!(ok.status, 201);

        let rep = r.handle(
            &cap,
            &DavRequest {
                method: DavMethod::Report,
                path: String::from("/dav/u/ab/"),
                depth: 1,
                content_type: String::from("application/xml"),
                if_match: None,
                if_none_match: None,
                body: sex_dav::dav::query(sex_dav::dav::Kind::Contacts).into_bytes(),
            },
        );
        assert_eq!(rep.status, 207);
        let ms = sex_dav::dav::parse_multistatus(core::str::from_utf8(&rep.body).unwrap()).unwrap();
        assert_eq!(ms.responses.len(), 1);
        assert!(ms.responses[0].data.as_deref().unwrap().contains("Grace Hopper"));
    }
}
