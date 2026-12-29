// SPDX-License-Identifier: GPL-3.0-only
//! Two-way CardDAV sync (vCard 3.0 / 4.0) and offline queue state for Crush.
use alloc::format;
use alloc::vec::Vec;
use sex_dav::dav::Kind as DavKind;
use sex_dav::sync::{self, Collection, Item, Report, State};
use sex_dav::DavTransport;
use sex_vcard::{Book, SyncState};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PendingQueue {
    pub new: usize,
    pub modified: usize,
    pub deleted: usize,
}

impl PendingQueue {
    pub fn total(self) -> usize {
        self.new + self.modified + self.deleted
    }
}

/// Counts contacts created, modified, or deleted locally while offline awaiting sync.
pub fn pending_queue(book: &Book) -> PendingQueue {
    let mut q = PendingQueue::default();
    for c in &book.contacts {
        match c.state {
            SyncState::Clean => {}
            SyncState::New => q.new += 1,
            SyncState::Modified => q.modified += 1,
            SyncState::Deleted => q.deleted += 1,
        }
    }
    q
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyncOutcome {
    pub discovered_books: Option<usize>,
    pub report: Report,
}

/// Discovers an address book collection if `book.url` is empty, then performs
/// two-way CardDAV sync (`PROPFIND`, `sync-collection` / `addressbook-query`,
/// `PUT`/`DELETE` with `If-Match`/`If-None-Match`, and 412 conflict resolution).
pub fn sync_book(
    t: &mut dyn DavTransport,
    base: &str,
    book: &mut Book,
) -> Result<SyncOutcome, sex_dav::Error> {
    let mut discovered_books = None;
    if book.url.is_empty() {
        let found = sync::discover(t, base, DavKind::Contacts)?;
        discovered_books = Some(found.len());
        book.url = found
            .first()
            .map_or_else(|| alloc::string::String::from(base), |f| f.path.clone());
        for c in &mut book.contacts {
            if c.href.is_empty() {
                c.state = SyncState::New;
            }
        }
    }
    let mut items: Vec<Item> = book
        .contacts
        .iter()
        .map(|c| Item {
            href: c.href.clone(),
            etag: c.etag.clone(),
            uid: c.uid.clone(),
            data: sex_vcard::export([c]),
            state: match c.state {
                SyncState::Clean => State::Clean,
                SyncState::New => State::New,
                SyncState::Modified => State::Modified,
                SyncState::Deleted => State::Deleted,
            },
        })
        .collect();
    let mut col = Collection {
        path: book.url.clone(),
        ctag: book.ctag.clone(),
        sync_token: book.sync_token.clone(),
    };
    let report = sync::sync(t, DavKind::Contacts, &mut col, &mut items)?;
    book.ctag = col.ctag;
    book.sync_token = col.sync_token;
    if !report.unchanged {
        book.contacts.clear();
        for item in &items {
            for mut c in sex_vcard::parse(&item.data).unwrap_or_default() {
                c.href = item.href.clone();
                c.etag = item.etag.clone();
                c.state = match item.state {
                    State::Clean => SyncState::Clean,
                    State::New => SyncState::New,
                    State::Modified => SyncState::Modified,
                    State::Deleted => SyncState::Deleted,
                };
                book.contacts.push(c);
            }
        }
        // Server wins on 412/conflict; local copies remain as clean local notes.
        for note in &report.conflicts {
            for mut c in sex_vcard::parse(note).unwrap_or_default() {
                c.name = format!("Conflict: {}", c.display());
                c.uid = format!("{}-conflict", c.uid);
                c.href.clear();
                c.etag.clear();
                c.state = SyncState::Clean;
                book.contacts.push(c);
            }
        }
    }
    Ok(SyncOutcome {
        discovered_books,
        report,
    })
}
