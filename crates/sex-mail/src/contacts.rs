// SPDX-License-Identifier: GPL-3.0-only
//! Sender & recipient contact autocomplete cache for Valentine (`#![no_std]` + `alloc`).

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::compose;
use crate::message;
use crate::store::Mailstore;

const MAX_CONTACTS: usize = 2048;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contact {
    pub name: String,
    pub email: String,
    pub count: u32,
    pub last_seen: i64,
}

impl Contact {
    pub fn formatted(&self) -> String {
        let email = self.email.trim();
        let clean = clean_display_name(&self.name, email);
        if clean.is_empty() {
            email.to_string()
        } else if clean.contains([',', ';', ':', '<', '>', '@', '"', '(', ')', '\\', '.']) {
            format!("\"{}\" <{}>", clean.replace('\\', "\\\\").replace('"', "\\\""), email)
        } else {
            format!("{clean} <{email}>")
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ContactCache {
    pub items: Vec<Contact>,
}

impl ContactCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe(&mut self, name: &str, email: &str, timestamp: i64) {
        let email_norm = email.trim().to_ascii_lowercase();
        if email_norm.contains(['<', '>']) || !compose::valid_address(&email_norm) {
            return;
        }
        let clean_name = clean_display_name(name, &email_norm);
        if let Some(existing) = self.items.iter_mut().find(|c| c.email == email_norm) {
            existing.count = existing.count.saturating_add(1);
            if timestamp > existing.last_seen {
                existing.last_seen = timestamp;
            }
            if existing.name.is_empty() && !clean_name.is_empty() {
                existing.name = clean_name;
            }
            return;
        }
        if self.items.len() >= MAX_CONTACTS {
            if let Some((worst_idx, _)) = self
                .items
                .iter()
                .enumerate()
                .min_by_key(|(_, c)| (c.count, c.last_seen))
            {
                self.items.swap_remove(worst_idx);
            }
        }
        self.items.push(Contact {
            name: clean_name,
            email: email_norm,
            count: 1,
            last_seen: timestamp,
        });
    }

    /// Parses comma-separated RFC 5322 addresses (`Alice <a@x.org>, b@x.org`).
    pub fn observe_header(&mut self, header: &str, timestamp: i64) {
        if header.chars().any(char::is_control) {
            return;
        }
        for part in split_address_list(header) {
            let trimmed = part.trim();
            if trimmed.is_empty() || !compose::valid_address(trimmed) {
                continue;
            }
            let addr = message::address(trimmed);
            let name = extract_display_name(trimmed);
            self.observe(&name, addr, timestamp);
        }
    }

    /// Rebuilds/augments the cache from all messages in the offline `Mailstore`.
    pub fn ingest_store(&mut self, store: &Mailstore) {
        for a in &store.accounts {
            self.observe(&a.name, &a.email, 0);
        }
        for f in &store.folders {
            for m in &f.mail {
                self.observe_header(&m.from, m.date);
                self.observe_header(&m.to, m.date);
            }
        }
    }

    /// Returns up to `limit` matching contacts for the query substring.
    pub fn suggest(&self, query: &str, limit: usize) -> Vec<&Contact> {
        let q = query.trim().to_ascii_lowercase();
        if q.is_empty() || limit == 0 {
            return Vec::new();
        }
        let mut ranked: Vec<(u8, u32, i64, &Contact)> = Vec::new();
        for c in &self.items {
            let email_l = c.email.to_ascii_lowercase();
            let name_l = c.name.to_ascii_lowercase();
            let tier = if email_l.starts_with(&q) || name_l.starts_with(&q) {
                3
            } else if name_l.split_whitespace().any(|w| w.starts_with(&q)) {
                2
            } else if email_l.contains(&q) || name_l.contains(&q) {
                1
            } else {
                0
            };
            if tier > 0 {
                ranked.push((tier, c.count, c.last_seen, c));
            }
        }
        ranked.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.3.email.cmp(&b.3.email))
        });
        ranked.into_iter().take(limit).map(|x| x.3).collect()
    }

    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for c in &self.items {
            out.push_str(&esc(&c.email));
            out.push('\t');
            out.push_str(&esc(&c.name));
            out.push('\t');
            out.push_str(&c.count.to_string());
            out.push('\t');
            out.push_str(&c.last_seen.to_string());
            out.push('\n');
        }
        out
    }

    pub fn parse(text: &str) -> Self {
        let mut cache = Self::new();
        for line in text.lines() {
            let mut f = line.split('\t');
            let Some(email) = f.next().map(unesc) else { continue };
            let name = f.next().map(unesc).unwrap_or_default();
            let count = f.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(1).max(1);
            let last_seen = f.next().and_then(|s| s.parse::<i64>().ok()).unwrap_or(0);
            let email_norm = email.trim().to_ascii_lowercase();
            if email_norm.contains(['<', '>']) || !compose::valid_address(&email_norm) {
                continue;
            }
            let clean_name = clean_display_name(&name, &email_norm);
            if let Some(existing) = cache.items.iter_mut().find(|c| c.email == email_norm) {
                existing.count = existing.count.saturating_add(count);
                if last_seen > existing.last_seen {
                    existing.last_seen = last_seen;
                }
                if existing.name.is_empty() && !clean_name.is_empty() {
                    existing.name = clean_name;
                }
                continue;
            }
            if cache.items.len() >= MAX_CONTACTS {
                if let Some((worst_idx, _)) = cache
                    .items
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, c)| (c.count, c.last_seen))
                {
                    let worst = &cache.items[worst_idx];
                    if (count, last_seen) <= (worst.count, worst.last_seen) {
                        continue;
                    }
                    cache.items.swap_remove(worst_idx);
                }
            }
            cache.items.push(Contact {
                name: clean_name,
                email: email_norm,
                count,
                last_seen,
            });
        }
        cache
    }
}

/// Extracts the active recipient fragment after the last unquoted comma.
pub fn active_token(field_text: &str) -> &str {
    let mut in_quotes = false;
    let mut last_comma = None;
    for (i, b) in field_text.bytes().enumerate() {
        match b {
            b'"' => in_quotes = !in_quotes,
            b',' if !in_quotes => last_comma = Some(i),
            _ => {}
        }
    }
    match last_comma {
        Some(i) => field_text[i + 1..].trim_start(),
        None => field_text.trim_start(),
    }
}

/// Replaces the active trailing recipient fragment with `contact.formatted()` followed by `", "`.
pub fn apply_suggestion(field_text: &str, contact: &Contact) -> String {
    let mut in_quotes = false;
    let mut last_comma = None;
    for (i, b) in field_text.bytes().enumerate() {
        match b {
            b'"' => in_quotes = !in_quotes,
            b',' if !in_quotes => last_comma = Some(i),
            _ => {}
        }
    }
    let formatted = contact.formatted();
    match last_comma {
        Some(i) => {
            let prefix = field_text[..=i].trim_end();
            format!("{prefix} {formatted}, ")
        }
        None => format!("{formatted}, "),
    }
}

fn split_address_list(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut in_quotes = false;
    let mut start = 0;
    for (i, b) in s.bytes().enumerate() {
        match b {
            b'"' => in_quotes = !in_quotes,
            b',' if !in_quotes => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}

fn extract_display_name(raw: &str) -> String {
    if let Some((before, _)) = raw.split_once('<') {
        let trimmed = before.trim().trim_matches('"').trim();
        return trimmed.to_string();
    }
    String::new()
}

fn clean_display_name(name: &str, email: &str) -> String {
    let trimmed = name.trim().trim_matches('"').trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case(email)
        || trimmed.chars().any(|c| c.is_control() || c == '<' || c == '>')
    {
        String::new()
    } else {
        trimmed.to_string()
    }
}

fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            _ => out.push(c),
        }
    }
    out
}

fn unesc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('\\') => out.push('\\'),
                Some(x) => out.push(x),
                None => break,
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suggest_ranks_prefix_and_frequency() {
        let mut cache = ContactCache::new();
        cache.observe_header("Alice Lovelace <alice@example.org>, Bob <bob@example.org>", 100);
        cache.observe_header("Alice Lovelace <alice@example.org>", 200);
        cache.observe_header("Mallory <mal@ali.org>", 300);

        let hits = cache.suggest("ali", 5);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].email, "alice@example.org");
        assert_eq!(hits[0].count, 2);
        assert_eq!(hits[1].email, "mal@ali.org");
    }

    #[test]
    fn token_completion_and_persistence_round_trip() {
        let mut cache = ContactCache::new();
        cache.observe("Ada Lovelace", "ada@analytical.org", 12345);
        let tok = active_token("bob@x.org, ad");
        assert_eq!(tok, "ad");
        let hits = cache.suggest(tok, 4);
        assert_eq!(apply_suggestion("bob@x.org, ad", hits[0]), "bob@x.org, Ada Lovelace <ada@analytical.org>, ");

        let saved = cache.to_text();
        let loaded = ContactCache::parse(&saved);
        assert_eq!(loaded, cache);
    }
}
