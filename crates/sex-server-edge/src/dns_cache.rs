// SPDX-License-Identifier: GPL-3.0-only
//! Bounded authoritative local DNS zone & TTL cache resolver (`DnsEdgeResolver`).
//!
//! Supports `A`, `AAAA`, `CNAME`, and `TXT` records, bounded cache eviction with
//! automatic TTL expiry, DNS rebinding protection for external resolutions, and
//! CNAME chain loop bounding (`<= 8` hops).

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::{String, ToString};
use alloc::vec::Vec;

/// Maximum number of CNAME hops permitted before aborting resolution.
pub const MAX_CNAME_HOPS: usize = 8;

/// Supported DNS record types.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DnsRecordType {
    A,
    AAAA,
    CNAME,
    TXT,
}

/// DNS resource record payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DnsRecordData {
    A([u8; 4]),
    AAAA([u8; 16]),
    CNAME(String),
    TXT(String),
}

impl DnsRecordData {
    /// Returns the corresponding [`DnsRecordType`].
    #[must_use]
    pub const fn record_type(&self) -> DnsRecordType {
        match self {
            Self::A(_) => DnsRecordType::A,
            Self::AAAA(_) => DnsRecordType::AAAA,
            Self::CNAME(_) => DnsRecordType::CNAME,
            Self::TXT(_) => DnsRecordType::TXT,
        }
    }
}

/// A DNS resource record with normalized domain name, TTL, and payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DnsRecord {
    pub name: String,
    pub ttl_secs: u32,
    pub data: DnsRecordData,
}

/// Address blocked by DNS rebinding protection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockedAddress {
    V4([u8; 4]),
    V6([u8; 16]),
}

/// Errors produced by [`DnsEdgeResolver`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DnsError {
    /// Domain name is empty or syntactically invalid.
    InvalidDomain,
    /// No matching non-expired record exists in local zones or cache.
    NotFound,
    /// External domain resolved to a private/loopback/link-local address without allowlisting.
    RebindingBlocked {
        domain: String,
        address: BlockedAddress,
    },
    /// CNAME chain formed a cycle or exceeded [`MAX_CNAME_HOPS`].
    CnameLoopDetected { hops: usize },
}

#[derive(Clone, Debug)]
struct CacheEntry {
    records: Vec<DnsRecordData>,
    expires_at_unix: u64,
    inserted_at_unix: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecordOrigin {
    LocalZone,
    ExternalCache,
}

/// Authoritative local zone + bounded TTL cache DNS resolver with rebinding protection.
#[derive(Clone, Debug)]
pub struct DnsEdgeResolver {
    local_zones: BTreeMap<(String, DnsRecordType), Vec<DnsRecordData>>,
    cache: BTreeMap<(String, DnsRecordType), CacheEntry>,
    max_cache_entries: usize,
    rebinding_allowlist: BTreeSet<String>,
}

impl DnsEdgeResolver {
    /// Creates a resolver with a bounded cache holding at most `max_cache_entries` entries.
    #[must_use]
    pub fn new(max_cache_entries: usize) -> Self {
        Self {
            local_zones: BTreeMap::new(),
            cache: BTreeMap::new(),
            max_cache_entries: max_cache_entries.max(1),
            rebinding_allowlist: BTreeSet::new(),
        }
    }

    /// Adds an authoritative local zone record (`A`, `AAAA`, `CNAME`, or `TXT`).
    ///
    /// Local zone records are trusted and may resolve to private or loopback addresses.
    pub fn add_local_record(&mut self, name: &str, data: DnsRecordData) -> Result<(), DnsError> {
        let norm = normalize_dns_name(name)?;
        let data = normalize_record_data(data)?;
        let rtype = data.record_type();
        self.local_zones.entry((norm, rtype)).or_default().push(data);
        Ok(())
    }

    /// Explicitly allowlists an external domain to resolve to private/loopback addresses.
    pub fn allowlist_rebinding_domain(&mut self, domain: &str) -> Result<(), DnsError> {
        let norm = normalize_dns_name(domain)?;
        self.rebinding_allowlist.insert(norm);
        Ok(())
    }

    /// Inserts an external upstream record set into the bounded TTL cache.
    pub fn cache_external_records(
        &mut self,
        name: &str,
        records: Vec<DnsRecordData>,
        ttl_secs: u32,
        now_unix: u64,
    ) -> Result<(), DnsError> {
        let norm = normalize_dns_name(name)?;
        if records.is_empty() || ttl_secs == 0 {
            return Ok(());
        }

        let mut normalized = Vec::with_capacity(records.len());
        let expected_type = records[0].record_type();
        for rec in records {
            if rec.record_type() != expected_type {
                return Err(DnsError::InvalidDomain);
            }
            normalized.push(normalize_record_data(rec)?);
        }

        self.purge_expired(now_unix);

        let key = (norm, expected_type);
        if !self.cache.contains_key(&key) && self.cache.len() >= self.max_cache_entries {
            self.evict_one();
        }

        self.cache.insert(
            key,
            CacheEntry {
                records: normalized,
                expires_at_unix: now_unix.saturating_add(u64::from(ttl_secs)),
                inserted_at_unix: now_unix,
            },
        );
        Ok(())
    }

    /// Purges all cache entries whose TTL has expired at `now_unix`, returning the count removed.
    pub fn purge_expired(&mut self, now_unix: u64) -> usize {
        let expired_keys: Vec<(String, DnsRecordType)> = self
            .cache
            .iter()
            .filter(|(_, entry)| entry.expires_at_unix <= now_unix)
            .map(|(k, _)| k.clone())
            .collect();
        let count = expired_keys.len();
        for key in expired_keys {
            self.cache.remove(&key);
        }
        count
    }

    /// Returns the number of entries currently stored in the bounded cache.
    #[must_use]
    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }

    /// Resolves `(domain, qtype)` at `now_unix`, checking authoritative local zones first,
    /// then the TTL cache, following CNAMEs up to [`MAX_CNAME_HOPS`] (8) hops, and enforcing
    /// DNS rebinding protection on external answers.
    pub fn resolve(
        &mut self,
        domain: &str,
        qtype: DnsRecordType,
        now_unix: u64,
    ) -> Result<Vec<DnsRecordData>, DnsError> {
        let initial_domain = normalize_dns_name(domain)?;
        let mut current = initial_domain.clone();
        let mut visited = BTreeSet::new();
        visited.insert(current.clone());

        let mut hops: usize = 0;
        let mut touched_external = false;

        loop {
            if let Some((records, origin)) = self.lookup_exact(&current, qtype, now_unix) {
                if origin == RecordOrigin::ExternalCache {
                    touched_external = true;
                }
                if touched_external
                    && !self.rebinding_allowlist.contains(&initial_domain)
                    && !self.rebinding_allowlist.contains(&current)
                {
                    check_rebinding(&initial_domain, &records)?;
                }
                return Ok(records);
            }

            if qtype == DnsRecordType::CNAME {
                return Err(DnsError::NotFound);
            }

            let Some((cnames, origin)) =
                self.lookup_exact(&current, DnsRecordType::CNAME, now_unix)
            else {
                return Err(DnsError::NotFound);
            };
            if origin == RecordOrigin::ExternalCache {
                touched_external = true;
            }

            let Some(DnsRecordData::CNAME(target)) = cnames.first() else {
                return Err(DnsError::NotFound);
            };

            hops += 1;
            if hops > MAX_CNAME_HOPS || !visited.insert(target.clone()) {
                return Err(DnsError::CnameLoopDetected { hops });
            }
            current = target.clone();
        }
    }

    fn lookup_exact(
        &mut self,
        domain: &str,
        qtype: DnsRecordType,
        now_unix: u64,
    ) -> Option<(Vec<DnsRecordData>, RecordOrigin)> {
        let key = (domain.to_string(), qtype);
        if let Some(local) = self.local_zones.get(&key) {
            return Some((local.clone(), RecordOrigin::LocalZone));
        }
        if let Some(entry) = self.cache.get(&key) {
            if entry.expires_at_unix > now_unix {
                return Some((entry.records.clone(), RecordOrigin::ExternalCache));
            }
            // Lazy expiry removal.
            self.cache.remove(&key);
        }
        None
    }

    fn evict_one(&mut self) {
        let victim = self
            .cache
            .iter()
            .min_by_key(|(_, e)| (e.expires_at_unix, e.inserted_at_unix))
            .map(|(k, _)| k.clone());
        if let Some(key) = victim {
            self.cache.remove(&key);
        }
    }
}

/// Returns `true` if `ip` belongs to a loopback, RFC 1918 private, link-local,
/// or unspecified IPv4 range blocked by DNS rebinding protection.
#[must_use]
pub const fn is_rebinding_v4(ip: [u8; 4]) -> bool {
    ip[0] == 127 // 127.0.0.0/8 loopback
        || ip[0] == 10 // 10.0.0.0/8 RFC 1918
        || (ip[0] == 192 && ip[1] == 168) // 192.168.0.0/16 RFC 1918
        || (ip[0] == 169 && ip[1] == 254) // 169.254.0.0/16 link-local
        || (ip[0] == 172 && ip[1] >= 16 && ip[1] <= 31) // 172.16.0.0/12 RFC 1918
        || ip[0] == 0 // 0.0.0.0/8 unspecified
}

/// Returns `true` if `ip` is IPv6 loopback, unspecified, link-local, ULA,
/// or an IPv4-mapped private address.
#[must_use]
pub const fn is_rebinding_v6(ip: [u8; 16]) -> bool {
    let is_loopback = ip[0] == 0
        && ip[1] == 0
        && ip[2] == 0
        && ip[3] == 0
        && ip[4] == 0
        && ip[5] == 0
        && ip[6] == 0
        && ip[7] == 0
        && ip[8] == 0
        && ip[9] == 0
        && ip[10] == 0
        && ip[11] == 0
        && ip[12] == 0
        && ip[13] == 0
        && ip[14] == 0
        && ip[15] == 1;
    let is_unspecified = ip[0] == 0
        && ip[1] == 0
        && ip[2] == 0
        && ip[3] == 0
        && ip[4] == 0
        && ip[5] == 0
        && ip[6] == 0
        && ip[7] == 0
        && ip[8] == 0
        && ip[9] == 0
        && ip[10] == 0
        && ip[11] == 0
        && ip[12] == 0
        && ip[13] == 0
        && ip[14] == 0
        && ip[15] == 0;
    let is_link_local = ip[0] == 0xfe && (ip[1] & 0xc0) == 0x80;
    let is_ula = (ip[0] & 0xfe) == 0xfc;
    let is_v4_mapped_private = ip[0] == 0
        && ip[1] == 0
        && ip[2] == 0
        && ip[3] == 0
        && ip[4] == 0
        && ip[5] == 0
        && ip[6] == 0
        && ip[7] == 0
        && ip[8] == 0
        && ip[9] == 0
        && ip[10] == 0xff
        && ip[11] == 0xff
        && is_rebinding_v4([ip[12], ip[13], ip[14], ip[15]]);

    is_loopback || is_unspecified || is_link_local || is_ula || is_v4_mapped_private
}

fn check_rebinding(domain: &str, records: &[DnsRecordData]) -> Result<(), DnsError> {
    for rec in records {
        match *rec {
            DnsRecordData::A(ip) if is_rebinding_v4(ip) => {
                return Err(DnsError::RebindingBlocked {
                    domain: domain.to_string(),
                    address: BlockedAddress::V4(ip),
                });
            }
            DnsRecordData::AAAA(ip) if is_rebinding_v6(ip) => {
                return Err(DnsError::RebindingBlocked {
                    domain: domain.to_string(),
                    address: BlockedAddress::V6(ip),
                });
            }
            _ => {}
        }
    }
    Ok(())
}

fn normalize_record_data(data: DnsRecordData) -> Result<DnsRecordData, DnsError> {
    match data {
        DnsRecordData::CNAME(target) => Ok(DnsRecordData::CNAME(normalize_dns_name(&target)?)),
        other => Ok(other),
    }
}

fn normalize_dns_name(raw: &str) -> Result<String, DnsError> {
    let trimmed = raw.trim().trim_end_matches('.');
    if trimmed.is_empty() || trimmed.len() > 253 {
        return Err(DnsError::InvalidDomain);
    }
    let lowered = trimmed.to_ascii_lowercase();
    if lowered.starts_with('.') || lowered.contains("..") {
        return Err(DnsError::InvalidDomain);
    }
    for label in lowered.split('.') {
        if label.is_empty()
            || label.len() > 63
            || !label.bytes().all(|b| {
                b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_'
            })
        {
            return Err(DnsError::InvalidDomain);
        }
    }
    Ok(lowered)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn authoritative_local_zone_supports_a_aaaa_cname_txt_and_private_ips() {
        let mut dns = DnsEdgeResolver::new(64);
        dns.add_local_record("db.local", DnsRecordData::A([10, 0, 0, 5]))
            .unwrap();
        dns.add_local_record(
            "db.local",
            DnsRecordData::AAAA([0xfd, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5]),
        )
        .unwrap();
        dns.add_local_record(
            "primary.local",
            DnsRecordData::CNAME("db.local.".to_string()),
        )
        .unwrap();
        dns.add_local_record(
            "_acme-challenge.db.local",
            DnsRecordData::TXT("verify-token-123".to_string()),
        )
        .unwrap();

        assert_eq!(
            dns.resolve("DB.LOCAL.", DnsRecordType::A, 100).unwrap(),
            vec![DnsRecordData::A([10, 0, 0, 5])]
        );
        assert_eq!(
            dns.resolve("primary.local", DnsRecordType::A, 100).unwrap(),
            vec![DnsRecordData::A([10, 0, 0, 5])]
        );
        assert_eq!(
            dns.resolve("_acme-challenge.db.local", DnsRecordType::TXT, 100)
                .unwrap(),
            vec![DnsRecordData::TXT("verify-token-123".to_string())]
        );
    }

    #[test]
    fn ttl_cache_automatic_expiry_and_bounded_eviction() {
        let mut dns = DnsEdgeResolver::new(2);

        dns.cache_external_records("a.example", vec![DnsRecordData::A([93, 184, 216, 34])], 30, 1000)
            .unwrap();
        dns.cache_external_records("b.example", vec![DnsRecordData::A([93, 184, 216, 35])], 60, 1000)
            .unwrap();
        assert_eq!(dns.cache_len(), 2);

        // Alive at t=1029
        assert_eq!(
            dns.resolve("a.example", DnsRecordType::A, 1029).unwrap(),
            vec![DnsRecordData::A([93, 184, 216, 34])]
        );

        // Expired at t=1030 (lazy eviction on resolve)
        assert_eq!(
            dns.resolve("a.example", DnsRecordType::A, 1030),
            Err(DnsError::NotFound)
        );
        assert_eq!(dns.cache_len(), 1);

        // Inserting two more entries into capacity-2 cache evicts soonest-expiring entry
        dns.cache_external_records("c.example", vec![DnsRecordData::A([1, 1, 1, 1])], 120, 1030)
            .unwrap();
        dns.cache_external_records("d.example", vec![DnsRecordData::A([8, 8, 8, 8])], 120, 1031)
            .unwrap();
        assert_eq!(dns.cache_len(), 2);
        // b.example expired soonest (1060 vs 1150/1151), so it was evicted
        assert_eq!(
            dns.resolve("b.example", DnsRecordType::A, 1035),
            Err(DnsError::NotFound)
        );
        assert!(dns.resolve("d.example", DnsRecordType::A, 1035).is_ok());
    }

    #[test]
    fn dns_rebinding_blocks_private_and_loopback_ranges() {
        let mut dns = DnsEdgeResolver::new(32);

        let blocked_ips = [
            ("loop.evil", [127, 0, 0, 1]),
            ("ten.evil", [10, 1, 2, 3]),
            ("lan.evil", [192, 168, 1, 10]),
            ("meta.evil", [169, 254, 169, 254]),
        ];

        for (host, ip) in blocked_ips {
            dns.cache_external_records(host, vec![DnsRecordData::A(ip)], 300, 100)
                .unwrap();
            assert_eq!(
                dns.resolve(host, DnsRecordType::A, 105),
                Err(DnsError::RebindingBlocked {
                    domain: host.to_string(),
                    address: BlockedAddress::V4(ip),
                })
            );
        }

        // Public IP resolves normally
        dns.cache_external_records("ok.example", vec![DnsRecordData::A([93, 184, 216, 34])], 300, 100)
            .unwrap();
        assert_eq!(
            dns.resolve("ok.example", DnsRecordType::A, 105).unwrap(),
            vec![DnsRecordData::A([93, 184, 216, 34])]
        );
    }

    #[test]
    fn dns_rebinding_allows_explicitly_allowlisted_domain() {
        let mut dns = DnsEdgeResolver::new(16);
        dns.cache_external_records(
            "dev.corp.example",
            vec![DnsRecordData::A([192, 168, 10, 42])],
            300,
            100,
        )
        .unwrap();

        // Blocked before allowlisting
        assert!(matches!(
            dns.resolve("dev.corp.example", DnsRecordType::A, 110),
            Err(DnsError::RebindingBlocked { .. })
        ));

        // Permitted after allowlisting
        dns.allowlist_rebinding_domain("dev.corp.example").unwrap();
        assert_eq!(
            dns.resolve("dev.corp.example", DnsRecordType::A, 110).unwrap(),
            vec![DnsRecordData::A([192, 168, 10, 42])]
        );
    }

    #[test]
    fn cname_chain_up_to_8_hops_succeeds_and_9_hops_aborts() {
        let mut dns = DnsEdgeResolver::new(32);

        // Chain c0 -> c1 -> ... -> c8 -> A (8 hops)
        for i in 0..8 {
            let from = alloc::format!("c{i}.example");
            let to = alloc::format!("c{}.example", i + 1);
            dns.cache_external_records(&from, vec![DnsRecordData::CNAME(to)], 300, 100)
                .unwrap();
        }
        dns.cache_external_records(
            "c8.example",
            vec![DnsRecordData::A([203, 0, 113, 8])],
            300,
            100,
        )
        .unwrap();

        assert_eq!(
            dns.resolve("c0.example", DnsRecordType::A, 105).unwrap(),
            vec![DnsRecordData::A([203, 0, 113, 8])]
        );

        // Add a 9th hop: c_start -> c0 (total 9 hops > MAX_CNAME_HOPS)
        dns.cache_external_records(
            "cstart.example",
            vec![DnsRecordData::CNAME("c0.example".to_string())],
            300,
            100,
        )
        .unwrap();
        assert_eq!(
            dns.resolve("cstart.example", DnsRecordType::A, 105),
            Err(DnsError::CnameLoopDetected { hops: 9 })
        );
    }

    #[test]
    fn cname_cycle_detected_immediately() {
        let mut dns = DnsEdgeResolver::new(16);
        dns.cache_external_records(
            "a.loop",
            vec![DnsRecordData::CNAME("b.loop".to_string())],
            300,
            100,
        )
        .unwrap();
        dns.cache_external_records(
            "b.loop",
            vec![DnsRecordData::CNAME("a.loop".to_string())],
            300,
            100,
        )
        .unwrap();

        assert_eq!(
            dns.resolve("a.loop", DnsRecordType::A, 110),
            Err(DnsError::CnameLoopDetected { hops: 2 })
        );
    }

    #[test]
    fn ipv6_rebinding_blocks_loopback_and_v4_mapped_private() {
        let mut dns = DnsEdgeResolver::new(16);
        let loopback = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        let v4_mapped_meta = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 169, 254, 169, 254];

        dns.cache_external_records("v6loop.evil", vec![DnsRecordData::AAAA(loopback)], 60, 100)
            .unwrap();
        dns.cache_external_records(
            "v4map.evil",
            vec![DnsRecordData::AAAA(v4_mapped_meta)],
            60,
            100,
        )
        .unwrap();

        assert_eq!(
            dns.resolve("v6loop.evil", DnsRecordType::AAAA, 110),
            Err(DnsError::RebindingBlocked {
                domain: "v6loop.evil".to_string(),
                address: BlockedAddress::V6(loopback),
            })
        );
        assert_eq!(
            dns.resolve("v4map.evil", DnsRecordType::AAAA, 110),
            Err(DnsError::RebindingBlocked {
                domain: "v4map.evil".to_string(),
                address: BlockedAddress::V6(v4_mapped_meta),
            })
        );
    }
}
