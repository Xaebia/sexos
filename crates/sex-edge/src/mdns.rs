// SPDX-License-Identifier: GPL-3.0-only
//! mDNS (RFC 6762) & DNS-SD (RFC 6763) Responder for `*.zima.lan` LAN service discovery.
//!
//! Pure `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]`) implementation built directly on top
//! of `sex-edge`'s RFC 1035 wire encoder/decoder ([`crate::dns::DnsMessage`]):
//! - Advertises `*.zima.lan` services (`_http._tcp`, `_smb._tcp`, `_s3._tcp`, `_sexos-ops._tcp`)
//!   and custom instances with PTR, SRV, TXT (`key=value`), A, and AAAA records.
//! - Answers `_services._dns-sd._udp.<domain>` meta-queries, service browse PTR queries,
//!   instance SRV/TXT queries, and host A/AAAA queries.
//! - Supports RFC 6762 §5.4 `QU` (unicast-response) bit, §7.1 known-answer suppression,
//!   §10.1 goodbye packets (TTL=0), and §10.2 cache-flush class bit (`0x8001`).

use crate::dns::{
    DnsError, DnsHeader, DnsMessage, DnsRecord, RData, Rcode, RecordClass, RecordType,
};
use crate::util::normalize_domain;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

/// RFC 6762 IPv4 link-local multicast address (`224.0.0.251`).
pub const MDNS_MULTICAST_V4: [u8; 4] = [224, 0, 0, 251];
/// RFC 6762 IPv6 link-local multicast address (`ff02::fb`).
pub const MDNS_MULTICAST_V6: [u8; 16] = [
    0xff, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xfb,
];
/// Standard mDNS UDP port (5353).
pub const MDNS_PORT: u16 = 5353;

/// Default local LAN domain advertised by `sex-edge`.
pub const DEFAULT_MDNS_DOMAIN: &str = "zima.lan";

/// DNS-SD meta-query prefix (RFC 6763 §9).
pub const DNS_SD_META_PREFIX: &str = "_services._dns-sd._udp";

/// Standard service type constants for SexOS Server Edition (`*.zima.lan`).
pub const SVC_HTTP: &str = "_http._tcp";
pub const SVC_SMB: &str = "_smb._tcp";
pub const SVC_S3: &str = "_s3._tcp";
pub const SVC_SEXOS_OPS: &str = "_sexos-ops._tcp";

/// Default TTL for unique host/SRV records (RFC 6762 §10: 120 seconds).
pub const DEFAULT_HOST_TTL: u32 = 120;
/// Default TTL for shared PTR/TXT records (RFC 6762 §10: 4500 seconds).
pub const DEFAULT_SERVICE_TTL: u32 = 4500;

/// RFC 6762 §10.2 `IN` class with cache-flush bit (`0x8001`).
const CLASS_IN_CACHE_FLUSH: RecordClass = RecordClass::Other(0x8001);

/// A single DNS-SD advertised service instance (e.g. `zima-edge._http._tcp.zima.lan`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MdnsService {
    /// Human-readable instance label (e.g. `"zima-edge"`).
    pub instance_name: String,
    /// Service type (e.g. `"_http._tcp"`, `"_smb._tcp"`, `"_s3._tcp"`, `"_sexos-ops._tcp"`).
    pub service_type: String,
    /// Domain suffix (e.g. `"zima.lan"`).
    pub domain: String,
    /// Target hostname serving this instance (e.g. `"zima.zima.lan"`).
    pub host_target: String,
    pub port: u16,
    pub priority: u16,
    pub weight: u16,
    pub ipv4: Option<[u8; 4]>,
    pub ipv6: Option<[u8; 16]>,
    /// RFC 6763 §6 TXT `key=value` metadata pairs.
    pub txt_kv: Vec<(String, String)>,
    pub service_ttl: u32,
    pub host_ttl: u32,
}

impl MdnsService {
    /// Creates a new `MdnsService` under [`DEFAULT_MDNS_DOMAIN`] (`zima.lan`).
    pub fn new(
        instance_name: impl Into<String>,
        service_type: impl Into<String>,
        host_target: impl Into<String>,
        port: u16,
        ipv4: Option<[u8; 4]>,
    ) -> Self {
        Self {
            instance_name: normalize_domain(&instance_name.into()),
            service_type: normalize_domain(&service_type.into()),
            domain: DEFAULT_MDNS_DOMAIN.to_string(),
            host_target: normalize_domain(&host_target.into()),
            port,
            priority: 0,
            weight: 0,
            ipv4,
            ipv6: None,
            txt_kv: Vec::new(),
            service_ttl: DEFAULT_SERVICE_TTL,
            host_ttl: DEFAULT_HOST_TTL,
        }
    }

    pub fn with_txt(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.txt_kv.push((key.into(), value.into()));
        self
    }

    pub fn with_domain(mut self, domain: impl Into<String>) -> Self {
        self.domain = normalize_domain(&domain.into());
        self
    }

    pub fn with_ipv6(mut self, ipv6: [u8; 16]) -> Self {
        self.ipv6 = Some(ipv6);
        self
    }

    /// Full service browse name: `<service_type>.<domain>` (e.g. `_http._tcp.zima.lan`).
    pub fn service_fqdn(&self) -> String {
        format!("{}.{}", self.service_type, self.domain)
    }

    /// Full instance name: `<instance_name>.<service_type>.<domain>`.
    pub fn instance_fqdn(&self) -> String {
        format!(
            "{}.{}.{}",
            self.instance_name, self.service_type, self.domain
        )
    }

    fn ptr_record(&self, ttl: u32) -> DnsRecord {
        DnsRecord {
            name: self.service_fqdn(),
            rtype: RecordType::Ptr,
            rclass: RecordClass::In,
            ttl,
            rdata: RData::Ptr(self.instance_fqdn()),
        }
    }

    fn srv_record(&self, ttl: u32) -> DnsRecord {
        DnsRecord {
            name: self.instance_fqdn(),
            rtype: RecordType::Srv,
            rclass: CLASS_IN_CACHE_FLUSH,
            ttl,
            rdata: RData::Srv {
                priority: self.priority,
                weight: self.weight,
                port: self.port,
                target: self.host_target.clone(),
            },
        }
    }

    fn txt_record(&self, ttl: u32) -> DnsRecord {
        let chunks: Vec<Vec<u8>> = if self.txt_kv.is_empty() {
            vec![Vec::new()]
        } else {
            self.txt_kv
                .iter()
                .map(|(k, v)| {
                    if v.is_empty() {
                        k.as_bytes().to_vec()
                    } else {
                        format!("{k}={v}").into_bytes()
                    }
                })
                .collect()
        };
        DnsRecord {
            name: self.instance_fqdn(),
            rtype: RecordType::Txt,
            rclass: CLASS_IN_CACHE_FLUSH,
            ttl,
            rdata: RData::Txt(chunks),
        }
    }

    fn host_records(&self, ttl: u32) -> Vec<DnsRecord> {
        let mut recs = Vec::new();
        if let Some(ip4) = self.ipv4 {
            recs.push(DnsRecord {
                name: self.host_target.clone(),
                rtype: RecordType::A,
                rclass: CLASS_IN_CACHE_FLUSH,
                ttl,
                rdata: RData::A(ip4),
            });
        }
        if let Some(ip6) = self.ipv6 {
            recs.push(DnsRecord {
                name: self.host_target.clone(),
                rtype: RecordType::Aaaa,
                rclass: CLASS_IN_CACHE_FLUSH,
                ttl,
                rdata: RData::Aaaa(ip6),
            });
        }
        recs
    }
}

/// Host address entry registered directly on [`MdnsResponder`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MdnsHostEntry {
    pub hostname: String,
    pub ipv4: Option<[u8; 4]>,
    pub ipv6: Option<[u8; 16]>,
    pub ttl: u32,
}

/// Encoded mDNS response packet with unicast/multicast routing hint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MdnsResponse {
    /// RFC 1035/6762 encoded wire packet.
    pub wire: Vec<u8>,
    /// `true` if the query requested a unicast reply (`QU` bit set or legacy non-zero ID).
    pub unicast_reply: bool,
    pub answer_count: usize,
    pub additional_count: usize,
}

/// RFC 6762 / RFC 6763 mDNS & DNS-SD Responder for `*.zima.lan`.
#[derive(Clone, Debug, Default)]
pub struct MdnsResponder {
    pub domain: String,
    services: Vec<MdnsService>,
    hosts: BTreeMap<String, MdnsHostEntry>,
}

impl MdnsResponder {
    pub fn new(domain: impl Into<String>) -> Self {
        Self {
            domain: normalize_domain(&domain.into()),
            services: Vec::new(),
            hosts: BTreeMap::new(),
        }
    }

    /// Creates a responder pre-populated with SexOS `*.zima.lan` core services:
    /// `_http._tcp`, `_smb._tcp`, `_s3._tcp`, and `_sexos-ops._tcp`.
    pub fn with_zima_defaults(ipv4: [u8; 4]) -> Self {
        let mut r = Self::new(DEFAULT_MDNS_DOMAIN);
        r.register_host("zima.zima.lan", Some(ipv4), None, DEFAULT_HOST_TTL);
        r.register_host("edge.zima.lan", Some(ipv4), None, DEFAULT_HOST_TTL);
        r.register_service(
            MdnsService::new("zima-edge", SVC_HTTP, "edge.zima.lan", 80, Some(ipv4))
                .with_txt("path", "/")
                .with_txt("engine", "sex-edge"),
        );
        r.register_service(
            MdnsService::new("zima-files", SVC_SMB, "zima.zima.lan", 445, Some(ipv4))
                .with_txt("share", "media")
                .with_txt("proto", "smb3"),
        );
        r.register_service(
            MdnsService::new("zima-s3", SVC_S3, "zima.zima.lan", 9000, Some(ipv4))
                .with_txt("api", "s3v4")
                .with_txt("engine", "sex-storage"),
        );
        r.register_service(
            MdnsService::new("zima-ops", SVC_SEXOS_OPS, "zima.zima.lan", 8082, Some(ipv4))
                .with_txt("role", "edge-admin")
                .with_txt("sso", "passport.xirtus.com"),
        );
        r
    }

    /// Registers or replaces a DNS-SD service instance (matched by `instance_fqdn()`).
    pub fn register_service(&mut self, mut svc: MdnsService) {
        svc.instance_name = normalize_domain(&svc.instance_name);
        svc.service_type = normalize_domain(&svc.service_type);
        svc.domain = normalize_domain(&svc.domain);
        svc.host_target = normalize_domain(&svc.host_target);

        if svc.ipv4.is_some() || svc.ipv6.is_some() {
            self.hosts
                .entry(svc.host_target.clone())
                .or_insert(MdnsHostEntry {
                    hostname: svc.host_target.clone(),
                    ipv4: svc.ipv4,
                    ipv6: svc.ipv6,
                    ttl: svc.host_ttl,
                });
        }

        let fqdn = svc.instance_fqdn();
        if let Some(existing) = self.services.iter_mut().find(|s| s.instance_fqdn() == fqdn) {
            *existing = svc;
        } else {
            self.services.push(svc);
        }
    }

    pub fn unregister_service(&mut self, instance_name: &str, service_type: &str) -> bool {
        let inst = normalize_domain(instance_name);
        let stype = normalize_domain(service_type);
        let before = self.services.len();
        self.services
            .retain(|s| !(s.instance_name == inst && s.service_type == stype));
        self.services.len() < before
    }

    pub fn register_host(
        &mut self,
        hostname: &str,
        ipv4: Option<[u8; 4]>,
        ipv6: Option<[u8; 16]>,
        ttl: u32,
    ) {
        let host = normalize_domain(hostname);
        self.hosts.insert(
            host.clone(),
            MdnsHostEntry {
                hostname: host,
                ipv4,
                ipv6,
                ttl,
            },
        );
    }

    pub fn services(&self) -> &[MdnsService] {
        &self.services
    }

    /// Handles an incoming mDNS wire query packet.
    pub fn handle_query(&self, wire: &[u8]) -> Result<Option<MdnsResponse>, DnsError> {
        let req = DnsMessage::decode(wire)?;
        if req.header.qr || req.questions.is_empty() {
            return Ok(None);
        }

        let mut unicast_reply = req.header.id != 0;
        let mut answers: Vec<DnsRecord> = Vec::new();
        let mut additionals: Vec<DnsRecord> = Vec::new();
        let meta_name = format!("{DNS_SD_META_PREFIX}.{}", self.domain);

        for q in &req.questions {
            let raw_class = q.qclass.to_u16();
            if (raw_class & 0x8000) != 0 {
                unicast_reply = true;
            }
            let base_class = raw_class & 0x7fff;
            if base_class != 1 && base_class != 255 {
                continue;
            }

            let qname = normalize_domain(&q.name);

            if qname == meta_name && matches!(q.qtype, RecordType::Ptr | RecordType::Any) {
                let mut seen_types = BTreeSet::new();
                for svc in &self.services {
                    let sfqdn = svc.service_fqdn();
                    if seen_types.insert(sfqdn.clone()) {
                        push_unique(
                            &mut answers,
                            DnsRecord {
                                name: meta_name.clone(),
                                rtype: RecordType::Ptr,
                                rclass: RecordClass::In,
                                ttl: svc.service_ttl,
                                rdata: RData::Ptr(sfqdn),
                            },
                        );
                    }
                }
                continue;
            }

            if matches!(q.qtype, RecordType::Ptr | RecordType::Any) {
                for svc in &self.services {
                    if svc.service_fqdn() == qname {
                        push_unique(&mut answers, svc.ptr_record(svc.service_ttl));
                        push_unique(&mut additionals, svc.srv_record(svc.host_ttl));
                        push_unique(&mut additionals, svc.txt_record(svc.service_ttl));
                        for hr in svc.host_records(svc.host_ttl) {
                            push_unique(&mut additionals, hr);
                        }
                    }
                }
            }

            for svc in &self.services {
                if svc.instance_fqdn() == qname {
                    if matches!(q.qtype, RecordType::Srv | RecordType::Any) {
                        push_unique(&mut answers, svc.srv_record(svc.host_ttl));
                        for hr in svc.host_records(svc.host_ttl) {
                            push_unique(&mut additionals, hr);
                        }
                    }
                    if matches!(q.qtype, RecordType::Txt | RecordType::Any) {
                        push_unique(&mut answers, svc.txt_record(svc.service_ttl));
                    }
                }
            }

            if let Some(host) = self.hosts.get(&qname) {
                if matches!(q.qtype, RecordType::A | RecordType::Any) {
                    if let Some(ip4) = host.ipv4 {
                        push_unique(
                            &mut answers,
                            DnsRecord {
                                name: host.hostname.clone(),
                                rtype: RecordType::A,
                                rclass: CLASS_IN_CACHE_FLUSH,
                                ttl: host.ttl,
                                rdata: RData::A(ip4),
                            },
                        );
                    }
                }
                if matches!(q.qtype, RecordType::Aaaa | RecordType::Any) {
                    if let Some(ip6) = host.ipv6 {
                        push_unique(
                            &mut answers,
                            DnsRecord {
                                name: host.hostname.clone(),
                                rtype: RecordType::Aaaa,
                                rclass: CLASS_IN_CACHE_FLUSH,
                                ttl: host.ttl,
                                rdata: RData::Aaaa(ip6),
                            },
                        );
                    }
                }
            }
        }

        if !req.answers.is_empty() {
            answers.retain(|ans| !is_known_answer(ans, &req.answers));
        }

        if answers.is_empty() {
            return Ok(None);
        }

        additionals.retain(|add| {
            !answers
                .iter()
                .any(|a| a.name == add.name && a.rtype == add.rtype && a.rdata == add.rdata)
        });

        let response_msg = DnsMessage {
            header: DnsHeader {
                id: if unicast_reply { req.header.id } else { 0 },
                qr: true,
                opcode: 0,
                aa: true,
                tc: false,
                rd: false,
                ra: false,
                rcode: Rcode::NoError,
            },
            questions: if unicast_reply && req.header.id != 0 {
                req.questions
            } else {
                Vec::new()
            },
            answers,
            authorities: Vec::new(),
            additionals,
        };

        let answer_count = response_msg.answers.len();
        let additional_count = response_msg.additionals.len();
        let wire = response_msg.encode()?;

        Ok(Some(MdnsResponse {
            wire,
            unicast_reply,
            answer_count,
            additional_count,
        }))
    }

    /// Builds an unsolicited RFC 6762 multicast announcement packet for all registered services & hosts.
    pub fn build_announcement(&self) -> Result<Vec<u8>, DnsError> {
        let mut answers = Vec::new();
        for svc in &self.services {
            push_unique(&mut answers, svc.ptr_record(svc.service_ttl));
            push_unique(&mut answers, svc.srv_record(svc.host_ttl));
            push_unique(&mut answers, svc.txt_record(svc.service_ttl));
            for hr in svc.host_records(svc.host_ttl) {
                push_unique(&mut answers, hr);
            }
        }
        for host in self.hosts.values() {
            if let Some(ip4) = host.ipv4 {
                push_unique(
                    &mut answers,
                    DnsRecord {
                        name: host.hostname.clone(),
                        rtype: RecordType::A,
                        rclass: CLASS_IN_CACHE_FLUSH,
                        ttl: host.ttl,
                        rdata: RData::A(ip4),
                    },
                );
            }
            if let Some(ip6) = host.ipv6 {
                push_unique(
                    &mut answers,
                    DnsRecord {
                        name: host.hostname.clone(),
                        rtype: RecordType::Aaaa,
                        rclass: CLASS_IN_CACHE_FLUSH,
                        ttl: host.ttl,
                        rdata: RData::Aaaa(ip6),
                    },
                );
            }
        }

        let msg = DnsMessage {
            header: DnsHeader {
                id: 0,
                qr: true,
                opcode: 0,
                aa: true,
                tc: false,
                rd: false,
                ra: false,
                rcode: Rcode::NoError,
            },
            questions: Vec::new(),
            answers,
            authorities: Vec::new(),
            additionals: Vec::new(),
        };
        msg.encode()
    }

    /// Builds an RFC 6762 §10.1 goodbye packet (`TTL = 0`) for a departing service instance.
    pub fn build_goodbye(
        &self,
        instance_name: &str,
        service_type: &str,
    ) -> Result<Option<Vec<u8>>, DnsError> {
        let inst = normalize_domain(instance_name);
        let stype = normalize_domain(service_type);
        let Some(svc) = self
            .services
            .iter()
            .find(|s| s.instance_name == inst && s.service_type == stype)
        else {
            return Ok(None);
        };

        let msg = DnsMessage {
            header: DnsHeader {
                id: 0,
                qr: true,
                opcode: 0,
                aa: true,
                tc: false,
                rd: false,
                ra: false,
                rcode: Rcode::NoError,
            },
            questions: Vec::new(),
            answers: vec![svc.ptr_record(0), svc.srv_record(0), svc.txt_record(0)],
            authorities: Vec::new(),
            additionals: Vec::new(),
        };
        Ok(Some(msg.encode()?))
    }
}

fn push_unique(list: &mut Vec<DnsRecord>, rec: DnsRecord) {
    if !list
        .iter()
        .any(|r| r.name == rec.name && r.rtype == rec.rtype && r.rdata == rec.rdata)
    {
        list.push(rec);
    }
}

fn is_known_answer(candidate: &DnsRecord, known: &[DnsRecord]) -> bool {
    known.iter().any(|k| {
        k.name == candidate.name
            && k.rtype == candidate.rtype
            && k.rdata == candidate.rdata
            && k.ttl >= candidate.ttl / 2
    })
}
