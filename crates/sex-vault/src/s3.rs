// SPDX-License-Identifier: GPL-3.0-only
//! S3-Compatible Object Gateway (MinIO Replacement) for SexOS `sex-vault`.
//!
//! Provides:
//! - Zero-SDK AWS Signature V4 (`AWS4-HMAC-SHA256`) canonical-request builder,
//!   `Authorization` header parser, signer, and constant-time verifier.
//! - Pluggable [`ObjectStorage`] backend trait (intended for `SEXFS2` / `servers/sexfiles`
//!   CoW blobs in production) plus [`MemoryStorage`] for deterministic host testing.
//! - Full bucket, object (with RFC 7233 byte-range `GET`), `ListObjectsV2`
//!   (prefix/delimiter/continuation-token), and Multipart Upload lifecycle.
//! - Standard S3 XML serializers for responses and errors.

use crate::util::{constant_time_eq, hex_encode, hmac_sha256, sha256_hex, uri_decode, uri_encode};
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;
use sex_dav::xml;

/// S3 error variants mapped to standard S3 error codes and HTTP status codes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum S3Error {
    InvalidBucketName,
    BucketAlreadyExists,
    BucketNotEmpty,
    NoSuchBucket,
    NoSuchKey,
    NoSuchUpload,
    InvalidPart,
    InvalidPartOrder,
    InvalidRange,
    InvalidAuthHeader,
    AccessDenied,
    SignatureDoesNotMatch,
    PayloadHashMismatch,
    Internal(String),
}

impl S3Error {
    pub fn http_status(&self) -> u16 {
        match self {
            S3Error::InvalidBucketName | S3Error::InvalidPart | S3Error::InvalidPartOrder => 400,
            S3Error::InvalidAuthHeader
            | S3Error::AccessDenied
            | S3Error::SignatureDoesNotMatch
            | S3Error::PayloadHashMismatch => 403,
            S3Error::NoSuchBucket | S3Error::NoSuchKey | S3Error::NoSuchUpload => 404,
            S3Error::BucketAlreadyExists | S3Error::BucketNotEmpty => 409,
            S3Error::InvalidRange => 416,
            S3Error::Internal(_) => 500,
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            S3Error::InvalidBucketName => "InvalidBucketName",
            S3Error::BucketAlreadyExists => "BucketAlreadyExists",
            S3Error::BucketNotEmpty => "BucketNotEmpty",
            S3Error::NoSuchBucket => "NoSuchBucket",
            S3Error::NoSuchKey => "NoSuchKey",
            S3Error::NoSuchUpload => "NoSuchUpload",
            S3Error::InvalidPart => "InvalidPart",
            S3Error::InvalidPartOrder => "InvalidPartOrder",
            S3Error::InvalidRange => "InvalidRange",
            S3Error::InvalidAuthHeader => "AuthorizationHeaderMalformed",
            S3Error::AccessDenied => "AccessDenied",
            S3Error::SignatureDoesNotMatch => "SignatureDoesNotMatch",
            S3Error::PayloadHashMismatch => "XAmzContentSHA256Mismatch",
            S3Error::Internal(_) => "InternalError",
        }
    }

    pub fn message(&self) -> &str {
        match self {
            S3Error::InvalidBucketName => "The specified bucket is not valid.",
            S3Error::BucketAlreadyExists => "The requested bucket name is not available.",
            S3Error::BucketNotEmpty => "The bucket you tried to delete is not empty.",
            S3Error::NoSuchBucket => "The specified bucket does not exist.",
            S3Error::NoSuchKey => "The specified key does not exist.",
            S3Error::NoSuchUpload => "The specified multipart upload does not exist.",
            S3Error::InvalidPart => "One or more of the specified parts could not be found or ETag mismatched.",
            S3Error::InvalidPartOrder => "The list of parts was not in ascending order.",
            S3Error::InvalidRange => "The requested range is not satisfiable.",
            S3Error::InvalidAuthHeader => "The authorization header is malformed.",
            S3Error::AccessDenied => "Access Denied.",
            S3Error::SignatureDoesNotMatch => "The request signature we calculated does not match the signature you provided.",
            S3Error::PayloadHashMismatch => "The provided x-amz-content-sha256 header does not match the payload.",
            S3Error::Internal(m) => m.as_str(),
        }
    }

    /// Render standard S3 `<Error>` XML body.
    pub fn to_xml(&self, resource: &str) -> String {
        format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<Error><Code>{}</Code><Message>{}</Message><Resource>{}</Resource></Error>",
            xml::escape(self.code()),
            xml::escape(self.message()),
            xml::escape(resource)
        )
    }
}

/// Validate an S3 bucket name (3..=63 chars, lowercase ASCII alphanumeric, `-` or `.`,
/// starting and ending with alphanumeric, no consecutive dots).
pub fn validate_bucket_name(name: &str) -> Result<(), S3Error> {
    let b = name.as_bytes();
    if b.len() < 3 || b.len() > 63 {
        return Err(S3Error::InvalidBucketName);
    }
    if !b[0].is_ascii_lowercase() && !b[0].is_ascii_digit() {
        return Err(S3Error::InvalidBucketName);
    }
    let last = b[b.len() - 1];
    if !last.is_ascii_lowercase() && !last.is_ascii_digit() {
        return Err(S3Error::InvalidBucketName);
    }
    let mut prev_dot = false;
    for &c in b {
        let ok = c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-' || c == b'.';
        if !ok {
            return Err(S3Error::InvalidBucketName);
        }
        if c == b'.' && prev_dot {
            return Err(S3Error::InvalidBucketName);
        }
        prev_dot = c == b'.';
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// AWS Signature V4 (AWS4-HMAC-SHA256)
// ---------------------------------------------------------------------------

/// Credentials for an S3 access key pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SigV4Credentials {
    pub access_key_id: String,
    pub secret_access_key: String,
    pub region: String,
    pub service: String,
}

impl SigV4Credentials {
    pub fn new(access_key_id: &str, secret_access_key: &str, region: &str) -> Self {
        Self {
            access_key_id: String::from(access_key_id),
            secret_access_key: String::from(secret_access_key),
            region: String::from(region),
            service: String::from("s3"),
        }
    }
}

/// Parsed `Authorization: AWS4-HMAC-SHA256 ...` header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthHeader {
    pub access_key: String,
    pub date: String,
    pub region: String,
    pub service: String,
    pub signed_headers: Vec<String>,
    pub signature: String,
}

/// Parse an `AWS4-HMAC-SHA256` Authorization header.
pub fn parse_authorization_header(header: &str) -> Result<AuthHeader, S3Error> {
    let rest = header
        .trim()
        .strip_prefix("AWS4-HMAC-SHA256")
        .ok_or(S3Error::InvalidAuthHeader)?
        .trim();

    let mut credential: Option<&str> = None;
    let mut signed_headers: Option<&str> = None;
    let mut signature: Option<&str> = None;

    for part in rest.split(',') {
        let part = part.trim();
        let (k, v) = part.split_once('=').ok_or(S3Error::InvalidAuthHeader)?;
        match k.trim() {
            "Credential" => credential = Some(v.trim()),
            "SignedHeaders" => signed_headers = Some(v.trim()),
            "Signature" => signature = Some(v.trim()),
            _ => {}
        }
    }

    let cred = credential.ok_or(S3Error::InvalidAuthHeader)?;
    let mut cred_parts = cred.split('/');
    let access_key = cred_parts.next().ok_or(S3Error::InvalidAuthHeader)?;
    let date = cred_parts.next().ok_or(S3Error::InvalidAuthHeader)?;
    let region = cred_parts.next().ok_or(S3Error::InvalidAuthHeader)?;
    let service = cred_parts.next().ok_or(S3Error::InvalidAuthHeader)?;
    let term = cred_parts.next().ok_or(S3Error::InvalidAuthHeader)?;
    if term != "aws4_request" || cred_parts.next().is_some() || date.len() != 8 {
        return Err(S3Error::InvalidAuthHeader);
    }

    let sh_raw = signed_headers.ok_or(S3Error::InvalidAuthHeader)?;
    let signed: Vec<String> = sh_raw
        .split(';')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect();
    if signed.is_empty() {
        return Err(S3Error::InvalidAuthHeader);
    }

    let sig = signature.ok_or(S3Error::InvalidAuthHeader)?;
    if sig.len() != 64 || !sig.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(S3Error::InvalidAuthHeader);
    }

    Ok(AuthHeader {
        access_key: String::from(access_key),
        date: String::from(date),
        region: String::from(region),
        service: String::from(service),
        signed_headers: signed,
        signature: sig.to_ascii_lowercase(),
    })
}

/// Build the SigV4 canonical query string (RFC 3986 encoded, sorted by name then value).
pub fn canonical_query_string(raw_query: &str) -> String {
    if raw_query.is_empty() {
        return String::new();
    }
    let mut pairs: Vec<(String, String)> = raw_query
        .split('&')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (k, v) = p.split_once('=').unwrap_or((p, ""));
            (
                uri_encode(&uri_decode(k), true),
                uri_encode(&uri_decode(v), true),
            )
        })
        .collect();
    pairs.sort();
    let mut out = String::new();
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            out.push('&');
        }
        out.push_str(k);
        out.push('=');
        out.push_str(v);
    }
    out
}

/// Collapse sequential internal whitespace and trim ends (per SigV4 Trimall rule).
fn collapse_ws(val: &str) -> String {
    let mut out = String::with_capacity(val.len());
    let mut in_ws = false;
    for c in val.trim().chars() {
        if c == ' ' || c == '\t' {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            out.push(c);
            in_ws = false;
        }
    }
    out
}

/// Build the SigV4 canonical request string.
pub fn canonical_request(
    method: &str,
    path: &str,
    query: &str,
    headers: &[(&str, &str)],
    signed_headers: &[String],
    payload_hash: &str,
) -> Result<String, S3Error> {
    let canon_uri = if path.is_empty() {
        String::from("/")
    } else {
        uri_encode(&uri_decode(path), false)
    };
    let canon_query = canonical_query_string(query);

    let mut header_map: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for &(k, v) in headers {
        header_map
            .entry(k.to_ascii_lowercase())
            .or_default()
            .push(collapse_ws(v));
    }

    let mut canon_headers = String::new();
    for sh in signed_headers {
        let vals = header_map.get(sh).ok_or(S3Error::InvalidAuthHeader)?;
        canon_headers.push_str(sh);
        canon_headers.push(':');
        for (i, v) in vals.iter().enumerate() {
            if i > 0 {
                canon_headers.push(',');
            }
            canon_headers.push_str(v);
        }
        canon_headers.push('\n');
    }

    let signed_joined = signed_headers.join(";");
    Ok(format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        method.to_ascii_uppercase(),
        canon_uri,
        canon_query,
        canon_headers,
        signed_joined,
        payload_hash
    ))
}

/// Derive the SigV4 signing key (`kSigning`).
pub fn derive_signing_key(
    secret_access_key: &str,
    date_yyyymmdd: &str,
    region: &str,
    service: &str,
) -> [u8; 32] {
    let mut k_secret = Vec::with_capacity(4 + secret_access_key.len());
    k_secret.extend_from_slice(b"AWS4");
    k_secret.extend_from_slice(secret_access_key.as_bytes());
    let k_date = hmac_sha256(&k_secret, date_yyyymmdd.as_bytes());
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, service.as_bytes());
    hmac_sha256(&k_service, b"aws4_request")
}

/// Build the SigV4 `StringToSign`.
pub fn string_to_sign(
    amz_date: &str,
    date_yyyymmdd: &str,
    region: &str,
    service: &str,
    canonical_req: &str,
) -> String {
    let scope = format!("{date_yyyymmdd}/{region}/{service}/aws4_request");
    let hashed_req = sha256_hex(canonical_req.as_bytes());
    format!("AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{hashed_req}")
}

/// Sign an HTTP request with AWS Signature V4, returning the full `Authorization` header value.
pub fn sign_request(
    creds: &SigV4Credentials,
    method: &str,
    path: &str,
    query: &str,
    amz_date: &str,
    headers: &[(&str, &str)],
    payload_hash: &str,
) -> Result<String, S3Error> {
    if amz_date.len() < 8 {
        return Err(S3Error::InvalidAuthHeader);
    }
    let date = &amz_date[..8];
    let mut signed_headers: Vec<String> = headers
        .iter()
        .map(|(k, _)| k.to_ascii_lowercase())
        .collect();
    signed_headers.sort();
    signed_headers.dedup();

    let canon_req = canonical_request(method, path, query, headers, &signed_headers, payload_hash)?;
    let sts = string_to_sign(amz_date, date, &creds.region, &creds.service, &canon_req);
    let key = derive_signing_key(&creds.secret_access_key, date, &creds.region, &creds.service);
    let sig = hex_encode(&hmac_sha256(&key, sts.as_bytes()));

    Ok(format!(
        "AWS4-HMAC-SHA256 Credential={}/{}/{}/{}/aws4_request, SignedHeaders={}, Signature={}",
        creds.access_key_id,
        date,
        creds.region,
        creds.service,
        signed_headers.join(";"),
        sig
    ))
}

/// Verify an incoming request's SigV4 `Authorization` header and payload digest.
pub fn verify_request(
    creds: &SigV4Credentials,
    method: &str,
    path: &str,
    query: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> Result<AuthHeader, S3Error> {
    let find_header = |name: &str| -> Option<&str> {
        headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| *v)
    };

    let auth_raw = find_header("authorization").ok_or(S3Error::AccessDenied)?;
    let parsed = parse_authorization_header(auth_raw)?;

    if !constant_time_eq(parsed.access_key.as_bytes(), creds.access_key_id.as_bytes()) {
        return Err(S3Error::AccessDenied);
    }
    if parsed.region != creds.region || parsed.service != creds.service {
        return Err(S3Error::SignatureDoesNotMatch);
    }

    let amz_date = find_header("x-amz-date").ok_or(S3Error::InvalidAuthHeader)?;
    if amz_date.len() < 8 || &amz_date[..8] != parsed.date.as_str() {
        return Err(S3Error::InvalidAuthHeader);
    }

    let payload_hash = find_header("x-amz-content-sha256").unwrap_or("UNSIGNED-PAYLOAD");
    if payload_hash != "UNSIGNED-PAYLOAD"
        && payload_hash != "STREAMING-AWS4-HMAC-SHA256-PAYLOAD"
    {
        let actual = sha256_hex(body);
        if !constant_time_eq(actual.as_bytes(), payload_hash.to_ascii_lowercase().as_bytes()) {
            return Err(S3Error::PayloadHashMismatch);
        }
    }

    let canon_req = canonical_request(
        method,
        path,
        query,
        headers,
        &parsed.signed_headers,
        payload_hash,
    )?;
    let sts = string_to_sign(
        amz_date,
        &parsed.date,
        &parsed.region,
        &parsed.service,
        &canon_req,
    );
    let key = derive_signing_key(
        &creds.secret_access_key,
        &parsed.date,
        &parsed.region,
        &parsed.service,
    );
    let expected = hex_encode(&hmac_sha256(&key, sts.as_bytes()));

    if !constant_time_eq(expected.as_bytes(), parsed.signature.as_bytes()) {
        return Err(S3Error::SignatureDoesNotMatch);
    }
    Ok(parsed)
}

// ---------------------------------------------------------------------------
// S3 Storage Model & Pluggable Backend Trait
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BucketMeta {
    pub name: String,
    pub created_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectMeta {
    pub key: String,
    pub size: u64,
    pub etag: String,
    pub content_type: String,
    pub last_modified_ms: u64,
    pub metadata: BTreeMap<String, String>,
}

/// Inclusive byte range (`start..=end`), parsed from HTTP `Range: bytes=...`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteRange {
    pub start: u64,
    pub end: u64,
}

impl ByteRange {
    /// Parse an HTTP `Range: bytes=...` header against a known `total_len`.
    pub fn parse(header: &str, total_len: u64) -> Result<Self, S3Error> {
        let spec = header
            .trim()
            .strip_prefix("bytes=")
            .ok_or(S3Error::InvalidRange)?;
        if total_len == 0 || spec.contains(',') {
            return Err(S3Error::InvalidRange);
        }
        let (a, b) = spec.split_once('-').ok_or(S3Error::InvalidRange)?;
        if a.is_empty() {
            // Suffix range: bytes=-N
            let suffix: u64 = b.parse().map_err(|_| S3Error::InvalidRange)?;
            if suffix == 0 {
                return Err(S3Error::InvalidRange);
            }
            let start = total_len.saturating_sub(suffix);
            Ok(ByteRange {
                start,
                end: total_len - 1,
            })
        } else if b.is_empty() {
            // Open-ended range: bytes=N-
            let start: u64 = a.parse().map_err(|_| S3Error::InvalidRange)?;
            if start >= total_len {
                return Err(S3Error::InvalidRange);
            }
            Ok(ByteRange {
                start,
                end: total_len - 1,
            })
        } else {
            let start: u64 = a.parse().map_err(|_| S3Error::InvalidRange)?;
            let end_raw: u64 = b.parse().map_err(|_| S3Error::InvalidRange)?;
            if start > end_raw || start >= total_len {
                return Err(S3Error::InvalidRange);
            }
            Ok(ByteRange {
                start,
                end: end_raw.min(total_len - 1),
            })
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectSlice {
    pub meta: ObjectMeta,
    pub data: Vec<u8>,
    /// Present when a byte-range was requested: `(start, end, total_size)`.
    pub content_range: Option<(u64, u64, u64)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ListObjectsV2Request {
    pub bucket: String,
    pub prefix: String,
    pub delimiter: Option<String>,
    pub continuation_token: Option<String>,
    pub max_keys: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListObjectsV2Result {
    pub name: String,
    pub prefix: String,
    pub delimiter: Option<String>,
    pub key_count: usize,
    pub max_keys: usize,
    pub is_truncated: bool,
    pub contents: Vec<ObjectMeta>,
    pub common_prefixes: Vec<String>,
    pub next_continuation_token: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompletedPart {
    pub part_number: u32,
    pub etag: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultipartUploadInfo {
    pub upload_id: String,
    pub bucket: String,
    pub key: String,
    pub content_type: String,
    pub metadata: BTreeMap<String, String>,
    pub created_at_ms: u64,
}

/// Pluggable object storage backend (implemented by `SEXFS2` / `sexfiles` in production,
/// or [`MemoryStorage`] in unit/integration tests).
pub trait ObjectStorage {
    fn create_bucket(&mut self, name: &str, now_ms: u64) -> Result<(), S3Error>;
    fn delete_bucket(&mut self, name: &str) -> Result<(), S3Error>;
    fn bucket_exists(&self, name: &str) -> bool;
    fn list_buckets(&self) -> Vec<BucketMeta>;

    fn put_object(
        &mut self,
        bucket: &str,
        key: &str,
        content_type: &str,
        metadata: BTreeMap<String, String>,
        data: Vec<u8>,
        now_ms: u64,
    ) -> Result<ObjectMeta, S3Error>;

    fn get_object(
        &self,
        bucket: &str,
        key: &str,
        range: Option<&str>,
    ) -> Result<ObjectSlice, S3Error>;

    fn head_object(&self, bucket: &str, key: &str) -> Result<ObjectMeta, S3Error>;
    fn delete_object(&mut self, bucket: &str, key: &str) -> Result<(), S3Error>;

    fn list_objects_v2(&self, req: &ListObjectsV2Request) -> Result<ListObjectsV2Result, S3Error>;

    fn create_multipart_upload(
        &mut self,
        bucket: &str,
        key: &str,
        content_type: &str,
        metadata: BTreeMap<String, String>,
        now_ms: u64,
    ) -> Result<MultipartUploadInfo, S3Error>;

    fn upload_part(
        &mut self,
        bucket: &str,
        key: &str,
        upload_id: &str,
        part_number: u32,
        data: Vec<u8>,
    ) -> Result<String, S3Error>;

    fn complete_multipart_upload(
        &mut self,
        bucket: &str,
        key: &str,
        upload_id: &str,
        parts: &[CompletedPart],
        now_ms: u64,
    ) -> Result<ObjectMeta, S3Error>;

    fn abort_multipart_upload(
        &mut self,
        bucket: &str,
        key: &str,
        upload_id: &str,
    ) -> Result<(), S3Error>;
}

// ---------------------------------------------------------------------------
// In-Memory ObjectStorage Backend
// ---------------------------------------------------------------------------

struct StoredObject {
    meta: ObjectMeta,
    data: Vec<u8>,
}

struct StoredBucket {
    meta: BucketMeta,
    objects: BTreeMap<String, StoredObject>,
}

struct ActiveUpload {
    info: MultipartUploadInfo,
    parts: BTreeMap<u32, (String, Vec<u8>)>,
}

/// Deterministic in-memory S3 storage backend for `#![no_std]` testing and ephemeral buckets.
#[derive(Default)]
pub struct MemoryStorage {
    buckets: BTreeMap<String, StoredBucket>,
    uploads: BTreeMap<String, ActiveUpload>,
    next_upload_seq: u64,
}

impl MemoryStorage {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn total_buckets(&self) -> usize {
        self.buckets.len()
    }

    pub fn total_objects(&self) -> usize {
        self.buckets.values().map(|b| b.objects.len()).sum()
    }

    pub fn total_bytes(&self) -> u64 {
        self.buckets
            .values()
            .flat_map(|b| b.objects.values())
            .map(|o| o.meta.size)
            .sum()
    }
}

fn compute_etag(data: &[u8]) -> String {
    // 32-hex-char deterministic ETag prefix of SHA-256 (quoted per HTTP/S3 convention).
    let full = sha256_hex(data);
    format!("\"{}\"", &full[..32])
}

impl ObjectStorage for MemoryStorage {
    fn create_bucket(&mut self, name: &str, now_ms: u64) -> Result<(), S3Error> {
        validate_bucket_name(name)?;
        if self.buckets.contains_key(name) {
            return Err(S3Error::BucketAlreadyExists);
        }
        self.buckets.insert(
            String::from(name),
            StoredBucket {
                meta: BucketMeta {
                    name: String::from(name),
                    created_at_ms: now_ms,
                },
                objects: BTreeMap::new(),
            },
        );
        Ok(())
    }

    fn delete_bucket(&mut self, name: &str) -> Result<(), S3Error> {
        let bucket = self.buckets.get(name).ok_or(S3Error::NoSuchBucket)?;
        if !bucket.objects.is_empty() {
            return Err(S3Error::BucketNotEmpty);
        }
        self.buckets.remove(name);
        Ok(())
    }

    fn bucket_exists(&self, name: &str) -> bool {
        self.buckets.contains_key(name)
    }

    fn list_buckets(&self) -> Vec<BucketMeta> {
        self.buckets.values().map(|b| b.meta.clone()).collect()
    }

    fn put_object(
        &mut self,
        bucket: &str,
        key: &str,
        content_type: &str,
        metadata: BTreeMap<String, String>,
        data: Vec<u8>,
        now_ms: u64,
    ) -> Result<ObjectMeta, S3Error> {
        let b = self.buckets.get_mut(bucket).ok_or(S3Error::NoSuchBucket)?;
        let etag = compute_etag(&data);
        let meta = ObjectMeta {
            key: String::from(key),
            size: data.len() as u64,
            etag,
            content_type: if content_type.is_empty() {
                String::from("application/octet-stream")
            } else {
                String::from(content_type)
            },
            last_modified_ms: now_ms,
            metadata,
        };
        b.objects.insert(
            String::from(key),
            StoredObject {
                meta: meta.clone(),
                data,
            },
        );
        Ok(meta)
    }

    fn get_object(
        &self,
        bucket: &str,
        key: &str,
        range: Option<&str>,
    ) -> Result<ObjectSlice, S3Error> {
        let b = self.buckets.get(bucket).ok_or(S3Error::NoSuchBucket)?;
        let obj = b.objects.get(key).ok_or(S3Error::NoSuchKey)?;
        match range {
            None => Ok(ObjectSlice {
                meta: obj.meta.clone(),
                data: obj.data.clone(),
                content_range: None,
            }),
            Some(hdr) => {
                let total = obj.data.len() as u64;
                let r = ByteRange::parse(hdr, total)?;
                let slice = obj.data[r.start as usize..=r.end as usize].to_vec();
                Ok(ObjectSlice {
                    meta: obj.meta.clone(),
                    data: slice,
                    content_range: Some((r.start, r.end, total)),
                })
            }
        }
    }

    fn head_object(&self, bucket: &str, key: &str) -> Result<ObjectMeta, S3Error> {
        let b = self.buckets.get(bucket).ok_or(S3Error::NoSuchBucket)?;
        let obj = b.objects.get(key).ok_or(S3Error::NoSuchKey)?;
        Ok(obj.meta.clone())
    }

    fn delete_object(&mut self, bucket: &str, key: &str) -> Result<(), S3Error> {
        let b = self.buckets.get_mut(bucket).ok_or(S3Error::NoSuchBucket)?;
        // S3 DELETE is idempotent even when key does not exist.
        b.objects.remove(key);
        Ok(())
    }

    fn list_objects_v2(&self, req: &ListObjectsV2Request) -> Result<ListObjectsV2Result, S3Error> {
        let b = self.buckets.get(&req.bucket).ok_or(S3Error::NoSuchBucket)?;
        let max_keys = if req.max_keys == 0 {
            1000
        } else {
            req.max_keys.min(1000)
        };

        // Collect all matching entries (objects and rolled-up common prefixes) in sorted order.
        enum Entry {
            Obj(ObjectMeta),
            Prefix(String),
        }
        impl Entry {
            fn sort_key(&self) -> &str {
                match self {
                    Entry::Obj(m) => &m.key,
                    Entry::Prefix(p) => p,
                }
            }
        }

        let mut entries: Vec<Entry> = Vec::new();
        let mut seen_prefixes: Vec<String> = Vec::new();

        for (k, obj) in &b.objects {
            if !k.starts_with(&req.prefix) {
                continue;
            }
            if let Some(delim) = &req.delimiter {
                if !delim.is_empty() {
                    let rest = &k[req.prefix.len()..];
                    if let Some(pos) = rest.find(delim.as_str()) {
                        let mut cp = String::with_capacity(req.prefix.len() + pos + delim.len());
                        cp.push_str(&req.prefix);
                        cp.push_str(&rest[..pos + delim.len()]);
                        if seen_prefixes.last().map(|s| s.as_str()) != Some(cp.as_str())
                            && !seen_prefixes.contains(&cp)
                        {
                            seen_prefixes.push(cp.clone());
                            entries.push(Entry::Prefix(cp));
                        }
                        continue;
                    }
                }
            }
            entries.push(Entry::Obj(obj.meta.clone()));
        }

        entries.sort_by(|a, b| a.sort_key().cmp(b.sort_key()));

        let start_idx = match &req.continuation_token {
            Some(tok) if !tok.is_empty() => entries
                .iter()
                .position(|e| e.sort_key() > tok.as_str())
                .unwrap_or(entries.len()),
            _ => 0,
        };

        let remaining = &entries[start_idx..];
        let is_truncated = remaining.len() > max_keys;
        let page = &remaining[..remaining.len().min(max_keys)];

        let mut contents = Vec::new();
        let mut common_prefixes = Vec::new();
        let mut last_key: Option<String> = None;

        for e in page {
            last_key = Some(String::from(e.sort_key()));
            match e {
                Entry::Obj(m) => contents.push(m.clone()),
                Entry::Prefix(p) => common_prefixes.push(p.clone()),
            }
        }

        let key_count = contents.len() + common_prefixes.len();
        Ok(ListObjectsV2Result {
            name: req.bucket.clone(),
            prefix: req.prefix.clone(),
            delimiter: req.delimiter.clone(),
            key_count,
            max_keys,
            is_truncated,
            contents,
            common_prefixes,
            next_continuation_token: if is_truncated { last_key } else { None },
        })
    }

    fn create_multipart_upload(
        &mut self,
        bucket: &str,
        key: &str,
        content_type: &str,
        metadata: BTreeMap<String, String>,
        now_ms: u64,
    ) -> Result<MultipartUploadInfo, S3Error> {
        if !self.buckets.contains_key(bucket) {
            return Err(S3Error::NoSuchBucket);
        }
        self.next_upload_seq += 1;
        let seed = format!("{bucket}/{key}/{now_ms}/{}", self.next_upload_seq);
        let upload_id = sha256_hex(seed.as_bytes())[..24].to_string();
        let info = MultipartUploadInfo {
            upload_id: upload_id.clone(),
            bucket: String::from(bucket),
            key: String::from(key),
            content_type: if content_type.is_empty() {
                String::from("application/octet-stream")
            } else {
                String::from(content_type)
            },
            metadata,
            created_at_ms: now_ms,
        };
        self.uploads.insert(
            upload_id,
            ActiveUpload {
                info: info.clone(),
                parts: BTreeMap::new(),
            },
        );
        Ok(info)
    }

    fn upload_part(
        &mut self,
        bucket: &str,
        key: &str,
        upload_id: &str,
        part_number: u32,
        data: Vec<u8>,
    ) -> Result<String, S3Error> {
        if !(1..=10_000).contains(&part_number) {
            return Err(S3Error::InvalidPart);
        }
        let upload = self.uploads.get_mut(upload_id).ok_or(S3Error::NoSuchUpload)?;
        if upload.info.bucket != bucket || upload.info.key != key {
            return Err(S3Error::NoSuchUpload);
        }
        let etag = compute_etag(&data);
        upload.parts.insert(part_number, (etag.clone(), data));
        Ok(etag)
    }

    fn complete_multipart_upload(
        &mut self,
        bucket: &str,
        key: &str,
        upload_id: &str,
        parts: &[CompletedPart],
        now_ms: u64,
    ) -> Result<ObjectMeta, S3Error> {
        if parts.is_empty() {
            return Err(S3Error::InvalidPart);
        }
        // Validate strict ascending order first before removing upload state.
        let mut prev_num = 0u32;
        for p in parts {
            if p.part_number <= prev_num {
                return Err(S3Error::InvalidPartOrder);
            }
            prev_num = p.part_number;
        }

        let upload = self.uploads.get(upload_id).ok_or(S3Error::NoSuchUpload)?;
        if upload.info.bucket != bucket || upload.info.key != key {
            return Err(S3Error::NoSuchUpload);
        }

        let mut total_size = 0usize;
        let mut etag_concat = String::new();
        for p in parts {
            let (stored_etag, bytes) = upload
                .parts
                .get(&p.part_number)
                .ok_or(S3Error::InvalidPart)?;
            let req_clean = p.etag.trim_matches('"');
            let stored_clean = stored_etag.trim_matches('"');
            if req_clean != stored_clean {
                return Err(S3Error::InvalidPart);
            }
            total_size += bytes.len();
            etag_concat.push_str(stored_clean);
        }

        let upload = self.uploads.remove(upload_id).ok_or(S3Error::NoSuchUpload)?;
        let mut assembled = Vec::with_capacity(total_size);
        for p in parts {
            if let Some((_, bytes)) = upload.parts.get(&p.part_number) {
                assembled.extend_from_slice(bytes);
            }
        }

        let final_etag = format!("\"{}-{}\"", &sha256_hex(etag_concat.as_bytes())[..32], parts.len());
        let b = self.buckets.get_mut(bucket).ok_or(S3Error::NoSuchBucket)?;
        let meta = ObjectMeta {
            key: String::from(key),
            size: assembled.len() as u64,
            etag: final_etag,
            content_type: upload.info.content_type,
            last_modified_ms: now_ms,
            metadata: upload.info.metadata,
        };
        b.objects.insert(
            String::from(key),
            StoredObject {
                meta: meta.clone(),
                data: assembled,
            },
        );
        Ok(meta)
    }

    fn abort_multipart_upload(
        &mut self,
        bucket: &str,
        key: &str,
        upload_id: &str,
    ) -> Result<(), S3Error> {
        let upload = self.uploads.get(upload_id).ok_or(S3Error::NoSuchUpload)?;
        if upload.info.bucket != bucket || upload.info.key != key {
            return Err(S3Error::NoSuchUpload);
        }
        self.uploads.remove(upload_id);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// S3 XML Response Builders
// ---------------------------------------------------------------------------

const S3_XMLNS: &str = "http://s3.amazonaws.com/doc/2006-03-01/";

pub fn list_buckets_xml(buckets: &[BucketMeta]) -> String {
    let mut out = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<ListAllMyBucketsResult xmlns=\"{S3_XMLNS}\"><Owner><ID>sex-vault</ID><DisplayName>sex-vault</DisplayName></Owner><Buckets>"
    );
    for b in buckets {
        let _ = write!(
            out,
            "<Bucket><Name>{}</Name><CreationDate>{}</CreationDate></Bucket>",
            xml::escape(&b.name),
            b.created_at_ms
        );
    }
    out.push_str("</Buckets></ListAllMyBucketsResult>");
    out
}

pub fn list_objects_v2_xml(res: &ListObjectsV2Result) -> String {
    let mut out = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<ListBucketResult xmlns=\"{S3_XMLNS}\"><Name>{}</Name><Prefix>{}</Prefix><KeyCount>{}</KeyCount><MaxKeys>{}</MaxKeys><IsTruncated>{}</IsTruncated>",
        xml::escape(&res.name),
        xml::escape(&res.prefix),
        res.key_count,
        res.max_keys,
        if res.is_truncated { "true" } else { "false" }
    );
    if let Some(d) = &res.delimiter {
        let _ = write!(out, "<Delimiter>{}</Delimiter>", xml::escape(d));
    }
    if let Some(tok) = &res.next_continuation_token {
        let _ = write!(
            out,
            "<NextContinuationToken>{}</NextContinuationToken>",
            xml::escape(tok)
        );
    }
    for obj in &res.contents {
        let _ = write!(
            out,
            "<Contents><Key>{}</Key><LastModified>{}</LastModified><ETag>{}</ETag><Size>{}</Size><StorageClass>STANDARD</StorageClass></Contents>",
            xml::escape(&obj.key),
            obj.last_modified_ms,
            xml::escape(&obj.etag),
            obj.size
        );
    }
    for cp in &res.common_prefixes {
        let _ = write!(
            out,
            "<CommonPrefixes><Prefix>{}</Prefix></CommonPrefixes>",
            xml::escape(cp)
        );
    }
    out.push_str("</ListBucketResult>");
    out
}

pub fn initiate_multipart_xml(info: &MultipartUploadInfo) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<InitiateMultipartUploadResult xmlns=\"{S3_XMLNS}\"><Bucket>{}</Bucket><Key>{}</Key><UploadId>{}</UploadId></InitiateMultipartUploadResult>",
        xml::escape(&info.bucket),
        xml::escape(&info.key),
        xml::escape(&info.upload_id)
    )
}

pub fn complete_multipart_xml(bucket: &str, meta: &ObjectMeta) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<CompleteMultipartUploadResult xmlns=\"{S3_XMLNS}\"><Bucket>{}</Bucket><Key>{}</Key><ETag>{}</ETag></CompleteMultipartUploadResult>",
        xml::escape(bucket),
        xml::escape(&meta.key),
        xml::escape(&meta.etag)
    )
}

// ---------------------------------------------------------------------------
// S3 Gateway Facade
// ---------------------------------------------------------------------------

/// High-level S3 gateway combining SigV4 auth and an [`ObjectStorage`] backend.
pub struct S3Gateway<S: ObjectStorage> {
    pub storage: S,
    pub credentials: Vec<SigV4Credentials>,
}

impl<S: ObjectStorage> S3Gateway<S> {
    pub fn new(storage: S, credentials: Vec<SigV4Credentials>) -> Self {
        Self {
            storage,
            credentials,
        }
    }

    /// Authenticate a request against registered SigV4 access keys.
    pub fn authenticate(
        &self,
        method: &str,
        path: &str,
        query: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<AuthHeader, S3Error> {
        let auth_raw = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("authorization"))
            .map(|(_, v)| *v)
            .ok_or(S3Error::AccessDenied)?;
        let parsed = parse_authorization_header(auth_raw)?;
        let creds = self
            .credentials
            .iter()
            .find(|c| constant_time_eq(c.access_key_id.as_bytes(), parsed.access_key.as_bytes()))
            .ok_or(S3Error::AccessDenied)?;
        verify_request(creds, method, path, query, headers, body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aws_sigv4_official_get_object_vector() {
        // Standard AWS S3 SigV4 GET Object test vector (us-east-1, 20130524T000000Z).
        let creds = SigV4Credentials::new(
            "AKIAIOSFODNN7EXAMPLE",
            "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            "us-east-1",
        );
        let payload_hash = sha256_hex(b"");
        assert_eq!(
            payload_hash,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let headers = [
            ("Host", "examplebucket.s3.amazonaws.com"),
            ("Range", "bytes=0-9"),
            ("x-amz-content-sha256", payload_hash.as_str()),
            ("x-amz-date", "20130524T000000Z"),
        ];
        let auth = sign_request(
            &creds,
            "GET",
            "/test.txt",
            "",
            "20130524T000000Z",
            &headers,
            &payload_hash,
        )
        .unwrap();
        let parsed = parse_authorization_header(&auth).unwrap();
        assert_eq!(
            parsed.signature,
            "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
        );
    }

    #[test]
    fn byte_range_edge_cases() {
        assert_eq!(ByteRange::parse("bytes=0-0", 10), Ok(ByteRange { start: 0, end: 0 }));
        assert_eq!(ByteRange::parse("bytes=5-999", 10), Ok(ByteRange { start: 5, end: 9 }));
        assert_eq!(ByteRange::parse("bytes=-50", 10), Ok(ByteRange { start: 0, end: 9 }));
        assert_eq!(ByteRange::parse("bytes=0-1", 0), Err(S3Error::InvalidRange));
        assert_eq!(ByteRange::parse("bytes=5-2", 10), Err(S3Error::InvalidRange));
        assert_eq!(ByteRange::parse("bytes=-0", 10), Err(S3Error::InvalidRange));
        assert_eq!(ByteRange::parse("bytes=0-1,2-3", 10), Err(S3Error::InvalidRange));
    }

    #[test]
    fn error_xml_escapes_special_chars() {
        let xml = S3Error::NoSuchKey.to_xml("/bucket/a<b>&c");
        assert!(xml.contains("<Code>NoSuchKey</Code>"));
        assert!(xml.contains("/bucket/a&lt;b&gt;&amp;c"));
        assert!(sex_dav::xml::parse(&xml).is_ok());
    }

    #[test]
    fn multipart_etag_mismatch_rejected() {
        let mut s = MemoryStorage::new();
        s.create_bucket("bkt", 1).unwrap();
        let up = s.create_multipart_upload("bkt", "k", "", BTreeMap::new(), 2).unwrap();
        let _e1 = s.upload_part("bkt", "k", &up.upload_id, 1, b"abc".to_vec()).unwrap();
        let res = s.complete_multipart_upload(
            "bkt",
            "k",
            &up.upload_id,
            &[CompletedPart {
                part_number: 1,
                etag: String::from("\"deadbeef\""),
            }],
            3,
        );
        assert_eq!(res, Err(S3Error::InvalidPart));
    }
}
