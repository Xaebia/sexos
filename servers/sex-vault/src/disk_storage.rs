// SPDX-License-Identifier: GPL-3.0-only
//! Persistent Filesystem / `SEXFS2` [`ObjectStorage`] Backend (`DiskObjectStorage`).
//!
//! Stores S3 buckets, objects, metadata sidecars, and multipart uploads directly on disk
//! under `<root>/buckets/<bucket>/` and `<root>/multipart/<upload_id>/` with path-traversal
//! protection and atomic-style write + sidecar persistence.

use sex_vault::s3::{
    validate_bucket_name, BucketMeta, ByteRange, CompletedPart, ListObjectsV2Request,
    ListObjectsV2Result, MultipartUploadInfo, ObjectMeta, ObjectSlice, ObjectStorage, S3Error,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

const META_SUFFIX: &str = ".sexvault.meta";

#[derive(Clone, Debug)]
struct DiskMultipart {
    info: MultipartUploadInfo,
    parts: BTreeMap<u32, String>,
}

/// Real filesystem-backed [`ObjectStorage`] for `sex-vault` on `SEXFS2` or host POSIX FS.
pub struct DiskObjectStorage {
    root: PathBuf,
    buckets_dir: PathBuf,
    multipart_dir: PathBuf,
    bucket_times: BTreeMap<String, u64>,
    uploads: BTreeMap<String, DiskMultipart>,
    next_upload_seq: u64,
}

impl DiskObjectStorage {
    /// Open or initialize a `DiskObjectStorage` rooted at `root`.
    pub fn open(root: impl Into<PathBuf>) -> io::Result<Self> {
        let root = root.into();
        let buckets_dir = root.join("buckets");
        let multipart_dir = root.join("multipart");
        fs::create_dir_all(&buckets_dir)?;
        fs::create_dir_all(&multipart_dir)?;

        let mut bucket_times = BTreeMap::new();
        if let Ok(entries) = fs::read_dir(&buckets_dir) {
            for entry in entries.flatten() {
                if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                    if let Some(name) = entry.file_name().to_str() {
                        let created = entry
                            .metadata()
                            .ok()
                            .and_then(|m| m.modified().ok())
                            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                            .map(|d| d.as_millis() as u64)
                            .unwrap_or(0);
                        bucket_times.insert(String::from(name), created);
                    }
                }
            }
        }

        Ok(Self {
            root,
            buckets_dir,
            multipart_dir,
            bucket_times,
            uploads: BTreeMap::new(),
            next_upload_seq: 1,
        })
    }

    pub fn root_path(&self) -> &Path {
        &self.root
    }

    fn bucket_dir(&self, bucket: &str) -> Result<PathBuf, S3Error> {
        validate_bucket_name(bucket)?;
        Ok(self.buckets_dir.join(bucket))
    }

    fn sanitize_key(key: &str) -> Result<PathBuf, S3Error> {
        let trimmed = key.trim_start_matches('/');
        if trimmed.is_empty() || trimmed.contains('\0') {
            return Err(S3Error::NoSuchKey);
        }
        let mut rel = PathBuf::new();
        for comp in Path::new(trimmed).components() {
            match comp {
                Component::Normal(seg) => rel.push(seg),
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(S3Error::AccessDenied);
                }
            }
        }
        if rel.as_os_str().is_empty() {
            return Err(S3Error::NoSuchKey);
        }
        if let Some(s) = rel.to_str() {
            if s.ends_with(META_SUFFIX) || s.to_ascii_lowercase().ends_with(META_SUFFIX) {
                return Err(S3Error::AccessDenied);
            }
        }
        Ok(rel)
    }

    fn object_paths(&self, bucket: &str, key: &str) -> Result<(PathBuf, PathBuf), S3Error> {
        let bdir = self.bucket_dir(bucket)?;
        if !bdir.is_dir() {
            return Err(S3Error::NoSuchBucket);
        }
        let rel = Self::sanitize_key(key)?;
        let data_path = bdir.join(&rel);
        let mut meta_os = data_path.as_os_str().to_os_string();
        meta_os.push(META_SUFFIX);
        Ok((data_path, PathBuf::from(meta_os)))
    }

    fn write_meta(path: &Path, meta: &ObjectMeta) -> Result<(), S3Error> {
        let mut out = String::new();
        out.push_str(&format!("content_type={}\n", meta.content_type));
        out.push_str(&format!("etag={}\n", meta.etag));
        out.push_str(&format!("last_modified_ms={}\n", meta.last_modified_ms));
        out.push_str(&format!("size={}\n", meta.size));
        for (k, v) in &meta.metadata {
            out.push_str(&format!("meta:{k}={v}\n"));
        }
        fs::write(path, out.as_bytes()).map_err(|e| S3Error::Internal(e.to_string()))
    }

    fn read_meta(&self, key: &str, data_path: &Path, meta_path: &Path) -> Result<ObjectMeta, S3Error> {
        let file_meta = fs::metadata(data_path).map_err(|_| S3Error::NoSuchKey)?;
        let mut content_type = String::from("application/octet-stream");
        let mut etag = String::new();
        let mut last_modified_ms = file_meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let mut metadata = BTreeMap::new();

        if let Ok(raw) = fs::read_to_string(meta_path) {
            for line in raw.lines() {
                if let Some((k, v)) = line.split_once('=') {
                    match k {
                        "content_type" => content_type = String::from(v),
                        "etag" => etag = String::from(v),
                        "last_modified_ms" => {
                            if let Ok(ts) = v.parse::<u64>() {
                                last_modified_ms = ts;
                            }
                        }
                        other => {
                            if let Some(mk) = other.strip_prefix("meta:") {
                                metadata.insert(String::from(mk), String::from(v));
                            }
                        }
                    }
                }
            }
        }
        if etag.is_empty() {
            if let Ok(bytes) = fs::read(data_path) {
                etag = compute_etag(&bytes);
            }
        }

        Ok(ObjectMeta {
            key: String::from(key),
            size: file_meta.len(),
            etag,
            content_type,
            last_modified_ms,
            metadata,
        })
    }

    fn walk_bucket_objects(&self, bucket: &str, dir: &Path, base: &Path, out: &mut Vec<ObjectMeta>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                self.walk_bucket_objects(bucket, &path, base, out);
            } else if path.is_file() {
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name.ends_with(META_SUFFIX) {
                    continue;
                }
                if let Ok(rel) = path.strip_prefix(base) {
                    let key = rel.to_string_lossy().replace('\\', "/");
                    let mut meta_os = path.as_os_str().to_os_string();
                    meta_os.push(META_SUFFIX);
                    if let Ok(meta) = self.read_meta(&key, &path, Path::new(&meta_os)) {
                        out.push(meta);
                    }
                }
            }
        }
    }
}

fn compute_etag(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    let digest = h.finalize();
    let hex: String = digest.iter().take(16).map(|b| format!("{b:02x}")).collect();
    format!("\"{hex}\"")
}

impl ObjectStorage for DiskObjectStorage {
    fn create_bucket(&mut self, name: &str, now_ms: u64) -> Result<(), S3Error> {
        let dir = self.bucket_dir(name)?;
        if dir.exists() {
            return Err(S3Error::BucketAlreadyExists);
        }
        fs::create_dir_all(&dir).map_err(|e| S3Error::Internal(e.to_string()))?;
        self.bucket_times.insert(String::from(name), now_ms);
        Ok(())
    }

    fn delete_bucket(&mut self, name: &str) -> Result<(), S3Error> {
        let dir = self.bucket_dir(name)?;
        if !dir.is_dir() {
            return Err(S3Error::NoSuchBucket);
        }
        let mut objects = Vec::new();
        self.walk_bucket_objects(name, &dir, &dir, &mut objects);
        if !objects.is_empty() {
            return Err(S3Error::BucketNotEmpty);
        }
        fs::remove_dir_all(&dir).map_err(|e| S3Error::Internal(e.to_string()))?;
        self.bucket_times.remove(name);
        Ok(())
    }

    fn bucket_exists(&self, name: &str) -> bool {
        self.bucket_dir(name).map(|d| d.is_dir()).unwrap_or(false)
    }

    fn list_buckets(&self) -> Vec<BucketMeta> {
        self.bucket_times
            .iter()
            .filter(|(name, _)| self.buckets_dir.join(name).is_dir())
            .map(|(name, &created_at_ms)| BucketMeta {
                name: name.clone(),
                created_at_ms,
            })
            .collect()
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
        let (data_path, meta_path) = self.object_paths(bucket, key)?;
        if let Some(parent) = data_path.parent() {
            fs::create_dir_all(parent).map_err(|e| S3Error::Internal(e.to_string()))?;
        }
        let etag = compute_etag(&data);
        let size = data.len() as u64;
        fs::write(&data_path, &data).map_err(|e| S3Error::Internal(e.to_string()))?;
        let meta = ObjectMeta {
            key: String::from(key.trim_start_matches('/')),
            size,
            etag,
            content_type: String::from(content_type),
            last_modified_ms: now_ms,
            metadata,
        };
        Self::write_meta(&meta_path, &meta)?;
        Ok(meta)
    }

    fn get_object(
        &self,
        bucket: &str,
        key: &str,
        range: Option<&str>,
    ) -> Result<ObjectSlice, S3Error> {
        let (data_path, meta_path) = self.object_paths(bucket, key)?;
        let meta = self.read_meta(key.trim_start_matches('/'), &data_path, &meta_path)?;
        let full = fs::read(&data_path).map_err(|_| S3Error::NoSuchKey)?;
        let total = full.len() as u64;
        if let Some(r) = range {
            let br = ByteRange::parse(r, total)?;
            let slice = full[br.start as usize..=br.end as usize].to_vec();
            Ok(ObjectSlice {
                meta,
                data: slice,
                content_range: Some((br.start, br.end, total)),
            })
        } else {
            Ok(ObjectSlice {
                meta,
                data: full,
                content_range: None,
            })
        }
    }

    fn head_object(&self, bucket: &str, key: &str) -> Result<ObjectMeta, S3Error> {
        let (data_path, meta_path) = self.object_paths(bucket, key)?;
        self.read_meta(key.trim_start_matches('/'), &data_path, &meta_path)
    }

    fn delete_object(&mut self, bucket: &str, key: &str) -> Result<(), S3Error> {
        let (data_path, meta_path) = self.object_paths(bucket, key)?;
        if !data_path.is_file() {
            return Err(S3Error::NoSuchKey);
        }
        fs::remove_file(&data_path).map_err(|e| S3Error::Internal(e.to_string()))?;
        let _ = fs::remove_file(&meta_path);
        Ok(())
    }

    fn list_objects_v2(&self, req: &ListObjectsV2Request) -> Result<ListObjectsV2Result, S3Error> {
        let bdir = self.bucket_dir(&req.bucket)?;
        if !bdir.is_dir() {
            return Err(S3Error::NoSuchBucket);
        }
        let mut all = Vec::new();
        self.walk_bucket_objects(&req.bucket, &bdir, &bdir, &mut all);
        all.sort_by(|a, b| a.key.cmp(&b.key));

        let max_keys = if req.max_keys == 0 { 1000 } else { req.max_keys };
        let mut items: Vec<(String, Option<ObjectMeta>)> = Vec::new();
        let mut seen_prefixes: BTreeSet<String> = BTreeSet::new();

        for obj in all {
            if !obj.key.starts_with(&req.prefix) {
                continue;
            }
            if let Some(delim) = &req.delimiter {
                if !delim.is_empty() {
                    let rest = &obj.key[req.prefix.len()..];
                    if let Some(pos) = rest.find(delim.as_str()) {
                        let cp = format!("{}{}{}", req.prefix, &rest[..pos], delim);
                        if seen_prefixes.insert(cp.clone()) {
                            items.push((cp, None));
                        }
                        continue;
                    }
                }
            }
            items.push((obj.key.clone(), Some(obj)));
        }

        items.sort_by(|a, b| a.0.cmp(&b.0));

        let start_idx = if let Some(tok) = &req.continuation_token {
            items
                .iter()
                .position(|(k, _)| k.as_str() > tok.as_str())
                .unwrap_or(items.len())
        } else {
            0
        };

        let remaining = &items[start_idx..];
        let is_truncated = remaining.len() > max_keys;
        let page = &remaining[..remaining.len().min(max_keys)];
        let next_continuation_token = if is_truncated {
            page.last().map(|(k, _)| k.clone())
        } else {
            None
        };

        let mut contents = Vec::new();
        let mut common_prefixes = Vec::new();
        for (k, maybe_obj) in page {
            match maybe_obj {
                Some(obj) => contents.push(obj.clone()),
                None => common_prefixes.push(k.clone()),
            }
        }

        Ok(ListObjectsV2Result {
            name: req.bucket.clone(),
            prefix: req.prefix.clone(),
            delimiter: req.delimiter.clone(),
            key_count: contents.len() + common_prefixes.len(),
            max_keys,
            is_truncated,
            contents,
            common_prefixes,
            next_continuation_token,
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
        let bdir = self.bucket_dir(bucket)?;
        if !bdir.is_dir() {
            return Err(S3Error::NoSuchBucket);
        }
        let _ = Self::sanitize_key(key)?;
        let upload_id = format!("mp-{}-{}", now_ms, self.next_upload_seq);
        self.next_upload_seq += 1;
        let up_dir = self.multipart_dir.join(&upload_id);
        fs::create_dir_all(&up_dir).map_err(|e| S3Error::Internal(e.to_string()))?;
        let info = MultipartUploadInfo {
            upload_id: upload_id.clone(),
            bucket: String::from(bucket),
            key: String::from(key.trim_start_matches('/')),
            content_type: String::from(content_type),
            metadata,
            created_at_ms: now_ms,
        };
        self.uploads.insert(
            upload_id,
            DiskMultipart {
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
        if part_number == 0 || part_number > 10_000 {
            return Err(S3Error::InvalidPart);
        }
        let up = self
            .uploads
            .get_mut(upload_id)
            .ok_or(S3Error::NoSuchUpload)?;
        if up.info.bucket != bucket || up.info.key != key.trim_start_matches('/') {
            return Err(S3Error::NoSuchUpload);
        }
        let etag = compute_etag(&data);
        let part_path = self
            .multipart_dir
            .join(upload_id)
            .join(format!("part-{part_number:05}.bin"));
        fs::write(&part_path, &data).map_err(|e| S3Error::Internal(e.to_string()))?;
        up.parts.insert(part_number, etag.clone());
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
        let mut prev = 0u32;
        for p in parts {
            if p.part_number <= prev {
                return Err(S3Error::InvalidPartOrder);
            }
            prev = p.part_number;
        }
        let up = self.uploads.get(upload_id).ok_or(S3Error::NoSuchUpload)?;
        if up.info.bucket != bucket || up.info.key != key.trim_start_matches('/') {
            return Err(S3Error::NoSuchUpload);
        }
        for p in parts {
            match up.parts.get(&p.part_number) {
                Some(stored_etag) if stored_etag == &p.etag => {}
                _ => return Err(S3Error::InvalidPart),
            }
        }

        let mut combined = Vec::new();
        for p in parts {
            let part_path = self
                .multipart_dir
                .join(upload_id)
                .join(format!("part-{:05}.bin", p.part_number));
            let bytes = fs::read(&part_path).map_err(|_| S3Error::InvalidPart)?;
            combined.extend_from_slice(&bytes);
        }
        let up = self.uploads.remove(upload_id).unwrap();
        let _ = fs::remove_dir_all(self.multipart_dir.join(upload_id));

        self.put_object(
            &up.info.bucket,
            &up.info.key,
            &up.info.content_type,
            up.info.metadata,
            combined,
            now_ms,
        )
    }

    fn abort_multipart_upload(
        &mut self,
        bucket: &str,
        key: &str,
        upload_id: &str,
    ) -> Result<(), S3Error> {
        let up = self.uploads.get(upload_id).ok_or(S3Error::NoSuchUpload)?;
        if up.info.bucket != bucket || up.info.key != key.trim_start_matches('/') {
            return Err(S3Error::NoSuchUpload);
        }
        self.uploads.remove(upload_id);
        let _ = fs::remove_dir_all(self.multipart_dir.join(upload_id));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("sex-vault-test-{label}-{nanos}"));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn disk_storage_persists_buckets_objects_ranges_and_multipart() {
        let root = temp_dir("persist");
        {
            let mut store = DiskObjectStorage::open(&root).unwrap();
            store.create_bucket("cloud", 1_000).unwrap();
            let mut meta = BTreeMap::new();
            meta.insert(String::from("x-amz-meta-author"), String::from("alice"));
            let put = store
                .put_object(
                    "cloud",
                    "docs/hello.txt",
                    "text/plain",
                    meta,
                    b"0123456789ABCDEF".to_vec(),
                    2_000,
                )
                .unwrap();
            assert_eq!(put.size, 16);

            // Multipart upload
            let init = store
                .create_multipart_upload("cloud", "video/clip.bin", "application/octet-stream", BTreeMap::new(), 3_000)
                .unwrap();
            let e1 = store
                .upload_part("cloud", "video/clip.bin", &init.upload_id, 1, b"AAA".to_vec())
                .unwrap();
            let e2 = store
                .upload_part("cloud", "video/clip.bin", &init.upload_id, 2, b"BBB".to_vec())
                .unwrap();
            let fin = store
                .complete_multipart_upload(
                    "cloud",
                    "video/clip.bin",
                    &init.upload_id,
                    &[
                        CompletedPart { part_number: 1, etag: e1 },
                        CompletedPart { part_number: 2, etag: e2 },
                    ],
                    3_500,
                )
                .unwrap();
            assert_eq!(fin.size, 6);
        }

        // Re-open from disk and verify persistence + range GET + ListObjectsV2 + path traversal guard
        let mut store = DiskObjectStorage::open(&root).unwrap();
        assert!(store.bucket_exists("cloud"));
        let slice = store
            .get_object("cloud", "docs/hello.txt", Some("bytes=4-7"))
            .unwrap();
        assert_eq!(slice.data, b"4567");
        assert_eq!(
            slice.meta.metadata.get("x-amz-meta-author").map(|s| s.as_str()),
            Some("alice")
        );

        let mp_obj = store.get_object("cloud", "video/clip.bin", None).unwrap();
        assert_eq!(mp_obj.data, b"AAABBB");

        let list = store
            .list_objects_v2(&ListObjectsV2Request {
                bucket: String::from("cloud"),
                prefix: String::new(),
                delimiter: Some(String::from("/")),
                continuation_token: None,
                max_keys: 10,
            })
            .unwrap();
        assert_eq!(list.common_prefixes, vec!["docs/", "video/"]);

        // Path traversal and .sexvault.meta sidecar overwrite rejected
        assert_eq!(
            store.get_object("cloud", "../etc/passwd", None).unwrap_err(),
            S3Error::AccessDenied
        );
        assert_eq!(
            store
                .put_object(
                    "cloud",
                    "docs/hello.txt.sexvault.meta",
                    "text/plain",
                    BTreeMap::new(),
                    b"content_type=text/html\n".to_vec(),
                    4_000,
                )
                .unwrap_err(),
            S3Error::AccessDenied
        );

        let _ = fs::remove_dir_all(&root);
    }
}
