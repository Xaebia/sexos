// SPDX-License-Identifier: GPL-3.0-only
//! Comprehensive integration tests for Engine 5 (`sex-vault`).

use alloc::collections::BTreeMap;
use sex_vault::dav::{
    CollectionKind, DavCapability, DavMethod, DavRequest, DavRouter, X9Error, X9MountCoordinator,
    X9ShareMode,
};
use sex_vault::gaze_web::{
    check_bulk_json, timeline_buckets_json, BucketGranularity, BulkAction, BulkCheckItem,
    ExifMetadata, GazeWebIndex, IngestAssetRequest, IngestOutcome, MediaKind, SearchQuery,
    VariantKind, VariantRef,
};
use sex_vault::s3::{
    complete_multipart_xml, initiate_multipart_xml, list_buckets_xml, list_objects_v2_xml,
    parse_authorization_header, sign_request, verify_request, CompletedPart, ListObjectsV2Request,
    MemoryStorage, ObjectStorage, S3Error, S3Gateway, SigV4Credentials,
};
use sex_vault::storage_health::{
    DriveBus, HealthSeverity, RetentionPolicy, SmartMonitor, SmartSample, SmartThresholds,
    SnapshotScheduler,
};
use sex_vault::VaultEngine;

extern crate alloc;

// ===========================================================================
// 1. S3 Object Gateway & AWS Signature V4 Tests
// ===========================================================================

#[test]
fn s3_sigv4_sign_parse_and_verify() {
    let creds = SigV4Credentials::new("AKIASEXOSVAULT01", "super-secret-zima-key-999", "us-east-1");
    let body = b"hello sex-vault s3 payload";
    let payload_hash = {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(body);
        let d = h.finalize();
        d.iter().map(|b| format!("{b:02x}")).collect::<String>()
    };
    let amz_date = "20261209T143000Z";
    let base_headers = [
        ("Host", "s3.zima.tailnet"),
        ("X-Amz-Date", amz_date),
        ("X-Amz-Content-Sha256", payload_hash.as_str()),
    ];

    let auth = sign_request(
        &creds,
        "PUT",
        "/photos/2026/holiday%20pic.jpg",
        "list-type=2&prefix=2026%2F&delimiter=%2F",
        amz_date,
        &base_headers,
        &payload_hash,
    )
    .expect("sign_request should succeed");

    let parsed = parse_authorization_header(&auth).expect("parse auth header");
    assert_eq!(parsed.access_key, "AKIASEXOSVAULT01");
    assert_eq!(parsed.date, "20261209");
    assert_eq!(parsed.region, "us-east-1");
    assert_eq!(parsed.service, "s3");
    assert_eq!(
        parsed.signed_headers,
        vec!["host", "x-amz-content-sha256", "x-amz-date"]
    );

    let full_headers = [
        ("Host", "s3.zima.tailnet"),
        ("X-Amz-Date", amz_date),
        ("X-Amz-Content-Sha256", payload_hash.as_str()),
        ("Authorization", auth.as_str()),
    ];

    // Valid verification (even with query parameters in different order).
    verify_request(
        &creds,
        "PUT",
        "/photos/2026/holiday%20pic.jpg",
        "prefix=2026%2F&delimiter=%2F&list-type=2",
        &full_headers,
        body,
    )
    .expect("valid SigV4 request must verify");

    // Tampered payload triggers PayloadHashMismatch.
    let err = verify_request(
        &creds,
        "PUT",
        "/photos/2026/holiday%20pic.jpg",
        "list-type=2&prefix=2026%2F&delimiter=%2F",
        &full_headers,
        b"tampered body",
    )
    .unwrap_err();
    assert_eq!(err, S3Error::PayloadHashMismatch);
    assert_eq!(err.http_status(), 403);

    // Wrong secret triggers SignatureDoesNotMatch.
    let bad_creds = SigV4Credentials::new("AKIASEXOSVAULT01", "wrong-secret", "us-east-1");
    let err = verify_request(
        &bad_creds,
        "PUT",
        "/photos/2026/holiday%20pic.jpg",
        "list-type=2&prefix=2026%2F&delimiter=%2F",
        &full_headers,
        body,
    )
    .unwrap_err();
    assert_eq!(err, S3Error::SignatureDoesNotMatch);

    // UNSIGNED-PAYLOAD mode works through S3Gateway::authenticate.
    let unsigned_headers = [
        ("Host", "s3.zima.tailnet"),
        ("X-Amz-Date", amz_date),
        ("X-Amz-Content-Sha256", "UNSIGNED-PAYLOAD"),
    ];
    let unsigned_auth = sign_request(
        &creds,
        "GET",
        "/photos/img.png",
        "",
        amz_date,
        &unsigned_headers,
        "UNSIGNED-PAYLOAD",
    )
    .unwrap();
    let gw = S3Gateway::new(MemoryStorage::new(), vec![creds]);
    let req_hdrs = [
        ("Host", "s3.zima.tailnet"),
        ("X-Amz-Date", amz_date),
        ("X-Amz-Content-Sha256", "UNSIGNED-PAYLOAD"),
        ("Authorization", unsigned_auth.as_str()),
    ];
    gw.authenticate("GET", "/photos/img.png", "", &req_hdrs, b"anything")
        .expect("UNSIGNED-PAYLOAD auth must succeed");
}

#[test]
fn s3_buckets_objects_and_byte_ranges() {
    let mut store = MemoryStorage::new();
    assert_eq!(
        store.create_bucket("Bad_Bucket", 100),
        Err(S3Error::InvalidBucketName)
    );
    store.create_bucket("zima-backups", 1_000).unwrap();
    assert_eq!(
        store.create_bucket("zima-backups", 1_001),
        Err(S3Error::BucketAlreadyExists)
    );

    let buckets_xml = list_buckets_xml(&store.list_buckets());
    let root = sex_dav::xml::parse(&buckets_xml).expect("ListBuckets XML must be valid");
    assert_eq!(root.name, "ListAllMyBucketsResult");
    assert!(buckets_xml.contains("<Name>zima-backups</Name>"));

    let mut meta = BTreeMap::new();
    meta.insert(String::from("x-amz-meta-owner"), String::from("zima"));
    let obj_meta = store
        .put_object(
            "zima-backups",
            "db/snapshot.bin",
            "application/octet-stream",
            meta,
            b"0123456789ABCDEF".to_vec(),
            2_000,
        )
        .unwrap();
    assert_eq!(obj_meta.size, 16);
    assert_eq!(
        obj_meta.metadata.get("x-amz-meta-owner").map(|s| s.as_str()),
        Some("zima")
    );

    // HeadObject
    let head = store.head_object("zima-backups", "db/snapshot.bin").unwrap();
    assert_eq!(head.etag, obj_meta.etag);

    // Full GET
    let full = store.get_object("zima-backups", "db/snapshot.bin", None).unwrap();
    assert_eq!(full.data, b"0123456789ABCDEF");
    assert_eq!(full.content_range, None);

    // Range GET: explicit start-end
    let r1 = store
        .get_object("zima-backups", "db/snapshot.bin", Some("bytes=2-5"))
        .unwrap();
    assert_eq!(r1.data, b"2345");
    assert_eq!(r1.content_range, Some((2, 5, 16)));

    // Range GET: open-ended
    let r2 = store
        .get_object("zima-backups", "db/snapshot.bin", Some("bytes=12-"))
        .unwrap();
    assert_eq!(r2.data, b"CDEF");
    assert_eq!(r2.content_range, Some((12, 15, 16)));

    // Range GET: suffix
    let r3 = store
        .get_object("zima-backups", "db/snapshot.bin", Some("bytes=-4"))
        .unwrap();
    assert_eq!(r3.data, b"CDEF");
    assert_eq!(r3.content_range, Some((12, 15, 16)));

    // Invalid range -> 416
    let err = store
        .get_object("zima-backups", "db/snapshot.bin", Some("bytes=20-30"))
        .unwrap_err();
    assert_eq!(err, S3Error::InvalidRange);
    assert_eq!(err.http_status(), 416);

    // Cannot delete non-empty bucket
    assert_eq!(
        store.delete_bucket("zima-backups"),
        Err(S3Error::BucketNotEmpty)
    );
    store.delete_object("zima-backups", "db/snapshot.bin").unwrap();
    store.delete_bucket("zima-backups").unwrap();
}

#[test]
fn s3_list_objects_v2_pagination_delimiter_and_xml() {
    let mut store = MemoryStorage::new();
    store.create_bucket("media", 10).unwrap();
    for key in [
        "photos/2025/a.jpg",
        "photos/2025/b.jpg",
        "photos/2026/c.jpg",
        "photos/readme.txt",
        "photos/z.txt",
    ] {
        store
            .put_object("media", key, "text/plain", BTreeMap::new(), b"x".to_vec(), 20)
            .unwrap();
    }

    // Page 1 with delimiter='/' and max_keys=2 -> expects common prefixes + objects paginated.
    let page1 = store
        .list_objects_v2(&ListObjectsV2Request {
            bucket: String::from("media"),
            prefix: String::from("photos/"),
            delimiter: Some(String::from("/")),
            continuation_token: None,
            max_keys: 2,
        })
        .unwrap();
    assert!(page1.is_truncated);
    assert_eq!(page1.key_count, 2);
    assert_eq!(page1.common_prefixes, vec!["photos/2025/", "photos/2026/"]);
    assert!(page1.contents.is_empty());
    let tok = page1.next_continuation_token.clone().unwrap();

    let xml1 = list_objects_v2_xml(&page1);
    let parsed1 = sex_dav::xml::parse(&xml1).expect("ListObjectsV2 XML must parse");
    assert_eq!(parsed1.name, "ListBucketResult");
    assert!(xml1.contains("<CommonPrefixes><Prefix>photos/2025/</Prefix></CommonPrefixes>"));

    // Page 2 resumes from continuation token.
    let page2 = store
        .list_objects_v2(&ListObjectsV2Request {
            bucket: String::from("media"),
            prefix: String::from("photos/"),
            delimiter: Some(String::from("/")),
            continuation_token: Some(tok),
            max_keys: 10,
        })
        .unwrap();
    assert!(!page2.is_truncated);
    assert_eq!(page2.contents.len(), 2);
    assert_eq!(page2.contents[0].key, "photos/readme.txt");
    assert_eq!(page2.contents[1].key, "photos/z.txt");
}

#[test]
fn s3_multipart_upload_complete_and_abort() {
    let mut store = MemoryStorage::new();
    store.create_bucket("videos", 1).unwrap();

    let init = store
        .create_multipart_upload("videos", "clip.mp4", "video/mp4", BTreeMap::new(), 100)
        .unwrap();
    let init_xml = initiate_multipart_xml(&init);
    assert!(sex_dav::xml::parse(&init_xml).is_ok());

    let e1 = store
        .upload_part("videos", "clip.mp4", &init.upload_id, 1, b"PART_ONE_".to_vec())
        .unwrap();
    let e2 = store
        .upload_part("videos", "clip.mp4", &init.upload_id, 2, b"PART_TWO".to_vec())
        .unwrap();

    // Out-of-order rejected without destroying upload.
    assert_eq!(
        store.complete_multipart_upload(
            "videos",
            "clip.mp4",
            &init.upload_id,
            &[
                CompletedPart { part_number: 2, etag: e2.clone() },
                CompletedPart { part_number: 1, etag: e1.clone() },
            ],
            200
        ),
        Err(S3Error::InvalidPartOrder)
    );

    // Complete in order.
    let meta = store
        .complete_multipart_upload(
            "videos",
            "clip.mp4",
            &init.upload_id,
            &[
                CompletedPart { part_number: 1, etag: e1 },
                CompletedPart { part_number: 2, etag: e2 },
            ],
            200,
        )
        .unwrap();
    assert_eq!(meta.size, 17);
    assert!(meta.etag.ends_with("-2\""));
    let comp_xml = complete_multipart_xml("videos", &meta);
    assert!(sex_dav::xml::parse(&comp_xml).is_ok());

    let obj = store.get_object("videos", "clip.mp4", None).unwrap();
    assert_eq!(obj.data, b"PART_ONE_PART_TWO");

    // Abort upload cleans up state.
    let init2 = store
        .create_multipart_upload("videos", "cancelled.mp4", "video/mp4", BTreeMap::new(), 300)
        .unwrap();
    store
        .abort_multipart_upload("videos", "cancelled.mp4", &init2.upload_id)
        .unwrap();
    assert_eq!(
        store.upload_part("videos", "cancelled.mp4", &init2.upload_id, 1, b"x".to_vec()),
        Err(S3Error::NoSuchUpload)
    );
}

// ===========================================================================
// 2. Gaze Web Photo & Video Cloud (Immich Replacement) Tests
// ===========================================================================

#[test]
fn gaze_web_dedup_timeline_albums_and_search() {
    let mut gaze = GazeWebIndex::new();

    // 2026-07-04 12:00:00 UTC in ms
    let jul_2026 = (sex_calendar::Date::new(2026, 7, 4).unwrap().days() as u64) * 86_400_000 + 43_200_000;
    // 2026-07-04 18:00:00 UTC in ms
    let jul_2026_eve = jul_2026 + 21_600_000;
    // 2026-06-15 09:00:00 UTC in ms
    let jun_2026 = (sex_calendar::Date::new(2026, 6, 15).unwrap().days() as u64) * 86_400_000 + 32_400_000;

    let id1 = match gaze.ingest_asset(
        IngestAssetRequest {
            owner_id: String::from("alice"),
            device_asset_id: String::from("ios-001"),
            original_filename: String::from("IMG_0001.HEIC"),
            mime_type: String::from("image/heic"),
            kind: MediaKind::Photo,
            storage_key: String::from("orig/001.heic"),
            bytes: 3_200_000,
            checksum_sha256: None,
            uploaded_at_ms: jul_2026 + 1000,
            exif: ExifMetadata {
                taken_at_ms: Some(jul_2026),
                camera_make: String::from("Apple"),
                camera_model: String::from("iPhone 16 Pro"),
                width: 4032,
                height: 3024,
                orientation: 1,
                gps_lat_e7: Some(377_749_000),
                gps_lon_e7: Some(-1_224_194_000),
                ..ExifMetadata::default()
            },
            people: vec![String::from("Alice"), String::from("Bob")],
            tags: vec![String::from("beach"), String::from("summer")],
        },
        Some(b"unique-photo-bytes-1"),
    ) {
        IngestOutcome::Created(id) => id,
        _ => panic!("expected Created"),
    };

    // Duplicate content bytes -> deduplicated!
    let dup = gaze.ingest_asset(
        IngestAssetRequest {
            owner_id: String::from("alice"),
            device_asset_id: String::from("ios-001-reupload"),
            original_filename: String::from("IMG_0001_copy.HEIC"),
            mime_type: String::from("image/heic"),
            kind: MediaKind::Photo,
            storage_key: String::from("orig/001_dup.heic"),
            bytes: 3_200_000,
            checksum_sha256: None,
            uploaded_at_ms: jul_2026 + 5000,
            exif: ExifMetadata::default(),
            people: vec![],
            tags: vec![],
        },
        Some(b"unique-photo-bytes-1"),
    );
    assert_eq!(dup, IngestOutcome::Duplicate(id1));
    assert_eq!(gaze.asset_count(), 1);

    // Attach thumbnail & preview variants.
    assert!(gaze.attach_variant(
        id1,
        VariantRef {
            kind: VariantKind::Thumbnail,
            storage_key: String::from("thumbs/001.webp"),
            width: 250,
            height: 188,
            bytes: 14_200,
            content_type: String::from("image/webp"),
        }
    ));
    assert_eq!(
        gaze.get_asset(id1).unwrap().variant(VariantKind::Thumbnail).unwrap().storage_key,
        "thumbs/001.webp"
    );

    // Second & third assets for timeline bucketing.
    let id2 = match gaze.ingest_asset(
        IngestAssetRequest {
            owner_id: String::from("alice"),
            device_asset_id: String::from("ios-002"),
            original_filename: String::from("VID_0002.MOV"),
            mime_type: String::from("video/quicktime"),
            kind: MediaKind::Video,
            storage_key: String::from("orig/002.mov"),
            bytes: 45_000_000,
            checksum_sha256: None,
            uploaded_at_ms: jul_2026_eve,
            exif: ExifMetadata {
                taken_at_ms: Some(jul_2026_eve),
                camera_make: String::from("Sony"),
                camera_model: String::from("A7IV"),
                width: 3840,
                height: 2160,
                duration_ms: Some(12_500),
                ..ExifMetadata::default()
            },
            people: vec![String::from("Bob")],
            tags: vec![String::from("fireworks")],
        },
        Some(b"unique-video-bytes-2"),
    ) {
        IngestOutcome::Created(id) => id,
        _ => panic!("expected Created"),
    };

    let id3 = match gaze.ingest_asset(
        IngestAssetRequest {
            owner_id: String::from("alice"),
            device_asset_id: String::from("ios-003"),
            original_filename: String::from("IMG_JUNE.JPG"),
            mime_type: String::from("image/jpeg"),
            kind: MediaKind::Photo,
            storage_key: String::from("orig/003.jpg"),
            bytes: 1_800_000,
            checksum_sha256: None,
            uploaded_at_ms: jun_2026,
            exif: ExifMetadata {
                taken_at_ms: Some(jun_2026),
                ..ExifMetadata::default()
            },
            people: vec![],
            tags: vec![String::from("hike")],
        },
        Some(b"unique-photo-bytes-3"),
    ) {
        IngestOutcome::Created(id) => id,
        _ => panic!("expected Created"),
    };

    // Smart upload dedup `/api/assets/check-bulk`.
    let existing_hash = gaze.get_asset(id1).unwrap().checksum_sha256.clone();
    let bulk = gaze.check_bulk(&[
        BulkCheckItem {
            id: String::from("client-1"),
            checksum_sha256: existing_hash,
        },
        BulkCheckItem {
            id: String::from("client-2"),
            checksum_sha256: String::from("0000000000000000000000000000000000000000000000000000000000000000"),
        },
    ]);
    assert_eq!(bulk[0].action, BulkAction::RejectDuplicate);
    assert_eq!(bulk[0].asset_id, Some(id1));
    assert_eq!(bulk[1].action, BulkAction::Accept);
    let bulk_json = check_bulk_json(&bulk);
    assert!(bulk_json.contains("\"action\":\"reject\""));
    assert!(bulk_json.contains("\"action\":\"accept\""));

    // Date-bucketed timeline (Month granularity, newest-first).
    let buckets = gaze.timeline_buckets(Some("alice"), BucketGranularity::Month, false);
    assert_eq!(buckets.len(), 2);
    assert_eq!(buckets[0].time_bucket, "2026-07-01");
    assert_eq!(buckets[0].asset_ids, vec![id2, id1]);
    assert_eq!(buckets[1].time_bucket, "2026-06-01");
    assert_eq!(buckets[1].asset_ids, vec![id3]);
    let timeline_json = timeline_buckets_json(&buckets);
    assert!(timeline_json.contains("\"timeBucket\":\"2026-07-01T00:00:00.000Z\",\"count\":2"));

    // Albums & favorites & multi-facet search.
    let album_id = gaze.create_album("alice", "Summer 2026", "Coastal trip", jul_2026);
    assert!(gaze.add_to_album(album_id, id1));
    assert!(gaze.add_to_album(album_id, id2));
    assert_eq!(gaze.get_album(album_id).unwrap().cover_asset_id, Some(id1));
    assert!(gaze.remove_from_album(album_id, id1));
    assert_eq!(gaze.get_album(album_id).unwrap().cover_asset_id, Some(id2));

    gaze.set_favorite(id1, true);
    let fav_gps = gaze.search(&SearchQuery {
        favorites_only: true,
        has_gps: true,
        person: Some(String::from("alice")),
        ..SearchQuery::default()
    });
    assert_eq!(fav_gps.len(), 1);
    assert_eq!(fav_gps[0].id, id1);

    let sony_vids = gaze.search(&SearchQuery {
        camera: Some(String::from("a7iv")),
        kind: Some(MediaKind::Video),
        ..SearchQuery::default()
    });
    assert_eq!(sony_vids.len(), 1);
    assert_eq!(sony_vids[0].id, id2);
}

// ===========================================================================
// 3. Unified WebDAV / CalDAV / CardDAV + X9 Coordinator Tests
// ===========================================================================

#[test]
fn dav_router_caldav_carddav_webdav_and_sync_collection() {
    let mut router = DavRouter::new();
    router.register_collection("/dav/alice/calendars/home/", CollectionKind::Calendar, "Home", Some("#3366FF"));
    router.register_collection("/dav/alice/contacts/main/", CollectionKind::AddressBook, "Contacts", None);

    let cap = DavCapability::full_access("alice", "/dav/alice/");
    let ro_cap = DavCapability::read_only("alice-ro", "/dav/alice/");

    // Capability confinement: outside scope -> 403.
    let denied = router.handle(
        &cap,
        &DavRequest {
            method: DavMethod::Propfind,
            path: String::from("/dav/bob/calendars/"),
            depth: 1,
            content_type: String::new(),
            if_match: None,
            if_none_match: None,
            body: Vec::new(),
        },
    );
    assert_eq!(denied.status, 403);

    // MKCOL for WebDAV files folder.
    let mk = router.handle(
        &cap,
        &DavRequest {
            method: DavMethod::Mkcol,
            path: String::from("/dav/alice/files/docs/"),
            depth: 0,
            content_type: String::new(),
            if_match: None,
            if_none_match: None,
            body: Vec::new(),
        },
    );
    assert_eq!(mk.status, 201);

    // Read-only capability cannot PUT.
    let ro_put = router.handle(
        &ro_cap,
        &DavRequest {
            method: DavMethod::Put,
            path: String::from("/dav/alice/files/docs/note.txt"),
            depth: 0,
            content_type: String::from("text/plain"),
            if_match: None,
            if_none_match: None,
            body: b"hi".to_vec(),
        },
    );
    assert_eq!(ro_put.status, 403);

    // CalDAV PUT validates iCalendar via sex-calendar::ics::import!
    let bad_ics = router.handle(
        &cap,
        &DavRequest {
            method: DavMethod::Put,
            path: String::from("/dav/alice/calendars/home/bad.ics"),
            depth: 0,
            content_type: String::from("text/calendar"),
            if_match: None,
            if_none_match: None,
            body: b"not a calendar".to_vec(),
        },
    );
    assert_eq!(bad_ics.status, 400);

    let valid_ics = b"BEGIN:VCALENDAR\r\nVERSION:2.0\r\nBEGIN:VEVENT\r\nUID:ev-1@sexos\r\nDTSTART:20261209T150000Z\r\nDTEND:20261209T160000Z\r\nSUMMARY:Server Edition Review\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n";
    let put_ics = router.handle(
        &cap,
        &DavRequest {
            method: DavMethod::Put,
            path: String::from("/dav/alice/calendars/home/ev-1.ics"),
            depth: 0,
            content_type: String::from("text/calendar; charset=utf-8"),
            if_match: None,
            if_none_match: Some(String::from("*")),
            body: valid_ics.to_vec(),
        },
    );
    assert_eq!(put_ics.status, 201);
    let etag1 = put_ics.etag.clone().unwrap();

    // If-None-Match: * rejects duplicate create with 412.
    let dup_ics = router.handle(
        &cap,
        &DavRequest {
            method: DavMethod::Put,
            path: String::from("/dav/alice/calendars/home/ev-1.ics"),
            depth: 0,
            content_type: String::from("text/calendar"),
            if_match: None,
            if_none_match: Some(String::from("*")),
            body: valid_ics.to_vec(),
        },
    );
    assert_eq!(dup_ics.status, 412);

    // CardDAV PUT validates vCard via sex-vcard::parse!
    let valid_vcf = b"BEGIN:VCARD\r\nVERSION:4.0\r\nUID:c-1@sexos\r\nFN:Ada Lovelace\r\nEMAIL:ada@sexos.org\r\nEND:VCARD\r\n";
    let put_vcf = router.handle(
        &cap,
        &DavRequest {
            method: DavMethod::Put,
            path: String::from("/dav/alice/contacts/main/ada.vcf"),
            depth: 0,
            content_type: String::from("text/vcard; charset=utf-8"),
            if_match: None,
            if_none_match: None,
            body: valid_vcf.to_vec(),
        },
    );
    assert_eq!(put_vcf.status, 201);

    // PROPFIND discovery parses cleanly with sex_dav::dav::parse_multistatus!
    let pf = router.handle(
        &cap,
        &DavRequest {
            method: DavMethod::Propfind,
            path: String::from("/dav/alice/calendars/home/"),
            depth: 1,
            content_type: String::from("application/xml"),
            if_match: None,
            if_none_match: None,
            body: sex_dav::dav::propfind_state().into_bytes(),
        },
    );
    assert_eq!(pf.status, 207);
    let ms = sex_dav::dav::parse_multistatus(core::str::from_utf8(&pf.body).unwrap())
        .expect("PROPFIND multistatus must parse via sex-dav");
    assert_eq!(ms.responses.len(), 2);
    assert!(ms.responses[0].is_calendar);
    let sync_tok_1 = ms.responses[0].sync_token.clone().unwrap();
    assert_eq!(ms.responses[1].etag.as_deref(), Some(etag1.as_str()));

    // DELETE event -> REPORT sync-collection from sync_tok_1 returns 404 tombstone!
    let del = router.handle(
        &cap,
        &DavRequest {
            method: DavMethod::Delete,
            path: String::from("/dav/alice/calendars/home/ev-1.ics"),
            depth: 0,
            content_type: String::new(),
            if_match: Some(etag1),
            if_none_match: None,
            body: Vec::new(),
        },
    );
    assert_eq!(del.status, 204);

    let rep = router.handle(
        &cap,
        &DavRequest {
            method: DavMethod::Report,
            path: String::from("/dav/alice/calendars/home/"),
            depth: 1,
            content_type: String::from("application/xml"),
            if_match: None,
            if_none_match: None,
            body: sex_dav::dav::sync_collection(sex_dav::dav::Kind::Calendar, &sync_tok_1)
                .into_bytes(),
        },
    );
    assert_eq!(rep.status, 207);
    let ms_sync = sex_dav::dav::parse_multistatus(core::str::from_utf8(&rep.body).unwrap())
        .expect("REPORT sync-collection must parse via sex-dav");
    assert_eq!(ms_sync.responses.len(), 1);
    assert_eq!(ms_sync.responses[0].status, 404);
    assert_eq!(ms_sync.responses[0].href, "/dav/alice/calendars/home/ev-1.ics");
    assert_ne!(ms_sync.sync_token.as_deref(), Some(sync_tok_1.as_str()));
}

#[test]
fn x9_remote_mount_policy_enforcement() {
    let mut x9 = X9MountCoordinator::new();
    let desc = X9MountCoordinator::zima_narwal_media_mount("cap-zima-ro-01", X9ShareMode::ReadOnly);
    x9.register_mount(desc).unwrap();

    // Must require WireGuard tunnel.
    assert_eq!(
        x9.authorize_access("/srv/media/movies/dune.mkv", false, false),
        Err(X9Error::WireGuardRequired)
    );
    // Read over WireGuard allowed with zero-copy DMA lend + BLAKE3 verification.
    let m = x9
        .authorize_access("/srv/media/movies/dune.mkv", false, true)
        .unwrap();
    assert!(m.policy.dma_lend);
    assert!(m.policy.blake3_verify);
    // Write denied on ReadOnly mount.
    assert_eq!(
        x9.authorize_access("/srv/media/movies/dune.mkv", true, true),
        Err(X9Error::ReadOnlyMount)
    );
    // Deactivating mount blocks access.
    x9.set_active("zima-media", false).unwrap();
    assert_eq!(
        x9.authorize_access("/srv/media/movies/dune.mkv", false, true),
        Err(X9Error::MountInactive)
    );
}

// ===========================================================================
// 4. SMART Disk Health & SEXFS2 CoW Snapshot Retention Tests
// ===========================================================================

#[test]
fn smart_monitor_and_sexfs2_snapshot_retention() {
    let mut monitor = SmartMonitor::new(SmartThresholds::default());

    let healthy_nvme = SmartSample {
        device_id: String::from("nvme0n1"),
        model: String::from("WD_BLACK SN850X 2TB"),
        serial: String::from("SN-001"),
        bus: DriveBus::Nvme,
        temperature_c: 38,
        percentage_used: 4,
        available_spare_pct: 100,
        media_errors: 0,
        reallocated_sectors: 0,
        pending_sectors: 0,
        uncorrectable_errors: 0,
        power_on_hours: 1_200,
        unsafe_shutdowns: 2,
        sampled_at_ms: 10_000,
    };
    let r1 = monitor.ingest_sample(&healthy_nvme);
    assert_eq!(r1.severity, HealthSeverity::Healthy);
    assert_eq!(r1.wear_remaining_pct, 96);
    assert!(r1.alerts.is_empty());

    let warn_sata = SmartSample {
        device_id: String::from("sda"),
        model: String::from("Seagate Exos X20 18TB"),
        serial: String::from("SN-002"),
        bus: DriveBus::Sata,
        temperature_c: 58,
        percentage_used: 10,
        available_spare_pct: 100,
        media_errors: 0,
        reallocated_sectors: 4,
        pending_sectors: 0,
        uncorrectable_errors: 0,
        power_on_hours: 18_400,
        unsafe_shutdowns: 0,
        sampled_at_ms: 10_000,
    };
    let r2 = monitor.ingest_sample(&warn_sata);
    assert_eq!(r2.severity, HealthSeverity::Warning);
    assert_eq!(r2.alerts.len(), 2);
    assert_eq!(monitor.fleet_severity(), HealthSeverity::Warning);

    let crit_nvme = SmartSample {
        device_id: String::from("nvme1n1"),
        model: String::from("Samsung 990 PRO"),
        serial: String::from("SN-003"),
        bus: DriveBus::Nvme,
        temperature_c: 74,
        percentage_used: 97,
        available_spare_pct: 8,
        media_errors: 3,
        reallocated_sectors: 0,
        pending_sectors: 0,
        uncorrectable_errors: 0,
        power_on_hours: 29_000,
        unsafe_shutdowns: 12,
        sampled_at_ms: 10_000,
    };
    let r3 = monitor.ingest_sample(&crit_nvme);
    assert_eq!(r3.severity, HealthSeverity::Critical);
    assert_eq!(r3.alerts.len(), 4);
    assert_eq!(monitor.fleet_severity(), HealthSeverity::Critical);

    // SEXFS2 CoW Snapshot Retention: keep 2 hourly, 2 daily, 1 weekly + pinned.
    let mut sched = SnapshotScheduler::new(RetentionPolicy {
        keep_hourly: 2,
        keep_daily: 2,
        keep_weekly: 1,
        snapshot_interval_secs: 3_600,
    });
    assert!(sched.should_take_snapshot("tank", 1_000_000));

    let base = 1_700_000_000u64;
    let s_pinned = sched.record_snapshot("tank", "pre-ota-v1", base - 30 * 86_400, 10, 500, true);
    let s_old = sched.record_snapshot("tank", "old-auto", base - 20 * 86_400, 11, 400, false);
    let s_day2 = sched.record_snapshot("tank", "day-minus-1", base - 86_400, 12, 300, false);
    let s_hr3 = sched.record_snapshot("tank", "hr-minus-2", base - 7_200, 13, 200, false);
    let s_hr2 = sched.record_snapshot("tank", "hr-minus-1", base - 3_600, 14, 150, false);
    let s_hr1 = sched.record_snapshot("tank", "hr-now", base, 15, 100, false);

    assert!(!sched.should_take_snapshot("tank", base + 1_800));
    assert!(sched.should_take_snapshot("tank", base + 3_600));

    let plan = sched.apply_prune("tank");
    assert!(plan.keep.contains(&s_pinned));
    assert!(plan.keep.contains(&s_hr1));
    assert!(plan.keep.contains(&s_hr2));
    assert!(plan.keep.contains(&s_day2));
    assert!(plan.prune.contains(&s_old));
    assert!(plan.prune.contains(&s_hr3));
    assert_eq!(plan.reclaimed_estimate_blocks, 600);
    assert_eq!(sched.snapshots().len(), plan.keep.len());
}

// ===========================================================================
// 5. Unified VaultEngine Facade Telemetry Test
// ===========================================================================

#[test]
fn vault_engine_unified_telemetry() {
    let mut engine = VaultEngine::new(
        MemoryStorage::new(),
        vec![SigV4Credentials::new("AKIA1", "SECRET1", "us-east-1")],
        SmartThresholds::default(),
        RetentionPolicy::default(),
    );
    engine.s3.storage.create_bucket("vault-data", 1).unwrap();
    engine.dav.register_collection("/dav/me/files/", CollectionKind::Files, "Files", None);
    engine
        .x9
        .register_mount(X9MountCoordinator::zima_narwal_media_mount(
            "tok-1",
            X9ShareMode::ReadWrite,
        ))
        .unwrap();
    engine.snapshots.record_snapshot("tank", "boot", 1000, 1, 64, true);

    let t = engine.telemetry();
    assert_eq!(t.s3_buckets, 1);
    assert_eq!(t.dav_collections, 1);
    assert_eq!(t.x9_active_mounts, 1);
    assert_eq!(t.storage_severity, HealthSeverity::Healthy);
    assert_eq!(t.tracked_snapshots, 1);
}
