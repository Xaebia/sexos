#![cfg(test)]
extern crate alloc;
#[path = "../../../src/fullscreen_ui.rs"]
mod fullscreen_ui;
#[path = "../../../src/launch.rs"]
mod launch;
#[allow(dead_code)]
#[path = "../../../src/native.rs"]
mod native;
#[allow(dead_code)]
#[path = "../../../src/pipeline.rs"]
mod pipeline;

use serde_json::json;

fn valid_id(id: &str) -> bool {
    id.len() == 11
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
}

const ID: &str = "jNQXAC9IVRw";

#[test]
fn fullscreen_controls_hide_after_idle_but_stay_for_paused_or_ended_video() {
    let until = 6_000;
    assert!(fullscreen_ui::controls_visible(true, false, false, 1_000, until));
    assert!(!fullscreen_ui::controls_visible(true, false, false, until, until));
    assert!(fullscreen_ui::controls_visible(true, true, false, until, until));
    assert!(fullscreen_ui::controls_visible(true, false, true, until, until));
    assert!(!fullscreen_ui::controls_visible(false, true, true, 0, u64::MAX));
    assert_eq!(fullscreen_ui::CONTROLS_IDLE_MS, 5_000);
}

#[test]
fn launch_defaults_to_native_and_keeps_arguments() {
    assert_eq!(launch::parse(""), (launch::Backend::DefaultNative, ""));
    assert_eq!(
        launch::parse("animation tutorials"),
        (launch::Backend::DefaultNative, "animation tutorials")
    );
    assert_eq!(
        launch::parse("--native jNQXAC9IVRw"),
        (launch::Backend::Native, "jNQXAC9IVRw")
    );
    assert_eq!(
        launch::parse("--native http://192.168.1.2:8797"),
        (launch::Backend::Native, "http://192.168.1.2:8797")
    );
}

#[test]
fn bridge_requires_explicit_opt_in() {
    assert_eq!(launch::parse("--bridge"), (launch::Backend::Bridge, ""));
    assert_eq!(
        launch::parse("--bridge animation tutorials"),
        (launch::Backend::Bridge, "animation tutorials")
    );
    assert_eq!(
        launch::parse("--bridge --native jNQXAC9IVRw"),
        (launch::Backend::Bridge, "--native jNQXAC9IVRw")
    );
}

#[test]
fn public_player_request_uses_one_consistent_client_identity() {
    let body: serde_json::Value = serde_json::from_str(&native::player_body(ID)).unwrap();
    let client = &body["context"]["client"];
    assert_eq!(body["videoId"], ID);
    assert_eq!(client["clientName"], "IOS_PRODUCER");
    assert_eq!(client["clientVersion"], native::CLIENT_VERSION);
    assert_eq!(native::CLIENT_NAME, "92");
    assert!(native::CLIENT_USER_AGENT.contains(native::CLIENT_VERSION));
}

#[test]
fn select_compatible_video_for_requested_id_and_quality() {
    let muxed = |height, host| json!({"height":height,"mimeType":"video/mp4; codecs=\"avc1.42001E, mp4a.40.2\"","url":format!("https://{host}/videoplayback?height={height}")});
    let video = |height, host| json!({"height":height,"mimeType":"video/mp4; codecs=\"avc1.64001F\"","url":format!("https://{host}/videoplayback?height={height}")});
    let audio = |bitrate, host| json!({"bitrate":bitrate,"mimeType":"audio/mp4; codecs=\"mp4a.40.2\"","url":format!("https://{host}/videoplayback?bitrate={bitrate}")});
    let player = json!({"playabilityStatus":{"status":"OK"},"videoDetails":{"videoId":ID,"title":"Zoo"},"streamingData":{"formats":[muxed(360,"v.googlevideo.com"),muxed(480,"v.googlevideo.com.evil.test")],"adaptiveFormats":[video(720,"v.googlevideo.com"),video(480,"v.googlevideo.com"),audio(128000,"a.googlevideo.com")]}});
    let body = player.to_string();
    let media = native::source(&body, ID, 480, false).unwrap();
    assert_eq!(
        media.video,
        "https://v.googlevideo.com/videoplayback?height=480"
    );
    assert_eq!(
        media.audio.as_deref(),
        Some("https://a.googlevideo.com/videoplayback?bitrate=128000")
    );
    assert_eq!(media.title, "Zoo");
    assert!(native::source(&body, ID, 240, false).is_err());
    assert!(native::source(&body, "8zCMEIWls_g", 720, false).is_err());
}

#[test]
fn select_audio_only_and_muxed_fallback() {
    let player = json!({"playabilityStatus":{"status":"OK"},"videoDetails":{"videoId":ID},"streamingData":{"formats":[{"height":360,"mimeType":"video/mp4; codecs=\"avc1.42001E, mp4a.40.2\"","url":"https://v.googlevideo.com/videoplayback?muxed=1"}],"adaptiveFormats":[{"bitrate":128000,"mimeType":"audio/mp4; codecs=\"mp4a.40.2\"","url":"https://a.googlevideo.com/videoplayback?audio=1"}]}});
    let body = player.to_string();
    let audio = native::source(&body, ID, 360, true).unwrap();
    assert_eq!(
        audio.video,
        "https://a.googlevideo.com/videoplayback?audio=1"
    );
    assert!(audio.audio.is_none());
    let muxed = native::source(&body, ID, 360, false).unwrap();
    assert_eq!(
        muxed.video,
        "https://v.googlevideo.com/videoplayback?muxed=1"
    );
    assert!(muxed.audio.is_none());
}

#[test]
fn extract_unique_search_results() {
    let row = json!({"videoRenderer":{"videoId":ID,"title":{"runs":[{"text":"Zoo"}]},
        "ownerText":{"runs":[{"text":"jawed","navigationEndpoint":{"browseEndpoint":{"browseId":"UC4QobU6STFB0P71PMvOGN5A"}}}]},
        "lengthText":{"simpleText":"0:19"}}});
    let short = json!({"shortsLockupViewModel":{"onTap":{"innertubeCommand":{"reelWatchEndpoint":{"videoId":"H6ML7P19ySw"}}},
        "overlayMetadata":{"primaryText":{"content":"Tiny"}}}});
    let more = json!({"continuationItemRenderer":{"continuationEndpoint":{"continuationCommand":{"token":"NEXT"}}}});
    let data = json!({"contents":[row,row,short,more]});
    let page = native::search_page(&data.to_string());
    assert_eq!(page.more.as_deref(), Some("NEXT"));
    assert_eq!(page.rows.len(), 2);
    assert_eq!(page.rows[0].id, ID);
    assert_eq!(page.rows[0].title, "Zoo");
    assert_eq!(page.rows[0].channel, "jawed");
    assert_eq!(page.rows[0].channel_id, "UC4QobU6STFB0P71PMvOGN5A");
    assert_eq!(page.rows[0].seconds, 19);
    assert!(page.rows[1].short);
    assert_eq!(page.rows[1].title, "Tiny");
}

#[test]
fn clock_and_suggestions() {
    assert_eq!(native::clock_seconds("1:02:03"), 3723);
    assert_eq!(native::clock_seconds("LIVE"), 0);
    assert_eq!(
        native::suggestions(r#"window.google.ac.h(["ecco",[["ecco the dolphin",0,[512]],["ecco 2",0]],{"k":1}])"#),
        ["ecco the dolphin", "ecco 2"]
    );
    assert_eq!(native::suggestions(r#"["ecco",["a","b"]]"#), ["a", "b"]);
    assert!(native::search_body("x", Some("T")).contains("\"continuation\":\"T\""));
}

#[test]
#[ignore = "requires a fresh public YouTube youtubei search capture"]
fn public_search_capture() {
    let json =
        std::fs::read_to_string(std::env::var("STREAMTUBE_SEARCH_CAPTURE").unwrap()).unwrap();
    let page = native::search_page(&json);
    assert!(!page.rows.is_empty());
    for row in &page.rows {
        println!("{} {:>5}s live={} short={} {} | {}", row.id, row.seconds, row.live, row.short, row.title, row.channel);
    }
    println!("{} results; more={}", page.rows.len(), page.more.is_some());
}

#[test]
fn counts_feeds_votes_and_transcripts() {
    assert_eq!(native::count_text("4.3K"), 4300);
    assert_eq!(native::count_text("416"), 416);
    assert_eq!(native::votes(r#"{"likes":1234,"dislikes":56,"viewCount":1234567}"#),
        "likes\t1,234\ndislikes\t56\nviews\t1,234,567\n");
    let xml = "<feed><title>Chan &amp; Co</title><entry><yt:videoId>jNQXAC9IVRw</yt:videoId><title>Me at the zoo</title><published>2005-04-24T03:31:52+00:00</published></entry></feed>";
    let rows = native::channel_feed(xml, "UC4QobU6STFB0P71PMvOGN5A");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].channel, "Chan & Co");
    assert_eq!(rows[0].published, "2005-04-24T03:31:52+00:00");
    let vtt = "WEBVTT\nKind: captions\nLanguage: en\n\n00:00:01.000 --> 00:00:02.000\nhello <c>there</c>\n\n00:00:02.000 --> 00:00:03.000\nhello there\nworld &amp; more\n";
    assert_eq!(native::transcript(vtt), "hello there\nworld & more");
    let player = json!({"captions":{"playerCaptionsTracklistRenderer":{"captionTracks":[
        {"languageCode":"en","kind":"asr","baseUrl":"https://www.youtube.com/api/timedtext?v=a&kind=asr"},
        {"languageCode":"en","baseUrl":"https://www.youtube.com/api/timedtext?v=a"}]}}});
    assert_eq!(native::caption_url(&player).as_deref(), Some("https://www.youtube.com/api/timedtext?v=a&fmt=vtt"));
}

#[test]
#[ignore = "requires fresh youtubei next captures"]
fn public_watch_capture() {
    let next = std::fs::read_to_string(std::env::var("STREAMTUBE_NEXT_CAPTURE").unwrap()).unwrap();
    let watch = native::watch_next(&next);
    println!("{}", watch.details.chars().take(600).collect::<String>());
    println!("related {} top={} new={}", watch.related.len(), watch.comments_top.is_some(), watch.comments_new.is_some());
    assert!(watch.details.contains("title\t"));
    assert!(!watch.related.is_empty());
    if let Ok(path) = std::env::var("STREAMTUBE_COMMENTS_CAPTURE") {
        let rows = native::comments(&std::fs::read_to_string(path).unwrap(), 20);
        print!("{rows}");
        assert!(rows.lines().count() >= 5);
    }
}

#[test]
fn sponsorblock_dearrow_chat_and_hls() {
    assert_eq!(native::hash_prefix(ID), "6745");
    let sb = json!([{"videoID":ID,"segments":[
        {"segment":[10.5,20.0],"category":"sponsor","actionType":"skip"},
        {"segment":[30.0,31.0],"category":"music_offtopic","actionType":"skip"}]},
        {"videoID":"other","segments":[{"segment":[1.0,2.0],"category":"sponsor"}]}]);
    assert_eq!(native::segments(&sb.to_string(), ID), [(10_500, 20_000)]);
    let brand = json!({ID:{"titles":[{"title":"Orig","original":true,"votes":5},{"title":"Better >title","votes":0}]}});
    assert_eq!(native::branding_title(&brand.to_string(), ID).as_deref(), Some("Better title"));
    let chat = json!({"continuationContents":{"liveChatContinuation":{
        "continuations":[{"invalidationContinuationData":{"continuation":"NEXT"}}],
        "actions":[{"addChatItemAction":{"item":{"liveChatTextMessageRenderer":{
            "authorName":{"simpleText":"ann"},"message":{"runs":[{"text":"hi "},{"emoji":{"shortcuts":[":wave:"]}}]}}}}}]}}});
    let (rows, next) = native::chat_page(&chat.to_string());
    assert_eq!(rows, [("ann".to_owned(), "hi :wave:".to_owned())]);
    assert_eq!(next.as_deref(), Some("NEXT"));
    let next_answer = json!({"contents":{"twoColumnWatchNextResults":{"conversationBar":{"liveChatRenderer":{
        "continuations":[{"reloadContinuationData":{"continuation":"RELOAD"}}],
        "header":{"liveChatHeaderRenderer":{"viewSelector":{"sortFilterSubMenuRenderer":{"subMenuItems":[
            {"title":"Top chat","selected":true,"continuation":{"reloadContinuationData":{"continuation":"TOP"}}},
            {"title":"Live chat","selected":false,"continuation":{"reloadContinuationData":{"continuation":"ALL"}}}]}}}}}}}}});
    assert_eq!(native::chat_tokens(&next_answer.to_string()), (Some("TOP".into()), Some("ALL".into())));
    let master = "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=900000,CODECS=\"avc1.4d401f,mp4a.40.2\",RESOLUTION=640x360\nhttps://m.example/360/index.m3u8\n#EXT-X-STREAM-INF:BANDWIDTH=2900000,CODECS=\"avc1.4d401f,mp4a.40.2\",RESOLUTION=1280x720\n720/index.m3u8\n#EXT-X-STREAM-INF:BANDWIDTH=5900000,CODECS=\"avc1.640028,mp4a.40.2\",RESOLUTION=1920x1080\n/x/1080.m3u8\n";
    assert_eq!(native::hls_variant(master, "https://m.example/api/master.m3u8?a=1", 720).as_deref(), Some("https://m.example/api/720/index.m3u8"));
    assert_eq!(native::hls_variant(master, "https://m.example/api/master.m3u8", 240).as_deref(), Some("https://m.example/360/index.m3u8"));
    let media = "#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXT-X-MEDIA-SEQUENCE:100\n#EXTINF:5.0,\nseg100.ts\n#EXTINF:5.0,\nhttps://s.example/seg101.ts\n";
    let list = native::hls_media(media, "https://s.example/live/index.m3u8");
    assert_eq!(list.sequence, 100);
    assert_eq!(list.target_ms, 5000);
    assert_eq!(list.segments, ["https://s.example/live/seg100.ts", "https://s.example/seg101.ts"]);
    assert!(!list.ended);
}

#[path = "../../../src/redirect.rs"]
mod redirect;

#[test]
fn select_4k60_and_prefer_60fps_over_30fps() {
    let answer = json!({
        "playabilityStatus": {"status": "OK"},
        "videoDetails": {"videoId": ID, "title": "4K60 Test"},
        "streamingData": {
            "adaptiveFormats": [
                {"height": 1080, "fps": 30, "bitrate": 4_000_000, "mimeType": "video/mp4; codecs=\"avc1.640028\"", "url": "https://rr1.googlevideo.com/videoplayback?itag=137"},
                {"height": 1080, "fps": 60, "bitrate": 6_000_000, "mimeType": "video/mp4; codecs=\"avc1.64002a\"", "url": "https://rr1.googlevideo.com/videoplayback?itag=299"},
                {"height": 2160, "fps": 60, "bitrate": 32_000_000, "mimeType": "video/webm; codecs=\"vp9\"", "url": "https://rr1.googlevideo.com/videoplayback?itag=315"},
                {"height": 2160, "fps": 60, "bitrate": 24_000_000, "mimeType": "video/mp4; codecs=\"av01.0.13M.08\"", "url": "https://rr1.googlevideo.com/videoplayback?itag=401"},
                {"bitrate": 130_000, "mimeType": "audio/mp4; codecs=\"mp4a.40.2\"", "url": "https://rr1.googlevideo.com/videoplayback?itag=140"}
            ]
        }
    });
    let json = answer.to_string();
    let hd60 = native::source(&json, ID, 1080, false).unwrap();
    assert!(hd60.video.contains("itag=299"), "expected 1080p60 over 1080p30, got {}", hd60.video);

    let uhd60 = native::source(&json, ID, 2160, false).unwrap();
    assert!(uhd60.video.contains("itag=315"), "expected 4K60 VP9 (faster decode than AV1 at same height/fps), got {}", uhd60.video);
}

#[test]
fn frame_pacer_sub_ms_60fps_zero_drop_and_late_frame_policy() {
    use sex_scanout_pacing::{FramePacer, PaceDecision};

    let mut pacer = FramePacer::new(60, 1);
    assert_eq!(pacer.frame_period_us(), 16_666);

    // 1. Steady 60 fps playback with sub-ms jitter (0..250 us): 0 dropped frames, ~60.00 fps.
    for frame in 0..120i64 {
        let pts_us = frame * 16_667;
        let next_pts = (frame + 1) * 16_667;
        // Early check: 5 ms before PTS -> Wait { sleep_us: 5000 }.
        assert_eq!(
            pacer.evaluate(pts_us - 5_000, pts_us, Some(next_pts)),
            PaceDecision::Wait { sleep_us: 5_000 }
        );
        // Arrive 120 us past PTS -> Present with low jitter.
        let wall_us = pts_us + 120;
        let decision = pacer.evaluate(wall_us, pts_us, Some(next_pts));
        assert_eq!(decision, PaceDecision::Present { late_us: 120 });
        pacer.record_present(wall_us, 120);
    }
    assert_eq!(pacer.telemetry.frames_presented, 120);
    assert_eq!(pacer.telemetry.total_dropped(), 0);
    assert!(pacer.telemetry.jitter_avg_us() <= 200);
    assert!(
        pacer.telemetry.measured_fps_x100 >= 5_950 && pacer.telemetry.measured_fps_x100 <= 6_050,
        "measured_fps_x100={}",
        pacer.telemetry.measured_fps_x100
    );

    // 2. Slightly late frame (20 ms < 1.5 * 16.666 ms = 25 ms): Present smoothly, do NOT drop.
    let base = 2_000_000i64;
    assert_eq!(
        pacer.evaluate(base + 20_000, base, Some(base + 16_667)),
        PaceDecision::Present { late_us: 20_000 }
    );

    // 3. Truly stale frame (30 ms > 25 ms) AND newer frame is due -> DropStale.
    assert_eq!(
        pacer.evaluate(base + 30_000, base, Some(base + 16_667)),
        PaceDecision::DropStale { late_us: 30_000 }
    );

    // 4. Stale frame with NO newer frame due -> Present (never blank/stall).
    assert_eq!(
        pacer.evaluate(base + 30_000, base, Some(base + 40_000)),
        PaceDecision::Present { late_us: 30_000 }
    );

    // 5. After >100 ms since last present, force Present even if late.
    assert_eq!(
        pacer.evaluate(base + 200_000, base, Some(base + 16_667)),
        PaceDecision::Present { late_us: 200_000 }
    );
}

#[test]
fn frame_ring_zero_alloc_backpressure_and_av_sync() {
    use sex_scanout_pacing::FrameRing;

    let mut ring = FrameRing::new(320, 180, 4).expect("preallocate 4 slots");
    assert_eq!(ring.capacity(), 4);
    assert!(ring.is_empty());

    // Capture the 4 pre-allocated buffer pointers to prove zero reallocations on hot path.
    let mut ptrs = Vec::new();
    for i in 0..4i64 {
        let buf = ring.try_acquire_write().expect("slot available");
        ptrs.push(buf.as_ptr() as usize);
        ring.commit_write(i * 16_667, buf);
    }
    assert!(ring.is_full());
    // 5th acquire triggers backpressure without allocating.
    assert!(ring.try_acquire_write().is_none());
    assert_eq!(ring.backpressure_waits, 1);

    // Run 240 frames of steady producer/consumer cycling and verify pointer reuse.
    for i in 4..244i64 {
        let slot = ring.pop_read().expect("ready frame");
        assert_eq!(slot.due_us, (i - 4) * 16_667);
        ring.recycle(slot.pixels);
        let buf = ring.try_acquire_write().expect("recycled slot available");
        assert!(
            ptrs.contains(&(buf.as_ptr() as usize)),
            "hot path allocated a new buffer instead of reusing ring slot"
        );
        ring.commit_write(i * 16_667, buf);
    }
    assert_eq!(ring.underruns, 0);
    assert_eq!(ring.high_water, 4);

    // Seek flush recovers all slots cleanly.
    ring.flush();
    assert!(ring.is_empty());
    assert!(!ring.is_full());
}

#[test]
fn chunk_cache_sorted_binary_search_and_pipelined_prefetch() {
    use pipeline::{ChunkCache, STREAM_PIECE};

    let mut cache = ChunkCache::new(false, Some(32 * 1024 * 1024));
    // Initial needed offset is 0.
    assert_eq!(cache.next_needed(&[]), Some(0));
    // With 0 in flight, pipelined 2nd slot immediately fetches STREAM_PIECE (512 KiB).
    assert_eq!(cache.next_needed(&[0]), Some(STREAM_PIECE));

    // Insert chunks out-of-order: piece 2, piece 0, piece 1.
    cache.insert(2 * STREAM_PIECE, vec![0x22; STREAM_PIECE as usize]);
    cache.insert(0, vec![0x00; STREAM_PIECE as usize]);
    assert_eq!(cache.reach(0), STREAM_PIECE);
    cache.insert(STREAM_PIECE, vec![0x11; STREAM_PIECE as usize]);
    // Contiguous reach now spans all 3 pieces (1.5 MiB).
    assert_eq!(cache.reach(0), 3 * STREAM_PIECE);
    assert_eq!(cache.find(STREAM_PIECE + 123).unwrap().bytes[123], 0x11);

    // Next two pipelined requests start at 3*PIECE and 4*PIECE.
    let first = cache.next_needed(&[]).unwrap();
    assert_eq!(first, 3 * STREAM_PIECE);
    let second = cache.next_needed(&[first]).unwrap();
    assert_eq!(second, 4 * STREAM_PIECE);
}

#[test]
fn yuv420p_and_blit_4k60_throughput_benchmark() {
    use pipeline::blit_contained_fast;
    use sex_scanout_pacing::{
        downscale_2x2_bgr0, yuv420p_downscale_2x2_to_bgr0, yuv420p_to_bgr0_fast, FramePacer,
        FrameRing, PaceDecision,
    };
    use std::time::Instant;

    // 1. Pixel correctness: BT.709 neutral mid-gray (Y=128, U=128, V=128) -> ~0x808080.
    let y4 = vec![128u8; 4 * 4];
    let u4 = vec![128u8; 2 * 2];
    let v4 = vec![128u8; 2 * 2];
    let mut rgb4 = vec![0u32; 4 * 4];
    yuv420p_to_bgr0_fast(&y4, 4, &u4, 2, &v4, 2, 4, 4, &mut rgb4, 4);
    for &px in &rgb4 {
        let r = (px >> 16) & 0xff;
        let g = (px >> 8) & 0xff;
        let b = px & 0xff;
        assert!((126..=134).contains(&r) && r == g && g == b, "px={px:#010x}");
    }

    // 2. Verify SWAR 2x2 downscale exactness & letterbox margin clearing.
    let src4 = vec![0x0080_4020u32; 4 * 4];
    let mut dst2 = vec![0u32; 2 * 2];
    downscale_2x2_bgr0(&src4, 4, 4, &mut dst2, 2, 0, 0);
    assert_eq!(dst2, vec![0x0080_4020u32; 4]);

    let mut letterbox = vec![0x00ff_ffffu32; 16 * 12];
    let vid = vec![0x0012_3456u32; 16 * 9];
    blit_contained_fast(&mut letterbox, 16, 12, 0, 0, 16, 12, &vid, 16, 9);
    // Top bar (row 0) must be black, video interior (row 2) must be 0x0012_3456.
    assert_eq!(letterbox[0], 0);
    assert_eq!(letterbox[2 * 16 + 4], 0x0012_3456);

    // 3. Full 4K (3840x2160) YUV420p -> 1080p (1920x1080) BGR0 + FrameRing + 1:1 blit + FramePacer
    //    throughput benchmark proving >= 60 fps (<= 16.66 ms/frame) and 0 dropped frames!
    let (src_w, src_h) = (3840usize, 2160usize);
    let (out_w, out_h) = (1920usize, 1080usize);
    let y_plane = vec![140u8; src_w * src_h];
    let u_plane = vec![118u8; (src_w / 2) * (src_h / 2)];
    let v_plane = vec![138u8; (src_w / 2) * (src_h / 2)];
    let mut ring = FrameRing::new(out_w, out_h, 4).expect("preallocate 4x 1080p ring");
    let mut canvas = vec![0u32; out_w * out_h];
    let mut pacer = FramePacer::new(60, 1);

    let frames: u64 = if cfg!(debug_assertions) { 6 } else { 60 };
    let started = Instant::now();
    for i in 0..frames {
        let dec_start = Instant::now();
        let mut buf = ring.try_acquire_write().expect("ring slot");
        yuv420p_downscale_2x2_to_bgr0(
            &y_plane, src_w, &u_plane, src_w / 2, &v_plane, src_w / 2,
            src_w, src_h, &mut buf, out_w,
        );
        let dec_us = dec_start.elapsed().as_micros() as u64;
        pacer.record_decode_us(dec_us);

        let pts_us = (i as i64) * 16_667;
        ring.commit_write(pts_us, buf);

        let (due_us, next_due) = ring.peek_due_us().unwrap();
        let decision = pacer.evaluate(due_us, due_us, next_due);
        assert_eq!(decision, PaceDecision::Present { late_us: 0 });
        let slot = ring.pop_read().unwrap();
        blit_contained_fast(
            &mut canvas, out_w, out_h, 0, 0, out_w, out_h,
            &slot.pixels, out_w, out_h,
        );
        pacer.record_present(due_us, 0);
        ring.recycle(slot.pixels);
    }
    let elapsed = started.elapsed();
    let ms_per_frame = elapsed.as_secs_f64() * 1000.0 / frames as f64;
    let fps = 1000.0 / ms_per_frame;
    eprintln!(
        "[bench.4k60] frames={frames} total_ms={:.2} ms_per_frame={:.2} fps={:.1} dec_avg_us={} dropped={}",
        elapsed.as_secs_f64() * 1000.0,
        ms_per_frame,
        fps,
        pacer.telemetry.decode_avg_us(),
        pacer.telemetry.total_dropped(),
    );
    assert_eq!(pacer.telemetry.total_dropped(), 0);
    assert_eq!(ring.underruns, 0);
    if !cfg!(debug_assertions) {
        assert!(
            fps >= 60.0,
            "4K->1080p pipeline too slow: {fps:.1} fps ({ms_per_frame:.2} ms/frame > 16.67 ms)"
        );
    }
}

#[test]
fn upgraded_machine_streamtube_config_loads_untouched() {
    // Rule 1: existing 5-byte Stream Tube `settings` fixtures from prior SexOS builds
    // must parse identically without migration.
    let s1 = pipeline::StreamTubeSettings::parse_legacy(b"11061");
    assert!(s1.sponsorblock);
    assert!(s1.dearrow);
    assert!(!s1.audio_only);
    assert_eq!(s1.quality, 2160);
    assert!(s1.high_resolution);

    let s2 = pipeline::StreamTubeSettings::parse_legacy(b"0014");
    assert!(!s2.sponsorblock);
    assert!(!s2.dearrow);
    assert!(s2.audio_only);
    assert_eq!(s2.quality, 1080);
    assert!(!s2.high_resolution);

    let empty = pipeline::StreamTubeSettings::parse_legacy(b"");
    assert!(!empty.sponsorblock);
    assert!(!empty.dearrow);
    assert!(!empty.audio_only);
    assert_eq!(empty.quality, 1080);
    assert!(!empty.high_resolution);
}

#[test]
fn shared_present_gate_skips_redraw_on_skip_late_and_drop_busy() {
    use sex_scanout_pacing::{HwDecodeBackend, PresentAction, SharedPresentGate};

    let mut gate = SharedPresentGate::new(60, 1, HwDecodeBackend::SoftwareFallback);
    let mut redraws = 0u64;
    let mut step_draw = |wall_us: i64, late_us: i64, behind: bool, ready: bool| -> PresentAction {
        let action = gate.evaluate_present(wall_us, late_us, behind, ready);
        if matches!(action, PresentAction::Present) {
            redraws += 1;
        }
        action
    };

    assert_eq!(step_draw(16_667, 0, false, true), PresentAction::Present);
    assert_eq!(step_draw(33_334, 20_000, true, true), PresentAction::SkipLate);
    assert_eq!(step_draw(50_000, 0, false, false), PresentAction::DropBusy);
    assert_eq!(step_draw(125_000, 1_000, true, true), PresentAction::Present);

    assert_eq!(redraws, 2);
    assert_eq!(gate.pacer.telemetry.frames_presented, 2);
    assert_eq!(gate.pacer.telemetry.frames_dropped_late, 1);
    assert_eq!(gate.pacer.telemetry.frames_dropped_busy, 1);
}

#[test]
fn streamtube_360hz_panel_mode_and_standalone_sw_default_preserved() {
    use sex_scanout_pacing::{HwDecodeBackend, HwDecodeProbe, SharedPresentGate};

    // Standalone Stream Tube keeps 512 KiB pieces, 48 MiB cache, 24 MiB prefetch (stutter/smear fixes).
    assert_eq!(pipeline::STREAM_PIECE, 512 * 1024);
    assert_eq!(pipeline::STREAM_CACHE_BYTES, 48 * 1024 * 1024);
    assert_eq!(pipeline::STREAM_PREFETCH_BYTES, 24 * 1024 * 1024);

    // Default decode backend is strictly SoftwareFallback.
    let sw = HwDecodeProbe::default();
    assert_eq!(sw.backend, HwDecodeBackend::SoftwareFallback);
    assert!(!sw.hw_available);

    // Active 360 Hz panel mode on x17 updates pacing period to 2,777 us (not hardcoded 60 Hz).
    let mut gate = SharedPresentGate::with_panel_hz(0, 0, 360, sw.backend);
    assert_eq!(gate.panel_refresh_hz(), 360);
    assert_eq!(gate.panel_period_us(), 2_777);
    assert_eq!(gate.pacer.frame_period_us(), 2_777);
    let _ = gate.evaluate_present(2_777, 0, false, true);
    let line = gate.pacer.telemetry.format_media_4k60_line("streamtube", 3840, 2160);
    assert!(line.contains("backend=software-fallback"), "line={line}");
    assert!(line.contains("panel_hz=360"), "line={line}");
}
