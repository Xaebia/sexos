// SPDX-License-Identifier: GPL-3.0-only
//! Integration tests for `sex-agent` (Engine 6 & 8).

use sex_agent::gateway::{
    decode_ws_frame, encode_mux_frame, AgentBackend, AgentGateway, CapabilityScope, CapabilitySet,
    GatewayError, RateBudget, SessionState, WsOpcode,
};
use sex_agent::local_ai::{
    AiJobStatus, AiTaskKind, ComputeBackend, ComputeDevice, LocalAiDispatcher,
};
use sex_agent::pollers::{BackoffPolicy, DenimSleepHint, PollerEngine, PollerKind, PollerSpec};
use sex_agent::radicle::{
    decode_pkt_lines, encode_pkt_line, is_valid_rid, DelegateRole, GitRef, GitService, PktLine,
    RadicleDelegate, RadicleError, RadicleRepo, RadicleSeedNode, FLUSH_PKT,
};
use sex_agent::vmm_escape::{
    HealthStatus, MicroVmSpec, VmState, VmWorkload, VmmEscapeController, WakeAction,
};
use sex_agent::voice::{
    AudioCodec, AudioFrame, SttProvider, SubtitleFormat, TranscriptSegment, TranscriptionTarget,
    TtsProvider, VadConfig, VadEvent, VoiceRouter,
};
use sex_agent::{webui, AgentEngine};

fn pcm_tone(amplitude: i16, samples: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples * 2);
    for i in 0..samples {
        let val = if i % 2 == 0 { amplitude } else { -amplitude };
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

#[test]
fn gateway_capabilities_budgets_and_narhorn_mux() {
    let mut gw = AgentGateway::new();
    let scope = CapabilityScope::new(
        "soma@sexos.local",
        "mp-soma-77",
        "shibari:soma-strict",
        CapabilitySet::READ_FILES.union(CapabilitySet::VOICE_STREAM),
    )
    .with_prefix("/srv/media/");

    let sid = gw.open_session(
        AgentBackend::NarhornBridge,
        scope,
        RateBudget::new(100, 2, 10_000, 1_000),
        1_000,
    );
    gw.attach_channel(&sid, 7, AgentBackend::VegavisSoma, "soma.voice")
        .unwrap();

    // Allowed capability + allowed prefix
    gw.authorize_and_charge(
        &sid,
        CapabilitySet::READ_FILES,
        Some("/srv/media/clip.mkv"),
        40,
        1_100,
    )
    .unwrap();

    // Disallowed prefix must fail
    assert_eq!(
        gw.authorize_and_charge(
            &sid,
            CapabilitySet::READ_FILES,
            Some("/etc/shadow"),
            10,
            1_200,
        ),
        Err(GatewayError::CapabilityDenied)
    );

    // Disallowed capability must fail
    assert_eq!(
        gw.authorize_and_charge(&sid, CapabilitySet::VMM_CONTROL, None, 10, 1_200),
        Err(GatewayError::CapabilityDenied)
    );

    // Multiplexed narhorn-bridge frame routing consumes 2nd request slot
    let mux_wire = encode_mux_frame(7, b"hello-soma");
    let (backend, ch_id, payload) = gw
        .route_mux_frame(&sid, &mux_wire, CapabilitySet::VOICE_STREAM, 30, 1_300)
        .unwrap();
    assert_eq!(backend, AgentBackend::VegavisSoma);
    assert_eq!(ch_id, 7);
    assert_eq!(payload, b"hello-soma");

    // 3rd request within same 10s window triggers rate limit
    assert_eq!(
        gw.authorize_and_charge(&sid, CapabilitySet::READ_FILES, None, 10, 2_000),
        Err(GatewayError::RateLimitExceeded)
    );
    assert_eq!(gw.get(&sid).unwrap().state, SessionState::Throttled);

    // After window rolls over (11_500ms), rate resets, but token budget (70 + 40 > 100) blocks
    assert_eq!(
        gw.authorize_and_charge(&sid, CapabilitySet::READ_FILES, None, 40, 11_500),
        Err(GatewayError::TokenBudgetExhausted)
    );

    // Remaining 30 tokens still succeed
    gw.authorize_and_charge(&sid, CapabilitySet::READ_FILES, None, 30, 11_600)
        .unwrap();

    // Revocation blocks all further calls
    gw.revoke_session(&sid).unwrap();
    assert_eq!(
        gw.authorize_and_charge(&sid, CapabilitySet::READ_FILES, None, 0, 25_000),
        Err(GatewayError::SessionRevoked)
    );
}

#[test]
fn gateway_ws_masked_client_frame_decode() {
    // Construct a masked RFC 6455 Text frame carrying "ping"
    let mask = [0x37u8, 0xfa, 0x21, 0x3d];
    let plain = b"ping";
    let mut wire = vec![0x81u8, 0x80 | (plain.len() as u8)];
    wire.extend_from_slice(&mask);
    for (i, &b) in plain.iter().enumerate() {
        wire.push(b ^ mask[i & 3]);
    }
    let (frame, consumed) = decode_ws_frame(&wire).unwrap();
    assert_eq!(consumed, wire.len());
    assert!(frame.fin);
    assert_eq!(frame.opcode, WsOpcode::Text);
    assert_eq!(frame.payload, b"ping");
}

#[test]
fn voice_vad_turn_detection_and_whisper_subtitles_and_notes() {
    let mut router = VoiceRouter::new();
    let vsid = router.open_voice_session(
        "eliza-sess-1",
        SttProvider::LocalWhisper,
        TtsProvider::LocalKokoro,
        VadConfig {
            energy_threshold_rms: 400,
            min_speech_frames: 2,
            silence_hangover_ms: 300,
        },
    );

    let mk_frame = |seq: u64, ts: u64, amp: i16| AudioFrame {
        session_id: vsid.clone(),
        seq,
        timestamp_ms: ts,
        sample_rate_hz: 16_000,
        channels: 1,
        codec: AudioCodec::Pcm16Le,
        payload: pcm_tone(amp, 160),
    };

    // Silence frame
    let (ev, job) = router.ingest_audio_frame(&mk_frame(1, 100, 10)).unwrap();
    assert_eq!(ev, VadEvent::Silence);
    assert!(job.is_none());

    // Speech onset (2 frames >= threshold)
    let (ev, _) = router.ingest_audio_frame(&mk_frame(2, 200, 2000)).unwrap();
    assert_eq!(ev, VadEvent::SpeechContinuing);
    let (ev, _) = router.ingest_audio_frame(&mk_frame(3, 250, 2500)).unwrap();
    assert_eq!(ev, VadEvent::SpeechStarted);

    // Silence hangover reached at 250 + 350 = 600ms -> TurnCompleted + auto Whisper job
    let (ev, auto_job_id) = router.ingest_audio_frame(&mk_frame(4, 600, 5)).unwrap();
    assert_eq!(
        ev,
        VadEvent::TurnCompleted {
            turn_id: 1,
            frame_count: 2,
            duration_ms: 400,
        }
    );
    let auto_job_id = auto_job_id.expect("turn completion should enqueue Whisper job");

    // Enqueue lower-priority media subtitles & comms meeting notes
    let sub_job = router.enqueue_transcription(
        TranscriptionTarget::MediaSubtitles {
            media_id: "film-42".into(),
            format: SubtitleFormat::WebVtt,
        },
        "en",
        90_000,
        3,
        610,
    );
    let notes_job = router.enqueue_transcription(
        TranscriptionTarget::CommsMeetingNotes {
            room_id: "standup-core".into(),
            participants: vec!["alice".into(), "bob".into()],
        },
        "en",
        180_000,
        5,
        620,
    );

    // Claiming next job pops highest-priority live voice turn first (priority 10)
    let claimed = router.claim_next_job().unwrap().job_id.clone();
    assert_eq!(claimed, auto_job_id);
    router
        .complete_job(
            &auto_job_id,
            vec![TranscriptSegment {
                start_ms: 0,
                end_ms: 400,
                speaker: None,
                text: "Wake XMeta staging".into(),
            }],
            650,
        )
        .unwrap();
    router
        .attach_tts_response(&vsid, 1, "Waking XMeta now.")
        .unwrap();

    let sess = router.get_session(&vsid).unwrap();
    assert_eq!(sess.turns[0].transcript.as_deref(), Some("Wake XMeta staging"));
    assert_eq!(
        sess.turns[0].tts_response_text.as_deref(),
        Some("Waking XMeta now.")
    );

    // Complete subtitles & meeting notes and verify WebVTT, SRT, and Markdown rendering
    router
        .complete_job(
            &sub_job,
            vec![TranscriptSegment {
                start_ms: 1_500,
                end_ms: 4_250,
                speaker: None,
                text: "Welcome to SexOS.".into(),
            }],
            700,
        )
        .unwrap();
    let vtt = router.get_job(&sub_job).unwrap().render_webvtt();
    assert!(vtt.starts_with("WEBVTT\n\n"));
    assert!(vtt.contains("00:00:01.500 --> 00:00:04.250\nWelcome to SexOS."));
    let srt = router.get_job(&sub_job).unwrap().render_srt();
    assert!(srt.contains("1\n00:00:01,500 --> 00:00:04,250\nWelcome to SexOS."));

    router
        .complete_job(
            &notes_job,
            vec![TranscriptSegment {
                start_ms: 12_000,
                end_ms: 18_000,
                speaker: Some("alice".into()),
                text: "Ship Engine 6 today.".into(),
            }],
            750,
        )
        .unwrap();
    let md = router.get_job(&notes_job).unwrap().render_meeting_notes();
    assert!(md.contains("standup-core"));
    assert!(md.contains("**alice**: Ship Engine 6 today."));
}

#[test]
fn pollers_dedup_exponential_backoff_and_denim_sleep_hints() {
    let mut engine = PollerEngine::new(4, 15_000, 256);
    engine.register(
        PollerSpec {
            id: "tweet-fetcher".into(),
            name: "Tweet Fetcher".into(),
            kind: PollerKind::TweetFetcher,
            url: "https://api.x.local/tweets".into(),
            interval_ms: 60_000,
            backoff: BackoffPolicy {
                base_ms: 5_000,
                max_ms: 20_000,
                multiplier: 2,
            },
            enabled: true,
        },
        1_000,
    );
    engine.register(
        PollerSpec {
            id: "iss-proxy".into(),
            name: "ISS Proxy".into(),
            kind: PollerKind::IssProxy,
            url: "https://api.wheretheiss.at/v1/satellites/25544".into(),
            interval_ms: 30_000,
            backoff: BackoffPolicy::default(),
            enabled: true,
        },
        5_000,
    );

    // At t=1_000, tweet-fetcher is due -> Denim Active
    assert_eq!(engine.due_pollers(1_000), vec!["tweet-fetcher".to_string()]);
    assert_eq!(engine.next_sleep_hint(1_000), DenimSleepHint::Active);

    // Success with dedup
    let first = engine
        .record_success("tweet-fetcher", 1_000, &["tw-1", "tw-2", "tw-1"])
        .unwrap();
    assert_eq!(first, vec!["tw-1".to_string(), "tw-2".to_string()]);
    assert_eq!(engine.get("tweet-fetcher").unwrap().dedup_hits, 1);

    // Now earliest is iss-proxy at 5_000 -> gap is 4_000ms (< 15_000) -> LightIdle
    assert_eq!(
        engine.next_sleep_hint(1_000),
        DenimSleepHint::LightIdle { sleep_ms: 4_000 }
    );

    // Run iss-proxy at 5_000 -> next is 35_000 -> gap is 30_000ms (>= 15_000) -> Denim AggressiveIdle!
    engine
        .record_success("iss-proxy", 5_000, &["iss-pos-1"])
        .unwrap();
    assert_eq!(
        engine.next_sleep_hint(5_000),
        DenimSleepHint::AggressiveIdle {
            sleep_ms: 30_000,
            compressible_pages_hint: 256,
        }
    );

    // Exponential backoff on consecutive failures (5s -> 10s -> 20s -> capped 20s)
    assert_eq!(
        engine.record_failure("tweet-fetcher", 61_000, "502").unwrap(),
        5_000
    );
    assert_eq!(
        engine.record_failure("tweet-fetcher", 66_000, "502").unwrap(),
        10_000
    );
    assert_eq!(
        engine.record_failure("tweet-fetcher", 76_000, "502").unwrap(),
        20_000
    );
    assert_eq!(
        engine.record_failure("tweet-fetcher", 96_000, "502").unwrap(),
        20_000
    );
}

#[test]
fn local_ai_vram_budget_and_gpu_to_cpu_fallback() {
    let mut ai = LocalAiDispatcher::new();
    ai.register_device(ComputeDevice {
        backend: ComputeBackend::SexGpuNv,
        name: "sexgpu-nv".into(),
        total_vram_mb: 8_192,
        reserved_vram_mb: 1_024,
        used_vram_mb: 0,
        healthy: true,
        temperature_c: 55,
    });
    ai.register_device(ComputeDevice {
        backend: ComputeBackend::SexCuda,
        name: "sex-cuda".into(),
        total_vram_mb: 4_096,
        reserved_vram_mb: 0,
        used_vram_mb: 0,
        healthy: true,
        temperature_c: 52,
    });

    // Job 1 (6000 MiB LLM) -> fits on SexGpuNv (7168 available)
    let j1 = ai.submit_job(
        AiTaskKind::LlmCompletion {
            model: "qwen-7b".into(),
            prompt_tokens: 512,
            max_tokens: 1024,
        },
        Some(6_000),
        10,
        false,
        100,
    );
    // Job 2 (2000 MiB Whisper) -> doesn't fit on SexGpuNv (1168 left), spills to SexCuda
    let j2 = ai.submit_job(
        AiTaskKind::WhisperStt {
            model: "whisper-large-v3".into(),
            audio_ms: 15_000,
            language: Some("en".into()),
        },
        Some(2_000),
        8,
        true,
        101,
    );
    // Job 3 (3000 MiB CLIP) -> neither GPU has 3000 MiB left -> spills to CpuFallback
    let j3 = ai.submit_job(
        AiTaskKind::ClipEmbedding {
            model: "clip-vit-l14".into(),
            vault_asset_id: "gaze:img-99".into(),
            dimensions: 768,
        },
        Some(3_000),
        5,
        true,
        102,
    );

    assert_eq!(ai.dispatch_next(200), Some((j1.clone(), ComputeBackend::SexGpuNv)));
    assert_eq!(ai.dispatch_next(201), Some((j2.clone(), ComputeBackend::SexCuda)));
    assert_eq!(ai.dispatch_next(202), Some((j3.clone(), ComputeBackend::CpuFallback)));

    assert_eq!(
        ai.device(ComputeBackend::SexGpuNv).unwrap().available_vram_mb(),
        1_168
    );

    // Completing j1 releases 6000 MiB VRAM back to SexGpuNv
    ai.finish_job(&j1, true, "completed 412 tokens", 500).unwrap();
    assert_eq!(ai.job(&j1).unwrap().status, AiJobStatus::Completed);
    assert_eq!(
        ai.device(ComputeBackend::SexGpuNv).unwrap().available_vram_mb(),
        7_168
    );
}

#[test]
fn radicle_seed_smart_http_advertise_and_upload_pack() {
    assert!(is_valid_rid("rad:z3gqcJUoA1n9HaHKufZs5FCSGazv5"));
    assert!(!is_valid_rid("rad:invalid"));
    assert!(!is_valid_rid("git:z3gqcJUoA1n9HaHKufZs5FCSGazv5"));

    let mut node = RadicleSeedNode::default();
    let oid = "0123456789abcdef0123456789abcdef01234567";
    node.register_repo(RadicleRepo {
        rid: "rad:z3gqcJUoA1n9HaHKufZs5FCSGazv5".into(),
        name: "sexos".into(),
        description: "SexOS monorepo".into(),
        default_branch: "main".into(),
        delegates: vec![RadicleDelegate {
            did: "did:key:z6MkZima123".into(),
            alias: "zima".into(),
            role: DelegateRole::Maintainer,
        }],
        refs: vec![
            GitRef {
                name: "HEAD".into(),
                oid: oid.into(),
            },
            GitRef {
                name: "refs/heads/main".into(),
                oid: oid.into(),
            },
        ],
        public: true,
        pack_bytes: 1_048_576,
        last_synced_ms: 1_000,
    })
    .unwrap();

    // Lookup by name, .git suffix, and RID
    assert!(node.find_repo("sexos").is_some());
    assert!(node.find_repo("sexos.git").is_some());
    assert!(node.find_repo("rad:z3gqcJUoA1n9HaHKufZs5FCSGazv5").is_some());

    // Advertise refs for git-upload-pack
    let adv = node.advertise_refs("sexos", GitService::UploadPack).unwrap();
    let lines = decode_pkt_lines(&adv).unwrap();
    assert_eq!(lines[0], PktLine::Data(b"# service=git-upload-pack\n".to_vec()));
    assert_eq!(lines[1], PktLine::Flush);
    assert!(matches!(&lines[2], PktLine::Data(b) if String::from_utf8_lossy(b).contains("agent=sex-agent/0.1")));

    // git-receive-pack is disabled on read-only seed
    assert_eq!(
        node.advertise_refs("sexos", GitService::ReceivePack),
        Err(RadicleError::ReceivePackDisabled)
    );

    // Upload-pack negotiation
    let mut req = Vec::new();
    req.extend_from_slice(&encode_pkt_line(format!("want {} multi_ack_detailed\n", oid).as_bytes()));
    req.extend_from_slice(FLUSH_PKT);
    req.extend_from_slice(&encode_pkt_line(b"done\n"));
    let resp = node.handle_upload_pack("sexos", &req).unwrap();
    let resp_lines = decode_pkt_lines(&resp).unwrap();
    assert_eq!(resp_lines[0], PktLine::Data(b"NAK\n".to_vec()));
    assert!(resp_lines
        .iter()
        .any(|p| matches!(p, PktLine::Data(b) if b.starts_with(b"\x01PACK"))));

    // Unknown OID rejected
    let bad_req = encode_pkt_line(b"want ffffffffffffffffffffffffffffffffffffffff\n");
    assert!(matches!(
        node.handle_upload_pack("sexos", &bad_req),
        Err(RadicleError::UnknownObjectId(_))
    ));
}

#[test]
fn vmm_escape_on_demand_wake_and_denim_deep_freeze() {
    let mut vmm = VmmEscapeController::new();
    vmm.register_vm(
        MicroVmSpec {
            id: "vm-xmeta".into(),
            name: "xmeta".into(),
            workload: VmWorkload::XMeta,
            listen_host: "xmeta.sexos.local".into(),
            listen_port: 8401,
            memory_mb: 512,
            vcpus: 2,
            idle_timeout_ms: 60_000,
        },
        VmState::DeepFrozen,
        1_000,
    );

    assert_eq!(vmm.frozen_count(), 1);
    assert_eq!(vmm.running_count(), 0);

    // Incoming HTTP hit on host wakes VM from Denim DeepFreeze
    let (vm_id, action) = vmm.on_endpoint_hit("xmeta.sexos.local", 80, 2_000).unwrap();
    assert_eq!(vm_id, "vm-xmeta");
    assert!(matches!(action, WakeAction::WokeFromDeepFreeze { .. }));
    assert_eq!(vmm.running_count(), 1);

    // Second hit sees AlreadyRunning
    let action2 = vmm.on_traffic_hit("vm-xmeta", 10_000).unwrap();
    assert_eq!(action2, WakeAction::AlreadyRunning);

    // Before idle timeout (69_999ms) nothing freezes
    assert!(vmm.tick_idle_timers(69_999).is_empty());

    // At 70_000ms (60_000ms since last hit), Denim DeepFreeze hibernates it
    let frozen = vmm.tick_idle_timers(70_000);
    assert_eq!(frozen, vec!["vm-xmeta".to_string()]);
    assert_eq!(vmm.get("vm-xmeta").unwrap().state, VmState::DeepFrozen);
    assert!(vmm.get("vm-xmeta").unwrap().freeze_stats.frozen_pages > 0);

    // Wake again then mark unreachable via healthcheck
    vmm.on_traffic_hit("vm-xmeta", 80_000).unwrap();
    vmm.record_healthcheck("vm-xmeta", HealthStatus::Unreachable { checked_ms: 81_000 })
        .unwrap();
    assert_eq!(vmm.get("vm-xmeta").unwrap().state, VmState::Unhealthy);
}

#[test]
fn engine_http_router_and_zero_cdn_webui() {
    let html = webui::render_dashboard_html();
    assert!(html.contains("sex-agent"));
    assert!(html.contains("drag-vmm DeepFreeze"));
    assert!(!html.contains("https://"));
    assert!(!html.contains("http://"));

    let mut eng = AgentEngine::bootstrap_default(10_000);

    let root = eng.handle_http("GET", "/", b"", 10_000);
    assert_eq!(root.status, 200);
    assert!(root.content_type.starts_with("text/html"));

    let health = eng.handle_http("GET", "/health", b"", 10_000);
    assert_eq!(health.status, 200);
    assert!(String::from_utf8_lossy(&health.body).contains("\"status\":\"ok\""));

    let status = eng.handle_http("GET", "/api/status", b"", 10_000);
    assert_eq!(status.status, 200);
    let status_str = String::from_utf8_lossy(&status.body);
    assert!(status_str.contains("\"gateway\":"));
    assert!(status_str.contains("\"voice\":"));
    assert!(status_str.contains("\"pollers\":"));
    assert!(status_str.contains("\"local_ai\":"));
    assert!(status_str.contains("\"radicle\":"));
    assert!(status_str.contains("\"vmm\":"));

    // Wake and freeze via HTTP API
    let wake = eng.handle_http("POST", "/api/vmm/vm-xmeta/wake", b"", 10_500);
    assert_eq!(wake.status, 200);
    assert_eq!(eng.vmm.running_count(), 1);

    let freeze = eng.handle_http("POST", "/api/vmm/vm-xmeta/freeze", b"", 11_000);
    assert_eq!(freeze.status, 200);
    assert_eq!(eng.vmm.running_count(), 0);

    // Git smart-HTTP ref advertisement for `sexos`
    let git_refs = eng.handle_http(
        "GET",
        "/git/sexos/info/refs?service=git-upload-pack",
        b"",
        11_000,
    );
    assert_eq!(git_refs.status, 200);
    assert_eq!(
        git_refs.content_type,
        "application/x-git-upload-pack-advertisement"
    );

    // Unknown route -> 404
    let missing = eng.handle_http("GET", "/nonexistent", b"", 11_000);
    assert_eq!(missing.status, 404);
}
