// SPDX-License-Identifier: GPL-3.0-only
//! Host unit tests for SOF DMIC capture routing, Bell AudioRouter failover,
//! and RTX GA104 (`#1415`) HDMI audio isolation preconditions.
#[allow(dead_code)]
#[path = "../servers/sexbell/src/mic.rs"]
mod mic;
#[allow(dead_code)]
#[path = "../servers/sexbell/src/routing.rs"]
mod routing;
#[path = "../servers/sexbell/src/hdmi_route.rs"]
mod hdmi_route;

use hdmi_route::*;
use mic::*;
use routing::*;

#[test]
fn sof_dmic_provides_built_in_capture_when_alc289_codec_has_no_mic_pins() {
    // x17 R1 ALC289 reports codec_mics = -1 while Tiger Lake cAVS SOF boots DMIC.
    assert_eq!(card_mic_count(-1, true), 1);
    assert_eq!(card_mic_count(-1, false), -1);
    assert_eq!(card_mic_count(2, true), 3);

    // Priority order: UsbMic > HeadsetJack > SofDmic > InternalCodecMic > LineIn > None.
    assert_eq!(
        select_capture_source(CaptureAvailability {
            usb_mic: false,
            headset_jack: false,
            sof_dmic: true,
            codec_mic_count: 0,
            codec_line_in_only: false,
        }),
        CaptureSource::SofDmic
    );
    assert_eq!(
        select_capture_source(CaptureAvailability {
            usb_mic: false,
            headset_jack: true,
            sof_dmic: true,
            codec_mic_count: 0,
            codec_line_in_only: false,
        }),
        CaptureSource::HeadsetJack
    );
    assert_eq!(
        select_capture_source(CaptureAvailability {
            usb_mic: true,
            headset_jack: true,
            sof_dmic: true,
            codec_mic_count: 1,
            codec_line_in_only: false,
        }),
        CaptureSource::UsbMic
    );
    assert_eq!(select_capture_source(CaptureAvailability::default()), CaptureSource::None);
}

#[test]
fn nvidia_ga104_isolation_boundary_fails_closed_on_missing_iommu_or_gpu_epoch() {
    assert!(is_nvidia_display_audio(0x10de, 0x228b));
    assert!(is_nvidia_display_audio(0x10de, 0x1aef));
    assert!(is_nvidia_display_audio(0x10de, 0x228e));
    assert!(!is_nvidia_display_audio(0x8086, 0x43c8));

    let valid = IsolationBoundary {
        vendor: 0x10de,
        device: 0x228b,
        eld_verified: true,
        gpu_live: true,
        dedicated_dma_region_ok: true,
        dma_peer_pd_none: true,
        dma_address_present: true,
        route_already_active: false,
    };
    assert_eq!(valid.validate(), Ok(()));

    let mut bad_pool = valid;
    bad_pool.dma_peer_pd_none = false;
    assert_eq!(bad_pool.validate(), Err(IsolationRefusal::SharedDmaPoolForbidden));

    let mut no_dma = valid;
    no_dma.dedicated_dma_region_ok = false;
    assert_eq!(no_dma.validate(), Err(IsolationRefusal::MissingDedicatedDmaPool));

    let mut gpu_dead = valid;
    gpu_dead.gpu_live = false;
    assert_eq!(gpu_dead.validate(), Err(IsolationRefusal::GpuNotLive));

    let mut no_eld = valid;
    no_eld.eld_verified = false;
    assert_eq!(no_eld.validate(), Err(IsolationRefusal::EldNotVerified));
}

#[test]
fn peer_poll_handles_live_retry_lost_and_unavailable() {
    assert_eq!(check_peer(Ok(PeerSnapshot { live: true, epoch: 7 }), 7), PeerPoll::Live);
    assert_eq!(check_peer(Ok(PeerSnapshot { live: true, epoch: 8 }), 7), PeerPoll::Lost);
    assert_eq!(check_peer(Ok(PeerSnapshot { live: false, epoch: 7 }), 7), PeerPoll::Lost);
    assert_eq!(check_peer(Err(PEER_RETRY_STATUS), 7), PeerPoll::Retry);
    assert_eq!(check_peer(Err(99), 7), PeerPoll::Unavailable(99));
}

#[test]
fn audio_router_integrates_hdmi_usb_and_speakers_with_fade() {
    let mut r = AudioRouter::new();
    let c0 = r.set_connected(AudioOutput::InternalSpeakers, true);
    assert_eq!(c0.current, Some(AudioOutput::InternalSpeakers));
    assert!(c0.fade_triggered);

    let c1 = r.set_connected(AudioOutput::HdmiAudio, true);
    assert_eq!(c1.current, Some(AudioOutput::HdmiAudio));
    assert!(c1.fade_triggered);

    let mut mix = [[8_000i32, -8_000i32]; 64];
    r.apply_fade_in(&mut mix);
    assert!(mix[0][0] < 500);
    assert_eq!(mix[63], [8_000, -8_000]);
}
