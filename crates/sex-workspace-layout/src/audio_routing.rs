//! Deterministic audio sink & microphone auto-router with user-pin override,
//! stream state preservation across hotplugs, and fail-closed hardware
//! mic-shutter enforcement.

use alloc::string::String;
use alloc::vec::Vec;

/// Q1.15 fixed-point gain representing complete silence (0.0).
pub const GAIN_MUTE_Q15: u16 = 0;
/// Q1.15 fixed-point gain representing unity / 100% (1.0 = 32768).
pub const GAIN_UNITY_Q15: u16 = 32_768;

/// Unique identifier for a physical or virtual audio endpoint.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AudioDeviceId(pub u32);

/// Unique identifier for an active application audio stream.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamId(pub u64);

/// Audio output sink class ordered by deterministic priority:
/// `BluetoothLeAudio > UsbHeadset > HdmiTv > BuiltinSpeakers`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AudioSinkKind {
    BluetoothLeAudio,
    UsbHeadset,
    HdmiTv,
    BuiltinSpeakers,
}

impl AudioSinkKind {
    /// Returns the deterministic priority rank (higher value = higher priority).
    pub fn priority(self) -> u8 {
        match self {
            Self::BluetoothLeAudio => 4,
            Self::UsbHeadset => 3,
            Self::HdmiTv => 2,
            Self::BuiltinSpeakers => 1,
        }
    }
}

/// Audio capture source class ordered by deterministic priority:
/// `BluetoothLeMic > UsbHeadsetMic > BuiltinMic`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AudioSourceKind {
    BluetoothLeMic,
    UsbHeadsetMic,
    BuiltinMic,
}

impl AudioSourceKind {
    /// Returns the deterministic priority rank (higher value = higher priority).
    pub fn priority(self) -> u8 {
        match self {
            Self::BluetoothLeMic => 3,
            Self::UsbHeadsetMic => 2,
            Self::BuiltinMic => 1,
        }
    }
}

/// A connected audio output sink.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioSink {
    pub id: AudioDeviceId,
    pub kind: AudioSinkKind,
    pub name: String,
}

/// A connected audio capture source (microphone).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioSource {
    pub id: AudioDeviceId,
    pub kind: AudioSourceKind,
    pub name: String,
}

/// An active application playback stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaybackStream {
    pub id: StreamId,
    pub app_name: String,
    /// Q1.15 fixed-point volume (`0..=32768`).
    pub volume_q15: u16,
    pub muted: bool,
    pub routed_sink: Option<AudioDeviceId>,
}

impl PlaybackStream {
    /// Returns the effective Q1.15 playback volume (`0` if muted or unrouted).
    pub fn effective_volume_q15(&self) -> u16 {
        if self.muted || self.routed_sink.is_none() {
            GAIN_MUTE_Q15
        } else {
            self.volume_q15.min(GAIN_UNITY_Q15)
        }
    }
}

/// An active application microphone capture stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureStream {
    pub id: StreamId,
    pub app_name: String,
    /// Q1.15 fixed-point capture gain requested by the application (`0..=32768`).
    pub requested_gain_q15: u16,
    pub muted: bool,
    pub routed_source: Option<AudioDeviceId>,
}

/// Errors returned by [`AudioRouteManager`] operations.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AudioRouteError {
    DeviceNotFound(AudioDeviceId),
    DuplicateDevice(AudioDeviceId),
    StreamNotFound(StreamId),
    DuplicateStream(StreamId),
}

/// Deterministic audio sink & microphone auto-router with fail-closed hardware
/// mic-shutter enforcement.
#[derive(Clone, Debug)]
pub struct AudioRouteManager {
    sinks: Vec<AudioSink>,
    sources: Vec<AudioSource>,
    active_sink: Option<AudioDeviceId>,
    active_source: Option<AudioDeviceId>,
    pinned_sink: Option<AudioDeviceId>,
    playback_streams: Vec<PlaybackStream>,
    capture_streams: Vec<CaptureStream>,
    /// Hardware kill-switch / mic-shutter state. When `true`, ALL capture
    /// streams are fail-closed silent (`effective_mic_gain_q15 == 0`).
    pub hw_mic_shutter_muted: bool,
}

impl Default for AudioRouteManager {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioRouteManager {
    /// Creates an empty audio route manager with mic shutter open (`false`).
    pub fn new() -> Self {
        Self {
            sinks: Vec::new(),
            sources: Vec::new(),
            active_sink: None,
            active_source: None,
            pinned_sink: None,
            playback_streams: Vec::new(),
            capture_streams: Vec::new(),
            hw_mic_shutter_muted: false,
        }
    }

    /// Returns the currently active output sink ID, if any sink is connected.
    pub fn active_sink(&self) -> Option<AudioDeviceId> {
        self.active_sink
    }

    /// Returns the currently active capture source ID, if any source is connected.
    pub fn active_source(&self) -> Option<AudioDeviceId> {
        self.active_source
    }

    /// Returns the user-pinned sink override, if set.
    pub fn pinned_sink(&self) -> Option<AudioDeviceId> {
        self.pinned_sink
    }

    /// Returns all connected output sinks.
    pub fn sinks(&self) -> &[AudioSink] {
        &self.sinks
    }

    /// Returns all connected capture sources.
    pub fn sources(&self) -> &[AudioSource] {
        &self.sources
    }

    /// Returns all active playback streams.
    pub fn playback_streams(&self) -> &[PlaybackStream] {
        &self.playback_streams
    }

    /// Returns all active capture streams.
    pub fn capture_streams(&self) -> &[CaptureStream] {
        &self.capture_streams
    }

    /// Looks up a playback stream by [`StreamId`].
    pub fn playback_stream(&self, id: StreamId) -> Option<&PlaybackStream> {
        self.playback_streams.iter().find(|s| s.id == id)
    }

    /// Looks up a capture stream by [`StreamId`].
    pub fn capture_stream(&self, id: StreamId) -> Option<&CaptureStream> {
        self.capture_streams.iter().find(|s| s.id == id)
    }

    /// Hotplugs an output sink and re-evaluates active sink routing while
    /// preserving all playback stream volumes and mute states.
    pub fn connect_sink(&mut self, sink: AudioSink) -> Result<Option<AudioDeviceId>, AudioRouteError> {
        if self.sinks.iter().any(|s| s.id == sink.id) {
            return Err(AudioRouteError::DuplicateDevice(sink.id));
        }
        self.sinks.push(sink);
        self.recompute_sink_routing();
        Ok(self.active_sink)
    }

    /// Unplugs an output sink. If the disconnected sink was user-pinned, the
    /// pin is cleared cleanly and routing falls back deterministically by priority.
    pub fn disconnect_sink(&mut self, id: AudioDeviceId) -> Result<Option<AudioDeviceId>, AudioRouteError> {
        let idx = self
            .sinks
            .iter()
            .position(|s| s.id == id)
            .ok_or(AudioRouteError::DeviceNotFound(id))?;
        self.sinks.remove(idx);

        if self.pinned_sink == Some(id) {
            self.pinned_sink = None;
        }

        self.recompute_sink_routing();
        Ok(self.active_sink)
    }

    /// Pins playback routing to a specific connected sink, overriding automatic
    /// priority selection until unpinned or disconnected.
    pub fn pin_sink(&mut self, id: AudioDeviceId) -> Result<(), AudioRouteError> {
        if !self.sinks.iter().any(|s| s.id == id) {
            return Err(AudioRouteError::DeviceNotFound(id));
        }
        self.pinned_sink = Some(id);
        self.recompute_sink_routing();
        Ok(())
    }

    /// Clears any user-pinned sink override and immediately restores automatic
    /// priority routing.
    pub fn unpin_sink(&mut self) -> Option<AudioDeviceId> {
        self.pinned_sink = None;
        self.recompute_sink_routing();
        self.active_sink
    }

    /// Hotplugs a capture source and re-evaluates capture routing.
    /// Does NOT bypass [`Self::hw_mic_shutter_muted`].
    pub fn connect_source(
        &mut self,
        source: AudioSource,
    ) -> Result<Option<AudioDeviceId>, AudioRouteError> {
        if self.sources.iter().any(|s| s.id == source.id) {
            return Err(AudioRouteError::DuplicateDevice(source.id));
        }
        self.sources.push(source);
        self.recompute_source_routing();
        Ok(self.active_source)
    }

    /// Unplugs a capture source and reroutes capture streams to the next
    /// highest-priority source (or `None` if no sources remain).
    pub fn disconnect_source(
        &mut self,
        id: AudioDeviceId,
    ) -> Result<Option<AudioDeviceId>, AudioRouteError> {
        let idx = self
            .sources
            .iter()
            .position(|s| s.id == id)
            .ok_or(AudioRouteError::DeviceNotFound(id))?;
        self.sources.remove(idx);
        self.recompute_source_routing();
        Ok(self.active_source)
    }

    /// Registers an application playback stream and routes it to the active sink.
    pub fn add_playback_stream(
        &mut self,
        id: StreamId,
        app_name: String,
        volume_q15: u16,
        muted: bool,
    ) -> Result<(), AudioRouteError> {
        if self.playback_streams.iter().any(|s| s.id == id) {
            return Err(AudioRouteError::DuplicateStream(id));
        }
        self.playback_streams.push(PlaybackStream {
            id,
            app_name,
            volume_q15: volume_q15.min(GAIN_UNITY_Q15),
            muted,
            routed_sink: self.active_sink,
        });
        Ok(())
    }

    /// Registers an application capture stream and routes it to the active source.
    pub fn add_capture_stream(
        &mut self,
        id: StreamId,
        app_name: String,
        requested_gain_q15: u16,
        muted: bool,
    ) -> Result<(), AudioRouteError> {
        if self.capture_streams.iter().any(|s| s.id == id) {
            return Err(AudioRouteError::DuplicateStream(id));
        }
        self.capture_streams.push(CaptureStream {
            id,
            app_name,
            requested_gain_q15: requested_gain_q15.min(GAIN_UNITY_Q15),
            muted,
            routed_source: self.active_source,
        });
        Ok(())
    }

    /// Sets the hardware mic-shutter state. When `true`, all capture streams
    /// are immediately fail-closed silent (`effective_mic_gain_q15 == 0`).
    pub fn set_hw_mic_shutter_muted(&mut self, muted: bool) {
        self.hw_mic_shutter_muted = muted;
    }

    /// Returns the effective Q1.15 capture gain for a stream.
    ///
    /// Fail-closed guarantee: when `self.hw_mic_shutter_muted` is `true`, this
    /// ALWAYS returns `0` (`GAIN_MUTE_Q15`) regardless of stream gain, mute
    /// flag, or source hotplug state.
    pub fn effective_mic_gain_q15(&self, stream_id: StreamId) -> u16 {
        if self.hw_mic_shutter_muted {
            return GAIN_MUTE_Q15;
        }
        match self.capture_stream(stream_id) {
            Some(stream) if !stream.muted && stream.routed_source.is_some() => {
                stream.requested_gain_q15.min(GAIN_UNITY_Q15)
            }
            _ => GAIN_MUTE_Q15,
        }
    }

    /// Handles an application request to change its capture gain, returning the
    /// resulting effective Q1.15 gain (always `0` while hardware mic-shutter is engaged).
    pub fn set_capture_gain_q15(
        &mut self,
        stream_id: StreamId,
        gain_q15: u16,
    ) -> Result<u16, AudioRouteError> {
        let stream = self
            .capture_streams
            .iter_mut()
            .find(|s| s.id == stream_id)
            .ok_or(AudioRouteError::StreamNotFound(stream_id))?;
        stream.requested_gain_q15 = gain_q15.min(GAIN_UNITY_Q15);
        Ok(self.effective_mic_gain_q15(stream_id))
    }

    /// Handles an application request to change its software capture mute flag,
    /// returning the resulting effective Q1.15 gain (always `0` while hardware
    /// mic-shutter is engaged).
    pub fn set_capture_muted(
        &mut self,
        stream_id: StreamId,
        muted: bool,
    ) -> Result<u16, AudioRouteError> {
        let stream = self
            .capture_streams
            .iter_mut()
            .find(|s| s.id == stream_id)
            .ok_or(AudioRouteError::StreamNotFound(stream_id))?;
        stream.muted = muted;
        Ok(self.effective_mic_gain_q15(stream_id))
    }

    fn recompute_sink_routing(&mut self) {
        let next_sink = if let Some(pinned) = self.pinned_sink {
            if self.sinks.iter().any(|s| s.id == pinned) {
                Some(pinned)
            } else {
                self.pinned_sink = None;
                self.pick_highest_priority_sink()
            }
        } else {
            self.pick_highest_priority_sink()
        };

        self.active_sink = next_sink;
        for stream in &mut self.playback_streams {
            // Preserve volume_q15 and muted while rerouting sink.
            stream.routed_sink = next_sink;
        }
    }

    fn pick_highest_priority_sink(&self) -> Option<AudioDeviceId> {
        self.sinks
            .iter()
            .max_by(|a, b| {
                a.kind
                    .priority()
                    .cmp(&b.kind.priority())
                    .then_with(|| b.id.cmp(&a.id))
            })
            .map(|s| s.id)
    }

    fn recompute_source_routing(&mut self) {
        let next_source = self
            .sources
            .iter()
            .max_by(|a, b| {
                a.kind
                    .priority()
                    .cmp(&b.kind.priority())
                    .then_with(|| b.id.cmp(&a.id))
            })
            .map(|s| s.id);

        self.active_source = next_source;
        for stream in &mut self.capture_streams {
            stream.routed_source = next_source;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    const SINK_SPEAKERS: AudioDeviceId = AudioDeviceId(1);
    const SINK_HDMI_TV: AudioDeviceId = AudioDeviceId(2);
    const SINK_USB_HEADSET: AudioDeviceId = AudioDeviceId(3);
    const SINK_BT_HEADPHONES: AudioDeviceId = AudioDeviceId(4);

    const SRC_BUILTIN_MIC: AudioDeviceId = AudioDeviceId(10);
    const SRC_USB_MIC: AudioDeviceId = AudioDeviceId(11);
    const SRC_BT_MIC: AudioDeviceId = AudioDeviceId(12);

    fn sink(id: AudioDeviceId, kind: AudioSinkKind, name: &str) -> AudioSink {
        AudioSink {
            id,
            kind,
            name: name.to_string(),
        }
    }

    fn source(id: AudioDeviceId, kind: AudioSourceKind, name: &str) -> AudioSource {
        AudioSource {
            id,
            kind,
            name: name.to_string(),
        }
    }

    #[test]
    fn sink_priority_order_bt_gt_usb_gt_hdmi_gt_builtin() {
        assert!(AudioSinkKind::BluetoothLeAudio.priority() > AudioSinkKind::UsbHeadset.priority());
        assert!(AudioSinkKind::UsbHeadset.priority() > AudioSinkKind::HdmiTv.priority());
        assert!(AudioSinkKind::HdmiTv.priority() > AudioSinkKind::BuiltinSpeakers.priority());
    }

    #[test]
    fn automatic_hotplug_upgrade_and_unplug_fallback() {
        let mut mgr = AudioRouteManager::new();

        assert_eq!(
            mgr.connect_sink(sink(SINK_SPEAKERS, AudioSinkKind::BuiltinSpeakers, "x17 Speakers")).unwrap(),
            Some(SINK_SPEAKERS)
        );
        assert_eq!(
            mgr.connect_sink(sink(SINK_HDMI_TV, AudioSinkKind::HdmiTv, "LG 4K TV HDMI")).unwrap(),
            Some(SINK_HDMI_TV)
        );
        assert_eq!(
            mgr.connect_sink(sink(SINK_USB_HEADSET, AudioSinkKind::UsbHeadset, "USB-C DAC")).unwrap(),
            Some(SINK_USB_HEADSET)
        );
        assert_eq!(
            mgr.connect_sink(sink(SINK_BT_HEADPHONES, AudioSinkKind::BluetoothLeAudio, "BT LE Buds")).unwrap(),
            Some(SINK_BT_HEADPHONES)
        );

        // Unplug in descending priority order; must step down deterministically.
        assert_eq!(mgr.disconnect_sink(SINK_BT_HEADPHONES).unwrap(), Some(SINK_USB_HEADSET));
        assert_eq!(mgr.disconnect_sink(SINK_USB_HEADSET).unwrap(), Some(SINK_HDMI_TV));
        assert_eq!(mgr.disconnect_sink(SINK_HDMI_TV).unwrap(), Some(SINK_SPEAKERS));
        assert_eq!(mgr.disconnect_sink(SINK_SPEAKERS).unwrap(), None);
    }

    #[test]
    fn reroute_preserves_app_playback_volume_and_mute_state() {
        let mut mgr = AudioRouteManager::new();
        mgr.connect_sink(sink(SINK_SPEAKERS, AudioSinkKind::BuiltinSpeakers, "Speakers")).unwrap();

        let music = StreamId(1);
        let browser = StreamId(2);
        mgr.add_playback_stream(music, "Qupid".to_string(), 24_576, false).unwrap();
        mgr.add_playback_stream(browser, "Browser".to_string(), 16_384, true).unwrap();

        // Plug in Bluetooth headphones -> streams reroute, volume & mute preserved.
        mgr.connect_sink(sink(SINK_BT_HEADPHONES, AudioSinkKind::BluetoothLeAudio, "BT")).unwrap();

        let s_music = mgr.playback_stream(music).unwrap();
        assert_eq!(s_music.routed_sink, Some(SINK_BT_HEADPHONES));
        assert_eq!(s_music.volume_q15, 24_576);
        assert!(!s_music.muted);
        assert_eq!(s_music.effective_volume_q15(), 24_576);

        let s_browser = mgr.playback_stream(browser).unwrap();
        assert_eq!(s_browser.routed_sink, Some(SINK_BT_HEADPHONES));
        assert_eq!(s_browser.volume_q15, 16_384);
        assert!(s_browser.muted);
        assert_eq!(s_browser.effective_volume_q15(), GAIN_MUTE_Q15);

        // Unplug BT -> reroutes back to speakers, volume & mute still intact.
        mgr.disconnect_sink(SINK_BT_HEADPHONES).unwrap();
        assert_eq!(mgr.playback_stream(music).unwrap().routed_sink, Some(SINK_SPEAKERS));
        assert_eq!(mgr.playback_stream(music).unwrap().volume_q15, 24_576);
        assert!(mgr.playback_stream(browser).unwrap().muted);
    }

    #[test]
    fn pinned_sink_override_ignores_higher_priority_plug() {
        let mut mgr = AudioRouteManager::new();
        mgr.connect_sink(sink(SINK_SPEAKERS, AudioSinkKind::BuiltinSpeakers, "Speakers")).unwrap();
        mgr.connect_sink(sink(SINK_HDMI_TV, AudioSinkKind::HdmiTv, "LG TV")).unwrap();

        // User pins LG TV HDMI output.
        mgr.pin_sink(SINK_HDMI_TV).unwrap();
        assert_eq!(mgr.active_sink(), Some(SINK_HDMI_TV));

        // Plugging in higher-priority Bluetooth headphones must NOT steal routing.
        mgr.connect_sink(sink(SINK_BT_HEADPHONES, AudioSinkKind::BluetoothLeAudio, "BT")).unwrap();
        assert_eq!(mgr.active_sink(), Some(SINK_HDMI_TV));
        assert_eq!(mgr.pinned_sink(), Some(SINK_HDMI_TV));
    }

    #[test]
    fn pinned_sink_unplug_clears_pin_and_falls_back() {
        let mut mgr = AudioRouteManager::new();
        mgr.connect_sink(sink(SINK_SPEAKERS, AudioSinkKind::BuiltinSpeakers, "Speakers")).unwrap();
        mgr.connect_sink(sink(SINK_HDMI_TV, AudioSinkKind::HdmiTv, "LG TV")).unwrap();
        mgr.connect_sink(sink(SINK_BT_HEADPHONES, AudioSinkKind::BluetoothLeAudio, "BT")).unwrap();

        mgr.pin_sink(SINK_HDMI_TV).unwrap();
        assert_eq!(mgr.active_sink(), Some(SINK_HDMI_TV));

        // Unplugging pinned HDMI TV clears the pin and falls back to highest-priority (BT).
        let active = mgr.disconnect_sink(SINK_HDMI_TV).unwrap();
        assert_eq!(mgr.pinned_sink(), None);
        assert_eq!(active, Some(SINK_BT_HEADPHONES));
    }

    #[test]
    fn unpin_sink_immediately_restores_priority_routing() {
        let mut mgr = AudioRouteManager::new();
        mgr.connect_sink(sink(SINK_SPEAKERS, AudioSinkKind::BuiltinSpeakers, "Speakers")).unwrap();
        mgr.connect_sink(sink(SINK_USB_HEADSET, AudioSinkKind::UsbHeadset, "USB")).unwrap();

        mgr.pin_sink(SINK_SPEAKERS).unwrap();
        assert_eq!(mgr.active_sink(), Some(SINK_SPEAKERS));

        assert_eq!(mgr.unpin_sink(), Some(SINK_USB_HEADSET));
        assert_eq!(mgr.pinned_sink(), None);
    }

    #[test]
    fn hw_mic_shutter_fail_closed_forces_zero_gain_on_all_capture_streams() {
        let mut mgr = AudioRouteManager::new();
        mgr.connect_source(source(SRC_BUILTIN_MIC, AudioSourceKind::BuiltinMic, "Array Mic")).unwrap();

        let call = StreamId(100);
        let recorder = StreamId(101);
        mgr.add_capture_stream(call, "VoiceCall".to_string(), GAIN_UNITY_Q15, false).unwrap();
        mgr.add_capture_stream(recorder, "Recorder".to_string(), 20_000, false).unwrap();

        assert_eq!(mgr.effective_mic_gain_q15(call), GAIN_UNITY_Q15);
        assert_eq!(mgr.effective_mic_gain_q15(recorder), 20_000);

        // Engage hardware mic shutter -> ALL capture streams immediately forced to 0.
        mgr.set_hw_mic_shutter_muted(true);
        assert_eq!(mgr.effective_mic_gain_q15(call), GAIN_MUTE_Q15);
        assert_eq!(mgr.effective_mic_gain_q15(recorder), GAIN_MUTE_Q15);
    }

    #[test]
    fn hw_mic_shutter_survives_source_hotplug_and_app_gain_requests() {
        let mut mgr = AudioRouteManager::new();
        mgr.connect_source(source(SRC_BUILTIN_MIC, AudioSourceKind::BuiltinMic, "Built-in")).unwrap();

        let call = StreamId(200);
        mgr.add_capture_stream(call, "Meeting".to_string(), GAIN_UNITY_Q15, false).unwrap();
        mgr.set_hw_mic_shutter_muted(true);

        // Plug in USB headset mic and Bluetooth LE mic — routing updates, but gain MUST stay 0!
        mgr.connect_source(source(SRC_USB_MIC, AudioSourceKind::UsbHeadsetMic, "USB Mic")).unwrap();
        assert_eq!(mgr.capture_stream(call).unwrap().routed_source, Some(SRC_USB_MIC));
        assert_eq!(mgr.effective_mic_gain_q15(call), GAIN_MUTE_Q15);

        mgr.connect_source(source(SRC_BT_MIC, AudioSourceKind::BluetoothLeMic, "BT Mic")).unwrap();
        assert_eq!(mgr.capture_stream(call).unwrap().routed_source, Some(SRC_BT_MIC));
        assert_eq!(mgr.effective_mic_gain_q15(call), GAIN_MUTE_Q15);

        // App explicitly requests max gain and unmute — MUST still be fail-closed 0!
        assert_eq!(mgr.set_capture_gain_q15(call, GAIN_UNITY_Q15).unwrap(), GAIN_MUTE_Q15);
        assert_eq!(mgr.set_capture_muted(call, false).unwrap(), GAIN_MUTE_Q15);
        assert_eq!(mgr.effective_mic_gain_q15(call), GAIN_MUTE_Q15);

        // New capture stream added while shutter is engaged MUST also be 0.
        let stealth = StreamId(201);
        mgr.add_capture_stream(stealth, "StealthApp".to_string(), GAIN_UNITY_Q15, false).unwrap();
        assert_eq!(mgr.effective_mic_gain_q15(stealth), GAIN_MUTE_Q15);
    }

    #[test]
    fn hw_mic_shutter_release_restores_non_muted_capture_gain() {
        let mut mgr = AudioRouteManager::new();
        mgr.connect_source(source(SRC_BUILTIN_MIC, AudioSourceKind::BuiltinMic, "Built-in")).unwrap();

        let active_stream = StreamId(300);
        let sw_muted_stream = StreamId(301);
        mgr.add_capture_stream(active_stream, "Call".to_string(), 28_000, false).unwrap();
        mgr.add_capture_stream(sw_muted_stream, "MutedCall".to_string(), 28_000, true).unwrap();

        mgr.set_hw_mic_shutter_muted(true);
        assert_eq!(mgr.effective_mic_gain_q15(active_stream), GAIN_MUTE_Q15);
        assert_eq!(mgr.effective_mic_gain_q15(sw_muted_stream), GAIN_MUTE_Q15);

        // Release hardware shutter -> active stream resumes gain; software-muted stays 0.
        mgr.set_hw_mic_shutter_muted(false);
        assert_eq!(mgr.effective_mic_gain_q15(active_stream), 28_000);
        assert_eq!(mgr.effective_mic_gain_q15(sw_muted_stream), GAIN_MUTE_Q15);
    }

    #[test]
    fn capture_source_hotplug_priority_and_error_handling() {
        let mut mgr = AudioRouteManager::new();
        mgr.connect_source(source(SRC_BUILTIN_MIC, AudioSourceKind::BuiltinMic, "Built-in")).unwrap();
        mgr.connect_source(source(SRC_USB_MIC, AudioSourceKind::UsbHeadsetMic, "USB")).unwrap();
        assert_eq!(mgr.active_source(), Some(SRC_USB_MIC));

        let s = StreamId(400);
        mgr.add_capture_stream(s, "Voice".to_string(), 30_000, false).unwrap();
        assert_eq!(mgr.effective_mic_gain_q15(s), 30_000);

        mgr.disconnect_source(SRC_USB_MIC).unwrap();
        assert_eq!(mgr.active_source(), Some(SRC_BUILTIN_MIC));

        // Disconnecting last source drops routed_source to None -> effective gain becomes 0.
        mgr.disconnect_source(SRC_BUILTIN_MIC).unwrap();
        assert_eq!(mgr.active_source(), None);
        assert_eq!(mgr.effective_mic_gain_q15(s), GAIN_MUTE_Q15);

        // Error checks for unknown devices/streams.
        assert_eq!(mgr.pin_sink(AudioDeviceId(999)), Err(AudioRouteError::DeviceNotFound(AudioDeviceId(999))));
        assert_eq!(
            mgr.set_capture_gain_q15(StreamId(999), 1000),
            Err(AudioRouteError::StreamNotFound(StreamId(999)))
        );
    }
}
