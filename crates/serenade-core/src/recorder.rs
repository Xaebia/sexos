//! Capture session and bounded take buffer with VOX (voice-activated recording)
//! and strict memory limits.

use alloc::string::ToString;
use alloc::vec::Vec;

use crate::edit::{AudioClip, Marker};
use crate::fast_math::abs_f32;
use crate::meter::{dbfs_to_linear, LevelMeter};
use crate::waveform::WaveformMipmap;
use crate::SerenadeError;

/// Operational state of the audio recorder session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecorderState {
    /// Initial idle state before recording starts.
    Idle,
    /// Actively recording incoming audio streams.
    Recording,
    /// Temporarily paused; incoming audio is discarded.
    Paused,
    /// Finalized and stopped; session is closed.
    Stopped,
}

/// Dynamic VOX gate status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoxStatus {
    /// VOX is not enabled; all recording frames are captured unconditionally.
    Disabled,
    /// Below threshold silence; audio frames are gated out.
    Gated,
    /// Voice detected above threshold; capturing audio.
    Active,
    /// Voice level dropped below threshold; hangover hold period is active.
    Hold,
}

/// Voice-Activated Recording (VOX) configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct VoxConfig {
    /// Gate trigger threshold in dBFS (e.g. -40.0 dBFS).
    pub threshold_dbfs: f32,
    /// Hangover duration in milliseconds after audio drops below threshold (e.g. 400 ms).
    pub hold_ms: u32,
    /// Pre-roll duration in milliseconds preserved prior to gate trigger (e.g. 50 ms).
    pub pre_roll_ms: u32,
}

/// Statistics reported after feeding an audio block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeedStats {
    /// Number of multi-channel frames committed to the take buffer.
    pub frames_recorded: usize,
    /// Number of frames discarded by VOX silence gating.
    pub frames_gated: usize,
    /// Current status of the VOX engine.
    pub vox_status: VoxStatus,
}

/// Audio recorder session configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct RecorderConfig {
    /// Number of audio channels (1 = mono, 2 = stereo).
    pub channels: u16,
    /// Sample rate in Hz (e.g. 48000).
    pub sample_rate: u32,
    /// Maximum allowed total samples in memory buffer before rejecting additions.
    pub max_samples: usize,
    /// Optional voice-activated recording configuration.
    pub vox: Option<VoxConfig>,
}

impl Default for RecorderConfig {
    fn default() -> Self {
        Self {
            channels: 2,
            sample_rate: 48000,
            // Default 10 minutes of stereo 48 kHz (48000 * 2 * 600 = 57,600,000 samples ~ 230 MB)
            max_samples: 57_600_000,
            vox: None,
        }
    }
}

/// Circular pre-roll buffer to prevent cutting off voice attacks when VOX triggers.
#[derive(Clone, Debug)]
struct PreRollBuffer {
    buffer: Vec<f32>,
    capacity_samples: usize,
    write_pos: usize,
    count: usize,
}

impl PreRollBuffer {
    fn new(capacity_samples: usize) -> Result<Self, SerenadeError> {
        let mut b = Vec::new();
        if capacity_samples > 0 {
            b.try_reserve_exact(capacity_samples)
                .map_err(|_| SerenadeError::AllocationFailed)?;
            b.resize(capacity_samples, 0.0);
        }
        Ok(Self {
            buffer: b,
            capacity_samples,
            write_pos: 0,
            count: 0,
        })
    }

    #[inline]
    fn push_frame(&mut self, frame: &[f32]) {
        let cap = self.capacity_samples;
        if cap == 0 {
            return;
        }
        let mut wp = self.write_pos;
        let mut cnt = self.count;
        for &s in frame {
            self.buffer[wp] = s;
            wp += 1;
            if wp == cap {
                wp = 0;
            }
            if cnt < cap {
                cnt += 1;
            }
        }
        self.write_pos = wp;
        self.count = cnt;
    }

    /// Returns the buffered pre-roll as up to two contiguous chronological slices
    /// with zero heap allocation, then resets the ring buffer.
    fn take_slices(&mut self) -> (&[f32], &[f32]) {
        let cnt = self.count;
        let cap = self.capacity_samples;
        if cnt == 0 || cap == 0 {
            return (&[], &[]);
        }
        let start = if cnt < cap { 0 } else { self.write_pos };
        self.count = 0;
        self.write_pos = 0;
        let first_len = (cap - start).min(cnt);
        let second_len = cnt - first_len;
        (&self.buffer[start..start + first_len], &self.buffer[..second_len])
    }

    fn clear(&mut self) {
        self.count = 0;
        self.write_pos = 0;
    }
}

/// Capture session and bounded take buffer.
#[derive(Clone, Debug)]
pub struct CaptureSession {
    channels: u16,
    sample_rate: u32,
    max_samples: usize,
    state: RecorderState,

    // VOX parameters
    vox_config: Option<VoxConfig>,
    vox_status: VoxStatus,
    vox_threshold_linear: f32,
    vox_hold_frames: u32,
    vox_hold_remaining: u32,
    pre_roll: PreRollBuffer,

    // Recorded data
    samples: Vec<f32>,
    markers: Vec<Marker>,
    next_marker_id: u32,

    // Level metering & waveform mipmap
    meter: LevelMeter,
    waveform: WaveformMipmap,
}

impl CaptureSession {
    /// Creates a new capture session with explicit memory limits.
    pub fn new(config: RecorderConfig) -> Result<Self, SerenadeError> {
        if config.channels == 0 || config.channels > 2 {
            return Err(SerenadeError::InvalidParameter("channels must be 1 (mono) or 2 (stereo)"));
        }
        let ch = config.channels;
        if config.sample_rate == 0 {
            return Err(SerenadeError::InvalidSampleRate);
        }
        if config.max_samples == 0 {
            return Err(SerenadeError::InvalidParameter("max_samples must be greater than zero"));
        }

        let (vox_thresh_lin, vox_hold_fr, pre_roll_buf, status) = if let Some(ref v) = config.vox {
            let thresh = dbfs_to_linear(v.threshold_dbfs);
            let hold_fr = (config.sample_rate as u64 * v.hold_ms as u64 / 1000) as u32;
            let pre_roll_fr = (config.sample_rate as u64 * v.pre_roll_ms as u64 / 1000) as usize;
            let pre_roll_smp = (pre_roll_fr * (ch as usize)).min(config.max_samples);
            (
                thresh,
                hold_fr,
                PreRollBuffer::new(pre_roll_smp)?,
                VoxStatus::Gated,
            )
        } else {
            (0.0, 0, PreRollBuffer::new(0)?, VoxStatus::Disabled)
        };

        let meter = LevelMeter::new(ch, config.sample_rate, 1500, 20.0);
        let waveform = WaveformMipmap::new(ch);

        Ok(Self {
            channels: ch,
            sample_rate: config.sample_rate,
            max_samples: config.max_samples,
            state: RecorderState::Idle,
            vox_config: config.vox,
            vox_status: status,
            vox_threshold_linear: vox_thresh_lin,
            vox_hold_frames: vox_hold_fr,
            vox_hold_remaining: 0,
            pre_roll: pre_roll_buf,
            samples: Vec::new(),
            markers: Vec::new(),
            next_marker_id: 1,
            meter,
            waveform,
        })
    }

    /// Current recorder state.
    pub fn state(&self) -> RecorderState {
        self.state
    }

    /// Current VOX status.
    pub fn vox_status(&self) -> VoxStatus {
        self.vox_status
    }

    /// Starts recording.
    pub fn start(&mut self) -> Result<(), SerenadeError> {
        match self.state {
            RecorderState::Idle => {
                self.state = RecorderState::Recording;
                Ok(())
            }
            RecorderState::Recording => Ok(()),
            RecorderState::Paused => {
                self.state = RecorderState::Recording;
                Ok(())
            }
            RecorderState::Stopped => Err(SerenadeError::SessionClosed),
        }
    }

    /// Pauses recording.
    pub fn pause(&mut self) -> Result<(), SerenadeError> {
        match self.state {
            RecorderState::Recording => {
                self.state = RecorderState::Paused;
                Ok(())
            }
            RecorderState::Paused => Ok(()),
            RecorderState::Idle => Err(SerenadeError::InvalidState("cannot pause before start")),
            RecorderState::Stopped => Err(SerenadeError::SessionClosed),
        }
    }

    /// Resumes recording after pause.
    pub fn resume(&mut self) -> Result<(), SerenadeError> {
        self.start()
    }

    /// Stops recording and extracts the recorded audio clip.
    pub fn stop(&mut self) -> Result<AudioClip, SerenadeError> {
        if self.state == RecorderState::Stopped {
            return Err(SerenadeError::SessionClosed);
        }
        self.state = RecorderState::Stopped;

        AudioClip::new(
            self.channels,
            self.sample_rate,
            core::mem::take(&mut self.samples),
            core::mem::take(&mut self.markers),
        )
    }

    /// Appends a named marker at the current recorded frame position.
    pub fn add_marker(&mut self, name: &str) -> Result<Marker, SerenadeError> {
        if self.state == RecorderState::Stopped {
            return Err(SerenadeError::SessionClosed);
        }

        let ch = (self.channels as usize).max(1);
        let frame_index = (self.samples.len() / ch) as u64;
        let rate = (self.sample_rate as u64).max(1);
        let timestamp_ms = (frame_index.saturating_mul(1000)) / rate;

        let marker = Marker {
            id: self.next_marker_id,
            name: name.to_string(),
            frame_index,
            timestamp_ms,
        };
        self.next_marker_id = self.next_marker_id.saturating_add(1);
        self.markers.push(marker.clone());
        Ok(marker)
    }

    /// Access all markers added to the session.
    pub fn markers(&self) -> &[Marker] {
        &self.markers
    }

    /// Total frames recorded into the take buffer so far.
    pub fn frame_count(&self) -> usize {
        let ch = (self.channels as usize).max(1);
        self.samples.len() / ch
    }

    /// Reference to the real-time level meter.
    pub fn meter(&mut self) -> &mut LevelMeter {
        &mut self.meter
    }

    /// Reference to the progressive waveform mipmap pyramid.
    pub fn waveform(&self) -> &WaveformMipmap {
        &self.waveform
    }

    /// Feeds signed 16-bit PCM frames into the capture session.
    pub fn feed_i16(&mut self, samples_i16: &[i16]) -> Result<FeedStats, SerenadeError> {
        let ch = (self.channels as usize).max(1);
        if samples_i16.len() % ch != 0 {
            return Err(SerenadeError::InvalidFormat("samples length not aligned to channels"));
        }

        // Convert chunk to f32 on stack in batches to minimize per-call overhead
        const INV_I16: f32 = 1.0 / 32768.0;
        let mut buf = [0.0f32; 1024];
        let mut i = 0;
        let mut total_recorded = 0;
        let mut total_gated = 0;

        let step = (buf.len() / ch) * ch;

        while i < samples_i16.len() {
            let chunk_len = (samples_i16.len() - i).min(step);
            for (dst, &src) in buf[..chunk_len].iter_mut().zip(&samples_i16[i..i + chunk_len]) {
                *dst = (src as f32) * INV_I16;
            }
            let stats = self.feed_f32(&buf[..chunk_len])?;
            total_recorded += stats.frames_recorded;
            total_gated += stats.frames_gated;
            i += chunk_len;
        }

        Ok(FeedStats {
            frames_recorded: total_recorded,
            frames_gated: total_gated,
            vox_status: self.vox_status,
        })
    }

    /// Feeds 32-bit floating point PCM frames into the capture session.
    pub fn feed_f32(&mut self, frames: &[f32]) -> Result<FeedStats, SerenadeError> {
        if self.state == RecorderState::Stopped {
            return Err(SerenadeError::SessionClosed);
        }
        let ch = (self.channels as usize).max(1);
        if frames.len() % ch != 0 {
            return Err(SerenadeError::InvalidFormat("frames length not aligned to channels"));
        }
        if frames.is_empty() {
            return Ok(FeedStats {
                frames_recorded: 0,
                frames_gated: 0,
                vox_status: self.vox_status,
            });
        }
        if self.state != RecorderState::Recording {
            // Idle or Paused: update meter display but discard audio data
            self.meter.process_block(frames);
            return Ok(FeedStats {
                frames_recorded: 0,
                frames_gated: frames.len() / ch,
                vox_status: self.vox_status,
            });
        }

        let num_frames = frames.len() / ch;

        // Fast bulk path when VOX is disabled: single cap check, single reserve/memcpy,
        // and block-vectorized meter + waveform updates.
        if self.vox_config.is_none() {
            let avail_samples = self.max_samples.saturating_sub(self.samples.len());
            if frames.len() <= avail_samples {
                self.samples
                    .try_reserve(frames.len())
                    .map_err(|_| SerenadeError::AllocationFailed)?;
                self.samples.extend_from_slice(frames);
                self.meter.process_block(frames);
                self.waveform.feed_block(frames);
                return Ok(FeedStats {
                    frames_recorded: num_frames,
                    frames_gated: 0,
                    vox_status: self.vox_status,
                });
            }
            let fit_samples = (avail_samples / ch) * ch;
            if fit_samples > 0 {
                let fit_slice = &frames[..fit_samples];
                self.samples
                    .try_reserve(fit_samples)
                    .map_err(|_| SerenadeError::AllocationFailed)?;
                self.samples.extend_from_slice(fit_slice);
                self.meter.process_block(fit_slice);
                self.waveform.feed_block(fit_slice);
            }
            // Match frame-by-frame semantics: meter observes the frame that triggers BufferFull.
            self.meter.process_frame(&frames[fit_samples..fit_samples + ch]);
            return Err(SerenadeError::BufferFull {
                current_samples: self.samples.len(),
                max_samples: self.max_samples,
            });
        }

        // VOX-enabled path: update meter in bulk (unless BufferFull interrupts mid-block),
        // and batch contiguous active runs for samples + waveform.
        let mut frames_recorded = 0usize;
        let mut frames_gated = 0usize;
        let mut run_start: Option<usize> = None;

        for frame_idx in 0..num_frames {
            let start = frame_idx * ch;
            let frame = &frames[start..start + ch];

            // Compute frame peak for VOX gate decision
            let frame_peak = if ch == 1 {
                if frame[0].is_finite() { abs_f32(frame[0]) } else { 0.0 }
            } else {
                let a0 = if frame[0].is_finite() { abs_f32(frame[0]) } else { 0.0 };
                let a1 = if frame[1].is_finite() { abs_f32(frame[1]) } else { 0.0 };
                if a0 > a1 { a0 } else { a1 }
            };

            let should_record = if frame_peak >= self.vox_threshold_linear {
                if self.vox_status == VoxStatus::Gated {
                    // Flush any preceding active run before pre-roll (none expected when Gated)
                    if let Some(rs) = run_start.take() {
                        let slice = &frames[rs..start];
                        self.samples
                            .try_reserve(slice.len())
                            .map_err(|_| SerenadeError::AllocationFailed)?;
                        self.samples.extend_from_slice(slice);
                        self.waveform.feed_block(slice);
                    }
                    // Update meter up through current frame before potential BufferFull error
                    self.flush_pre_roll().map_err(|e| {
                        self.meter.process_block(&frames[..start + ch]);
                        e
                    })?;
                }
                self.vox_status = VoxStatus::Active;
                self.vox_hold_remaining = self.vox_hold_frames;
                true
            } else if self.vox_status == VoxStatus::Active || self.vox_status == VoxStatus::Hold {
                if self.vox_hold_remaining > 0 {
                    self.vox_hold_remaining -= 1;
                    self.vox_status = VoxStatus::Hold;
                    true
                } else {
                    if let Some(rs) = run_start.take() {
                        let slice = &frames[rs..start];
                        self.samples
                            .try_reserve(slice.len())
                            .map_err(|_| SerenadeError::AllocationFailed)?;
                        self.samples.extend_from_slice(slice);
                        self.waveform.feed_block(slice);
                    }
                    self.vox_status = VoxStatus::Gated;
                    self.pre_roll.clear();
                    self.pre_roll.push_frame(frame);
                    false
                }
            } else {
                self.pre_roll.push_frame(frame);
                false
            };

            if should_record {
                let pending_samples = run_start.map_or(0, |rs| start - rs);
                let total_after = self
                    .samples
                    .len()
                    .checked_add(pending_samples)
                    .and_then(|v| v.checked_add(ch))
                    .ok_or(SerenadeError::AllocationFailed)?;
                if total_after > self.max_samples {
                    if let Some(rs) = run_start.take() {
                        let slice = &frames[rs..start];
                        self.samples
                            .try_reserve(slice.len())
                            .map_err(|_| SerenadeError::AllocationFailed)?;
                        self.samples.extend_from_slice(slice);
                        self.waveform.feed_block(slice);
                    }
                    self.meter.process_block(&frames[..start + ch]);
                    return Err(SerenadeError::BufferFull {
                        current_samples: self.samples.len(),
                        max_samples: self.max_samples,
                    });
                }
                if run_start.is_none() {
                    run_start = Some(start);
                }
                frames_recorded += 1;
            } else {
                frames_gated += 1;
            }
        }

        if let Some(rs) = run_start {
            let slice = &frames[rs..];
            self.samples
                .try_reserve(slice.len())
                .map_err(|_| SerenadeError::AllocationFailed)?;
            self.samples.extend_from_slice(slice);
            self.waveform.feed_block(slice);
        }
        self.meter.process_block(frames);

        Ok(FeedStats {
            frames_recorded,
            frames_gated,
            vox_status: self.vox_status,
        })
    }

    fn flush_pre_roll(&mut self) -> Result<(), SerenadeError> {
        let count = self.pre_roll.count;
        if count == 0 {
            return Ok(());
        }

        let new_len = self
            .samples
            .len()
            .checked_add(count)
            .ok_or(SerenadeError::AllocationFailed)?;
        if new_len > self.max_samples {
            return Err(SerenadeError::BufferFull {
                current_samples: self.samples.len(),
                max_samples: self.max_samples,
            });
        }

        self.samples
            .try_reserve(count)
            .map_err(|_| SerenadeError::AllocationFailed)?;

        let (s1, s2) = self.pre_roll.take_slices();
        if !s1.is_empty() {
            self.waveform.feed_block(s1);
            self.samples.extend_from_slice(s1);
        }
        if !s2.is_empty() {
            self.waveform.feed_block(s2);
            self.samples.extend_from_slice(s2);
        }

        Ok(())
    }
}
