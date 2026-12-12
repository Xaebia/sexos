//! Live Input Analysis Window & Chord/Legato Coalescer.
//!
//! Coalesces slightly staggered keyboard note-ons arriving within the
//! configurable `Poly & Legato Analysis` window (default 20 ms Strings,
//! 15 ms Brass; range 0–80 ms) into atomic [`ChordFrame`] snapshots,
//! detects legato vs. re-articulated transitions, and infers playing
//! articulation from note duration and velocity.

/// Inferred playing articulation (without keyswitches).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferredArticulation {
    /// Very short, high-crest stroke (< 60 ms).
    Spiccato,
    /// Short detached note (60–110 ms).
    Staccato,
    /// Crisp accented attack (velocity >= 96) or medium detached (110–220 ms).
    Marcato,
    /// Full-value connected note (220–400 ms).
    Tenuto,
    /// Long sustained singing note (>= 400 ms).
    Sostenuto,
}

/// Incoming raw MIDI note event with timestamp in seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PendingNote {
    pub pitch: u8,
    pub velocity: u8,
    pub time_sec: f64,
}

/// Atomic chord/transition frame emitted when the analysis window closes.
#[derive(Debug, Clone, PartialEq)]
pub struct ChordFrame {
    /// All currently active (sounding) pitches after applying queued on/offs.
    pub active_pitches: Vec<(u8, u8)>,
    /// Newly triggered notes in this frame.
    pub added: Vec<(u8, u8)>,
    /// Notes released in this frame.
    pub removed: Vec<u8>,
    /// True if a single-note-to-single-note transition had sufficient overlap
    /// (> analysis window) to be classified as true legato.
    pub is_legato: bool,
    /// Timestamp (seconds) at which this frame was flushed.
    pub flush_time_sec: f64,
}

/// Stateful live-input coalescer with sustain/sostenuto support.
#[derive(Debug, Clone)]
pub struct InputCoalescer {
    /// Analysis lookahead window in seconds (0.0 .. 0.080).
    analysis_window_sec: f64,
    /// Legato overlap threshold in seconds (defaults to analysis_window_sec).
    legato_overlap_sec: f64,
    /// Pending note-ons waiting for the current window to expire.
    pending_ons: Vec<PendingNote>,
    /// Pending note-offs waiting for the current window to expire.
    pending_offs: Vec<(u8, f64)>,
    /// Timestamp when the current coalescing window opened, if any.
    window_open_sec: Option<f64>,
    /// Currently held physical keys: `(pitch, velocity, note_on_time_sec)`.
    held_keys: Vec<(u8, u8, f64)>,
    /// Pitches sustained by CC64 (sustain pedal) after key release.
    sustained_keys: Vec<(u8, u8, f64)>,
    /// Pitches captured by CC66 (sostenuto pedal).
    sostenuto_keys: Vec<(u8, u8, f64)>,
    /// Pedal states.
    pub sustain_pedal: bool,
    pub sostenuto_pedal: bool,
    /// Last released single note `(pitch, release_time_sec)` for legato detection.
    last_release: Option<(u8, f64)>,
    /// Max notes that force immediate flush when reached.
    max_flush_cardinality: usize,
}

impl InputCoalescer {
    /// Create a coalescer with `analysis_ms` lookahead (clamped to `0..=80 ms`).
    pub fn new(analysis_ms: f64) -> Self {
        let win = (analysis_ms.clamp(0.0, 80.0)) * 0.001;
        Self {
            analysis_window_sec: win,
            legato_overlap_sec: win.max(0.015),
            pending_ons: Vec::with_capacity(16),
            pending_offs: Vec::with_capacity(16),
            window_open_sec: None,
            held_keys: Vec::with_capacity(16),
            sustained_keys: Vec::with_capacity(16),
            sostenuto_keys: Vec::with_capacity(16),
            sustain_pedal: false,
            sostenuto_pedal: false,
            last_release: None,
            max_flush_cardinality: 16,
        }
    }

    /// Set the normalized `Poly & Legato Analysis` parameter `[0.0, 1.0]`.
    /// Maps `0.0 -> 0 ms`, `0.5 -> 20 ms`, `1.0 -> 75 ms` (matching profiled curve).
    pub fn set_analysis_norm(&mut self, norm: f32) {
        let x = norm.clamp(0.0, 1.0) as f64;
        // Piecewise quadratic matching Exp 1A (0->0ms, 0.5->20ms, 1.0->75ms)
        let ms = 15.0 * x + 60.0 * x * x;
        self.set_analysis_ms(ms);
    }

    /// Set the analysis window directly in milliseconds (`0.0 ..= 80.0`).
    pub fn set_analysis_ms(&mut self, ms: f64) {
        let win = ms.clamp(0.0, 80.0) * 0.001;
        self.analysis_window_sec = win;
        self.legato_overlap_sec = win.max(0.015);
    }

    /// Current added lookahead latency in milliseconds.
    pub fn added_latency_ms(&self) -> f64 {
        self.analysis_window_sec * 1000.0
    }

    /// Queue a MIDI Note-On event.
    pub fn note_on(&mut self, pitch: u8, velocity: u8, time_sec: f64) {
        if velocity == 0 {
            self.note_off(pitch, time_sec);
            return;
        }
        if self.window_open_sec.is_none() {
            self.window_open_sec = Some(time_sec);
        }
        // Replace duplicate pitch in pending queue if re-struck inside window
        if let Some(existing) = self.pending_ons.iter_mut().find(|n| n.pitch == pitch) {
            existing.velocity = velocity;
            existing.time_sec = time_sec;
        } else {
            self.pending_ons.push(PendingNote {
                pitch,
                velocity,
                time_sec,
            });
        }
        // Cancel any pending off for this same pitch inside the same window
        self.pending_offs.retain(|(p, _)| *p != pitch);
    }

    /// Queue a MIDI Note-Off event.
    pub fn note_off(&mut self, pitch: u8, time_sec: f64) {
        if self.window_open_sec.is_none() {
            self.window_open_sec = Some(time_sec);
        }
        self.pending_offs.push((pitch, time_sec));
    }

    /// Update CC64 sustain pedal state. Returns a `ChordFrame` immediately if
    /// releasing the pedal releases sustained notes.
    pub fn set_sustain_pedal(&mut self, down: bool, time_sec: f64) -> Option<ChordFrame> {
        let was_down = self.sustain_pedal;
        self.sustain_pedal = down;
        if was_down && !down && !self.sustained_keys.is_empty() {
            let released: Vec<u8> = self.sustained_keys.drain(..).map(|(p, _, _)| p).collect();
            return Some(ChordFrame {
                active_pitches: self.collect_sounding_pitches(),
                added: Vec::new(),
                removed: released,
                is_legato: false,
                flush_time_sec: time_sec,
            });
        }
        None
    }

    /// Update CC66 sostenuto pedal state.
    pub fn set_sostenuto_pedal(&mut self, down: bool, time_sec: f64) -> Option<ChordFrame> {
        let was_down = self.sostenuto_pedal;
        self.sostenuto_pedal = down;
        if !was_down && down {
            // Capture currently held keys
            self.sostenuto_keys = self.held_keys.clone();
            None
        } else if was_down && !down && !self.sostenuto_keys.is_empty() {
            let mut released = Vec::new();
            for (p, _, _) in self.sostenuto_keys.drain(..) {
                if !self.held_keys.iter().any(|(hp, _, _)| *hp == p)
                    && !self.sustained_keys.iter().any(|(sp, _, _)| *sp == p)
                {
                    released.push(p);
                }
            }
            if released.is_empty() {
                None
            } else {
                Some(ChordFrame {
                    active_pitches: self.collect_sounding_pitches(),
                    added: Vec::new(),
                    removed: released,
                    is_legato: false,
                    flush_time_sec: time_sec,
                })
            }
        } else {
            None
        }
    }

    /// Poll the coalescer at `now_sec`. Flushes and returns a [`ChordFrame`]
    /// if the analysis window has elapsed (or window is 0 ms / cardinality full).
    pub fn poll(&mut self, now_sec: f64) -> Option<ChordFrame> {
        let open_t = self.window_open_sec?;
        let elapsed = now_sec - open_t;
        let ready = elapsed + 1e-9 >= self.analysis_window_sec
            || self.pending_ons.len() >= self.max_flush_cardinality;
        if !ready {
            return None;
        }
        Some(self.flush_now(now_sec))
    }

    /// Force-flush any pending events immediately at `now_sec`.
    pub fn flush_now(&mut self, now_sec: f64) -> ChordFrame {
        self.window_open_sec = None;

        let had_single_active = self.held_keys.len() == 1;
        let prev_single_pitch = if had_single_active {
            Some(self.held_keys[0].0)
        } else {
            None
        };

        let mut added = Vec::with_capacity(self.pending_ons.len());
        let mut removed = Vec::with_capacity(self.pending_offs.len());
        let mut is_legato = false;

        // Check overlap legato: a single new note arrives while a single old note
        // is still held (and either stays held past the window or released >= legato_overlap_sec
        // after the new note arrived).
        if self.pending_ons.len() == 1 && had_single_active {
            let new_on = self.pending_ons[0];
            if let Some(old_p) = prev_single_pitch {
                if old_p != new_on.pitch {
                    let matching_off = self.pending_offs.iter().find(|(p, _)| *p == old_p);
                    match matching_off {
                        None => {
                            // Old note is still held past the entire analysis window -> true legato!
                            is_legato = true;
                        }
                        Some((_, off_t)) => {
                            if *off_t - new_on.time_sec >= self.legato_overlap_sec {
                                is_legato = true;
                            }
                        }
                    }
                }
            }
        }

        // Apply pending note-offs
        for (p, off_t) in self.pending_offs.drain(..) {
            if let Some(pos) = self.held_keys.iter().position(|(hp, _, _)| *hp == p) {
                let entry = self.held_keys.remove(pos);
                if self.sustain_pedal {
                    if !self.sustained_keys.iter().any(|(sp, _, _)| *sp == p) {
                        self.sustained_keys.push(entry);
                    }
                } else if !self.sostenuto_keys.iter().any(|(sp, _, _)| *sp == p) {
                    removed.push(p);
                    self.last_release = Some((p, off_t));
                }
            }
        }

        // Apply pending note-ons
        for n in self.pending_ons.drain(..) {
            self.sustained_keys.retain(|(sp, _, _)| *sp != n.pitch);
            if let Some(existing) = self.held_keys.iter_mut().find(|(hp, _, _)| *hp == n.pitch) {
                existing.1 = n.velocity;
                existing.2 = n.time_sec;
            } else {
                self.held_keys.push((n.pitch, n.velocity, n.time_sec));
            }
            added.push((n.pitch, n.velocity));
        }

        // Sort held keys ascending by pitch for deterministic voice-leading
        self.held_keys.sort_by_key(|(p, _, _)| *p);

        ChordFrame {
            active_pitches: self.collect_sounding_pitches(),
            added,
            removed,
            is_legato,
            flush_time_sec: now_sec,
        }
    }

    /// Infer articulation from note duration (ms) and velocity (1..127),
    /// matching Exp 6 measurements.
    pub fn infer_articulation(duration_ms: f64, velocity: u8) -> InferredArticulation {
        if duration_ms < 60.0 {
            InferredArticulation::Spiccato
        } else if duration_ms < 110.0 {
            InferredArticulation::Staccato
        } else if duration_ms < 220.0 || velocity >= 96 {
            if duration_ms >= 350.0 {
                InferredArticulation::Sostenuto
            } else if duration_ms >= 220.0 {
                InferredArticulation::Tenuto
            } else {
                InferredArticulation::Marcato
            }
        } else if duration_ms < 400.0 {
            InferredArticulation::Tenuto
        } else {
            InferredArticulation::Sostenuto
        }
    }

    /// Clear all held/pending state (e.g. All Notes Off).
    pub fn reset(&mut self) {
        self.pending_ons.clear();
        self.pending_offs.clear();
        self.window_open_sec = None;
        self.held_keys.clear();
        self.sustained_keys.clear();
        self.sostenuto_keys.clear();
        self.sustain_pedal = false;
        self.sostenuto_pedal = false;
        self.last_release = None;
    }

    fn collect_sounding_pitches(&self) -> Vec<(u8, u8)> {
        let mut out: Vec<(u8, u8)> = self.held_keys.iter().map(|(p, v, _)| (*p, *v)).collect();
        for (p, v, _) in &self.sustained_keys {
            if !out.iter().any(|(ep, _)| ep == p) {
                out.push((*p, *v));
            }
        }
        for (p, v, _) in &self.sostenuto_keys {
            if !out.iter().any(|(ep, _)| ep == p) {
                out.push((*p, *v));
            }
        }
        out.sort_by_key(|(p, _)| *p);
        out
    }
}
