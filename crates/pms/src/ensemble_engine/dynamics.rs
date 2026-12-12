//! Keyboard Dynamic Translation Modes (`Classic`, `Hybrid`, `Velocity`).
//!
//! Translates discrete MIDI Note-On velocities and continuous `CC11` Expression
//! into continuous physical-modeling excitation (bow pressure / breath pressure)
//! and attack rise times, matching the Exp 3 measured transfer curves.

/// Dynamic translation mode matching PolySWAM's Conductor Bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VelocityMode {
    /// Sustain is strictly controlled by CC11 Expression; velocity controls
    /// attack speed and initial transient accent (~2 dB sustain span).
    Classic,
    /// Velocity sets initial dynamic + sustain (~7 dB span), smoothly blending
    /// with live CC11 Expression moves once CC11 is touched.
    Hybrid,
    /// Full keyboard-velocity dynamics (~15.3 dB sustain span even without CC11);
    /// CC11 acts as a musical swell trim.
    Velocity,
}

/// Output of the dynamic translator for a note or continuous control update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicTarget {
    /// Continuous expression / breath / bow force in `[0.0, 1.0]`.
    pub expression: f32,
    /// Initial transient accent boost in `[0.0, 0.35]`.
    pub attack_accent: f32,
    /// Attack rise time (10% -> 90%) in milliseconds.
    pub attack_ms: f32,
}

/// Per-ensemble keyboard dynamic translator.
#[derive(Debug, Clone)]
pub struct DynamicTranslator {
    pub mode: VelocityMode,
    /// Velocity curve sensitivity in `[0.0, 1.0]` (default `0.5` = linear).
    pub sensitivity: f32,
    /// When true, prevents CC11 = 0 from completely muting Classic mode (floor 0.08).
    pub low_expression_floor: bool,
    /// Base attack time scale in milliseconds (`500.0 ..= 1500.0`, default `1000.0`).
    pub attack_time_ms: f32,
    /// Current continuous CC11 Expression in `[0.0, 1.0]`.
    pub cc11: f32,
    /// Current smoothed expression output.
    smoothed_expr: f32,
    /// Last note-on shaped velocity for Hybrid/Velocity modes.
    last_vel_shaped: f32,
    /// Whether CC11 has moved since the last note-on (for Hybrid handoff).
    cc11_moved_since_note: bool,
}

impl Default for DynamicTranslator {
    fn default() -> Self {
        Self::new(VelocityMode::Hybrid)
    }
}

impl DynamicTranslator {
    pub fn new(mode: VelocityMode) -> Self {
        Self {
            mode,
            sensitivity: 0.5,
            low_expression_floor: false,
            attack_time_ms: 1000.0,
            cc11: 0.75,
            smoothed_expr: 0.75,
            last_vel_shaped: 0.75,
            cc11_moved_since_note: false,
        }
    }

    /// Shape raw MIDI velocity `1..=127` through the `Sensitivity` curve.
    pub fn shape_velocity(&self, velocity: u8) -> f32 {
        let v = (velocity as f32 / 127.0).clamp(0.0, 1.0);
        // sensitivity 0.5 -> exponent 1.0 (linear); 0.0 -> 2.0 (soft); 1.0 -> 0.5 (hot)
        let exp = 2.0_f32.powf(1.0 - 2.0 * self.sensitivity.clamp(0.0, 1.0));
        v.powf(exp).clamp(0.0, 1.0)
    }

    /// Compute attack rise time (ms) from raw velocity, reproducing the
    /// Exp 3 knee between `vel = 64` (~400 ms) and `vel = 96` (~60 ms).
    pub fn compute_attack_ms(&self, velocity: u8) -> f32 {
        let v = (velocity as f32 / 127.0).clamp(0.0, 1.0);
        let scale = (self.attack_time_ms.clamp(500.0, 1500.0)) / 1000.0;
        if v < 0.63 {
            // Soft bow-on / breath swell region (vel 1..80): 350..650 ms * scale
            (650.0 - 300.0 * (v / 0.63)) * scale
        } else {
            // Crisp martelé / tongued bite region (vel 81..127): 55..70 ms
            55.0 + 15.0 * (1.0 - v) / 0.37
        }
    }

    /// Handle a Note-On velocity event and return the immediate [`DynamicTarget`].
    pub fn on_note_on(&mut self, velocity: u8) -> DynamicTarget {
        let vs = self.shape_velocity(velocity);
        self.last_vel_shaped = vs;
        self.cc11_moved_since_note = false;

        let atk_ms = self.compute_attack_ms(velocity);
        let expr = self.compute_sustain_expression(vs, self.cc11);
        self.smoothed_expr = expr;

        let accent = match self.mode {
            VelocityMode::Classic => 0.25 * vs,
            VelocityMode::Hybrid => 0.18 * vs,
            VelocityMode::Velocity => 0.12 * vs,
        };

        DynamicTarget {
            expression: expr,
            attack_accent: accent,
            attack_ms: atk_ms,
        }
    }

    /// Update continuous CC11 Expression (`0.0 ..= 1.0`) and return updated expression.
    pub fn on_cc11(&mut self, cc11_norm: f32) -> f32 {
        let next = cc11_norm.clamp(0.0, 1.0);
        if (next - self.cc11).abs() > 1e-4 {
            self.cc11_moved_since_note = true;
        }
        self.cc11 = next;
        let target = self.compute_sustain_expression(self.last_vel_shaped, self.cc11);
        self.smoothed_expr = target;
        target
    }

    /// Advance one-pole smoothing toward the target expression over `dt_sec`.
    pub fn smooth_step(&mut self, dt_sec: f32) -> f32 {
        let target = self.compute_sustain_expression(self.last_vel_shaped, self.cc11);
        let tau = 0.015_f32; // 15 ms smooth expression ramp
        let alpha = 1.0 - (-dt_sec / tau).exp();
        self.smoothed_expr += alpha * (target - self.smoothed_expr);
        self.smoothed_expr
    }

    fn compute_sustain_expression(&self, vs: f32, cc11: f32) -> f32 {
        let floor = if self.low_expression_floor { 0.08 } else { 0.0 };
        match self.mode {
            VelocityMode::Classic => {
                // Strictly CC11-driven sustain with tiny velocity nuance (~2 dB)
                let base = cc11.max(floor);
                (base * (0.90 + 0.14 * vs)).clamp(floor, 1.0)
            }
            VelocityMode::Hybrid => {
                // 45% velocity + 55% CC11; if CC11 is moved during sustain,
                // gradually give CC11 more authority (up to 70%)
                let cc_w = if self.cc11_moved_since_note { 0.65 } else { 0.55 };
                let vel_w = 1.0 - cc_w;
                (vel_w * vs + cc_w * cc11).clamp(0.05_f32.max(floor), 1.0)
            }
            VelocityMode::Velocity => {
                // Full keyboard-velocity dynamic range (~15.3 dB) with CC11 swell trim
                let raw = (0.14 + 0.86 * vs) * (0.68 + 0.32 * cc11);
                raw.clamp(0.04_f32.max(floor), 1.0)
            }
        }
    }
}
