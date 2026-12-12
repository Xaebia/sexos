//! Three-Axis Ensemble Humanization ("Human Touch").
//!
//! Generates deterministic, zero-allocation per-player micro-variations across:
//! 1. **Timing**: Onset stagger in `[0, max_time_ms]` (`0–16 ms` Strings, `0–10 ms` Brass).
//! 2. **Pitch**: Static note-on detune (`±5 cents` nominal) + continuous slow
//!    Ornstein-Uhlenbeck intonation wander so unison sections never phase-lock.
//! 3. **Dynamics & Timbre**: Per-player gain trim (`±1.5 dB`), vibrato rate
//!    decorrelation (`±8%`), and randomized initial vibrato phase.

/// Per-player humanized note-on parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HumanizedNote {
    /// Onset delay in milliseconds (`0.0 ..= max_time_ms`).
    pub onset_delay_ms: f32,
    /// Static pitch offset in cents (`-10.0 ..= +10.0`).
    pub pitch_offset_cents: f32,
    /// Linear gain multiplier corresponding to `±1.5 dB` dynamic variance.
    pub gain_scale: f32,
    /// Multiplicative vibrato rate factor (`~0.92 .. 1.08`).
    pub vibrato_rate_scale: f32,
    /// Initial vibrato LFO phase in radians (`0 .. 2π`).
    pub vibrato_phase_rad: f32,
}

/// Fast, deterministic XorShift64* PRNG (zero external crates).
#[derive(Debug, Clone)]
struct FastRng {
    state: u64,
}

impl FastRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform float in `[0.0, 1.0)`.
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    /// Approximate standard normal N(0, 1) via sum of 4 uniforms (Irwin-Hall, bounded to `[-3.46, +3.46]`).
    fn next_normal(&mut self) -> f32 {
        let s = self.next_f32() + self.next_f32() + self.next_f32() + self.next_f32();
        (s - 2.0) * 1.732_050_8 // variance = 4 * (1/12) = 1/3 -> * sqrt(3) = std 1.0
    }
}

/// Per-player continuous pitch wander state (Ornstein-Uhlenbeck process).
#[derive(Debug, Clone, Copy)]
struct PlayerWander {
    pitch_cents: f32,
    vibrato_rate_scale: f32,
}

/// Three-axis ensemble humanizer supporting up to 16 virtual players.
#[derive(Debug, Clone)]
pub struct EnsembleHumanizer {
    /// Timing humanization amount in `[0.0, 1.0]` (default `0.50`).
    pub human_time: f32,
    /// Pitch humanization amount in `[0.0, 1.0]` (default `0.50`).
    pub human_pitch: f32,
    /// Dynamic/timbral humanization amount in `[0.0, 1.0]` (default `0.50`).
    pub human_dynamics: f32,
    /// Maximum onset stagger at `human_time = 1.0` (`16.0 ms` Strings, `10.0 ms` Brass).
    pub max_time_ms: f32,
    /// Nominal per-player pitch clamp at `human_pitch = 0.5` (`5.0 cents`; up to `10.0` at `1.0`).
    pub max_pitch_cents: f32,
    /// Maximum dynamic variance in dB at `human_dynamics = 1.0` (`1.5 dB`).
    pub max_dynamics_db: f32,
    rng: FastRng,
    wander: Vec<PlayerWander>,
}

impl EnsembleHumanizer {
    pub fn new(num_players: usize, max_time_ms: f32, seed: u64) -> Self {
        let mut rng = FastRng::new(seed);
        let mut wander = Vec::with_capacity(num_players);
        for _ in 0..num_players {
            let rate_scale = 1.0 + (rng.next_f32() * 2.0 - 1.0) * 0.08;
            wander.push(PlayerWander {
                pitch_cents: 0.0,
                vibrato_rate_scale: rate_scale,
            });
        }
        Self {
            human_time: 0.5,
            human_pitch: 0.5,
            human_dynamics: 0.5,
            max_time_ms: max_time_ms.clamp(0.0, 40.0),
            max_pitch_cents: 10.0,
            max_dynamics_db: 1.5,
            rng,
            wander,
        }
    }

    /// Generate humanized onset timing, static pitch detune, dynamic trim, and vibrato decorrelation
    /// for `player_id` on a new note trigger.
    pub fn sample_note(&mut self, player_id: usize) -> HumanizedNote {
        let ht = self.human_time.clamp(0.0, 1.0);
        let hp = self.human_pitch.clamp(0.0, 1.0);
        let hd = self.human_dynamics.clamp(0.0, 1.0);

        // 1. Onset stagger: half-normal / triangular in [0, max_time_ms * ht]
        let u_t = 0.5 * (self.rng.next_f32() + self.rng.next_f32());
        let onset_delay_ms = (u_t * self.max_time_ms * ht).clamp(0.0, self.max_time_ms);

        // 2. Pitch detune: Gaussian with std = 0.5 * max_pitch_cents * hp, clamped to +/- max_pitch_cents * hp
        let pitch_limit = self.max_pitch_cents * hp;
        let pitch_offset_cents = if pitch_limit <= 1e-6 {
            0.0
        } else {
            (self.rng.next_normal() * 0.5 * pitch_limit).clamp(-pitch_limit, pitch_limit)
        };

        // 3. Dynamic variance (+/- max_dynamics_db * hd)
        let db_off = (self.rng.next_f32() * 2.0 - 1.0) * self.max_dynamics_db * hd;
        let gain_scale = 10.0_f32.powf(db_off / 20.0);

        // 4. Vibrato decorrelation
        let vibrato_rate_scale = if player_id < self.wander.len() {
            self.wander[player_id].vibrato_rate_scale
        } else {
            1.0
        };
        let vibrato_phase_rad = self.rng.next_f32() * core::f32::consts::TAU;

        HumanizedNote {
            onset_delay_ms,
            pitch_offset_cents,
            gain_scale,
            vibrato_rate_scale,
            vibrato_phase_rad,
        }
    }

    /// Advance continuous Ornstein-Uhlenbeck pitch wander for all players over `dt_sec`
    /// and return `player_id`'s current wander offset in cents.
    pub fn step_pitch_wander(&mut self, player_id: usize, dt_sec: f32) -> f32 {
        let hp = self.human_pitch.clamp(0.0, 1.0);
        if player_id >= self.wander.len() || hp <= 1e-6 {
            return 0.0;
        }
        let tau = 1.8_f32; // slow 1.8s natural intonation drift
        let sigma = 1.4_f32 * hp;
        let decay = (-dt_sec / tau).exp();
        let noise_scale = sigma * (1.0 - decay * decay).max(0.0).sqrt();
        let z = self.rng.next_normal();
        let w = &mut self.wander[player_id];
        let limit = 0.5 * self.max_pitch_cents * hp;
        w.pitch_cents = (w.pitch_cents * decay + noise_scale * z).clamp(-limit, limit);
        w.pitch_cents
    }

    pub fn reset(&mut self) {
        for w in &mut self.wander {
            w.pitch_cents = 0.0;
        }
    }
}
