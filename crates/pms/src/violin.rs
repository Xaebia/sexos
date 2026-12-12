//! A solo string instrument or an N-player section:
//!   strings (stick-slip) -> bridge -> sympathetic open strings -> body modes
//!   -> stage (desks, distance, angle, microphones) -> room.

use crate::body::{body_table, BodyWear, SympatheticStrings, ViolinBody};
use crate::bowed_string::{string_for, Articulation, BowedString, InstrumentKind, StringWear, ViolinParams, Voicing};
use crate::dsp::{Biquad, DelayLine, OnePole, Rng, TWO_PI};
use crate::wear::{Wear, WearDomain};

const CHUNK: usize = 64;
/// The references sit near -30 dBFS at mf; the engine plays 9 dB hotter.
const MAKEUP: f64 = 2.8;
pub const MAX_PLAYERS: usize = 16;

struct ViolinPlayer {
    /// Two strings per player: double stops, and string crossings where the old
    /// string rings on while the new one speaks.
    strings: [BowedString; 2],
    /// MIDI note each string is holding (or last held).
    held: [Option<u8>; 2],
    last: usize,
    symp: SympatheticStrings,
    /// Send to the left and right desk bodies.
    send: [f64; 2],
    gain: f64,
    onset_spread_norm: f64,
    detune: f64,
    seat: f64,
}

/// First reflections: each microphone hears the same source over slightly
/// different paths, which is what makes the two channels differ per harmonic.
const EARLY_MS: [[(f64, f64); 4]; 2] = [
    [(1.9, 0.50), (5.3, -0.42), (8.9, 0.33), (13.1, -0.25)],
    [(2.7, -0.46), (4.3, 0.44), (10.3, -0.31), (14.9, 0.27)],
];

/// Diffuse room: eight delay lines through an orthogonal (Hadamard) mix, each
/// losing what the reverberation time asks of its length, highs sooner.
struct Room {
    fs: f64,
    lines: [DelayLine; 8],
    len: [f64; 8],
    lp: [OnePole; 8],
    g: [f64; 8],
    pre: [DelayLine; 2],
    last: (f64, f64, f64),
}

const ROOM_MS: [f64; 8] = [31.7, 37.1, 41.3, 47.9, 53.3, 59.9, 67.1, 73.7];

impl Room {
    fn new(fs: f64) -> Self {
        Self {
            fs,
            lines: std::array::from_fn(|_| DelayLine::new((0.16 * fs) as usize)),
            len: [100.0; 8],
            lp: [OnePole::new(); 8],
            g: [0.0; 8],
            pre: [DelayLine::new((0.03 * fs) as usize), DelayLine::new((0.03 * fs) as usize)],
            last: (-1.0, -1.0, -1.0),
        }
    }

    fn set(&mut self, rt60: f64, size: f64, damping: f64) {
        if (rt60, size, damping) == self.last {
            return;
        }
        self.last = (rt60, size, damping);
        for i in 0..8 {
            self.len[i] = (ROOM_MS[i] * size.clamp(0.5, 2.0) * 0.001 * self.fs).round().max(8.0);
            self.g[i] = 10f64.powf(-3.0 * self.len[i] / (rt60.max(0.1) * self.fs));
            self.lp[i].set_cutoff(self.fs, 14_000.0 * (1.0 - 0.8 * damping.clamp(0.0, 1.0)));
        }
    }

    #[inline]
    fn process(&mut self, l: f64, r: f64) -> (f64, f64) {
        self.pre[0].write(l);
        self.pre[1].write(r);
        let d = 0.012 * self.fs;
        let (il, ir) = (self.pre[0].read_linear(d), self.pre[1].read_linear(d * 1.31));
        let mut x = [0.0; 8];
        for i in 0..8 {
            x[i] = self.lp[i].process(self.lines[i].read_linear(self.len[i])) * self.g[i];
        }
        // fast Walsh-Hadamard transform, orthonormal
        let mut y = x;
        let mut h = 1;
        while h < 8 {
            let mut i = 0;
            while i < 8 {
                for j in i..i + h {
                    let (a, b) = (y[j], y[j + h]);
                    y[j] = a + b;
                    y[j + h] = a - b;
                }
                i += 2 * h;
            }
            h *= 2;
        }
        for i in 0..8 {
            self.lines[i].write(y[i] * 0.353_553_390_6 + if i % 2 == 0 { il } else { ir });
        }
        (x[0] - x[2] + x[4] - x[6], x[1] - x[3] + x[5] - x[7])
    }
}

pub struct ViolinEnsemble {
    fs: f64,
    kind: InstrumentKind,
    players: Vec<ViolinPlayer>,
    /// Solo: one instrument. Section: the left and the right desks.
    bodies: [ViolinBody; 2],
    cross: [DelayLine; 2],
    early: DelayLine,
    air: [Biquad; 2],
    room: Room,
    stage: Voicing,
    /// Targets set by the player / MIDI layer.
    pub params: ViolinParams,
    /// What the strings currently feel (smoothed toward `params`).
    cur: ViolinParams,
    primed: bool,
    pub timing_ms: f64,
    /// Section controls, 0..1.
    pub active_players: usize,
    pub spread: f64,
    pub humanize: f64,
    wear: Wear,
    last_air: f64,
    /// Per-note passive bridge-admittance energy balance (prevents artificial +/-14 dB
    /// spikes/holes where a string aligns with a narrow fitted body mode).
    admittance_trim: [f64; 128],
    /// External room-pressure bus (from VRIL / shared stage) for cross-instrument sympathetic bleed.
    room_pressure_in: f64,
}

impl ViolinEnsemble {
    /// Create a solo string (`num_players = 1`) or string section (`num_players = 2..16`).
    pub fn new(kind: InstrumentKind, fs: f64, num_players: usize, seed: u64) -> Self {
        let n = num_players.clamp(1, MAX_PLAYERS);
        let section = n > 1;
        let mut rng = Rng::new(seed);
        let mut players = Vec::with_capacity(n);
        for i in 0..n {
            let p_seed = seed ^ ((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut s0 = BowedString::new(kind, fs, p_seed);
            let mut s1 = BowedString::new(kind, fs, p_seed ^ 0xA5A5_5A5A_F0F0_0F0F);
            // Player-to-player variation in a section.
            let (seat, detune, pos_off, pres_off, vib_ph, drift_r, drift_d) = if !section {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.21, 0.35)
            } else {
                (
                    (i as f64 / (n - 1) as f64) * 2.0 - 1.0,
                    rng.next_bipolar(),
                    rng.next_bipolar() * 0.008,
                    rng.next_bipolar() * 0.05,
                    rng.next_unipolar() * TWO_PI,
                    0.14 + rng.next_unipolar() * 0.24,
                    1.6 + rng.next_unipolar() * 2.6,
                )
            };
            s0.set_section(section);
            s1.set_section(section);
            s0.set_humanize(0.0, pos_off, pres_off, vib_ph, drift_r, drift_d);
            s1.set_humanize(0.0, pos_off, pres_off, vib_ph + 1.0, drift_r * 1.1, drift_d);
            players.push(ViolinPlayer {
                strings: [s0, s1],
                held: [None; 2],
                last: 0,
                symp: SympatheticStrings::new(fs, kind),
                send: [1.0, 0.0],
                gain: 1.0,
                onset_spread_norm: if section { rng.next_unipolar() } else { 0.0 },
                detune,
                seat,
            });
        }
        // the section as a whole is in tune: scatter around zero
        let mean = players.iter().map(|p: &ViolinPlayer| p.detune).sum::<f64>() / n as f64;
        for p in &mut players {
            p.detune -= mean;
        }
        let table = body_table(kind, section);
        let size = if section { 0.0 } else { 0.0 };
        let stage = Voicing::of(kind, section);
        let mut params = ViolinParams::default();
        params.ambience = 0.5;
        let timing_ms = if !section {
            0.0
        } else {
            match kind {
                InstrumentKind::Violin => 18.0,
                InstrumentKind::Viola => 20.0,
                InstrumentKind::Cello => 24.0,
                InstrumentKind::Bass => 28.0,
            }
        };
        let max_cross = (0.002 * fs) as usize + 8;
        let mut e = Self {
            fs,
            kind,
            players,
            bodies: [ViolinBody::with_table(fs, kind, table, 1.0 + size), ViolinBody::with_table(fs, kind, table, 1.0 - size)],
            cross: [DelayLine::new(max_cross), DelayLine::new(max_cross)],
            early: DelayLine::new((0.04 * fs) as usize),
            air: [Biquad::bypass(); 2],
            room: Room::new(fs),
            stage,
            params,
            cur: params,
            primed: false,
            timing_ms,
            active_players: n,
            spread: 0.5,
            humanize: 0.5,
            wear: Wear::default(),
            last_air: -1.0,
            admittance_trim: [1.0; 128],
            room_pressure_in: 0.0,
        };
        e.rebuild_admittance_trim();
        e.seat_players();
        e
    }

    pub fn kind(&self) -> InstrumentKind {
        self.kind
    }

    pub fn num_players(&self) -> usize {
        self.players.len()
    }

    pub fn is_section(&self) -> bool {
        self.players.len() > 1
    }

    /// Inject external acoustic room pressure (e.g. from VRIL `AcousticStage` or a shared
    /// ensemble bus) so open sympathetic strings physically respond to the room.
    #[inline]
    pub fn inject_room_pressure(&mut self, pressure: f64) {
        self.room_pressure_in = pressure;
    }

    /// Recompute per-note passive bridge-admittance loading from the active body's modal table.
    /// Preserves the natural macro register contour while taming narrow-Q semitone spikes/holes.
    pub fn rebuild_admittance_trim(&mut self) {
        let mut log_g = [0.0_f64; 128];
        for m in 0..128 {
            let hz = crate::dsp::midi_to_hz(m as f64);
            log_g[m] = self.bodies[0].modal_rms_gain(hz).max(1e-4).ln();
        }
        for m in 0..128 {
            let mut acc = 0.0;
            let mut wsum = 0.0;
            for d in -7_i32..=7 {
                let idx = (m as i32 + d).clamp(0, 127) as usize;
                let w = 1.0 - (d.abs() as f64) / 8.0;
                acc += log_g[idx] * w;
                wsum += w;
            }
            let smooth = acc / wsum;
            let diff = smooth - log_g[m];
            self.admittance_trim[m] = (diff * 0.96).exp().clamp(0.18, 4.5);
        }
    }

    /// Seats, gains and intonation scatter after a change of section size or spread.
    pub fn seat_players(&mut self) {
        let n = self.active_players.clamp(1, self.players.len());
        self.active_players = n;
        let section = self.players.len() > 1;
        for (i, pl) in self.players.iter_mut().enumerate() {
            let seat = if n > 1 { (i as f64 / (n - 1) as f64) * 2.0 - 1.0 } else { 0.0 };
            pl.seat = seat;
            let ang = (seat * (self.spread).min(1.0) + 1.0) * 0.25 * std::f64::consts::PI;
            pl.send = if section { [ang.cos(), ang.sin()] } else { [1.0, 0.0] };
            pl.gain = 1.0 / (n as f64).sqrt();
            let cents = if section { pl.detune * 8.0 * self.humanize } else { 0.0 };
            for (k, s) in pl.strings.iter_mut().enumerate() {
                let (pos, pres, ph, dr, dd) = s.humanize_state();
                s.set_humanize(cents, pos, pres, ph, dr, if section { dd } else { 0.35 } * if k == 0 { 1.0 } else { 1.0 });
            }
        }
    }

    fn onset_delay(&self, i: usize) -> usize {
        (self.players[i].onset_spread_norm * self.timing_ms * 2.0 * self.humanize * 0.001 * self.fs) as usize
    }

    fn prime(&mut self) {
        if !self.primed {
            self.cur = self.params;
            self.primed = true;
        }
    }

    /// Play `notes` (at most two per player) with the given velocity. Players are
    /// dealt across the notes (divisi); a player whose note changes while the bow
    /// is on the string plays the change legato when `legato` is set.
    pub fn set_notes(&mut self, notes: &[u8], velocity: f64, legato: bool) {
        self.prime();
        let p = self.params;
        let n = self.active_players;
        let solo = self.players.len() == 1;
        for i in 0..self.players.len() {
            let mut want = [None; 2];
            if i < n && !notes.is_empty() {
                if solo {
                    // double stop: the two most recent notes
                    let k = notes.len();
                    want[0] = Some(notes[k - 1]);
                    if k > 1 {
                        want[1] = Some(notes[k - 2]);
                    }
                } else {
                    want[0] = Some(notes[(i * notes.len()) / n.max(1) % notes.len()]);
                }
            }
            let delay = self.onset_delay(i);
            let pl = &mut self.players[i];
            // Strings already holding a wanted note keep it.
            let mut used = [false; 2];
            let mut todo = [None; 2];
            let mut nt = 0;
            for w in want.into_iter().flatten() {
                match (0..2).find(|&s| !used[s] && pl.held[s] == Some(w) && pl.strings[s].is_held()) {
                    Some(s) => used[s] = true,
                    None => {
                        todo[nt] = Some(w);
                        nt += 1;
                    }
                }
            }
            for w in todo.into_iter().flatten() {
                // Prefer the string that is sounding (legato), else a free one.
                let s = (0..2).find(|&s| !used[s] && pl.strings[s].is_held()).or_else(|| (0..2).find(|&s| !used[s])).unwrap_or(pl.last);
                used[s] = true;
                let from = pl.held[s];
                let sounding = pl.strings[s].is_held();
                let struck = matches!(p.articulation, Articulation::Pizzicato | Articulation::ColLegno);
                if sounding && legato && !struck {
                    let same_string = from.map_or(false, |f| string_for(self.kind, f as f64, p.alt_fingering) == string_for(self.kind, w as f64, p.alt_fingering));
                    if same_string {
                        pl.strings[s].glide_to(w as f64, &p);
                    } else {
                        // String crossing: the old string rings on, the bow lands on the new one.
                        let o = 1 - s;
                        if !used[o] {
                            pl.strings[s].note_off();
                            pl.held[s] = None;
                            pl.strings[o].note_on_crossing(w as f64, velocity, &p, delay / 3);
                            pl.held[o] = Some(w);
                            used[o] = true;
                            used[s] = false;
                            pl.last = o;
                            continue;
                        }
                        pl.strings[s].glide_to(w as f64, &p);
                    }
                } else {
                    pl.strings[s].note_on(w as f64, velocity, &p, delay);
                }
                pl.held[s] = Some(w);
                pl.last = s;
            }
            for s in 0..2 {
                if !used[s] && pl.strings[s].is_held() {
                    pl.strings[s].note_off();
                    pl.held[s] = None;
                }
            }
        }
    }

    pub fn note_on(&mut self, note: f64, velocity: f64) {
        self.set_notes(&[note.round().clamp(0.0, 127.0) as u8], velocity, false);
    }

    /// Divisi / double-stop chord across the section players.
    pub fn chord_on(&mut self, notes: &[f64], velocity: f64) {
        let mut b = [0u8; 8];
        let k = notes.len().min(8);
        for i in 0..k {
            b[i] = notes[i].round().clamp(0.0, 127.0) as u8;
        }
        self.set_notes(&b[..k], velocity, true);
    }

    /// Legato transition to `note` with the bow on the string.
    pub fn glide_to(&mut self, note: f64) {
        self.set_notes(&[note.round().clamp(0.0, 127.0) as u8], 0.72, true);
    }

    pub fn rebow(&mut self) {
        for pl in &mut self.players {
            for s in &mut pl.strings {
                s.rebow();
            }
        }
    }

    pub fn note_off(&mut self) {
        self.note_off_velocity(0.5);
    }

    pub fn note_off_velocity(&mut self, release_velocity: f64) {
        for pl in &mut self.players {
            for (s, h) in pl.strings.iter_mut().zip(&mut pl.held) {
                s.note_off_velocity(release_velocity);
                *h = None;
            }
        }
    }

    /// Per-note pitch offset, bow force and bow position (MPE / poly aftertouch).
    pub fn set_note_mod(&mut self, note: u8, bend_st: f64, pressure: f64, position: f64) {
        for pl in &mut self.players {
            for (s, h) in pl.strings.iter_mut().zip(&pl.held) {
                if *h == Some(note) {
                    s.bend_st = bend_st;
                    s.pressure_add = pressure;
                    s.position_add = position;
                }
            }
        }
    }

    pub fn panic(&mut self) {
        for pl in &mut self.players {
            for (s, h) in pl.strings.iter_mut().zip(&mut pl.held) {
                s.kill();
                *h = None;
            }
            pl.symp.reset();
        }
        for b in &mut self.bodies {
            b.reset();
        }
    }

    pub fn wear(&self) -> Wear {
        self.wear
    }

    /// Age the instrument(s): pegs, strings, hair, seams. `amount == 0` leaves
    /// every number at its mint value.
    pub fn set_wear(&mut self, w: Wear) {
        self.wear = w;
        let (tun, exc, loss, noise, st) = (
            w.level(WearDomain::Tuning),
            w.level(WearDomain::Exciter),
            w.level(WearDomain::Loss),
            w.level(WearDomain::Noise),
            w.level(WearDomain::Structure),
        );
        let open = self.kind.open_midi();
        for (i, pl) in self.players.iter_mut().enumerate() {
            let part = |s: u32| (i as u32) * 8 + s;
            let mut sw = StringWear::default();
            if !w.is_mint() {
                for s in 0..4 {
                    // Pegs slip flat more often than sharp; one string may be far out.
                    let g = w.part_gauss(part(s as u32), 1);
                    sw.detune[s] = tun * (22.0 * g - 14.0 * g.abs() - 45.0 * w.fault(part(s as u32), 2, WearDomain::Tuning, 0.35));
                }
                sw.falseness = tun * tun * (0.4 + 0.6 * w.part(part(0), 3).abs());
                sw.dead = loss * (0.6 + 0.4 * w.part(part(0), 4).abs());
                sw.bald = exc * (0.5 + 0.5 * w.part(part(0), 5).abs());
                sw.hiss = 0.6 * exc * exc + 0.5 * noise * noise;
                sw.wolf = st * (0.5 + 0.5 * w.part(part(0), 6).abs());
            }
            for s in &mut pl.strings {
                s.set_wear(sw);
            }
            pl.symp.tune(self.fs, open, sw.detune);
        }
        for (k, b) in self.bodies.iter_mut().enumerate() {
            b.set_wear(BodyWear { seams: st, buzz: noise * (0.3 + 0.7 * st.max(noise)), seed: w.seed.wrapping_add(k as u64 * 77) });
        }
    }

    pub fn render_stereo(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let len = out_l.len().min(out_r.len());
        let mut pos = 0;
        while pos < len {
            let n = (len - pos).min(CHUNK);
            self.render_chunk(&mut out_l[pos..pos + n], &mut out_r[pos..pos + n]);
            pos += n;
        }
    }

    fn smooth_params(&mut self, n: usize) {
        self.prime();
        let t = self.params;
        let c = 1.0 - (-(n as f64) / (0.012 * self.fs)).exp();
        let p = &mut self.cur;
        macro_rules! sm {
            ($($f:ident),*) => { $( p.$f += c * (t.$f - p.$f); )* };
        }
        sm!(expression, bow_pressure, bow_position, brightness, fullness, vibrato_rate, vibrato_depth, vibrato_onset,
            tremolo_depth, tremolo_rate, portamento_ms, sordino, bow_noise, bow_unsteady, bow_catch, attack, accent, bounce,
            finger_damping, sympathetic, ambience, room_size, source_angle, source_distance, mic_spread, divisi_anti_phase,
            manual_bow_pos, tuning_hz, pitch_bend, volume);
        for i in 0..12 {
            p.micro_tuning_cents[i] += c * (t.micro_tuning_cents[i] - p.micro_tuning_cents[i]);
        }
        p.manual_bowing = t.manual_bowing;
        p.alt_fingering = t.alt_fingering;
        p.bow_lift = t.bow_lift;
        p.harmonics = t.harmonics;
        p.raw_bridge = t.raw_bridge;
        if p.articulation != t.articulation {
            // Changing the stroke lifts the bow: what is sounding rings out.
            let arco = |a: Articulation| matches!(a, Articulation::Arco | Articulation::Spiccato);
            if arco(p.articulation) != arco(t.articulation) {
                for pl in &mut self.players {
                    for s in &mut pl.strings {
                        s.note_off();
                    }
                }
            }
            p.articulation = t.articulation;
        }
    }

    fn render_chunk(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let n = out_l.len();
        self.smooth_params(n);
        let p = self.cur;
        let section = self.players.len() > 1;
        let raw = p.raw_bridge;
        let mut bus = [[0.0f64; CHUNK]; 2];
        let symp_gain = 2.0 * self.stage.symp * p.sympathetic;
        for pl in &mut self.players {
            if !pl.strings[0].is_active() && !pl.strings[1].is_active() && symp_gain <= 0.0 {
                continue;
            }
            // Open strings that are being played or stopped do not ring freely.
            for k in 0..4 {
                pl.symp.damp[k] = 0.0;
            }
            for (s, h) in pl.strings.iter().zip(&pl.held) {
                if let (true, Some(h)) = (s.is_held(), h) {
                    pl.symp.damp[string_for(self.kind, *h as f64, p.alt_fingering)] = 1.0;
                }
            }
            let g = pl.gain;
            let trim0 = pl.held[0].map_or(1.0, |h| self.admittance_trim[h.min(127) as usize]);
            let trim1 = pl.held[1].map_or(1.0, |h| self.admittance_trim[h.min(127) as usize]);
            let room_p = self.room_pressure_in * 0.35;
            for i in 0..n {
                let bridge = pl.strings[0].process_sample(&p) * trim0
                    + pl.strings[1].process_sample(&p) * trim1;
                let x = if symp_gain > 0.0 && !raw {
                    bridge + pl.symp.process(bridge * symp_gain + room_p)
                } else {
                    bridge
                };
                bus[0][i] += x * g * pl.send[0];
                bus[1][i] += x * g * pl.send[1];
            }
        }

        let vol = p.volume * if raw { 1.0 } else { MAKEUP };
        if raw {
            for i in 0..n {
                let x = (bus[0][i] + bus[1][i]) * vol;
                out_l[i] = x as f32;
                out_r[i] = x as f32;
            }
            return;
        }

        for b in &mut self.bodies {
            b.update_controls(p.brightness, p.fullness, p.sordino);
        }
        // Stage: distance dulls and quietens, the microphone pair sets the width.
        let dist = p.source_distance.clamp(0.0, 1.0);
        if (dist - self.last_air).abs() > 1e-4 {
            self.last_air = dist;
            let shelf = Biquad::high_shelf(self.fs, 5000.0, 0.7, -10.0 * (dist - 0.3));
            self.air[0].set_coeffs_from(shelf);
            self.air[1].set_coeffs_from(shelf);
        }
        let width = (p.mic_spread / 0.7).clamp(0.0, 1.6);
        let near = (1.0 - 0.6 * (dist - 0.3)).max(0.2);
        let ang = p.source_angle.clamp(-1.0, 1.0);
        let (pan_l, pan_r) = ((1.0 - ang).min(1.0), (1.0 + ang).min(1.0));
        let ms = 0.001 * self.fs;
        let size = (p.room_size / 0.85).clamp(0.4, 2.2);
        let early = self.stage.early * (0.5 + dist / 0.6) * (p.ambience / 0.5).min(2.0);
        let cross_d = (0.00035 * self.spread * 2.0 * self.fs).max(1.0);
        let cross_g = (1.0 - 0.8 * self.spread).clamp(0.0, 1.0);
        for i in 0..n {
            let (l, r) = if section {
                let (ma, sa) = self.bodies[0].process_ms(bus[0][i]);
                let (mb, sb) = self.bodies[1].process_ms(bus[1][i]);
                // left desks sit nearer the left microphone, right desks the right one
                let ws = width * 0.3;
                let (al, ar) = (ma + ws * sa, ma - ws * sa);
                let (bl, br) = (mb + ws * sb, mb - ws * sb);
                self.cross[0].write(ar);
                self.cross[1].write(bl);
                (al + cross_g * self.cross[1].read_linear(cross_d), br + cross_g * self.cross[0].read_linear(cross_d))
            } else {
                let (m, s) = self.bodies[0].process_ms(bus[0][i]);
                (m + width * s, m - width * s)
            };
            let mono = 0.5 * (l + r);
            self.early.write(mono);
            let (mut el, mut er) = (0.0, 0.0);
            for k in 0..4 {
                let (dl, gl) = EARLY_MS[0][k];
                let (dr, gr) = EARLY_MS[1][k];
                // a coincident pair hears identical reflections
                el += gl * self.early.read_linear(dl * ms * size);
                er += self.early.read_linear((dl + width.min(1.0) * (dr - dl)) * ms * size) * (gl + width.min(1.0) * (gr - gl));
            }
            out_l[i] = (self.air[0].process(l + early * el) * vol * near * pan_l) as f32;
            out_r[i] = (self.air[1].process(r + early * er) * vol * near * pan_r) as f32;
        }

        // Room. A wider-spaced pair hears more of it, and so does a distant one.
        let wet = 0.1 * self.stage.room * (p.ambience / 0.5) * (0.8 + 0.2 * p.mic_spread / 0.7) * (0.6 + 0.4 * dist / 0.3);
        self.room.set(self.stage.room_size * (p.room_size / 0.85).powf(1.5), p.room_size / 0.85, self.stage.room_damping);
        for i in 0..n {
            let (dl, dr) = (out_l[i] as f64, out_r[i] as f64);
            let (wl, wr) = self.room.process(dl, dr);
            out_l[i] = soft_limit((dl + wet * wl) as f32);
            out_r[i] = soft_limit((dr + wet * wr) as f32);
        }
    }
}

#[inline]
fn soft_limit(x: f32) -> f32 {
    let ax = x.abs();
    if ax <= 0.85 {
        x
    } else {
        x.signum() * (0.85 + 0.14 * ((ax - 0.85) / 0.14).tanh())
    }
}
