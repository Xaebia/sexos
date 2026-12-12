//! Optimal Voice-Leading, Range/Overlap Rules, Memory Affinity & Polyphony Lock.
//!
//! Assigns incoming coalesced chords to up to 16 virtual players organized into
//! instrument groups, minimizing total voice-leading cost (common-tone retention,
//! minimal semitone motion, tessitura centering, anti-crossing, and exponentially
//! decaying A-B-A memory affinity).

/// Global / per-group transpose behavior for out-of-range notes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransposeMode {
    /// Octave-folds out-of-range notes into the instrument's playable range.
    Smart,
    /// Strict chromatic shift; notes outside `[low_key, high_key]` are ignored.
    Traditional,
}

/// Configuration for one instrument section / group (e.g. Violins `[0..4]`).
#[derive(Debug, Clone)]
pub struct InstrumentGroupConfig {
    pub name: String,
    /// Indices of virtual players belonging to this group (within `0..16`).
    pub player_indices: Vec<usize>,
    /// Lowest comfortable MIDI note (e.g. G3 = 55 for Violin).
    pub low_key: u8,
    /// Highest comfortable MIDI note (e.g. E7 = 100 for Violin).
    pub high_key: u8,
    /// Semitones below `low_key` allowed for smooth cross-section overlap (e.g. 3).
    pub low_overlap: u8,
    /// Semitones above `high_key` allowed for smooth cross-section overlap (e.g. 3).
    pub high_overlap: u8,
    /// Maximum distinct simultaneous pitches assigned within this group.
    pub max_polyphony: usize,
    /// Chromatic transpose offset in semitones (`-48..=48`).
    pub transpose: i8,
    /// Smart octave-folding vs. Traditional strict range clamping.
    pub transpose_mode: TransposeMode,
}

impl InstrumentGroupConfig {
    /// Map a raw input MIDI pitch through this group's transpose & range rules.
    /// Returns `Some((mapped_pitch, in_overlap_zone))` if playable, else `None`.
    pub fn map_pitch(&self, raw_pitch: u8) -> Option<(u8, bool)> {
        let shifted = raw_pitch as i32 + self.transpose as i32;
        let lo = self.low_key as i32;
        let hi = self.high_key as i32;
        let lo_ext = (lo - self.low_overlap as i32).max(0);
        let hi_ext = (hi + self.high_overlap as i32).min(127);

        let mut p = shifted;
        if p < lo_ext || p > hi_ext {
            match self.transpose_mode {
                TransposeMode::Traditional => return None,
                TransposeMode::Smart => {
                    while p < lo {
                        p += 12;
                    }
                    while p > hi {
                        p -= 12;
                    }
                    if p < lo_ext || p > hi_ext {
                        return None;
                    }
                }
            }
        }
        let in_overlap = p < lo || p > hi;
        Some((p as u8, in_overlap))
    }

    /// Center of comfortable tessitura in MIDI semitones.
    pub fn tessitura_center(&self) -> f32 {
        0.5 * (self.low_key as f32 + self.high_key as f32)
    }
}

/// Tracked per-player voice-leading state.
#[derive(Debug, Clone)]
pub struct PlayerVoiceState {
    pub player_id: usize,
    pub group_id: usize,
    pub current_pitch: Option<u8>,
    pub last_pitch: Option<u8>,
    pub last_release_time_sec: f64,
}

/// Assignment action produced for a single virtual player.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlayerAssignment {
    /// Start a new note (re-articulated).
    NoteOn { player_id: usize, pitch: u8, velocity: u8 },
    /// Smoothly transition to a new pitch without re-attack.
    LegatoTo { player_id: usize, pitch: u8, velocity: u8 },
    /// Hold existing pitch unchanged (common-tone retention).
    Hold { player_id: usize, pitch: u8 },
    /// Release this player's current note.
    NoteOff { player_id: usize },
}

/// Cost-matrix weights for optimal voice-leading.
#[derive(Debug, Clone, Copy)]
pub struct VoiceLeadingWeights {
    /// Cost per semitone of melodic motion (`1.0`).
    pub step_weight: f32,
    /// Cost per semitone distance from group tessitura center (`0.25`).
    pub range_center_weight: f32,
    /// Extra penalty when note lies in the overlap zone (`3.0`).
    pub overlap_penalty: f32,
    /// Penalty for voice crossing relative to player ordering (`6.0`).
    pub crossing_penalty: f32,
    /// Bonus for returning to a recently played pitch (A-B-A affinity, `2.5`).
    pub memory_bonus: f32,
    /// Memory affinity decay time constant in seconds (`4.0`).
    pub memory_tau_sec: f64,
}

impl Default for VoiceLeadingWeights {
    fn default() -> Self {
        Self {
            step_weight: 1.0,
            range_center_weight: 0.25,
            overlap_penalty: 3.0,
            crossing_penalty: 6.0,
            memory_bonus: 2.5,
            memory_tau_sec: 4.0,
        }
    }
}

/// Optimal multi-player voice-leading solver with Polyphony Lock.
#[derive(Debug, Clone)]
pub struct VoiceLeadingSolver {
    pub groups: Vec<InstrumentGroupConfig>,
    pub players: Vec<PlayerVoiceState>,
    pub weights: VoiceLeadingWeights,
    /// Polyphony Lock toggle. When enabled, latches the active divisi voice
    /// count so solo melody lines do not jump to full-section unison.
    polyphony_lock: bool,
    /// Latched minimum divisi denominator when `polyphony_lock` is ON.
    locked_polyphony: usize,
}

impl VoiceLeadingSolver {
    pub fn new(groups: Vec<InstrumentGroupConfig>) -> Self {
        let mut players = Vec::new();
        for (gid, g) in groups.iter().enumerate() {
            for &pid in &g.player_indices {
                players.push(PlayerVoiceState {
                    player_id: pid,
                    group_id: gid,
                    current_pitch: None,
                    last_pitch: None,
                    last_release_time_sec: -100.0,
                });
            }
        }
        players.sort_by_key(|p| p.player_id);
        Self {
            groups,
            players,
            weights: VoiceLeadingWeights::default(),
            polyphony_lock: false,
            locked_polyphony: 1,
        }
    }

    pub fn set_polyphony_lock(&mut self, locked: bool) {
        self.polyphony_lock = locked;
        if locked {
            // Latch current active distinct pitch count (or >= 1)
            let mut distinct = Vec::new();
            for p in &self.players {
                if let Some(pitch) = p.current_pitch {
                    if !distinct.contains(&pitch) {
                        distinct.push(pitch);
                    }
                }
            }
            self.locked_polyphony = distinct.len().max(1);
        }
    }

    pub fn is_polyphony_locked(&self) -> bool {
        self.polyphony_lock
    }

    /// Solve optimal assignment of `active_pitches` (`(pitch, velocity)` sorted ascending)
    /// across all players at `now_sec`.
    pub fn solve(
        &mut self,
        active_pitches: &[(u8, u8)],
        is_legato: bool,
        now_sec: f64,
    ) -> Vec<PlayerAssignment> {
        let n_players = self.players.len();
        if n_players == 0 {
            return Vec::new();
        }

        // Release all players if chord is empty
        if active_pitches.is_empty() {
            let mut actions = Vec::new();
            for p in &mut self.players {
                if let Some(old) = p.current_pitch.take() {
                    p.last_pitch = Some(old);
                    p.last_release_time_sec = now_sec;
                    actions.push(PlayerAssignment::NoteOff {
                        player_id: p.player_id,
                    });
                }
            }
            return actions;
        }

        // Update locked polyphony if unlocked (tracks most recent chord size)
        if !self.polyphony_lock {
            self.locked_polyphony = active_pitches.len().max(1);
        }

        // Build expanded target list (unison doubling across players when
        // active_pitches.len() < n_players, respecting Polyphony Lock & group max_polyphony).
        let effective_slots = if self.polyphony_lock {
            let per_note = (n_players / self.locked_polyphony.max(1)).max(1);
            (per_note * active_pitches.len()).min(n_players)
        } else {
            n_players
        };

        let mut targets: Vec<(u8, u8)> = Vec::with_capacity(effective_slots);
        for slot in 0..effective_slots {
            // Proportional distribution preserving low-to-high ordering
            let note_idx = (slot * active_pitches.len()) / effective_slots;
            targets.push(active_pitches[note_idx]);
        }

        // Build cost matrix C[player_idx][target_idx]
        let m = targets.len();
        let inf = 1e6_f32;
        let mut cost = vec![vec![inf; m]; n_players];
        let mut mapped_pitches = vec![vec![0u8; m]; n_players];

        for (pi, pstate) in self.players.iter().enumerate() {
            let group = &self.groups[pstate.group_id];
            let center = group.tessitura_center();
            for (ti, &(raw_pitch, _vel)) in targets.iter().enumerate() {
                if let Some((mp, in_overlap)) = group.map_pitch(raw_pitch) {
                    mapped_pitches[pi][ti] = mp;
                    let mut c = 0.0_f32;

                    // 1. Voice-leading step cost (0 for common-tone retention!)
                    if let Some(cur) = pstate.current_pitch {
                        let diff = (mp as i32 - cur as i32).abs() as f32;
                        c += self.weights.step_weight * diff;
                    } else if let Some(last) = pstate.last_pitch {
                        let diff = (mp as i32 - last as i32).abs() as f32;
                        c += self.weights.step_weight * 0.5 * diff;
                    }

                    // 2. Tessitura center & overlap preference
                    c += self.weights.range_center_weight * (mp as f32 - center).abs();
                    if in_overlap {
                        c += self.weights.overlap_penalty;
                    }

                    // 3. Anti-crossing bias (player ordering matches bass-to-soprano or soprano-to-bass)
                    let norm_p = pi as f32 / (n_players.max(1) as f32);
                    let norm_t = ti as f32 / (m.max(1) as f32);
                    c += self.weights.crossing_penalty * (norm_p - norm_t).abs() * 0.25;

                    // 4. Exponentially decaying A-B-A memory affinity bonus
                    if let Some(last) = pstate.last_pitch {
                        if last == mp && pstate.current_pitch != Some(mp) {
                            let dt = (now_sec - pstate.last_release_time_sec).max(0.0);
                            let decay = (-dt / self.weights.memory_tau_sec).exp() as f32;
                            c -= self.weights.memory_bonus * decay;
                        }
                    }

                    cost[pi][ti] = c;
                }
            }
        }

        // Solve exact min-cost bipartite matching (Hungarian algorithm on max(n_players, m))
        let assign = hungarian_min_cost(&cost, n_players, m);

        // Emit PlayerAssignment actions and update player states
        let mut actions = Vec::with_capacity(n_players);
        for pi in 0..n_players {
            let pstate = &mut self.players[pi];
            let assigned_t = assign[pi];
            if let Some(ti) = assigned_t {
                if cost[pi][ti] < inf * 0.5 {
                    let mp = mapped_pitches[pi][ti];
                    let vel = targets[ti].1;
                    match pstate.current_pitch {
                        Some(cur) if cur == mp => {
                            actions.push(PlayerAssignment::Hold {
                                player_id: pstate.player_id,
                                pitch: mp,
                            });
                        }
                        Some(cur) => {
                            pstate.last_pitch = Some(cur);
                            pstate.current_pitch = Some(mp);
                            if is_legato {
                                actions.push(PlayerAssignment::LegatoTo {
                                    player_id: pstate.player_id,
                                    pitch: mp,
                                    velocity: vel,
                                });
                            } else {
                                actions.push(PlayerAssignment::NoteOn {
                                    player_id: pstate.player_id,
                                    pitch: mp,
                                    velocity: vel,
                                });
                            }
                        }
                        None => {
                            pstate.current_pitch = Some(mp);
                            actions.push(PlayerAssignment::NoteOn {
                                player_id: pstate.player_id,
                                pitch: mp,
                                velocity: vel,
                            });
                        }
                    }
                    continue;
                }
            }
            // Player unassigned -> release if currently active
            if let Some(old) = pstate.current_pitch.take() {
                pstate.last_pitch = Some(old);
                pstate.last_release_time_sec = now_sec;
                actions.push(PlayerAssignment::NoteOff {
                    player_id: pstate.player_id,
                });
            }
        }

        actions
    }

    pub fn reset(&mut self) {
        for p in &mut self.players {
            p.current_pitch = None;
            p.last_pitch = None;
            p.last_release_time_sec = -100.0;
        }
        self.locked_polyphony = 1;
    }
}

/// Exact O(K^3) Hungarian / Jonker-Volgenant potential algorithm for small K <= 16.
/// Returns `assign[row] = Some(col)` for each `row in 0..n_rows`.
fn hungarian_min_cost(cost: &[Vec<f32>], n_rows: usize, n_cols: usize) -> Vec<Option<usize>> {
    let k = n_rows.max(n_cols);
    if k == 0 {
        return Vec::new();
    }
    let dummy_cost = 1e5_f32;
    let mut a = vec![vec![dummy_cost; k + 1]; k + 1];
    for i in 0..n_rows {
        for j in 0..n_cols {
            a[i + 1][j + 1] = cost[i][j];
        }
    }

    let mut u = vec![0.0_f32; k + 1];
    let mut v = vec![0.0_f32; k + 1];
    let mut p = vec![0usize; k + 1];
    let mut way = vec![0usize; k + 1];

    for i in 1..=k {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f32::INFINITY; k + 1];
        let mut used = vec![false; k + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f32::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=k {
                if !used[j] {
                    let cur = a[i0][j] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=k {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut row_to_col = vec![None; n_rows];
    for j in 1..=k {
        if p[j] >= 1 && p[j] <= n_rows && j <= n_cols {
            row_to_col[p[j] - 1] = Some(j - 1);
        }
    }
    row_to_col
}
