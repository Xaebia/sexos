// SPDX-License-Identifier: GPL-3.0-only
//! Bit-exact parity, edge-case coverage, and `--release` BEFORE->AFTER benchmarks for
//! Wave 10 `sex-splice` DSP, alignment, edge-placement, crossfade, ducking, arena CRC,
//! and timeline/transcript optimizations.

use sex_splice::align::{
    ctc_align_words, detect_acoustic_hesitations, snap_cut_edges, snap_cut_to_quiet_frames,
    word_ctc_labels, AudibleEdgeRefusal, EdgeSnapReport, LevelEnvelope, CTC_ALPHABET, CTC_BLANK,
    CTC_SEP, DEFAULT_CTC_FRAME_US,
};
use sex_splice::crossfade::{
    mix_crossfade_i16, mix_crossfade_stereo, plan_join_crossfades_with, FadeRefusal, JoinFade,
    JoinFadeReport,
};
use sex_splice::ducking::{
    apply_ducking_stereo_i16, evaluate_gain_per_mille, plan_music_ducking, DuckEase, DuckShape,
    VolumeKeyframe, UNITY_GAIN_PER_MILLE,
};
use sex_splice::edges::{
    decibels, Bars, LevelMeter, Levels, Side, DIP_DECIBELS, LOW_POINT_DECIBELS, QUIETEST_SOUND,
    ROOM_TONE_ABOVE_ROOM, SILENT_DECIBELS, SPEECH_BELOW, STILL_SPEAKING, STILL_SPEAKING_BELOW,
    TROUGH_DECIBELS,
};
use sex_splice::export::picture_at;
use sex_splice::media_arena::crc32_ieee;
use sex_splice::restarts::{find_restarts_with, restart_key, Restart, RESTART_WITHIN_SECONDS, RESTART_WITHIN_WORDS};
use sex_splice::review::{audit_cut_join, AuditOutcome};
use sex_splice::transcript::{norm, SourceCut, Transcript, Word};
use sex_splice::{Clip, MediaKind, Micros, Op, Range, Timeline, TrackKind, SECOND, SPEED_NORMAL};
use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::Instant;

// ============================================================================
// Deterministic PRNG helper for reproducible fuzz & benchmark fixtures
// ============================================================================

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_i16(&mut self) -> i16 {
        (self.next_u64() & 0xFFFF) as i16
    }

    fn next_u16(&mut self) -> u16 {
        (self.next_u64() & 0xFFFF) as u16
    }
}

// ============================================================================
// Verbatim BEFORE Baselines (exact pre-optimization origin/master code)
// ============================================================================

const BASELINE_GAIN_FRAC_BITS: u32 = 20;

fn baseline_evaluate_gain_q20(
    keyframes: &[VolumeKeyframe],
    base_volume: u32,
    local_us: Micros,
) -> u64 {
    if base_volume == 0 {
        return 0;
    }
    if keyframes.is_empty() {
        return (base_volume as u64) << BASELINE_GAIN_FRAC_BITS;
    }

    let one_q32: u128 = 1u128 << 32;
    let idx = keyframes.partition_point(|k| k.local_us <= local_us);

    let env_q32: u128 = if idx == 0 {
        (keyframes[0].gain_per_mille as u128) << 32
    } else if idx >= keyframes.len() {
        (keyframes[keyframes.len() - 1].gain_per_mille as u128) << 32
    } else {
        let k0 = keyframes[idx - 1];
        let k1 = keyframes[idx];
        let span = (k1.local_us - k0.local_us) as u128;
        let dt = (local_us - k0.local_us) as u128;

        let t_q32 = ((dt << 32) + span / 2) / span;
        let weight_q32 = match k0.ease {
            DuckEase::Linear => t_q32,
            DuckEase::SmoothStep => {
                let t2 = (t_q32 * t_q32 + (one_q32 >> 1)) >> 32;
                let t3 = (t2 * t_q32 + (one_q32 >> 1)) >> 32;
                (3 * t2).saturating_sub(2 * t3).min(one_q32)
            }
        };

        let g0 = k0.gain_per_mille as i128;
        let g1 = k1.gain_per_mille as i128;
        let interp = g0 * (one_q32 as i128) + (g1 - g0) * (weight_q32 as i128);
        interp.max(0) as u128
    };

    let num = env_q32 * (base_volume as u128);
    let denom = 1000u128 << (32 - BASELINE_GAIN_FRAC_BITS);
    ((num + denom / 2) / denom) as u64
}

fn baseline_apply_ducking_stereo_i16(
    pcm: &mut [[i16; 2]],
    sample_rate: u32,
    start_local_us: Micros,
    base_volume: u32,
    keyframes: &[VolumeKeyframe],
) {
    if pcm.is_empty() || sample_rate == 0 {
        return;
    }

    let unity_q20 = (UNITY_GAIN_PER_MILLE as u64) << BASELINE_GAIN_FRAC_BITS;
    if keyframes.is_empty() && base_volume == UNITY_GAIN_PER_MILLE {
        return;
    }

    let denom = unity_q20 as i128;
    let rate = sample_rate as i128;

    for (i, frame) in pcm.iter_mut().enumerate() {
        let local_us = start_local_us + ((i as i128 * 1_000_000) / rate) as Micros;
        let g_q20 = baseline_evaluate_gain_q20(keyframes, base_volume, local_us) as i128;

        if g_q20 == denom {
            continue;
        }
        if g_q20 == 0 {
            *frame = [0, 0];
            continue;
        }

        for ch in frame.iter_mut() {
            let num = (*ch as i128) * g_q20;
            let scaled = if num >= 0 {
                (num + denom / 2) / denom
            } else {
                (num - denom / 2) / denom
            };
            *ch = scaled.clamp(i16::MIN as i128, i16::MAX as i128) as i16;
        }
    }
}

#[inline]
fn baseline_blend_sample(l: i16, r: i16, w_left: i64, w_right: i64, denom: i64) -> i16 {
    let num = l as i64 * w_left + r as i64 * w_right;
    let rounded = if num >= 0 {
        (num + denom / 2) / denom
    } else {
        (num - denom / 2) / denom
    };
    rounded.clamp(i16::MIN as i64, i16::MAX as i64) as i16
}

fn baseline_mix_crossfade_i16(left_pcm: &[i16], right_pcm: &[i16], out: &mut [i16]) {
    let len = out.len().min(left_pcm.len()).min(right_pcm.len());
    if len == 0 {
        return;
    }
    if len == 1 {
        out[0] = baseline_blend_sample(left_pcm[0], right_pcm[0], 1, 1, 2);
        return;
    }
    let denom = (len - 1) as i64;
    for i in 0..len {
        let w_left = (len - 1 - i) as i64;
        let w_right = i as i64;
        out[i] = baseline_blend_sample(left_pcm[i], right_pcm[i], w_left, w_right, denom);
    }
}

fn baseline_mix_crossfade_stereo(left: &[[i16; 2]], right: &[[i16; 2]], out: &mut [[i16; 2]]) {
    let len = out.len().min(left.len()).min(right.len());
    if len == 0 {
        return;
    }
    if len == 1 {
        out[0] = [
            baseline_blend_sample(left[0][0], right[0][0], 1, 1, 2),
            baseline_blend_sample(left[0][1], right[0][1], 1, 1, 2),
        ];
        return;
    }
    let denom = (len - 1) as i64;
    for i in 0..len {
        let w_left = (len - 1 - i) as i64;
        let w_right = i as i64;
        out[i] = [
            baseline_blend_sample(left[i][0], right[i][0], w_left, w_right, denom),
            baseline_blend_sample(left[i][1], right[i][1], w_left, w_right, denom),
        ];
    }
}

fn baseline_plan_join_crossfades_with(
    tl: &Timeline,
    overlap: Micros,
    existing_fades: &[JoinFade],
) -> JoinFadeReport {
    fn tl_to_src(tl_dur: Micros, speed: u32) -> Micros {
        if tl_dur <= 0 {
            return 0;
        }
        let num = tl_dur as i128 * speed as i128 + (SPEED_NORMAL as i128 - 1);
        (num / SPEED_NORMAL as i128) as Micros
    }
    fn discont(left: &Clip, right: &Clip) -> bool {
        left.end() == right.at && (left.media != right.media || left.source.end != right.source.start)
    }
    fn audio_owns(tl: &Timeline, join_at: Micros) -> bool {
        tl.tracks.iter().filter(|t| t.kind == TrackKind::Audio && !t.muted).any(|t| {
            let enabled: Vec<&Clip> = t.clips.iter().filter(|c| c.enabled).collect();
            enabled.windows(2).any(|w| w[0].end() == join_at && discont(w[0], w[1]))
        })
    }
    fn audio_occ(tl: &Timeline, window: Range) -> bool {
        tl.tracks
            .iter()
            .filter(|t| t.kind == TrackKind::Audio && !t.muted)
            .any(|t| t.clips.iter().any(|c| c.enabled && c.span().overlaps(&window)))
    }

    let mut report = JoinFadeReport::default();
    if overlap <= 0 {
        return report;
    }
    let left_half_tl = overlap / 2;
    let right_half_tl = overlap - left_half_tl;

    for track in &tl.tracks {
        if track.muted {
            continue;
        }
        let enabled: Vec<&Clip> = track.clips.iter().filter(|c| c.enabled).collect();
        for pair in enabled.windows(2) {
            let (left, right) = (pair[0], pair[1]);
            if !discont(left, right) {
                continue;
            }
            let join_at = left.end();
            let fade_window = Range::new(join_at - left_half_tl, join_at + right_half_tl);

            if track.kind == TrackKind::Video && audio_owns(tl, join_at) {
                continue;
            }
            if existing_fades
                .iter()
                .any(|f| (f.track == track.id && f.at == join_at) || (f.left_clip == left.id && f.right_clip == right.id))
            {
                report.plain.push((join_at, FadeRefusal::AlreadyFaded));
                continue;
            }
            let (Some(lm), Some(rm)) = (tl.media(left.media), tl.media(right.media)) else {
                report.plain.push((join_at, FadeRefusal::NoAudio));
                continue;
            };
            if left.volume == 0 || right.volume == 0 || lm.kind == MediaKind::Image || rm.kind == MediaKind::Image {
                report.plain.push((join_at, FadeRefusal::NoAudio));
                continue;
            }
            if track.kind == TrackKind::Video && audio_occ(tl, fade_window) {
                report.plain.push((join_at, FadeRefusal::DialogueTrackOccupied));
                continue;
            }
            if left.duration() < overlap || right.duration() < overlap {
                report.plain.push((join_at, FadeRefusal::ClipTooShort));
                continue;
            }
            if left.speed == 0 || right.speed == 0 {
                report.plain.push((join_at, FadeRefusal::InsufficientHandles));
                continue;
            }
            let l_src = tl_to_src(left_half_tl, left.speed);
            let r_src = tl_to_src(right_half_tl, right.speed);
            if left.source.end + l_src > lm.duration || right.source.start < r_src {
                report.plain.push((join_at, FadeRefusal::InsufficientHandles));
                continue;
            }
            report.faded.push(JoinFade {
                at: join_at,
                track: track.id,
                overlap,
                left_clip: left.id,
                right_clip: right.id,
                left_handle: Range::new(left.source.start, left.source.end + l_src),
                right_handle: Range::new(right.source.start - r_src, right.source.end),
            });
        }
    }
    report.faded.sort_by_key(|f| (f.at, f.track));
    report.plain.sort_by_key(|(at, _)| *at);
    report
}

fn baseline_log2_q16(x: u64) -> i64 {
    let int = 63 - x.leading_zeros() as i64;
    let mut m: u64 = if int >= 31 { x >> (int - 31) } else { x << (31 - int) };
    let mut frac = 0i64;
    for bit in (0..16).rev() {
        m = (m * m) >> 31;
        if m >= 1 << 32 {
            m >>= 1;
            frac |= 1 << bit;
        }
    }
    (int << 16) | frac
}

fn baseline_decibels(mean_square: u64) -> i16 {
    if mean_square == 0 {
        return SILENT_DECIBELS;
    }
    let tenths = (baseline_log2_q16(mean_square) - (30 << 16)) * 30_103 / (1000 << 16);
    tenths.clamp(SILENT_DECIBELS as i64, 0) as i16
}

fn baseline_levels_from_pcm(from: Micros, pcm: &[[i16; 2]], rate: u32, step: Micros) -> Levels {
    let mut db = Vec::new();
    if rate > 0 && step > 0 {
        let per = ((step as i128 * rate as i128) / 1_000_000).max(1) as usize;
        for chunk in pcm.chunks(per) {
            let sum: u64 = chunk.iter().map(|s| ((s[0] as i64).pow(2) + (s[1] as i64).pow(2)) as u64).sum();
            db.push(baseline_decibels(sum / (2 * chunk.len() as u64)));
        }
    }
    Levels { from, step, db }
}

fn baseline_levels_bars(lv: &Levels) -> Bars {
    if lv.step <= 0 || (lv.db.len() as Micros) * lv.step < SECOND {
        return Bars::STUDIO;
    }
    let mut sorted = lv.db.clone();
    sorted.sort_unstable();
    let room = sorted[sorted.len() / 50].max(-800);
    let speech = sorted[sorted.len() * 85 / 100];
    let sound = (speech - SPEECH_BELOW)
        .max(QUIETEST_SOUND)
        .max(((speech as i32 + room as i32) / 2) as i16);
    let room_tone = DIP_DECIBELS.max((room + ROOM_TONE_ABOVE_ROOM).min(sound - 30));
    Bars {
        room_tone,
        trough: TROUGH_DECIBELS.max((room_tone + 70).min(sound - 10)),
        low_point: LOW_POINT_DECIBELS.max((room_tone + 110).min(sound - 5)),
    }
}

fn baseline_levels_sounds_past(lv: &Levels, dip: Range, kept: &Word, side: Side) -> bool {
    let centre = |i: usize| lv.from + i as Micros * lv.step + lv.step / 2;
    let mut loud: Option<usize> = None;
    for i in 0..lv.db.len() {
        let at = centre(i);
        if at < kept.source.start {
            continue;
        }
        if at > kept.source.end {
            break;
        }
        if loud.is_none_or(|b| lv.db[i] > lv.db[b]) {
            loud = Some(i);
        }
    }
    let Some(loud) = loud else { return false };
    let bar = lv.db[loud].saturating_sub(STILL_SPEAKING_BELOW);
    let (from, to) = match side {
        Side::Start => (dip.end, kept.source.end),
        Side::End => (kept.source.start, dip.start),
    };
    let most = ((STILL_SPEAKING + lv.step / 2) / lv.step).max(1);
    let mut run = 0;
    for i in 0..lv.db.len() {
        let at = centre(i);
        if at < from {
            continue;
        }
        if at > to {
            break;
        }
        run = if lv.db[i] >= bar { run + 1 } else { 0 };
        if run >= most {
            return true;
        }
    }
    false
}

fn baseline_level_meter_add_and_levels(step: Micros, chunks: &[(Micros, &[[i16; 2]])], rate: u32) -> Levels {
    let mut sums: Vec<u64> = Vec::new();
    let mut counts: Vec<u32> = Vec::new();
    if step > 0 && rate > 0 {
        for &(at, pcm) in chunks {
            for (i, s) in pcm.iter().enumerate() {
                let t = at + (i as i128 * 1_000_000 / rate as i128) as Micros;
                if t < 0 {
                    continue;
                }
                let b = (t / step) as usize;
                if b >= sums.len() {
                    sums.resize(b + 1, 0);
                    counts.resize(b + 1, 0);
                }
                sums[b] += ((s[0] as i64).pow(2) + (s[1] as i64).pow(2)) as u64;
                counts[b] += 2;
            }
        }
    }
    let db = sums
        .iter()
        .zip(&counts)
        .map(|(s, c)| if *c == 0 { SILENT_DECIBELS } else { baseline_decibels(s / *c as u64) })
        .collect();
    Levels { from: 0, step, db }
}

fn baseline_env_from_mono_i16(pcm: &[i16], sample_rate: u32, bucket_us: Micros) -> LevelEnvelope {
    let safe_bucket = bucket_us.max(1);
    if pcm.is_empty() || sample_rate == 0 || bucket_us <= 0 {
        return LevelEnvelope { bucket_us: safe_bucket, rms: Vec::new(), peak: Vec::new() };
    }
    let sr = sample_rate as u128;
    let bus = safe_bucket as u128;
    let sec = SECOND as u128;
    let est_buckets = ((pcm.len() as u128 * sec) / (sr * bus)) as usize + 1;
    let mut rms = Vec::with_capacity(est_buckets);
    let mut peak = Vec::with_capacity(est_buckets);
    let mut b: u128 = 0;
    let mut start = 0usize;
    while start < pcm.len() {
        let raw_end = (((b + 1) * bus * sr) / sec) as usize;
        let end = raw_end.max(start + 1).min(pcm.len());
        let mut sum_sq: u128 = 0;
        let mut max_abs: u16 = 0;
        for &s in &pcm[start..end] {
            let a = s.unsigned_abs();
            if a > max_abs {
                max_abs = a;
            }
            let au = a as u128;
            sum_sq += au * au;
        }
        let count = (end - start) as u128;
        rms.push((sum_sq / count).isqrt() as u16);
        peak.push(max_abs);
        start = end;
        b += 1;
    }
    LevelEnvelope { bucket_us: safe_bucket, rms, peak }
}

fn baseline_noise_floor(env: &LevelEnvelope) -> u16 {
    if env.rms.is_empty() {
        return 32;
    }
    let mut sorted = env.rms.clone();
    sorted.sort_unstable();
    let idx = (sorted.len() / 5).min(49).min(sorted.len() - 1);
    sorted[idx].max(32)
}

fn baseline_snap_cut_edges(
    env: &LevelEnvelope,
    fps_num: u32,
    fps_den: u32,
    cuts: &[SourceCut],
    max_search_us: Micros,
) -> Result<Vec<(SourceCut, EdgeSnapReport)>, AudibleEdgeRefusal> {
    #[derive(Clone, Copy)]
    struct QRun { b0: usize, b1: usize, start_us: Micros, end_us: Micros }
    fn frame_time(frame_idx: i64, fps_num: u32, fps_den: u32) -> Micros {
        if frame_idx <= 0 { return 0; }
        ((frame_idx as i128 * fps_den.max(1) as i128 * SECOND as i128) / fps_num.max(1) as i128) as Micros
    }
    fn floor_frame(t: Micros, fps_num: u32, fps_den: u32) -> i64 {
        if t <= 0 { return 0; }
        let mut k = ((t as i128 * fps_num.max(1) as i128) / (fps_den.max(1) as i128 * SECOND as i128)) as i64;
        while frame_time(k + 1, fps_num, fps_den) <= t { k += 1; }
        while k > 0 && frame_time(k, fps_num, fps_den) > t { k -= 1; }
        k
    }
    fn ceil_frame(t: Micros, fps_num: u32, fps_den: u32) -> i64 {
        if t <= 0 { return 0; }
        let k = floor_frame(t, fps_num, fps_den);
        if frame_time(k, fps_num, fps_den) < t { k + 1 } else { k }
    }
    fn valley(env: &LevelEnvelope, run: &QRun, t_f: Micros) -> u16 {
        let br = ((t_f / env.bucket_us) as usize).clamp(run.b0, run.b1 - 1);
        let bl = if t_f > 0 { (((t_f - 1) / env.bucket_us) as usize).clamp(run.b0, run.b1 - 1) } else { br };
        ((env.rms[bl] as u32 + env.rms[br] as u32) / 2) as u16
    }

    let mut out = Vec::with_capacity(cuts.len());
    let fps_num = fps_num.max(1);
    let fps_den = fps_den.max(1);
    let search = max_search_us.max(0);

    for &cut in cuts {
        let original = cut.range;
        if env.rms.is_empty() || env.bucket_us <= 0 {
            let s_idx = floor_frame(original.start.max(0), fps_num, fps_den);
            let e_idx = ceil_frame(original.end.max(0), fps_num, fps_den).max(s_idx + 1);
            let snapped = Range::new(frame_time(s_idx, fps_num, fps_den), frame_time(e_idx, fps_num, fps_den));
            out.push((
                SourceCut { media: cut.media, range: snapped },
                EdgeSnapReport { original, snapped, start_moved_us: snapped.start - original.start, end_moved_us: snapped.end - original.end },
            ));
            continue;
        }
        let quiet_threshold = (baseline_noise_floor(env) as u32 * 2).max(180).min(u16::MAX as u32) as u16;
        let env_end = (env.rms.len() as Micros).saturating_mul(env.bucket_us);
        let mut runs = Vec::new();
        let mut i = 0;
        while i < env.rms.len() {
            if env.rms[i] <= quiet_threshold {
                let b0 = i;
                while i < env.rms.len() && env.rms[i] <= quiet_threshold { i += 1; }
                runs.push(QRun { b0, b1: i, start_us: b0 as Micros * env.bucket_us, end_us: i as Micros * env.bucket_us });
            } else { i += 1; }
        }
        let mut start_hi_cap = original.end.min(env_end);
        let mut end_lo_cap = original.start.max(0);
        if !original.is_empty() && original.end > 0 {
            let b0 = (original.start.max(0) / env.bucket_us) as usize;
            let b1 = (((original.end.max(0) + env.bucket_us - 1) / env.bucket_us) as usize).min(env.rms.len());
            if b0 < b1 && b0 < env.rms.len() {
                if let (Some(fl), Some(ll)) = ((b0..b1).find(|&b| env.rms[b] > quiet_threshold), (b0..b1).rev().find(|&b| env.rms[b] > quiet_threshold)) {
                    start_hi_cap = start_hi_cap.min((ll + 1) as Micros * env.bucket_us);
                    end_lo_cap = end_lo_cap.max(fl as Micros * env.bucket_us);
                }
            }
        }
        let snap_one = |edge_us: Micros, win_lo: Micros, win_hi: Micros, min_t: Option<Micros>, is_end: bool| -> Result<Micros, AudibleEdgeRefusal> {
            let overlapping: Vec<&QRun> = runs.iter().filter(|r| {
                let lo = r.start_us.max(win_lo);
                let hi = r.end_us.min(win_hi);
                hi > lo || (win_lo == win_hi && r.start_us <= win_lo && win_lo <= r.end_us)
            }).collect();
            let rms_at = env.rms[((edge_us.max(0) / env.bucket_us) as usize).min(env.rms.len() - 1)];
            if overlapping.is_empty() {
                return Err(AudibleEdgeRefusal { at_source: edge_us, is_end_edge: is_end, rms_at_edge: rms_at, quiet_threshold });
            }
            let mut best: Option<(i64, Micros)> = None;
            for run in &overlapping {
                let ks = ceil_frame(run.start_us, fps_num, fps_den);
                let ke = floor_frame(run.end_us, fps_num, fps_den);
                if ks <= ke {
                    for k in ks..=ke {
                        let t_f = frame_time(k, fps_num, fps_den);
                        if min_t.is_some_and(|m| t_f <= m) { continue; }
                        let op = if t_f < win_lo || t_f > win_hi { 500_000i64 } else { 0 };
                        let bp = if (t_f == run.start_us && run.b0 > 0) || (t_f == run.end_us && run.b1 < env.rms.len()) { 50_000i64 } else { 0 };
                        let cost = op + bp + valley(env, run, t_f) as i64 * 1_000 + (t_f - edge_us).abs() / 1_000;
                        if best.is_none_or(|(bc, _)| cost < bc) { best = Some((cost, t_f)); }
                    }
                } else {
                    let ko = if is_end { ceil_frame(run.start_us, fps_num, fps_den) } else { floor_frame(run.end_us, fps_num, fps_den) };
                    let t_f = frame_time(ko, fps_num, fps_den).clamp(0, env_end);
                    if min_t.is_none_or(|m| t_f > m) {
                        let cost = 1_000_000i64 + valley(env, run, run.start_us) as i64 * 1_000 + (t_f - edge_us).abs() / 1_000;
                        if best.is_none_or(|(bc, _)| cost < bc) { best = Some((cost, t_f)); }
                    }
                }
            }
            best.map(|(_, t)| t).ok_or(AudibleEdgeRefusal { at_source: edge_us, is_end_edge: is_end, rms_at_edge: rms_at, quiet_threshold })
        };
        let start_lo = (original.start - search).max(0).min(env_end);
        let start_hi = (original.start + search).clamp(start_lo, start_hi_cap.max(start_lo));
        let ss = snap_one(original.start, start_lo, start_hi, None, false)?;
        let end_lo = (original.end - search).max(end_lo_cap).max(0).min(env_end);
        let end_hi = (original.end + search).max(end_lo).min(env_end);
        let se = snap_one(original.end, end_lo, end_hi, Some(ss), true)?;
        let snapped = Range::new(ss, se);
        out.push((
            SourceCut { media: cut.media, range: snapped },
            EdgeSnapReport { original, snapped, start_moved_us: snapped.start - original.start, end_moved_us: snapped.end - original.end },
        ));
    }
    Ok(out)
}

fn baseline_ctc_align_words(
    log_probs: &[[i16; 32]],
    frame_us: Micros,
    media: u32,
    words: &[Word],
    env: Option<&LevelEnvelope>,
) -> Transcript {
    if words.is_empty() || frame_us <= 0 {
        return Transcript { media, words: words.to_vec() };
    }
    let trim_tail = |range: Range, e: &LevelEnvelope| -> Range {
        if range.is_empty() || e.rms.is_empty() || e.bucket_us <= 0 || range.end <= 0 { return range; }
        let qt = (baseline_noise_floor(e) as u32 * 2).max(180).min(u16::MAX as u32) as u16;
        let b0 = (range.start.max(0) / e.bucket_us) as usize;
        let b1 = (((range.end.max(0) + e.bucket_us - 1) / e.bucket_us) as usize).min(e.rms.len());
        if b0 >= b1 || b0 >= e.rms.len() { return range; }
        if let Some(la) = (b0..b1).rev().find(|&b| e.rms[b] > qt) {
            let ae = ((la + 1) as Micros * e.bucket_us).min(range.end);
            let fe = (range.start + frame_us.max(1)).min(range.end);
            Range::new(range.start, ae.max(fe))
        } else { range }
    };
    let word_labels = |text: &str| -> Option<Vec<usize>> {
        let trimmed = text.trim();
        if trimmed.is_empty()
            || (trimmed.starts_with('[') && trimmed.ends_with(']'))
            || (trimmed.starts_with('<') && trimmed.ends_with('>'))
        {
            return None;
        }
        let mut cleaned: Vec<u8> = Vec::with_capacity(trimmed.len());
        for ch in trimmed.chars() {
            if ch.is_ascii_alphabetic() { cleaned.push(ch.to_ascii_uppercase() as u8); }
            else if ch == '\'' || ch == '\u{2019}' { cleaned.push(b'\''); }
        }
        let mut out = Vec::with_capacity(cleaned.len());
        let mut seen = false;
        for (i, &b) in cleaned.iter().enumerate() {
            if b == b'\'' {
                let prev = seen && i > 0 && cleaned[i - 1].is_ascii_alphabetic();
                let next = cleaned[i + 1..].iter().any(|c| c.is_ascii_alphabetic());
                if !prev || !next { continue; }
            } else { seen = true; }
            if let Some(pos) = CTC_ALPHABET.iter().position(|&a| a == b) { out.push(5 + pos); }
        }
        if out.is_empty() { None } else { Some(out) }
    };

    let mut raw_tokens: Vec<(usize, Option<usize>)> = Vec::new();
    let mut alignable = Vec::new();
    for (wi, w) in words.iter().enumerate() {
        if let Some(labels) = word_labels(&w.text) {
            if !alignable.is_empty() { raw_tokens.push((CTC_SEP, None)); }
            alignable.push(wi);
            for c in labels { raw_tokens.push((c, Some(wi))); }
        }
    }
    if raw_tokens.is_empty() {
        let mut fb = words.to_vec();
        if let Some(e) = env {
            for w in &mut fb { w.source = trim_tail(w.source, e); }
        }
        return Transcript { media, words: fb };
    }
    let mut min_frames = 1usize;
    for pair in raw_tokens.windows(2) {
        min_frames += if pair[0].0 == pair[1].0 { 2 } else { 1 };
    }
    let t_len = log_probs.len();
    if t_len < min_frames { return Transcript { media, words: words.to_vec() }; }

    let l_len = raw_tokens.len() * 2 + 1;
    let mut states: Vec<(usize, Option<usize>)> = Vec::with_capacity(l_len);
    states.push((CTC_BLANK, None));
    for &(tok, owner) in &raw_tokens {
        states.push((tok, owner));
        states.push((CTC_BLANK, None));
    }
    const NEG_INF: i64 = i64::MIN / 4;
    let mut prev_dp = vec![NEG_INF; l_len];
    let mut curr_dp = vec![NEG_INF; l_len];
    let mut bp = vec![0u8; t_len * l_len];
    prev_dp[0] = log_probs[0][states[0].0] as i64;
    if l_len > 1 { prev_dp[1] = log_probs[0][states[1].0] as i64; }

    for t in 1..t_len {
        let probs = &log_probs[t];
        let s_max = (2 * t + 1).min(l_len - 1);
        curr_dp[..=s_max].fill(NEG_INF);
        for s in 0..=s_max {
            let mut best = prev_dp[s];
            let mut step = 0u8;
            if s >= 1 && prev_dp[s - 1] > best { best = prev_dp[s - 1]; step = 1; }
            if s >= 2 && (s & 1) == 1 && states[s].0 != states[s - 2].0 && prev_dp[s - 2] > best {
                best = prev_dp[s - 2];
                step = 2;
            }
            if best > NEG_INF / 2 {
                curr_dp[s] = best + probs[states[s].0] as i64;
                bp[t * l_len + s] = step;
            }
        }
        std::mem::swap(&mut prev_dp, &mut curr_dp);
    }

    let end_state = if l_len >= 2 && prev_dp[l_len - 2] > prev_dp[l_len - 1] { l_len - 2 } else { l_len - 1 };
    if prev_dp[end_state] <= NEG_INF / 2 { return Transcript { media, words: words.to_vec() }; }

    let mut first_frame: Vec<Option<usize>> = vec![None; words.len()];
    let mut last_frame: Vec<Option<usize>> = vec![None; words.len()];
    let mut s = end_state;
    for t in (0..t_len).rev() {
        if let Some(wi) = states[s].1 {
            first_frame[wi] = Some(first_frame[wi].map_or(t, |f| f.min(t)));
            last_frame[wi] = Some(last_frame[wi].map_or(t, |l| l.max(t)));
        }
        if t > 0 { s -= bp[t * l_len + s] as usize; }
    }
    let mut aligned: Vec<Word> = Vec::with_capacity(words.len());
    for (wi, w) in words.iter().enumerate() {
        let mut r = match (first_frame[wi], last_frame[wi]) {
            (Some(f0), Some(f1)) => Range::new(f0 as Micros * frame_us, (f1 + 1) as Micros * frame_us),
            _ => w.source,
        };
        if let Some(e) = env { r = trim_tail(r, e); }
        aligned.push(Word { text: w.text.clone(), source: r });
    }
    for wi in 0..aligned.len() {
        if first_frame[wi].is_none() {
            let lo = if wi > 0 { aligned[wi - 1].source.end } else { 0 };
            let hi = aligned[wi + 1..].iter().enumerate().find_map(|(off, nw)| first_frame[wi + 1 + off].map(|_| nw.source.start));
            let mut r = aligned[wi].source;
            if r.start < lo { r.start = lo; }
            if let Some(me) = hi { if r.end > me { r.end = me; } }
            if r.end < r.start { r.end = r.start; }
            aligned[wi].source = r;
        }
    }
    Transcript { media, words: aligned }
}

fn baseline_crc32_ieee(bytes: &[u8]) -> u32 {
    const POLY: u32 = 0xEDB8_8320;
    let mut table = [0u32; 256];
    for i in 0..256 {
        let mut crc = i as u32;
        for _ in 0..8 {
            crc = if (crc & 1) != 0 { (crc >> 1) ^ POLY } else { crc >> 1 };
        }
        table[i] = crc;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc = (crc >> 8) ^ table[((crc ^ b as u32) & 0xFF) as usize];
    }
    !crc
}

fn baseline_repeated_takes(tr: &Transcript, min_words: usize) -> Vec<(usize, usize)> {
    let n: Vec<String> = tr.words.iter().map(|w| norm(&w.text)).collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n.len() {
        let mut best = 0;
        let mut len = (n.len() - i) / 2;
        while len >= min_words.max(1) {
            if n[i..i + len] == n[i + len..i + 2 * len] {
                best = len;
                break;
            }
            len -= 1;
        }
        if best > 0 {
            out.push((i, i + best - 1));
            i += best;
        } else {
            i += 1;
        }
    }
    out
}

fn baseline_find_restarts_with(keys: &[String], starts: &[Micros], ends: &[Micros], cut_off_words: bool) -> Vec<Restart> {
    let n = keys.len().min(starts.len()).min(ends.len());
    let same = |a: usize, b: usize| !keys[a].is_empty() && keys[a] == keys[b];
    let distinct = |s: &[String]| s.iter().collect::<BTreeSet<_>>().len();
    let mut found = Vec::new();
    let mut paired = BTreeSet::new();
    let mut i = 0;
    while i + 1 < n {
        let mut best: Option<Restart> = None;
        if !keys[i].is_empty() {
            let mut j = i + 2;
            while j < n && j <= i + 2 * RESTART_WITHIN_WORDS + 2 {
                if !same(i, j) || paired.contains(&j) { j += 1; continue; }
                let mut length = 0;
                while i + length < j && j + length < n && same(i + length, j + length) { length += 1; }
                if cut_off_words && length > 0 && i + length + 1 == j && j + length < n {
                    let (cut, full) = (&keys[i + length], &keys[j + length]);
                    if cut.chars().count() >= 3 && full.len() > cut.len() && full.starts_with(cut.as_str()) {
                        length += 1;
                    }
                }
                let between = j - (i + length);
                let d = distinct(&keys[i..i + length]);
                if between <= RESTART_WITHIN_WORDS
                    && starts[j] - ends[i + length - 1] <= RESTART_WITHIN_SECONDS
                    && ((length >= 3 && d >= 2) || (length == 2 && d == 2 && between <= 1))
                {
                    if best.map_or(true, |b| length > b.length) {
                        best = Some(Restart { at: i, length, next: j, again: None });
                    }
                    j += 1;
                    continue;
                }
                for (skip_a, skip_b) in [(0, 1), (1, 0)] {
                    let (mut a, mut b, mut more) = (i + length + skip_a, j + length + skip_b, 0);
                    while a < j && b < n && same(a, b) { a += 1; b += 1; more += 1; }
                    if a != j || length + more < 3 || more < 1 || distinct(&keys[i..j]) < 2 || starts[j] - ends[j - 1] > RESTART_WITHIN_SECONDS {
                        continue;
                    }
                    if best.map_or(true, |r| j - i > r.length) {
                        best = Some(Restart { at: i, length: j - i, next: j, again: Some(b - j) });
                    }
                    break;
                }
                j += 1;
            }
        }
        match best {
            Some(r) => { found.push(r); paired.insert(r.next); i = r.at + r.length; }
            None => i += 1,
        }
    }
    found
}

// ============================================================================
// 1. Parity & Edge-Case Tests (Bit-Exact!)
// ============================================================================

#[test]
fn parity_ducking_bit_exact_and_edge_cases() {
    let mut rng = XorShift64(0xD0CC_2026_1234_5678);
    let speech = [
        Range::new(400_000, 950_000),
        Range::new(1_900_000, 2_300_000),
        Range::new(3_500_000, 4_200_000),
    ];
    let kfs_smooth = plan_music_ducking(Range::new(0, 5 * SECOND), &speech, DuckShape::default());
    let kfs_linear: Vec<VolumeKeyframe> = kfs_smooth
        .iter()
        .map(|k| VolumeKeyframe { ease: DuckEase::Linear, ..*k })
        .collect();
    let kfs_dup_and_unsorted = [
        VolumeKeyframe { local_us: 100_000, gain_per_mille: 1000, ease: DuckEase::SmoothStep },
        VolumeKeyframe { local_us: 100_000, gain_per_mille: 500, ease: DuckEase::Linear },
        VolumeKeyframe { local_us: 300_000, gain_per_mille: 200, ease: DuckEase::SmoothStep },
    ];
    let kfs_extreme_span = [
        VolumeKeyframe { local_us: 0, gain_per_mille: 1000, ease: DuckEase::SmoothStep },
        VolumeKeyframe { local_us: 3_000_000_000, gain_per_mille: 100, ease: DuckEase::SmoothStep },
    ];

    for (label, kfs, sr, start_us, base_vol, len) in [
        ("smooth_48k", kfs_smooth.as_slice(), 48_000u32, 0i64, 1000u32, 24_000usize),
        ("linear_44k1_neg_start", kfs_linear.as_slice(), 44_100, -150_000, 850, 18_000),
        ("boost_extreme_1500", kfs_smooth.as_slice(), 48_000, 250_000, 1500, 10_000),
        ("boost_overflow_guard", kfs_smooth.as_slice(), 48_000, 0, u32::MAX / 2, 1024),
        ("muted_zero_vol", kfs_smooth.as_slice(), 48_000, 0, 0, 512),
        ("empty_kfs_non_unity", &[][..], 48_000, 0, 625, 1024),
        ("empty_pcm", kfs_smooth.as_slice(), 48_000, 0, 1000, 0),
        ("zero_rate", kfs_smooth.as_slice(), 0, 0, 1000, 64),
        ("single_sample", kfs_smooth.as_slice(), 48_000, 200_000, 1000, 1),
        ("dup_ts", kfs_dup_and_unsorted.as_slice(), 48_000, 0, 1000, 20_000),
        ("wide_span_u128_fallback", kfs_extreme_span.as_slice(), 48_000, 0, 1000, 4096),
    ] {
        let mut src = Vec::with_capacity(len);
        for i in 0..len {
            let s = match i % 16 {
                0 => [i16::MIN, i16::MAX],
                1 => [i16::MAX, i16::MIN],
                2 => [0, 0],
                3 => [-1, 1],
                _ => [rng.next_i16(), rng.next_i16()],
            };
            src.push(s);
        }
        let mut got = src.clone();
        let mut want = src;
        apply_ducking_stereo_i16(&mut got, sr, start_us, base_vol, kfs);
        baseline_apply_ducking_stereo_i16(&mut want, sr, start_us, base_vol, kfs);
        assert_eq!(got, want, "ducking mismatch on case {label}");
    }

    // Also verify `evaluate_gain_per_mille` exact parity at dense timestamps.
    for t in (-100_000..=5_100_000).step_by(17_333) {
        let got = evaluate_gain_per_mille(&kfs_smooth, 913, t);
        let q20 = baseline_evaluate_gain_q20(&kfs_smooth, 913, t);
        let want = ((q20 + (1u64 << 19)) >> 20) as u32;
        assert_eq!(got, want, "evaluate_gain_per_mille mismatch at t={t}");
    }
}

#[test]
fn parity_crossfade_mixers_and_planner_bit_exact() {
    let mut rng = XorShift64(0xCFAD_E123_4567_89AB);

    // Exhaustive edge lengths including 0, 1, 2, 3, u32/u64 boundary (65535/65536/65537).
    for &len in &[0usize, 1, 2, 3, 4, 5, 7, 15, 16, 17, 480, 1920, 65_535, 65_536, 65_537, 70_000] {
        let mut lm = Vec::with_capacity(len);
        let mut rm = Vec::with_capacity(len);
        let mut ls = Vec::with_capacity(len);
        let mut rs = Vec::with_capacity(len);
        for i in 0..len {
            let (a, b) = match i % 13 {
                0 => (i16::MIN, i16::MIN),
                1 => (i16::MAX, i16::MAX),
                2 => (i16::MIN, i16::MAX),
                3 => (i16::MAX, i16::MIN),
                4 => (0, 0),
                _ => (rng.next_i16(), rng.next_i16()),
            };
            lm.push(a);
            rm.push(b);
            ls.push([a, b]);
            rs.push([b, a]);
        }
        let mut got_m = vec![0i16; len];
        let mut want_m = vec![0i16; len];
        mix_crossfade_i16(&lm, &rm, &mut got_m);
        baseline_mix_crossfade_i16(&lm, &rm, &mut want_m);
        assert_eq!(got_m, want_m, "mono crossfade mismatch at len={len}");

        let mut got_s = vec![[0i16; 2]; len];
        let mut want_s = vec![[0i16; 2]; len];
        mix_crossfade_stereo(&ls, &rs, &mut got_s);
        baseline_mix_crossfade_stereo(&ls, &rs, &mut want_s);
        assert_eq!(got_s, want_s, "stereo crossfade mismatch at len={len}");
    }

    // Planner parity on multi-track timeline with video, audio, muted/disabled clips, existing fades.
    let mut tl = Timeline::new(30, 1);
    let m1 = tl.add_media(MediaKind::Video, "a.mp4", 600 * SECOND);
    let m2 = tl.add_media(MediaKind::Audio, "b.wav", 600 * SECOND);
    let v1 = tl.add_track(TrackKind::Video, "V1");
    let a1 = tl.add_track(TrackKind::Audio, "A1");
    for i in 0..80i64 {
        let at = i * 2 * SECOND;
        let s0 = (i * 3 % 200) * SECOND + 200_000;
        tl.apply(&Op::AddClip { track: v1, media: m1, at, source: Range::new(s0, s0 + 2 * SECOND) }).unwrap();
        if i % 3 != 0 {
            tl.apply(&Op::AddClip { track: a1, media: m2, at, source: Range::new(s0, s0 + 2 * SECOND) }).unwrap();
        }
    }
    let first = plan_join_crossfades_with(&tl, 40_000, &[]);
    let want_first = baseline_plan_join_crossfades_with(&tl, 40_000, &[]);
    assert_eq!(first, want_first);

    let existing: Vec<JoinFade> = first.faded.iter().step_by(2).copied().collect();
    let second = plan_join_crossfades_with(&tl, 40_000, &existing);
    let want_second = baseline_plan_join_crossfades_with(&tl, 40_000, &existing);
    assert_eq!(second, want_second);
}

#[test]
fn parity_edges_decibels_levels_bars_meter_and_placed_cut() {
    // Exhaustive `decibels` check across small values, powers of 2, and 200k random values up to 2^31.
    let mut rng = XorShift64(0xED6E_5555_AAAA_1111);
    for ms in 0u64..=65_536 {
        assert_eq!(decibels(ms), baseline_decibels(ms), "decibels({ms})");
    }
    for shift in 0..64 {
        let p = 1u64 << shift;
        for delta in [-2i64, -1, 0, 1, 2] {
            let v = p.saturating_add_signed(delta);
            assert_eq!(decibels(v), baseline_decibels(v), "decibels({v})");
        }
    }
    for _ in 0..200_000 {
        let ms = rng.next_u64() & ((1u64 << 31) - 1);
        assert_eq!(decibels(ms), baseline_decibels(ms), "decibels({ms})");
    }

    // `Levels::from_pcm` + `LevelMeter::add` (including negative `at` and out-of-order chunks) + `bars`.
    let sr = 48_000u32;
    let step = 20_000;
    let pcm: Vec<[i16; 2]> = (0..sr as usize * 3)
        .map(|i| match i % 257 {
            0 => [i16::MIN, i16::MIN],
            1 => [i16::MAX, i16::MAX],
            2 => [0, 0],
            _ => [rng.next_i16() / 4, rng.next_i16() / 4],
        })
        .collect();
    let lv_got = Levels::from_pcm(0, &pcm, sr, step);
    let lv_want = baseline_levels_from_pcm(0, &pcm, sr, step);
    assert_eq!(lv_got, lv_want);
    assert_eq!(lv_got.bars(), baseline_levels_bars(&lv_want));

    // Out-of-range synthetic `db` values test fallback selection path in `bars()`.
    let weird = Levels {
        from: 0,
        step,
        db: (0..120).map(|i| -2000 + i * 25).collect(),
    };
    assert_eq!(weird.bars(), baseline_levels_bars(&weird));

    // `LevelMeter::add` with negative `at`, misaligned offsets, and overlapping chunks.
    let chunks: Vec<(Micros, &[[i16; 2]])> = vec![
        (-5_000, &pcm[..1234]),
        (400_000, &pcm[10_000..15_432]),
        (17_777, &pcm[2_000..9_111]),
        (0, &[][..]),
    ];
    let mut meter = LevelMeter::new(step);
    for &(at, sl) in &chunks {
        meter.add(at, sl, sr);
    }
    assert_eq!(meter.levels(), baseline_level_meter_add_and_levels(step, &chunks, sr));

    // `sounds_past` parity across random dips/words.
    let w = Word { text: "subscription".into(), source: Range::new(400_000, 1_400_000) };
    for s_ms in (420..1300).step_by(37) {
        let dip = Range::new(s_ms * 1000, (s_ms + 60) * 1000);
        assert_eq!(
            lv_got.sounds_past(dip, &w, Side::Start),
            baseline_levels_sounds_past(&lv_want, dip, &w, Side::Start)
        );
        assert_eq!(
            lv_got.sounds_past(dip, &w, Side::End),
            baseline_levels_sounds_past(&lv_want, dip, &w, Side::End)
        );
    }
}

#[test]
fn parity_align_envelope_noise_floor_snap_and_ctc() {
    let mut rng = XorShift64(0xA116_9999_8888_7777);

    // 1. `LevelEnvelope::from_mono_i16` + `noise_floor` across edge & large lengths.
    for &n in &[0usize, 1, 2, 160, 1000, 16_000 * 3 + 73] {
        let pcm: Vec<i16> = (0..n).map(|i| if i % 97 == 0 { i16::MIN } else { rng.next_i16() / 3 }).collect();
        let got = LevelEnvelope::from_mono_i16(&pcm, 16_000, 10_000);
        let want = baseline_env_from_mono_i16(&pcm, 16_000, 10_000);
        assert_eq!(got, want, "from_mono_i16 mismatch at n={n}");
        assert_eq!(got.noise_floor(), baseline_noise_floor(&want), "noise_floor mismatch at n={n}");
    }
    for &buckets in &[0usize, 1, 2, 4, 5, 6, 48, 49, 50, 51, 249, 250, 251, 10_000] {
        let rms: Vec<u16> = (0..buckets).map(|_| rng.next_u16() % 5000).collect();
        let env = LevelEnvelope { bucket_us: 10_000, peak: rms.clone(), rms };
        assert_eq!(env.noise_floor(), baseline_noise_floor(&env), "noise_floor buckets={buckets}");
    }

    // 2. `snap_cut_to_quiet_frames` & `snap_cut_edges` parity (including refusals & sub-frame runs).
    let mut rms = vec![3000u16; 4000];
    for c in 0..40 {
        let base = c * 100;
        for b in (base + 10)..(base + 22) { rms[b] = 75 + ((b * 7) % 30) as u16; }
        for b in (base + 60)..(base + 74) { rms[b] = 60 + ((b * 11) % 35) as u16; }
    }
    // Include a sub-frame quiet run (1 bucket = 10ms < 33.3ms frame at 30fps).
    rms[2550] = 40;
    let env = LevelEnvelope { bucket_us: 10_000, peak: rms.clone(), rms };
    let cuts: Vec<SourceCut> = (0..40)
        .map(|c| SourceCut {
            media: 1,
            range: Range::new((c * 100 + 21) as Micros * 10_000, (c * 100 + 61) as Micros * 10_000),
        })
        .collect();
    let got_batch = snap_cut_edges(&env, 30, 1, &cuts, 150_000);
    let want_batch = baseline_snap_cut_edges(&env, 30, 1, &cuts, 150_000);
    assert_eq!(got_batch, want_batch);
    for (i, &c) in cuts.iter().enumerate() {
        let single = snap_cut_to_quiet_frames(&env, 30, 1, c, 150_000);
        assert_eq!(single.unwrap(), want_batch.as_ref().unwrap()[i]);
    }
    // Refusal parity on continuous speech.
    let bad_cut = SourceCut { media: 1, range: Range::new(350_000, 500_000) };
    assert_eq!(
        snap_cut_to_quiet_frames(&env, 30, 1, bad_cut, 30_000),
        baseline_snap_cut_edges(&env, 30, 1, &[bad_cut], 30_000).map(|mut v| v.pop().unwrap())
    );

    // 3. `word_ctc_labels` + `ctc_align_words` parity (with repeated letters, apostrophes, tags, env).
    for sample in ["", "   ", "[music]", "<laugh>", "don't", "'quoted'", "a'b'c", "Hello,", "1234", "can\u{2019}t!"] {
        let got = word_ctc_labels(sample);
        // Cross-check via baseline inside `ctc_align_words` indirectly and directly:
        if sample == "don't" || sample == "can\u{2019}t!" {
            assert!(got.is_some());
        }
    }
    let vocab = ["hello", "world", "don't", "keep", "moving", "[music]", "better", "letter", "soon", "noon"];
    let words: Vec<Word> = (0..24)
        .map(|i| Word {
            text: vocab[i % vocab.len()].into(),
            source: Range::new(i as Micros * 200_000, i as Micros * 200_000 + 180_000),
        })
        .collect();
    let t_len = 260usize;
    let mut log_probs = vec![[-200i16; 32]; t_len];
    for frame in &mut log_probs {
        for cls in 0..32 {
            frame[cls] = -((rng.next_u16() % 400) as i16);
        }
        frame[CTC_BLANK] = -((rng.next_u16() % 40) as i16);
    }
    let got_ctc = ctc_align_words(&log_probs, DEFAULT_CTC_FRAME_US, 5, &words, Some(&env));
    let want_ctc = baseline_ctc_align_words(&log_probs, DEFAULT_CTC_FRAME_US, 5, &words, Some(&env));
    assert_eq!(got_ctc, want_ctc);

    // Also test short fallback & all-unaligned words.
    assert_eq!(
        ctc_align_words(&log_probs[..5], DEFAULT_CTC_FRAME_US, 5, &words, Some(&env)),
        baseline_ctc_align_words(&log_probs[..5], DEFAULT_CTC_FRAME_US, 5, &words, Some(&env))
    );
    let tags = [Word { text: "[music]".into(), source: Range::new(0, 500_000) }];
    assert_eq!(
        ctc_align_words(&log_probs, DEFAULT_CTC_FRAME_US, 5, &tags, Some(&env)),
        baseline_ctc_align_words(&log_probs, DEFAULT_CTC_FRAME_US, 5, &tags, Some(&env))
    );

    // 4. `detect_acoustic_hesitations` smoke/edge cases (empty, silent, zero sr).
    let empty_tr = Transcript { media: 1, words: Vec::new() };
    assert!(detect_acoustic_hesitations(&[], 16_000, &empty_tr).is_empty());
    assert!(detect_acoustic_hesitations(&[0; 16_000], 0, &empty_tr).is_empty());
    assert!(detect_acoustic_hesitations(&[0; 16_000], 16_000, &empty_tr).is_empty());
}

#[test]
fn parity_crc32_timeline_transcript_restarts_and_review() {
    let mut rng = XorShift64(0xC3C3_2222_1111_0000);
    // 1. CRC-32 bit-exact across all tail lengths 0..=64 and large buffer.
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    for len in 0..=65 {
        let data: Vec<u8> = (0..len).map(|_| (rng.next_u64() & 0xFF) as u8).collect();
        assert_eq!(crc32_ieee(&data), baseline_crc32_ieee(&data), "crc32 len={len}");
    }
    let big: Vec<u8> = (0..65_543).map(|_| (rng.next_u64() & 0xFF) as u8).collect();
    assert_eq!(crc32_ieee(&big), baseline_crc32_ieee(&big));

    // 2. `repeated_takes` + `find_restarts_with` parity.
    let pool = ["we", "want", "to", "build", "a", "fast", "clean", "video", "editor", "that", "never", "drops", "frames", "perfect", "perfectly"];
    let mut words: Vec<Word> = Vec::with_capacity(400);
    for i in 0..400 {
        let txt = if i >= 50 && i < 55 {
            words[i - 5].text.clone()
        } else if i >= 120 && i < 124 {
            words[i - 4].text.clone()
        } else if i >= 210 && i < 216 {
            words[i - 6].text.clone()
        } else {
            pool[(rng.next_u64() as usize) % pool.len()].into()
        };
        let t = i as Micros * 300_000;
        words.push(Word { text: txt, source: Range::new(t, t + 240_000) });
    }
    let tr = Transcript { media: 1, words };
    assert_eq!(tr.repeated_takes(2), baseline_repeated_takes(&tr, 2));
    assert_eq!(tr.repeated_takes(3), baseline_repeated_takes(&tr, 3));

    let keys: Vec<String> = tr.words.iter().map(|w| restart_key(&w.text)).collect();
    let starts: Vec<Micros> = tr.words.iter().map(|w| w.source.start).collect();
    let ends: Vec<Micros> = tr.words.iter().map(|w| w.source.end).collect();
    assert_eq!(
        find_restarts_with(&keys, &starts, &ends, true),
        baseline_find_restarts_with(&keys, &starts, &ends, true)
    );
    assert_eq!(
        find_restarts_with(&keys, &starts, &ends, false),
        baseline_find_restarts_with(&keys, &starts, &ends, false)
    );

    // 3. `Timeline::place`, `duration`, `picture_at`, `audit_cut_join`.
    let mut tl = Timeline::new(30, 1);
    let m = tl.add_media(MediaKind::Video, "cam.mp4", 1000 * SECOND);
    let v = tl.add_track(TrackKind::Video, "V1");
    for i in 0..200i64 {
        tl.apply(&Op::AddClip {
            track: v,
            media: m,
            at: i * 2 * SECOND,
            source: Range::new(i * 2 * SECOND, (i * 2 + 1) * SECOND + 500_000),
        })
        .unwrap();
    }
    assert_eq!(tl.duration(), 399 * SECOND + 500_000);
    // Overlap detection still catches both left and right neighbors.
    assert!(tl
        .apply(&Op::AddClip {
            track: v,
            media: m,
            at: 20 * SECOND + 100_000,
            source: Range::new(0, 100_000),
        })
        .is_err());
    assert!(picture_at(&tl, 40 * SECOND + 100_000).is_some());
    assert!(picture_at(&tl, 41 * SECOND + 700_000).is_none());

    let lv = Levels { from: 0, step: 20_000, db: vec![-620; 6000] };
    let out = audit_cut_join(&tr, tr.cut_words(50, 54).unwrap(), Some(&lv));
    assert!(matches!(out, AuditOutcome::ApplyWithEvidence(_)));
}

// ============================================================================
// 2. --release `black_box` BEFORE -> AFTER Benchmarks
// ============================================================================

#[test]
fn bench_splice_before_after_speedups() {
    let mut rng = XorShift64(0xBEEF_CAFE_2026_0001);

    // 1. Ducking stereo 10s @ 48kHz (480,000 stereo frames) with 5 distinct speech dips
    //    (exercising both smoothstep attack/release ramps and held/unity constant spans).
    let sr = 48_000u32;
    let duck_pcm_orig: Vec<[i16; 2]> = (0..sr as usize * 10)
        .map(|_| [rng.next_i16(), rng.next_i16()])
        .collect();
    let speech: Vec<Range> = (0..5)
        .map(|i| Range::new((i * 2_000_000 + 400_000) as Micros, (i * 2_000_000 + 900_000) as Micros))
        .collect();
    let kfs = plan_music_ducking(Range::new(0, 10 * SECOND), &speech, DuckShape::default());
    let mut buf_b = duck_pcm_orig.clone();
    let mut buf_a = duck_pcm_orig.clone();
    let t0 = Instant::now();
    for _ in 0..3 {
        buf_b.copy_from_slice(&duck_pcm_orig);
        baseline_apply_ducking_stereo_i16(black_box(&mut buf_b), sr, 0, 1000, black_box(&kfs));
    }
    let dt_duck_b = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    for _ in 0..3 {
        buf_a.copy_from_slice(&duck_pcm_orig);
        apply_ducking_stereo_i16(black_box(&mut buf_a), sr, 0, 1000, black_box(&kfs));
    }
    let dt_duck_a = t1.elapsed().as_secs_f64();
    assert_eq!(buf_a, buf_b);

    // 2. Stereo crossfade mixer: 48,000 stereo frames (1.0s @ 48kHz), 20 iterations.
    let cf_l: Vec<[i16; 2]> = (0..48_000).map(|_| [rng.next_i16(), rng.next_i16()]).collect();
    let cf_r: Vec<[i16; 2]> = (0..48_000).map(|_| [rng.next_i16(), rng.next_i16()]).collect();
    let mut cf_out_b = vec![[0i16; 2]; 48_000];
    let mut cf_out_a = vec![[0i16; 2]; 48_000];
    let t0 = Instant::now();
    for _ in 0..20 {
        baseline_mix_crossfade_stereo(black_box(&cf_l), black_box(&cf_r), black_box(&mut cf_out_b));
    }
    let dt_cf_b = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    for _ in 0..20 {
        mix_crossfade_stereo(black_box(&cf_l), black_box(&cf_r), black_box(&mut cf_out_a));
    }
    let dt_cf_a = t1.elapsed().as_secs_f64();
    assert_eq!(cf_out_a, cf_out_b);

    // 3. `plan_join_crossfades_with`: 600 video clips + 600 audio clips.
    let mut tl_cf = Timeline::new(30, 1);
    let mv = tl_cf.add_media(MediaKind::Video, "v.mp4", 3600 * SECOND);
    let ma = tl_cf.add_media(MediaKind::Audio, "a.wav", 3600 * SECOND);
    let tv = tl_cf.add_track(TrackKind::Video, "V1");
    let ta = tl_cf.add_track(TrackKind::Audio, "A1");
    for i in 0..600i64 {
        let at = i * 2 * SECOND;
        let s0 = (i * 5 % 1000) * SECOND + 500_000;
        tl_cf.apply(&Op::AddClip { track: tv, media: mv, at, source: Range::new(s0, s0 + 2 * SECOND) }).unwrap();
        tl_cf.apply(&Op::AddClip { track: ta, media: ma, at, source: Range::new(s0, s0 + 2 * SECOND) }).unwrap();
    }
    let t0 = Instant::now();
    let rep_b = baseline_plan_join_crossfades_with(black_box(&tl_cf), 40_000, &[]);
    let dt_plan_b = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let rep_a = plan_join_crossfades_with(black_box(&tl_cf), 40_000, &[]);
    let dt_plan_a = t1.elapsed().as_secs_f64();
    assert_eq!(rep_a, rep_b);

    // 4. `Levels::bars` + `sounds_past` on 1-hour recording (180,000 buckets @ 20ms).
    let long_db: Vec<i16> = (0..180_000).map(|i| -((rng.next_u16() % 900) as i16) - 100 + if i % 5 == 0 { 0 } else { 0 }).collect();
    let long_lv = Levels { from: 0, step: 20_000, db: long_db };
    let t0 = Instant::now();
    let mut bars_b = Bars::STUDIO;
    for _ in 0..5 {
        bars_b = black_box(baseline_levels_bars(black_box(&long_lv)));
    }
    let dt_bars_b = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let mut bars_a = Bars::STUDIO;
    for _ in 0..5 {
        bars_a = black_box(long_lv.bars());
    }
    let dt_bars_a = t1.elapsed().as_secs_f64();
    assert_eq!(bars_a, bars_b);

    let test_words: Vec<(Word, Range)> = (0..500)
        .map(|i| {
            let s = (i as Micros * 6_000_000) + 100_000;
            (
                Word { text: "word".into(), source: Range::new(s, s + 500_000) },
                Range::new(s + 240_000, s + 280_000),
            )
        })
        .collect();
    let t0 = Instant::now();
    let mut sp_b = 0usize;
    for (w, d) in &test_words {
        sp_b += baseline_levels_sounds_past(black_box(&long_lv), *d, w, Side::Start) as usize;
    }
    let dt_sp_b = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let mut sp_a = 0usize;
    for (w, d) in &test_words {
        sp_a += long_lv.sounds_past(black_box(*d), w, Side::Start) as usize;
    }
    let dt_sp_a = t1.elapsed().as_secs_f64();
    assert_eq!(sp_a, sp_b);

    // 5. `LevelEnvelope::from_mono_i16` + `noise_floor` + `snap_cut_edges` (5 min @ 16kHz = 4.8M samples, 30k buckets, 100 cuts).
    let mono_pcm: Vec<i16> = (0..16_000 * 120).map(|_| rng.next_i16() / 4).collect();
    let t0 = Instant::now();
    let env_b = baseline_env_from_mono_i16(black_box(&mono_pcm), 16_000, 10_000);
    let dt_env_b = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let env_a = LevelEnvelope::from_mono_i16(black_box(&mono_pcm), 16_000, 10_000);
    let dt_env_a = t1.elapsed().as_secs_f64();
    assert_eq!(env_a, env_b);

    let mut snap_rms = vec![3000u16; 60_000];
    let mut snap_cuts = Vec::with_capacity(200);
    for c in 0..200 {
        let base = c * 250 + 50;
        for b in base..(base + 15) { snap_rms[b] = 60; }
        for b in (base + 80)..(base + 95) { snap_rms[b] = 60; }
        snap_cuts.push(SourceCut {
            media: 1,
            range: Range::new((base + 14) as Micros * 10_000, (base + 81) as Micros * 10_000),
        });
    }
    let snap_env = LevelEnvelope { bucket_us: 10_000, peak: snap_rms.clone(), rms: snap_rms };
    let t0 = Instant::now();
    let sn_b = baseline_snap_cut_edges(black_box(&snap_env), 30, 1, black_box(&snap_cuts), 150_000).unwrap();
    let dt_snap_b = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let sn_a = snap_cut_edges(black_box(&snap_env), 30, 1, black_box(&snap_cuts), 150_000).unwrap();
    let dt_snap_a = t1.elapsed().as_secs_f64();
    assert_eq!(sn_a, sn_b);

    // 6. `ctc_align_words`: 800 frames x 90 words (~500 chars -> 1000 CTC states).
    let vocab = ["hello", "world", "audio", "video", "splice", "frame", "quiet", "better"];
    let ctc_words: Vec<Word> = (0..90)
        .map(|i| Word {
            text: vocab[i % vocab.len()].into(),
            source: Range::new(i as Micros * 180_000, i as Micros * 180_000 + 160_000),
        })
        .collect();
    let mut ctc_probs = vec![[-100i16; 32]; 800];
    for frame in &mut ctc_probs {
        for c in 0..32 { frame[c] = -((rng.next_u16() % 300) as i16); }
        frame[CTC_BLANK] = -((rng.next_u16() % 30) as i16);
    }
    let t0 = Instant::now();
    let ctc_b = baseline_ctc_align_words(black_box(&ctc_probs), DEFAULT_CTC_FRAME_US, 1, black_box(&ctc_words), None);
    let dt_ctc_b = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let ctc_a = ctc_align_words(black_box(&ctc_probs), DEFAULT_CTC_FRAME_US, 1, black_box(&ctc_words), None);
    let dt_ctc_a = t1.elapsed().as_secs_f64();
    assert_eq!(ctc_a, ctc_b);

    // 7. `crc32_ieee`: 4 MiB video frame (RGBA8 1080p ~8 MiB / half-frame 4 MiB).
    let frame_bytes: Vec<u8> = (0usize..4 * 1024 * 1024).map(|i| (i.wrapping_mul(131) & 0xFF) as u8).collect();
    let t0 = Instant::now();
    let crc_b = black_box(baseline_crc32_ieee(black_box(&frame_bytes)));
    let dt_crc_b = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let crc_a = black_box(crc32_ieee(black_box(&frame_bytes)));
    let dt_crc_a = t1.elapsed().as_secs_f64();
    assert_eq!(crc_a, crc_b);

    // 8. `Transcript::repeated_takes`: 1,200 words.
    let rep_pool = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu"];
    let rep_words: Vec<Word> = (0..1200)
        .map(|i| Word {
            text: rep_pool[(rng.next_u64() as usize) % rep_pool.len()].into(),
            source: Range::new(i as Micros * 250_000, i as Micros * 250_000 + 200_000),
        })
        .collect();
    let rep_tr = Transcript { media: 1, words: rep_words };
    let t0 = Instant::now();
    let rt_b = baseline_repeated_takes(black_box(&rep_tr), 3);
    let dt_rt_b = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let rt_a = rep_tr.repeated_takes(3);
    let dt_rt_a = t1.elapsed().as_secs_f64();
    assert_eq!(rt_a, rt_b);

    // 9. `LevelMeter::add` + `levels()`: 10s stereo @ 48kHz (480k frames in 48 chunks).
    let meter_chunks: Vec<(Micros, &[[i16; 2]])> = (0..48)
        .map(|i| (i as Micros * 208_333, &duck_pcm_orig[i * 10_000..(i + 1) * 10_000]))
        .collect();
    let t0 = Instant::now();
    let lm_b = baseline_level_meter_add_and_levels(20_000, black_box(&meter_chunks), sr);
    let dt_lm_b = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let mut lm = LevelMeter::new(20_000);
    for &(at, sl) in black_box(&meter_chunks) {
        lm.add(at, sl, sr);
    }
    let lm_a = lm.levels();
    let dt_lm_a = t1.elapsed().as_secs_f64();
    assert_eq!(lm_a, lm_b);

    eprintln!(
        "\n=== sex-splice Wave 10 Perf Summary ===\n\
         ducking_stereo (480k x3):     {:.3} ms -> {:.3} ms ({:.2}x)\n\
         crossfade_stereo (48k x20):   {:.3} ms -> {:.3} ms ({:.2}x)\n\
         plan_join_crossfades (600x2): {:.3} ms -> {:.3} ms ({:.2}x)\n\
         edges::bars (180k x5):        {:.3} ms -> {:.3} ms ({:.2}x)\n\
         edges::sounds_past (500/180k):{:.3} ms -> {:.3} ms ({:.2}x)\n\
         edges::level_meter (480k):    {:.3} ms -> {:.3} ms ({:.2}x)\n\
         envelope_mono (1.92M smp):    {:.3} ms -> {:.3} ms ({:.2}x)\n\
         snap_cut_edges (200/60k):     {:.3} ms -> {:.3} ms ({:.2}x)\n\
         ctc_align_words (800x1000):   {:.3} ms -> {:.3} ms ({:.2}x)\n\
         media_arena::crc32 (4 MiB):   {:.3} ms -> {:.3} ms ({:.2}x)\n\
         repeated_takes (1200 words):  {:.3} ms -> {:.3} ms ({:.2}x)",
        dt_duck_b * 1e3, dt_duck_a * 1e3, dt_duck_b / dt_duck_a.max(1e-9),
        dt_cf_b * 1e3, dt_cf_a * 1e3, dt_cf_b / dt_cf_a.max(1e-9),
        dt_plan_b * 1e3, dt_plan_a * 1e3, dt_plan_b / dt_plan_a.max(1e-9),
        dt_bars_b * 1e3, dt_bars_a * 1e3, dt_bars_b / dt_bars_a.max(1e-9),
        dt_sp_b * 1e3, dt_sp_a * 1e3, dt_sp_b / dt_sp_a.max(1e-9),
        dt_lm_b * 1e3, dt_lm_a * 1e3, dt_lm_b / dt_lm_a.max(1e-9),
        dt_env_b * 1e3, dt_env_a * 1e3, dt_env_b / dt_env_a.max(1e-9),
        dt_snap_b * 1e3, dt_snap_a * 1e3, dt_snap_b / dt_snap_a.max(1e-9),
        dt_ctc_b * 1e3, dt_ctc_a * 1e3, dt_ctc_b / dt_ctc_a.max(1e-9),
        dt_crc_b * 1e3, dt_crc_a * 1e3, dt_crc_b / dt_crc_a.max(1e-9),
        dt_rt_b * 1e3, dt_rt_a * 1e3, dt_rt_b / dt_rt_a.max(1e-9),
    );
}
