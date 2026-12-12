//! Standard MIDI File reader (formats 0 and 1) and multitimbral offline player.

use crate::suite::{InstrumentDef, Suite};
use crate::wear::Wear;

/// (seconds, channel message), time-ordered across all tracks.
pub fn parse(b: &[u8]) -> Result<Vec<(f64, Vec<u8>)>, String> {
    let be = |i: usize, n: usize| -> Result<usize, String> {
        b.get(i..i + n).map(|s| s.iter().fold(0, |a, &x| a << 8 | x as usize)).ok_or("truncated file".into())
    };
    if b.get(..4) != Some(b"MThd") {
        return Err("not a MIDI file".into());
    }
    let (ntrk, div) = (be(10, 2)?, be(12, 2)?);
    if div == 0 {
        return Err("bad time division".into());
    }
    let mut pos = 8 + be(4, 4)?;
    let mut ev: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut tempo: Vec<(u64, f64)> = vec![(0, 0.5)];
    for _ in 0..ntrk {
        let len = be(pos + 4, 4)?;
        let is_track = b.get(pos..pos + 4) == Some(b"MTrk");
        let end = (pos + 8 + len).min(b.len());
        let mut i = pos + 8;
        pos = end;
        if !is_track {
            continue;
        }
        let (mut t, mut run) = (0u64, 0u8);
        let var = |i: &mut usize| -> Result<u64, String> {
            let mut v = 0u64;
            for _ in 0..4 {
                let x = *b.get(*i).ok_or("truncated track")?;
                *i += 1;
                v = v << 7 | (x & 127) as u64;
                if x < 128 {
                    return Ok(v);
                }
            }
            Err("bad variable-length value".into())
        };
        while i < end {
            t += var(&mut i)?;
            let st = *b.get(i).ok_or("truncated track")?;
            match st {
                0xFF => {
                    let ty = *b.get(i + 1).ok_or("truncated track")?;
                    i += 2;
                    let n = var(&mut i)? as usize;
                    if ty == 0x51 && n == 3 {
                        tempo.push((t, be(i, 3)? as f64 * 1e-6));
                    }
                    i += n;
                    if ty == 0x2F {
                        break;
                    }
                }
                0xF0 | 0xF7 => {
                    i += 1;
                    i += var(&mut i)? as usize;
                }
                _ => {
                    if st & 0x80 != 0 {
                        run = st;
                        i += 1;
                    } else if run == 0 {
                        return Err("data byte without status".into());
                    }
                    let n = if matches!(run & 0xF0, 0xC0 | 0xD0) { 1 } else { 2 };
                    let d = b.get(i..i + n).ok_or("truncated track")?;
                    ev.push((t, [&[run], d].concat()));
                    i += n;
                }
            }
        }
    }
    ev.sort_by_key(|e| e.0);
    tempo.sort_by_key(|e| e.0);
    let smpte = div & 0x8000 != 0;
    let tick = |q: f64| if smpte { 1.0 / ((256 - (div >> 8)) * (div & 255)) as f64 } else { q / div as f64 };
    let (mut k, mut t0, mut s0) = (0, 0u64, 0.0);
    let mut q = tempo[0].1;
    Ok(ev
        .into_iter()
        .map(|(t, m)| {
            while k < tempo.len() && tempo[k].0 <= t {
                s0 += (tempo[k].0 - t0) as f64 * tick(q);
                t0 = tempo[k].0;
                q = tempo[k].1;
                k += 1;
            }
            (s0 + (t - t0) as f64 * tick(q), m)
        })
        .collect())
}

/// Render a parsed song. `map(channel)` picks the instrument id for each MIDI channel.
pub fn render(
    song: &[(f64, Vec<u8>)],
    map: impl Fn(u8) -> &'static str,
    wear: Wear,
    fs: f64,
    tail_s: f64,
) -> (Vec<f32>, Vec<f32>) {
    let n = ((song.last().map_or(0.0, |e| e.0) + tail_s) * fs) as usize;
    let (mut l, mut r) = (vec![0f32; n], vec![0f32; n]);
    for ch in 0..16u8 {
        let ev: Vec<_> = song.iter().filter(|e| e.1[0] & 15 == ch).collect();
        if !ev.iter().any(|e| e.1[0] & 0xF0 == 0x90) {
            continue;
        }
        let id = map(ch);
        let Some(mut s) = InstrumentDef::find(id).and_then(|_| Suite::new(id, fs, 2026 + ch as u64)) else {
            continue;
        };
        if !wear.is_mint() {
            s.set_wear(wear);
        }
        let (mut bl, mut br) = ([0f32; 64], [0f32; 64]);
        let (mut pos, mut k) = (0, 0);
        while pos < n {
            while k < ev.len() && (ev[k].0 * fs) as usize <= pos {
                // Program changes would fight the explicit channel map.
                if ev[k].1[0] & 0xF0 != 0xC0 {
                    s.midi(&ev[k].1);
                }
                k += 1;
            }
            let next = ev.get(k).map_or(n, |e| ((e.0 * fs) as usize).min(n));
            let m = (next - pos).clamp(1, 64);
            s.render(&mut bl[..m], &mut br[..m]);
            for i in 0..m {
                l[pos + i] += bl[i];
                r[pos + i] += br[i];
            }
            pos += m;
        }
    }
    (l, r)
}

/// Render a parsed song through one ensemble (all channels merged, drums channel skipped).
pub fn render_ensemble(song: &[(f64, Vec<u8>)], e: &mut crate::ensemble::Ensemble, fs: f64, tail_s: f64) -> (Vec<f32>, Vec<f32>) {
    let n = ((song.last().map_or(0.0, |e| e.0) + tail_s) * fs) as usize;
    let (mut l, mut r) = (vec![0f32; n], vec![0f32; n]);
    let (mut pos, mut k) = (0, 0);
    while pos < n {
        while k < song.len() && (song[k].0 * fs) as usize <= pos {
            if song[k].1[0] & 15 != 9 {
                e.midi(&song[k].1);
            }
            k += 1;
        }
        let next = song.get(k).map_or(n, |e| ((e.0 * fs) as usize).min(n));
        let end = pos + (next - pos).clamp(1, 64);
        e.render(&mut l[pos..end], &mut r[pos..end]);
        pos = end;
    }
    (l, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tempo_running_status_and_tracks() {
        let trk = |d: &[u8]| [b"MTrk".as_slice(), &(d.len() as u32).to_be_bytes(), d].concat();
        let mut f = b"MThd\0\0\0\x06\0\x01\0\x02\0\x60".to_vec();
        // 120 bpm, then 60 bpm from beat 1
        f.extend(trk(&[0, 0xFF, 0x51, 3, 7, 0xA1, 0x20, 0x60, 0xFF, 0x51, 3, 0x0F, 0x42, 0x40, 0, 0xFF, 0x2F, 0]));
        f.extend(trk(&[0, 0x90, 60, 100, 0x60, 60, 0, 0x60, 64, 90, 0, 0xFF, 0x2F, 0]));
        let e = parse(&f).unwrap();
        assert_eq!(e.len(), 3);
        assert_eq!(e[1].1, vec![0x90, 60, 0]);
        assert!((e[1].0 - 0.5).abs() < 1e-9 && (e[2].0 - 1.5).abs() < 1e-9);
        assert!(parse(b"nope").is_err() && parse(&f[..40]).is_err());
    }
}
