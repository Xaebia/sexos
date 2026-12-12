//! Minimal dependency-free WAV reader/writer supporting PCM 16/24/32 and IEEE float 32.

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

pub struct WavAudio {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>, // interleaved
}

impl WavAudio {
    pub fn to_mono(&self) -> Vec<f64> {
        let ch = self.channels.max(1) as usize;
        let frames = self.samples.len() / ch;
        let mut mono = Vec::with_capacity(frames);
        let inv = 1.0 / ch as f64;
        for f in 0..frames {
            let mut sum = 0.0;
            for c in 0..ch {
                sum += self.samples[f * ch + c] as f64;
            }
            mono.push(sum * inv);
        }
        mono
    }
}

/// Write standard 16-bit PCM stereo WAV (format_tag = 1), which plays cleanly
/// without glitches in browsers, Electron/Antigravity, QuickLook, and DAWs.
pub fn write_wav_stereo_f32(
    path: &Path,
    sample_rate: u32,
    left: &[f32],
    right: &[f32],
) -> Result<(), String> {
    let frames = left.len().min(right.len());
    let data_bytes = (frames * 2 * 2) as u32;
    let riff_size = 36 + data_bytes;

    let file = File::create(path).map_err(|e| format!("create {:?}: {}", path, e))?;
    let mut w = BufWriter::new(file);

    w.write_all(b"RIFF").map_err(|e| e.to_string())?;
    w.write_all(&riff_size.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(b"WAVE").map_err(|e| e.to_string())?;

    // fmt chunk (PCM = 1, 16-bit stereo)
    w.write_all(b"fmt ").map_err(|e| e.to_string())?;
    w.write_all(&16u32.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&1u16.to_le_bytes()).map_err(|e| e.to_string())?; // PCM
    w.write_all(&2u16.to_le_bytes()).map_err(|e| e.to_string())?; // stereo
    w.write_all(&sample_rate.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(sample_rate * 4).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&4u16.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&16u16.to_le_bytes()).map_err(|e| e.to_string())?;

    // data chunk
    w.write_all(b"data").map_err(|e| e.to_string())?;
    w.write_all(&data_bytes.to_le_bytes()).map_err(|e| e.to_string())?;
    for i in 0..frames {
        let sl = (left[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        let sr = (right[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
        w.write_all(&sl.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&sr.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

pub fn read_wav(path: &Path) -> Result<WavAudio, String> {
    let mut file = File::open(path).map_err(|e| format!("open {:?}: {}", path, e))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(|e| e.to_string())?;

    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("Not a valid RIFF/WAVE file".into());
    }

    let mut pos = 12;
    let mut format_tag = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let end = (pos + size).min(bytes.len());

        if id == b"fmt " && end - pos >= 16 {
            format_tag = u16::from_le_bytes(bytes[pos..pos + 2].try_into().unwrap());
            channels = u16::from_le_bytes(bytes[pos + 2..pos + 4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(bytes[pos + 14..pos + 16].try_into().unwrap());
            if format_tag == 0xFFFE && end - pos >= 40 {
                // WAVE_FORMAT_EXTENSIBLE subformat GUID first 2 bytes
                format_tag = u16::from_le_bytes(bytes[pos + 24..pos + 26].try_into().unwrap());
            }
        } else if id == b"data" {
            data_slice = Some(&bytes[pos..end]);
        }

        pos = end + (size & 1);
    }

    let data = data_slice.ok_or("Missing data chunk")?;
    let mut samples = Vec::new();

    match (format_tag, bits_per_sample) {
        (1, 16) => {
            for ch in data.chunks_exact(2) {
                let v = i16::from_le_bytes([ch[0], ch[1]]) as f32 / 32768.0;
                samples.push(v);
            }
        }
        (1, 24) => {
            for ch in data.chunks_exact(3) {
                let raw = ((ch[2] as i32) << 24 | (ch[1] as i32) << 16 | (ch[0] as i32) << 8) >> 8;
                samples.push(raw as f32 / 8_388_608.0);
            }
        }
        (1, 32) => {
            for ch in data.chunks_exact(4) {
                let v = i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as f32 / 2_147_483_648.0;
                samples.push(v);
            }
        }
        (3, 32) => {
            for ch in data.chunks_exact(4) {
                samples.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
        }
        _ => {
            return Err(format!(
                "Unsupported WAV format_tag={} bits={}",
                format_tag, bits_per_sample
            ))
        }
    }

    Ok(WavAudio {
        sample_rate,
        channels,
        samples,
    })
}
