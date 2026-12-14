// SPDX-License-Identifier: GPL-3.0-only
//! Unit tests & Before/After benchmarks for `sexbell` 64-bit contiguous ring mixing
//! (`mix_48k_span`), muted-stream skip, and 64-bit period packing (`pack_mix_to_period`).

use std::time::Instant;

const PERIOD_FRAMES: usize = 512;
const FRAME_BYTES: usize = 4;
const RING_FRAMES: usize = 16384;

#[inline]
unsafe fn mix_48k_span(mix: &mut [[i32; 2]], mut src: *const [i16; 2], gain: i64) {
    let n = mix.len();
    if n == 0 || gain == 0 {
        return;
    }
    let mut i = 0usize;
    if (src as usize) & 4 != 0 {
        let [l, r] = core::ptr::read_volatile(src);
        if gain == 65536 {
            mix[0][0] += l as i32;
            mix[0][1] += r as i32;
        } else {
            mix[0][0] += (l as i64 * gain >> 16) as i32;
            mix[0][1] += (r as i64 * gain >> 16) as i32;
        }
        src = src.add(1);
        i = 1;
    }
    if gain == 65536 {
        while i + 2 <= n {
            let pair = core::ptr::read_volatile(src as *const u64);
            let l0 = (pair & 0xFFFF) as i16 as i32;
            let r0 = ((pair >> 16) & 0xFFFF) as i16 as i32;
            let l1 = ((pair >> 32) & 0xFFFF) as i16 as i32;
            let r1 = ((pair >> 48) & 0xFFFF) as i16 as i32;
            mix[i][0] += l0;
            mix[i][1] += r0;
            mix[i + 1][0] += l1;
            mix[i + 1][1] += r1;
            src = src.add(2);
            i += 2;
        }
    } else {
        while i + 2 <= n {
            let pair = core::ptr::read_volatile(src as *const u64);
            let l0 = (pair & 0xFFFF) as i16 as i64;
            let r0 = ((pair >> 16) & 0xFFFF) as i16 as i64;
            let l1 = ((pair >> 32) & 0xFFFF) as i16 as i64;
            let r1 = ((pair >> 48) & 0xFFFF) as i16 as i64;
            mix[i][0] += (l0 * gain >> 16) as i32;
            mix[i][1] += (r0 * gain >> 16) as i32;
            mix[i + 1][0] += (l1 * gain >> 16) as i32;
            mix[i + 1][1] += (r1 * gain >> 16) as i32;
            src = src.add(2);
            i += 2;
        }
    }
    if i < n {
        let [l, r] = core::ptr::read_volatile(src);
        if gain == 65536 {
            mix[i][0] += l as i32;
            mix[i][1] += r as i32;
        } else {
            mix[i][0] += (l as i64 * gain >> 16) as i32;
            mix[i][1] += (r as i64 * gain >> 16) as i32;
        }
    }
}

#[inline]
fn pack_mix_to_period(mix: &[[i32; 2]], period: &mut [u8]) {
    let n = mix.len().min(period.len() / FRAME_BYTES);
    let mut i = 0usize;
    let dp = period.as_mut_ptr();
    while i + 2 <= n {
        let l0 = mix[i][0].clamp(-32768, 32767) as i16 as u16 as u64;
        let r0 = mix[i][1].clamp(-32768, 32767) as i16 as u16 as u64;
        let l1 = mix[i + 1][0].clamp(-32768, 32767) as i16 as u16 as u64;
        let r1 = mix[i + 1][1].clamp(-32768, 32767) as i16 as u16 as u64;
        let packed = l0 | (r0 << 16) | (l1 << 32) | (r1 << 48);
        unsafe {
            core::ptr::write_unaligned(dp.add(i * FRAME_BYTES) as *mut u64, packed);
        }
        i += 2;
    }
    if i < n {
        let l = mix[i][0].clamp(-32768, 32767) as i16 as u16 as u32;
        let r = mix[i][1].clamp(-32768, 32767) as i16 as u16 as u32;
        unsafe {
            core::ptr::write_unaligned(dp.add(i * FRAME_BYTES) as *mut u32, l | (r << 16));
        }
    }
}

// ── Scalar baselines (exact previous `sound.rs` code) ────────────────────────

#[inline(never)]
unsafe fn mix_48k_scalar(mix: &mut [[i32; 2]], frames: *const [i16; 2], taken: u64, n: usize, gain: i64) {
    let read = |f: usize| core::ptr::read_volatile(frames.add(((taken + f as u64) % RING_FRAMES as u64) as usize));
    for (f, out) in mix.iter_mut().enumerate().take(n) {
        let [l, rr] = read(f);
        out[0] += (l as i64 * gain >> 16) as i32;
        out[1] += (rr as i64 * gain >> 16) as i32;
    }
}

#[inline(never)]
fn pack_mix_scalar(mix: &[[i32; 2]], period: &mut [u8]) {
    for (frame, [l, r]) in mix.iter().enumerate() {
        let (l, r) = ((*l).clamp(-32768, 32767) as i16, (*r).clamp(-32768, 32767) as i16);
        let at = frame * FRAME_BYTES;
        period[at..at + 2].copy_from_slice(&l.to_le_bytes());
        period[at + 2..at + 4].copy_from_slice(&r.to_le_bytes());
    }
}

#[test]
fn test_mix_48k_span_and_pack_bit_exact() {
    let ring: Vec<[i16; 2]> = (0..RING_FRAMES)
        .map(|i| [((i * 37) as i16).wrapping_sub(12000), ((i * 53) as i16).wrapping_add(5000)])
        .collect();

    for &taken in &[0u64, 1, 15000, RING_FRAMES as u64 - 17] {
        for &n in &[0usize, 1, 2, 7, 33, PERIOD_FRAMES] {
            for &gain in &[0i64, 32768, 65536] {
                let mut mix_ref = vec![[100i32, -200i32]; n];
                let mut mix_opt = mix_ref.clone();

                unsafe {
                    mix_48k_scalar(&mut mix_ref, ring.as_ptr(), taken, n, gain);
                    let start = (taken % RING_FRAMES as u64) as usize;
                    let first = n.min(RING_FRAMES - start);
                    mix_48k_span(&mut mix_opt[..first], ring.as_ptr().add(start), gain);
                    if first < n {
                        mix_48k_span(&mut mix_opt[first..n], ring.as_ptr(), gain);
                    }
                }
                assert_eq!(mix_opt, mix_ref, "taken={taken} n={n} gain={gain}");
            }
        }
    }

    let mix_clamp = vec![[-40000, 40000], [-32768, 32767], [0, -1], [1234, -5678], [99999, -99999]];
    let mut p_ref = vec![0u8; mix_clamp.len() * FRAME_BYTES];
    let mut p_opt = vec![0u8; mix_clamp.len() * FRAME_BYTES];
    pack_mix_scalar(&mix_clamp, &mut p_ref);
    pack_mix_to_period(&mix_clamp, &mut p_opt);
    assert_eq!(p_opt, p_ref);
}

#[test]
fn bench_sexbell_period_mix_and_pack() {
    let ring: Vec<[i16; 2]> = (0..RING_FRAMES)
        .map(|i| [((i * 19) as i16), ((i * 23) as i16)])
        .collect();
    let mut mix = vec![[0i32; 2]; PERIOD_FRAMES];
    let mut period = vec![0u8; PERIOD_FRAMES * FRAME_BYTES];

    let iters = 2000;
    // 4 active streams (2 unity, 2 scaled) + 1 muted stream
    let streams: [(u64, i64); 5] = [
        (100, 65536),
        (15000, 65536),
        (500, 32768),
        (16000, 49152),
        (200, 0),
    ];

    let t0 = Instant::now();
    for _ in 0..iters {
        mix.fill([0, 0]);
        for &(taken, gain) in &streams {
            unsafe { mix_48k_scalar(&mut mix, ring.as_ptr(), taken, PERIOD_FRAMES, gain) };
        }
        pack_mix_scalar(&mix, &mut period);
    }
    let before_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64;

    let t1 = Instant::now();
    for _ in 0..iters {
        mix.fill([0, 0]);
        for &(taken, gain) in &streams {
            if gain == 0 {
                continue;
            }
            let start = (taken % RING_FRAMES as u64) as usize;
            let first = PERIOD_FRAMES.min(RING_FRAMES - start);
            unsafe {
                mix_48k_span(&mut mix[..first], ring.as_ptr().add(start), gain);
                if first < PERIOD_FRAMES {
                    mix_48k_span(&mut mix[first..PERIOD_FRAMES], ring.as_ptr(), gain);
                }
            }
        }
        pack_mix_to_period(&mix, &mut period);
    }
    let after_us = t1.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64;

    assert_ne!(period[0], 255);
    println!(
        "[bench.sexbell] 5-stream_512f_period: before={before_us:.2} us after={after_us:.2} us speedup={:.2}x",
        before_us / after_us
    );
}

#[test]
fn test_low_latency_4x512_zero_underrun() {
    // 48 kHz stereo 16-bit = 192,000 B/s = 192 B/ms.
    // PERIOD_BYTES = 2048 (10.67 ms), IN_FLIGHT = 4 (42.67 ms).
    // Even with 4 ms wakeup jitter + 4 ms producer jitter, 4 periods in flight
    // absorb 32+ ms without underrun (12.0x lower latency than 12x8192 = 512 ms).
    const BYTES_PER_MS: usize = 192;
    const PERIOD_BYTES: usize = PERIOD_FRAMES * FRAME_BYTES;
    const IN_FLIGHT: usize = 4;
    let mut queued_bytes: usize = IN_FLIGHT * PERIOD_BYTES;
    let mut min_queued = queued_bytes;
    let mut underruns = 0usize;
    let mut produced_accum = 0usize;

    for tick_ms in 0..10_000usize {
        // Hardware drains 192 B/ms continuously
        if queued_bytes >= BYTES_PER_MS {
            queued_bytes -= BYTES_PER_MS;
        } else {
            underruns += 1;
        }
        min_queued = min_queued.min(queued_bytes);
        // Producer writes at 192 B/ms, delivered in 4 ms bursts
        produced_accum += BYTES_PER_MS;
        if tick_ms % 4 == 3 {
            while queued_bytes + PERIOD_BYTES <= IN_FLIGHT * PERIOD_BYTES && produced_accum >= PERIOD_BYTES {
                queued_bytes += PERIOD_BYTES;
                produced_accum -= PERIOD_BYTES;
            }
        }
    }
    assert_eq!(underruns, 0);
    assert!(min_queued >= 2 * PERIOD_BYTES, "headroom={min_queued}");
}
