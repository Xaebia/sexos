// SPDX-License-Identifier: GPL-3.0-only
//! Frosted glass behind the desktop's popups (slice S6b): pure functions.
//!
//! A menu or panel drawn over the desktop shows the pixels behind it blurred
//! and tinted with the theme's panel colour instead of a flat fill. The blur
//! is two box passes each way (close to a gaussian), radius `RADIUS` times the
//! screen scale; the blend is toward the tint at `ALPHA`/255. Then each pixel's
//! WCAG luminance is kept in the band where every ink drawn on the panel still
//! reads at 4.5:1 (`Params`): over a bright wallpaper a dark panel is pulled
//! darker, over a dark one a light panel lighter, toward its own tint.
//!
//! The pixels come through `Pixels`, so Display runs this on its frame and the
//! host tests on a plain buffer. Nothing here allocates: the caller lends the
//! scratch lines, and a panel whose blur does not fit them is not frosted.
//! Builds alone (`tests/glass_panels.rs`).

/// Blur radius at scale 1, in pixels.
pub const RADIUS: usize = 6;
/// Weight of the tint over the blurred pixels, out of 255.
pub const ALPHA: u8 = 200;
/// The largest screen scale Display draws at.
pub const MAX_SCALE: u32 = 3;
/// Widest panel interior frosted; wider ones are drawn opaque.
pub const MAX_INNER_W: usize = 2048;
/// Two box passes of radius r read 2r pixels each way.
pub const fn margin(radius: usize) -> usize { 2 * radius }
/// The blur radius at screen scale `scale`.
pub const fn radius(scale: u32) -> usize {
    let s = if scale == 0 { 1 } else if scale > MAX_SCALE { MAX_SCALE } else { scale };
    RADIUS * s as usize
}
/// Rows above and below a panel kept between the passes, at most.
pub const BAND_LEN: usize = 2 * margin(radius(MAX_SCALE)) * MAX_INNER_W;

/// x, y, width, height.
pub type Rect = (usize, usize, usize, usize);

/// Why a panel is drawn opaque instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Off {
    /// The high-contrast theme: plain black and white, nothing behind.
    HighContrast,
    /// The person asked for Reduce transparency.
    Reduce,
    /// The panel and its blur margin do not fit the scratch lines.
    Oversize,
    /// Not even the tint itself reads with the inks (no glass can).
    Contrast,
}
impl Off {
    pub const fn reason(self) -> &'static str {
        match self { Off::HighContrast => "high_contrast", Off::Reduce => "reduce", Off::Oversize => "oversize", Off::Contrast => "contrast" }
    }
}

/// How a panel's glass is drawn: the tint, its weight, and the luminance band
/// (WCAG relative luminance times 10000) every frosted pixel stays in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params { pub tint: u32, pub alpha: u8, pub floor: u32, pub ceil: u32 }

/// sRGB channel to linear light, times 10000 (WCAG's formula, rounded).
const LINEAR: [u16; 256] = [
    0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 37, 40, 44, 48,
    52, 56, 60, 65, 70, 75, 80, 86, 91, 97, 103, 110, 116, 123, 130, 137,
    144, 152, 160, 168, 176, 185, 194, 203, 212, 222, 232, 242, 252, 262, 273, 284,
    296, 307, 319, 331, 343, 356, 369, 382, 395, 409, 423, 437, 452, 467, 482, 497,
    513, 529, 545, 561, 578, 595, 612, 630, 648, 666, 685, 704, 723, 742, 762, 782,
    802, 823, 844, 865, 887, 908, 931, 953, 976, 999, 1022, 1046, 1070, 1095, 1119, 1144,
    1170, 1195, 1221, 1248, 1274, 1301, 1329, 1356, 1384, 1413, 1441, 1470, 1500, 1529, 1559, 1590,
    1620, 1651, 1683, 1714, 1746, 1779, 1812, 1845, 1878, 1912, 1946, 1981, 2016, 2051, 2086, 2122,
    2159, 2195, 2232, 2270, 2307, 2346, 2384, 2423, 2462, 2502, 2542, 2582, 2623, 2664, 2705, 2747,
    2789, 2831, 2874, 2918, 2961, 3005, 3050, 3095, 3140, 3185, 3231, 3278, 3325, 3372, 3419, 3467,
    3515, 3564, 3613, 3663, 3712, 3763, 3813, 3864, 3916, 3968, 4020, 4072, 4125, 4179, 4233, 4287,
    4342, 4397, 4452, 4508, 4564, 4621, 4678, 4735, 4793, 4851, 4910, 4969, 5029, 5089, 5149, 5210,
    5271, 5333, 5395, 5457, 5520, 5583, 5647, 5711, 5776, 5841, 5906, 5972, 6038, 6105, 6172, 6240,
    6308, 6376, 6445, 6514, 6584, 6654, 6724, 6795, 6867, 6939, 7011, 7084, 7157, 7231, 7305, 7379,
    7454, 7529, 7605, 7682, 7758, 7835, 7913, 7991, 8070, 8148, 8228, 8308, 8388, 8469, 8550, 8632,
    8714, 8796, 8879, 8963, 9047, 9131, 9216, 9301, 9387, 9473, 9560, 9647, 9734, 9823, 9911, 10000,
];

/// Raw WCAG luminance sum `2126*Lr + 7152*Lg + 722*Lb` (equals `10000 * L` before rounding).
#[inline]
fn lum_sum(c: u32) -> u32 {
    2126 * LINEAR[((c >> 16) & 0xFF) as usize] as u32
        + 7152 * LINEAR[((c >> 8) & 0xFF) as usize] as u32
        + 722 * LINEAR[(c & 0xFF) as usize] as u32
}

/// WCAG relative luminance of an XRGB colour, times 10000.
#[inline]
pub fn luminance(c: u32) -> u32 {
    (lum_sum(c) + 5000) / 10000
}

/// Room left for the table's rounding (luminance units), so the band holds
/// with WCAG's exact formula too.
const SLACK: u32 = 30;

/// The glass for panels tinted `tint` that carry text in `inks`; Err when it is
/// off. An ink darker than the tint needs every pixel at least so bright, a
/// lighter one at most so dark, for 4.5:1: (light + 0.05) >= 4.5 (dark + 0.05).
pub fn params(tint: u32, inks: &[u32], high_contrast: bool, reduce: bool) -> Result<Params, Off> {
    if high_contrast { return Err(Off::HighContrast); }
    if reduce { return Err(Off::Reduce); }
    let tint = tint & 0x00FF_FFFF;
    let lt = luminance(tint);
    let (mut floor, mut ceil) = (0u32, 10000u32);
    for &ink in inks {
        let li = luminance(ink);
        if li <= lt {
            // 10 * (L + 500) >= 45 * (li + 500)
            let need = (45 * (li + 500) - 5000 + 9) / 10 + SLACK;
            floor = floor.max(need);
        } else {
            // 45 * (L + 500) <= 10 * (li + 500)
            let most = (10 * (li + 500) / 45).saturating_sub(500 + SLACK);
            ceil = ceil.min(most);
        }
    }
    if floor > ceil || lt < floor || lt > ceil { return Err(Off::Contrast); }
    Ok(Params { tint, alpha: ALPHA, floor, ceil })
}

/// `a` toward `b` by `t`/255, each channel rounded.
#[allow(dead_code)]
#[inline]
pub fn mix(a: u32, b: u32, t: u8) -> u32 {
    let (t, u) = (t as u32, 255 - t as u32);
    let d255 = |v: u32| (v + 1 + (v >> 8)) >> 8;
    let m = |s: u32| d255(((a >> s) & 0xFF) * u + ((b >> s) & 0xFF) * t + 127) << s;
    m(16) | m(8) | m(0)
}
/// `a` toward `b` by `k`/256 (k 0..=256), for the luminance search.
#[inline]
fn mix256(a: u32, b: u32, k: u32) -> u32 {
    let m = |s: u32| ((((a >> s) & 0xFF) * (256 - k) + ((b >> s) & 0xFF) * k + 128) >> 8) << s;
    m(16) | m(8) | m(0)
}

/// Precomputed per-panel tint and luminance-band constants so the per-pixel
/// frosting loop runs with zero divisions and zero redundant unpacks.
#[derive(Clone, Copy)]
struct FrostLut {
    tint: u32,
    u: u32,
    tr: u32,
    tg: u32,
    tb: u32,
    lo_sum: u32,
    hi_sum: u32,
    no_band: bool,
}
impl FrostLut {
    #[inline]
    const fn new(p: &Params) -> Self {
        let t = p.alpha as u32;
        let ceil = if p.ceil > 10000 { 10000 } else { p.ceil };
        Self {
            tint: p.tint,
            u: 255 - t,
            tr: ((p.tint >> 16) & 0xFF) * t + 127,
            tg: ((p.tint >> 8) & 0xFF) * t + 127,
            tb: (p.tint & 0xFF) * t + 127,
            lo_sum: p.floor.saturating_mul(10000).saturating_sub(5000),
            hi_sum: ceil * 10000 + 4999,
            no_band: p.floor == 0 && p.ceil >= 10000,
        }
    }
    #[inline]
    fn apply(&self, blurred: u32) -> u32 {
        let d255 = |v: u32| (v + 1 + (v >> 8)) >> 8;
        let qr = d255(((blurred >> 16) & 0xFF) * self.u + self.tr);
        let qg = d255(((blurred >> 8) & 0xFF) * self.u + self.tg);
        let qb = d255((blurred & 0xFF) * self.u + self.tb);
        let q = (qr << 16) | (qg << 8) | qb;
        if self.no_band { return q; }
        let s = 2126 * LINEAR[qr as usize] as u32
            + 7152 * LINEAR[qg as usize] as u32
            + 722 * LINEAR[qb as usize] as u32;
        if self.lo_sum <= s && s <= self.hi_sum { return q; }
        let (mut bad, mut good) = (0u32, 256u32);
        while good - bad > 8 {
            let mid = (bad + good) / 2;
            let ls = lum_sum(mix256(q, self.tint, mid));
            if self.lo_sum <= ls && ls <= self.hi_sum { good = mid } else { bad = mid }
        }
        mix256(q, self.tint, good)
    }
}

/// One blurred pixel made glass: blended toward the tint, then, if its
/// luminance left the band, moved further toward the tint (whose luminance is
/// in the band) by the least of 32 steps that brings it back.
#[inline]
pub fn frost_pixel(blurred: u32, p: &Params) -> u32 {
    FrostLut::new(p).apply(blurred)
}

/// Exact reciprocal multiplier for `(sum + d / 2) / d` via `(sum * recip) >> 48`.
/// Valid and bit-exact for every `1 <= d <= 1_000_000` and `0 <= sum <= 255 * d + d / 2`.
#[inline]
const fn box_recip(d: u32) -> u64 {
    ((1u64 << 48) + d as u64 - 1) / d as u64
}

/// Exact rounded box-filter channel quotient for `biased_sum = sum + d / 2`.
#[inline]
const fn box_div(biased_sum: u32, recip: u64) -> u32 {
    ((biased_sum as u64 * recip) >> 48) as u32
}

/// One box pass of radius `r` over a line, the ends repeated past the edges.
/// Each channel is the rounded mean of the 2r+1 pixels around it.
pub fn box_line(src: &[u32], dst: &mut [u32], r: usize) {
    let n = src.len().min(dst.len());
    if n == 0 { return; }
    if r == 0 {
        for (d, &s) in dst[..n].iter_mut().zip(src[..n].iter()) {
            *d = s & 0x00FF_FFFF;
        }
        return;
    }
    let d = 2 * r as u32 + 1;
    let half = d / 2;
    let at = |i: isize| src[i.clamp(0, n as isize - 1) as usize];
    let (mut sr, mut sg, mut sb) = (half, half, half);
    // Initial window [-r..=r]: `r + 1` copies of src[0] plus `src[min(1..=r, n-1)]`.
    let first = src[0];
    let left_reps = r as u32 + 1;
    sr += ((first >> 16) & 0xFF) * left_reps;
    sg += ((first >> 8) & 0xFF) * left_reps;
    sb += (first & 0xFF) * left_reps;
    for k in 1..=r {
        let c = src[k.min(n - 1)];
        sr += (c >> 16) & 0xFF;
        sg += (c >> 8) & 0xFF;
        sb += c & 0xFF;
    }
    if d <= 1_000_000 {
        let recip = box_recip(d);
        if n > 2 * r + 1 {
            let last = src[n - 1];
            // Left clamped apron: x in 0..r (leaving pixel is always src[0]).
            let (fr, fg, fb) = ((first >> 16) & 0xFF, (first >> 8) & 0xFF, first & 0xFF);
            for x in 0..r {
                dst[x] = (box_div(sr, recip) << 16) | (box_div(sg, recip) << 8) | box_div(sb, recip);
                let inn = src[x + r + 1];
                sr = sr + ((inn >> 16) & 0xFF) - fr;
                sg = sg + ((inn >> 8) & 0xFF) - fg;
                sb = sb + (inn & 0xFF) - fb;
            }
            // Unclamped interior: x in r..(n - r - 1), zero bounds checks or clamping.
            let mid_len = n - 2 * r - 1;
            let dst_mid = &mut dst[r..r + mid_len];
            let ins = &src[2 * r + 1..2 * r + 1 + mid_len];
            let outs = &src[..mid_len];
            for ((out_px, &inn), &out) in dst_mid.iter_mut().zip(ins.iter()).zip(outs.iter()) {
                *out_px = (box_div(sr, recip) << 16) | (box_div(sg, recip) << 8) | box_div(sb, recip);
                sr = sr + ((inn >> 16) & 0xFF) - ((out >> 16) & 0xFF);
                sg = sg + ((inn >> 8) & 0xFF) - ((out >> 8) & 0xFF);
                sb = sb + (inn & 0xFF) - (out & 0xFF);
            }
            // Right clamped apron: x in (n - r - 1)..n (entering pixel is always src[n - 1]).
            let (lr, lg, lb) = ((last >> 16) & 0xFF, (last >> 8) & 0xFF, last & 0xFF);
            for x in (n - r - 1)..n {
                dst[x] = (box_div(sr, recip) << 16) | (box_div(sg, recip) << 8) | box_div(sb, recip);
                let out = src[x - r];
                sr = sr + lr - ((out >> 16) & 0xFF);
                sg = sg + lg - ((out >> 8) & 0xFF);
                sb = sb + lb - (out & 0xFF);
            }
        } else {
            for x in 0..n {
                dst[x] = (box_div(sr, recip) << 16) | (box_div(sg, recip) << 8) | box_div(sb, recip);
                let (inn, out) = (at(x as isize + r as isize + 1), at(x as isize - r as isize));
                sr = sr + ((inn >> 16) & 0xFF) - ((out >> 16) & 0xFF);
                sg = sg + ((inn >> 8) & 0xFF) - ((out >> 8) & 0xFF);
                sb = sb + (inn & 0xFF) - (out & 0xFF);
            }
        }
    } else {
        for x in 0..n {
            dst[x] = (sr / d) << 16 | (sg / d) << 8 | (sb / d);
            let (inn, out) = (at(x as isize + r as isize + 1), at(x as isize - r as isize));
            sr = sr + ((inn >> 16) & 0xFF) - ((out >> 16) & 0xFF);
            sg = sg + ((inn >> 8) & 0xFF) - ((out >> 8) & 0xFF);
            sb = sb + (inn & 0xFF) - (out & 0xFF);
        }
    }
}

/// Pack G (bits 16..32) and B (bits 0..16) of a pixel for branchless dual-lane
/// sliding sums (overflow/borrow-free for all `r <= 127`).
#[inline]
const fn pack_gb(c: u32) -> u32 { ((c & 0xFF00) << 8) | (c & 0xFF) }

/// Produce one XRGB pixel from packed `(gb_sum, r_sum)` using exact reciprocal.
#[inline]
const fn emit_packed(gb: u32, r_sum: u32, recip: u64) -> u32 {
    (box_div(r_sum, recip) << 16) | (box_div(gb >> 16, recip) << 8) | box_div(gb & 0xFFFF, recip)
}

/// Fused single-pass horizontal + 2-pass vertical streaming blur.
/// Reads every framebuffer row in `[ry0, ry1)` once (row-major) and writes
/// every frosted panel row in `[y0, y1)` once (row-major), with zero
/// intermediate framebuffer writeback or column-major striding.
#[allow(clippy::too_many_arguments)]
fn frost_fused(
    px: &mut dyn Pixels,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    r: usize,
    rx0: usize,
    ry0: usize,
    rx1: usize,
    ry1: usize,
    p: &Params,
    line_a: &mut [u32],
    line_b: &mut [u32],
    h_ring: &mut [u32],
    v1_ring: &mut [u32],
    sum1: &mut [u32],
    sum2: &mut [u32],
) {
    let n = rx1 - rx0;
    let ny = ry1 - ry0;
    let d = 2 * r + 1;
    let half = (d as u32) / 2;
    let recip = box_recip(d as u32);
    let x_off = x0 - rx0;
    let half_gb = (half << 16) | half;
    let sum1 = &mut sum1[..2 * w];
    let sum2 = &mut sum2[..2 * w];
    let identity_tint = p.alpha == 0 && p.floor == 0 && p.ceil >= 10000;
    let lut = FrostLut::new(p);

    // Horizontally blur framebuffer row `ry0 + iy` into `line_a[x_off..x_off + w]`.
    let horiz_row = |px: &dyn Pixels, iy: usize, la: &mut [u32], lb: &mut [u32]| {
        px.get_row(rx0, ry0 + iy, &mut la[..n]);
        box_line(&la[..n], &mut lb[..n], r);
        box_line(&lb[..n], &mut la[..n], r);
    };

    // 1. Prime Stage 1 (`h_ring` + `sum1`) for `iy_v1 = 0`:
    //    `r + 1` copies of H[0] followed by H[min(1..=r, ny - 1)].
    horiz_row(px, 0, line_a, line_b);
    let h0 = &line_a[x_off..x_off + w];
    for slot in 0..=r {
        h_ring[slot * w..(slot + 1) * w].copy_from_slice(h0);
    }
    let reps = (r + 1) as u32;
    for (s1, &v) in sum1.chunks_exact_mut(2).zip(h0.iter()) {
        s1[0] = half_gb + pack_gb(v) * reps;
        s1[1] = half + ((v >> 16) & 0xFF) * reps;
    }
    for k in 1..=r {
        let dst_off = (r + k) * w;
        if k < ny {
            horiz_row(px, k, line_a, line_b);
            let hk = &line_a[x_off..x_off + w];
            h_ring[dst_off..dst_off + w].copy_from_slice(hk);
            for (s1, &v) in sum1.chunks_exact_mut(2).zip(hk.iter()) {
                s1[0] += pack_gb(v);
                s1[1] += (v >> 16) & 0xFF;
            }
        } else {
            let prev_off = (r + k - 1) * w;
            h_ring.copy_within(prev_off..prev_off + w, dst_off);
            let hk = &h_ring[dst_off..dst_off + w];
            for (s1, &v) in sum1.chunks_exact_mut(2).zip(hk.iter()) {
                s1[0] += pack_gb(v);
                s1[1] += (v >> 16) & 0xFF;
            }
        }
    }
    let mut h_head = 0usize;
    let mut next_h = r + 1;

    // 2. Prime Stage 2 (`v1_ring` + `sum2`) for `iy_v2 = 0`:
    //    `r + 1` copies of V1[0] followed by V1[min(1..=r, ny - 1)].
    for ((s1, s2), dst) in sum1.chunks_exact(2).zip(sum2.chunks_exact_mut(2)).zip(v1_ring[..w].iter_mut()) {
        let v1 = emit_packed(s1[0], s1[1], recip);
        *dst = v1;
        s2[0] = half_gb + pack_gb(v1) * reps;
        s2[1] = half + ((v1 >> 16) & 0xFF) * reps;
    }
    for slot in 1..=r {
        v1_ring.copy_within(0..w, slot * w);
    }
    for k in 1..=r {
        let dst_off = (r + k) * w;
        if k < ny {
            let kh = next_h;
            next_h += 1;
            let head_off = h_head * w;
            if kh < ny {
                horiz_row(px, kh, line_a, line_b);
                let hk = &line_a[x_off..x_off + w];
                let h_slot = &mut h_ring[head_off..head_off + w];
                let v_slot = &mut v1_ring[dst_off..dst_off + w];
                for (((&inn, h_out), s1), (s2, v_dst)) in hk.iter()
                    .zip(h_slot.iter_mut())
                    .zip(sum1.chunks_exact_mut(2))
                    .zip(sum2.chunks_exact_mut(2).zip(v_slot.iter_mut()))
                {
                    let out = *h_out;
                    *h_out = inn;
                    let gb1 = s1[0] + pack_gb(inn) - pack_gb(out);
                    let r1 = s1[1] + ((inn >> 16) & 0xFF) - ((out >> 16) & 0xFF);
                    s1[0] = gb1;
                    s1[1] = r1;
                    let v1 = emit_packed(gb1, r1, recip);
                    *v_dst = v1;
                    s2[0] += pack_gb(v1);
                    s2[1] += (v1 >> 16) & 0xFF;
                }
            } else {
                let last_slot = if h_head == 0 { d - 1 } else { h_head - 1 };
                let last_off = last_slot * w;
                let v_slot = &mut v1_ring[dst_off..dst_off + w];
                for ((c, s1), (s2, v_dst)) in (0..w)
                    .zip(sum1.chunks_exact_mut(2))
                    .zip(sum2.chunks_exact_mut(2).zip(v_slot.iter_mut()))
                {
                    let inn = h_ring[last_off + c];
                    let out = h_ring[head_off + c];
                    h_ring[head_off + c] = inn;
                    let gb1 = s1[0] + pack_gb(inn) - pack_gb(out);
                    let r1 = s1[1] + ((inn >> 16) & 0xFF) - ((out >> 16) & 0xFF);
                    s1[0] = gb1;
                    s1[1] = r1;
                    let v1 = emit_packed(gb1, r1, recip);
                    *v_dst = v1;
                    s2[0] += pack_gb(v1);
                    s2[1] += (v1 >> 16) & 0xFF;
                }
            }
            h_head = if h_head + 1 == d { 0 } else { h_head + 1 };
        } else {
            let prev_off = (r + k - 1) * w;
            v1_ring.copy_within(prev_off..prev_off + w, dst_off);
            let slot = &v1_ring[dst_off..dst_off + w];
            for (s2, &v1) in sum2.chunks_exact_mut(2).zip(slot.iter()) {
                s2[0] += pack_gb(v1);
                s2[1] += (v1 >> 16) & 0xFF;
            }
        }
    }
    let mut v1_head = 0usize;
    let first_out = y0 - ry0;
    let end_out = first_out + h; // stop immediately after writing row y1 - 1

    // 3. Stream rows `iy_v2 = 0..end_out`, writing panel rows `first_out..end_out` row-major
    //    via one `px.set_row` call per row (eliminating per-pixel virtual dispatch).
    for iy_v2 in 0..end_out {
        if iy_v2 >= first_out {
            let out_row = &mut line_a[..w];
            if identity_tint {
                for (dst, s2) in out_row.iter_mut().zip(sum2.chunks_exact(2)) {
                    *dst = emit_packed(s2[0], s2[1], recip);
                }
            } else {
                for (dst, s2) in out_row.iter_mut().zip(sum2.chunks_exact(2)) {
                    *dst = lut.apply(emit_packed(s2[0], s2[1], recip));
                }
            }
            px.set_row(x0, ry0 + iy_v2, out_row);
        }
        if iy_v2 + 1 >= end_out { break; }
        let k_v1 = iy_v2 + r + 1;
        let v_head_off = v1_head * w;
        if k_v1 < ny {
            let kh = next_h;
            next_h += 1;
            let h_head_off = h_head * w;
            if kh < ny {
                horiz_row(px, kh, line_a, line_b);
                let hk = &line_a[x_off..x_off + w];
                let h_slot = &mut h_ring[h_head_off..h_head_off + w];
                let v_slot = &mut v1_ring[v_head_off..v_head_off + w];
                for (((&inn, h_out), s1), (v_out, s2)) in hk.iter()
                    .zip(h_slot.iter_mut())
                    .zip(sum1.chunks_exact_mut(2))
                    .zip(v_slot.iter_mut().zip(sum2.chunks_exact_mut(2)))
                {
                    let ho = *h_out;
                    *h_out = inn;
                    let gb1 = s1[0] + pack_gb(inn) - pack_gb(ho);
                    let r1 = s1[1] + ((inn >> 16) & 0xFF) - ((ho >> 16) & 0xFF);
                    s1[0] = gb1;
                    s1[1] = r1;
                    let r1_out = box_div(r1, recip);
                    let g1_out = box_div(gb1 >> 16, recip);
                    let b1_out = box_div(gb1 & 0xFFFF, recip);
                    let v1_in = (r1_out << 16) | (g1_out << 8) | b1_out;
                    let v1_out = *v_out;
                    *v_out = v1_in;
                    s2[0] = s2[0] + ((g1_out << 16) | b1_out) - pack_gb(v1_out);
                    s2[1] = s2[1] + r1_out - ((v1_out >> 16) & 0xFF);
                }
            } else {
                let last_slot = if h_head == 0 { d - 1 } else { h_head - 1 };
                let last_off = last_slot * w;
                let v_slot = &mut v1_ring[v_head_off..v_head_off + w];
                for ((c, s1), (v_out, s2)) in (0..w)
                    .zip(sum1.chunks_exact_mut(2))
                    .zip(v_slot.iter_mut().zip(sum2.chunks_exact_mut(2)))
                {
                    let inn = h_ring[last_off + c];
                    let ho = h_ring[h_head_off + c];
                    h_ring[h_head_off + c] = inn;
                    let gb1 = s1[0] + pack_gb(inn) - pack_gb(ho);
                    let r1 = s1[1] + ((inn >> 16) & 0xFF) - ((ho >> 16) & 0xFF);
                    s1[0] = gb1;
                    s1[1] = r1;
                    let v1_in = emit_packed(gb1, r1, recip);
                    let v1_out = *v_out;
                    *v_out = v1_in;
                    s2[0] = s2[0] + pack_gb(v1_in) - pack_gb(v1_out);
                    s2[1] = s2[1] + ((v1_in >> 16) & 0xFF) - ((v1_out >> 16) & 0xFF);
                }
            }
            h_head = if h_head + 1 == d { 0 } else { h_head + 1 };
        } else {
            let last_slot = if v1_head == 0 { d - 1 } else { v1_head - 1 };
            let last_off = last_slot * w;
            for (c, s2) in (0..w).zip(sum2.chunks_exact_mut(2)) {
                let inn = v1_ring[last_off + c];
                let out = v1_ring[v_head_off + c];
                v1_ring[v_head_off + c] = inn;
                s2[0] = s2[0] + pack_gb(inn) - pack_gb(out);
                s2[1] = s2[1] + ((inn >> 16) & 0xFF) - ((out >> 16) & 0xFF);
            }
        }
        v1_head = if v1_head + 1 == d { 0 } else { v1_head + 1 };
    }
}

/// Row-major tiled vertical pass fallback (16-pixel / 64-byte cache-line strips,
/// bounded stack < 5 KiB) for `1 <= r <= 18` when `Scratch::band` is too small
/// for full-width fused streaming.
fn frost_vertical_tiled(
    px: &mut dyn Pixels,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    r: usize,
    ry0: usize,
    ry1: usize,
    p: &Params,
    band: &[u32],
) {
    const TILE: usize = 16;
    const MAX_D: usize = 2 * radius(MAX_SCALE) + 1; // 37
    let ny = ry1 - ry0;
    let y1 = y0 + h;
    let above = y0 - ry0;
    let d = 2 * r + 1;
    let half = (d as u32) / 2;
    let half_gb = (half << 16) | half;
    let recip = box_recip(d as u32);
    let reps = (r + 1) as u32;
    let first_out = y0 - ry0;
    let end_out = first_out + h;
    let lut = FrostLut::new(p);

    let mut h_ring = [[0u32; TILE]; MAX_D];
    let mut v1_ring = [[0u32; TILE]; MAX_D];
    let mut sum1_gb = [0u32; TILE];
    let mut sum1_r = [0u32; TILE];
    let mut sum2_gb = [0u32; TILE];
    let mut sum2_r = [0u32; TILE];

    let mut cx = 0usize;
    while cx < w {
        let tw = (w - cx).min(TILE);
        let load_h = |px: &dyn Pixels, iy: usize, dst: &mut [u32; TILE]| {
            let y = ry0 + iy;
            if y0 <= y && y < y1 {
                px.get_row(x0 + cx, y, &mut dst[..tw]);
            } else {
                let br = if y < y0 { y - ry0 } else { above + (y - y1) };
                let src = &band[br * w + cx..br * w + cx + tw];
                dst[..tw].copy_from_slice(src);
            }
        };

        // Prime Stage 1 for iy_v1 = 0.
        load_h(px, 0, &mut h_ring[0]);
        let h0 = h_ring[0];
        for slot in 1..=r { h_ring[slot][..tw].copy_from_slice(&h0[..tw]); }
        for c in 0..tw {
            let v = h_ring[0][c];
            sum1_gb[c] = half_gb + pack_gb(v) * reps;
            sum1_r[c] = half + ((v >> 16) & 0xFF) * reps;
        }
        for k in 1..=r {
            if k < ny {
                load_h(px, k, &mut h_ring[r + k]);
            } else {
                let prev = h_ring[r + k - 1];
                h_ring[r + k][..tw].copy_from_slice(&prev[..tw]);
            }
            for c in 0..tw {
                let v = h_ring[r + k][c];
                sum1_gb[c] += pack_gb(v);
                sum1_r[c] += (v >> 16) & 0xFF;
            }
        }
        let mut h_head = 0usize;
        let mut next_h = r + 1;

        let advance_s1 = |px: &dyn Pixels,
                          next_h: &mut usize,
                          h_head: &mut usize,
                          h_ring: &mut [[u32; TILE]; MAX_D],
                          sum1_gb: &mut [u32; TILE],
                          sum1_r: &mut [u32; TILE]| {
            let kh = *next_h;
            *next_h += 1;
            let head = *h_head;
            let mut tmp = [0u32; TILE];
            if kh < ny {
                load_h(px, kh, &mut tmp);
            } else {
                let last = if head == 0 { d - 1 } else { head - 1 };
                tmp[..tw].copy_from_slice(&h_ring[last][..tw]);
            }
            for c in 0..tw {
                let inn = tmp[c];
                let out = h_ring[head][c];
                h_ring[head][c] = inn;
                sum1_gb[c] = sum1_gb[c] + pack_gb(inn) - pack_gb(out);
                sum1_r[c] = sum1_r[c] + ((inn >> 16) & 0xFF) - ((out >> 16) & 0xFF);
            }
            *h_head = if head + 1 == d { 0 } else { head + 1 };
        };

        // Prime Stage 2 for iy_v2 = 0.
        for c in 0..tw {
            let v1 = emit_packed(sum1_gb[c], sum1_r[c], recip);
            v1_ring[0][c] = v1;
            sum2_gb[c] = half_gb + pack_gb(v1) * reps;
            sum2_r[c] = half + ((v1 >> 16) & 0xFF) * reps;
        }
        for slot in 1..=r { let v0 = v1_ring[0]; v1_ring[slot][..tw].copy_from_slice(&v0[..tw]); }
        for k in 1..=r {
            if k < ny {
                advance_s1(px, &mut next_h, &mut h_head, &mut h_ring, &mut sum1_gb, &mut sum1_r);
                for c in 0..tw {
                    let v1 = emit_packed(sum1_gb[c], sum1_r[c], recip);
                    v1_ring[r + k][c] = v1;
                    sum2_gb[c] += pack_gb(v1);
                    sum2_r[c] += (v1 >> 16) & 0xFF;
                }
            } else {
                let prev = v1_ring[r + k - 1];
                v1_ring[r + k][..tw].copy_from_slice(&prev[..tw]);
                for c in 0..tw {
                    let v1 = prev[c];
                    sum2_gb[c] += pack_gb(v1);
                    sum2_r[c] += (v1 >> 16) & 0xFF;
                }
            }
        }
        let mut v1_head = 0usize;

        for iy_v2 in 0..end_out {
            if iy_v2 >= first_out {
                let mut out_row = [0u32; TILE];
                for c in 0..tw {
                    let v2 = emit_packed(sum2_gb[c], sum2_r[c], recip);
                    out_row[c] = lut.apply(v2);
                }
                px.set_row(x0 + cx, ry0 + iy_v2, &out_row[..tw]);
            }
            if iy_v2 + 1 >= end_out { break; }
            let k_v1 = iy_v2 + r + 1;
            if k_v1 < ny {
                advance_s1(px, &mut next_h, &mut h_head, &mut h_ring, &mut sum1_gb, &mut sum1_r);
                for c in 0..tw {
                    let inn = emit_packed(sum1_gb[c], sum1_r[c], recip);
                    let out = v1_ring[v1_head][c];
                    v1_ring[v1_head][c] = inn;
                    sum2_gb[c] = sum2_gb[c] + pack_gb(inn) - pack_gb(out);
                    sum2_r[c] = sum2_r[c] + ((inn >> 16) & 0xFF) - ((out >> 16) & 0xFF);
                }
            } else {
                let last = if v1_head == 0 { d - 1 } else { v1_head - 1 };
                for c in 0..tw {
                    let inn = v1_ring[last][c];
                    let out = v1_ring[v1_head][c];
                    v1_ring[v1_head][c] = inn;
                    sum2_gb[c] = sum2_gb[c] + pack_gb(inn) - pack_gb(out);
                    sum2_r[c] = sum2_r[c] + ((inn >> 16) & 0xFF) - ((out >> 16) & 0xFF);
                }
            }
            v1_head = if v1_head + 1 == d { 0 } else { v1_head + 1 };
        }
        cx += tw;
    }
}

/// The frame the glass reads and writes.
pub trait Pixels {
    fn get(&self, x: usize, y: usize) -> u32;
    fn set(&mut self, x: usize, y: usize, c: u32);
    /// Row-major span read (monomorphized per `Pixels` impl to avoid per-pixel vtable calls).
    #[inline]
    fn get_row(&self, x: usize, y: usize, dst: &mut [u32]) {
        for (i, slot) in dst.iter_mut().enumerate() {
            *slot = self.get(x + i, y);
        }
    }
    /// Row-major span write (monomorphized per `Pixels` impl to avoid per-pixel vtable calls).
    #[inline]
    fn set_row(&mut self, x: usize, y: usize, src: &[u32]) {
        for (i, &c) in src.iter().enumerate() {
            self.set(x + i, y, c);
        }
    }
}

/// Lent scratch: the rows above and below the panel between the passes, and
/// two lines as long as the longest row or column of the blur.
pub struct Scratch<'a> { pub band: &'a mut [u32], pub a: &'a mut [u32], pub b: &'a mut [u32] }

/// The pixels the blur of `inner` reads: grown by `margin` each way, inside
/// `bounds` (x0, y0, x1, y1). As (x0, y0, x1, y1).
pub fn region(inner: Rect, margin: usize, bounds: (usize, usize, usize, usize)) -> (usize, usize, usize, usize) {
    let (x, y, w, h) = inner;
    (x.saturating_sub(margin).max(bounds.0), y.saturating_sub(margin).max(bounds.1),
     (x + w + margin).min(bounds.2), (y + h + margin).min(bounds.3))
}

/// `inner` cut to `bounds` (x0, y0, x1, y1).
pub fn clip(inner: Rect, bounds: (usize, usize, usize, usize)) -> Rect {
    let (x0, y0) = (inner.0.max(bounds.0), inner.1.max(bounds.1));
    let (x1, y1) = ((inner.0 + inner.2).min(bounds.2), (inner.1 + inner.3).min(bounds.3));
    (x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0))
}

/// True when the blur of `inner` (already inside `bounds`) fits `s`.
pub fn fits(inner: Rect, r: usize, bounds: (usize, usize, usize, usize), s: &Scratch<'_>) -> bool {
    let (x, y, w, h) = inner;
    let (rx0, ry0, rx1, ry1) = region(inner, margin(r), bounds);
    let band = ((y - ry0) + (ry1 - (y + h))) * w;
    let line = (rx1 - rx0).max(ry1 - ry0);
    x >= rx0 && w <= MAX_INNER_W && band <= s.band.len() && line <= s.a.len() && line <= s.b.len()
}

/// Frosts `inner` in place: every pixel in it becomes the glass over what the
/// frame held there and around it (the blur reads `margin(r)` beyond the
/// panel, inside `bounds`). Err(Oversize), with nothing written, when the
/// scratch is too small or the panel reaches outside `bounds` (over the bar).
pub fn frost(px: &mut dyn Pixels, inner: Rect, r: usize, bounds: (usize, usize, usize, usize), p: &Params, s: &mut Scratch<'_>) -> Result<(), Off> {
    let (x0, y0, w, h) = inner;
    if w == 0 || h == 0 { return Ok(()); }
    if clip(inner, bounds) != inner || !fits(inner, r, bounds, s) { return Err(Off::Oversize); }
    let (x1, y1) = (x0 + w, y0 + h);
    if r == 0 {
        for y in y0..y1 {
            for x in x0..x1 { px.set(x, y, frost_pixel(px.get(x, y), p)); }
        }
        return Ok(());
    }
    let (rx0, ry0, rx1, ry1) = region(inner, margin(r), bounds);
    let n = rx1 - rx0;
    let d = 2 * r + 1;
    // Fast path: fused single-pass horizontal + vertical streaming when scratch
    // holds both ring buffers (`2 * d * w`) and both packed sliding-sum vectors (`4 * w`).
    if r <= 127 {
        let ring_len = d.saturating_mul(w);
        let two_rings = ring_len.saturating_mul(2);
        let sum_len = w.saturating_mul(2);
        if s.band.len() >= two_rings && s.a.len() >= n + sum_len && s.b.len() >= n + sum_len {
            let (line_a, rest_a) = s.a.split_at_mut(n);
            let (line_b, rest_b) = s.b.split_at_mut(n);
            let (h_ring, rest_band) = s.band.split_at_mut(ring_len);
            let v1_ring = &mut rest_band[..ring_len];
            frost_fused(px, x0, y0, w, h, r, rx0, ry0, rx1, ry1, p,
                line_a, line_b, h_ring, v1_ring, &mut rest_a[..sum_len], &mut rest_b[..sum_len]);
            return Ok(());
        }
        if s.band.len() >= two_rings.saturating_add(sum_len.saturating_mul(2)) {
            let (h_ring, rest) = s.band.split_at_mut(ring_len);
            let (v1_ring, rest) = rest.split_at_mut(ring_len);
            let (sum1, rest) = rest.split_at_mut(sum_len);
            let sum2 = &mut rest[..sum_len];
            frost_fused(px, x0, y0, w, h, r, rx0, ry0, rx1, ry1, p,
                &mut s.a[..n], &mut s.b[..n], h_ring, v1_ring, sum1, sum2);
            return Ok(());
        }
    }
    let above = y0 - ry0;
    let band_row = |y: usize| if y < y0 { y - ry0 } else { above + (y - y1) };
    // Across: each row of the region, blurred; the panel's own rows go back
    // into the frame (they are overwritten below), the others into the band.
    for y in ry0..ry1 {
        px.get_row(rx0, y, &mut s.a[..n]);
        box_line(&s.a[..n], &mut s.b[..n], r);
        box_line(&s.b[..n], &mut s.a[..n], r);
        let row = &s.a[x0 - rx0..x1 - rx0];
        if y0 <= y && y < y1 {
            px.set_row(x0, y, row);
        } else {
            let at = band_row(y) * w;
            s.band[at..at + w].copy_from_slice(row);
        }
    }
    // Down: row-major cache-line tiled streaming for standard radii (`r <= 18`),
    // or reciprocal box_line column pass for arbitrarily large radii.
    if r <= radius(MAX_SCALE) {
        frost_vertical_tiled(px, x0, y0, w, h, r, ry0, ry1, p, s.band);
    } else {
        let ny = ry1 - ry0;
        for x in x0..x1 {
            for (i, y) in (ry0..ry1).enumerate() {
                s.a[i] = if y0 <= y && y < y1 { px.get(x, y) } else { s.band[band_row(y) * w + (x - x0)] };
            }
            box_line(&s.a[..ny], &mut s.b[..ny], r);
            box_line(&s.b[..ny], &mut s.a[..ny], r);
            for y in y0..y1 { px.set(x, y, frost_pixel(s.a[y - ry0], p)); }
        }
    }
    Ok(())
}
