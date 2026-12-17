// SPDX-License-Identifier: GPL-3.0-only
//! Fullscreen direct-scanout eligibility and fused single-pass alpha-masking copy.
//!
//! When an opaque 1:1 fullscreen surface covers the entire output with no active
//! overlays or colour transforms, Display can:
//! 1. Copy and strip the top alpha byte in a single fused 64-bit word-pair pass
//!    (`u64 & 0x00ff_ffff_00ff_ffff`), cutting memory traffic in half compared to
//!    a `copy_from_slice` pass followed by an in-place masking pass.
//! 2. Request a direct-overwrite scanout back buffer (`Intel::back_direct`) that
//!    skips the redundant `behind` row copy and cache flush.

/// Normal screen power/dim mode (`sex_pdx::screen_state::NORMAL`).
pub const SCREEN_MODE_NORMAL: u8 = 0;

/// Mask clearing the upper alpha byte of a single ARGB/XRGB `u32` pixel.
pub const ALPHA_MASK_U32: u32 = 0x00ff_ffff;

/// Mask clearing the upper alpha bytes of two packed `u32` pixels in one `u64`.
pub const ALPHA_MASK_U64: u64 = 0x00ff_ffff_00ff_ffff;

/// Inputs checked to decide whether a fullscreen opaque surface is eligible for
/// the direct-scanout fast path (skipping composition/back-buffer preservation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectScanoutEligibility {
    /// Producer / surface pixel width.
    pub surface_w: usize,
    /// Producer / surface pixel height.
    pub surface_h: usize,
    /// Display output width in pixels.
    pub output_w: usize,
    /// Display output height in pixels.
    pub output_h: usize,
    /// Surface is opaque (no alpha blending with desktop behind it).
    pub opaque: bool,
    /// Screen recording indicator or capture is active.
    pub recording: bool,
    /// Lock screen overlay is active.
    pub lock_screen: bool,
    /// Accessibility magnifier or colour filter is active.
    pub access_view: bool,
    /// Night-light warmth level (`0` = disabled).
    pub night: u8,
    /// Screen power/dim mode (`SCREEN_MODE_NORMAL == 0`).
    pub mode: u8,
}

impl DirectScanoutEligibility {
    /// Returns `true` iff the surface is a non-empty 1:1 opaque fullscreen frame
    /// with no overlays, colour transforms, or dim/off screen modes active.
    #[inline]
    pub const fn is_eligible(&self) -> bool {
        self.output_w > 0
            && self.output_h > 0
            && self.surface_w == self.output_w
            && self.surface_h == self.output_h
            && self.opaque
            && !self.recording
            && !self.lock_screen
            && !self.access_view
            && self.night == 0
            && self.mode == SCREEN_MODE_NORMAL
    }
}

/// Pure predicate checking whether fullscreen direct scanout is eligible.
#[inline]
pub const fn can_direct_scanout(eligibility: DirectScanoutEligibility) -> bool {
    eligibility.is_eligible()
}

/// Copy `src` into `dst` while clearing the top alpha byte (`& 0x00ff_ffff`)
/// in a single fused 64-bit word-pair pass (`u64 & 0x00ff_ffff_00ff_ffff`).
///
/// Handles arbitrary lengths (even or odd) and arbitrary 4-byte alignments
/// without undefined behavior, producing bit-identical output to
/// `dst.copy_from_slice(src); for p in dst { *p &= 0x00ff_ffff; }` with half
/// the memory traffic.
#[inline]
pub fn copy_masked_xrgb(dst: &mut [u32], src: &[u32]) {
    let count = dst.len().min(src.len());
    let pairs = count / 2;
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i < pairs {
        // SAFETY: `i < pairs` guarantees `i * 2 + 2 <= count <= src.len().min(dst.len())`.
        // `read_unaligned` / `write_unaligned` permit 4-byte-aligned `u32` slices.
        unsafe {
            let pair = (src_ptr.add(i * 2) as *const u64).read_unaligned();
            (dst_ptr.add(i * 2) as *mut u64).write_unaligned(pair & ALPHA_MASK_U64);
        }
        i += 1;
    }
    if count & 1 != 0 {
        dst[count - 1] = src[count - 1] & ALPHA_MASK_U32;
    }
}

/// Paint a packed `width x height` fullscreen surface from `src` into `dst`
/// using the fused single-pass 64-bit alpha-masking copy.
///
/// Returns `false` if geometry is empty, overflows, or either slice is too small.
pub fn paint(dst: &mut [u32], src: &[u32], width: usize, height: usize) -> bool {
    if width == 0 || height == 0 {
        return false;
    }
    let Some(total) = width.checked_mul(height) else {
        return false;
    };
    if dst.len() < total || src.len() < total {
        return false;
    }
    copy_masked_xrgb(&mut dst[..total], &src[..total]);
    true
}

/// Paint a `width x height` fullscreen surface from packed `src` into `dst`
/// with destination row stride `dst_pitch` (in pixels).
pub fn paint_strided(
    dst: &mut [u32],
    dst_pitch: usize,
    src: &[u32],
    width: usize,
    height: usize,
) -> bool {
    if width == 0 || height == 0 || dst_pitch < width {
        return false;
    }
    if dst_pitch == width {
        return paint(dst, src, width, height);
    }
    let Some(src_total) = width.checked_mul(height) else {
        return false;
    };
    let Some(dst_total) = dst_pitch.checked_mul(height) else {
        return false;
    };
    if src.len() < src_total || dst.len() < dst_total {
        return false;
    }
    for y in 0..height {
        let s0 = y * width;
        let d0 = y * dst_pitch;
        copy_masked_xrgb(&mut dst[d0..d0 + width], &src[s0..s0 + width]);
    }
    true
}

/// Draw one program pixel page edge to edge, independent of desktop chrome.
/// The caller holds a published program page, whose dimensions were checked
/// against its grant on intake. Never sample outside it while a resize is pending.
/// Reads are volatile: the program owns the page and may write it concurrently.
pub(crate) unsafe fn paint_page(out: &mut [u32], width: usize, page: *const u32, pw: usize, ph: usize) {
    if page.is_null() || pw == 0 || ph == 0 {
        out.fill(0);
        return;
    }
    let height = out.len() / width;
    if (pw, ph) == (width, height) {
        for (i, pixel) in out.iter_mut().enumerate() {
            *pixel = unsafe { page.add(i).read_volatile() } & ALPHA_MASK_U32;
        }
        return;
    }
    // The previous client size may be on screen for one publication before
    // the program has answered its resize event with the full-size page.
    for (y, row) in out.chunks_exact_mut(width).enumerate() {
        let src = unsafe { page.add((y * ph / height) * pw) };
        for (x, pixel) in row.iter_mut().enumerate() {
            *pixel = unsafe { src.add(x * pw / width).read_volatile() } & ALPHA_MASK_U32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn baseline() -> DirectScanoutEligibility {
        DirectScanoutEligibility {
            surface_w: 1920,
            surface_h: 1080,
            output_w: 1920,
            output_h: 1080,
            opaque: true,
            recording: false,
            lock_screen: false,
            access_view: false,
            night: 0,
            mode: SCREEN_MODE_NORMAL,
        }
    }

    #[test]
    fn eligibility_requires_opaque_1to1_and_no_overlays() {
        let ok = baseline();
        assert!(can_direct_scanout(ok));
        assert!(ok.is_eligible());

        // Dimension mismatches or zero dimensions disqualify direct scanout.
        assert!(!can_direct_scanout(DirectScanoutEligibility { surface_w: 1919, ..ok }));
        assert!(!can_direct_scanout(DirectScanoutEligibility { surface_h: 1079, ..ok }));
        assert!(!can_direct_scanout(DirectScanoutEligibility { output_w: 0, surface_w: 0, ..ok }));
        assert!(!can_direct_scanout(DirectScanoutEligibility { output_h: 0, surface_h: 0, ..ok }));

        // Non-opaque or any active overlay / colour transform / dim mode disqualifies.
        assert!(!can_direct_scanout(DirectScanoutEligibility { opaque: false, ..ok }));
        assert!(!can_direct_scanout(DirectScanoutEligibility { recording: true, ..ok }));
        assert!(!can_direct_scanout(DirectScanoutEligibility { lock_screen: true, ..ok }));
        assert!(!can_direct_scanout(DirectScanoutEligibility { access_view: true, ..ok }));
        assert!(!can_direct_scanout(DirectScanoutEligibility { night: 1, ..ok }));
        assert!(!can_direct_scanout(DirectScanoutEligibility { mode: 1, ..ok }));
        assert!(!can_direct_scanout(DirectScanoutEligibility { mode: 2, ..ok }));
    }

    #[test]
    fn fused_copy_matches_two_pass_reference_for_even_odd_and_unaligned() {
        let mut src = [0u32; 19];
        for (i, slot) in src.iter_mut().enumerate() {
            *slot = (((i as u32 + 1) * 0x17) << 24)
                | ((i as u32 * 0x11) << 16)
                | ((i as u32 * 0x23) << 8)
                | (i as u32 * 0x37);
        }

        for len in [0usize, 1, 2, 3, 4, 7, 16, 17, 18] {
            for offset in [0usize, 1] {
                let mut fused = [0xDEAD_BEEFu32; 19];
                let mut reference = [0xDEAD_BEEFu32; 19];

                copy_masked_xrgb(&mut fused[offset..offset + len], &src[offset..offset + len]);

                reference[offset..offset + len].copy_from_slice(&src[offset..offset + len]);
                for p in &mut reference[offset..offset + len] {
                    *p &= 0x00ff_ffff;
                }

                assert_eq!(fused, reference, "mismatch for len={} offset={}", len, offset);
            }
        }
    }

    #[test]
    fn paint_and_paint_strided_validate_bounds_and_mask_alpha() {
        let src = [
            0xFF11_2233, 0xAA44_5566, 0x5577_8899,
            0x12AA_BBCC, 0x80DD_EEFF, 0xFE01_0203,
        ];
        let mut dst = [0u32; 6];
        assert!(paint(&mut dst, &src, 3, 2));
        assert_eq!(
            dst,
            [
                0x0011_2233, 0x0044_5566, 0x0077_8899,
                0x00AA_BBCC, 0x00DD_EEFF, 0x0001_0203,
            ]
        );

        assert!(!paint(&mut dst, &src, 0, 2));
        assert!(!paint(&mut dst, &src, 3, 0));
        assert!(!paint(&mut dst[..5], &src, 3, 2));

        let mut strided = [0xFFFF_FFFFu32; 10];
        assert!(paint_strided(&mut strided, 5, &src, 3, 2));
        assert_eq!(&strided[0..3], &[0x0011_2233, 0x0044_5566, 0x0077_8899]);
        assert_eq!(&strided[3..5], &[0xFFFF_FFFF, 0xFFFF_FFFF]);
        assert_eq!(&strided[5..8], &[0x00AA_BBCC, 0x00DD_EEFF, 0x0001_0203]);
        assert_eq!(&strided[8..10], &[0xFFFF_FFFF, 0xFFFF_FFFF]);
        assert!(!paint_strided(&mut strided, 2, &src, 3, 2));
    }
}
