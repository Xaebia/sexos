#![no_std]

pub mod font;
pub mod qoi;
pub mod png;
pub mod png_encode;
pub mod simd_blit;
/// Theme tokens shared with Weft: draw chrome and text in `theme::Tokens` colours so
/// every program follows Settings' theme and accent.
pub use sex_theme as theme;
pub mod window_shape;

pub use font::draw_str;
pub use font::draw_char;
pub use simd_blit::{
    blend_argb_over_row, blend_argb_premul_over_row, blend_solid_alpha_row, blit_glyph_mask_row,
    box_blur_2d_u32, box_blur_row_u32, fill_u32_fast,
};

use sex_pdx::Rect;

// Defines a simple WindowBuffer for drawing operations.
#[derive(Clone, Copy)]
pub struct WindowBuffer {
    pub virtual_address: *mut u32,
    pub width: u32,
    pub height: u32,
    pub stride: u32, // Stride in pixels
}

impl WindowBuffer {
    pub unsafe fn new(virtual_address: u64, width: u32, height: u32, stride: u32) -> Self {
        Self {
            virtual_address: virtual_address as *mut u32,
            width,
            height,
            stride,
        }
    }

    /// Draws a single pixel at (x, y) with the given color.
    pub unsafe fn draw_pixel(&mut self, x: u32, y: u32, color: u32) {
        if x < self.width && y < self.height {
            *self.virtual_address.add((y * self.stride + x) as usize) = color;
        }
    }

    /// Safely draws a single pixel at (x, y) with the given color, returning 0 if out of bounds.
    pub unsafe fn draw_pixel_safe(&mut self, x: u32, y: u32, color: u32) -> u32 {
        if x < self.width && y < self.height {
            *self.virtual_address.add((y * self.stride + x) as usize) = color;
            color
        } else {
            0 // Or some other error indicator
        }
    }

    /// Safely reads a single pixel at (x, y), returning 0 if out of bounds.
    pub unsafe fn read_pixel_safe(&self, x: u32, y: u32) -> u32 {
        if x < self.width && y < self.height {
            *self.virtual_address.add((y * self.stride + x) as usize)
        } else {
            0 // Or some other default/error color
        }
    }

    /// Draws a filled rectangle using a Rect struct (SIMD-accelerated per scanline).
    pub unsafe fn draw_rect(&mut self, rect: Rect, color: u32) {
        let start_x = rect.x.max(0) as u32;
        let start_y = rect.y.max(0) as u32;
        let end_x = ((rect.x as i32 + rect.width as i32).max(0) as u32).min(self.width);
        let end_y = ((rect.y as i32 + rect.height as i32).max(0) as u32).min(self.height);
        if start_x >= end_x || start_y >= end_y {
            return;
        }
        let span = (end_x - start_x) as usize;
        for row in start_y..end_y {
            let row_ptr = self.virtual_address.add((row * self.stride + start_x) as usize);
            let slice = core::slice::from_raw_parts_mut(row_ptr, span);
            simd_blit::fill_u32_fast(slice, color);
        }
    }

    /// Draws a translucent filled rectangle with uniform `alpha` (SIMD-accelerated).
    pub unsafe fn fill_rect_alpha(&mut self, rect: Rect, color: u32, alpha: u8) {
        if alpha == 0 {
            return;
        }
        let start_x = rect.x.max(0) as u32;
        let start_y = rect.y.max(0) as u32;
        let end_x = ((rect.x as i32 + rect.width as i32).max(0) as u32).min(self.width);
        let end_y = ((rect.y as i32 + rect.height as i32).max(0) as u32).min(self.height);
        if start_x >= end_x || start_y >= end_y {
            return;
        }
        let span = (end_x - start_x) as usize;
        for row in start_y..end_y {
            let row_ptr = self.virtual_address.add((row * self.stride + start_x) as usize);
            let slice = core::slice::from_raw_parts_mut(row_ptr, span);
            simd_blit::blend_solid_alpha_row(slice, color, alpha);
        }
    }

    /// Alpha-blends a straight-alpha ARGB8888 surface over this buffer at `(x, y)`.
    pub unsafe fn blit_argb_over(
        &mut self,
        x: i32,
        y: i32,
        src: &[u32],
        src_w: u32,
        src_h: u32,
        src_stride: u32,
    ) {
        let dst_x0 = x.max(0) as u32;
        let dst_y0 = y.max(0) as u32;
        let dst_x1 = (x + src_w as i32).max(0).min(self.width as i32) as u32;
        let dst_y1 = (y + src_h as i32).max(0).min(self.height as i32) as u32;
        if dst_x0 >= dst_x1 || dst_y0 >= dst_y1 {
            return;
        }
        let src_x0 = (dst_x0 as i32 - x) as usize;
        let src_y0 = (dst_y0 as i32 - y) as usize;
        let span = (dst_x1 - dst_x0) as usize;
        let rows = (dst_y1 - dst_y0) as usize;
        for r in 0..rows {
            let s_off = (src_y0 + r) * src_stride as usize + src_x0;
            if s_off + span > src.len() {
                break;
            }
            let d_ptr = self
                .virtual_address
                .add(((dst_y0 as usize + r) * self.stride as usize) + dst_x0 as usize);
            let d_slice = core::slice::from_raw_parts_mut(d_ptr, span);
            simd_blit::blend_argb_over_row(d_slice, &src[s_off..s_off + span]);
        }
    }

    /// Blits an 8-bit anti-aliased glyph coverage mask with foreground `fg_rgb` at `(x, y)`.
    pub unsafe fn blit_glyph_alpha8(
        &mut self,
        x: i32,
        y: i32,
        mask: &[u8],
        glyph_w: u32,
        glyph_h: u32,
        mask_stride: u32,
        fg_rgb: u32,
    ) {
        let dst_x0 = x.max(0) as u32;
        let dst_y0 = y.max(0) as u32;
        let dst_x1 = (x + glyph_w as i32).max(0).min(self.width as i32) as u32;
        let dst_y1 = (y + glyph_h as i32).max(0).min(self.height as i32) as u32;
        if dst_x0 >= dst_x1 || dst_y0 >= dst_y1 {
            return;
        }
        let mask_x0 = (dst_x0 as i32 - x) as usize;
        let mask_y0 = (dst_y0 as i32 - y) as usize;
        let span = (dst_x1 - dst_x0) as usize;
        let rows = (dst_y1 - dst_y0) as usize;
        for r in 0..rows {
            let m_off = (mask_y0 + r) * mask_stride as usize + mask_x0;
            if m_off + span > mask.len() {
                break;
            }
            let d_ptr = self
                .virtual_address
                .add(((dst_y0 as usize + r) * self.stride as usize) + dst_x0 as usize);
            let d_slice = core::slice::from_raw_parts_mut(d_ptr, span);
            simd_blit::blit_glyph_mask_row(d_slice, &mask[m_off..m_off + span], fg_rgb);
        }
    }

    /// Applies an O(1)-per-pixel separable frosted-glass box blur over `rect`,
    /// using caller-provided `scratch` (`scratch.len() >= clipped_w * clipped_h`).
    pub unsafe fn box_blur_rect(&mut self, rect: Rect, radius: usize, scratch: &mut [u32]) {
        let start_x = rect.x.max(0) as u32;
        let start_y = rect.y.max(0) as u32;
        let end_x = ((rect.x as i32 + rect.width as i32).max(0) as u32).min(self.width);
        let end_y = ((rect.y as i32 + rect.height as i32).max(0) as u32).min(self.height);
        if start_x >= end_x || start_y >= end_y || radius == 0 {
            return;
        }
        let rw = (end_x - start_x) as usize;
        let rh = (end_y - start_y) as usize;
        let stride = self.stride as usize;
        let base_ptr = self.virtual_address.add(start_y as usize * stride + start_x as usize);
        let region_len = (rh - 1) * stride + rw;
        let region = core::slice::from_raw_parts_mut(base_ptr, region_len);
        simd_blit::box_blur_2d_u32(region, rw, rh, stride, radius, scratch);
    }

    /// Fills the entire buffer with a single color (SIMD-accelerated).
    pub unsafe fn clear(&mut self, color: u32) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        if self.stride == self.width {
            let total = (self.width as usize) * (self.height as usize);
            let slice = core::slice::from_raw_parts_mut(self.virtual_address, total);
            simd_blit::fill_u32_fast(slice, color);
        } else {
            let w = self.width as usize;
            let stride = self.stride as usize;
            for y in 0..self.height as usize {
                let row_ptr = self.virtual_address.add(y * stride);
                let slice = core::slice::from_raw_parts_mut(row_ptr, w);
                simd_blit::fill_u32_fast(slice, color);
            }
        }
    }
}
