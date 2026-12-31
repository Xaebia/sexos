// SPDX-License-Identifier: GPL-3.0-only
//! Software rasterizer for slides, vector shapes, typography, and images.

use alloc::vec;
use alloc::vec::Vec;
use sex_canvas::{Canvas, Color, Rect};
use sex_font::raster::scratch_len;
use sex_font::{Font, Weight};
use crate::animation::BuildEffect;
use crate::deck::AspectRatio;
use crate::elements::{
    Background, ShapeKind, SlideElement, StrokeStyle, TextBox, Transition,
};
use crate::glyph_cache::{
    cached_kerning_with_scratch, font_fingerprint, insert_glyph, lookup_glyph_ref,
    pack_glyph_key, CachedGlyphMeta, TextScratch,
};
use crate::theme::Theme;
use crate::Slide;

/// Reusable per-frame rendering context (cached resolved fonts + scratch buffers).
pub(crate) struct RenderContext {
    pub sans_font: Option<Font<'static>>,
    pub mono_font: Option<Font<'static>>,
    pub sans_id: u64,
    pub mono_id: u64,
    pub text_scratch: TextScratch,
    pub elem_scratch: Vec<u32>,
}

impl RenderContext {
    pub fn new() -> Self {
        Self {
            sans_font: None,
            mono_font: None,
            sans_id: 0,
            mono_id: 0,
            text_scratch: TextScratch::new(),
            elem_scratch: Vec::new(),
        }
    }

    #[inline]
    fn ensure_sans(&mut self) -> bool {
        if self.sans_font.is_none() {
            if let Some(f) = sex_font::resolve_font(false, Weight::Regular, false) {
                self.sans_id = resolved_font_id(false, &f);
                self.sans_font = Some(f);
            }
        }
        self.sans_font.is_some()
    }

    #[inline]
    fn ensure_mono(&mut self) -> bool {
        if self.mono_font.is_none() {
            if let Some(f) = sex_font::resolve_font(true, Weight::Regular, false) {
                self.mono_id = resolved_font_id(true, &f);
                self.mono_font = Some(f);
            }
        }
        self.mono_font.is_some()
    }
}

#[inline]
pub(crate) fn resolved_font_id(mono: bool, font: &Font<'_>) -> u64 {
    if let Some(bytes) = sex_font::resolve_geist(mono, Weight::Regular, false) {
        let ptr = bytes.as_ptr() as usize as u64;
        let len = bytes.len() as u64;
        let tag = (mono as u64) + 1;
        ptr.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ len.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ tag.wrapping_mul(0x94D0_49BB_1331_11EB)
    } else {
        font_fingerprint(font)
    }
}

/// Exact integer rounding `(x + 127) / 255` for all `0 <= x <= 65025`.
#[inline(always)]
pub(crate) fn div_255_round(x: u32) -> u32 {
    let y = x + 127;
    (y + 1 + (y >> 8)) >> 8
}

/// Bit-exact division-free ARGB8888 premultiplication matching `Color::premultiplied()`.
#[inline(always)]
pub(crate) fn premul_argb_fast(raw: u32) -> u32 {
    let a = raw >> 24;
    if a == 255 {
        return raw;
    }
    if a == 0 {
        return 0;
    }
    let rb = raw & 0x00FF_00FF;
    let g = (raw >> 8) & 0xFF;
    let rb_y = rb * a + 0x007F_007F;
    let rb_p = ((rb_y + 0x0001_0001 + ((rb_y >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let g_p = div_255_round(g * a);
    (a << 24) | (g_p << 8) | rb_p
}

#[inline(always)]
fn blend_over_scalar(src: u32, dst: u32) -> u32 {
    let sa = src >> 24;
    if sa == 255 {
        return src;
    }
    if sa == 0 {
        return dst;
    }
    let inv = 255 - sa;
    let mut out = 0;
    for shift in [0, 8, 16, 24] {
        let s = (src >> shift) & 255;
        let d = (dst >> shift) & 255;
        out |= (s + div_255_round(d * inv)).min(255) << shift;
    }
    out
}

/// Bit-exact premultiplied source-over using 2-lane SWAR (zero integer divisions).
#[inline(always)]
pub(crate) fn blend_over_fast(src: u32, dst: u32) -> u32 {
    let sa = src >> 24;
    if sa == 255 {
        return src;
    }
    if sa == 0 {
        return dst;
    }
    let inv = 255 - sa;
    let d_rb = dst & 0x00FF_00FF;
    let d_ag = (dst >> 8) & 0x00FF_00FF;
    let rb_y = d_rb * inv + 0x007F_007F;
    let ag_y = d_ag * inv + 0x007F_007F;
    let rb_term = ((rb_y + 0x0001_0001 + ((rb_y >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let ag_term = ((ag_y + 0x0001_0001 + ((ag_y >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let out_rb = (src & 0x00FF_00FF) + rb_term;
    let out_ag = ((src >> 8) & 0x00FF_00FF) + ag_term;
    if ((out_rb | out_ag) & 0x0100_0100) == 0 {
        (out_ag << 8) | out_rb
    } else {
        blend_over_scalar(src, dst)
    }
}

/// Bit-exact vertical gradient fill matching `Canvas::fill_round_rect_gradient` over `(0, 0, w, h)`:
/// samples the vertical 1px column once with tiny-skia and broadcasts each scanline via `slice::fill`.
fn fill_vertical_gradient(
    canvas: &mut Canvas<'_>,
    target_w: u32,
    target_h: u32,
    top: Color,
    bottom: Color,
) {
    if top == bottom {
        canvas.clear(top);
        return;
    }
    let w = target_w as usize;
    let h = target_h as usize;
    let mut stack_col = [0u32; 2560];
    let mut heap_col = Vec::new();
    let col: &mut [u32] = if h <= stack_col.len() {
        &mut stack_col[..h]
    } else {
        heap_col.resize(h, 0);
        &mut heap_col[..h]
    };
    if let Some(mut strip) = Canvas::new(col, 1, target_h) {
        strip.fill_round_rect_gradient(
            Rect::new(0.0, 0.0, 1.0, target_h as f32),
            0.0,
            top,
            bottom,
        );
    }
    let dst = canvas.pixels_mut();
    for (y, &px) in col.iter().enumerate() {
        let off = y * w;
        dst[off..off + w].fill(px);
    }
}

/// Render a single slide onto a `0xAARRGGBB` pixel buffer.
pub fn render_slide(
    slide: &Slide,
    theme: &Theme,
    aspect_ratio: AspectRatio,
    buffer: &mut [u32],
    target_w: u32,
    target_h: u32,
) {
    render_slide_at_build(
        slide,
        theme,
        aspect_ratio,
        usize::MAX,
        None,
        buffer,
        target_w,
        target_h,
    );
}

/// Render a slide at a specific intra-slide build animation stage.
pub fn render_slide_at_build(
    slide: &Slide,
    theme: &Theme,
    aspect_ratio: AspectRatio,
    completed_builds: usize,
    active_build_progress: Option<f32>,
    buffer: &mut [u32],
    target_w: u32,
    target_h: u32,
) {
    render_slide_at_build_with_options(
        slide,
        theme,
        aspect_ratio,
        completed_builds,
        active_build_progress,
        false,
        buffer,
        target_w,
        target_h,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_elem_with_meta(
    slide: &Slide,
    elem_idx: usize,
    elem: &SlideElement,
    theme: &Theme,
    sx: f32,
    sy: f32,
    dst: &mut [u32],
    target_w: u32,
    target_h: u32,
    needed: usize,
    ctx: &mut RenderContext,
) {
    let (rotation_deg, opacity) = slide
        .element_meta
        .get(&elem_idx)
        .map_or((0.0, 1.0), |m| (m.rotation_deg, m.opacity));
    if libm::fabsf(rotation_deg) > 0.01 || opacity < 0.999 {
        crate::morph::render_element_transformed_with_ctx(
            elem,
            None,
            rotation_deg,
            opacity,
            theme,
            sx,
            sy,
            dst,
            target_w,
            target_h,
            needed,
            ctx,
        );
    } else if let Some(mut c) = Canvas::new(dst, target_w, target_h) {
        render_single_element_with_ctx(
            elem,
            None,
            None,
            theme,
            sx,
            sy,
            &mut c,
            target_w,
            target_h,
            ctx,
        );
    }
}

/// Render a slide at a build stage with optional transparent background (for live overlays).
#[allow(clippy::too_many_arguments)]
pub fn render_slide_at_build_with_options(
    slide: &Slide,
    theme: &Theme,
    aspect_ratio: AspectRatio,
    completed_builds: usize,
    active_build_progress: Option<f32>,
    transparent_background: bool,
    buffer: &mut [u32],
    target_w: u32,
    target_h: u32,
) {
    let needed = match (target_w as usize).checked_mul(target_h as usize) {
        Some(n) => n,
        None => return,
    };
    if target_w == 0 || target_h == 0 || buffer.len() < needed {
        return;
    }

    let mut ctx = RenderContext::new();

    {
        let mut canvas = match Canvas::new(buffer, target_w, target_h) {
            Some(c) => c,
            None => return,
        };

        let deck_w = aspect_ratio.width();
        let deck_h = aspect_ratio.height();
        let sx = target_w as f32 / deck_w;
        let sy = target_h as f32 / deck_h;

        // 1. Background
        if transparent_background {
            canvas.clear(Color::TRANSPARENT);
        } else {
            match slide.background_override {
                Some(Background::Solid(c)) => canvas.clear(c),
                Some(Background::Gradient(top, bottom)) => {
                    fill_vertical_gradient(&mut canvas, target_w, target_h, top, bottom);
                }
                None => canvas.clear(theme.palette.background),
            }

            // 2. Master chrome (top accent ribbon, subtle card accents, styled slide number)
            if theme.show_master_chrome {
                render_master_chrome_with_ctx(
                    &mut canvas,
                    theme,
                    slide.id,
                    target_w,
                    target_h,
                    sx,
                    sy,
                    &mut ctx,
                );
            }
        }
    }

    let deck_w = aspect_ratio.width();
    let deck_h = aspect_ratio.height();
    let sx = target_w as f32 / deck_w;
    let sy = target_h as f32 / deck_h;
    let dst = &mut buffer[..needed];

    // 3. Elements with intra-slide builds
    if slide.builds.is_empty() {
        for (elem_idx, elem) in slide.elements.iter().enumerate() {
            draw_elem_with_meta(
                slide, elem_idx, elem, theme, sx, sy, dst, target_w, target_h, needed, &mut ctx,
            );
        }
        return;
    }

    // Determine which build steps are simultaneously animating when WithPrevious chains exist.
    let active_range_end = if active_build_progress.is_some() && completed_builds < slide.builds.len() {
        let mut end = completed_builds + 1;
        while end < slide.builds.len()
            && matches!(slide.builds[end].trigger, crate::animation::BuildTrigger::WithPrevious)
        {
            end += 1;
        }
        end
    } else {
        completed_builds
    };

    // Pre-index all build steps in a single O(B) pass instead of O(E * P * B) scans.
    #[derive(Clone, Copy)]
    struct ElemBuildInfo {
        has_whole: bool,
        visible_after_completed: bool,
        active_whole_idx: Option<usize>,
        has_any_para_step: bool,
    }
    let n_elems = slide.elements.len();
    let mut build_info = vec![
        ElemBuildInfo {
            has_whole: false,
            visible_after_completed: false,
            active_whole_idx: None,
            has_any_para_step: false,
        };
        n_elems
    ];
    for (step_k, step) in slide.builds.iter().enumerate() {
        if step.element_index >= n_elems {
            continue;
        }
        let info = &mut build_info[step.element_index];
        if step.paragraph_index.is_some() {
            info.has_any_para_step = true;
            continue;
        }
        if !info.has_whole {
            info.has_whole = true;
            // Elements whose first whole build is a build-out start visible on slide entry.
            info.visible_after_completed = step.effect.is_build_out();
        }
        if step_k < completed_builds {
            info.visible_after_completed = !step.effect.is_build_out();
        } else if active_build_progress.is_some() && step_k < active_range_end {
            info.active_whole_idx = Some(step_k);
        }
    }

    for (elem_idx, elem) in slide.elements.iter().enumerate() {
        let info = build_info[elem_idx];

        if info.has_whole {
            if let (Some(step_k), Some(progress)) = (info.active_whole_idx, active_build_progress) {
                let step = &slide.builds[step_k];
                render_element_build_animation(
                    elem,
                    None,
                    step.effect,
                    progress,
                    theme,
                    sx,
                    sy,
                    dst,
                    target_w,
                    target_h,
                    &mut ctx,
                );
            } else if info.visible_after_completed {
                draw_elem_with_meta(
                    slide, elem_idx, elem, theme, sx, sy, dst, target_w, target_h, needed, &mut ctx,
                );
            }
        } else if let SlideElement::TextBox(tb) = elem {
            if info.has_any_para_step {
                let n_paras = tb.paragraphs.len();
                let mut para_vis = vec![true; n_paras];
                let mut para_seen = vec![false; n_paras];
                for (k, s) in slide.builds.iter().enumerate() {
                    if s.element_index != elem_idx {
                        continue;
                    }
                    if let Some(p_idx) = s.paragraph_index {
                        if p_idx < n_paras && !para_seen[p_idx] {
                            para_seen[p_idx] = true;
                            para_vis[p_idx] = if k < completed_builds {
                                !s.effect.is_build_out()
                            } else if k < active_range_end {
                                active_build_progress.is_none() && s.effect.is_build_out()
                            } else {
                                s.effect.is_build_out()
                            };
                        }
                    }
                }
                let para_filter = |p_idx: usize| -> bool {
                    para_vis.get(p_idx).copied().unwrap_or(true)
                };

                let rect = scale_rect(tb.bounds, sx, sy);
                if let Some(bg) = tb.background {
                    if let Some(mut c) = Canvas::new(dst, target_w, target_h) {
                        c.fill_round_rect(rect, 8.0 * sx, bg);
                    }
                }
                render_text_box_with_ctx(
                    tb,
                    rect,
                    theme,
                    sx,
                    sy,
                    dst,
                    target_w,
                    target_h,
                    Some(&para_filter),
                    &mut ctx,
                );

                if let Some(progress) = active_build_progress {
                    for k in completed_builds..active_range_end {
                        if let Some(active_step) = slide.builds.get(k) {
                            if active_step.element_index == elem_idx {
                                if let Some(active_p_idx) = active_step.paragraph_index {
                                    let single_p_filter = move |p_idx: usize| p_idx == active_p_idx;
                                    render_element_build_animation(
                                        elem,
                                        Some(&single_p_filter),
                                        active_step.effect,
                                        progress,
                                        theme,
                                        sx,
                                        sy,
                                        dst,
                                        target_w,
                                        target_h,
                                        &mut ctx,
                                    );
                                }
                            }
                        }
                    }
                }
            } else {
                draw_elem_with_meta(
                    slide, elem_idx, elem, theme, sx, sy, dst, target_w, target_h, needed, &mut ctx,
                );
            }
        } else {
            draw_elem_with_meta(
                slide, elem_idx, elem, theme, sx, sy, dst, target_w, target_h, needed, &mut ctx,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_single_element_with_ctx(
    elem: &SlideElement,
    override_bounds: Option<Rect>,
    para_filter: Option<&dyn Fn(usize) -> bool>,
    theme: &Theme,
    sx: f32,
    sy: f32,
    canvas: &mut Canvas<'_>,
    target_w: u32,
    target_h: u32,
    ctx: &mut RenderContext,
) {
    let rect = override_bounds.unwrap_or_else(|| scale_rect(elem.bounds(), sx, sy));
    match elem {
        SlideElement::Shape(s) => match s.kind {
            ShapeKind::Rect => {
                if let Some(fill) = s.fill {
                    canvas.fill_rect(rect, fill);
                }
                if let Some(st) = s.stroke {
                    canvas.stroke_round_rect(rect, 0.0, st.width * sx, st.color);
                }
            }
            ShapeKind::RoundedRect { radius } => {
                let r = radius * sx;
                if let Some(fill) = s.fill {
                    canvas.fill_round_rect(rect, r, fill);
                }
                if let Some(st) = s.stroke {
                    canvas.stroke_round_rect(rect, r, st.width * sx, st.color);
                }
            }
            ShapeKind::Ellipse => {
                let cx = rect.x + rect.w / 2.0;
                let cy = rect.y + rect.h / 2.0;
                let r = (rect.w.min(rect.h) / 2.0).max(1.0);
                if let Some(fill) = s.fill {
                    canvas.fill_circle(cx, cy, r, fill);
                }
                if let Some(st) = s.stroke {
                    canvas.stroke_circle(cx, cy, r, st.width * sx, st.color);
                }
            }
            ShapeKind::Line => {
                if let Some(st) = s.stroke {
                    let x0 = rect.x;
                    let y0 = rect.y;
                    let x1 = rect.right();
                    let y1 = rect.bottom();
                    canvas.line(x0, y0, x1, y1, st.width * sx, st.color);
                }
            }
            ShapeKind::Arrow => {
                if let Some(st) = s.stroke {
                    let x0 = rect.x;
                    let y0 = rect.y + rect.h / 2.0;
                    let x1 = rect.right();
                    let y1 = rect.y + rect.h / 2.0;
                    canvas.line(x0, y0, x1, y1, st.width * sx, st.color);
                    let head_len = (rect.h * 0.4).max(6.0);
                    canvas.line(x1, y1, x1 - head_len, y1 - head_len, st.width * sx, st.color);
                    canvas.line(x1, y1, x1 - head_len, y1 + head_len, st.width * sx, st.color);
                }
            }
        },
        SlideElement::TextBox(tb) => {
            if let Some(bg) = tb.background {
                canvas.fill_round_rect(rect, 8.0 * sx, bg);
            }
            render_text_box_with_ctx(
                tb,
                rect,
                theme,
                sx,
                sy,
                canvas.pixels_mut(),
                target_w,
                target_h,
                para_filter,
                ctx,
            );
        }
        SlideElement::Image(img) => {
            render_image(img, rect, canvas.pixels_mut(), target_w, target_h);
        }
        SlideElement::Table(t) => {
            render_table_with_ctx(
                t,
                rect,
                theme,
                sx,
                sy,
                canvas.pixels_mut(),
                target_w,
                target_h,
                ctx,
            );
        }
        SlideElement::Code(c) => {
            render_code_block_with_ctx(
                c,
                rect,
                theme,
                sx,
                sy,
                canvas.pixels_mut(),
                target_w,
                target_h,
                ctx,
            );
        }
        SlideElement::Chart(c) => {
            let pal = &theme.palette;
            let _ = ctx.ensure_sans();
            let font = ctx.sans_font.take();
            let font_id = ctx.sans_id;
            let mut painter = CanvasChart {
                canvas,
                font: font.as_ref(),
                font_id,
                scratch: &mut ctx.text_scratch,
                target_w,
                target_h,
            };
            crate::chart::paint_chart(
                c,
                rect,
                sy,
                (pal.primary_accent, pal.secondary_accent),
                pal.foreground,
                pal.background,
                &mut painter,
            );
            ctx.sans_font = font;
        }
    }
}

/// Charts drawn on the slide canvas.
struct CanvasChart<'a, 'b, 'c, F> {
    canvas: &'a mut Canvas<'b>,
    font: Option<&'c F>,
    font_id: u64,
    scratch: &'a mut TextScratch,
    target_w: u32,
    target_h: u32,
}

impl<'f, 'a, 'b, 'c> crate::chart::ChartPainter for CanvasChart<'a, 'b, 'c, Font<'f>> {
    fn rect(&mut self, r: Rect, c: Color) {
        self.canvas.fill_rect(r, c);
    }
    fn poly(&mut self, pts: &[(f32, f32)], c: Color) {
        let mut pb = sex_canvas::tiny_skia::PathBuilder::new();
        for (i, (x, y)) in pts.iter().enumerate() {
            if i == 0 {
                pb.move_to(*x, *y)
            } else {
                pb.line_to(*x, *y)
            }
        }
        pb.close();
        if let Some(path) = pb.finish() {
            self.canvas.fill_path(&path, c);
        }
    }
    fn line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, w: f32, c: Color) {
        self.canvas.line(x0, y0, x1, y1, w, c);
    }
    fn dot(&mut self, x: f32, y: f32, r: f32, c: Color) {
        self.canvas.fill_circle(x, y, r, c);
    }
    fn text(&mut self, s: &str, x: f32, y: f32, size: f32, c: Color, bold: bool) {
        if let Some(font) = self.font {
            let (w, h) = (self.target_w, self.target_h);
            draw_text_run_with_scratch(
                font,
                self.font_id,
                s,
                size.max(6.0),
                x,
                y,
                c,
                bold,
                false,
                self.canvas.pixels_mut(),
                w,
                h,
                self.scratch,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_element_build_animation(
    elem: &SlideElement,
    para_filter: Option<&dyn Fn(usize) -> bool>,
    effect: BuildEffect,
    progress: f32,
    theme: &Theme,
    sx: f32,
    sy: f32,
    dst_buf: &mut [u32],
    w: u32,
    h: u32,
    ctx: &mut RenderContext,
) {
    let t = progress.clamp(0.0, 1.0);
    let ease = 1.0 - (1.0 - t) * (1.0 - t) * (1.0 - t);

    let len = (w * h) as usize;
    if effect == BuildEffect::Appear && t <= 0.0 {
        return;
    }

    let mut scratch = core::mem::take(&mut ctx.elem_scratch);
    if scratch.len() < len {
        scratch.resize(len, 0);
    }
    scratch[..len].fill(0);

    {
        let mut canvas = match Canvas::new(&mut scratch[..len], w, h) {
            Some(c) => c,
            None => {
                ctx.elem_scratch = scratch;
                return;
            }
        };

        let orig_bounds = elem.bounds();
        let scaled_bounds = scale_rect(orig_bounds, sx, sy);

        match effect {
            BuildEffect::Appear => {
                render_single_element_with_ctx(
                    elem,
                    None,
                    para_filter,
                    theme,
                    sx,
                    sy,
                    &mut canvas,
                    w,
                    h,
                    ctx,
                );
            }
            BuildEffect::Fade | BuildEffect::DissolveIn | BuildEffect::Wipe | BuildEffect::WipeRight
            | BuildEffect::Disappear | BuildEffect::FadeOut => {
                render_single_element_with_ctx(
                    elem,
                    None,
                    para_filter,
                    theme,
                    sx,
                    sy,
                    &mut canvas,
                    w,
                    h,
                    ctx,
                );
            }
            BuildEffect::FlyIn | BuildEffect::FlyInLeft => {
                let offset_x = (scaled_bounds.right().max(250.0 * sx)) * (1.0 - ease);
                let translated = Rect::new(
                    scaled_bounds.x - offset_x,
                    scaled_bounds.y,
                    scaled_bounds.w,
                    scaled_bounds.h,
                );
                render_single_element_with_ctx(
                    elem,
                    Some(translated),
                    para_filter,
                    theme,
                    sx,
                    sy,
                    &mut canvas,
                    w,
                    h,
                    ctx,
                );
            }
            BuildEffect::FlyInBottom => {
                let offset_y = ((h as f32 - scaled_bounds.y).max(180.0 * sy)) * (1.0 - ease);
                let translated = Rect::new(
                    scaled_bounds.x,
                    scaled_bounds.y + offset_y,
                    scaled_bounds.w,
                    scaled_bounds.h,
                );
                render_single_element_with_ctx(
                    elem,
                    Some(translated),
                    para_filter,
                    theme,
                    sx,
                    sy,
                    &mut canvas,
                    w,
                    h,
                    ctx,
                );
            }
            BuildEffect::Scale | BuildEffect::PopScale => {
                let s = 0.35 + 0.65 * ease;
                let cx = scaled_bounds.x + scaled_bounds.w * 0.5;
                let cy = scaled_bounds.y + scaled_bounds.h * 0.5;
                let new_w = scaled_bounds.w * s;
                let new_h = scaled_bounds.h * s;
                let scaled_rect = Rect::new(cx - new_w * 0.5, cy - new_h * 0.5, new_w, new_h);
                render_single_element_with_ctx(
                    elem,
                    Some(scaled_rect),
                    para_filter,
                    theme,
                    sx * s,
                    sy * s,
                    &mut canvas,
                    w,
                    h,
                    ctx,
                );
            }
        }
    }

    let orig_bounds = elem.bounds();
    let scaled_bounds = scale_rect(orig_bounds, sx, sy);

    match effect {
        BuildEffect::Appear => {
            blend_buffer_over_alpha(&scratch[..len], dst_buf, 1.0, None, w, h);
        }
        BuildEffect::Fade | BuildEffect::DissolveIn | BuildEffect::FlyIn | BuildEffect::FlyInLeft
        | BuildEffect::FlyInBottom | BuildEffect::Scale | BuildEffect::PopScale => {
            blend_buffer_over_alpha(&scratch[..len], dst_buf, ease, None, w, h);
        }
        BuildEffect::Wipe | BuildEffect::WipeRight => {
            let clip_x = scaled_bounds.x + scaled_bounds.w * ease;
            blend_buffer_over_alpha(&scratch[..len], dst_buf, 1.0, Some(clip_x), w, h);
        }
        BuildEffect::Disappear | BuildEffect::FadeOut => {
            let alpha = if effect == BuildEffect::Disappear && t >= 1.0 {
                0.0
            } else {
                1.0 - ease
            };
            blend_buffer_over_alpha(&scratch[..len], dst_buf, alpha, None, w, h);
        }
    }

    ctx.elem_scratch = scratch;
}

pub(crate) fn blend_buffer_over_alpha(
    src_buf: &[u32],
    dst_buf: &mut [u32],
    opacity: f32,
    clip_x_max: Option<f32>,
    w: u32,
    _h: u32,
) {
    let opacity = opacity.clamp(0.0, 1.0);
    if opacity <= 0.0 || w == 0 {
        return;
    }
    let alpha_mul = (opacity * 255.0 + 0.5) as u32;
    if alpha_mul == 0 {
        return;
    }

    let len = src_buf.len().min(dst_buf.len());
    let w_usize = w as usize;

    if let Some(clip_x) = clip_x_max {
        // Hoist horizontal clip outside pixel loop (eliminates per-pixel `i % w` division).
        let x_limit = if clip_x <= 0.0 {
            0
        } else {
            let c_int = libm::ceilf(clip_x) as usize;
            c_int.min(w_usize)
        };
        if x_limit == 0 {
            return;
        }
        let rows = len / w_usize;
        for y in 0..rows {
            let row = y * w_usize;
            blend_span_alpha(
                &src_buf[row..row + x_limit],
                &mut dst_buf[row..row + x_limit],
                alpha_mul,
            );
        }
        let rem_start = rows * w_usize;
        if rem_start < len {
            let rem_limit = (len - rem_start).min(x_limit);
            blend_span_alpha(
                &src_buf[rem_start..rem_start + rem_limit],
                &mut dst_buf[rem_start..rem_start + rem_limit],
                alpha_mul,
            );
        }
    } else {
        blend_span_alpha(&src_buf[..len], &mut dst_buf[..len], alpha_mul);
    }
}

#[inline]
fn blend_span_alpha(src_span: &[u32], dst_span: &mut [u32], alpha_mul: u32) {
    let n = src_span.len().min(dst_span.len());
    let src_s = &src_span[..n];
    let dst_s = &mut dst_span[..n];

    if alpha_mul == 255 {
        let mut i = 0;
        while i + 8 <= n {
            let any = (src_s[i]
                | src_s[i + 1]
                | src_s[i + 2]
                | src_s[i + 3]
                | src_s[i + 4]
                | src_s[i + 5]
                | src_s[i + 6]
                | src_s[i + 7])
                >> 24;
            if any == 0 {
                i += 8;
                continue;
            }
            for k in 0..8 {
                let src = src_s[i + k];
                if (src >> 24) != 0 {
                    dst_s[i + k] = blend_over_fast(src, dst_s[i + k]);
                }
            }
            i += 8;
        }
        while i < n {
            let src = src_s[i];
            if (src >> 24) != 0 {
                dst_s[i] = blend_over_fast(src, dst_s[i]);
            }
            i += 1;
        }
        return;
    }

    let mut i = 0;
    while i + 8 <= n {
        let any = (src_s[i]
            | src_s[i + 1]
            | src_s[i + 2]
            | src_s[i + 3]
            | src_s[i + 4]
            | src_s[i + 5]
            | src_s[i + 6]
            | src_s[i + 7])
            >> 24;
        if any == 0 {
            i += 8;
            continue;
        }
        for k in 0..8 {
            let src = src_s[i + k];
            let sa = src >> 24;
            if sa != 0 {
                blend_alpha_pixel_fast(&mut dst_s[i + k], src, sa, alpha_mul);
            }
        }
        i += 8;
    }
    while i < n {
        let src = src_s[i];
        let sa = src >> 24;
        if sa != 0 {
            blend_alpha_pixel_fast(&mut dst_s[i], src, sa, alpha_mul);
        }
        i += 1;
    }
}

#[inline(always)]
pub(crate) fn blend_alpha_pixel_fast(dst_slot: &mut u32, src: u32, sa: u32, alpha_mul: u32) {
    if alpha_mul == 255 {
        *dst_slot = blend_over_fast(src, *dst_slot);
        return;
    }
    let eff_a = div_255_round(sa * alpha_mul).min(255);
    if eff_a == 0 {
        return;
    }
    let s_rb = src & 0x00FF_00FF;
    let s_ag = (src >> 8) & 0x00FF_00FF;
    let rb_y = s_rb * alpha_mul + 0x007F_007F;
    let ag_y = s_ag * alpha_mul + 0x007F_007F;
    let rb_s = ((rb_y + 0x0001_0001 + ((rb_y >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let g_s = (((ag_y + 0x0001_0001 + ((ag_y >> 8) & 0x00FF_00FF)) >> 8) & 0xFF) << 8;
    let scaled_src = (eff_a << 24) | g_s | rb_s;
    *dst_slot = blend_over_fast(scaled_src, *dst_slot);
}

pub(crate) fn scale_rect(r: Rect, sx: f32, sy: f32) -> Rect {
    Rect::new(r.x * sx, r.y * sy, r.w * sx, r.h * sy)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_text_box_with_ctx(
    tb: &TextBox,
    bounds: Rect,
    theme: &Theme,
    sx: f32,
    sy: f32,
    pixels: &mut [u32],
    target_w: u32,
    target_h: u32,
    para_filter: Option<&dyn Fn(usize) -> bool>,
    ctx: &mut RenderContext,
) {
    if !ctx.ensure_sans() || !ctx.ensure_mono() {
        return;
    }

    let mut cursor_y = bounds.y + tb.padding * sy;

    for (p_idx, paragraph) in tb.paragraphs.iter().enumerate() {
        if cursor_y >= bounds.bottom() {
            break;
        }

        let first_fs = paragraph.runs.first().map(|r| r.font_size).unwrap_or(24.0);
        let line_max_h = (first_fs * sy * paragraph.line_spacing).max(24.0 * sy);

        if let Some(ref filter) = para_filter {
            if !filter(p_idx) {
                cursor_y += line_max_h;
                continue;
            }
        }

        let default_color = theme.palette.foreground;
        let indent = (paragraph.bullet_level as f32 * 28.0) * sx;
        let start_x = bounds.x + tb.padding * sx + indent;

        // Render bullet symbol if level > 0
        if paragraph.bullet_level > 0 {
            let bullet_r = 3.5 * sx;
            let bullet_cx = start_x - 14.0 * sx;
            let bullet_cy = cursor_y + 12.0 * sy;
            fill_small_circle(pixels, target_w, target_h, bullet_cx, bullet_cy, bullet_r, default_color);
        }

        // Measure & draw runs
        let mut line_x = start_x;
        let mut line_max_h = 24.0 * sy;

        for run in &paragraph.runs {
            let (font, font_id) = if run.mono {
                (ctx.mono_font.as_ref().unwrap(), ctx.mono_id)
            } else {
                (ctx.sans_font.as_ref().unwrap(), ctx.sans_id)
            };
            let run_color = run.color.unwrap_or(default_color);
            let scaled_font_sz = (run.font_size * sy).max(8.0);
            line_max_h = line_max_h.max(scaled_font_sz * paragraph.line_spacing);

            let advance = draw_text_run_with_scratch(
                font,
                font_id,
                &run.text,
                scaled_font_sz,
                line_x,
                cursor_y + scaled_font_sz * 0.85,
                run_color,
                run.bold,
                run.italic,
                pixels,
                target_w,
                target_h,
                &mut ctx.text_scratch,
            );
            line_x += advance;
        }

        cursor_y += line_max_h;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_text_run(
    font: &Font<'_>,
    text: &str,
    font_size_px: f32,
    start_x: f32,
    baseline_y: f32,
    color: Color,
    bold: bool,
    italic: bool,
    target: &mut [u32],
    target_w: u32,
    target_h: u32,
) -> f32 {
    let font_id = font_fingerprint(font);
    let mut scratch = TextScratch::new();
    draw_text_run_with_scratch(
        font,
        font_id,
        text,
        font_size_px,
        start_x,
        baseline_y,
        color,
        bold,
        italic,
        target,
        target_w,
        target_h,
        &mut scratch,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_text_run_with_scratch(
    font: &Font<'_>,
    font_id: u64,
    text: &str,
    font_size_px: f32,
    start_x: f32,
    baseline_y: f32,
    color: Color,
    bold: bool,
    italic: bool,
    target: &mut [u32],
    target_w: u32,
    target_h: u32,
    scratch: &mut TextScratch,
) -> f32 {
    if text.is_empty() {
        return 0.0;
    }
    let font_size_px = if font_size_px.is_finite() {
        font_size_px.clamp(4.0, 256.0)
    } else {
        16.0
    };
    let size_arg = (font_size_px * 64.0) as u32;
    let mut cur_x = start_x;
    let mut prev_glyph = None;

    let glyph_box_w = (font_size_px * 1.5).max(12.0) as usize;
    let glyph_box_h = glyph_box_w;
    let out_len = glyph_box_w * glyph_box_h;

    let asc_256 = font.ascender(size_arg);
    let dst_origin_y = (baseline_y - (asc_256 as f32 / 256.0)) as i32;

    for ch in text.chars() {
        let scalar = ch as u32;
        let (k0_scalar, k1_scalar) = pack_glyph_key(font_id, 0, scalar, true, size_arg, glyph_box_w);

        // Fast path: scalar cache hit for primary font (L1 zero-atomic / zero-copy, or L2).
        if let Some((meta, bytes_ref)) = lookup_glyph_ref(k0_scalar, k1_scalar, out_len, scratch) {
            if let Some(prev) = prev_glyph {
                let kern = cached_kerning_with_scratch(font_id, font, prev, meta.glyph, size_arg, scratch);
                cur_x += kern as f32 / 256.0;
            }
            prev_glyph = Some(meta.glyph);

            if meta.drawn && meta.bbox_w > 0 && meta.bbox_h > 0 {
                let dst_origin_x = cur_x as i32;
                let bytes = scratch.glyph_slice(bytes_ref);
                blit_tight_glyph(
                    bytes,
                    meta.min_x,
                    meta.min_y,
                    meta.bbox_w,
                    meta.bbox_h,
                    glyph_box_h,
                    dst_origin_x,
                    dst_origin_y,
                    color,
                    bold,
                    italic,
                    target,
                    target_w,
                    target_h,
                );
            }
            cur_x += meta.adv as f32 / 256.0;
            continue;
        }

        // Slow path: resolve glyph + face from primary or fallback stack.
        let primary_glyph = font.glyph(scalar);
        let (gf, glyph, gn) = match primary_glyph {
            Some(g) => (font, g, 0u8),
            None => match sex_font::stack::pick(font, ch, false) {
                Some(g) => g,
                None => {
                    cur_x += font_size_px * 0.5;
                    continue;
                }
            },
        };

        if let (Some(prev), 0) = (prev_glyph, gn) {
            let kern = cached_kerning_with_scratch(font_id, gf, prev, glyph, size_arg, scratch);
            cur_x += kern as f32 / 256.0;
        }
        prev_glyph = (gn == 0).then_some(glyph);

        let is_primary_scalar = gn == 0 && primary_glyph.is_some();
        let (cache_k0, cache_k1) = if is_primary_scalar {
            (k0_scalar, k1_scalar)
        } else {
            pack_glyph_key(font_id, gn, glyph.0 as u32, false, size_arg, glyph_box_w)
        };

        // Check glyph-ID cache for fallback or shared glyphs.
        if !is_primary_scalar {
            if let Some((meta, bytes_ref)) = lookup_glyph_ref(cache_k0, cache_k1, out_len, scratch) {
                if meta.drawn && meta.bbox_w > 0 && meta.bbox_h > 0 {
                    let dst_origin_x = cur_x as i32;
                    let bytes = scratch.glyph_slice(bytes_ref);
                    blit_tight_glyph(
                        bytes,
                        meta.min_x,
                        meta.min_y,
                        meta.bbox_w,
                        meta.bbox_h,
                        glyph_box_h,
                        dst_origin_x,
                        dst_origin_y,
                        color,
                        bold,
                        italic,
                        target,
                        target_w,
                        target_h,
                    );
                }
                cur_x += meta.adv as f32 / 256.0;
                continue;
            }
        }

        // Rasterize glyph into reusable scratch buffers.
        let acc_len = scratch_len(glyph_box_w, glyph_box_h);
        scratch.ensure_raster(acc_len, out_len);
        scratch.out[..out_len].fill(0);

        let drawn = gf.draw(
            glyph,
            size_arg,
            0,
            asc_256,
            glyph_box_w,
            glyph_box_h,
            &mut scratch.acc[..acc_len],
            &mut scratch.out[..out_len],
        );
        let adv = gf.advance(glyph, size_arg);

        if drawn {
            let (min_x, min_y, bbox_w, bbox_h) =
                pack_tight_bbox(&scratch.out[..out_len], glyph_box_w, glyph_box_h, &mut scratch.glyph_buf);
            let meta = CachedGlyphMeta {
                glyph,
                gn,
                adv,
                drawn: true,
                min_x,
                min_y,
                bbox_w,
                bbox_h,
            };
            let nbytes = bbox_w * bbox_h;
            insert_glyph(cache_k0, cache_k1, meta, &scratch.glyph_buf[..nbytes]);
            if nbytes > 0 {
                let dst_origin_x = cur_x as i32;
                blit_tight_glyph(
                    &scratch.glyph_buf[..nbytes],
                    min_x,
                    min_y,
                    bbox_w,
                    bbox_h,
                    glyph_box_h,
                    dst_origin_x,
                    dst_origin_y,
                    color,
                    bold,
                    italic,
                    target,
                    target_w,
                    target_h,
                );
                // Copy into L1 after blitting (zero extra copy when reusing glyph_buf).
                let tmp_len = nbytes;
                let l1_copy = core::mem::take(&mut scratch.glyph_buf);
                scratch.insert_l1(cache_k0, cache_k1, meta, &l1_copy[..tmp_len]);
                scratch.glyph_buf = l1_copy;
            } else {
                scratch.insert_l1(cache_k0, cache_k1, meta, &[]);
            }
        } else {
            let meta = CachedGlyphMeta {
                glyph,
                gn,
                adv,
                drawn: false,
                min_x: 0,
                min_y: 0,
                bbox_w: 0,
                bbox_h: 0,
            };
            insert_glyph(cache_k0, cache_k1, meta, &[]);
            scratch.insert_l1(cache_k0, cache_k1, meta, &[]);
        }

        cur_x += adv as f32 / 256.0;
    }

    cur_x - start_x
}

#[inline]
fn pack_tight_bbox(
    out: &[u8],
    box_w: usize,
    box_h: usize,
    glyph_buf: &mut Vec<u8>,
) -> (usize, usize, usize, usize) {
    let mut min_x = box_w;
    let mut min_y = box_h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;

    for gy in 0..box_h {
        let row = &out[gy * box_w..gy * box_w + box_w];
        // Fast check if entire row is zero using 8-byte chunks.
        let mut row_has_ink = false;
        let mut chunks = row.chunks_exact(8);
        for c in chunks.by_ref() {
            if u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) != 0 {
                row_has_ink = true;
                break;
            }
        }
        if !row_has_ink {
            for &b in chunks.remainder() {
                if b != 0 {
                    row_has_ink = true;
                    break;
                }
            }
        }
        if !row_has_ink {
            continue;
        }
        if gy < min_y {
            min_y = gy;
        }
        max_y = gy;
        let first = row.iter().position(|&b| b != 0).unwrap();
        let last = row.iter().rposition(|&b| b != 0).unwrap();
        if first < min_x {
            min_x = first;
        }
        if last > max_x {
            max_x = last;
        }
    }

    if min_x > max_x || min_y > max_y {
        return (0, 0, 0, 0);
    }

    let bbox_w = max_x - min_x + 1;
    let bbox_h = max_y - min_y + 1;
    let needed = bbox_w * bbox_h;
    if glyph_buf.len() < needed {
        glyph_buf.resize(needed, 0);
    }
    for ly in 0..bbox_h {
        let src_off = (min_y + ly) * box_w + min_x;
        let dst_off = ly * bbox_w;
        glyph_buf[dst_off..dst_off + bbox_w].copy_from_slice(&out[src_off..src_off + bbox_w]);
    }
    (min_x, min_y, bbox_w, bbox_h)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn blit_tight_glyph(
    glyph_buf: &[u8],
    min_x: usize,
    min_y: usize,
    bbox_w: usize,
    bbox_h: usize,
    glyph_box_h: usize,
    dst_origin_x: i32,
    dst_origin_y: i32,
    color: Color,
    bold: bool,
    italic: bool,
    target: &mut [u32],
    target_w: u32,
    target_h: u32,
) {
    if bbox_w == 0 || bbox_h == 0 {
        return;
    }
    let tw = target_w as usize;
    let th_i64 = target_h as i64;
    let tw_i64 = target_w as i64;
    let origin_x_i64 = dst_origin_x as i64;
    let origin_y_i64 = dst_origin_y as i64;
    let color_a = color.a() as u32;
    if color_a == 0 {
        return;
    }
    let opaque_word = color.premultiplied();
    let c_rb = color.0 & 0x00FF_00FF;
    let c_g = (color.0 >> 8) & 0xFF;

    let base_y = origin_y_i64 + min_y as i64;
    let gy_start = if base_y < 0 {
        ((-base_y).min(bbox_h as i64)) as usize
    } else {
        0
    };
    let gy_end = ((th_i64 - base_y).max(0).min(bbox_h as i64)) as usize;
    if gy_start >= gy_end {
        return;
    }

    if !italic {
        let base_x = origin_x_i64 + min_x as i64;
        if !bold {
            let gx_start = if base_x < 0 {
                ((-base_x).min(bbox_w as i64)) as usize
            } else {
                0
            };
            let gx_end = ((tw_i64 - base_x).max(0).min(bbox_w as i64)) as usize;
            if gx_start >= gx_end {
                return;
            }
            let dst_x0 = (base_x + gx_start as i64) as usize;
            let span_len = gx_end - gx_start;
            if color_a == 255 {
                for ly in gy_start..gy_end {
                    let dy = (base_y + ly as i64) as usize;
                    let row_off = dy * tw + dst_x0;
                    let src_slice = &glyph_buf[ly * bbox_w + gx_start..ly * bbox_w + gx_end];
                    let dst_slice = &mut target[row_off..row_off + span_len];
                    for (&cov, dst_px) in src_slice.iter().zip(dst_slice.iter_mut()) {
                        if cov != 0 {
                            blend_cov_opaque_color(dst_px, cov, opaque_word, c_rb, c_g);
                        }
                    }
                }
            } else {
                for ly in gy_start..gy_end {
                    let dy = (base_y + ly as i64) as usize;
                    let row_off = dy * tw + dst_x0;
                    let src_slice = &glyph_buf[ly * bbox_w + gx_start..ly * bbox_w + gx_end];
                    let dst_slice = &mut target[row_off..row_off + span_len];
                    for (&cov, dst_px) in src_slice.iter().zip(dst_slice.iter_mut()) {
                        if cov != 0 {
                            blend_cov_pixel_slot(dst_px, cov, color_a, opaque_word, c_rb, c_g);
                        }
                    }
                }
            }
        } else {
            // Bold stamps (dx) and (dx + 1): i64 clipping prevents overflow at i32::MIN/MAX.
            let gx_start = if base_x + 1 < 0 {
                ((-(base_x + 1)).min(bbox_w as i64)) as usize
            } else {
                0
            };
            let gx_end = ((tw_i64 - base_x).max(0).min(bbox_w as i64)) as usize;
            if gx_start >= gx_end {
                return;
            }
            for ly in gy_start..gy_end {
                let dy = (base_y + ly as i64) as usize;
                let row_off = dy * tw;
                let src_row = &glyph_buf[ly * bbox_w..ly * bbox_w + bbox_w];
                let dst_row = &mut target[row_off..row_off + tw];
                for lx in gx_start..gx_end {
                    let cov = src_row[lx];
                    if cov != 0 {
                        let dx = base_x + lx as i64;
                        if dx >= 0 && dx < tw_i64 {
                            blend_cov_pixel(dst_row, dx as usize, cov, color_a, opaque_word, c_rb, c_g);
                        }
                        let dx1 = dx + 1;
                        if dx1 >= 0 && dx1 < tw_i64 {
                            blend_cov_pixel(dst_row, dx1 as usize, cov, color_a, opaque_word, c_rb, c_g);
                        }
                    }
                }
            }
        }
    } else {
        for ly in gy_start..gy_end {
            let gy = min_y + ly;
            let dy = (origin_y_i64 + gy as i64) as usize;
            let row_off = dy * tw;
            let shear = (glyph_box_h as i64 - gy as i64) / 4;
            let base_x = origin_x_i64 + min_x as i64 + shear;
            let src_row = &glyph_buf[ly * bbox_w..ly * bbox_w + bbox_w];
            let dst_row = &mut target[row_off..row_off + tw];
            for (lx, &cov) in src_row.iter().enumerate() {
                if cov != 0 {
                    let dx = base_x + lx as i64;
                    if dx >= 0 && dx < tw_i64 {
                        blend_cov_pixel(dst_row, dx as usize, cov, color_a, opaque_word, c_rb, c_g);
                    }
                    if bold {
                        let dx1 = dx + 1;
                        if dx1 >= 0 && dx1 < tw_i64 {
                            blend_cov_pixel(dst_row, dx1 as usize, cov, color_a, opaque_word, c_rb, c_g);
                        }
                    }
                }
            }
        }
    }
}

/// Bit-exact branchless SWAR coverage blend for opaque text colors (`color_a == 255`, `cov > 0`).
#[inline(always)]
fn blend_cov_opaque_color(dst_slot: &mut u32, cov: u8, opaque_word: u32, c_rb: u32, c_g: u32) {
    if cov == 255 {
        *dst_slot = opaque_word;
        return;
    }
    let eff_a = cov as u32;
    let rb_y = c_rb * eff_a + 0x007F_007F;
    let rb_p = ((rb_y + 0x0001_0001 + ((rb_y >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let g_p = div_255_round(c_g * eff_a);
    let inv = 255 - eff_a;
    let dst = *dst_slot;
    let d_rb = dst & 0x00FF_00FF;
    let d_ag = (dst >> 8) & 0x00FF_00FF;
    let drb_y = d_rb * inv + 0x007F_007F;
    let dag_y = d_ag * inv + 0x007F_007F;
    let rb_term = ((drb_y + 0x0001_0001 + ((drb_y >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let ag_term = ((dag_y + 0x0001_0001 + ((dag_y >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let out_rb = rb_p + rb_term;
    let out_ag = ((eff_a << 16) | g_p) + ag_term;
    *dst_slot = (out_ag << 8) | out_rb;
}

#[inline(always)]
fn blend_cov_pixel_slot(
    dst_slot: &mut u32,
    cov: u8,
    color_a: u32,
    opaque_word: u32,
    c_rb: u32,
    c_g: u32,
) {
    let eff_a = if color_a == 255 {
        cov as u32
    } else {
        div_255_round(color_a * cov as u32)
    };
    if eff_a == 0 {
        return;
    }
    if eff_a == 255 {
        *dst_slot = opaque_word;
        return;
    }
    let rb_y = c_rb * eff_a + 0x007F_007F;
    let rb_p = ((rb_y + 0x0001_0001 + ((rb_y >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let g_p = div_255_round(c_g * eff_a);
    let inv = 255 - eff_a;
    let dst = *dst_slot;
    let d_rb = dst & 0x00FF_00FF;
    let d_ag = (dst >> 8) & 0x00FF_00FF;
    let drb_y = d_rb * inv + 0x007F_007F;
    let dag_y = d_ag * inv + 0x007F_007F;
    let rb_term = ((drb_y + 0x0001_0001 + ((drb_y >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let ag_term = ((dag_y + 0x0001_0001 + ((dag_y >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let out_rb = rb_p + rb_term;
    let out_ag = ((eff_a << 16) | g_p) + ag_term;
    *dst_slot = (out_ag << 8) | out_rb;
}

#[inline(always)]
fn blend_cov_pixel(
    dst_row: &mut [u32],
    dx: usize,
    cov: u8,
    color_a: u32,
    opaque_word: u32,
    c_rb: u32,
    c_g: u32,
) {
    blend_cov_pixel_slot(&mut dst_row[dx], cov, color_a, opaque_word, c_rb, c_g);
}

fn fill_small_circle(target: &mut [u32], target_w: u32, target_h: u32, cx: f32, cy: f32, r: f32, color: Color) {
    let x0 = (cx - r).max(0.0) as i32;
    let x1 = ((cx + r + 1.0).min(target_w as f32)) as i32;
    let y0 = (cy - r).max(0.0) as i32;
    let y1 = ((cy + r + 1.0).min(target_h as f32)) as i32;
    let r2 = r * r;
    let word = color.premultiplied();

    for y in y0..y1 {
        let dy = y as f32 + 0.5 - cy;
        let row = y as usize * target_w as usize;
        for x in x0..x1 {
            let dx = x as f32 + 0.5 - cx;
            if dx * dx + dy * dy <= r2 {
                target[row + x as usize] = word;
            }
        }
    }
}

fn render_image(
    img: &crate::elements::ImageElement,
    bounds: Rect,
    pixels: &mut [u32],
    target_w: u32,
    target_h: u32,
) {
    render_image_with_opacity(img, bounds, 255, pixels, target_w, target_h);
}

/// Bit-exact division-free image blit with optional opacity scaling (`alpha_mul in 0..=255`).
pub(crate) fn render_image_with_opacity(
    img: &crate::elements::ImageElement,
    bounds: Rect,
    alpha_mul: u32,
    pixels: &mut [u32],
    target_w: u32,
    target_h: u32,
) {
    if alpha_mul == 0 {
        return;
    }
    let Some(ref decoded) = img.decoded else {
        return;
    };
    if decoded.width == 0 || decoded.height == 0 || bounds.w <= 0.0 || bounds.h <= 0.0 {
        return;
    }

    let dst_x = bounds.x.max(0.0) as u32;
    let dst_y = bounds.y.max(0.0) as u32;
    let dst_w = (bounds.w as u32).min(target_w.saturating_sub(dst_x)) as usize;
    let dst_h = (bounds.h as u32).min(target_h.saturating_sub(dst_y)) as usize;
    if dst_w == 0 || dst_h == 0 {
        return;
    }

    let src_w = decoded.width;
    let src_h = decoded.height;
    let tw = target_w as usize;
    let dx0 = dst_x as usize;

    // Precompute horizontal source-column LUT once per image (0 branches & 0 divisions per pixel).
    let mut sx_stack = [0u32; 4096];
    let mut sx_heap = Vec::new();
    let sx_lut: &[u32] = if src_w == dst_w {
        &[]
    } else if dst_w <= sx_stack.len() {
        for tx in 0..dst_w {
            sx_stack[tx] = ((tx * src_w) / dst_w) as u32;
        }
        &sx_stack[..dst_w]
    } else {
        sx_heap.reserve(dst_w);
        for tx in 0..dst_w {
            sx_heap.push(((tx * src_w) / dst_w) as u32);
        }
        &sx_heap
    };

    if alpha_mul == 255 {
        for ty in 0..dst_h {
            let sy = (ty * src_h) / dst_h;
            let py = dst_y as usize + ty;
            let dst_row = &mut pixels[py * tw + dx0..py * tw + dx0 + dst_w];
            let src_row = &decoded.pixels[sy * src_w..sy * src_w + src_w];

            if src_w == dst_w {
                let mut i = 0;
                while i + 4 <= dst_w {
                    let r0 = src_row[i];
                    let r1 = src_row[i + 1];
                    let r2 = src_row[i + 2];
                    let r3 = src_row[i + 3];
                    if (r0 & r1 & r2 & r3) >= 0xFF00_0000 {
                        dst_row[i] = r0;
                        dst_row[i + 1] = r1;
                        dst_row[i + 2] = r2;
                        dst_row[i + 3] = r3;
                    } else if (r0 | r1 | r2 | r3) >= 0x0100_0000 {
                        for k in 0..4 {
                            let raw = src_row[i + k];
                            let a = raw >> 24;
                            if a == 255 {
                                dst_row[i + k] = raw;
                            } else if a != 0 {
                                dst_row[i + k] = blend_over_fast(premul_argb_fast(raw), dst_row[i + k]);
                            }
                        }
                    }
                    i += 4;
                }
                while i < dst_w {
                    let raw = src_row[i];
                    let a = raw >> 24;
                    if a == 255 {
                        dst_row[i] = raw;
                    } else if a != 0 {
                        dst_row[i] = blend_over_fast(premul_argb_fast(raw), dst_row[i]);
                    }
                    i += 1;
                }
            } else {
                for (&sx_u32, dst_px) in sx_lut.iter().zip(dst_row.iter_mut()) {
                    let raw = src_row[sx_u32 as usize];
                    let a = raw >> 24;
                    if a == 255 {
                        *dst_px = raw;
                    } else if a != 0 {
                        *dst_px = blend_over_fast(premul_argb_fast(raw), *dst_px);
                    }
                }
            }
        }
    } else {
        for ty in 0..dst_h {
            let sy = (ty * src_h) / dst_h;
            let py = dst_y as usize + ty;
            let dst_row = &mut pixels[py * tw + dx0..py * tw + dx0 + dst_w];
            let src_row = &decoded.pixels[sy * src_w..sy * src_w + src_w];
            if src_w == dst_w {
                for (&raw, dst_px) in src_row.iter().zip(dst_row.iter_mut()) {
                    let a = raw >> 24;
                    if a != 0 {
                        blend_alpha_pixel_fast(dst_px, premul_argb_fast(raw), a, alpha_mul);
                    }
                }
            } else {
                for (&sx_u32, dst_px) in sx_lut.iter().zip(dst_row.iter_mut()) {
                    let raw = src_row[sx_u32 as usize];
                    let a = raw >> 24;
                    if a != 0 {
                        blend_alpha_pixel_fast(dst_px, premul_argb_fast(raw), a, alpha_mul);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_table_with_ctx(
    t: &crate::elements::TableElement,
    bounds: Rect,
    theme: &Theme,
    sx: f32,
    sy: f32,
    pixels: &mut [u32],
    target_w: u32,
    target_h: u32,
    ctx: &mut RenderContext,
) {
    if t.rows == 0 || t.cols == 0 {
        return;
    }
    let col_w = bounds.w / t.cols as f32;
    let row_h = bounds.h / t.rows as f32;

    if !ctx.ensure_sans() {
        return;
    }
    let font = ctx.sans_font.as_ref().unwrap();
    let font_id = ctx.sans_id;

    // Header background
    if t.has_header_row && t.rows > 0 {
        if let Some(header_bg) = t.header_background {
            let header_rect = Rect::new(bounds.x, bounds.y, bounds.w, row_h);
            fill_solid_rect(pixels, target_w, target_h, header_rect, header_bg);
        }
    }

    // Grid borders
    let border_color = t.border_color.premultiplied();
    for r in 0..=t.rows {
        let y = bounds.y + r as f32 * row_h;
        draw_h_line(pixels, target_w, target_h, bounds.x, bounds.right(), y, border_color);
    }
    for c in 0..=t.cols {
        let x = bounds.x + c as f32 * col_w;
        draw_v_line(pixels, target_w, target_h, bounds.y, bounds.bottom(), x, border_color);
    }

    // Cell text
    for (r, row) in t.cells.iter().enumerate() {
        for (c, cell) in row.iter().enumerate() {
            let cell_x = bounds.x + c as f32 * col_w + 8.0 * sx;
            let cell_y = bounds.y + r as f32 * row_h + row_h * 0.7;
            let cell_color = cell.text_color.unwrap_or(if r == 0 && t.has_header_row {
                Color::WHITE
            } else {
                theme.palette.foreground
            });

            draw_text_run_with_scratch(
                font,
                font_id,
                &cell.text,
                (20.0 * sy).max(8.0),
                cell_x,
                cell_y,
                cell_color,
                cell.bold || (r == 0 && t.has_header_row),
                false,
                pixels,
                target_w,
                target_h,
                &mut ctx.text_scratch,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_code_block_with_ctx(
    c: &crate::elements::CodeBlock,
    bounds: Rect,
    _theme: &Theme,
    sx: f32,
    sy: f32,
    pixels: &mut [u32],
    target_w: u32,
    target_h: u32,
    ctx: &mut RenderContext,
) {
    fill_solid_rect(pixels, target_w, target_h, bounds, c.background);

    if !ctx.ensure_mono() {
        return;
    }
    let font = ctx.mono_font.as_ref().unwrap();
    let font_id = ctx.mono_id;

    let font_sz = (c.font_size * sy).max(8.0);
    let line_h = font_sz * 1.4;
    let mut cur_y = bounds.y + 12.0 * sy + font_sz * 0.85;

    for (line_idx, line) in c.code.lines().enumerate() {
        if cur_y >= bounds.bottom() - 8.0 {
            break;
        }

        let mut start_x = bounds.x + 16.0 * sx;
        if c.show_line_numbers {
            let mut buf = StackFmt::<24>::new();
            let _ = core::fmt::write(&mut buf, format_args!("{:2} ", line_idx + 1));
            let num_w = draw_text_run_with_scratch(
                font,
                font_id,
                buf.as_str(),
                font_sz,
                start_x,
                cur_y,
                Color::rgb(0x64, 0x74, 0x8B),
                false,
                false,
                pixels,
                target_w,
                target_h,
                &mut ctx.text_scratch,
            );
            start_x += num_w + 8.0 * sx;
        }

        draw_text_run_with_scratch(
            font,
            font_id,
            line,
            font_sz,
            start_x,
            cur_y,
            c.text_color,
            false,
            false,
            pixels,
            target_w,
            target_h,
            &mut ctx.text_scratch,
        );

        cur_y += line_h;
    }
}

fn fill_solid_rect(target: &mut [u32], target_w: u32, target_h: u32, r: Rect, color: Color) {
    let x0 = (r.x.max(0.0) as u32).min(target_w) as usize;
    let y0 = (r.y.max(0.0) as u32).min(target_h) as usize;
    let x1 = ((r.right().min(target_w as f32)) as u32).min(target_w) as usize;
    let y1 = ((r.bottom().min(target_h as f32)) as u32).min(target_h) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let word = color.premultiplied();
    let tw = target_w as usize;

    for y in y0..y1 {
        let row = y * tw;
        target[row + x0..row + x1].fill(word);
    }
}

fn draw_h_line(target: &mut [u32], target_w: u32, target_h: u32, x0: f32, x1: f32, y: f32, color_word: u32) {
    let iy = y as i32;
    if iy >= 0 && iy < target_h as i32 {
        let left = (x0.max(0.0) as usize).min(target_w as usize);
        let right = (x1.max(0.0) as usize).min(target_w as usize);
        if left < right {
            let row = iy as usize * target_w as usize;
            target[row + left..row + right].fill(color_word);
        }
    }
}

fn draw_v_line(target: &mut [u32], target_w: u32, target_h: u32, y0: f32, y1: f32, x: f32, color_word: u32) {
    let ix = x as i32;
    if ix >= 0 && ix < target_w as i32 {
        let top = (y0.max(0.0) as usize).min(target_h as usize);
        let bottom = (y1.max(0.0) as usize).min(target_h as usize);
        for y in top..bottom {
            target[y * target_w as usize + ix as usize] = color_word;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_master_chrome_with_ctx(
    canvas: &mut Canvas<'_>,
    theme: &Theme,
    slide_id: u64,
    target_w: u32,
    target_h: u32,
    sx: f32,
    sy: f32,
    ctx: &mut RenderContext,
) {
    let w = target_w as f32;
    let h = target_h as f32;
    let ribbon_h = (4.0 * sy).max(2.0);

    // Top accent ribbon (65% primary accent, 35% secondary accent)
    let p_w = w * 0.65;
    canvas.fill_rect(Rect::new(0.0, 0.0, p_w, ribbon_h), theme.palette.primary_accent);
    canvas.fill_rect(Rect::new(p_w, 0.0, w - p_w, ribbon_h), theme.palette.secondary_accent);

    // Slide number at bottom-right
    if ctx.ensure_sans() {
        let font = ctx.sans_font.as_ref().unwrap();
        let font_id = ctx.sans_id;
        let mut buf = StackFmt::<24>::new();
        let _ = core::fmt::write(&mut buf, format_args!("{:02}", slide_id));
        let font_sz = (14.0 * sy).max(9.0);
        let num_w = font_sz * 1.5;
        let num_x = w - (24.0 * sx) - num_w;
        let num_y = h - (16.0 * sy);
        draw_text_run_with_scratch(
            font,
            font_id,
            buf.as_str(),
            font_sz,
            num_x,
            num_y,
            theme.palette.muted,
            false,
            false,
            canvas.pixels_mut(),
            target_w,
            target_h,
            &mut ctx.text_scratch,
        );
    }
}

struct StackFmt<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> StackFmt<N> {
    #[inline]
    const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }

    #[inline]
    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

impl<const N: usize> core::fmt::Write for StackFmt<N> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let b = s.as_bytes();
        let avail = N - self.len;
        let take = b.len().min(avail);
        self.buf[self.len..self.len + take].copy_from_slice(&b[..take]);
        self.len += take;
        Ok(())
    }
}

/// Interpolate a single transition frame from `from` buffer to `to` buffer at progress `t` (0.0..=1.0).
pub fn render_transition_frame(
    from: &[u32],
    to: &[u32],
    out: &mut [u32],
    width: u32,
    height: u32,
    transition: Transition,
    t: f32,
) {
    let len = match (width as usize).checked_mul(height as usize) {
        Some(l) => l,
        None => return,
    };
    if width == 0 || height == 0 || from.len() < len || to.len() < len || out.len() < len {
        return;
    }

    let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
    let w = width as usize;
    let h = height as usize;

    match transition {
        Transition::None => {
            if t < 1.0 {
                out[..len].copy_from_slice(&from[..len]);
            } else {
                out[..len].copy_from_slice(&to[..len]);
            }
        }
        Transition::Dissolve | Transition::Fade | Transition::MagicMove | Transition::Morph => {
            let t_u32 = (t * 256.0).min(256.0) as u32;
            if t_u32 == 0 {
                out[..len].copy_from_slice(&from[..len]);
                return;
            }
            if t_u32 == 256 {
                out[..len].copy_from_slice(&to[..len]);
                return;
            }
            let inv_u32 = 256 - t_u32;

            let out_chunks = out[..len].chunks_exact_mut(4);
            let from_chunks = from[..len].chunks_exact(4);
            let to_chunks = to[..len].chunks_exact(4);
            for ((oc, fc), tc) in out_chunks.zip(from_chunks).zip(to_chunks) {
                for k in 0..4 {
                    let f = fc[k];
                    let d = tc[k];
                    let f_rb = f & 0x00FF_00FF;
                    let f_ag = (f >> 8) & 0x00FF_00FF;
                    let d_rb = d & 0x00FF_00FF;
                    let d_ag = (d >> 8) & 0x00FF_00FF;
                    let rb = ((f_rb * inv_u32 + d_rb * t_u32) >> 8) & 0x00FF_00FF;
                    let ag = ((f_ag * inv_u32 + d_ag * t_u32) >> 8) & 0x00FF_00FF;
                    oc[k] = (ag << 8) | rb;
                }
            }
            let rem_start = len & !3;
            for i in rem_start..len {
                let f = from[i];
                let d = to[i];
                let f_rb = f & 0x00FF_00FF;
                let f_ag = (f >> 8) & 0x00FF_00FF;
                let d_rb = d & 0x00FF_00FF;
                let d_ag = (d >> 8) & 0x00FF_00FF;
                let rb = ((f_rb * inv_u32 + d_rb * t_u32) >> 8) & 0x00FF_00FF;
                let ag = ((f_ag * inv_u32 + d_ag * t_u32) >> 8) & 0x00FF_00FF;
                out[i] = (ag << 8) | rb;
            }
        }
        Transition::PushLeft | Transition::SlideLeft => {
            let shift_x = (((width as f32) * t) + 0.5) as usize;
            let shift_x = shift_x.min(w);
            let keep = w - shift_x;

            for y in 0..h {
                let row = y * w;
                if keep > 0 {
                    out[row..row + keep].copy_from_slice(&from[row + shift_x..row + w]);
                }
                if shift_x > 0 {
                    out[row + keep..row + w].copy_from_slice(&to[row..row + shift_x]);
                }
            }
        }
        Transition::PushRight => {
            let shift_x = (((width as f32) * t) + 0.5) as usize;
            let shift_x = shift_x.min(w);
            let keep = w - shift_x;

            for y in 0..h {
                let row = y * w;
                if shift_x > 0 {
                    out[row..row + shift_x].copy_from_slice(&to[row + keep..row + w]);
                }
                if keep > 0 {
                    out[row + shift_x..row + w].copy_from_slice(&from[row..row + keep]);
                }
            }
        }
        Transition::WipeRight => {
            let split_x = (((width as f32) * t) + 0.5) as usize;
            let split_x = split_x.min(w);

            for y in 0..h {
                let row = y * w;
                if split_x > 0 {
                    out[row..row + split_x].copy_from_slice(&to[row..row + split_x]);
                }
                if split_x < w {
                    out[row + split_x..row + w].copy_from_slice(&from[row + split_x..row + w]);
                }
            }
        }
        Transition::SlideUp => {
            let shift_y = (((height as f32) * t) + 0.5) as usize;
            let shift_y = shift_y.min(h);

            for y in 0..h {
                let out_row = y * w;
                if y + shift_y < h {
                    let from_row = (y + shift_y) * w;
                    out[out_row..out_row + w].copy_from_slice(&from[from_row..from_row + w]);
                } else {
                    let to_row = (y + shift_y - h) * w;
                    out[out_row..out_row + w].copy_from_slice(&to[to_row..to_row + w]);
                }
            }
        }
        Transition::ZoomIn => {
            let scale = 0.2 + 0.8 * t;
            let sw = (((w as f32 * scale) + 0.5) as usize).max(1);
            let sh = (((h as f32 * scale) + 0.5) as usize).max(1);
            let ox = (w.saturating_sub(sw)) / 2;
            let oy = (h.saturating_sub(sh)) / 2;

            let t_u32 = (t * 256.0).min(256.0) as u32;
            let inv_u32 = 256 - t_u32;
            let x_end = (ox + sw).min(w);
            let span_len = x_end.saturating_sub(ox);

            // Precompute horizontal sample LUT once per frame (0 divisions & 0 branches per pixel).
            let mut sx_stack = [0u32; 4096];
            let mut sx_heap = Vec::new();
            let sx_lut: &[u32] = if span_len <= sx_stack.len() {
                for i in 0..span_len {
                    sx_stack[i] = ((i * w) / sw).min(w - 1) as u32;
                }
                &sx_stack[..span_len]
            } else {
                sx_heap.reserve(span_len);
                for i in 0..span_len {
                    sx_heap.push(((i * w) / sw).min(w - 1) as u32);
                }
                &sx_heap
            };

            for y in 0..h {
                let row = y * w;
                if y < oy || y >= oy + sh {
                    out[row..row + w].copy_from_slice(&from[row..row + w]);
                    continue;
                }
                if ox > 0 {
                    out[row..row + ox].copy_from_slice(&from[row..row + ox]);
                }
                let sy = (((y - oy) * h) / sh).min(h - 1) * w;
                let to_row = &to[sy..sy + w];
                let from_span = &from[row + ox..row + ox + span_len];
                let out_span = &mut out[row + ox..row + ox + span_len];

                let mut i = 0usize;
                while i + 4 <= span_len {
                    for k in 0..4 {
                        let f = from_span[i + k];
                        let d = to_row[sx_lut[i + k] as usize];
                        let f_rb = f & 0x00FF_00FF;
                        let f_ag = (f >> 8) & 0x00FF_00FF;
                        let d_rb = d & 0x00FF_00FF;
                        let d_ag = (d >> 8) & 0x00FF_00FF;
                        let rb = ((f_rb * inv_u32 + d_rb * t_u32) >> 8) & 0x00FF_00FF;
                        let ag = ((f_ag * inv_u32 + d_ag * t_u32) >> 8) & 0x00FF_00FF;
                        out_span[i + k] = (ag << 8) | rb;
                    }
                    i += 4;
                }
                while i < span_len {
                    let f = from_span[i];
                    let d = to_row[sx_lut[i] as usize];
                    let f_rb = f & 0x00FF_00FF;
                    let f_ag = (f >> 8) & 0x00FF_00FF;
                    let d_rb = d & 0x00FF_00FF;
                    let d_ag = (d >> 8) & 0x00FF_00FF;
                    let rb = ((f_rb * inv_u32 + d_rb * t_u32) >> 8) & 0x00FF_00FF;
                    let ag = ((f_ag * inv_u32 + d_ag * t_u32) >> 8) & 0x00FF_00FF;
                    out_span[i] = (ag << 8) | rb;
                    i += 1;
                }
                if x_end < w {
                    out[row + x_end..row + w].copy_from_slice(&from[row + x_end..row + w]);
                }
            }
        }
    }
}

/// Canvas-oriented transition helper.
pub fn render_transition_canvas<'a>(
    from: &Canvas<'_>,
    to: &Canvas<'_>,
    out: &'a mut [u32],
    transition: Transition,
    t: f32,
) -> Option<Canvas<'a>> {
    let w = from.width();
    let h = from.height();
    if to.width() != w || to.height() != h {
        return None;
    }
    render_transition_frame(from.pixels(), to.pixels(), out, w, h, transition, t);
    Canvas::new(out, w, h)
}

/// Render an animated slide transition between two slides into target buffer.
pub fn render_deck_transition(
    from_slide: &Slide,
    to_slide: &Slide,
    theme: &Theme,
    aspect_ratio: AspectRatio,
    transition: Transition,
    t: f32,
    out: &mut [u32],
    width: u32,
    height: u32,
) {
    if transition == Transition::MagicMove || transition == Transition::Morph {
        crate::morph::render_morph_frame(from_slide, to_slide, theme, aspect_ratio, t, out, width, height);
        return;
    }
    let len = match (width as usize).checked_mul(height as usize) {
        Some(l) => l,
        None => return,
    };
    if width == 0 || height == 0 || out.len() < len {
        return;
    }

    let mut buf_from = vec![0u32; len];
    let mut buf_to = vec![0u32; len];
    render_slide(from_slide, theme, aspect_ratio, &mut buf_from, width, height);
    render_slide(to_slide, theme, aspect_ratio, &mut buf_to, width, height);
    render_transition_frame(&buf_from, &buf_to, out, width, height, transition, t);
}

/// Render a Keynote-grade Magic Move frame with object interpolation.
pub fn render_magic_move_frame(
    from_slide: &Slide,
    to_slide: &Slide,
    theme: &Theme,
    aspect_ratio: AspectRatio,
    progress: f32,
    buffer: &mut [u32],
    target_w: u32,
    target_h: u32,
) {
    crate::morph::render_morph_frame(
        from_slide,
        to_slide,
        theme,
        aspect_ratio,
        progress,
        buffer,
        target_w,
        target_h,
    );
}

pub(crate) fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

pub(crate) fn lerp_color(a: Color, b: Color, t: f32) -> Color {
    let t = t.clamp(0.0, 1.0);
    let r = ((a.r() as f32) + ((b.r() as f32) - (a.r() as f32)) * t + 0.5) as u8;
    let g = ((a.g() as f32) + ((b.g() as f32) - (a.g() as f32)) * t + 0.5) as u8;
    let bl = ((a.b() as f32) + ((b.b() as f32) - (a.b() as f32)) * t + 0.5) as u8;
    let al = ((a.a() as f32) + ((b.a() as f32) - (a.a() as f32)) * t + 0.5) as u8;
    Color::rgba(r, g, bl, al)
}

pub(crate) fn lerp_color_opt(a: Option<Color>, b: Option<Color>, t: f32) -> Option<Color> {
    match (a, b) {
        (Some(ca), Some(cb)) => Some(lerp_color(ca, cb, t)),
        (Some(ca), None) => {
            let new_a = ((ca.a() as f32) * (1.0 - t) + 0.5) as u8;
            Some(ca.with_alpha(new_a))
        }
        (None, Some(cb)) => {
            let new_a = ((cb.a() as f32) * t + 0.5) as u8;
            Some(cb.with_alpha(new_a))
        }
        (None, None) => None,
    }
}

pub(crate) fn lerp_stroke_opt(a: Option<StrokeStyle>, b: Option<StrokeStyle>, t: f32) -> Option<StrokeStyle> {
    match (a, b) {
        (Some(sa), Some(sb)) => Some(StrokeStyle {
            color: lerp_color(sa.color, sb.color, t),
            width: lerp(sa.width, sb.width, t),
        }),
        (Some(sa), None) => {
            let new_a = ((sa.color.a() as f32) * (1.0 - t) + 0.5) as u8;
            Some(StrokeStyle {
                color: sa.color.with_alpha(new_a),
                width: sa.width,
            })
        }
        (None, Some(sb)) => {
            let new_a = ((sb.color.a() as f32) * t + 0.5) as u8;
            Some(StrokeStyle {
                color: sb.color.with_alpha(new_a),
                width: sb.width,
            })
        }
        (None, None) => None,
    }
}
