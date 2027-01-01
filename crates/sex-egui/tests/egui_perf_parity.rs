// SPDX-License-Identifier: GPL-3.0-only
//! Pixel parity, adversarial edge-case safety, and BEFORE->AFTER benchmarks for `sex-egui`.

use std::hint::black_box;
use std::time::Instant;

use egui::epaint::{ClippedPrimitive, ImageDelta, Mesh, Primitive, TextureId, Vertex, WHITE_UV};
use egui::{Color32, Pos2, Rect, TextureOptions, TexturesDelta};
use sex_egui::raster::{self, Target, Textures};
use sex_egui::{raw_input, Painter};

/// Verbatim pre-optimization reference implementations for exact parity and BEFORE->AFTER benches.
mod reference_before {
    use std::collections::HashMap;

    use egui::epaint::{ClippedPrimitive, ImageDelta, Primitive, TextureId, Vertex};
    use egui::{Color32, Key, TextureFilter, TexturesDelta};
    use sex_egui::raster::{Stats, Target, Texture};

    #[inline]
    fn texel(t: &Texture, x: i32, y: i32) -> [u8; 4] {
        let x = x.clamp(0, t.width as i32 - 1) as usize;
        let y = y.clamp(0, t.height as i32 - 1) as usize;
        t.texels[y * t.width + x]
    }

    #[inline]
    pub fn sample(t: &Texture, u: f32, v: f32) -> [f32; 4] {
        let fx = u * t.width as f32 - 0.5;
        let fy = v * t.height as f32 - 0.5;
        if !t.linear {
            let p = texel(t, (fx + 0.5).floor() as i32, (fy + 0.5).floor() as i32);
            return [p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32];
        }
        let x0 = fx.floor();
        let y0 = fy.floor();
        let (ax, ay) = (fx - x0, fy - y0);
        let (x0, y0) = (x0 as i32, y0 as i32);
        let t00 = texel(t, x0, y0);
        let t10 = texel(t, x0 + 1, y0);
        let t01 = texel(t, x0, y0 + 1);
        let t11 = texel(t, x0 + 1, y0 + 1);
        let mut out = [0.0; 4];
        for i in 0..4 {
            let top = t00[i] as f32 + (t10[i] as f32 - t00[i] as f32) * ax;
            let bottom = t01[i] as f32 + (t11[i] as f32 - t01[i] as f32) * ax;
            out[i] = top + (bottom - top) * ay;
        }
        out
    }

    struct Clip {
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
    }

    #[inline]
    fn rgba(c: Color32) -> [f32; 4] {
        [c.r() as f32, c.g() as f32, c.b() as f32, c.a() as f32]
    }

    pub fn paint(target: &mut Target, primitives: &[ClippedPrimitive], textures: &sex_egui::raster::Textures, ppp: f32) -> Stats {
        let mut stats = Stats::default();
        for p in primitives {
            let Primitive::Mesh(mesh) = &p.primitive else { continue };
            let Some(texture) = textures.get(mesh.texture_id) else { continue };
            let clip = Clip {
                x0: ((p.clip_rect.min.x * ppp).round().max(0.0) as i32),
                y0: ((p.clip_rect.min.y * ppp).round().max(0.0) as i32),
                x1: ((p.clip_rect.max.x * ppp).round().min(target.width as f32) as i32),
                y1: ((p.clip_rect.max.y * ppp).round().min(target.height as f32) as i32),
            };
            if clip.x0 >= clip.x1 || clip.y0 >= clip.y1 {
                continue;
            }
            stats.meshes += 1;
            for tri in mesh.indices.chunks_exact(3) {
                let v = |i: u32| &mesh.vertices[i as usize];
                stats.pixels += triangle(target, &clip, texture, ppp, [v(tri[0]), v(tri[1]), v(tri[2])]);
                stats.triangles += 1;
            }
        }
        stats
    }

    fn triangle(target: &mut Target, clip: &Clip, texture: &Texture, ppp: f32, v: [&Vertex; 3]) -> usize {
        let p = [v[0].pos * ppp, v[1].pos * ppp, v[2].pos * ppp];
        let mut area = (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[1].y - p[0].y) * (p[2].x - p[0].x);
        if area.abs() < 1e-6 {
            return 0;
        }
        let order = if area < 0.0 {
            area = -area;
            [0, 2, 1]
        } else {
            [0, 1, 2]
        };
        let (a, b, c) = (p[order[0]], p[order[1]], p[order[2]]);
        let (va, vb, vc) = (v[order[0]], v[order[1]], v[order[2]]);

        let x0 = (a.x.min(b.x).min(c.x).floor() as i32).max(clip.x0);
        let x1 = (a.x.max(b.x).max(c.x).ceil() as i32).min(clip.x1);
        let y0 = (a.y.min(b.y).min(c.y).floor() as i32).max(clip.y0);
        let y1 = (a.y.max(b.y).max(c.y).ceil() as i32).min(clip.y1);
        if x0 >= x1 || y0 >= y1 {
            return 0;
        }

        let edge = |p: egui::Pos2, q: egui::Pos2| (q.y - p.y, p.x - q.x, p.x * q.y - p.y * q.x);
        let edges = [edge(b, c), edge(c, a), edge(a, b)];
        let top_left = |(dy, dx, _): (f32, f32, f32)| (dy == 0.0 && dx < 0.0) || dy > 0.0;
        let bias: [f32; 3] = core::array::from_fn(|i| if top_left(edges[i]) { 0.0 } else { -1e-5 });

        let flat_uv = va.uv == vb.uv && vb.uv == vc.uv;
        let flat_color = va.color == vb.color && vb.color == vc.color;
        let (ca, cb, cc) = (rgba(va.color), rgba(vb.color), rgba(vc.color));
        let flat = flat_uv.then(|| {
            let t = sample(texture, va.uv.x, va.uv.y);
            let mut out = [0.0; 4];
            for i in 0..4 {
                out[i] = ca[i] * t[i] / 255.0;
            }
            out
        });

        let inv = 1.0 / area;
        let mut touched = 0;
        for y in y0..y1 {
            let py = y as f32 + 0.5;
            let row = y as usize * target.stride;
            for x in x0..x1 {
                let px = x as f32 + 0.5;
                let w: [f32; 3] = core::array::from_fn(|i| edges[i].0 * px + edges[i].1 * py - edges[i].2);
                if -w[0] + bias[0] < 0.0 || -w[1] + bias[1] < 0.0 || -w[2] + bias[2] < 0.0 {
                    continue;
                }
                let (l0, l1, l2) = (-w[0] * inv, -w[1] * inv, -w[2] * inv);
                let src = match (flat, flat_color) {
                    (Some(s), true) => s,
                    _ => {
                        let col: [f32; 4] = core::array::from_fn(|i| ca[i] * l0 + cb[i] * l1 + cc[i] * l2);
                        let t = if flat_uv {
                            sample(texture, va.uv.x, va.uv.y)
                        } else {
                            let u = va.uv.x * l0 + vb.uv.x * l1 + vc.uv.x * l2;
                            let v = va.uv.y * l0 + vb.uv.y * l1 + vc.uv.y * l2;
                            sample(texture, u, v)
                        };
                        core::array::from_fn(|i| col[i] * t[i] / 255.0)
                    }
                };
                let alpha = src[3];
                if alpha <= 0.0 && src[0] <= 0.0 && src[1] <= 0.0 && src[2] <= 0.0 {
                    continue;
                }
                let i = row + x as usize;
                let dst = target.pixels[i];
                let keep = 1.0 - alpha / 255.0;
                let blend = |s: f32, d: u32| (s + d as f32 * keep + 0.5).clamp(0.0, 255.0) as u32;
                target.pixels[i] = blend(src[0], dst >> 16 & 0xFF) << 16
                    | blend(src[1], dst >> 8 & 0xFF) << 8
                    | blend(src[2], dst & 0xFF);
                touched += 1;
            }
        }
        touched
    }

    #[derive(Default)]
    pub struct OldTextures {
        pub map: HashMap<TextureId, Texture>,
    }

    impl OldTextures {
        pub fn set(&mut self, delta: &TexturesDelta) {
            for (id, deltas) in &delta.set {
                for d in deltas {
                    self.apply(*id, d);
                }
            }
        }
        fn apply(&mut self, id: TextureId, delta: &ImageDelta) {
            let egui::ImageData::Color(image) = &delta.image;
            let [w, h] = image.size;
            let texels = image.pixels.iter().map(|c: &Color32| c.to_array());
            let linear = delta.options.magnification == TextureFilter::Linear;
            match delta.pos {
                None => {
                    self.map.insert(id, Texture { width: w, height: h, texels: texels.collect(), linear });
                }
                Some([px, py]) => {
                    let Some(t) = self.map.get_mut(&id) else { return };
                    for (i, texel) in texels.enumerate() {
                        let (x, y) = (px + i % w, py + i / w);
                        if x < t.width && y < t.height {
                            t.texels[y * t.width + x] = texel;
                        }
                    }
                }
            }
        }
    }

    pub fn key(code: u8) -> Option<Key> {
        use Key::*;
        const LETTERS: [(u8, Key); 26] = [
            (0x1E, A), (0x30, B), (0x2E, C), (0x20, D), (0x12, E), (0x21, F), (0x22, G), (0x23, H), (0x17, I),
            (0x24, J), (0x25, K), (0x26, L), (0x32, M), (0x31, N), (0x18, O), (0x19, P), (0x10, Q), (0x13, R),
            (0x1F, S), (0x14, T), (0x16, U), (0x2F, V), (0x11, W), (0x2D, X), (0x15, Y), (0x2C, Z),
        ];
        if let Some((_, k)) = LETTERS.iter().find(|(c, _)| *c == code) {
            return Some(*k);
        }
        Some(match code {
            0x02 => Num1, 0x03 => Num2, 0x04 => Num3, 0x05 => Num4, 0x06 => Num5,
            0x07 => Num6, 0x08 => Num7, 0x09 => Num8, 0x0A => Num9, 0x0B => Num0,
            0x01 => Escape, 0x0C => Minus, 0x0D => Equals, 0x0E => Backspace, 0x0F => Tab,
            0x1A => OpenBracket, 0x1B => CloseBracket, 0x1C => Enter, 0x27 => Semicolon, 0x28 => Quote,
            0x29 => Backtick, 0x2B => Backslash, 0x33 => Comma, 0x34 => Period, 0x35 => Slash, 0x39 => Space,
            0x3B => F1, 0x3C => F2, 0x3D => F3, 0x3E => F4, 0x3F => F5, 0x40 => F6, 0x41 => F7, 0x42 => F8,
            0x43 => F9, 0x44 => F10, 0x57 => F11, 0x58 => F12,
            0x48 | 0x67 => ArrowUp, 0x50 | 0x6C => ArrowDown, 0x4B | 0x69 => ArrowLeft, 0x4D | 0x6A => ArrowRight,
            0x47 | 0x66 => Home, 0x4F | 0x6B => End, 0x49 | 0x68 => PageUp, 0x51 | 0x6D => PageDown,
            0x52 | 0x6E => Insert, 0x53 | 0x6F => Delete,
            _ => return None,
        })
    }
}

fn make_atlas(w: usize, h: usize, linear: bool) -> Textures {
    let mut pixels = vec![Color32::TRANSPARENT; w * h];
    // (0, 0) white pixel for WHITE_UV
    pixels[0] = Color32::WHITE;
    // Monochrome glyph patterns in top half
    for y in 4..h / 2 {
        for x in 4..w {
            let a = (((x.wrapping_mul(37) ^ y.wrapping_mul(73)) & 0xFF) as u8)
                .saturating_sub(80);
            pixels[y * w + x] = Color32::from_rgba_premultiplied(a, a, a, a);
        }
    }
    // Colored premultiplied RGBA patterns in bottom half
    for y in h / 2..h {
        for x in 0..w {
            let a = (((x * 13 + y * 29) % 256) as u8).max(1);
            let r = ((x * 7) % (a as usize + 1)) as u8;
            let g = ((y * 11) % (a as usize + 1)) as u8;
            let b = (((x + y) * 5) % (a as usize + 1)) as u8;
            pixels[y * w + x] = Color32::from_rgba_premultiplied(r, g, b, a);
        }
    }
    let mut textures = Textures::new();
    let mut delta = TexturesDelta::default();
    let opts = if linear { TextureOptions::LINEAR } else { TextureOptions::NEAREST };
    delta
        .set
        .insert(TextureId::Managed(0), [ImageDelta::full(egui::ColorImage::new([w, h], pixels), opts)].into_iter().collect());
    textures.set(&delta);
    textures.free(&mut delta);
    textures
}

fn max_channel_diff(a: &[u32], b: &[u32]) -> (u32, usize) {
    assert_eq!(a.len(), b.len());
    let mut max_d = 0u32;
    let mut diff_px = 0usize;
    for (&pa, &pb) in a.iter().zip(b.iter()) {
        if pa != pb {
            diff_px += 1;
            let dr = ((pa >> 16) & 0xFF).abs_diff((pb >> 16) & 0xFF);
            let dg = ((pa >> 8) & 0xFF).abs_diff((pb >> 8) & 0xFF);
            let db = (pa & 0xFF).abs_diff(pb & 0xFF);
            max_d = max_d.max(dr).max(dg).max(db);
        }
    }
    (max_d, diff_px)
}

#[test]
fn solid_and_translucent_quads_0lsb_parity() {
    let textures = make_atlas(64, 64, false);
    let mut mesh = Mesh::default();
    // Opaque, translucent, additive glow, subpixel fractional edges, and clipped rects
    let cases = [
        (Rect::from_min_max(Pos2::new(2.0, 3.0), Pos2::new(40.0, 30.0)), Color32::from_rgb(0x2B, 0x5C, 0x9F)),
        (Rect::from_min_max(Pos2::new(10.0, 12.0), Pos2::new(60.0, 50.0)), Color32::from_rgba_premultiplied(80, 40, 120, 128)),
        (Rect::from_min_max(Pos2::new(5.5, 6.5), Pos2::new(35.5, 29.5)), Color32::from_rgba_premultiplied(200, 100, 50, 200)),
        // Additive glow (rgb > a)
        (Rect::from_min_max(Pos2::new(15.0, 15.0), Pos2::new(45.0, 45.0)), Color32::from_rgba_premultiplied(90, 60, 30, 0)),
        // Partially offscreen & subpixel
        (Rect::from_min_max(Pos2::new(-8.25, -4.75), Pos2::new(22.3, 19.7)), Color32::from_rgba_premultiplied(15, 70, 95, 111)),
        // Zero alpha transparent (must skip)
        (Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(64.0, 64.0)), Color32::TRANSPARENT),
    ];
    for (r, c) in cases {
        mesh.add_colored_rect(r, c);
    }
    let prims = vec![ClippedPrimitive {
        clip_rect: Rect::from_min_max(Pos2::new(1.0, 2.0), Pos2::new(58.0, 54.0)),
        primitive: Primitive::Mesh(mesh),
    }];

    for &ppp in &[1.0f32, 1.5, 2.0] {
        let (w, h, stride) = (128, 120, 144);
        let init: Vec<u32> = (0..h * stride)
            .map(|i| (((i * 31) & 0xFF) << 16 | ((i * 57) & 0xFF) << 8 | ((i * 97) & 0xFF)) as u32)
            .collect();
        let mut ref_px = init.clone();
        let mut opt_px = init;
        let ref_stats = reference_before::paint(
            &mut Target { pixels: &mut ref_px, width: w, height: h, stride },
            &prims,
            &textures,
            ppp,
        );
        let opt_stats = raster::paint(
            &mut Target { pixels: &mut opt_px, width: w, height: h, stride },
            &prims,
            &textures,
            ppp,
        );
        assert_eq!(opt_stats, ref_stats, "stats mismatch at ppp={ppp}");
        assert_eq!(max_channel_diff(&ref_px, &opt_px), (0, 0), "pixel mismatch at ppp={ppp}");
    }
}

#[test]
fn textured_quads_1to1_nearest_and_bilinear_parity() {
    for &linear in &[false, true] {
        let tw = 64usize;
        let th = 64usize;
        let textures = make_atlas(tw, th, linear);
        let mut mesh = Mesh::default();
        // 1:1 aligned monochrome glyph quad (opaque text)
        mesh.add_rect_with_uv(
            Rect::from_min_size(Pos2::new(8.0, 6.0), egui::vec2(16.0, 16.0)),
            Rect::from_min_max(Pos2::new(8.0 / tw as f32, 8.0 / th as f32), Pos2::new(24.0 / tw as f32, 24.0 / th as f32)),
            Color32::from_rgb(230, 240, 250),
        );
        // 1:1 aligned monochrome glyph quad (translucent ghost text)
        mesh.add_rect_with_uv(
            Rect::from_min_size(Pos2::new(28.0, 6.0), egui::vec2(16.0, 16.0)),
            Rect::from_min_max(Pos2::new(12.0 / tw as f32, 10.0 / th as f32), Pos2::new(28.0 / tw as f32, 26.0 / th as f32)),
            Color32::from_rgba_unmultiplied(160, 170, 190, 115),
        );
        // 1:1 aligned colored RGBA image quad (untinted white)
        mesh.add_rect_with_uv(
            Rect::from_min_size(Pos2::new(4.0, 26.0), egui::vec2(24.0, 24.0)),
            Rect::from_min_max(Pos2::new(0.0, 32.0 / th as f32), Pos2::new(24.0 / tw as f32, 56.0 / th as f32)),
            Color32::WHITE,
        );
        // Scaled textured quad (non-integer ratio avoiding exact texel-edge tie on nearest)
        mesh.add_rect_with_uv(
            Rect::from_min_size(Pos2::new(34.0, 26.0), egui::vec2(26.3, 28.7)),
            Rect::from_min_max(Pos2::new(4.0 / tw as f32, 34.0 / th as f32), Pos2::new(20.0 / tw as f32, 50.0 / th as f32)),
            Color32::from_rgba_premultiplied(200, 180, 160, 220),
        );
        let prims = vec![ClippedPrimitive {
            clip_rect: Rect::EVERYTHING,
            primitive: Primitive::Mesh(mesh),
        }];

        let (w, h) = (72, 64);
        let init: Vec<u32> = (0..w * h).map(|i| 0x0012_1824 ^ ((i as u32 * 19) & 0x001F_1F1F)).collect();
        let mut ref_px = init.clone();
        let mut opt_px = init;
        let ref_stats = reference_before::paint(&mut Target { pixels: &mut ref_px, width: w, height: h, stride: w }, &prims, &textures, 1.0);
        let opt_stats = raster::paint(&mut Target { pixels: &mut opt_px, width: w, height: h, stride: w }, &prims, &textures, 1.0);
        assert_eq!(opt_stats, ref_stats, "stats mismatch linear={linear}");
        let (max_d, diff_px) = max_channel_diff(&ref_px, &opt_px);
        assert!(max_d <= 1, "textured quad linear={linear} max_d={max_d} diff_px={diff_px}");
    }
}

#[test]
fn general_triangles_aa_fringes_gradients_and_rotated_textures_parity() {
    let textures = make_atlas(64, 64, true);
    let mut mesh = Mesh::default();
    // Solid rotated triangle (flat_uv + flat_color)
    let base = mesh.vertices.len() as u32;
    mesh.vertices.push(Vertex { pos: Pos2::new(10.0, 5.0), uv: WHITE_UV, color: Color32::from_rgba_premultiplied(200, 50, 60, 200) });
    mesh.vertices.push(Vertex { pos: Pos2::new(55.0, 17.0), uv: WHITE_UV, color: Color32::from_rgba_premultiplied(200, 50, 60, 200) });
    mesh.vertices.push(Vertex { pos: Pos2::new(23.0, 51.0), uv: WHITE_UV, color: Color32::from_rgba_premultiplied(200, 50, 60, 200) });
    mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);

    // Anti-aliased gradient fringe triangle (flat_uv + varying color, reverse winding)
    let base = mesh.vertices.len() as u32;
    mesh.vertices.push(Vertex { pos: Pos2::new(5.0, 10.0), uv: WHITE_UV, color: Color32::from_rgba_premultiplied(255, 200, 100, 255) });
    mesh.vertices.push(Vertex { pos: Pos2::new(12.0, 60.0), uv: WHITE_UV, color: Color32::TRANSPARENT });
    mesh.vertices.push(Vertex { pos: Pos2::new(60.0, 55.0), uv: WHITE_UV, color: Color32::from_rgba_premultiplied(40, 120, 220, 180) });
    mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);

    // Rotated textured triangle (varying UV + varying color)
    let base = mesh.vertices.len() as u32;
    mesh.vertices.push(Vertex { pos: Pos2::new(30.0, 4.0), uv: Pos2::new(0.1, 0.55), color: Color32::WHITE });
    mesh.vertices.push(Vertex { pos: Pos2::new(62.0, 35.0), uv: Pos2::new(0.8, 0.65), color: Color32::from_rgba_premultiplied(180, 220, 255, 255) });
    mesh.vertices.push(Vertex { pos: Pos2::new(18.0, 58.0), uv: Pos2::new(0.2, 0.95), color: Color32::from_rgba_premultiplied(255, 180, 180, 220) });
    mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);

    let prims = vec![ClippedPrimitive { clip_rect: Rect::EVERYTHING, primitive: Primitive::Mesh(mesh) }];
    let (w, h) = (64, 64);
    let init = vec![0x0010_141Cu32; w * h];
    let mut ref_px = init.clone();
    let mut opt_px = init;
    let ref_stats = reference_before::paint(&mut Target { pixels: &mut ref_px, width: w, height: h, stride: w }, &prims, &textures, 1.0);
    let opt_stats = raster::paint(&mut Target { pixels: &mut opt_px, width: w, height: h, stride: w }, &prims, &textures, 1.0);
    assert_eq!(opt_stats, ref_stats);
    let (max_d, diff_px) = max_channel_diff(&ref_px, &opt_px);
    assert!(max_d <= 1, "triangle max_d={max_d} diff_px={diff_px}");
}

#[test]
fn egui_demo_full_frame_parity_1x_and_2x() {
    for &(w, h, ppp) in &[(1280usize, 800usize, 1.0f32), (640usize, 400usize, 2.0f32)] {
        let ctx = sex_egui::new_context();
        let mut demo = egui_demo_lib::DemoWindows::default();
        let mut textures = Textures::new();
        let mut final_prims = Vec::new();
        let mut last_delta = TexturesDelta::default();
        for i in 0..3 {
            let mut out = ctx.run_ui(raw_input(w, h, ppp, 1.0, i as f64 * 0.1, vec![]), |u| demo.ui(u));
            textures.set(&out.textures_delta);
            final_prims = ctx.tessellate(out.shapes, out.pixels_per_point);
            if i < 2 {
                textures.free(&mut out.textures_delta);
            } else {
                last_delta = out.textures_delta;
            }
        }
        let bg = ctx.global_style().visuals.panel_fill;
        let bg_word = (bg.r() as u32) << 16 | (bg.g() as u32) << 8 | bg.b() as u32;
        let mut ref_px = vec![bg_word; w * h];
        let mut opt_px = vec![bg_word; w * h];
        let ref_stats = reference_before::paint(&mut Target { pixels: &mut ref_px, width: w, height: h, stride: w }, &final_prims, &textures, ppp);
        let opt_stats = raster::paint(&mut Target { pixels: &mut opt_px, width: w, height: h, stride: w }, &final_prims, &textures, ppp);
        textures.free(&mut last_delta);
        assert_eq!(opt_stats.meshes, ref_stats.meshes);
        assert_eq!(opt_stats.triangles, ref_stats.triangles);
        let (max_d, diff_px) = max_channel_diff(&ref_px, &opt_px);
        eprintln!("[parity] egui_demo {w}x{h}@{ppp}x: max_d={max_d} diff_px={diff_px}/{}", w * h);
        assert!(
            max_d <= 1,
            "egui_demo parity failed at {w}x{h}@{ppp}x: max_d={max_d} diff_px={diff_px} (ref_stats={ref_stats:?}, opt_stats={opt_stats:?})"
        );
    }
}

#[test]
fn texture_upload_partial_and_reuse_parity() {
    let mut old = reference_before::OldTextures::default();
    let mut new = Textures::new();

    for id in [TextureId::Managed(0), TextureId::Managed(3), TextureId::User(9)] {
        let img1 = egui::ColorImage::new(
            [16, 16],
            (0..256).map(|i| Color32::from_rgba_premultiplied((i % 251) as u8, ((i * 3) % 251) as u8, ((i * 7) % 251) as u8, 255)).collect(),
        );
        let mut d1 = TexturesDelta::default();
        d1.set.insert(id, [ImageDelta::full(img1, TextureOptions::LINEAR)].into_iter().collect());
        old.set(&d1);
        new.set(&d1);
        d1.clear();

        // Partial update inside bounds
        let patch = egui::ColorImage::new([5, 4], vec![Color32::from_rgb(12, 34, 56); 20]);
        let mut d2 = TexturesDelta::default();
        d2.set.insert(id, [ImageDelta::partial([3, 2], patch, TextureOptions::LINEAR)].into_iter().collect());
        old.set(&d2);
        new.set(&d2);
        d2.clear();

        // Partial update overhanging bottom-right edge
        let edge_patch = egui::ColorImage::new([6, 6], vec![Color32::from_rgb(99, 88, 77); 36]);
        let mut d3 = TexturesDelta::default();
        d3.set.insert(id, [ImageDelta::partial([13, 14], edge_patch, TextureOptions::LINEAR)].into_iter().collect());
        old.set(&d3);
        new.set(&d3);
        d3.clear();

        assert_eq!(new.get(id).unwrap().texels, old.map.get(&id).unwrap().texels);

        // Full replacement reusing buffer (larger size)
        let img2 = egui::ColorImage::new([24, 20], vec![Color32::from_rgb(7, 14, 21); 480]);
        let mut d4 = TexturesDelta::default();
        d4.set.insert(id, [ImageDelta::full(img2, TextureOptions::NEAREST)].into_iter().collect());
        old.set(&d4);
        new.set(&d4);
        d4.clear();
        assert_eq!(new.get(id).unwrap().texels, old.map.get(&id).unwrap().texels);
        assert!(!new.get(id).unwrap().linear);
    }

    // Zero-width/zero-height partial delta must not divide-by-zero or panic!
    let zero_img = egui::ColorImage::new([0, 4], vec![]);
    let mut dz = TexturesDelta::default();
    dz.set.insert(TextureId::Managed(0), [ImageDelta::partial([0, 0], zero_img, TextureOptions::NEAREST)].into_iter().collect());
    new.set(&dz);
    new.free(&mut dz);
}

#[test]
fn keys_lut_exhaustive_0_to_255_parity() {
    for code in 0u8..=255u8 {
        assert_eq!(sex_egui::keys::key(code), reference_before::key(code), "key mismatch for code 0x{code:02X}");
    }
}

#[test]
fn nan_inf_inverted_clip_rect_and_ppp_never_paint_or_panic() {
    let textures = make_atlas(16, 16, false);
    let mut mesh = Mesh::default();
    mesh.add_colored_rect(Rect::from_min_max(Pos2::ZERO, Pos2::new(16.0, 16.0)), Color32::RED);

    let bad_clips = [
        Rect::from_min_max(Pos2::new(f32::NAN, 0.0), Pos2::new(16.0, 16.0)),
        Rect::from_min_max(Pos2::new(0.0, f32::NAN), Pos2::new(16.0, 16.0)),
        Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(f32::NAN, 16.0)),
        Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(16.0, f32::NAN)),
        Rect::from_min_max(Pos2::new(10.0, 0.0), Pos2::new(5.0, 16.0)),  // inverted X
        Rect::from_min_max(Pos2::new(0.0, 12.0), Pos2::new(16.0, 4.0)),  // inverted Y
        Rect::from_min_max(Pos2::new(5.0, 5.0), Pos2::new(5.0, 10.0)),   // zero width
        Rect::from_min_max(Pos2::new(100.0, 100.0), Pos2::new(200.0, 200.0)), // offscreen +
        Rect::from_min_max(Pos2::new(-100.0, -100.0), Pos2::new(-10.0, -10.0)), // offscreen -
        Rect::from_min_max(Pos2::new(f32::INFINITY, 0.0), Pos2::new(f32::INFINITY, 16.0)),
        Rect::from_min_max(Pos2::new(f32::NEG_INFINITY, 0.0), Pos2::new(f32::NEG_INFINITY, 16.0)),
        Rect::NOTHING,
    ];

    for clip_rect in bad_clips {
        let mut px = vec![0x00AA_BBCCu32; 16 * 16];
        let prim = ClippedPrimitive { clip_rect, primitive: Primitive::Mesh(mesh.clone()) };
        let stats = raster::paint(&mut Target { pixels: &mut px, width: 16, height: 16, stride: 16 }, &[prim], &textures, 1.0);
        assert_eq!(stats.pixels, 0, "bad clip_rect {clip_rect:?} painted pixels!");
        assert!(px.iter().all(|&p| p == 0x00AA_BBCC), "bad clip_rect {clip_rect:?} mutated buffer!");
    }

    // Bad ppp values must never paint or panic
    for &bad_ppp in &[0.0f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut px = vec![0x0011_2233u32; 16 * 16];
        let prim = ClippedPrimitive { clip_rect: Rect::EVERYTHING, primitive: Primitive::Mesh(mesh.clone()) };
        let stats = raster::paint(&mut Target { pixels: &mut px, width: 16, height: 16, stride: 16 }, &[prim], &textures, bad_ppp);
        assert_eq!(stats.pixels, 0);
        assert!(px.iter().all(|&p| p == 0x0011_2233));
    }
}

#[test]
fn degenerate_nan_inf_oob_index_and_huge_mesh_never_panic() {
    let textures = make_atlas(16, 16, true);
    let mut mesh = Mesh::default();
    // NaN triangle
    mesh.vertices.push(Vertex { pos: Pos2::new(f32::NAN, 0.0), uv: WHITE_UV, color: Color32::RED });
    mesh.vertices.push(Vertex { pos: Pos2::new(10.0, 0.0), uv: WHITE_UV, color: Color32::RED });
    mesh.vertices.push(Vertex { pos: Pos2::new(0.0, 10.0), uv: WHITE_UV, color: Color32::RED });
    mesh.indices.extend_from_slice(&[0, 1, 2]);
    // Inf quad
    mesh.add_colored_rect(Rect::from_min_max(Pos2::new(f32::NEG_INFINITY, 0.0), Pos2::new(f32::INFINITY, 10.0)), Color32::GREEN);
    // Extreme huge coordinates (must clamp cleanly without overflow)
    mesh.add_colored_rect(Rect::from_min_max(Pos2::new(-1e30, -1e30), Pos2::new(1e30, 1e30)), Color32::from_rgba_premultiplied(1, 2, 3, 10));
    // NaN UV quad
    mesh.add_rect_with_uv(
        Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(8.0, 8.0)),
        Rect::from_min_max(Pos2::new(f32::NAN, 0.0), Pos2::new(1.0, 1.0)),
        Color32::WHITE,
    );
    // Degenerate zero-area collinear triangle
    let b = mesh.vertices.len() as u32;
    mesh.vertices.push(Vertex { pos: Pos2::new(1.0, 1.0), uv: WHITE_UV, color: Color32::BLUE });
    mesh.vertices.push(Vertex { pos: Pos2::new(5.0, 5.0), uv: WHITE_UV, color: Color32::BLUE });
    mesh.vertices.push(Vertex { pos: Pos2::new(9.0, 9.0), uv: WHITE_UV, color: Color32::BLUE });
    mesh.indices.extend_from_slice(&[b, b + 1, b + 2]);
    // Out-of-bounds indices + dangling non-multiple-of-3 tail
    mesh.indices.extend_from_slice(&[999_999, u32::MAX, 0, 1, 2]);

    let prim = ClippedPrimitive { clip_rect: Rect::EVERYTHING, primitive: Primitive::Mesh(mesh) };
    let mut px = vec![0u32; 32 * 32];
    let _ = raster::paint(&mut Target { pixels: &mut px, width: 32, height: 32, stride: 32 }, &[prim.clone()], &textures, 1.0);

    // Malformed / truncated targets must never panic
    let mut small = vec![0u32; 7];
    let mut t_small = Target { pixels: &mut small, width: 16, height: 16, stride: 16 };
    t_small.clear(Color32::WHITE);
    let _ = raster::paint(&mut t_small, &[prim.clone()], &textures, 1.0);

    let mut empty_tex = Textures::new();
    let mut dz = TexturesDelta::default();
    dz.set.insert(TextureId::Managed(0), [ImageDelta::full(egui::ColorImage::new([0, 0], vec![]), TextureOptions::NEAREST)].into_iter().collect());
    empty_tex.set(&dz);
    empty_tex.free(&mut dz);
    let stats = raster::paint(&mut Target { pixels: &mut px, width: 32, height: 32, stride: 32 }, &[prim], &empty_tex, 1.0);
    assert_eq!(stats.pixels, 0);

    // Huge mesh stress test: 20,000 quads (40,000 triangles)
    let mut huge = Mesh::default();
    for i in 0..20_000usize {
        let x = ((i * 7) % 240) as f32;
        let y = ((i * 11) % 120) as f32;
        huge.add_colored_rect(Rect::from_min_size(Pos2::new(x, y), egui::vec2(8.0, 6.0)), Color32::from_rgba_premultiplied(20, 40, 60, 128));
    }
    let mut big_px = vec![0u32; 256 * 128];
    let h_stats = raster::paint(
        &mut Target { pixels: &mut big_px, width: 256, height: 128, stride: 256 },
        &[ClippedPrimitive { clip_rect: Rect::EVERYTHING, primitive: Primitive::Mesh(huge) }],
        &textures,
        1.0,
    );
    assert_eq!(h_stats.triangles, 40_000);
    assert_eq!(h_stats.pixels, 20_000 * 48);
}

#[test]
fn noir_text_edit_utf8_and_shared_spell_no_regression() {
    let ctx = sex_egui::new_context();
    let mut painter = Painter::new();
    let mut pixels = vec![0u32; 320 * 160];
    let mut a = String::from("café naïve recieve über teh speling mistak");
    let mut b = String::from("second feild with recieve");
    for i in 0..3 {
        let out = ctx.run_ui(raw_input(320, 160, 1.0, 1.0, i as f64 * 0.1, vec![]), |ui| {
            ui.add(sex_egui::NoirTextEdit::multiline(&mut a));
            ui.add(sex_egui::NoirTextEdit::singleline(&mut b));
        });
        let stats = painter.paint(&ctx, out, &mut Target { pixels: &mut pixels, width: 320, height: 160, stride: 320 });
        assert!(stats.pixels > 0);
    }
    // Clipboard reuse check (zero-alloc on repeated set)
    sex_egui::set_clipboard(&ctx, "alpha");
    sex_egui::set_clipboard(&ctx, "alpha");
    assert_eq!(sex_egui::clipboard_text(&ctx), "alpha");
    sex_egui::set_clipboard(&ctx, "beta");
    assert_eq!(sex_egui::clipboard_text(&ctx), "beta");
}

#[test]
fn bench_before_vs_after_release() {
    let (w, h) = (1280usize, 800usize);
    let atlas = make_atlas(256, 256, true);

    // 1. Solid opaque + translucent dashboard quads
    let mut solid_mesh = Mesh::default();
    solid_mesh.add_colored_rect(Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 800.0)), Color32::from_rgb(11, 13, 18));
    for row in 0..8 {
        for col in 0..8 {
            let x = 20.0 + col as f32 * 155.0;
            let y = 20.0 + row as f32 * 95.0;
            solid_mesh.add_colored_rect(Rect::from_min_size(Pos2::new(x, y), egui::vec2(140.0, 80.0)), Color32::from_rgba_premultiplied(28, 34, 48, 220));
            solid_mesh.add_colored_rect(Rect::from_min_size(Pos2::new(x + 8.0, y + 8.0), egui::vec2(124.0, 24.0)), Color32::from_rgba_premultiplied(90, 40, 60, 128));
        }
    }
    let solid_prims = vec![ClippedPrimitive { clip_rect: Rect::EVERYTHING, primitive: Primitive::Mesh(solid_mesh) }];

    // 2. Dense font-atlas 1:1 glyph quads (4,000 glyphs)
    let mut glyph_mesh = Mesh::default();
    for i in 0..4_000usize {
        let x = (i % 100) as f32 * 12.0 + 16.0;
        let y = (i / 100) as f32 * 18.0 + 16.0;
        let u0 = ((i % 16) * 12 + 8) as f32 / 256.0;
        let v0 = (((i / 16) % 6) * 16 + 8) as f32 / 256.0;
        glyph_mesh.add_rect_with_uv(
            Rect::from_min_size(Pos2::new(x, y), egui::vec2(10.0, 14.0)),
            Rect::from_min_max(Pos2::new(u0, v0), Pos2::new(u0 + 10.0 / 256.0, v0 + 14.0 / 256.0)),
            Color32::from_rgb(236, 240, 248),
        );
    }
    let glyph_prims = vec![ClippedPrimitive { clip_rect: Rect::EVERYTHING, primitive: Primitive::Mesh(glyph_mesh) }];

    // 3. Scaled bilinear textured quads
    let mut tex_mesh = Mesh::default();
    for i in 0..64usize {
        let x = (i % 8) as f32 * 150.0 + 20.0;
        let y = (i / 8) as f32 * 92.0 + 20.0;
        tex_mesh.add_rect_with_uv(
            Rect::from_min_size(Pos2::new(x, y), egui::vec2(120.0, 72.0)),
            Rect::from_min_max(Pos2::new(0.0, 0.5), Pos2::new(0.35, 0.85)),
            Color32::WHITE,
        );
    }
    let tex_prims = vec![ClippedPrimitive { clip_rect: Rect::EVERYTHING, primitive: Primitive::Mesh(tex_mesh) }];

    // 4. General AA-fringe / gradient triangles
    let mut tri_mesh = Mesh::default();
    for i in 0..2_000usize {
        let x = (i % 50) as f32 * 24.0 + 10.0;
        let y = (i / 50) as f32 * 18.0 + 10.0;
        let b = tri_mesh.vertices.len() as u32;
        tri_mesh.vertices.push(Vertex { pos: Pos2::new(x, y), uv: WHITE_UV, color: Color32::from_rgba_premultiplied(120, 160, 240, 200) });
        tri_mesh.vertices.push(Vertex { pos: Pos2::new(x + 22.0, y + 4.0), uv: WHITE_UV, color: Color32::from_rgba_premultiplied(60, 90, 180, 100) });
        tri_mesh.vertices.push(Vertex { pos: Pos2::new(x + 6.0, y + 16.0), uv: WHITE_UV, color: Color32::TRANSPARENT });
        tri_mesh.indices.extend_from_slice(&[b, b + 1, b + 2]);
    }
    let tri_prims = vec![ClippedPrimitive { clip_rect: Rect::EVERYTHING, primitive: Primitive::Mesh(tri_mesh) }];

    // 5. Real egui_demo_lib 1280x800 frame
    let ctx = sex_egui::new_context();
    let mut demo = egui_demo_lib::DemoWindows::default();
    let mut demo_tex = Textures::new();
    let mut demo_prims = Vec::new();
    let mut last_demo_delta = TexturesDelta::default();
    for i in 0..3 {
        let mut out = ctx.run_ui(raw_input(w, h, 1.0, 1.0, i as f64 * 0.1, vec![]), |u| demo.ui(u));
        demo_tex.set(&out.textures_delta);
        demo_prims = ctx.tessellate(out.shapes, out.pixels_per_point);
        if i < 2 {
            demo_tex.free(&mut out.textures_delta);
        } else {
            last_demo_delta = out.textures_delta;
        }
    }

    let iters = if cfg!(debug_assertions) { 1usize } else { 15usize };
    let mut buf = vec![0x000B_0D12u32; w * h];

    let mut run_bench = |name: &str, prims: &[ClippedPrimitive], tex: &Textures| {
        // Warmup
        let _ = raster::paint(&mut Target { pixels: &mut buf, width: w, height: h, stride: w }, prims, tex, 1.0);
        let t0 = Instant::now();
        let mut acc_before = 0usize;
        for _ in 0..iters {
            let s = reference_before::paint(
                &mut Target { pixels: &mut buf, width: w, height: h, stride: w },
                black_box(prims),
                black_box(tex),
                black_box(1.0),
            );
            acc_before ^= s.pixels ^ (buf[w * 10 + 10] as usize);
        }
        let dt_before = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        black_box(acc_before);

        let t1 = Instant::now();
        let mut acc_after = 0usize;
        for _ in 0..iters {
            let s = raster::paint(
                &mut Target { pixels: &mut buf, width: w, height: h, stride: w },
                black_box(prims),
                black_box(tex),
                black_box(1.0),
            );
            acc_after ^= s.pixels ^ (buf[w * 10 + 10] as usize);
        }
        let dt_after = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        black_box(acc_after);
        eprintln!(
            "[bench] {name:<28} BEFORE={dt_before:8.1} us  AFTER={dt_after:8.1} us  speedup={:.2}x",
            dt_before / dt_after.max(0.001)
        );
    };

    run_bench("solid_quads_1280x800", &solid_prims, &atlas);
    run_bench("glyph_quads_4000x_1to1", &glyph_prims, &atlas);
    run_bench("bilinear_scaled_quads", &tex_prims, &atlas);
    run_bench("aa_gradient_triangles", &tri_prims, &atlas);
    run_bench("egui_demo_1280x800_frame", &demo_prims, &demo_tex);
    demo_tex.free(&mut last_demo_delta);

    // 6. Partial texture atlas patch (256x128 patch into 1024x1024 atlas)
    let mut old_t = reference_before::OldTextures::default();
    let mut new_t = Textures::new();
    let full = egui::ColorImage::new([1024, 1024], vec![Color32::TRANSPARENT; 1024 * 1024]);
    let mut df = TexturesDelta::default();
    df.set.insert(TextureId::Managed(0), [ImageDelta::full(full, TextureOptions::LINEAR)].into_iter().collect());
    old_t.set(&df);
    new_t.set(&df);
    df.clear();
    let patch_img = egui::ColorImage::new([256, 128], vec![Color32::from_rgba_premultiplied(200, 200, 200, 200); 256 * 128]);
    let mut dp = TexturesDelta::default();
    dp.set.insert(TextureId::Managed(0), [ImageDelta::partial([128, 64], patch_img, TextureOptions::LINEAR)].into_iter().collect());
    let tex_iters = if cfg!(debug_assertions) { 5usize } else { 200usize };
    let t0 = Instant::now();
    for _ in 0..tex_iters {
        old_t.set(black_box(&dp));
    }
    let dt_old_tex = t0.elapsed().as_secs_f64() * 1e6 / tex_iters as f64;
    let t1 = Instant::now();
    for _ in 0..tex_iters {
        new_t.set(black_box(&dp));
    }
    let dt_new_tex = t1.elapsed().as_secs_f64() * 1e6 / tex_iters as f64;
    dp.clear();
    eprintln!(
        "[bench] {:<28} BEFORE={dt_old_tex:8.1} us  AFTER={dt_new_tex:8.1} us  speedup={:.2}x",
        "partial_tex_patch_256x128",
        dt_old_tex / dt_new_tex.max(0.001)
    );

    // 7. keys::key lookup
    let key_iters = if cfg!(debug_assertions) { 2_000usize } else { 200_000usize };
    let t0 = Instant::now();
    let mut k_before = 0usize;
    for _ in 0..key_iters {
        for c in 0u8..=127u8 {
            if reference_before::key(black_box(c)).is_some() {
                k_before += 1;
            }
        }
    }
    let dt_k_before = t0.elapsed().as_secs_f64() * 1e6 / key_iters as f64;
    black_box(k_before);
    let t1 = Instant::now();
    let mut k_after = 0usize;
    for _ in 0..key_iters {
        for c in 0u8..=127u8 {
            if sex_egui::keys::key(black_box(c)).is_some() {
                k_after += 1;
            }
        }
    }
    let dt_k_after = t1.elapsed().as_secs_f64() * 1e6 / key_iters as f64;
    black_box(k_after);
    eprintln!(
        "[bench] {:<28} BEFORE={dt_k_before:8.3} us  AFTER={dt_k_after:8.3} us  speedup={:.2}x",
        "keys_lut_128_codes",
        dt_k_before / dt_k_after.max(0.0001)
    );
}
