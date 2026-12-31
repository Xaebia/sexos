// SPDX-License-Identifier: GPL-3.0-only
use organza::cpu::{self, channel_diff, mul255, over, scale};
use organza::push::{inc_header, Push};
use organza::scene::{encode, Item, Layer, Scaled};
use organza::twod::{m, Format, Op, Rect, Surface, TwoD, SUBCHANNEL};

/// (subchannel, method, data) triples back out of a pushbuffer.
fn decode(words: &[u32]) -> Vec<(u32, u32, u32)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let h = words[i];
        assert_eq!(h >> 29, 1, "only incrementing headers");
        let count = (h >> 16 & 0x1fff) as usize;
        let subc = h >> 13 & 7;
        let method = (h & 0x1fff) << 2;
        for k in 0..count { out.push((subc, method + 4 * k as u32, words[i + 1 + k])); }
        i += 1 + count;
    }
    out
}

fn last(stream: &[(u32, u32, u32)], method: u32) -> Option<u32> {
    stream.iter().rev().find(|(_, mm, _)| *mm == method).map(|t| t.2)
}

#[test]
fn header_matches_nvkpin_and_c56f() {
    // nvkpin's inc(0x5c, 3) on subchannel 0.
    assert_eq!(inc_header(0, 0x5c, 3), 1 << 29 | 3 << 16 | 0x5c >> 2);
    // SET_OBJECT on subchannel 3.
    assert_eq!(inc_header(3, 0, 1), 0x2001_6000);
}

#[test]
fn method_numbers_are_cl902d() {
    assert_eq!(m::SET_DST_FORMAT, 0x200);
    assert_eq!(m::SET_SRC_PITCH, 0x244);
    assert_eq!(m::SET_OPERATION, 0x2ac);
    assert_eq!(m::SET_BETA4, 0x2a8);
    assert_eq!(m::SET_PIXELS_FROM_MEMORY_SRC_X0_FRAC + 12, 0x8dc);
    assert_eq!(m::RENDER_SOLID_PRIM_POINT, 0x600);
}

#[test]
fn push_overflow_is_sticky() {
    let mut buf = [0u32; 4];
    let mut p = Push::new(&mut buf);
    p.mthd(3, 0x200, &[1, 2]);
    assert_eq!(p.len(), 3);
    p.mthd(3, 0x200, &[1, 2]);
    assert!(p.overflowed());
    p.mthd(3, 0x200, &[1]);
    assert_eq!(p.len(), 3);
}

#[test]
fn blend_math() {
    for a in 0..=255u32 { for b in 0..=255u32 {
        assert_eq!(mul255(a, b), (a * b * 2 + 255) / 510, "{a} {b}");
    } }
    assert_eq!(over(0xff10_2030, 0x0000_0000), 0xff10_2030);
    assert_eq!(over(0xff10_2030, 0xff40_5060), 0xff40_5060);
    // Half-transparent white over black: 0x80 grey, opaque.
    assert_eq!(over(0xff00_0000, 0x8080_8080), 0xff80_8080);
    assert_eq!(scale(0xffff_ffff, 128), 0x8080_8080);
    assert_eq!(channel_diff(0x01020304, 0x01020306), 2);
}

fn wall() -> Surface { Surface::packed(0x1_3100_0000, 1920, 1080, Format::Xrgb8888) }
fn target() -> Surface { Surface::packed(0x1_3000_0000, 1920, 1080, Format::Argb8888) }

#[test]
fn surfaces() {
    assert_eq!(target().pitch, 7680);
    assert!(target().valid());
    let odd = Surface::packed(0x1000, 641, 10, Format::Argb8888);
    assert_eq!(odd.pitch % 64, 0);
    assert!(odd.pitch >= 641 * 4);
}

#[test]
fn layer_clipping() {
    let win = Surface::packed(0x1_2100_0000, 640, 400, Format::Argb8888);
    let l = Layer { src: win, from: Rect::new(0, 0, 640, 400), x: -100, y: 1000, op: Op::Over, alpha: 255 };
    let (r, sx, sy) = l.placed(&Rect::new(0, 0, 1920, 1080)).unwrap();
    assert_eq!((r, sx, sy), (Rect::new(0, 1000, 540, 80), 100, 0));
    let gone = Layer { x: 1920, ..l };
    assert!(gone.placed(&Rect::new(0, 0, 1920, 1080)).is_none());
    let invisible = Layer { x: 0, alpha: 0, ..l };
    assert!(invisible.placed(&Rect::new(0, 0, 1920, 1080)).is_none());
}

#[test]
fn encode_frame() {
    let win = Surface::packed(0x1_2100_0000, 640, 400, Format::Argb8888);
    let items = [
        Item::Layer(Layer { src: wall(), from: Rect::new(0, 0, 1920, 1080), x: 0, y: 0, op: Op::Copy, alpha: 255 }),
        Item::Fill { rect: Rect::new(0, 0, 1920, 32), color: 0xff20_1018 },
        Item::Layer(Layer { src: win, from: Rect::new(0, 0, 640, 400), x: 100, y: 200, op: Op::Over, alpha: 255 }),
        Item::Layer(Layer { src: win, from: Rect::new(0, 0, 640, 400), x: 1700, y: 900, op: Op::Over, alpha: 128 }),
    ];
    let mut buf = vec![0u32; 1024];
    let mut p = Push::new(&mut buf);
    let mut e = TwoD::new();
    e.init(&mut p);
    encode(&mut e, &mut p, &target(), Rect::new(0, 0, 1920, 1080), &items);
    e.barrier(&mut p);
    assert!(!p.overflowed());
    let s = decode(p.words());
    assert!(s.iter().all(|t| t.0 == SUBCHANNEL));
    assert_eq!(s[0], (3, 0, 0x902d));
    // Three blits started (SRC_Y0_INT writes), one fill drawn (last point's Y).
    assert_eq!(s.iter().filter(|t| t.1 == 0x8dc).count(), 3);
    assert_eq!(s.iter().filter(|t| t.1 == 0x60c).count(), 1);
    // The second window is clipped to 220 x 180 and fades at 128.
    assert_eq!(last(&s, 0x8b8), Some(220));
    assert_eq!(last(&s, 0x8bc), Some(180));
    assert_eq!(last(&s, m::SET_BETA4), Some(0x8080_8080));
    assert_eq!(last(&s, m::SET_OPERATION), Some(6));
    // Wallpaper and window sources set once each.
    assert_eq!(s.iter().filter(|t| t.1 == m::SET_SRC_PITCH).count(), 2);
}

#[test]
fn reference_compose() {
    let win = Surface::packed(0x1_2100_0000, 4, 4, Format::Argb8888);
    let items = [
        Item::Fill { rect: Rect::new(0, 0, 8, 8), color: 0xff00_0000 },
        Item::Layer(Layer { src: win, from: Rect::new(0, 0, 4, 4), x: 2, y: 2, op: Op::Over, alpha: 255 }),
    ];
    let px = cpu::compose_pixel(&items, &Rect::new(0, 0, 8, 8), 3, 3, 0, |_, _, _| 0x8080_8080);
    assert_eq!(px, 0xff80_8080);
    let outside = cpu::compose_pixel(&items, &Rect::new(0, 0, 8, 8), 7, 7, 0, |_, _, _| 0x8080_8080);
    assert_eq!(outside, 0xff00_0000);
}

#[test]
fn wire_roundtrip_and_checks() {
    use organza::wire::*;
    let mut page = vec![0u8; PAGE_BYTES];
    let h = Header { sequence: 42, target: 1, clip: Rect::new(0, 0, 4000, 4000), sources: 0, items: 0 };
    let src = [Source { kind: SourceKind::AppPage, row: 3, page: 1, opaque: true, width: 640, height: 400, pitch: 2560, va: 0x7000_0000, program: 77, offset: 0 }];
    let items = [
        WireItem { source: 0, op: Op::Copy, alpha: 255, dst: Rect::new(0, 0, 1920, 36), sx: 0, sy: 0, color: 0xff181018, sw: 0, sh: 0 },
        WireItem { source: 1, op: Op::Copy, alpha: 255, dst: Rect::new(-20, 100, 640, 400), sx: 0, sy: 0, color: 0, sw: 0, sh: 0 },
    ];
    assert!(Page::encode(&mut page, &h, &src, &items));
    let mut s = [None; MAX_SOURCES];
    let mut it = [None; MAX_ITEMS];
    let got = Page::decode(&page, 1920, 1080, &mut s, &mut it).unwrap();
    assert_eq!((got.sequence, got.target, got.items, got.sources), (42, 1, 2, 1));
    assert_eq!(got.clip, Rect::new(0, 0, 1920, 1080));
    assert_eq!(s[0], Some(src[0]));
    assert_eq!(it[1], Some(items[1]));
    assert_eq!(it[2], None);
    // An item naming an undeclared source is refused.
    let bad = [WireItem { source: 2, ..items[1] }];
    assert!(Page::encode(&mut page, &h, &src, &bad));
    assert!(Page::decode(&page, 1920, 1080, &mut s, &mut it).is_none());
    page[0] = 0;
    assert!(Page::decode(&page, 1920, 1080, &mut s, &mut it).is_none());
}

#[test]
fn wire_client_image_roundtrip_and_checks() {
    use organza::wire::*;
    let mut page = vec![0u8; PAGE_BYTES];
    let h = Header { sequence: 7, target: 0, clip: Rect::new(0, 0, 1920, 1080), sources: 0, items: 0 };
    let img = Source { kind: SourceKind::ClientImage, row: 2, page: 0, opaque: true, width: 1280, height: 720,
        pitch: 5120, va: 0x51, program: 61, offset: 0x40_0000 };
    let items = [WireItem { source: 1, op: Op::Copy, alpha: 255, dst: Rect::new(100, 80, 1280, 720), sx: 0, sy: 0, color: 0, sw: 0, sh: 0 }];
    let mut s = [None; MAX_SOURCES];
    let mut it = [None; MAX_ITEMS];
    assert!(Page::encode(&mut page, &h, &[img], &items));
    assert_eq!(Page::decode(&page, 1920, 1080, &mut s, &mut it).unwrap().sources, 1);
    assert_eq!(s[0], Some(img));
    // A client image must name its program and object, stay 4 KiB offset & 64 B pitch aligned, and not overflow.
    assert!(Page::encode(&mut page, &h, &[Source { program: 0, ..img }], &items));
    assert!(Page::decode(&page, 1920, 1080, &mut s, &mut it).is_none());
    assert!(Page::encode(&mut page, &h, &[Source { va: 0, ..img }], &items));
    assert!(Page::decode(&page, 1920, 1080, &mut s, &mut it).is_none());
    assert!(Page::encode(&mut page, &h, &[Source { offset: 4, ..img }], &items));
    assert!(Page::decode(&page, 1920, 1080, &mut s, &mut it).is_none());
    assert!(Page::encode(&mut page, &h, &[Source { pitch: 5124, ..img }], &items));
    assert!(Page::decode(&page, 1920, 1080, &mut s, &mut it).is_none());
    assert!(Page::encode(&mut page, &h, &[Source { pitch: u32::MAX, ..img }], &items));
    assert!(Page::decode(&page, 1920, 1080, &mut s, &mut it).is_none());
}

mod deferred {
    use organza::defer::{Deferred, Piece, Run};
    use organza::Rect;

    fn run(y: u16, x0: u16, x1: u16, sx: u16, sy: u16) -> Run { Run { y, x0, x1, source: 1, sx, sy } }

    #[test]
    fn window_rows_become_one_rect() {
        let mut d = Deferred::<64>::new();
        for y in 0..10u16 { assert!(d.push(run(100 + y, 50, 250, 0, y))); }
        let mut out = [Piece::EMPTY; 4];
        assert_eq!(d.pieces(&mut out), Some(1));
        assert_eq!(out[0].dst, Rect::new(50, 100, 200, 10));
        assert_eq!((out[0].sx, out[0].sy), (0, 0));
    }

    #[test]
    fn refuses_going_back_up_and_overflow() {
        let mut d = Deferred::<2>::new();
        assert!(d.push(run(5, 0, 10, 0, 0)));
        assert!(!d.push(run(4, 0, 10, 0, 0)));
        assert!(!d.push(run(6, 3, 3, 0, 0)));
        assert!(d.push(run(6, 0, 10, 0, 1)));
        assert!(!d.push(run(7, 0, 10, 0, 2)));
    }

    #[test]
    fn take_middle_splits_and_keeps_row_together() {
        let mut d = Deferred::<8>::new();
        d.push(run(1, 0, 100, 10, 20));
        d.push(run(2, 0, 100, 10, 21));
        d.push(run(2, 200, 300, 0, 0));
        let mut got = [Run::EMPTY; 4];
        let mut k = 0;
        assert_eq!(d.take(2, 40, 60, |r| { got[k] = *r; k += 1; }), 1);
        assert_eq!(got[0], Run { y: 2, x0: 40, x1: 60, source: 1, sx: 50, sy: 21 });
        assert_eq!(d.runs(), &[run(1, 0, 100, 10, 20), run(2, 0, 40, 10, 21), run(2, 60, 100, 70, 21), run(2, 200, 300, 0, 0)]);
        // Row 1 untouched by a take on row 2; whole-run take removes it.
        assert_eq!(d.take(1, 0, 1000, |_| {}), 1);
        assert_eq!(d.runs().len(), 3);
        assert_eq!(d.take(2, 0, 1000, |_| {}), 3);
        assert!(d.is_empty());
    }

    #[test]
    fn take_when_full_hands_back_right_part() {
        let mut d = Deferred::<1>::new();
        d.push(run(0, 0, 100, 0, 0));
        let mut widths = [0usize; 2];
        let mut k = 0;
        assert_eq!(d.take(0, 10, 20, |r| { widths[k] = r.width(); k += 1; }), 2);
        assert_eq!(widths, [10, 80]);
        assert_eq!(d.runs(), &[run(0, 0, 10, 0, 0)]);
    }

    #[test]
    fn cut_window_gives_extra_rects_not_wrong_ones() {
        // A window whose middle rows are split by a shadow taken back on row 3.
        let mut d = Deferred::<64>::new();
        for y in 0..6u16 {
            d.push(run(y, 0, 100, 0, y));
            if y == 3 { d.take(3, 30, 40, |_| {}); }
        }
        let mut out = [Piece::EMPTY; 8];
        let n = d.pieces(&mut out).unwrap();
        // Every remaining pixel covered exactly once, from the right place.
        let mut cover = [[0u8; 100]; 6];
        for p in &out[..n] {
            for y in p.dst.y..p.dst.y + p.dst.h {
                for x in p.dst.x..p.dst.x + p.dst.w {
                    cover[y as usize][x as usize] += 1;
                    assert_eq!(p.sx + (x - p.dst.x), x);
                    assert_eq!(p.sy + (y - p.dst.y), y);
                }
            }
        }
        for y in 0..6 { for x in 0..100 { assert_eq!(cover[y][x], u8::from(!(y == 3 && (30..40).contains(&x)))); } }
        assert!(n <= 5);
    }
}

#[test]
fn scaled_image_upscales_in_one_copy() {
    // A 1280x720 game image stretched to a 1920x1080 window at (100, 50);
    // Display hands the visible part as a piece at stretched position (ox, oy).
    let img = Surface { va: 0x3_0000_0000, pitch: 5120, width: 1280, height: 720, format: Format::Xrgb8888 };
    let target = Surface::packed(0x1_0000_0000, 2560, 1440, Format::Xrgb8888);
    let sc = Scaled { src: img, shown_w: 1920, shown_h: 1080, dst: Rect::new(100 + 960, 50, 960, 1080),
        ox: 960, oy: 0, op: Op::Copy, alpha: 255 };
    let mut words = [0u32; 512];
    let mut p = Push::new(&mut words);
    let mut e = TwoD::new();
    encode(&mut e, &mut p, &target, Rect::new(0, 0, 2560, 1440), &[Item::Scaled(sc)]);
    let s = decode(p.words());
    let du = (1280u64 << 32) / 1920;
    let dv = (720u64 << 32) / 1080;
    assert_eq!(last(&s, m::SET_PIXELS_FROM_MEMORY_DU_DX_FRAC), Some(du as u32));
    // Source x0 = 960 stretched pixels in = 640 image pixels (32.32), y0 = 0.
    let x0 = 960 * du;
    let at = s.iter().rposition(|t| t.1 == m::SET_PIXELS_FROM_MEMORY_SRC_X0_FRAC).unwrap();
    assert_eq!((s[at].2, s[at + 1].2, s[at + 2].2, s[at + 3].2), (x0 as u32, (x0 >> 32) as u32, 0, 0));
    assert_eq!(dv >> 32, 0);
    // Clipping by the frame trims dst and moves the stretched origin with it.
    let clip = Rect::new(0, 0, 1500, 1000);
    assert_eq!(sc.placed(&clip), Some((Rect::new(1060, 50, 440, 950), 960, 0)));
    let left = Scaled { dst: Rect::new(-20, 0, 960, 540), ox: 0, oy: 0, ..sc };
    assert_eq!(left.placed(&clip), Some((Rect::new(0, 0, 940, 540), 20, 0)));
    // CPU reference samples the image pixel under each centre: stretched x 1500
    // of a 1.5x stretch is image x 1000.
    let px = cpu::compose_pixel(&[Item::Scaled(sc)], &Rect::new(0, 0, 2560, 1440), 100 + 1500, 50, 0,
        |_, u, v| (u as u32) << 8 | v as u32);
    assert_eq!(px, 0xff00_0000 | 1000 << 8);
}

#[test]
fn wire_scaled_item_roundtrip_and_checks() {
    use organza::wire::*;
    let mut page = vec![0u8; PAGE_BYTES];
    let h = Header { sequence: 9, target: 0, clip: Rect::new(0, 0, 1920, 1080), sources: 0, items: 0 };
    let img = Source { kind: SourceKind::ClientImage, row: 2, page: 0, opaque: true, width: 1280, height: 720,
        pitch: 5120, va: 0x51, program: 61, offset: 0 };
    let item = WireItem { source: 1, op: Op::Copy, alpha: 255, dst: Rect::new(0, 0, 1920, 1080), sx: 0, sy: 0, color: 0, sw: 1920, sh: 1080 };
    let mut s = [None; MAX_SOURCES];
    let mut it = [None; MAX_ITEMS];
    assert!(Page::encode(&mut page, &h, &[img], &[item]));
    Page::decode(&page, 1920, 1080, &mut s, &mut it).unwrap();
    assert_eq!(it[0], Some(item));
    // Only one of the two stretch sizes, or a stretched fill, is refused.
    for bad in [WireItem { sh: 0, ..item }, WireItem { source: 0, ..item }] {
        assert!(Page::encode(&mut page, &h, &[img], &[bad]));
        assert!(Page::decode(&page, 1920, 1080, &mut s, &mut it).is_none());
    }
}
