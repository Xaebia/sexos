// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Five small pictures drawn through [`crate::render`] and compared, pixel by pixel, with
//! what Vulkan's rules say must be there. Used by the simulator's tests and on the x17.

use alloc::vec;
use alloc::vec::Vec;

use crate::device::{Bound, Buffer, Device, Error, Image, Queue};
use crate::draw::{Area, Blend, Compare, Cull, Index, Samples, State, COLORS};
use crate::image::{Format, Sampler};
use crate::render::{Color, Draw, Pass};
use crate::tiled::Shape;
use sex_bobbin::{samples, sm86::TexDim};

const WIDTH: u32 = 128;
const HEIGHT: u32 = 64;
const FLOATS: usize = 9;

/// A vertex: its place in pixels, its depth and w, a color and a second place.
#[derive(Clone, Copy)]
struct Corner {
    at: [f64; 2],
    z: f64,
    w: f64,
    color: [f64; 3],
    place: [f64; 2],
}

fn corner(at: [f64; 2], z: f64, w: f64, color: [f64; 3], place: [f64; 2]) -> Corner {
    Corner { at, z, w, color, place }
}

/// Corners seen counterclockwise are a front.
fn scene() -> [[Corner; 3]; 4] {
    let red = [1.0, 0.0, 0.0];
    let green = [0.0, 1.0, 0.0];
    let blue = [0.0, 0.25, 1.0];
    [
        // Leans into the distance: only right if colors are divided by w.
        [
            corner([4.5, 3.25], 0.25, 1.0, red, [0.0, 0.0]),
            corner([20.0, 60.5], 0.25, 2.0, green, [0.5, 0.0]),
            corner([90.75, 10.0], 0.25, 4.0, blue, [0.0, 0.5]),
        ],
        // Number 1 shows gl_FragCoord. Its edges run through pixel centers.
        [
            corner([80.5, 32.5], 0.125, 1.0, red, [0.0; 2]),
            corner([80.5, 56.5], 0.5, 1.0, red, [0.0; 2]),
            corner([120.5, 56.5], 0.875, 1.0, red, [0.0; 2]),
        ],
        // Half behind the first; the rest of it is cut to a disk.
        [
            corner([10.0, 40.0], 0.0, 1.0, blue, [-2.0, 1.5]),
            corner([70.0, 62.0], 0.5, 1.0, blue, [2.0, 1.5]),
            corner([64.0, 2.0], 0.75, 1.0, red, [0.5, -2.0]),
        ],
        // Shows its back: not there.
        [
            corner([1.0, 1.0], 0.0, 1.0, green, [0.0; 2]),
            corner([127.0, 1.0], 0.0, 1.0, green, [0.0; 2]),
            corner([1.0, 63.0], 0.0, 1.0, green, [0.0; 2]),
        ],
    ]
}

/// A square of two triangles over `[x, y, x + side, y + side]`, all of an image on it.
fn square(x: f64, y: f64, side: f64) -> [Corner; 4] {
    [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]].map(|p| corner([x + p[0] * side, y + p[1] * side], 0.0, 1.0, [1.0; 3], p))
}
const SQUARE: [u32; 6] = [0, 1, 2, 2, 1, 3];

/// The vertices as the shader reads them, for a target of `size`.
fn words(corners: &[Corner], size: [f64; 2]) -> Vec<u32> {
    let mut out = Vec::with_capacity(corners.len() * FLOATS);
    for c in corners {
        let clip = [(c.at[0] * 2.0 / size[0] - 1.0) * c.w, (c.at[1] * 2.0 / size[1] - 1.0) * c.w, c.z * c.w, c.w];
        out.extend(clip.iter().chain(&c.color).chain(&c.place).map(|v| (*v as f32).to_bits()));
    }
    out
}

/// The weights of a front's corners at a place, and whether the place is the triangle's:
/// one on an edge belongs to the triangle below or to the right of it.
fn weights(t: &[Corner; 3], p: [f64; 2]) -> Option<([f64; 3], bool)> {
    // Twice the area of p, a, b; positive when the three go clockwise as seen.
    let side = |a: [f64; 2], b: [f64; 2]| (a[0] - p[0]) * (b[1] - p[1]) - (b[0] - p[0]) * (a[1] - p[1]);
    let area = (t[1].at[0] - t[0].at[0]) * (t[2].at[1] - t[0].at[1]) - (t[2].at[0] - t[0].at[0]) * (t[1].at[1] - t[0].at[1]);
    if area >= 0.0 {
        return None;
    }
    let (mut out, mut inside) = ([0.0; 3], true);
    for k in 0..3 {
        // Seen counterclockwise: from b to a goes clockwise.
        let (a, b) = (t[(k + 1) % 3].at, t[(k + 2) % 3].at);
        let e = -side(a, b);
        let owns = (a[1] == b[1] && a[0] > b[0]) || a[1] < b[1];
        inside &= e > 0.0 || e == 0.0 && owns;
        out[k] = e / -area;
    }
    Some((out, inside))
}

/// What a pixel must hold: red, green, blue, alpha, and its depth. `None` where a hair's
/// breadth decides.
type Pixel = Option<([f64; 4], f64)>;

/// A pixel after the first `count` triangles.
fn scene_pixel(x: u32, y: u32, count: usize) -> Pixel {
    scene_sample(x, y, [0.5; 2], count)
}

/// The same at one place of the pixel. The shader still sees the pixel's middle, even
/// where that is not the triangle's.
fn scene_sample(x: u32, y: u32, at: [f64; 2], count: usize) -> Pixel {
    let [middle, place] = [[0.5; 2], at].map(|p| [f64::from(x) + p[0], f64::from(y) + p[1]]);
    let (mut color, mut depth) = (CLEAR, 1.0);
    for (n, t) in scene().iter().take(count).enumerate() {
        let (Some((here, true)), Some((b, _))) = (weights(t, place), weights(t, middle)) else { continue };
        let deep = |b: [f64; 3]| (0..3).map(|k| b[k] * t[k].z).sum::<f64>();
        let z = deep(here);
        let over_w: f64 = (0..3).map(|k| b[k] / t[k].w).sum();
        let spread = |v: &dyn Fn(&Corner) -> f64| (0..3).map(|k| b[k] / t[k].w * v(&t[k])).sum::<f64>() / over_w;
        let place = [spread(&|c| c.place[0]), spread(&|c| c.place[1])];
        let round = place[0] * place[0] + place[1] * place[1] - 1.0;
        if (round > -2e-3 && round < 2e-3) || (z - depth > -1e-4 && z - depth < 1e-4) {
            return None;
        }
        if round > 0.0 || z >= depth {
            continue;
        }
        depth = z;
        let part = |v: u32| f64::from(v % 8) / 8.0 + 0.0625;
        color = if n == 1 { [part(x), part(y), deep(b), 1.0] } else { [spread(&|c| c.color[0]), spread(&|c| c.color[1]), spread(&|c| c.color[2]), 1.0] };
    }
    Some((color, depth))
}

fn near(got: f64, want: f64, slack: f64) -> bool {
    let d = got - want;
    d >= -slack && d <= slack
}

/// Bad pixels of a picture with 8 bits for each of 4 channels.
fn compare(got: &[u8], want: impl Fn(u32, u32) -> Option<[f64; 4]>) -> usize {
    let bad = |(i, px): (usize, &[u8])| {
        let (x, y) = (i as u32 % WIDTH, i as u32 / WIDTH);
        // Rounding, and the 1/256 of a texel the interpolators may be off.
        want(x, y).is_some_and(|w| (0..4).any(|c| !near(f64::from(px[c]), w[c] * 255.0, 1.51)))
    };
    got.chunks_exact(4).enumerate().filter(|e| bad((e.0, e.1))).count()
}

/// How many pixels of each picture are wrong.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Wrong {
    /// Four triangles: perspective, flat and smooth inputs, gl_FragCoord, discard, a
    /// culled one; and the depths they leave.
    pub scene: usize,
    pub depth: usize,
    /// The first picture and a texture's own small levels, on two indexed squares, each
    /// blended half dark by a second instance; a viewport and a scissor.
    pub posters: usize,
    /// One triangle into a linear image.
    pub linear: usize,
    /// Pixels wrong in any of four color targets of different formats drawn at once, or
    /// in the depth the shader made.
    pub targets: usize,
    /// The first picture with four samples a pixel: wrong samples, then pixels that are
    /// not the middle of theirs.
    pub samples: usize,
    pub resolved: usize,
}

impl Wrong {
    pub fn total(&self) -> usize {
        self.scene + self.depth + self.posters + self.linear + self.targets + self.samples + self.resolved
    }
}

fn picture(dim_levels: u32, side: [u32; 2], format: Format) -> Shape {
    Shape { dim: TexDim::D2, width: side[0], height: side[1], depth: 1, layers: 1, levels: dim_levels, format }
}

fn on(target: &Image) -> Color<'_> {
    Color { target: target.into(), clear: Some(CLEAR.map(|v| (v as f32).to_bits())) }
}

fn push(base: u32) -> [u32; 17] {
    let mut p = [0; 17];
    for k in 0..4 {
        p[5 * k] = 1f32.to_bits();
    }
    p[16] = base;
    p
}

const CLEAR: [f64; 4] = [0.2, 0.4, 0.6, 0.8];
/// The posters' places and sides, such that pixels look at the middle of texels.
const POSTERS: [[f64; 3]; 2] = [[3.125, 5.25, 32.0], [40.0, 7.0, 32.0]];
/// Where the posters' own viewport starts; the scissor cuts the second one.
const SHIFT: [u32; 2] = [16, 8];
const CUT: [u32; 4] = [10, 4, 70, 200];
/// The mipmapped texture: this many texels a side, so its square shows level 2.
const SIDE: u32 = 128;
const LEVEL_COLOR: [[u8; 4]; 4] = [[255, 0, 0, 255], [0, 255, 0, 255], [40, 80, 160, 255], [255, 255, 0, 255]];

pub fn run<Q: Queue>(dev: &mut Device<Q>) -> Result<Wrong, Error> {
    let rgba8 = Format::from_vk(37).ok_or(Error::Bindings)?;
    let float = Format::from_vk(100).ok_or(Error::Bindings)?;
    let first = dev.create_target(picture(1, [WIDTH, HEIGHT], rgba8))?;
    let depth = dev.create_target(picture(1, [WIDTH, HEIGHT], float))?;
    let second = dev.create_target(picture(1, [WIDTH, HEIGHT], rgba8))?;
    let third = dev.create_image(WIDTH, HEIGHT, rgba8)?;
    let levels = dev.create_target(picture(4, [SIDE, SIDE], rgba8))?;
    for (l, color) in LEVEL_COLOR.iter().enumerate() {
        let n = (SIDE >> l) as usize;
        dev.write_level(&levels, l as u32, 0, &color.repeat(n * n))?;
    }
    let sampler = dev.create_sampler(&Sampler::NEAREST)?;

    let size = [f64::from(WIDTH), f64::from(HEIGHT)];
    let mut corners: Vec<Corner> = scene().concat();
    let squares = corners.len() as u32;
    corners.extend(POSTERS.iter().flat_map(|&[x, y, side]| square(x, y, side)));
    let data = words(&corners, size);
    let vertices = dev.create_local_buffer(4 * data.len() as u64)?;
    dev.write(&vertices, 0, &data)?;
    let indices = dev.create_local_buffer(4 * 12)?;
    // The second square's come first: `first` must count.
    let order: Vec<u32> = SQUARE.iter().map(|i| i + 4).chain(SQUARE).collect();
    dev.write(&indices, 0, &order)?;

    let solid = State { cull: Cull::Back, depth: Some(Compare::Less), ..State::default() };
    let scene_pipe = dev.create_graphics_pipeline(&samples::scene_vert(), &samples::scene_frag(), solid)?;
    let glass = State { blend: [Some(Blend::OVER); COLORS], ..State::default() };
    let poster_pipe = dev.create_graphics_pipeline(&samples::scene_vert(), &samples::poster_frag(), glass)?;

    let mut c = dev.commands();
    c.begin(&Pass { colors: &[on(&first)], depth: Some((&depth).into()), clear_depth: Some(1.0), ..Pass::default() })?;
    c.draw(dev, &scene_pipe, &[&[Bound::Buffer(&vertices)]], &push(0), Draw::vertices(12))?;
    c.end()?;
    c.begin(&Pass { colors: &[on(&second)], ..Pass::default() })?;
    c.viewport(Area { x: SHIFT[0] as f32, y: SHIFT[1] as f32, width: WIDTH as f32, height: HEIGHT as f32, near: 0.0, far: 1.0 })?;
    c.scissor(Some(CUT))?;
    for (n, image) in [&levels, &first].into_iter().enumerate() {
        let sets = [Bound::Buffer(&vertices), Bound::Combined(image, &sampler)];
        c.draw(dev, &poster_pipe, &[&sets], &push(squares), Draw { first: 6 * n as u32, count: 6, instances: 2, indices: Some((&indices, Index::U32)) })?;
    }
    c.end()?;
    c.begin(&Pass { colors: &[on(&third)], ..Pass::default() })?;
    c.draw(dev, &scene_pipe, &[&[Bound::Buffer(&vertices)]], &push(0), Draw::vertices(3))?;
    c.end()?;
    dev.submit(c)?;

    let mut wrong = Wrong::default();
    let mut got = vec![0u8; (WIDTH * HEIGHT * 4) as usize];
    dev.read_level(&first, 0, 0, &mut got)?;
    let color = |x, y| scene_pixel(x, y, 4).map(|p| p.0);
    wrong.scene = compare(&got, color);
    let drawn = got.clone();
    dev.read_level(&depth, 0, 0, &mut got)?;
    wrong.depth = got
        .chunks_exact(4)
        .enumerate()
        .filter(|(i, z)| {
            let z = f32::from_le_bytes([z[0], z[1], z[2], z[3]]);
            scene_pixel(*i as u32 % WIDTH, *i as u32 / WIDTH, 4).is_some_and(|p| !near(f64::from(z), p.1, 1e-5))
        })
        .count();
    dev.read_level(&second, 0, 0, &mut got)?;
    wrong.posters = compare(&got, |x, y| Some(poster_pixel(x, y, &drawn)));
    let mut row = vec![0u32; got.len() / 4];
    read_linear(dev, &third, &mut row)?;
    let mut got: Vec<u8> = row.iter().flat_map(|w| w.to_le_bytes()).collect();
    wrong.linear = compare(&got, |x, y| scene_pixel(x, y, 1).map(|p| p.0));

    let [smooth, smooth_depth] = [rgba8, float].map(|f| dev.create_target(picture(1, [2 * WIDTH, 2 * HEIGHT], f)));
    let (smooth, smooth_depth) = (smooth?, smooth_depth?);
    let resolver = dev.create_resolver()?;
    let mut c = dev.commands();
    // Cleared with one sample a pixel, so a compressed target starts out compressed.
    c.begin(&Pass { colors: &[on(&smooth)], ..Pass::default() })?;
    c.end()?;
    c.begin(&Pass { colors: &[Color { clear: None, ..on(&smooth) }], depth: Some((&smooth_depth).into()), clear_depth: Some(1.0), samples: Samples::Four })?;
    c.draw(dev, &scene_pipe, &[&[Bound::Buffer(&vertices)]], &push(0), Draw::vertices(12))?;
    c.end()?;
    c.resolve(dev, &resolver, &smooth, (&first).into())?;
    dev.submit(c)?;
    let mut each = vec![0u8; 4 * got.len()];
    dev.read_level(&smooth, 0, 0, &mut each)?;
    dev.read_level(&first, 0, 0, &mut got)?;
    for (i, px) in got.chunks_exact(4).enumerate() {
        let (x, y) = (i as u32 % WIDTH, i as u32 / WIDTH);
        let mut sum = [0u32; 4];
        for (n, at) in [[0.375, 0.125], [0.875, 0.375], [0.125, 0.625], [0.625, 0.875]].into_iter().enumerate() {
            let n = n as u32;
            let texel = &each[4 * ((2 * y + n / 2) * 2 * WIDTH + 2 * x + n % 2) as usize..][..4];
            (0..4).for_each(|c| sum[c] += u32::from(texel[c]));
            // A color past the triangle's own is cut to what the format holds.
            let bad = |want: [f64; 4]| (0..4).any(|c| !near(f64::from(texel[c]), want[c].clamp(0.0, 1.0) * 255.0, 1.51));
            wrong.samples += scene_sample(x, y, at, 4).is_some_and(|w| bad(w.0)) as usize;
        }
        wrong.resolved += (0..4).any(|c| !near(f64::from(px[c]), f64::from(sum[c]) / 4.0, 1.51)) as usize;
    }

    dev.destroy_resolver(resolver)?;
    dev.destroy_graphics_pipeline(scene_pipe)?;
    dev.destroy_graphics_pipeline(poster_pipe)?;
    dev.destroy_sampler(sampler);
    for b in [vertices, indices] {
        dev.destroy_buffer(b)?;
    }
    for i in [first, depth, second, third, levels, smooth, smooth_depth] {
        dev.destroy_image(i)?;
    }
    wrong.targets = targets(dev)?;
    Ok(wrong)
}

/// Two instances of a square over four targets: the first adds up in its colors, the
/// second is only cleared, the third takes integers and the fourth has a mask on alpha,
/// which it doesn't have. 16-bit indices, an odd number of them before the first.
fn targets<Q: Queue>(dev: &mut Device<Q>) -> Result<usize, Error> {
    const SIDE: u32 = 64;
    // RGBA8, RGBA16F, RG32 of integers, R32F; and the depth.
    let mut images = Vec::new();
    for vk in [37, 97, 101, 100, 100] {
        images.push(dev.create_target(picture(1, [SIDE, SIDE], Format::from_vk(vk).ok_or(Error::Bindings)?))?);
    }
    let corners = square(8.0, 4.0, 48.0);
    let data = words(&corners, [f64::from(SIDE); 2]);
    let vertices = dev.create_local_buffer(4 * data.len() as u64)?;
    dev.write(&vertices, 0, &data)?;
    let indices = dev.create_local_buffer(16)?;
    let order = [9, 0, 1, 2, 2, 1, 3, 9];
    dev.write(&indices, 0, &core::array::from_fn::<u32, 4, _>(|k| order[2 * k] | order[2 * k + 1] << 16))?;
    let mut state = State { depth: Some(Compare::LessEqual), ..State::default() };
    state.blend[0] = Some(Blend::ADD);
    // Green stays.
    (state.keep[0], state.keep[3]) = (2, 8);
    let pipe = dev.create_graphics_pipeline(&samples::scene_vert(), &samples::targets_frag(), state)?;
    let clears = [[0f32, 0.2, 0.0, 0.0].map(f32::to_bits), [1f32, -2.0, 0.5, 8.0].map(f32::to_bits), [7, u32::MAX, 0, 0], [3f32.to_bits(); 4]];
    let colors: [Color; 4] = core::array::from_fn(|k| Color { target: (&images[k]).into(), clear: Some(clears[k]) });
    let mut c = dev.commands();
    c.begin(&Pass { colors: &colors, depth: Some((&images[4]).into()), clear_depth: Some(1.0), ..Pass::default() })?;
    c.draw(dev, &pipe, &[&[Bound::Buffer(&vertices)]], &push(0), Draw { first: 1, count: 6, instances: 2, indices: Some((&indices, Index::U16)) })?;
    c.end()?;
    dev.submit(c)?;

    let mut wrong = vec![false; (SIDE * SIDE) as usize];
    for (n, image) in images.iter().enumerate() {
        let size = [4, 8, 8, 4, 4][n];
        let mut got = vec![0u8; wrong.len() * size];
        dev.read_level(image, 0, 0, &mut got)?;
        for (i, texel) in got.chunks_exact(size).enumerate() {
            let (x, y) = (i as u32 % SIDE, i as u32 / SIDE);
            let drawn = (8..56).contains(&x) && (4..52).contains(&y);
            let odd = (x ^ y) & 1 == 1;
            let want: [u32; 2] = match n {
                // Blue is 1/4 and alpha is 1/4, twice.
                0 if drawn => {
                    let ok = u32::from(texel[0]) == 2 * x && texel[1] == 51 && texel[2].abs_diff(128) <= 1 && texel[3].abs_diff(128) <= 1;
                    wrong[i] |= !ok;
                    continue;
                }
                0 => [51 << 8, 0],
                1 => [0xc000_3c00, 0x4800_3800],
                2 if drawn && odd => [x * y, !x],
                2 if drawn => [y, x],
                2 => clears[2][..2].try_into().unwrap_or_default(),
                3 if drawn => [if odd { -(y as f32) } else { x as f32 * 0.5 }.to_bits(), 0],
                3 => [3f32.to_bits(), 0],
                _ if drawn => [if odd { 0.25f32 } else { 0.75 }.to_bits(), 0],
                _ => [1f32.to_bits(), 0],
            };
            wrong[i] |= texel.chunks_exact(4).zip(want).any(|(t, w)| t != w.to_le_bytes());
        }
    }
    dev.destroy_graphics_pipeline(pipe)?;
    for b in [vertices, indices] {
        dev.destroy_buffer(b)?;
    }
    for i in images {
        dev.destroy_image(i)?;
    }
    Ok(wrong.into_iter().filter(|w| *w).count())
}

fn poster_pixel(x: u32, y: u32, first: &[u8]) -> [f64; 4] {
    let inside = x >= CUT[0] && x < CUT[0] + CUT[2] && y >= CUT[1] && y < CUT[1] + CUT[3];
    for (n, [left, top, side]) in POSTERS.into_iter().enumerate() {
        let u = (f64::from(x) + 0.5 - left - f64::from(SHIFT[0])) / side;
        let v = (f64::from(y) + 0.5 - top - f64::from(SHIFT[1])) / side;
        if !inside || !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
            continue;
        }
        let texel = if n == 0 {
            let at = ((v * f64::from(HEIGHT)) as u32 * WIDTH + (u * f64::from(WIDTH)) as u32) as usize * 4;
            [first[at], first[at + 1], first[at + 2]]
        } else {
            [LEVEL_COLOR[2][0], LEVEL_COLOR[2][1], LEVEL_COLOR[2][2]]
        };
        let [r, g, b] = texel.map(|c| f64::from(c) / 510.0);
        return [r, g, b, 1.0];
    }
    CLEAR
}

/// Linear images start each row on their pitch.
fn read_linear<Q: Queue>(dev: &mut Device<Q>, i: &Image, out: &mut [u32]) -> Result<(), Error> {
    let crate::device::Layout::Linear(l) = i.layout else { return Err(Error::Bindings) };
    let whole: Buffer = i.buffer;
    for (y, row) in out.chunks_mut(l.width as usize).enumerate() {
        dev.read(&whole, y * l.pitch as usize / 4, row)?;
    }
    Ok(())
}
