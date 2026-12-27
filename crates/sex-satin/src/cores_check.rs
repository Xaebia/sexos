// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The GPU's ray tracing cores against the software walk, scene by scene from one triangle
//! up: the same rays, the same shader, compiled both ways. Where they differ, what the
//! cores said, word for word.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::device::{Bound, Device, Error, Queue};
use crate::rays::{flags, Bounds, Geometry, Instance, RayShape, Scene};

const RAYS: usize = 256;
const HIT_WORDS: usize = 8;
/// Three sessions of six slots.
const SAID_WORDS: usize = 72;

const NO_OPAQUE: u32 = 2;
const FIRST_HIT: u32 = 4;
const CULL_BACK: u32 = 16;
const CULL_FRONT: u32 = 32;

type Rows = [[f32; 4]; 3];
const HERE: Rows = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

struct Dice(u32);
impl Dice {
    fn roll(&mut self, a: f32, b: f32) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        a + (b - a) * (self.0 >> 8) as f32 / 16_777_216.0
    }
}

/// `n` triangles in a slab two wide, two high and one deep, all but for the first small.
fn heap_of(n: usize) -> Vec<[f32; 3]> {
    let mut v = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let mut r = Dice(5);
    for _ in 1..n {
        let c = [r.roll(-1.0, 1.0), r.roll(-1.0, 1.0), r.roll(0.0, 1.0)];
        for _ in 0..3 {
            v.push(c.map(|x| x + r.roll(-0.3, 0.3)));
        }
    }
    v
}

/// How many answers were wrong in all; `say` gets a line for each scene and for the words
/// of the first rays that went wrong.
pub fn run<Q: Queue>(dev: &mut Device<Q>, say: &mut dyn FnMut(&str)) -> Result<usize, Error> {
    let mut wrong = 0;
    // The size of the shape: one node of the cores, two levels, three, four.
    for n in [1, 2, 3, 12, 13, 40, 200, 2500] {
        let shape = dev.create_shape(&[Geometry::Triangles { vertices: &heap_of(n), indices: None, opaque: true }])?;
        let scene = dev.create_scene(&[Instance::new(&shape, HERE)])?;
        wrong += compare(dev, &format!("tris{n}"), &scene, 0, say)?;
        if matches!(n, 1 | 40) {
            for (name, f) in [("first", FIRST_HIT), ("ask", NO_OPAQUE), ("cull_back", CULL_BACK), ("cull_front", CULL_FRONT)] {
                wrong += compare(dev, &format!("tris{n}_{name}"), &scene, f, say)?;
            }
        }
        free(dev, scene, &[shape])?;
    }
    // Instances: one moved, then more than a node holds; flags and masks.
    let small = dev.create_shape(&[Geometry::Triangles { vertices: &heap_of(8), indices: None, opaque: true }])?;
    let clear = dev.create_shape(&[Geometry::Triangles { vertices: &heap_of(20), indices: None, opaque: false }])?;
    let boxes: Vec<Bounds> = (0..30).map(|i| {
        let c = [(i % 5) as f32 * 0.4 - 0.9, (i / 5 % 3) as f32 * 0.6 - 0.8, (i / 15) as f32 * 0.5];
        Bounds { min: c, max: c.map(|x| x + 0.2) }
    }).collect();
    let boxes = dev.create_shape(&[Geometry::Boxes { boxes: &boxes, opaque: false }])?;
    let at = |x: f32, y: f32, s: f32| [[s, 0.0, 0.0, x], [0.0, s, 0.0, y], [0.0, 0.0, s, 0.0]];
    let many = |shape| -> Vec<Instance> { (0..30).map(|i| Instance::new(shape, at((i % 6) as f32 * 0.4 - 1.0, (i / 6) as f32 * 0.4 - 0.8, 0.2))).collect() };
    let turned = [[0.0, -0.5, 0.0, 0.2], [0.8, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.1]];
    let mut masked = many(&small);
    masked.iter_mut().enumerate().for_each(|(i, x)| (x.mask, x.flags) = (1 << (i % 3), [0, flags::FLIP_FACES, flags::NO_FACE_CULL][i / 3 % 3]));
    for (name, list, f) in [
        ("moved", vec![Instance::new(&small, turned)], 0),
        ("two", vec![Instance::new(&small, at(-0.5, 0.0, 0.5)), Instance::new(&small, at(0.5, 0.0, 0.5))], 0),
        ("many", many(&small), 0),
        ("masked", masked, CULL_BACK),
        ("both_faces", vec![Instance { flags: flags::NO_FACE_CULL, ..Instance::new(&small, turned) }], CULL_BACK),
        ("skip_back", many(&small), CULL_BACK),
        ("skip_front", many(&small), CULL_FRONT),
        ("clear", many(&clear), 0),
        ("boxes", vec![Instance::new(&boxes, HERE)], 0),
        ("many_boxes", many(&boxes), 0),
    ] {
        let scene = dev.create_scene(&list)?;
        wrong += compare(dev, name, &scene, f, say)?;
        free(dev, scene, &[])?;
    }
    for s in [small, clear, boxes] {
        dev.destroy_buffer(s.buffer)?;
    }
    Ok(wrong)
}

fn free<Q: Queue>(dev: &mut Device<Q>, scene: Scene, shapes: &[RayShape]) -> Result<(), Error> {
    dev.destroy_buffer(scene.buffer)?;
    shapes.iter().try_for_each(|s| dev.destroy_buffer(s.buffer))
}

fn compare<Q: Queue>(dev: &mut Device<Q>, name: &str, scene: &Scene, ray_flags: u32, say: &mut dyn FnMut(&str)) -> Result<usize, Error> {
    let mut r = Dice(77);
    let mut words = Vec::new();
    for i in 0..RAYS {
        let from = [r.roll(-1.2, 1.2), r.roll(-1.2, 1.2), -2.0];
        // Straight ahead first, then at a slant.
        let slant = if i < 32 { 0.0 } else { 0.4 };
        let dir = [r.roll(-slant, slant), r.roll(-slant, slant), 1.0];
        let mask = if name == "masked" { 1 << (i % 4) } else { 0xff };
        words.extend([from[0], from[1], from[2], 0.0, dir[0], dir[1], dir[2], 10.0].map(f32::to_bits));
        words.extend([ray_flags, mask, if ray_flags & NO_OPAQUE != 0 { 2 } else { 0x20 }, 0]);
    }
    let rays = dev.create_buffer(words.len() as u64 * 4)?;
    dev.write(&rays, 0, &words)?;
    let out = dev.create_buffer((RAYS * HIT_WORDS * 4) as u64)?;
    let mut hits = [vec![0u32; RAYS * HIT_WORDS], vec![0u32; RAYS * HIT_WORDS]];
    for (ray_cores, hits) in [false, true].into_iter().zip(&mut hits) {
        let how = sex_bobbin::Options { ray_cores, ..Default::default() };
        let p = dev.create_pipeline_with(&sex_bobbin::samples::ray_closest(), &how)?;
        let mut c = dev.commands();
        c.dispatch_bound(dev, &p, &[&[Bound::Buffer(&scene.buffer), Bound::Buffer(&rays), Bound::Buffer(&out)]], &[], [RAYS as u32 / 64, 1, 1])?;
        dev.submit(c)?;
        dev.read(&out, 0, hits)?;
        dev.destroy_pipeline(p)?;
    }
    let f = f32::from_bits;
    // The shader takes no box, so there the count of those it was asked about has to agree.
    let boxes = name.ends_with("boxes");
    let near = |a: u32, b: u32, slack: f32| (f(a) - f(b)).abs() <= slack;
    let same = |a: &[u32], b: &[u32]| {
        // Any hit will do where the ray wants only one.
        a[0] == b[0] && (!boxes || a[7] == b[7]) && (ray_flags & FIRST_HIT != 0 || near(a[1], b[1], 1e-3) && a[2..4] == b[2..4] && near(a[4], b[4], 2e-3) && near(a[5], b[5], 2e-3) && a[6] == b[6])
    };
    let [soft, cores] = &hits;
    let pairs = || soft.chunks(HIT_WORDS).zip(cores.chunks(HIT_WORDS)).enumerate();
    let bad: Vec<usize> = pairs().filter(|(_, (a, b))| !same(a, b)).map(|x| x.0).collect();
    let struck = |h: &[u32]| h.chunks(HIT_WORDS).filter(|h| h[0] != 0).count();
    let asked = |h: &[u32]| h.chunks(HIT_WORDS).map(|h| h[7]).sum::<u32>();
    say(&format!("scene={name} wrong={}/{RAYS} struck_soft={} struck_cores={} asked={}/{}", bad.len(), struck(soft), struck(cores), asked(soft), asked(cores)));
    // The first two that differ, and for the smallest scene one that does not.
    let mut show: Vec<usize> = bad.iter().take(2).copied().collect();
    if name.starts_with("tris1") || name == "boxes" {
        show.extend(pairs().filter(|(i, (a, _))| a[0] != 0 && !bad.contains(i)).map(|x| x.0).take(1));
    }
    if !show.is_empty() {
        let mut header = [0u32; 16];
        dev.read(&scene.buffer, 0, &mut header)?;
        let root = scene.buffer.va + u64::from(header[14] & !127);
        let said = dev.create_buffer((RAYS * SAID_WORDS * 4) as u64)?;
        let p = dev.create_pipeline(&sex_bobbin::samples::ray_slots())?;
        let mut c = dev.commands();
        c.dispatch_bound(dev, &p, &[&[Bound::Buffer(&rays), Bound::Buffer(&said)]], &[root as u32, (root >> 32) as u32], [RAYS as u32 / 64, 1, 1])?;
        dev.submit(c)?;
        let mut w = vec![0u32; RAYS * SAID_WORDS];
        dev.read(&said, 0, &mut w)?;
        dev.destroy_pipeline(p)?;
        dev.destroy_buffer(said)?;
        let hex = |w: &[u32]| w.iter().fold(String::new(), |s, w| s + &format!(" {w:08x}"));
        for i in show {
            let at = |h: &[u32]| {
                let h = &h[i * HIT_WORDS..][..HIT_WORDS];
                format!("({} t={} inst={} prim={} uv={},{} front={} asked={})", h[0], f(h[1]), h[2] as i32, h[3] as i32, f(h[4]), f(h[5]), h[6], h[7])
            };
            say(&format!("scene={name} ray={i} root={root:#x} soft={} cores={}", at(soft), at(cores)));
            for k in 0..3 {
                let s = &w[i * SAID_WORDS + k * 24..][..24];
                say(&format!("scene={name} ray={i} session={k} hit={} leaf={} place={}", hex(&s[..4]), hex(&s[4..8]), hex(&s[8..12])));
                say(&format!("scene={name} ray={i} session={k} on={} /{} /{}", hex(&s[12..16]), hex(&s[16..20]), hex(&s[20..24])));
            }
        }
    }
    for b in [rays, out] {
        dev.destroy_buffer(b)?;
    }
    Ok(bad.len())
}
