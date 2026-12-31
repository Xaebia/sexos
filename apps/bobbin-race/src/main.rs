// SPDX-License-Identifier: GPL-3.0-only
//! The same shaders (one set of SPIR-V files) over the same scenes, through Bobbin and
//! Satin or through Vulkan, which on SexOS is Mesa's NVK linked in. What the shaders
//! touch lies in the graphics card's own memory on both sides.
//!
//!   bobbin-race bobbin | bobbin-plain | bobbin-software | vulkan | vulkan-software [TEST]
//!
//! `-software` walks the rays without the ray tracing cores, `-plain` keeps pictures
//! uncompressed. With TEST only the tests whose names start with it run. One side a run, so that each
//! has the card for itself; take turns. Each test repeats for a second to wake the card,
//! then for `TIMED`. A line gives the middle and the best GPU time, the middle time from
//! one run to the next, and two numbers for the result: `sum` tells any difference,
//! `total` adds up its bytes (the rays that hit, or a picture's brightness), so that
//! another way of rounding moves it little.
//! Exit: 0 all ran, 1 something did not.
use std::time::{Duration, Instant};

#[cfg(target_os = "hermit")]
mod satin;
#[cfg(target_os = "hermit")]
mod sexos;
mod vulkan;

/// Lanes, pixels and texels across.
pub const SIDE: u32 = 1024;
const WARM: Duration = Duration::from_millis(1000);
const TIMED: Duration = Duration::from_millis(500);

#[derive(Clone, Copy)]
pub enum Test {
    /// Balls on a floor by rays alone, `sky` rays a pixel for the sky's light.
    Picture { sky: u32 },
    /// Eight rays a lane; for the kinds see `ray_speed.comp`.
    Rays { kind: u32 },
    /// Sixteen filtered samples a lane from random places.
    Texture,
    /// A picture of `across` x `across` squares, two triangles each, with depth.
    Model { across: u32 },
    /// `Picture`, its rays sent by the fragment shaders of as many squares.
    Drawn { sky: u32, across: u32 },
}

const TESTS: [(&str, Test); 13] = [
    ("picture", Test::Picture { sky: 0 }),
    ("picture_sky8", Test::Picture { sky: 8 }),
    ("rays_past", Test::Rays { kind: 0 }),
    ("rays_camera", Test::Rays { kind: 1 }),
    ("rays_scattered_first", Test::Rays { kind: 2 }),
    ("rays_scattered_nearest", Test::Rays { kind: 3 }),
    ("texture", Test::Texture),
    ("model_512", Test::Model { across: 16 }),
    ("model_32768", Test::Model { across: 128 }),
    ("model_524288", Test::Model { across: 512 }),
    ("drawn_2", Test::Drawn { sky: 0, across: 1 }),
    ("drawn_2_sky8", Test::Drawn { sky: 8, across: 1 }),
    ("drawn_32768", Test::Drawn { sky: 0, across: 128 }),
];

pub trait Side {
    /// Runs `test` again and again while `again`, told each run's GPU nanoseconds, says so;
    /// the words the last run left.
    fn run(&mut self, test: Test, again: &mut dyn FnMut(u64) -> bool) -> Result<Vec<u32>, String>;
}

fn middle(v: &mut [u64]) -> u64 {
    v.sort_unstable();
    v.get(v.len() / 2).copied().unwrap_or(0)
}

fn open(name: &str) -> Result<Box<dyn Side>, String> {
    match name {
        #[cfg(target_os = "hermit")]
        "bobbin" | "bobbin-plain" | "bobbin-software" => Ok(Box::new(satin::Side::new(name != "bobbin-software", name != "bobbin-plain")?)),
        "vulkan" | "vulkan-software" => Ok(Box::new(vulkan::Side::new(name == "vulkan")?)),
        _ => Err("which side? bobbin, bobbin-plain, bobbin-software, vulkan or vulkan-software".into()),
    }
}

fn main() {
    let name = std::env::args().nth(1).unwrap_or_default();
    let mut side = open(&name).unwrap_or_else(|e| {
        println!("[race] side={name} error={e}");
        std::process::exit(1)
    });
    let only = std::env::args().nth(2).unwrap_or_default();
    let mut fine = true;
    for (test, what) in TESTS.into_iter().filter(|(test, _)| test.starts_with(&only)) {
        let (mut gpu, mut turns) = (Vec::new(), Vec::new());
        let start = Instant::now();
        let mut last = start;
        let result = side.run(what, &mut |ns| {
            let now = Instant::now();
            if now - start >= WARM {
                gpu.push(ns);
                turns.push((now - last).as_nanos() as u64);
            }
            last = now;
            gpu.len() < 3 || now - start < WARM + TIMED
        });
        let best = gpu.iter().min().copied().unwrap_or(0);
        let runs = gpu.len();
        let us = |ns: u64| ns as f64 / 1000.0;
        let (gpu, turn) = (us(middle(&mut gpu)), us(middle(&mut turns)));
        match result {
            Ok(left) => println!("[race] side={name} test={test} gpu_us={gpu:.1} best_us={:.1} turn_us={turn:.1} runs={runs} sum={:#x} total={}",
                us(best), sex_satin::place_check::sum(left.iter().copied()), left.iter().flat_map(|w| w.to_le_bytes()).map(u64::from).sum::<u64>()),
            Err(e) => {
                println!("[race] side={name} test={test} error={e}");
                fine = false;
            }
        }
    }
    println!("[race] side={name} complete fine={fine}");
    std::process::exit(if fine { 0 } else { 1 });
}
