// SPDX-License-Identifier: GPL-3.0-only
//! Bobbin's side: Satin on a GPU session of its own, everything the shaders touch in VRAM.
use sex_satin::{device::Device, place_check, push::ComputeSetup, rays_check};
use sex_satin_v3::{Gpu, Queue};

use crate::{Test, SIDE};

const BYTES: u64 = 64 << 20;
const STACK: u64 = 0x10000;

pub struct Side {
    dev: Device<Queue>,
    on_cores: bool,
}

impl Side {
    pub fn new(on_cores: bool, compress: bool) -> Result<Side, String> {
        let mut gpu = Gpu::open()?;
        let host = gpu.sysmem(BYTES / 4096)?;
        let own = gpu.vram(BYTES / 4096)?;
        let targets = if compress { Some(gpu.vram_for_targets(BYTES / 4096)?) } else { None };
        let setup = ComputeSetup { local_memory: host.va + BYTES - STACK, local_memory_bytes: STACK, local_per_tpc: 0, max_sm_count: 48 };
        let mut dev = Device::new(Queue(gpu), host.va, BYTES - STACK, setup).map_err(|e| format!("device: {e:?}"))?;
        dev.add_local(own.va, own.bytes).map_err(|e| format!("own memory: {e:?}"))?;
        if let Some(t) = targets {
            dev.add_targets(t.va, t.bytes).map_err(|e| format!("compressed memory: {e:?}"))?;
        }
        Ok(Side { dev, on_cores })
    }
}

impl crate::Side for Side {
    fn run(&mut self, test: Test, again: rays_check::Again) -> Result<Vec<u32>, String> {
        let dev = &mut self.dev;
        match test {
            Test::Picture { sky } => rays_check::picture(dev, SIDE, sky, self.on_cores, again).map(|p| p.pixels),
            Test::Rays { kind } => rays_check::speed(dev, SIDE, kind, self.on_cores, again),
            Test::Texture => place_check::textures(dev, SIDE, again),
            Test::Model { across } => place_check::model(dev, SIDE, across, again),
            Test::Drawn { sky, across } => rays_check::drawn(dev, SIDE, sky, rays_check::By::Pixels { across }, self.on_cores, again),
        }
        .map_err(|e| format!("{e:?}"))
    }
}
