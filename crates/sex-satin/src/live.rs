// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Shaders that get better while the program runs.
//!
//! [`Live`] holds a pipeline that a program uses every frame. Between frames it can take
//! another build of the same shaders, use it for some of the coming frames, and time both
//! with the GPU's own clock. A build that is clearly faster stays; the program notices
//! nothing, because every build computes the same bits (Bobbin's [`Tuning`] changes only
//! speed). Once no change helps, `Live` stops measuring and costs nothing.
//!
//! Compiling needs no GPU: [`Live::wants`] hands out the next build to make, which any
//! thread can do ([`Work::build`]), and [`Live::offer`] takes the result. Where a short
//! stall does not matter, [`Live::step`] does both.
//!
//! [`Live::replace`] puts edited shaders in the same way; ones that do not compile leave
//! the old ones running.

use alloc::vec::Vec;

use sex_bobbin::{Kernel, Options, Tuning};

use crate::device::{Buffer, Commands, Device, Error, Pipeline, Queue};
use crate::draw::State;
use crate::render::GraphicsPipeline;
use crate::tune;

/// A pipeline that can be built in more than one way.
pub trait Tunable: Sized {
    type Source: Clone;
    type Built;
    fn build(source: &Self::Source, how: &Options) -> Result<Self::Built, Error>;
    fn load<Q: Queue>(dev: &mut Device<Q>, source: &Self::Source, built: Self::Built) -> Result<Self, Error>;
    fn unload<Q: Queue>(self, dev: &mut Device<Q>) -> Result<(), Error>;
    fn kernels(built: &Self::Built) -> Vec<&Kernel>;
}

impl Tunable for Pipeline {
    type Source = Vec<u32>;
    type Built = Kernel;
    fn build(source: &Vec<u32>, how: &Options) -> Result<Kernel, Error> {
        sex_bobbin::compile_with(source, how).map_err(|_| Error::Compile)
    }
    fn load<Q: Queue>(dev: &mut Device<Q>, _: &Vec<u32>, built: Kernel) -> Result<Self, Error> {
        dev.pipeline_from(built)
    }
    fn unload<Q: Queue>(self, dev: &mut Device<Q>) -> Result<(), Error> {
        dev.destroy_pipeline(self)
    }
    fn kernels(built: &Kernel) -> Vec<&Kernel> {
        alloc::vec![built]
    }
}

/// A vertex and a fragment shader, and the state they draw with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shaders {
    pub vertex: Vec<u32>,
    pub fragment: Vec<u32>,
    pub state: State,
}

impl Tunable for GraphicsPipeline {
    type Source = Shaders;
    type Built = (Kernel, Kernel);
    fn build(source: &Shaders, how: &Options) -> Result<(Kernel, Kernel), Error> {
        sex_bobbin::compile_pair(&source.vertex, &source.fragment, how).map_err(|_| Error::Compile)
    }
    fn load<Q: Queue>(dev: &mut Device<Q>, source: &Shaders, built: (Kernel, Kernel)) -> Result<Self, Error> {
        dev.graphics_pipeline_from(built, source.state)
    }
    fn unload<Q: Queue>(self, dev: &mut Device<Q>) -> Result<(), Error> {
        dev.destroy_graphics_pipeline(self)
    }
    fn kernels(built: &(Kernel, Kernel)) -> Vec<&Kernel> {
        alloc::vec![&built.0, &built.1]
    }
}

/// What a build is told apart by, and what the next ones need to know of it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Shape {
    code: Vec<Vec<u8>>,
    regs: u32,
    local: u32,
}

fn shape<T: Tunable>(built: &T::Built) -> Shape {
    let k = T::kernels(built);
    Shape {
        code: k.iter().map(|k| k.bytes.clone()).collect(),
        regs: k.iter().map(|k| k.regs).max().unwrap_or(0),
        local: k.iter().map(|k| k.local_bytes).max().unwrap_or(0),
    }
}

/// A build to make.
#[derive(Clone, Debug)]
pub struct Work<S> {
    source: S,
    how: Options,
    /// Which shaders it is for: [`Live::replace`] makes older work worthless.
    edition: u32,
}

/// A build that was made, or could not be.
pub struct Done<B> {
    built: Option<B>,
    how: Options,
    edition: u32,
}

impl<S> Work<S> {
    pub fn build<T: Tunable<Source = S>>(self) -> Done<T::Built> {
        Done { built: T::build(&self.source, &self.how).ok(), how: self.how, edition: self.edition }
    }
}

/// A build that took over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Swap {
    pub how: Options,
    /// Median nanoseconds a frame of the old and the new one, measured in turn.
    pub before: u64,
    pub after: u64,
}

struct Trial<T> {
    pipeline: T,
    how: Options,
    shape: Shape,
    /// Times of the pipeline in use and of this one.
    ns: [Vec<u64>; 2],
}

/// Frames with each of the two before a decision, and before a hopeless one is dropped.
const FRAMES: usize = 12;
const GLANCE: usize = 3;
/// The new build must take at most this many thousandths of the old one's time.
const WORTH: u64 = 980;
/// One that takes this many is dropped at a glance.
const HOPELESS: u64 = 1150;

pub struct Live<T: Tunable> {
    source: T::Source,
    used: T,
    how: Options,
    shape: Shape,
    seen: Vec<Vec<Vec<u8>>>,
    /// Options still to try from here, last first.
    left: Vec<Options>,
    trial: Option<Trial<T>>,
    clock: Buffer,
    /// The frame being recorded or just submitted, and which of the two it uses.
    frame: usize,
    timed: Option<usize>,
    edition: u32,
}

impl<T: Tunable> Live<T> {
    pub fn new<Q: Queue>(dev: &mut Device<Q>, source: T::Source) -> Result<Live<T>, Error> {
        Live::from(dev, source, Options::default())
    }

    /// Starts with a build that was the best before ([`Live::how`], saved by the program).
    pub fn from<Q: Queue>(dev: &mut Device<Q>, source: T::Source, how: Options) -> Result<Live<T>, Error> {
        let built = T::build(&source, &how)?;
        let shape = shape::<T>(&built);
        let used = T::load(dev, &source, built)?;
        let clock = match dev.create_buffer(32) {
            Ok(b) => b,
            Err(e) => {
                used.unload(dev)?;
                return Err(e);
            }
        };
        let mut live = Live { source, used, how, seen: Vec::new(), shape, left: Vec::new(), trial: None, clock, frame: 0, timed: None, edition: 0 };
        live.start();
        Ok(live)
    }

    fn start(&mut self) {
        self.seen = alloc::vec![self.shape.code.clone()];
        // The default choices themselves may differ from Bobbin's guess.
        let plain = Options { tuning: Some(Tuning::default()), ..self.how };
        self.left = tune::around(plain, self.shape.regs);
        self.left.push(plain);
    }

    /// Records this frame's work with the pipeline whose turn it is. `job` records whole
    /// passes: a frame that measures puts a clock before and after them.
    pub fn record<Q: Queue>(
        &mut self,
        dev: &mut Device<Q>,
        c: &mut Commands,
        job: impl FnOnce(&mut Commands, &mut Device<Q>, &T) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.timed = None;
        let Some(trial) = &self.trial else { return job(c, dev, &self.used) };
        // Old, new, new, old: a slow drift of the clocks or the scene hits both.
        let which = [0, 1, 1, 0][self.frame % 4];
        c.timestamp(&self.clock, 0)?;
        job(c, dev, if which == 1 { &trial.pipeline } else { &self.used })?;
        c.timestamp(&self.clock, 16)?;
        self.timed = Some(which);
        Ok(())
    }

    /// Call after the frame's submit: takes its time down and decides once it knows enough.
    pub fn after<Q: Queue>(&mut self, dev: &mut Device<Q>) -> Result<Option<Swap>, Error> {
        let (Some(which), Some(trial)) = (self.timed.take(), &mut self.trial) else { return Ok(None) };
        let mut w = [0u32; 8];
        dev.read(&self.clock, 0, &mut w)?;
        let at = |k: usize| u64::from(w[k]) | u64::from(w[k + 1]) << 32;
        trial.ns[which].push(at(6).saturating_sub(at(2)));
        self.frame += 1;
        let n = trial.ns[0].len();
        if n != trial.ns[1].len() || n != FRAMES && n < GLANCE {
            return Ok(None);
        }
        let (before, after) = (median(&trial.ns[0]), median(&trial.ns[1]));
        if n < FRAMES && after * 1000 < before * HOPELESS {
            return Ok(None);
        }
        let Some(trial) = self.trial.take() else { return Ok(None) };
        if after * 1000 > before * WORTH {
            trial.pipeline.unload(dev)?;
            return Ok(None);
        }
        core::mem::replace(&mut self.used, trial.pipeline).unload(dev)?;
        (self.how, self.shape) = (trial.how, trial.shape);
        // From here on, around the new one.
        self.left = tune::around(self.how, self.shape.regs);
        Ok(Some(Swap { how: self.how, before, after }))
    }

    /// The next build to make, if one is due.
    pub fn wants(&mut self) -> Option<Work<T::Source>> {
        if self.trial.is_some() {
            return None;
        }
        let how = self.left.pop()?;
        Some(Work { source: self.source.clone(), how, edition: self.edition })
    }

    /// Takes a finished build; the coming frames try it if it is a new one.
    pub fn offer<Q: Queue>(&mut self, dev: &mut Device<Q>, done: Done<T::Built>) -> Result<(), Error> {
        let Some(built) = done.built.filter(|_| done.edition == self.edition && self.trial.is_none()) else { return Ok(()) };
        let shape = shape::<T>(&built);
        // One that spills to memory is never the fast one.
        if shape.local > self.shape.local || self.seen.contains(&shape.code) {
            return Ok(());
        }
        self.seen.push(shape.code.clone());
        let pipeline = T::load(dev, &self.source, built)?;
        self.frame = 0;
        self.trial = Some(Trial { pipeline, how: done.how, shape, ns: [Vec::new(), Vec::new()] });
        Ok(())
    }

    /// Makes builds here until there is one to try.
    pub fn step<Q: Queue>(&mut self, dev: &mut Device<Q>) -> Result<(), Error> {
        while let Some(work) = self.wants() {
            self.offer(dev, work.build::<T>())?;
        }
        Ok(())
    }

    /// Nothing is being tried and nothing is left to try.
    pub fn settled(&self) -> bool {
        self.trial.is_none() && self.left.is_empty()
    }

    pub fn how(&self) -> Options {
        self.how
    }

    /// Other shaders from the next frame on. If they do not compile, the old ones stay.
    pub fn replace<Q: Queue>(&mut self, dev: &mut Device<Q>, source: T::Source) -> Result<(), Error> {
        let how = Options::default();
        let built = T::build(&source, &how)?;
        let shape = shape::<T>(&built);
        let new = T::load(dev, &source, built)?;
        core::mem::replace(&mut self.used, new).unload(dev)?;
        (self.source, self.how, self.shape) = (source, how, shape);
        self.edition = self.edition.wrapping_add(1);
        self.timed = None;
        if let Some(t) = self.trial.take() {
            t.pipeline.unload(dev)?;
        }
        self.start();
        Ok(())
    }

    pub fn destroy<Q: Queue>(self, dev: &mut Device<Q>) -> Result<(), Error> {
        self.used.unload(dev)?;
        if let Some(t) = self.trial {
            t.pipeline.unload(dev)?;
        }
        dev.destroy_buffer(self.clock)
    }
}

fn median(ns: &[u64]) -> u64 {
    let mut ns = ns.to_vec();
    ns.sort_unstable();
    ns.get(ns.len() / 2).copied().unwrap_or(0)
}
