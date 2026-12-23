// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Self-tuning: compiles a shader in many ways, runs each on the GPU at hand with the
//! real data, times it with the GPU's own clock, and keeps the fastest. A Vulkan driver
//! has to guess once, before it has seen the data.
//!
//! Bobbin's [`Tuning`] choices never change what a kernel computes. That is tested on
//! random shaders, and checked again here: a kernel whose output is not bit for bit the
//! first one's is thrown away however fast it is.

use alloc::vec::Vec;

use sex_bobbin::{Kernel, Options, Tuning};

use crate::device::{Buffer, Commands, Device, Error, Pipeline, Queue};

/// One way to compile the shader, measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trial {
    /// The default: Bobbin's own guess.
    pub how: Options,
    /// The median run, in nanoseconds of the GPU's clock.
    pub ns: u64,
    pub regs: u32,
    pub instructions: u32,
    /// Its output was the first kernel's, bit for bit.
    pub same: bool,
}

impl Trial {
    fn of(how: Options, k: &Kernel) -> Trial {
        Trial { how, ns: 0, regs: k.regs, instructions: k.code.len() as u32, same: true }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    /// Bobbin's own guess and the kernel kept, timed against each other at the end. The
    /// two are the same when nothing was clearly faster.
    pub first: Trial,
    pub kept: Trial,
    /// Every other kernel tried.
    pub trials: Vec<Trial>,
}

/// Timed runs of each candidate, and of the last two against each other.
const ROUNDS: usize = 5;
const FINAL_ROUNDS: usize = 15;
/// Runs before the first timing, so the GPU's clocks are up.
const WARM_UP: usize = 8;
/// Steps through [`Tuning::around`] at most.
const STEPS: usize = 4;
/// A kernel replaces Bobbin's guess only when it takes at most this many thousandths of
/// its time: less than that is noise.
const WORTH: u64 = 980;

/// Finds the fastest kernel of `spirv` for one job. `job` records the work with the
/// pipeline it is given; `output` reads back what the job wrote.
pub fn tune<Q: Queue>(
    dev: &mut Device<Q>,
    spirv: &[u32],
    job: &mut dyn FnMut(&mut Commands, &mut Device<Q>, &Pipeline) -> Result<(), Error>,
    output: &mut dyn FnMut(&mut Device<Q>) -> Result<Vec<u32>, Error>,
) -> Result<(Pipeline, Report), Error> {
    let clock = dev.create_buffer(32)?;
    let r = search(dev, spirv, job, output, &clock);
    dev.destroy_buffer(clock)?;
    r
}

/// The builds one step away from `from`, which came out at `regs` registers.
pub(crate) fn around(from: Options, regs: u32) -> Vec<Options> {
    // Fewer registers let more threads run at once, at the price of some code.
    let mut all = alloc::vec![Options { max_regs: regs.saturating_sub(8).max(16), ..from }];
    all.extend(from.tuning.unwrap_or_default().around().into_iter().map(|t| Options { tuning: Some(t), ..from }));
    all
}

struct Best {
    pipeline: Pipeline,
    trial: Trial,
}

fn search<Q: Queue>(
    dev: &mut Device<Q>,
    spirv: &[u32],
    job: &mut dyn FnMut(&mut Commands, &mut Device<Q>, &Pipeline) -> Result<(), Error>,
    output: &mut dyn FnMut(&mut Device<Q>) -> Result<Vec<u32>, Error>,
    clock: &Buffer,
) -> Result<(Pipeline, Report), Error> {
    let kernel = sex_bobbin::compile(spirv).map_err(|_| Error::Compile)?;
    let mut first = Trial::of(Options::default(), &kernel);
    let mut seen = alloc::vec![kernel.bytes.clone()];
    let local = kernel.local_bytes;
    let own = dev.pipeline_from(kernel)?;
    for _ in 0..WARM_UP {
        time(dev, job, &own, clock)?;
    }
    first.ns = median(dev, job, &[&own], clock, ROUNDS)?[0];
    let want = output(dev)?;

    let mut trials = Vec::new();
    let mut best: Option<Best> = None;
    let mut at = Options { tuning: Some(Tuning::default()), ..Options::default() };
    let mut regs = first.regs;
    for step in 0..STEPS {
        let mut moved = false;
        let start = at;
        // The default choices themselves may differ from Bobbin's guess.
        let own_step = (step == 0).then_some(start);
        for how in own_step.into_iter().chain(around(start, regs)) {
            let Ok(k) = sex_bobbin::compile_with(spirv, &how) else { continue };
            // A kernel that spills to memory is never the fast one.
            if k.local_bytes > local || seen.contains(&k.bytes) {
                continue;
            }
            seen.push(k.bytes.clone());
            let mut trial = Trial::of(how, &k);
            let pipeline = dev.pipeline_from(k)?;
            trial.ns = median(dev, job, &[&pipeline], clock, ROUNDS)?[0];
            trial.same = output(dev)? == want;
            trials.push(trial);
            let to_beat = best.as_ref().map_or(first.ns, |b| b.trial.ns);
            if trial.same && trial.ns < to_beat {
                (at, regs, moved) = (how, trial.regs, true);
                if let Some(old) = best.replace(Best { pipeline, trial }) {
                    dev.destroy_pipeline(old.pipeline)?;
                }
            } else {
                dev.destroy_pipeline(pipeline)?;
            }
        }
        if !moved {
            break;
        }
    }
    let Some(mut b) = best else {
        return Ok((own, Report { first, kept: first, trials }));
    };
    // Taking turns, so that a clock change hits both.
    let ns = median(dev, job, &[&own, &b.pipeline], clock, FINAL_ROUNDS)?;
    (first.ns, b.trial.ns) = (ns[0], ns[1]);
    let (keep, drop, kept) = if ns[1] * 1000 <= ns[0] * WORTH { (b.pipeline, own, b.trial) } else { (own, b.pipeline, first) };
    dev.destroy_pipeline(drop)?;
    Ok((keep, Report { first, kept, trials }))
}

/// Median times of the pipelines, run in turn `rounds` times.
fn median<Q: Queue>(
    dev: &mut Device<Q>,
    job: &mut dyn FnMut(&mut Commands, &mut Device<Q>, &Pipeline) -> Result<(), Error>,
    pipelines: &[&Pipeline],
    clock: &Buffer,
    rounds: usize,
) -> Result<Vec<u64>, Error> {
    let mut runs = alloc::vec![Vec::with_capacity(rounds); pipelines.len()];
    for _ in 0..rounds {
        for (r, p) in runs.iter_mut().zip(pipelines) {
            r.push(time(dev, job, p, clock)?);
        }
    }
    Ok(runs
        .into_iter()
        .map(|mut r| {
            r.sort_unstable();
            r[r.len() / 2]
        })
        .collect())
}

/// One run of the job, in nanoseconds between the end of the work before it and its own.
/// `clock` is any 32-byte buffer.
pub fn time<Q: Queue>(
    dev: &mut Device<Q>,
    job: &mut dyn FnMut(&mut Commands, &mut Device<Q>, &Pipeline) -> Result<(), Error>,
    p: &Pipeline,
    clock: &Buffer,
) -> Result<u64, Error> {
    let mut c = dev.commands();
    c.timestamp(clock, 0)?;
    job(&mut c, dev, p)?;
    c.timestamp(clock, 16)?;
    dev.submit(c)?;
    let mut w = [0u32; 8];
    dev.read(clock, 0, &mut w)?;
    let at = |k: usize| u64::from(w[k]) | u64::from(w[k + 1]) << 32;
    Ok(at(6).saturating_sub(at(2)))
}
