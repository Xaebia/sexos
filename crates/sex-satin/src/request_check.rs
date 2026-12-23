// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Shaders asking for things, checked end to end: the simulator's tests and the RTX suite
//! run the same code.

use alloc::vec;
use alloc::vec::Vec;

use crate::device::{Device, Error, Queue};
use crate::requests::{answer, Request, Ring, DONE, LOG, READ, REFUSED};

const GROUPS: u32 = 8;
const THREADS: u32 = GROUPS * 64;
/// Looks a waiting shader takes before it gives up.
const SPINS: u32 = 2_000_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub wrong: usize,
    /// Requests served, and those served while their dispatch was still running.
    pub served: usize,
    pub during: usize,
    pub logged: usize,
    pub skipped: u32,
    /// Requests a ring that was too small turned away.
    pub dropped: u32,
    /// The waiting shader's answer arrived before it finished, after this many looks.
    pub waited: Option<u32>,
}

/// The "file": word `n` of it.
fn file(n: u32) -> u32 {
    n.wrapping_mul(0x9e37_79b9) ^ 0x5eed
}

/// `waits`: the queue can serve while the GPU works, so a shader may wait for an answer.
pub fn run<Q: Queue>(dev: &mut Device<Q>, waits: bool) -> Result<Report, Error> {
    let mut rep = Report::default();
    let pipeline = dev.create_pipeline(&sex_bobbin::samples::requests())?;
    let answers = dev.create_buffer(u64::from(THREADS) * 16)?;
    let out = dev.create_buffer(u64::from(THREADS) * 4)?;
    // Room for all, then for a quarter.
    for slots in [1024, 128] {
        let mut ring = Ring::new(dev, slots)?;
        dev.write(&answers, 0, &vec![0; THREADS as usize * 4])?;
        let mut read = vec![false; THREADS as usize];
        let mut logs = Vec::new();
        let mut each = |q: &mut dyn Queue, r: &Request| match r.op {
            READ if r.args[0] == 7 && r.args[1] % 4 == 0 && r.args[3] == 12 => {
                let at = r.args[1] / 4;
                let sent = answer(q, r, DONE, &[0, 1, 2].map(|k| file(at + k)), &[answers]);
                if let (true, Some(t)) = (sent, read.get_mut(at as usize / 3)) {
                    *t = true;
                }
            }
            LOG => logs.push((r.args[0], r.args[1])),
            _ => {
                answer(q, r, REFUSED, &[], &[answers]);
            }
        };
        let push = |pass: u32, spins: u32| [answers.va as u32, (answers.va >> 32) as u32, pass, spins];
        let mut during = 0;
        let mut c = dev.commands();
        c.dispatch(dev, &pipeline, &[&ring.buffer, &answers, &out], &push(0, 0), [GROUPS, 1, 1])?;
        dev.submit_while(c, &mut |q| during += ring.serve(q, false, &mut each))?;
        let after = ring.serve(&mut dev.queue, true, &mut each);
        // `serve` stops after a ring's length; there may be more.
        let more = ring.serve(&mut dev.queue, true, &mut each);
        rep.during += during;
        rep.served += during + after + more;
        rep.logged += logs.len();
        rep.skipped += ring.skipped;
        let dropped = ring.dropped(&mut dev.queue);
        rep.dropped += dropped;
        let all = THREADS + THREADS / 8 + THREADS / 16;
        rep.wrong += ((during + after + more) as u32 + ring.skipped != all) as usize;
        // Places left empty: the ones the shader left and the ones it was refused.
        rep.wrong += (ring.skipped != THREADS / 16 + dropped) as usize;
        rep.wrong += (slots == 1024 && (dropped != 0 || logs.len() as u32 != THREADS / 8)) as usize;
        rep.wrong += logs.iter().filter(|(i, sq)| i % 8 != 3 || *sq != i * i).count();
        let mut sent = vec![0u32; THREADS as usize];
        dev.read(&out, 0, &mut sent)?;
        rep.wrong += sent.iter().zip(&read).filter(|(s, r)| (**s == 1) != **r).count();

        // The next dispatch uses what arrived.
        let mut c = dev.commands();
        c.dispatch(dev, &pipeline, &[&ring.buffer, &answers, &out], &push(1, 0), [GROUPS, 1, 1])?;
        dev.submit(c)?;
        let mut got = vec![0u32; THREADS as usize];
        dev.read(&out, 0, &mut got)?;
        for (i, (g, r)) in got.iter().zip(&read).enumerate() {
            let [x, y, z] = [0, 1, 2].map(|k| file(i as u32 * 3 + k));
            let want = if *r { x.wrapping_add(y.wrapping_mul(3)).wrapping_add(z.wrapping_mul(5)) } else { u32::MAX };
            rep.wrong += (*g != want) as usize;
        }

        if slots == 1024 {
            let mut late = 0;
            let mut c = dev.commands();
            let spins = if waits { SPINS } else { 4 };
            c.dispatch(dev, &pipeline, &[&ring.buffer, &answers, &out], &push(2, spins), [1, 1, 1])?;
            let mut each = |q: &mut dyn Queue, r: &Request| {
                answer(q, r, DONE, &[0, 1, 2].map(|k| file(r.args[1] / 4 + k)), &[answers]);
            };
            dev.submit_while(c, &mut |q| late += ring.serve(q, false, &mut each))?;
            late += ring.serve(&mut dev.queue, true, &mut each);
            let mut o = [0u32; 3];
            dev.read(&out, 0, &mut o)?;
            rep.wrong += (late != 1) as usize;
            if o[0] == DONE {
                rep.waited = Some(o[1]);
                rep.wrong += (o[2] != file(302)) as usize;
            }
        }
        dev.destroy_buffer(ring.buffer)?;
    }
    for b in [answers, out] {
        dev.destroy_buffer(b)?;
    }
    dev.destroy_pipeline(pipeline)?;
    Ok(rep)
}
