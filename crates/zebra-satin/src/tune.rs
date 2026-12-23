// SPDX-License-Identifier: GPL-3.0-only
//! Fits the matrix kernel to this GPU and this model: nearly all of a token's time is
//! matrix times vector, so once the weights are in VRAM, Satin times many builds of that
//! kernel on them and the model runs the fastest.

use sex_satin::device::{Commands, Device, Error};
use sex_satin::tune::{time, tune, Trial};
use zebra::quant::GgmlType;

use crate::{e, matvec_with, Platform, St, Wt};

/// Matrices in one timed job: enough work to stand clear of the clock's noise.
const MATRICES: usize = 8;

pub(crate) fn matvec<P: Platform>(dev: &mut Device<P>, st: &mut St, ctx: usize) -> Result<(), String> {
    let t0 = dev.queue.now_ms();
    let ty = st.layers[0].gate.ty;
    let gates: Vec<Wt> = st.layers.iter().map(|l| l.gate).filter(|w| w.ty == ty).take(MATRICES).collect();
    let (name, spirv): (&str, &[u8]) = match ty {
        GgmlType::Q4_K => ("matvec_q4k", spv!("matvec_q4k")),
        GgmlType::Q6_K => ("matvec_q6k", spv!("matvec_q6k")),
        GgmlType::A4_64 => ("matvec_a4", spv!("matvec_a4")),
        GgmlType::Affine(_) => ("matvec_affine", spv!("matvec_affine")),
        _ => return Ok(()),
    };
    let spirv = sex_bobbin::spirv::words_from_bytes(spirv).ok_or("tune: SPIR-V")?;

    // Any vector will do: the kernel's work does not depend on it.
    let x: Vec<u32> = (0..st.shape.dim as u32).map(|i| ((i.wrapping_mul(2654435769) >> 16) as f32 / 32768.0 - 1.0).to_bits()).collect();
    dev.write(&st.acts.x_in, 0, &x).map_err(e("tune: x_in"))?;
    let mut c = dev.commands();
    st.copy(&mut c, dev, st.acts.xb, st.acts.x_in, st.shape.dim)?;
    dev.submit(c).map_err(e("tune: submit"))?;

    let before = pass_ns(dev, st, ctx)?;
    dev.write(&st.acts.x_in, 0, &x).map_err(e("tune: x_in"))?;
    let mut c = dev.commands();
    st.copy(&mut c, dev, st.acts.xb, st.acts.x_in, st.shape.dim)?;
    dev.submit(c).map_err(e("tune: submit"))?;

    let (xb, hb, out) = (st.acts.xb, st.acts.hb, st.acts.logits_out);
    let words = (gates[0].rows as usize).min(st.shape.vocab);
    let (kept, report) = tune(
        dev,
        &spirv,
        &mut |c: &mut Commands, dev, p| gates.iter().try_for_each(|w| matvec_with(c, dev, p, w, &xb, &hb)),
        &mut |dev| {
            let mut c = dev.commands();
            c.dispatch(dev, &st.pipes.copy, &[&out, &hb], &[words as u32], crate::groups(words, 256))?;
            dev.submit(c)?;
            let mut got = vec![0u32; words];
            dev.read(&out, 0, &mut got)?;
            Ok(got)
        },
    )
    .map_err(e("tune"))?;
    let slot = match ty {
        GgmlType::Q4_K => &mut st.pipes.q4k,
        GgmlType::Q6_K => &mut st.pipes.q6k,
        GgmlType::A4_64 => &mut st.pipes.a4,
        _ => &mut st.pipes.affine,
    };
    dev.destroy_pipeline(core::mem::replace(slot, kept)).map_err(e("tune: old kernel"))?;
    let after = pass_ns(dev, st, ctx)?;

    let show = |t: &Trial| {
        let max = t.how.max_regs;
        let how = t.how.tuning.map_or("bobbin".into(), |t| {
            format!("max_regs={},hoist_ifs={},join_arms={},light={},load_latency={},unroll={}", max, t.hoist_ifs, t.join_arms, t.light, t.load_latency, t.unroll)
        });
        format!("ns={} regs={} instructions={} same={} {how}", t.ns, t.regs, t.instructions, t.same as u8)
    };
    for t in &report.trials {
        dev.queue.log(&format!("[zebra.gpu] tune try {}", show(t)));
    }
    dev.queue.log(&format!("[zebra.gpu] tune kernel={name} matrices={} first {}", gates.len(), show(&report.first)));
    dev.queue.log(&format!("[zebra.gpu] tune kernel={name} kept {}", show(&report.kept)));
    let ms = dev.queue.now_ms().saturating_sub(t0);
    dev.queue.log(&format!("[zebra.gpu] tuned tried={} pass_us_before={} pass_us_after={} ms={ms}", report.trials.len(), before / 1000, after / 1000));
    Ok(())
}

/// A whole token's pass at position 0, by the GPU's clock: the median of five. What it
/// leaves in the cache is overwritten by the first real token.
fn pass_ns<P: Platform>(dev: &mut Device<P>, st: &St, ctx: usize) -> Result<u64, String> {
    let clock = dev.create_buffer(32).map_err(e("tune: clock"))?;
    let mut ns = Vec::new();
    for _ in 0..5 {
        let mut why = None;
        let t = time(
            dev,
            &mut |c: &mut Commands, dev, _| st.record(c, dev, 0, ctx, true).map_err(|w| { why = Some(w); Error::Compile }),
            &st.pipes.copy,
            &clock,
        );
        ns.push(t.map_err(|x| why.unwrap_or_else(|| format!("tune: {x:?}")))?);
    }
    dev.destroy_buffer(clock).map_err(e("tune: clock"))?;
    ns.sort_unstable();
    Ok(ns[2])
}
