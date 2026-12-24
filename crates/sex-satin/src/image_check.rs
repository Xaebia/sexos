// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Images through the compute API, checked by the simulator test and by bobbinsuite on
//! the RTX: a dispatch stores into images, the next reads one of them back as a storage
//! image, and a third fetches another through the texture cache. Run twice, so the
//! second round fails if any cache still holds the first round's texels.

use alloc::vec;
use alloc::vec::Vec;

use crate::device::{Bound, Buffer, Device, Error, Image, Layout, Queue};
use crate::image::{Address, Format, Sampler};

const SIDE: u32 = 8;
const ROUNDS: u32 = 2;

/// How many output words were wrong.
pub fn run<Q: Queue>(dev: &mut Device<Q>) -> Result<usize, Error> {
    let store = dev.create_pipeline(&sex_bobbin::samples::image_store())?;
    let fetch = dev.create_pipeline(&sex_bobbin::samples::image_separate())?;
    let format = |vk| Format::from_vk(vk).ok_or(Error::Bindings);
    let (rgba8, r32ui, rgba16f, r32f) = (format(37)?, format(98)?, format(97)?, format(100)?);
    let source = dev.create_image(SIDE, SIDE, rgba8)?;
    let inverted = dev.create_image(SIDE, SIDE, rgba8)?;
    let restored = dev.create_image(SIDE, SIDE, rgba8)?;
    let words = dev.create_image(SIDE, SIDE, r32ui)?;
    let spare = dev.create_image(SIDE, SIDE, r32ui)?;
    let halves = dev.create_image(SIDE, SIDE, rgba16f)?;
    let floats = dev.create_image(SIDE, SIDE, r32f)?;
    let border = dev.create_sampler(&Sampler::NEAREST)?;
    let mirror = dev.create_sampler(&Sampler { linear: true, address: [Address::MirroredRepeat; 3], ..Sampler::NEAREST })?;
    let log = dev.create_buffer(64 * 2 * 16)?;
    let out = dev.create_buffer(64 * 4 * 16)?;

    let texel = |i: usize| i as u32 * 0x0301_0204 + 0x0010_2000;
    let row = pitch_words(&source);
    for y in 0..SIDE as usize {
        let line: Vec<u32> = (0..SIDE as usize).map(|x| texel(y * 8 + x)).collect();
        dev.write(&source.buffer, y * row, &line)?;
    }

    let mut wrong = 0;
    let mut word = [0u32; 64];
    for _ in 0..ROUNDS {
        let mut c = dev.commands();
        // The shader stores 1 - c.bgra, so storing twice gives the source back.
        for (from, to, count) in [(&source, &inverted, &words), (&inverted, &restored, &spare)] {
            // Bindings 1 to 4 are not used by the shader.
            let b = Bound::Buffer(&log);
            let set = [b, b, b, b, b, Bound::Image(from), Bound::Image(to), Bound::Image(count), Bound::Image(&halves)];
            c.dispatch_bound(dev, &store, &[&set], &[], [1, 1, 1])?;
        }
        let b = Bound::Buffer(&out);
        let set0 = [b, b, b, Bound::Image(&inverted), Bound::Image(&floats)];
        let set1 = [Bound::Sampler(&border), Bound::Sampler(&mirror), Bound::Image(&words)];
        c.dispatch_bound(dev, &fetch, &[&set0, &set1], &[], [1, 1, 1])?;
        dev.submit(c)?;

        for (i, w) in word.iter_mut().enumerate() {
            *w = w.wrapping_mul(3).wrapping_add(i as u32);
        }
        let mut got = vec![0u32; 64 * 16];
        dev.read(&out, 0, &mut got)?;
        // The shader's last vector: texelFetch of rows 0 to 3, as (word, 0, 0, 1).
        wrong += (0..64).filter(|&i| got[i * 16 + 12..][..4] != [word[i % 32], 0, 0, 1]).count();
        wrong += (0..64).filter(|&i| word_at(dev, &restored, i) != Ok(texel(i))).count();
    }
    for i in [source, inverted, restored, words, spare, halves, floats] {
        dev.destroy_image(i)?;
    }
    dev.destroy_sampler(border);
    dev.destroy_sampler(mirror);
    for b in [log, out] {
        dev.destroy_buffer(b)?;
    }
    dev.destroy_pipeline(store)?;
    dev.destroy_pipeline(fetch)?;
    Ok(wrong)
}

/// The 32-bit texel `i`, counted along the rows.
fn word_at<Q: Queue>(dev: &mut Device<Q>, image: &Image, i: usize) -> Result<u32, Error> {
    let mut w = [0u32];
    let b: Buffer = image.buffer;
    dev.read(&b, i / 8 * pitch_words(image) + i % 8, &mut w)?;
    Ok(w[0])
}

/// Words from one row to the next (0 for an image that has no pitch).
fn pitch_words(image: &Image) -> usize {
    if let Layout::Linear(i) = image.layout { i.pitch as usize / 4 } else { 0 }
}
