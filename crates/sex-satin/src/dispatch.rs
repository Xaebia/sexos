// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! `vkCmdDispatch`: one compiled kernel, its root table and its QMD.
//!
//! Where the CPU can write the slots, it puts both there itself ([`build`]) and the push
//! buffer carries only the launch ([`launch`]), as NVK does. [`record`] sends them inline
//! in the push buffer for slots the CPU can't reach. Nothing there waits until the inline
//! copy has landed before the launch reads the slots: on the x17 (v640) 2 of 114 small
//! dispatches recorded that way silently did nothing, both the first to touch a 64 KiB
//! stretch of slots.

use crate::push::{self, Push};
use crate::qmd::{self, Launch};
use crate::root::Root;
use sex_bobbin::Kernel;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Push(push::Error),
    Qmd(qmd::Error),
}

impl From<push::Error> for Error {
    fn from(e: push::Error) -> Self {
        Error::Push(e)
    }
}
impl From<qmd::Error> for Error {
    fn from(e: qmd::Error) -> Self {
        Error::Qmd(e)
    }
}

/// Where this dispatch's pieces live in GPU memory.
#[derive(Clone, Copy, Debug)]
pub struct Slots {
    /// The kernel's code, already uploaded (programs are uploaded once per pipeline).
    pub program: u64,
    /// 256-byte aligned, `ROOT_SIZE` bytes, private to this dispatch until it completes.
    pub root: u64,
    /// 256-byte aligned, 256 bytes, private to this dispatch until it completes.
    pub qmd: u64,
}

/// The QMD of one dispatch; `root` gets its group counts.
pub fn build(k: &Kernel, root: &mut Root, s: Slots, groups: [u32; 3], release: Option<(u64, u32)>) -> Result<qmd::Qmd, Error> {
    root.set_groups(groups);
    let mut q = qmd::build(&Launch {
        program: s.program,
        regs: k.regs,
        local_size: k.local_size,
        groups,
        shared_bytes: k.shared_bytes,
        barriers: k.barriers,
        root: s.root,
        root_bytes: sex_bobbin::abi::ROOT_SIZE,
        release,
    })?;
    if k.local_bytes > 0 {
        qmd::set_local_bytes(&mut q, k.local_bytes)?;
    }
    Ok(q)
}

/// Launches what already lies in its slots.
pub fn launch(p: &mut Push, k: &Kernel, qmd: u64) -> Result<(), Error> {
    if !k.images.is_empty() {
        push::invalidate_textures(p)?;
    }
    push::dispatch(p, qmd)?;
    Ok(())
}

/// [`build`] and [`launch`] with the root table and QMD sent inline.
pub fn record(p: &mut Push, k: &Kernel, root: &mut Root, s: Slots, groups: [u32; 3], release: Option<(u64, u32)>) -> Result<qmd::Qmd, Error> {
    let q = build(k, root, s, groups, release)?;
    push::upload_inline(p, s.root, &root.0)?;
    push::upload_inline(p, s.qmd, &q.0)?;
    launch(p, k, s.qmd)?;
    Ok(q)
}

/// Uploads a kernel's code (once per `VkPipeline`).
pub fn upload_program(p: &mut Push, at: u64, k: &Kernel) -> Result<(), Error> {
    let mut words = [0u32; 1024];
    for (n, chunk) in k.bytes.chunks(4096).enumerate() {
        let w = chunk.len() / 4;
        for (i, c) in chunk.chunks_exact(4).enumerate() {
            words[i] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        push::upload_inline(p, at + (n * 4096) as u64, &words[..w])?;
    }
    Ok(())
}
