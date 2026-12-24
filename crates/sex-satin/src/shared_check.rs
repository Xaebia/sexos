// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! One memory, one kind of pointer: a tree of ordinary Rust references, built on the CPU,
//! walked by a shader through those same references. It needs memory bound on the GPU at
//! the address the program has it at.

use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, Ordering};

use crate::device::{Device, Error, Queue};

const GROUPS: u32 = 16;
const THREADS: u32 = GROUPS * 64;
/// Nodes in the tree. A prime, so the shader's keys (`i * 7 % KEYS`) reach all of them.
const KEYS: u32 = 1009;

/// What the shader sees through its `Node` reference: `None` is a zero word pair.
#[repr(C)]
struct Node<'a> {
    left: Option<&'a mut Node<'a>>,
    right: Option<&'a mut Node<'a>>,
    key: u32,
    value: u32,
    found: AtomicU32,
}

/// Bytes the tree needs.
pub const BYTES: usize = KEYS as usize * core::mem::size_of::<Node>();

/// Builds the tree in `memory`, has the GPU walk it, and returns how many of the shader's
/// answers and of the counts it left in the nodes are wrong.
///
/// `memory` must be reachable by the GPU at the same address as here.
pub fn run<Q: Queue>(dev: &mut Device<Q>, memory: &mut [u64]) -> Result<usize, Error> {
    let nodes = place(memory).ok_or(Error::Bindings)?;
    let mut free = nodes.into_iter();
    let mut root = None;
    // An order that is neither sorted nor balanced, as a real program's would be.
    for i in 0..KEYS {
        let key = i * 389 % KEYS;
        let node = free.next().ok_or(Error::Bindings)?;
        (node.key, node.value) = (key, key.wrapping_mul(0x9e37_79b9));
        insert(&mut root, node);
    }
    let at = root.as_deref().map_or(0, |n: &Node| core::ptr::from_ref(n) as u64);

    let pipeline = dev.create_pipeline(&sex_bobbin::samples::shared_tree())?;
    let out = dev.create_buffer(u64::from(THREADS) * 4)?;
    let mut c = dev.commands();
    // The CPU's writes must be in memory before the GPU looks.
    core::sync::atomic::fence(Ordering::SeqCst);
    c.dispatch(dev, &pipeline, &[&out], &[at as u32, (at >> 32) as u32, KEYS], [GROUPS, 1, 1])?;
    dev.submit(c)?;
    let mut got = vec![0u32; THREADS as usize];
    dev.read(&out, 0, &mut got)?;
    dev.destroy_buffer(out)?;
    dev.destroy_pipeline(pipeline)?;

    let mut wrong = 0;
    let mut times: Vec<u32> = vec![0; KEYS as usize];
    for (i, g) in got.iter().enumerate() {
        let key = i as u32 * 7 % KEYS;
        times[key as usize] += 1;
        wrong += (find(root.as_deref(), key).map(|(n, depth)| n.value.wrapping_add(depth)) != Some(*g)) as usize;
    }
    // The counts the shader left, read through the tree itself.
    for (key, t) in times.iter().enumerate() {
        wrong += (find(root.as_deref(), key as u32).map(|(n, _)| n.found.load(Ordering::Acquire)) != Some(*t)) as usize;
    }
    Ok(wrong)
}

/// `KEYS` empty nodes at the start of `memory`.
fn place<'a>(memory: &'a mut [u64]) -> Option<&'a mut [Node<'a>]> {
    if core::mem::size_of_val(memory) < BYTES {
        return None;
    }
    memory.fill(0);
    // SAFETY: long enough and aligned (a node's strictest field is a pointer), ours alone
    // for 'a, and all zeros is a valid node: no children, zero numbers.
    Some(unsafe { core::slice::from_raw_parts_mut(memory.as_mut_ptr().cast(), KEYS as usize) })
}

fn insert<'a>(mut at: &mut Option<&'a mut Node<'a>>, node: &'a mut Node<'a>) {
    while let Some(n) = at {
        at = if node.key < n.key { &mut n.left } else { &mut n.right };
    }
    *at = Some(node);
}

fn find<'t, 'a>(mut at: Option<&'t Node<'a>>, key: u32) -> Option<(&'t Node<'a>, u32)> {
    let mut depth = 0;
    while let Some(n) = at {
        if n.key == key {
            return Some((n, depth));
        }
        at = if key < n.key { n.left.as_deref() } else { n.right.as_deref() };
        depth += 1;
    }
    None
}
