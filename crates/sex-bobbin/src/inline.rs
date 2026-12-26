// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Inlines calls to functions with branches, SPIR-V to SPIR-V, before lowering.
//!
//! The callee's blocks are copied into the caller with fresh ids. One return at the very
//! end simply continues in the caller. Any other shape (early returns, returns inside
//! loops) becomes a *region*: a construct with a merge block, where every return stores
//! its value in a variable and branches to the merge, as `break` leaves a loop.
//! Lowering gives a region a convergence barrier like a loop's, without the back edge.
//!
//! A callee that is a single block stays a call: `run_body` lowers it in place.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec;
use alloc::vec::Vec;

use crate::spirv::{op, storage, Error};

pub type Inst = (u16, Vec<u32>);
/// Function id -> (parameter ids, body).
pub type Funcs = BTreeMap<u32, (Vec<u32>, Vec<Inst>)>;

/// `[merge]`: the block it is in opens a region ending at `merge`. Not a SPIR-V opcode.
pub const REGION_MERGE: u16 = 0xfff0;

/// Instructions a program may grow to.
const MAX_INSTS: usize = 1 << 17;

pub struct Inliner<'a> {
    pub funcs: &'a Funcs,
    /// The next unused id.
    pub next_id: u32,
    /// Copies made: (new id, the id it copies), oldest first.
    pub copies: Vec<(u32, u32)>,
    /// Inline single blocks too.
    pub all: bool,
    /// Pointer types made for the returned values: (type id, pointee).
    pub pointers: Vec<(u32, u32)>,
    done: BTreeMap<u32, Vec<Inst>>,
}

/// Whether operand `k` names an id (rather than holding a literal).
pub fn names_id(o: u16, a: &[u32], k: usize) -> bool {
    match o {
        op::VARIABLE => k != 2,
        op::LOAD | op::COMPOSITE_EXTRACT | op::ARRAY_LENGTH => k < 3,
        op::STORE | op::LOOP_MERGE => k < 2,
        op::SELECTION_MERGE => k < 1,
        op::BRANCH_CONDITIONAL => k < 3,
        op::SWITCH => k < 2 || k % 2 == 1,
        op::COMPOSITE_INSERT | op::VECTOR_SHUFFLE => k < 4,
        op::EXT_INST => k != 3,
        // The image operands' mask.
        op::IMAGE_SAMPLE_IMPLICIT_LOD | op::IMAGE_SAMPLE_EXPLICIT_LOD | op::IMAGE_FETCH | op::IMAGE_READ => k != 4,
        op::IMAGE_GATHER => k != 5,
        op::IMAGE_WRITE => k != 3,
        // The group operation.
        op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT => k != 3,
        o if (op::GROUP_NON_UNIFORM_I_ADD..=op::GROUP_NON_UNIFORM_LOGICAL_XOR).contains(&o) => k != 3,
        _ => k < a.len(),
    }
}

/// Where an instruction's result id is, if it has one.
fn result_at(o: u16) -> Option<usize> {
    match o {
        op::LABEL => Some(0),
        op::STORE
        | op::IMAGE_WRITE
        | op::ATOMIC_STORE
        | op::MEMORY_BARRIER
        | op::CONTROL_BARRIER
        | op::SELECTION_MERGE
        | op::LOOP_MERGE
        | REGION_MERGE
        | op::BRANCH
        | op::BRANCH_CONDITIONAL
        | op::SWITCH
        | op::RETURN
        | op::RETURN_VALUE
        | op::KILL
        | op::TERMINATE_INVOCATION
        | op::DEMOTE_TO_HELPER
        | op::UNREACHABLE => None,
        _ => Some(1),
    }
}

fn is_debug(o: u16) -> bool {
    matches!(o, op::SOURCE | op::SOURCE_EXTENSION | op::NAME | op::MEMBER_NAME | op::LINE | op::NO_LINE)
}

fn labels(body: &[Inst]) -> usize {
    body.iter().filter(|(o, _)| *o == op::LABEL).count()
}

/// Follows replacements to the id that stands in the end.
fn resolve(map: &BTreeMap<u32, u32>, mut id: u32) -> u32 {
    while let Some(&n) = map.get(&id) {
        id = n;
    }
    id
}

impl<'a> Inliner<'a> {
    pub fn new(funcs: &'a Funcs, bound: u32) -> Inliner<'a> {
        Inliner { funcs, next_id: bound, all: false, copies: Vec::new(), pointers: Vec::new(), done: BTreeMap::new() }
    }

    fn fresh(&mut self) -> Result<u32, Error> {
        let id = self.next_id;
        self.next_id = id.checked_add(1).ok_or(Error::Shape("too many ids"))?;
        Ok(id)
    }

    /// The body of `f` with every call to a function with branches inlined.
    pub fn expand(&mut self, f: u32, depth: u32) -> Result<Vec<Inst>, Error> {
        if let Some(b) = self.done.get(&f) {
            return Ok(b.clone());
        }
        if depth > 8 {
            return Err(Error::Shape("calls nested too deep (recursion?)"));
        }
        let funcs = self.funcs;
        let (_, body) = funcs.get(&f).ok_or(Error::BadId(f))?;
        let mut out: Vec<Inst> = Vec::with_capacity(body.len());
        // Results of inlined calls that are now another value; blocks that now end in
        // another one (what the phis after them must name).
        let mut values = BTreeMap::new();
        let mut ends = BTreeMap::new();
        // Phis that came with a call: they name the blocks as they end already.
        let mut settled = BTreeSet::new();
        // The block being copied: its own label, where it starts, the label it goes by now.
        let (mut own, mut start, mut cur) = (0u32, 0usize, 0u32);
        for (o, a) in body {
            if out.len() > MAX_INSTS {
                return Err(Error::Shape("program too large once its calls are inlined"));
            }
            match *o {
                op::LABEL => {
                    own = a.first().copied().ok_or(Error::Truncated)?;
                    (start, cur) = (out.len(), own);
                }
                // A loop's header split by a call: the header is the part before it.
                op::LOOP_MERGE if cur != own => {
                    out.insert(start + 1, (*o, a.clone()));
                    continue;
                }
                op::FUNCTION_CALL => {
                    let callee = a.get(2).copied().ok_or(Error::Truncated)?;
                    let inner = self.expand(callee, depth + 1)?;
                    if self.all || labels(&inner) > 1 {
                        let from = out.len();
                        cur = self.splice(&mut out, a, &inner, cur, &mut values)?;
                        settled.extend(out[from..].iter().filter(|i| i.0 == op::PHI).map(|i| i.1[1]));
                        if cur != own {
                            ends.insert(own, cur);
                        }
                        continue;
                    }
                }
                _ => {}
            }
            out.push((*o, a.clone()));
        }
        if !values.is_empty() || !ends.is_empty() {
            for (o, a) in out.iter_mut() {
                for k in 0..a.len() {
                    if *o == op::PHI && k >= 2 && k % 2 == 1 {
                        if !settled.contains(&a[1]) {
                            a[k] = resolve(&ends, a[k]);
                        }
                    } else if names_id(*o, a, k) {
                        a[k] = resolve(&values, a[k]);
                    }
                }
            }
        }
        self.done.insert(f, out.clone());
        Ok(out)
    }

    /// Appends a copy of `inner`, called by `call` from block `cur`; returns the label
    /// of the block the caller goes on in.
    fn splice(&mut self, out: &mut Vec<Inst>, call: &[u32], inner: &[Inst], mut cur: u32, values: &mut BTreeMap<u32, u32>) -> Result<u32, Error> {
        let (ty, result) = (call[0], call[1]);
        let (params, _) = &self.funcs[&call[2]];
        if params.len() != call.len() - 3 {
            return Err(Error::Shape("call arguments"));
        }
        let mut map: BTreeMap<u32, u32> = params.iter().copied().zip(call[3..].iter().copied()).collect();
        let inner: Vec<&Inst> = inner.iter().filter(|i| !is_debug(i.0)).collect();
        let is_return = |i: &&Inst| matches!(i.0, op::RETURN | op::RETURN_VALUE);
        let at_end = inner.iter().filter(|i| is_return(i)).count() == 1 && inner.last().map_or(false, is_return);
        let mut region = None;
        if !at_end {
            let var = if inner.iter().any(|i| i.0 == op::RETURN_VALUE) {
                let (ptr, var) = (self.fresh()?, self.fresh()?);
                self.pointers.push((ptr, ty));
                out.push((op::VARIABLE, vec![ptr, var, storage::FUNCTION]));
                Some(var)
            } else {
                None
            };
            let (head, end) = (self.fresh()?, self.fresh()?);
            out.push((op::BRANCH, vec![head]));
            out.push((op::LABEL, vec![head]));
            out.push((REGION_MERGE, vec![end]));
            region = Some((end, var));
            cur = head;
        }
        let Some((op::LABEL, entry)) = inner.first().map(|i| (i.0, &i.1)) else {
            return Err(Error::Shape("function without a first block"));
        };
        map.insert(entry[0], cur);
        for (o, a) in &inner[1..] {
            if let Some(&id) = result_at(*o).and_then(|k| a.get(k)) {
                let n = self.fresh()?;
                self.copies.push((n, id));
                map.insert(id, n);
            }
        }
        for (o, a) in &inner[1..] {
            let mut a = a.clone();
            for k in 0..a.len() {
                if names_id(*o, &a, k) {
                    // Once only: an argument may have the id of something copied here.
                    a[k] = map.get(&a[k]).copied().unwrap_or(a[k]);
                }
            }
            match (*o, region) {
                (op::RETURN, None) => {}
                (op::RETURN_VALUE, None) => {
                    values.insert(result, a[0]);
                }
                (op::RETURN, Some((end, _))) => out.push((op::BRANCH, vec![end])),
                (op::RETURN_VALUE, Some((end, var))) => {
                    out.push((op::STORE, vec![var.unwrap_or(0), a[0]]));
                    out.push((op::BRANCH, vec![end]));
                }
                (o, _) => {
                    if o == op::LABEL {
                        cur = a[0];
                    }
                    out.push((o, a));
                }
            }
        }
        if let Some((end, var)) = region {
            out.push((op::LABEL, vec![end]));
            if let Some(var) = var {
                out.push((op::LOAD, vec![ty, result, var]));
            }
            cur = end;
        }
        Ok(cur)
    }
}
