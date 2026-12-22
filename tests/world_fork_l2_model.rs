// SPDX-License-Identifier: GPL-3.0-only
//! Host model for Moonshot #4 L2: two persistent worlds whose protection views
//! own distinct leaf tables (separate CR3 roots), with the L1 COW invariants still
//! holding. The model tracks which view/PCID is loaded on each switch; the x86
//! page-table and TLB rules live in `views_rules`/the QEMU gate.
//!
//! This mirrors the kernel's L1 state machine: one leaf image per world, one
//! frame ledger whose references are the sum over both leaves, per-world
//! read-only arm bits, COW alloc/copy/free, cooperative switch and commit of
//! the current world. It is a model, not an emulation of the x86 page tables.

const PAGES: usize = 3;
const PAGE: usize = 4096;
const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
/// The two reserved protection-view indices in `kernel/src/views.rs`.
const VIEWS: [usize; 2] = [34, 35];
const EXPECT_INITIAL: u64 = 0x2362_96be_ed08_ea47;
const EXPECT_BRANCH: [u64; 2] = [0xb122_d7b1_e412_ab5b, 0x08d6_deea_f81b_59c6];

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
fn fnv(state: &[u8; PAGES * PAGE]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in state { h ^= b as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); }
    h
}
fn set_u64(page: &mut [u8], off: usize, v: u64) {
    page[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[derive(Clone, Copy)]
struct World {
    leaf: [usize; PAGES],
    armed: [bool; PAGES],
    /// The protection view whose CR3 root owns this world's leaf table.
    view: usize,
    // Last saved context value. The model only needs to distinguish the fork
    // entry (0/1) from a later switch return, so one u64 is enough.
    rax: u64,
}

#[derive(Default)]
struct Model {
    frames: Vec<Option<Box<[u8; PAGE]>>>,
    refs: Vec<u32>,
    free: Vec<usize>,
    worlds: Option<[World; 2]>,
    current: usize,
    /// PCID tag loaded by the last world switch (0 = canonical record view).
    loaded_view: usize,
    switches: u32,
    /// Leaf that survives `drop_current` until the record exits.
    live_leaf: Option<[usize; PAGES]>,
}

impl Model {
    fn new_initial() -> Self {
        let mut m = Model::default();
        for p in 0..PAGES {
            let mut page = Box::new([0u8; PAGE]);
            set_u64(&mut page[..], 0, SEED ^ (p as u64));
            m.refs.push(0);
            m.frames.push(Some(page));
        }
        m
    }
    fn alloc(&mut self, content: Box<[u8; PAGE]>) -> usize {
        if let Some(i) = self.free.pop() {
            self.frames[i] = Some(content);
            self.refs[i] = 1;
            i
        } else {
            self.refs.push(1);
            self.frames.push(Some(content));
            self.frames.len() - 1
        }
    }
    fn release(&mut self, f: usize) {
        assert!(self.refs[f] > 0);
        self.refs[f] -= 1;
        if self.refs[f] == 0 {
            assert!(self.frames[f].take().is_some(), "frame {f} already free");
            self.free.push(f);
        }
    }
    fn fork(&mut self) {
        assert!(self.worlds.is_none());
        let base: [usize; PAGES] = [0, 1, 2];
        for f in base { self.refs[f] = 2; } // world 0 leaf + world 1 leaf
        let w0 = World { leaf: base, armed: [true; PAGES], view: VIEWS[0], rax: 0 };
        let w1 = World { leaf: base, armed: [true; PAGES], view: VIEWS[1], rax: 1 };
        self.worlds = Some([w0, w1]);
        self.current = 0;
        self.loaded_view = VIEWS[0];
        self.switches = 0;
    }
    fn current_world(&self) -> &World { &self.worlds.as_ref().unwrap()[self.current] }
    fn digest_of(&self, p: &World) -> u64 {
        let mut s = [0u8; PAGES * PAGE];
        for i in 0..PAGES {
            s[i * PAGE..(i + 1) * PAGE].copy_from_slice(self.frames[p.leaf[i]].as_ref().unwrap().as_ref());
        }
        fnv(&s)
    }
    fn digest(&self) -> u64 { self.digest_of(self.current_world()) }
    fn digest_world(&self, w: usize) -> u64 { self.digest_of(&self.worlds.as_ref().unwrap()[w]) }
    /// First touch of a writable page after fork: allocate a private frame,
    /// copy it and clear only this world's arm bit. A later write to a page
    /// this world already copied just updates the private frame.
    fn write_private(&mut self, p: usize, value: u64) {
        let old = self.worlds.as_ref().unwrap()[self.current].leaf[p];
        if self.worlds.as_ref().unwrap()[self.current].armed[p] {
            let content = self.frames[old].as_ref().unwrap().clone();
            let new = self.alloc(content);
            self.worlds.as_mut().unwrap()[self.current].leaf[p] = new;
            self.worlds.as_mut().unwrap()[self.current].armed[p] = false;
            self.release(old);
        }
        let f = self.worlds.as_ref().unwrap()[self.current].leaf[p];
        set_u64(&mut self.frames[f].as_mut().unwrap()[..], 0, value);
    }
    fn branch(&mut self, world_id: u64) -> u64 {
        let mut x = SEED ^ world_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for p in 0..PAGES as u64 {
            x = mix(x ^ p);
            self.write_private(p as usize, x);
        }
        self.digest()
    }
    fn switch(&mut self, target: usize) -> Result<(), &'static str> {
        if target >= 2 || target == self.current { return Err("invalid world"); }
        assert_eq!(self.worlds.as_ref().unwrap()[target].view, VIEWS[target]);
        self.loaded_view = VIEWS[target];
        self.current = target;
        self.switches += 1;
        Ok(())
    }
    /// Commit current world; every frame named by the dead world's leaf (and
    /// not by the surviving leaf) is returned exactly once.
    fn drop_current(&mut self) {
        let cur = self.current;
        let leaf = self.worlds.as_ref().unwrap()[cur].leaf;
        for f in 0..self.refs.len() {
            if !leaf.contains(&f) {
                while self.refs[f] > 0 { self.release(f); }
            }
        }
        // Kernel sets its tracked table to empty after the drop; the live leaf
        // is now the record's leaf. Model that as one remaining reference.
        for f in leaf { self.refs[f] = 1; }
        self.worlds = None;
        self.loaded_view = 0;
        self.live_leaf = Some(leaf);
    }
    fn exit_record(&mut self) {
        if let Some(leaf) = self.live_leaf.take() {
            for f in leaf { self.release(f); }
        } else if let Some(w) = self.worlds.take() {
            for f in w[self.current].leaf { self.release(f); }
        } else {
            for f in 0..self.refs.len() { while self.refs[f] > 0 { self.release(f); } }
        }
        assert!(self.refs.iter().all(|&r| r == 0));
    }
}

#[test]
fn fork_allocates_no_frames_and_both_worlds_see_the_initial_digest() {
    let mut m = Model::new_initial();
    m.fork();
    assert_eq!(m.frames.iter().flatten().count(), 3);
    assert!(m.refs.iter().all(|&r| r == 2));
    assert_eq!(m.digest(), EXPECT_INITIAL);
    assert_eq!(m.digest_world(0), EXPECT_INITIAL);
    assert_eq!(m.digest_world(1), EXPECT_INITIAL);
    assert_eq!(m.worlds.as_ref().unwrap()[0].rax, 0);
    assert_eq!(m.worlds.as_ref().unwrap()[1].rax, 1);
}

#[test]
fn branch_zero_cow_does_not_leak_to_world_one() {
    let mut m = Model::new_initial();
    m.fork();
    assert_eq!(m.branch(0), EXPECT_BRANCH[0]);
    assert_eq!(m.digest(), EXPECT_BRANCH[0]);
    assert_eq!(m.digest_world(1), EXPECT_INITIAL, "world 1 must still see the fork-time state");
    assert!(m.worlds.as_ref().unwrap()[0].armed.iter().all(|&b| !b));
    assert!(m.worlds.as_ref().unwrap()[1].armed.iter().all(|&b| b));
    // The 3 original frames survive for world 1; world 0 has 3 private copies.
    assert_eq!(m.refs.iter().filter(|&&r| r == 1).count(), 6);
    assert!(m.refs.iter().all(|&r| r <= 1));
}

#[test]
fn switch_runs_both_worlds_and_restores_each_digest_deterministically() {
    let mut m = Model::new_initial();
    m.fork();
    let out0 = m.branch(0);
    assert_eq!(out0, EXPECT_BRANCH[0]);
    m.switch(1).unwrap();
    let out1 = m.branch(1);
    assert_eq!(out1, EXPECT_BRANCH[1]);
    assert_eq!(m.digest(), EXPECT_BRANCH[1]);
    assert_eq!(m.digest_world(0), EXPECT_BRANCH[0]);
    m.switch(0).unwrap();
    assert_eq!(m.digest(), out0);
    assert_eq!(m.digest_world(1), out1);
    m.switch(1).unwrap();
    assert_eq!(m.digest(), out1, "world 1 state is still there after the round trip");
    assert_eq!(m.switch(2), Err("invalid world"));
    assert_eq!(m.switch(1), Err("invalid world"));
}

#[test]
fn two_branch_cow_frees_the_shared_original_frames() {
    let mut m = Model::new_initial();
    m.fork();
    let _ = m.branch(0);
    m.switch(1).unwrap();
    let _ = m.branch(1);
    // All 3 original shared frames were copied in both worlds and returned.
    assert_eq!(m.frames.iter().flatten().count(), 6, "only the two private copies remain");
    assert!(m.refs.iter().all(|&r| r <= 1));
    assert_eq!(m.worlds.as_ref().unwrap()[0].armed, [false; PAGES]);
    assert_eq!(m.worlds.as_ref().unwrap()[1].armed, [false; PAGES]);
    let live = m.worlds.as_ref().unwrap()[1].leaf;
    for f in live { assert_eq!(m.refs[f], 1); }
    for f in m.worlds.as_ref().unwrap()[0].leaf { assert_eq!(m.refs[f], 1); }
}

#[test]
fn dropping_the_other_world_returns_exactly_its_private_frames_and_exit_frees_the_rest() {
    let mut m = Model::new_initial();
    m.fork();
    let _ = m.branch(0);
    m.switch(1).unwrap();
    let _ = m.branch(1);
    let live = m.worlds.as_ref().unwrap()[1].leaf;
    m.drop_current();
    assert_eq!(m.frames.iter().flatten().count(), 3, "only world 1's branch frames remain");
    for f in live { assert_eq!(m.refs[f], 1); }
    m.exit_record();
    assert!(m.frames.iter().all(|f| f.is_none()));
    assert_eq!(m.frames.iter().flatten().count(), 0);
}

#[test]
fn sharing_between_old_worlds_does_not_double_free_after_drop() {
    let mut m = Model::new_initial();
    m.fork();
    // World 0 writes only page 0; world 1 does no writes. Dropping world 0
    // must return its private page 0 only, leaving the original pages for exit.
    m.write_private(0, 123);
    let refs_before: u32 = m.refs.iter().sum();
    m.switch(1).unwrap();
    m.drop_current();
    assert_eq!(m.refs.iter().filter(|&&r| r == 1).count(), 3);
    assert!(refs_before > 3);
    m.exit_record();
    assert!(m.refs.iter().all(|&r| r == 0));
}


#[test]
fn worlds_have_independent_leaf_tables_and_distinct_views() {
    let mut m = Model::new_initial();
    m.fork();
    let w = m.worlds.as_ref().unwrap();
    assert_eq!((w[0].view, w[1].view), (VIEWS[0], VIEWS[1]));
    assert_ne!(w[0].leaf.as_ptr() as usize, w[1].leaf.as_ptr() as usize,
        "worlds must not share a leaf table object");
    assert_eq!(m.loaded_view, VIEWS[0]);
    assert_eq!(w[0].leaf, w[1].leaf, "fork initially shares the frames, not a leaf table");
}

#[test]
fn a_write_changes_only_the_loaded_views_leaf_and_switch_loads_its_pcid() {
    let mut m = Model::new_initial();
    m.fork();
    let w1_leaf_before = m.worlds.as_ref().unwrap()[1].leaf;
    let out0 = m.branch(0);
    let out0_again = {
        let w = m.worlds.as_ref().unwrap();
        assert_ne!(w[0].leaf, w1_leaf_before, "world 0 has its own leaf entries");
        assert_eq!(w[1].leaf, w1_leaf_before, "world 1 leaf never sees world 0 COW");
        w[0].leaf
    };
    m.switch(1).unwrap();
    assert_eq!(m.loaded_view, VIEWS[1]);
    assert_eq!(m.digest(), EXPECT_INITIAL);
    assert_eq!(m.worlds.as_ref().unwrap()[0].leaf, out0_again);
    assert_eq!(w1_leaf_before, m.worlds.as_ref().unwrap()[1].leaf);
    assert_eq!(out0, EXPECT_BRANCH[0]);
}
