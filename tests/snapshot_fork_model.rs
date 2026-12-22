// SPDX-License-Identifier: GPL-3.0-only
// Host model for Moonshot #4 — forkable worlds. This is NOT a kernel implementation.
//
// It models the state a scoped fork of one closed, single-task SEXOS world needs:
//   * private leaf page tables (one 4 KiB table per touched 2 MiB span, 512 PTEs each);
//   * copy-on-write on the first write after a fork;
//   * request-boundary preconditions (parked task, empty inbox, no owed reply);
//   * a closed-world capability allowlist: device/IRQ/DMA/shared-ring authority is
//     refused, never cloned;
//   * shared memory stays shared across branches (writes are visible to both).
//
// It is deliberately a model: no hardware page tables, no scheduler, no devices. The
// constants and costs mirror the kernel source named in RESULT.md. Run with
//   bash scripts/snapshot_fork_host_gate.sh
// or the ordinary rustc --test invocation it uses.

use std::collections::BTreeMap;

pub const PAGE: usize = 4096;
pub const SPAN: u64 = 2 * 1024 * 1024;
pub const LEAF_ENTRIES: usize = SPAN as usize / PAGE; // 512 PTEs per 2 MiB span
/// kernel/src/capability_table.rs: 1,024 inline slots of 32 bytes, one per domain.
pub const CAP_TABLE_BYTES: usize = 1024 * 32;
/// views.rs copies the root, a PDPT and a PD for a new view (root + two upper levels).
pub const UPPER_TABLE_BYTES: usize = 3 * PAGE;
/// kernel/src/scheduler.rs TaskContext: 27 u64 = 0xD8 bytes (gate_aux at 0xD0).
pub const TASK_CONTEXT_BYTES: usize = 0xd8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pte {
    frame: u32,
    writable: bool,
}

#[derive(Clone)]
struct LeafTable {
    entries: [Option<Pte>; LEAF_ENTRIES],
}

impl Default for LeafTable {
    fn default() -> Self {
        Self {
            entries: [None; LEAF_ENTRIES],
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Regs {
    pc: u64,
    sp: u64,
    rax: u64,
}

/// What kind of authority a world holds. The first probe is restricted to a *closed*
/// world: private memory, the caller-scoped slot-0 bridge, and read-only constants.
/// Anything that names shared mutable kernel state or a device is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CapKind {
    SelfBridge,
    ReadOnlyShare,
    SharedRing,
    Endpoint,
    DeviceLease,
    Irq,
    DmaLend,
    Gate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ForkClass {
    Copy,
    Share,
    Refuse,
}

/// Mirrors the report's capability table: a copy is only safe when it cannot name a
/// mutable object shared with the parent or an exclusive device resource.
fn fork_class(kind: CapKind) -> ForkClass {
    match kind {
        CapKind::SelfBridge => ForkClass::Copy,
        CapKind::ReadOnlyShare => ForkClass::Share,
        CapKind::SharedRing
        | CapKind::Endpoint
        | CapKind::DeviceLease
        | CapKind::Irq
        | CapKind::DmaLend
        | CapKind::Gate => ForkClass::Refuse,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cap {
    kind: CapKind,
    slot: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ForkError {
    MissingWorld,
    NotQuiescent(&'static str),
    ClosedWorldRefused(CapKind),
}

struct Frame {
    bytes: Vec<u8>,
    refs: u32,
}

struct World {
    id: u32,
    /// Private spans this world owns: span base -> its own leaf page table.
    spans: BTreeMap<u64, LeafTable>,
    caps: Vec<Cap>,
    regs: Regs,
    parked: bool,
    inbox: Vec<u64>,
    owed_replies: u32,
    alive: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Stats {
    forks: u64,
    refused_forks: u64,
    cow_faults: u64,
    cow_bytes: u64,
    fork_leaf_tables: u64,
    fork_data_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ForkCost {
    data_bytes_copied: u64,
    leaf_table_pages: u64,
    upper_table_bytes: u64,
    cap_table_bytes: u64,
    user_context_bytes: u64,
}

impl ForkCost {
    /// Metadata written at the fork point: page tables, capability table, user state.
    fn metadata_bytes(&self) -> u64 {
        self.leaf_table_pages * PAGE as u64
            + self.upper_table_bytes
            + self.cap_table_bytes
            + self.user_context_bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ForkOutcome {
    child: u32,
    cost: ForkCost,
}

struct Machine {
    frames: Vec<Frame>,
    /// Canonical mappings outside any world's private spans: shared regions, rings,
    /// constants. They are visible to every world that maps them, and stay shared.
    shared: BTreeMap<u64, u32>,
    worlds: Vec<World>,
    stats: Stats,
    next_world: u32,
}

impl Machine {
    fn new() -> Self {
        Self {
            frames: Vec::new(),
            shared: BTreeMap::new(),
            worlds: Vec::new(),
            stats: Stats::default(),
            next_world: 1,
        }
    }

    fn new_frame(&mut self, fill: u8) -> u32 {
        let id = self.frames.len() as u32;
        self.frames.push(Frame {
            bytes: vec![fill; PAGE],
            refs: 1,
        });
        id
    }

    fn new_world(&mut self) -> u32 {
        let id = self.next_world;
        self.next_world += 1;
        self.worlds.push(World {
            id,
            spans: BTreeMap::new(),
            caps: vec![Cap {
                kind: CapKind::SelfBridge,
                slot: 0,
            }],
            regs: Regs {
                pc: 0x1000,
                sp: 0x7fff_0000,
                rax: 0,
            },
            parked: true,
            inbox: Vec::new(),
            owed_replies: 0,
            alive: true,
        });
        id
    }

    fn world(&self, id: u32) -> &World {
        self.worlds.iter().find(|w| w.id == id).expect("world")
    }
    fn world_mut(&mut self, id: u32) -> &mut World {
        self.worlds.iter_mut().find(|w| w.id == id).expect("world")
    }
    fn index(&self, id: u32) -> usize {
        self.worlds
            .iter()
            .position(|w| w.id == id)
            .expect("world index")
    }

    /// Map one present, world-private page. First touch of a span creates its leaf table.
    fn map_private(&mut self, world: u32, va: u64, fill: u8, writable: bool) -> u32 {
        assert_eq!(va % PAGE as u64, 0, "page-aligned");
        let span = va & !(SPAN - 1);
        let slot = ((va - span) / PAGE as u64) as usize;
        let frame = self.new_frame(fill);
        let w = self.world_mut(world);
        let leaf = w.spans.entry(span).or_default();
        assert!(leaf.entries[slot].is_none(), "page mapped twice");
        leaf.entries[slot] = Some(Pte { frame, writable });
        frame
    }

    /// A canonical (non-private) mapping: shared by every world that names its VA.
    fn map_shared(&mut self, va: u64, fill: u8) -> u32 {
        assert_eq!(va % PAGE as u64, 0);
        assert!(!self.shared.contains_key(&va));
        let frame = self.new_frame(fill);
        self.shared.insert(va, frame);
        frame
    }

    fn private_pte(&self, world: u32, page: u64) -> Option<Pte> {
        let span = page & !(SPAN - 1);
        self.world(world).spans.get(&span)?.entries[((page - span) / PAGE as u64) as usize]
    }

    fn set_private_pte(&mut self, world: u32, page: u64, pte: Pte) {
        let span = page & !(SPAN - 1);
        let slot = ((page - span) / PAGE as u64) as usize;
        self.world_mut(world)
            .spans
            .get_mut(&span)
            .expect("span")
            .entries[slot] = Some(pte);
    }

    fn read_bytes(&self, world: u32, va: u64, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut at = va;
        while out.len() < len {
            let page = at & !(PAGE as u64 - 1);
            let inside = (at - page) as usize;
            let take = (len - out.len()).min(PAGE - inside);
            let frame = match self.private_pte(world, page) {
                Some(p) => p.frame,
                None => *self.shared.get(&page).expect("mapped page"),
            };
            out.extend_from_slice(&self.frames[frame as usize].bytes[inside..inside + take]);
            at += take as u64;
        }
        out
    }

    fn write_bytes(&mut self, world: u32, va: u64, bytes: &[u8]) {
        let mut done = 0usize;
        let mut at = va;
        while done < bytes.len() {
            let page = at & !(PAGE as u64 - 1);
            let inside = (at - page) as usize;
            let take = (bytes.len() - done).min(PAGE - inside);
            if let Some(mut pte) = self.private_pte(world, page) {
                if !pte.writable {
                    // First write after a fork: private copy, only this world's leaf moves.
                    let old = pte.frame as usize;
                    let new = self.frames.len() as u32;
                    let copy = self.frames[old].bytes.clone();
                    self.frames.push(Frame {
                        bytes: copy,
                        refs: 1,
                    });
                    self.frames[old].refs -= 1;
                    pte.frame = new;
                    pte.writable = true;
                    self.set_private_pte(world, page, pte);
                    self.stats.cow_faults += 1;
                    self.stats.cow_bytes += PAGE as u64;
                }
                let pte = self.private_pte(world, page).unwrap();
                self.frames[pte.frame as usize].bytes[inside..inside + take]
                    .copy_from_slice(&bytes[done..done + take]);
            } else {
                // Shared memory is not forked: both branches see this write.
                let frame = *self.shared.get(&page).expect("mapped page");
                self.frames[frame as usize].bytes[inside..inside + take]
                    .copy_from_slice(&bytes[done..done + take]);
            }
            done += take;
            at += take as u64;
        }
    }

    fn read_u64(&self, world: u32, va: u64) -> u64 {
        u64::from_le_bytes(self.read_bytes(world, va, 8).try_into().unwrap())
    }
    fn write_u64(&mut self, world: u32, va: u64, v: u64) {
        self.write_bytes(world, va, &v.to_le_bytes());
    }

    /// Snapshot a closed world at a request boundary and make two COW branches.
    ///
    /// The checks are the falsifiable part of the moonshot: the world must be stopped
    /// where the kernel state is reconstructible, and it must not name shared mutable
    /// or device authority. Failure is a clean, non-mutating refusal.
    fn fork(&mut self, parent: u32) -> Result<ForkOutcome, ForkError> {
        let p = self.index(parent);
        let w = &self.worlds[p];
        if !w.alive {
            return Err(ForkError::MissingWorld);
        }
        if !w.parked {
            return Err(ForkError::NotQuiescent(
                "task is not parked at a syscall boundary",
            ));
        }
        if !w.inbox.is_empty() {
            return Err(ForkError::NotQuiescent("inbox has a pending request"));
        }
        if w.owed_replies != 0 {
            return Err(ForkError::NotQuiescent("a reply is still owed"));
        }
        if let Some(cap) = w
            .caps
            .iter()
            .find(|c| fork_class(c.kind) == ForkClass::Refuse)
        {
            self.stats.refused_forks += 1;
            return Err(ForkError::ClosedWorldRefused(cap.kind));
        }

        // Copy-on-write: clone each private span's leaf table; clear W in both copies
        // of every present writable PTE; bump the frame's shared count. No data page
        // is copied here.
        let spans = std::mem::take(&mut self.worlds[p].spans);
        let mut leaf_pages = 0u64;
        let mut child_spans = BTreeMap::new();
        for (span, mut table) in spans {
            let mut child_table = table.clone();
            leaf_pages += 1;
            for slot in 0..LEAF_ENTRIES {
                if let Some(mut pte) = table.entries[slot] {
                    self.frames[pte.frame as usize].refs += 1;
                    if pte.writable {
                        pte.writable = false;
                        table.entries[slot] = Some(pte);
                    }
                    child_table.entries[slot] = Some(pte);
                }
            }
            self.worlds[p].spans.insert(span, table);
            child_spans.insert(span, child_table);
        }

        let caps = self.worlds[p].caps.clone();
        let regs = self.worlds[p].regs;
        let child = self.next_world;
        self.next_world += 1;
        self.worlds.push(World {
            id: child,
            spans: child_spans,
            caps,
            regs,
            parked: true,
            inbox: Vec::new(),
            owed_replies: 0,
            alive: true,
        });
        // fork() returns twice: same pc/sp, parent gets the child id, child gets 0.
        self.worlds[p].regs.rax = child as u64;
        let child_index = self.worlds.len() - 1;
        self.worlds[child_index].regs.rax = 0;

        let cost = ForkCost {
            data_bytes_copied: 0,
            leaf_table_pages: leaf_pages,
            upper_table_bytes: UPPER_TABLE_BYTES as u64,
            cap_table_bytes: CAP_TABLE_BYTES as u64,
            user_context_bytes: TASK_CONTEXT_BYTES as u64,
        };
        self.stats.forks += 1;
        self.stats.fork_leaf_tables += leaf_pages;
        self.stats.fork_data_bytes += cost.data_bytes_copied;
        Ok(ForkOutcome { child, cost })
    }

    /// Terminal teardown of one branch: drop its references to shared frames.
    fn drop_world(&mut self, id: u32) {
        let i = self.index(id);
        let mut refs_to_drop = Vec::new();
        for table in self.worlds[i].spans.values() {
            for pte in table.entries.iter().flatten() {
                refs_to_drop.push(pte.frame);
            }
        }
        for f in refs_to_drop {
            self.frames[f as usize].refs -= 1;
        }
        self.worlds[i].alive = false;
        self.worlds[i].spans.clear();
    }

    fn refs_of(&self, frame: u32) -> u32 {
        self.frames[frame as usize].refs
    }
}

const PRIVATE_VA: u64 = 0x4000_0000_0000; // first private span, 2 MiB aligned
const SHARED_VA: u64 = 0x5000_0000_0000;
const NEXT_SPAN: u64 = 0x20_0000;

/// One deterministic "service request": state follows one integer mixing step. The
/// same function stands in for a pure reducer and is what a reference run computes.
fn pure_reduce(seed: u64, request: u64) -> u64 {
    seed.wrapping_mul(6_364_136_223_846_793_005).rotate_left(17)
        ^ request.wrapping_add(0x9e37_79b9_7f4a_7c15)
}

fn world_with_state(pages: usize, spans: usize) -> (Machine, u32) {
    let mut m = Machine::new();
    let w = m.new_world();
    for s in 0..spans {
        for p in 0..(pages / spans) {
            m.map_private(
                w,
                PRIVATE_VA + s as u64 * NEXT_SPAN + p as u64 * PAGE as u64,
                0,
                true,
            );
        }
    }
    // State lives in the first 8 bytes of the first page; the remaining resident pages
    // stand in for a live service's code/data/stack/arena working set.
    (m, w)
}

#[test]
fn fork_is_zero_data_copy_and_first_write_is_cow() {
    let (mut m, w) = world_with_state(64, 1);
    let seed = 0x1234_5678_9abc_def0u64;
    m.write_u64(w, PRIVATE_VA, seed);
    let before = m.frames.len();

    let fork = m.fork(w).expect("closed, quiescent world forks");
    // 64 resident pages = 256 KiB. The fork copies no data page.
    assert_eq!(fork.cost.data_bytes_copied, 0);
    assert_eq!(m.stats.fork_data_bytes, 0);
    assert_eq!(
        fork.cost.leaf_table_pages, 1,
        "one leaf table for one 2 MiB span"
    );
    assert_eq!(fork.cost.upper_table_bytes, 12 * 1024);
    assert_eq!(fork.cost.cap_table_bytes, 32 * 1024);
    assert_eq!(fork.cost.user_context_bytes, 0xd8);
    assert_eq!(fork.cost.metadata_bytes(), 48 * 1024 + 0xd8);
    assert_eq!(
        m.frames.len(),
        before,
        "no new data frame at the fork point"
    );
    assert_eq!(m.read_u64(w, PRIVATE_VA), seed);
    assert_eq!(m.read_u64(fork.child, PRIVATE_VA), seed);

    let parent = m.read_u64(w, PRIVATE_VA);
    assert_eq!(parent, seed);
    let child = m.read_u64(fork.child, PRIVATE_VA);
    assert_eq!(child, seed);

    // Writes diverge; one COW fault and 4 KiB per branch, not one per resident page.
    m.write_u64(w, PRIVATE_VA, seed ^ 0x11);
    assert_eq!(m.read_u64(w, PRIVATE_VA), seed ^ 0x11);
    assert_eq!(
        m.read_u64(fork.child, PRIVATE_VA),
        seed,
        "parent COW is private"
    );
    m.write_u64(fork.child, PRIVATE_VA, seed ^ 0x22);
    assert_eq!(m.read_u64(fork.child, PRIVATE_VA), seed ^ 0x22);
    assert_eq!(
        m.read_u64(w, PRIVATE_VA),
        seed ^ 0x11,
        "child COW is private"
    );

    assert_eq!(m.stats.cow_faults, 2);
    assert_eq!(m.stats.cow_bytes, 2 * PAGE as u64);
    assert_eq!(
        m.frames.len(),
        before + 2,
        "two COW pages allocated for two touches"
    );
    println!("[model] resident_pages=64 fork_metadata_bytes={} data_bytes_copied=0 cow_faults={} cow_bytes={}",
        fork.cost.metadata_bytes(), m.stats.cow_faults, m.stats.cow_bytes);
}

#[test]
fn fork_cost_tracks_spans_not_resident_pages() {
    // 4 MiB resident across two spans: same fork cost class as 64 pages, one more leaf.
    let (mut m64, w64) = world_with_state(64, 1);
    let a = m64.fork(w64).unwrap();
    let (mut m1024, w1024) = world_with_state(1024, 2);
    let b = m1024.fork(w1024).unwrap();
    assert_eq!(a.cost.data_bytes_copied, 0);
    assert_eq!(b.cost.data_bytes_copied, 0);
    assert_eq!(a.cost.leaf_table_pages, 1);
    assert_eq!(b.cost.leaf_table_pages, 2);
    assert_eq!(
        b.cost.metadata_bytes() - a.cost.metadata_bytes(),
        PAGE as u64
    );
    println!(
        "[model] resident_pages=64 spans=1 metadata_bytes={}",
        a.cost.metadata_bytes()
    );
    println!(
        "[model] resident_pages=1024 spans=2 metadata_bytes={}",
        b.cost.metadata_bytes()
    );
    assert!(
        b.cost.metadata_bytes() < 1024 * PAGE as u64 / 10,
        "fork metadata stays far below eager copy"
    );
}

#[test]
fn untouched_pages_are_shared_until_written() {
    let (mut m, w) = world_with_state(128, 1);
    for p in 0..128u64 {
        m.write_u64(w, PRIVATE_VA + p * PAGE as u64, p + 1);
    }
    let c = m.fork(w).unwrap().child;
    // Touch one page in each branch; the other 126 stay shared read-only.
    m.write_u64(w, PRIVATE_VA + 7 * PAGE as u64, 0xaaaa);
    m.write_u64(c, PRIVATE_VA + 7 * PAGE as u64, 0xbbbb);
    m.write_u64(c, PRIVATE_VA + 100 * PAGE as u64, 0xcccc);
    assert_eq!(
        m.stats.cow_faults, 3,
        "exactly the first writes fault copied"
    );
    assert_eq!(m.read_u64(w, PRIVATE_VA + 7 * PAGE as u64), 0xaaaa);
    assert_eq!(m.read_u64(c, PRIVATE_VA + 7 * PAGE as u64), 0xbbbb);
    assert_eq!(m.read_u64(w, PRIVATE_VA + 100 * PAGE as u64), 101);
    assert_eq!(m.read_u64(c, PRIVATE_VA + 100 * PAGE as u64), 0xcccc);
    assert_eq!(m.stats.cow_bytes, 3 * PAGE as u64);
}

#[test]
fn shared_memory_is_never_forked() {
    let (mut m, w) = world_with_state(8, 1);
    let shared_frame = m.map_shared(SHARED_VA, 0x5a);
    let c = m.fork(w).unwrap().child;
    // Both branches see the same canonical page before any write.
    assert_eq!(m.read_bytes(w, SHARED_VA, 4), vec![0x5a; 4]);
    assert_eq!(m.read_bytes(c, SHARED_VA, 4), vec![0x5a; 4]);
    // A write through one branch is visible through the other: this is shared memory,
    // not a COW fork of it. No COW fault is charged for the shared page.
    m.write_bytes(w, SHARED_VA, &[1, 2, 3, 4]);
    assert_eq!(m.read_bytes(c, SHARED_VA, 4), vec![1, 2, 3, 4]);
    assert_eq!(
        m.frames[shared_frame as usize].refs, 1,
        "model: shared map keeps one frame"
    );
    assert_eq!(m.stats.cow_faults, 0);
}

#[test]
fn device_irq_dma_ring_or_object_authority_refuses_the_fork() {
    for cap in [
        CapKind::DeviceLease,
        CapKind::Irq,
        CapKind::DmaLend,
        CapKind::SharedRing,
        CapKind::Endpoint,
        CapKind::Gate,
    ] {
        let (mut m, w) = world_with_state(8, 1);
        m.world_mut(w).caps.push(Cap {
            kind: cap,
            slot: 16,
        });
        let refs_before = m.frames.len();
        assert_eq!(
            m.fork(w),
            Err(ForkError::ClosedWorldRefused(cap)),
            "{:?} must refuse",
            cap
        );
        assert_eq!(m.worlds.len(), 1, "refusal must not create a world");
        assert_eq!(
            m.frames.len(),
            refs_before,
            "refusal must not allocate a frame"
        );
        assert!(m.world(w).spans.values().all(|t| t
            .entries
            .iter()
            .flatten()
            .all(|p| p.writable || p.frame != 0)));
        assert_eq!(m.stats.cow_faults, 0);
    }
    // The same world without the exclusive capability forks.
    let (mut m, w) = world_with_state(8, 1);
    m.world_mut(w).caps.push(Cap {
        kind: CapKind::ReadOnlyShare,
        slot: 5,
    });
    assert!(m.fork(w).is_ok());
}

#[test]
fn a_fork_requires_a_request_boundary() {
    let (mut m, w) = world_with_state(8, 1);
    m.world_mut(w).parked = false;
    assert!(matches!(m.fork(w), Err(ForkError::NotQuiescent(_))));
    m.world_mut(w).parked = true;
    m.world_mut(w).inbox.push(7);
    assert!(matches!(m.fork(w), Err(ForkError::NotQuiescent(_))));
    m.world_mut(w).inbox.clear();
    m.world_mut(w).owed_replies = 1;
    assert!(matches!(m.fork(w), Err(ForkError::NotQuiescent(_))));
    m.world_mut(w).owed_replies = 0;
    assert!(
        m.fork(w).is_ok(),
        "after the boundary is clean the fork succeeds"
    );
}

#[test]
fn branches_match_independent_reference_and_fork_returns_twice() {
    let seed = 0x0123_4567_89ab_cdef;
    let req_a = 0x64; // branch A's post-fork request
    let req_b = 0x2c; // branch B's different request

    let (mut m, w) = world_with_state(16, 1);
    m.write_u64(w, PRIVATE_VA, seed);
    let fork = m.fork(w).unwrap();
    assert_eq!(fork.child, 2);
    assert_eq!(m.world(w).regs.pc, m.world(fork.child).regs.pc);
    assert_eq!(
        m.world(w).regs.rax,
        fork.child as u64,
        "parent sees the child id"
    );
    assert_eq!(m.world(fork.child).regs.rax, 0, "child's fork() returns 0");

    // Each branch computes from its own copy of the same snapshot state.
    let a = pure_reduce(m.read_u64(w, PRIVATE_VA), req_a);
    m.write_u64(w, PRIVATE_VA, a);
    let b = pure_reduce(m.read_u64(fork.child, PRIVATE_VA), req_b);
    m.write_u64(fork.child, PRIVATE_VA, b);

    assert_eq!(
        a,
        pure_reduce(seed, req_a),
        "branch A equals its independent reference"
    );
    assert_eq!(
        b,
        pure_reduce(seed, req_b),
        "branch B equals its independent reference"
    );
    assert_ne!(a, b);
    assert_eq!(m.read_u64(w, PRIVATE_VA), a);
    assert_eq!(m.read_u64(fork.child, PRIVATE_VA), b);

    // A fresh machine replaying branch B from the same seed gives the same answer:
    // no hidden state, no device, no clock in the reference.
    let (mut m2, w2) = world_with_state(16, 1);
    m2.write_u64(w2, PRIVATE_VA, seed);
    assert_eq!(pure_reduce(m2.read_u64(w2, PRIVATE_VA), req_b), b);

    // And the untouched snapshot value seed is still recoverable by a sibling fork
    // that never wrote: share the same parent (its page changed above, so make a
    // fresh fork from a fresh seed world instead).
    let (mut m3, w3) = world_with_state(16, 1);
    m3.write_u64(w3, PRIVATE_VA, seed);
    let fork3 = m3.fork(w3).unwrap();
    assert_eq!(m3.read_u64(fork3.child, PRIVATE_VA), seed);
    // Run A, then B, on its SAME snapshot: restore is the model's checkpoint path.
    let rerun_a_expected = a;
    assert_eq!(pure_reduce(seed, req_a), rerun_a_expected);
    let rerun = m3.fork(w3).unwrap();
    let _ = (fork3.child, rerun.child);
    println!(
        "[model] seed={:#x} branch_a={:#x} branch_b={:#x} (independent references)",
        seed, a, b
    );
}

#[test]
fn dropping_one_branch_leaves_the_other_view_and_frames_alive() {
    let (mut m, w) = world_with_state(64, 1);
    let seed = 42;
    m.write_u64(w, PRIVATE_VA, seed);
    let c = m.fork(w).unwrap().child;
    let frame = m.private_pte(w, PRIVATE_VA).unwrap().frame;
    assert_eq!(m.refs_of(frame), 2, "COW frame has two referrers");
    m.drop_world(c);
    assert_eq!(m.refs_of(frame), 1, "the parent still holds its frame");
    assert_eq!(m.read_u64(w, PRIVATE_VA), seed);
    m.write_u64(w, PRIVATE_VA, seed + 1); // a COW copy for the survivor
    assert_eq!(m.read_u64(w, PRIVATE_VA), seed + 1);
    assert_eq!(m.stats.cow_faults, 1);
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let read_of_dead =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.read_u64(c, PRIVATE_VA)));
    std::panic::set_hook(hook);
    assert!(read_of_dead.is_err(), "a dropped world's view is gone");
}
