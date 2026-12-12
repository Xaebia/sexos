// SPDX-License-Identifier: GPL-3.0-only
//! `#![no_std]` lock-free real-time primitives for EuropaRack (`moan-modular`):
//! - `ModularCommandRing<CAP>`: SPSC atomic Acquire/Release command ring (`SetParam`, `NoteEvent`)
//! - `ScopeTelemetrySnapshot`: Fixed-size audio waveform, vactrol LEDs, and stereo peak telemetry
//! - `GarbageQueue<T, CAP>`: SPSC retired-object queue so the audio thread never drops/deallocates
//! - `CompiledPlanSlot` & `CompiledPatchSwap` (`PatchGraphHandle`): Off-thread compile + atomic live swap

extern crate alloc;
use alloc::boxed::Box;
use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::ptr;
use core::sync::atomic::{fence, AtomicBool, AtomicPtr, AtomicUsize, Ordering};

use crate::graph::{Error, NodeId, PatchGraph};
use crate::signal::ModularMidiEvent;

/// Lock-free real-time control command sent from UI/MIDI/OSC/MCP to the audio thread.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ModularCommand {
    SetParam { node: NodeId, param: u16, value: f32 },
    NoteEvent(ModularMidiEvent),
}

/// Zero-allocation, `#![no_std]` lock-free Single-Producer Single-Consumer command ring.
pub struct ModularCommandRing<const CAP: usize> {
    buf: UnsafeCell<[MaybeUninit<ModularCommand>; CAP]>,
    head: AtomicUsize,
    tail: AtomicUsize,
    dropped: AtomicUsize,
}

unsafe impl<const CAP: usize> Send for ModularCommandRing<CAP> {}
unsafe impl<const CAP: usize> Sync for ModularCommandRing<CAP> {}

impl<const CAP: usize> Default for ModularCommandRing<CAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAP: usize> ModularCommandRing<CAP> {
    pub const fn new() -> Self {
        Self {
            buf: UnsafeCell::new([MaybeUninit::uninit(); CAP]),
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            dropped: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn push(&self, cmd: ModularCommand) -> bool {
        if CAP < 2 {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let tail = self.tail.load(Ordering::Relaxed);
        let next = if tail + 1 >= CAP { 0 } else { tail + 1 };
        if next == self.head.load(Ordering::Acquire) {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        // SAFETY: SPSC producer owns slot `tail` until `tail` advances with Release.
        unsafe {
            (*self.buf.get())[tail].write(cmd);
        }
        self.tail.store(next, Ordering::Release);
        true
    }

    #[inline]
    pub fn pop(&self) -> Option<ModularCommand> {
        if CAP < 2 {
            return None;
        }
        let head = self.head.load(Ordering::Relaxed);
        if head == self.tail.load(Ordering::Acquire) {
            return None;
        }
        // SAFETY: SPSC consumer owns slot `head` after Acquire sees `tail != head`.
        let cmd = unsafe { (*self.buf.get())[head].assume_init_read() };
        let next = if head + 1 >= CAP { 0 } else { head + 1 };
        self.head.store(next, Ordering::Release);
        Some(cmd)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.head.load(Ordering::Acquire) == self.tail.load(Ordering::Acquire)
    }

    #[inline]
    pub fn len(&self) -> usize {
        if CAP < 2 {
            return 0;
        }
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Acquire);
        if tail >= head {
            tail - head
        } else {
            CAP - head + tail
        }
    }

    #[inline]
    pub fn dropped_count(&self) -> usize {
        self.dropped.load(Ordering::Relaxed)
    }
}

/// Zero-allocation oscilloscope & LED telemetry snapshot updated in-place by `PatchGraph`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScopeTelemetrySnapshot {
    pub waveform: [f32; 128],
    pub vactrol_led: [f32; 8],
    pub peak_l: f32,
    pub peak_r: f32,
    pub write_cursor: u32,
}

impl Default for ScopeTelemetrySnapshot {
    fn default() -> Self {
        Self::new()
    }
}

impl ScopeTelemetrySnapshot {
    pub const fn new() -> Self {
        Self {
            waveform: [0.0; 128],
            vactrol_led: [0.0; 8],
            peak_l: 0.0,
            peak_r: 0.0,
            write_cursor: 0,
        }
    }

    pub fn clear(&mut self) {
        self.waveform = [0.0; 128];
        self.vactrol_led = [0.0; 8];
        self.peak_l = 0.0;
        self.peak_r = 0.0;
        self.write_cursor = 0;
    }
}

/// `#![no_std]` lock-free SPSC garbage queue so the audio thread retires replaced graphs/plans
/// without ever invoking `dealloc`.
pub struct GarbageQueue<T, const CAP: usize> {
    slots: UnsafeCell<[MaybeUninit<T>; CAP]>,
    head: AtomicUsize,
    tail: AtomicUsize,
}

unsafe impl<T: Send, const CAP: usize> Send for GarbageQueue<T, CAP> {}
unsafe impl<T: Send, const CAP: usize> Sync for GarbageQueue<T, CAP> {}

impl<T, const CAP: usize> Default for GarbageQueue<T, CAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const CAP: usize> GarbageQueue<T, CAP> {
    pub const fn new() -> Self {
        // SAFETY: array of MaybeUninit<T> requires no initialization.
        let slots = unsafe { MaybeUninit::<[MaybeUninit<T>; CAP]>::uninit().assume_init() };
        Self {
            slots: UnsafeCell::new(slots),
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        if CAP < 2 {
            return true;
        }
        let tail = self.tail.load(Ordering::Acquire);
        let next = if tail + 1 >= CAP { 0 } else { tail + 1 };
        next == self.head.load(Ordering::Acquire)
    }

    #[inline]
    pub fn push(&self, item: T) -> Result<(), T> {
        if CAP < 2 {
            return Err(item);
        }
        let tail = self.tail.load(Ordering::Relaxed);
        let next = if tail + 1 >= CAP { 0 } else { tail + 1 };
        if next == self.head.load(Ordering::Acquire) {
            return Err(item);
        }
        // SAFETY: producer owns slot `tail`.
        unsafe {
            (*self.slots.get())[tail].write(item);
        }
        self.tail.store(next, Ordering::Release);
        Ok(())
    }

    #[inline]
    pub fn pop(&self) -> Option<T> {
        if CAP < 2 {
            return None;
        }
        let head = self.head.load(Ordering::Relaxed);
        if head == self.tail.load(Ordering::Acquire) {
            return None;
        }
        // SAFETY: consumer owns slot `head`.
        let item = unsafe { (*self.slots.get())[head].assume_init_read() };
        let next = if head + 1 >= CAP { 0 } else { head + 1 };
        self.head.store(next, Ordering::Release);
        Some(item)
    }
}

impl<T, const CAP: usize> Drop for GarbageQueue<T, CAP> {
    fn drop(&mut self) {
        while self.pop().is_some() {}
    }
}

/// Atomic single-slot handoff of a freshly compiled `Box<PatchGraph>` from control thread to audio thread.
pub struct CompiledPlanSlot {
    pending: AtomicPtr<PatchGraph>,
}

unsafe impl Send for CompiledPlanSlot {}
unsafe impl Sync for CompiledPlanSlot {}

impl Default for CompiledPlanSlot {
    fn default() -> Self {
        Self::new()
    }
}

impl CompiledPlanSlot {
    pub const fn new() -> Self {
        Self {
            pending: AtomicPtr::new(ptr::null_mut()),
        }
    }

    /// Publish a compiled `Box<PatchGraph>`. Returns any unconsumed previous pending graph
    /// so the control thread can drop it off the audio thread.
    #[inline]
    pub fn publish(&self, graph: Box<PatchGraph>) -> Option<Box<PatchGraph>> {
        let ptr = Box::into_raw(graph);
        let prev = self.pending.swap(ptr, Ordering::AcqRel);
        if prev.is_null() {
            None
        } else {
            // SAFETY: `prev` came from `Box::into_raw` and is no longer referenced by `pending`.
            Some(unsafe { Box::from_raw(prev) })
        }
    }

    /// Wait-free take by the audio thread. Returns `None` if no new compiled graph is pending.
    #[inline]
    pub fn take_pending(&self) -> Option<Box<PatchGraph>> {
        let ptr = self.pending.swap(ptr::null_mut(), Ordering::AcqRel);
        if ptr.is_null() {
            None
        } else {
            // SAFETY: `ptr` came from `Box::into_raw`.
            Some(unsafe { Box::from_raw(ptr) })
        }
    }
}

impl Drop for CompiledPlanSlot {
    fn drop(&mut self) {
        let ptr = *self.pending.get_mut();
        if !ptr.is_null() {
            // SAFETY: sole owner on drop.
            unsafe {
                drop(Box::from_raw(ptr));
            }
        }
    }
}

struct CtrlGuard<'a>(&'a AtomicBool);

impl<'a> Drop for CtrlGuard<'a> {
    #[inline]
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Lock-free off-thread compile + live audio-thread graph swap bridge.
///
/// - Control/UI/MCP/OSC threads call `publish_graph`, `reclaim_garbage`, `push_command`, `read_telemetry`
///   (control-side SPSC producers are serialized via a lightweight `#![no_std]` `AtomicBool` guard).
/// - Audio thread calls `process_with` (wait-free, zero heap allocations, zero locks, zero drops).
pub struct CompiledPatchSwap {
    slot: CompiledPlanSlot,
    garbage: GarbageQueue<Box<PatchGraph>, 16>,
    commands: ModularCommandRing<256>,
    ctrl_lock: AtomicBool,
    telemetry_seq: AtomicUsize,
    telemetry_data: UnsafeCell<ScopeTelemetrySnapshot>,
}

pub type PatchGraphHandle = CompiledPatchSwap;

unsafe impl Send for CompiledPatchSwap {}
unsafe impl Sync for CompiledPatchSwap {}

impl Default for CompiledPatchSwap {
    fn default() -> Self {
        Self::new_empty()
    }
}

impl CompiledPatchSwap {
    pub const fn new_empty() -> Self {
        Self {
            slot: CompiledPlanSlot::new(),
            garbage: GarbageQueue::new(),
            commands: ModularCommandRing::new(),
            ctrl_lock: AtomicBool::new(false),
            telemetry_seq: AtomicUsize::new(0),
            telemetry_data: UnsafeCell::new(ScopeTelemetrySnapshot::new()),
        }
    }

    pub fn new(initial: PatchGraph) -> Result<Self, Error> {
        let handle = Self::new_empty();
        handle.publish_graph(initial)?;
        Ok(handle)
    }

    #[inline]
    fn lock_ctrl(&self) -> CtrlGuard<'_> {
        while self
            .ctrl_lock
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        CtrlGuard(&self.ctrl_lock)
    }

    #[inline]
    fn reclaim_garbage_unlocked(&self) -> usize {
        let mut count = 0usize;
        while let Some(old) = self.garbage.pop() {
            drop(old);
            count += 1;
        }
        count
    }

    /// Compile `graph` off the audio thread and publish it atomically for the next audio quantum.
    pub fn publish_graph(&self, mut graph: PatchGraph) -> Result<(), Error> {
        let _guard = self.lock_ctrl();
        let _ = self.reclaim_garbage_unlocked();
        if graph.needs_recompile() {
            graph.compile()?;
        }
        let boxed = Box::new(graph);
        if let Some(unconsumed) = self.slot.publish(boxed) {
            drop(unconsumed);
        }
        Ok(())
    }

    /// Publish a compiled graph without reclaiming retired garbage first (useful when
    /// another control worker handles `reclaim_garbage` or for testing queue saturation).
    pub fn publish_graph_no_reclaim(&self, mut graph: PatchGraph) -> Result<(), Error> {
        let _guard = self.lock_ctrl();
        if graph.needs_recompile() {
            graph.compile()?;
        }
        let boxed = Box::new(graph);
        if let Some(unconsumed) = self.slot.publish(boxed) {
            drop(unconsumed);
        }
        Ok(())
    }

    /// Drop any old `PatchGraph` instances retired by the audio thread.
    pub fn reclaim_garbage(&self) -> usize {
        let _guard = self.lock_ctrl();
        self.reclaim_garbage_unlocked()
    }

    /// Enqueue a real-time parameter or MIDI command for the audio thread.
    #[inline]
    pub fn push_command(&self, cmd: ModularCommand) -> bool {
        let _guard = self.lock_ctrl();
        self.commands.push(cmd)
    }

    /// Read the latest `ScopeTelemetrySnapshot` from UI/MCP thread without blocking the audio thread.
    pub fn read_telemetry(&self) -> ScopeTelemetrySnapshot {
        loop {
            let s1 = self.telemetry_seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            // SAFETY: seqlock ensures no torn read when s1 == s2 and even.
            let snap = unsafe { *self.telemetry_data.get() };
            fence(Ordering::Acquire);
            let s2 = self.telemetry_seq.load(Ordering::Acquire);
            if s1 == s2 {
                return snap;
            }
        }
    }

    /// Execute one audio quantum (`1..=BLOCK_FRAMES`) on the audio thread with ZERO allocations,
    /// ZERO locks, and ZERO deallocations.
    #[inline]
    pub fn process_with(
        &self,
        active: &mut Option<Box<PatchGraph>>,
        frames: usize,
    ) -> ScopeTelemetrySnapshot {
        if active.is_none() || !self.garbage.is_full() {
            if let Some(new_graph) = self.slot.take_pending() {
                if let Some(old_graph) = active.replace(new_graph) {
                    // Audio thread is the sole producer to `garbage`; `!is_full()` guarantees push succeeds.
                    debug_assert!(!self.garbage.is_full());
                    let _ = self.garbage.push(old_graph);
                }
            }
        }

        let snap = if let Some(graph) = active.as_mut() {
            graph.drain_commands(&self.commands);
            graph.process_quantum(frames);
            graph.telemetry
        } else {
            ScopeTelemetrySnapshot::new()
        };

        // Wait-free seqlock write (single audio-thread writer)
        let seq = self.telemetry_seq.load(Ordering::Relaxed);
        self.telemetry_seq.store(seq.wrapping_add(1), Ordering::Release);
        fence(Ordering::Release);
        // SAFETY: single writer on audio thread while seq is odd.
        unsafe {
            *self.telemetry_data.get() = snap;
        }
        fence(Ordering::Release);
        self.telemetry_seq.store(seq.wrapping_add(2), Ordering::Release);

        snap
    }
}
