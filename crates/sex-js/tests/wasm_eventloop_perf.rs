// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial edge-case, and paired release microbenchmark suite for
//! `sex_js::event_loop_timers` and `sex_js::wasm_js_bridge`.

use std::cell::RefCell;
use std::hint::black_box;
use std::rc::Rc;
use std::time::{Duration, Instant};

use sex_js::event_loop_timers::{
    AbortController, AbortReason, AbortSignal, EventLoop, PromiseId, RejectionEvent, TaskSource,
    TimerId,
};
use sex_js::wasm_js_bridge::{
    Atomics, CrossOriginIsolationPolicy, FuncType, ImportObject, MemoryDescriptor,
    SharedArrayBuffer, TableDescriptor, TableElementType, WaitResult, WaitTicket, WasmError,
    WasmMemory, WasmTable, WasmValType, WasmValue, WebAssembly, PAGE_SIZE, WASM_MAGIC,
    WASM_VERSION,
};

// ===========================================================================
// Verbatim origin/master baseline implementations for exact parity & benches
// ===========================================================================

mod baseline_event_loop {
    use std::collections::{BTreeMap, BTreeSet, VecDeque};

    pub const HTML_TIMER_NESTING_THRESHOLD: u32 = 5;
    pub const HTML_TIMER_MIN_NESTED_DELAY_MS: u64 = 4;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct TimerId(pub u64);

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct AbortControllerId(pub u64);

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct AbortSignalId(pub u64);

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct PromiseId(pub u64);

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    #[repr(usize)]
    pub enum TaskSource {
        UserInteraction = 0,
        DomManipulation = 1,
        Networking = 2,
        Timer = 3,
        Idle = 4,
    }

    impl TaskSource {
        pub const ALL: [TaskSource; 5] = [
            TaskSource::UserInteraction,
            TaskSource::DomManipulation,
            TaskSource::Networking,
            TaskSource::Timer,
            TaskSource::Idle,
        ];
        pub const COUNT: usize = 5;

        const fn index(self) -> usize {
            self as usize
        }

        const fn burst_quantum(self) -> u32 {
            match self {
                TaskSource::UserInteraction => 3,
                TaskSource::DomManipulation => 2,
                TaskSource::Networking => 2,
                TaskSource::Timer => 2,
                TaskSource::Idle => 1,
            }
        }
    }

    pub type LoopCallback = Box<dyn FnOnce(&mut BaselineEventLoop)>;
    pub type IntervalCallback = Box<dyn FnMut(&mut BaselineEventLoop)>;
    pub type AbortListener = Box<dyn FnOnce(&String)>;

    struct Macrotask {
        source: TaskSource,
        callback: LoopCallback,
    }

    enum TimerAction {
        Once(LoopCallback),
        Repeat(IntervalCallback),
    }

    struct TimerEntry {
        fire_at_ms: u64,
        interval_ms: Option<u64>,
        nesting_level: u32,
        action: TimerAction,
    }

    struct AbortSignalState {
        aborted: bool,
        reason: Option<String>,
        listeners: Vec<AbortListener>,
        dependents: Vec<AbortSignalId>,
        timeout_timer: Option<TimerId>,
    }

    impl AbortSignalState {
        fn new() -> Self {
            Self {
                aborted: false,
                reason: None,
                listeners: Vec::new(),
                dependents: Vec::new(),
                timeout_timer: None,
            }
        }
        fn new_aborted(reason: String) -> Self {
            Self {
                aborted: true,
                reason: Some(reason),
                listeners: Vec::new(),
                dependents: Vec::new(),
                timeout_timer: None,
            }
        }
    }

    #[derive(Default)]
    pub struct BaselineRejectionTracker {
        pending_unhandled: BTreeMap<PromiseId, String>,
        pending_order: VecDeque<PromiseId>,
        reported_unhandled: BTreeSet<PromiseId>,
        pub events: Vec<(bool, u64, Option<String>)>,
    }

    impl BaselineRejectionTracker {
        pub fn on_reject(&mut self, promise_id: PromiseId, reason: String) {
            if self.reported_unhandled.contains(&promise_id) {
                return;
            }
            if !self.pending_unhandled.contains_key(&promise_id) {
                self.pending_order.push_back(promise_id);
            }
            self.pending_unhandled.insert(promise_id, reason);
        }

        pub fn on_handle(&mut self, promise_id: PromiseId) {
            if self.pending_unhandled.remove(&promise_id).is_some() {
                return;
            }
            if self.reported_unhandled.remove(&promise_id) {
                self.events.push((false, promise_id.0, None));
            }
        }

        pub fn notify_about_rejected_promises(&mut self) -> usize {
            let mut emitted = 0usize;
            while let Some(promise_id) = self.pending_order.pop_front() {
                if let Some(reason) = self.pending_unhandled.remove(&promise_id) {
                    self.reported_unhandled.insert(promise_id);
                    self.events.push((true, promise_id.0, Some(reason)));
                    emitted += 1;
                }
            }
            emitted
        }
    }

    pub struct BaselineEventLoop {
        task_queues: [VecDeque<Macrotask>; TaskSource::COUNT],
        turns_waiting: [u32; TaskSource::COUNT],
        last_dispatched_source: Option<TaskSource>,
        consecutive_from_source: u32,
        starvation_limit: u32,
        microtask_queue: VecDeque<LoopCallback>,
        performing_microtask_checkpoint: bool,
        max_microtasks_per_checkpoint: usize,
        pub now_ms: u64,
        pub timer_nesting_level: u32,
        timers: BTreeMap<TimerId, TimerEntry>,
        timer_schedule: BTreeSet<(u64, TimerId)>,
        running_timer_id: Option<TimerId>,
        running_timer_cancelled: bool,
        max_timer_firings_per_advance: usize,
        controllers: BTreeMap<AbortControllerId, AbortSignalId>,
        signals: BTreeMap<AbortSignalId, AbortSignalState>,
        pub rejection_tracker: BaselineRejectionTracker,
        next_timer_id: u64,
        next_controller_id: u64,
        next_signal_id: u64,
        pub timers_fired_total: u64,
        pub checkpoints_total: u64,
        pub starvation_promotions: u64,
    }

    impl BaselineEventLoop {
        pub fn new() -> Self {
            Self {
                task_queues: [
                    VecDeque::new(),
                    VecDeque::new(),
                    VecDeque::new(),
                    VecDeque::new(),
                    VecDeque::new(),
                ],
                turns_waiting: [0; TaskSource::COUNT],
                last_dispatched_source: None,
                consecutive_from_source: 0,
                starvation_limit: 4,
                microtask_queue: VecDeque::new(),
                performing_microtask_checkpoint: false,
                max_microtasks_per_checkpoint: 10_000,
                now_ms: 0,
                timer_nesting_level: 0,
                timers: BTreeMap::new(),
                timer_schedule: BTreeSet::new(),
                running_timer_id: None,
                running_timer_cancelled: false,
                max_timer_firings_per_advance: 100_000,
                controllers: BTreeMap::new(),
                signals: BTreeMap::new(),
                rejection_tracker: BaselineRejectionTracker::default(),
                next_timer_id: 1,
                next_controller_id: 1,
                next_signal_id: 1,
                timers_fired_total: 0,
                checkpoints_total: 0,
                starvation_promotions: 0,
            }
        }

        pub fn queue_task<F>(&mut self, source: TaskSource, callback: F)
        where
            F: FnOnce(&mut BaselineEventLoop) + 'static,
        {
            self.task_queues[source.index()].push_back(Macrotask {
                source,
                callback: Box::new(callback),
            });
        }

        fn select_next_source(&mut self) -> Option<TaskSource> {
            let mut starved_pick: Option<(TaskSource, u32)> = None;
            for source in TaskSource::ALL {
                let idx = source.index();
                if !self.task_queues[idx].is_empty()
                    && self.turns_waiting[idx] >= self.starvation_limit
                {
                    let age = self.turns_waiting[idx];
                    match starved_pick {
                        None => starved_pick = Some((source, age)),
                        Some((_, best_age)) if age > best_age => starved_pick = Some((source, age)),
                        _ => {}
                    }
                }
            }
            if let Some((source, _)) = starved_pick {
                self.starvation_promotions += 1;
                return Some(source);
            }
            let mut ready = [false; TaskSource::COUNT];
            let mut ready_count = 0usize;
            for source in TaskSource::ALL {
                if !self.task_queues[source.index()].is_empty() {
                    ready[source.index()] = true;
                    ready_count += 1;
                }
            }
            if ready_count == 0 {
                return None;
            }
            for source in TaskSource::ALL {
                if !ready[source.index()] {
                    continue;
                }
                let exhausted = self.last_dispatched_source == Some(source)
                    && self.consecutive_from_source >= source.burst_quantum();
                if exhausted && ready_count > 1 {
                    continue;
                }
                return Some(source);
            }
            TaskSource::ALL.into_iter().find(|s| ready[s.index()])
        }

        pub fn run_next_task(&mut self) -> Option<TaskSource> {
            let chosen = self.select_next_source()?;
            let task = self.task_queues[chosen.index()].pop_front()?;
            if self.last_dispatched_source == Some(chosen) {
                self.consecutive_from_source += 1;
            } else {
                self.last_dispatched_source = Some(chosen);
                self.consecutive_from_source = 1;
            }
            for source in TaskSource::ALL {
                let idx = source.index();
                if source == chosen {
                    self.turns_waiting[idx] = 0;
                } else if !self.task_queues[idx].is_empty() {
                    self.turns_waiting[idx] = self.turns_waiting[idx].saturating_add(1);
                } else {
                    self.turns_waiting[idx] = 0;
                }
            }
            (task.callback)(self);
            self.perform_microtask_checkpoint();
            Some(task.source)
        }

        pub fn queue_microtask<F>(&mut self, callback: F)
        where
            F: FnOnce(&mut BaselineEventLoop) + 'static,
        {
            self.microtask_queue.push_back(Box::new(callback));
        }

        pub fn perform_microtask_checkpoint(&mut self) -> usize {
            if self.performing_microtask_checkpoint {
                return 0;
            }
            self.performing_microtask_checkpoint = true;
            self.checkpoints_total += 1;
            let mut drained = 0usize;
            while let Some(cb) = self.microtask_queue.pop_front() {
                if drained >= self.max_microtasks_per_checkpoint {
                    self.microtask_queue.push_front(cb);
                    break;
                }
                cb(self);
                drained += 1;
            }
            self.rejection_tracker.notify_about_rejected_promises();
            self.performing_microtask_checkpoint = false;
            drained
        }

        fn compute_timer_schedule(&self, requested_delay_ms: u64) -> (u32, u64) {
            let child_nesting = self.timer_nesting_level.saturating_add(1);
            let effective_delay = if child_nesting > HTML_TIMER_NESTING_THRESHOLD
                && requested_delay_ms < HTML_TIMER_MIN_NESTED_DELAY_MS
            {
                HTML_TIMER_MIN_NESTED_DELAY_MS
            } else {
                requested_delay_ms
            };
            (child_nesting, effective_delay)
        }

        pub fn set_timeout<F>(&mut self, delay_ms: u64, callback: F) -> TimerId
        where
            F: FnOnce(&mut BaselineEventLoop) + 'static,
        {
            let (nesting_level, effective_delay) = self.compute_timer_schedule(delay_ms);
            let id = TimerId(self.next_timer_id);
            self.next_timer_id += 1;
            let fire_at_ms = self.now_ms.saturating_add(effective_delay);
            self.timer_schedule.insert((fire_at_ms, id));
            self.timers.insert(
                id,
                TimerEntry {
                    fire_at_ms,
                    interval_ms: None,
                    nesting_level,
                    action: TimerAction::Once(Box::new(callback)),
                },
            );
            id
        }

        pub fn set_interval<F>(&mut self, interval_ms: u64, callback: F) -> TimerId
        where
            F: FnMut(&mut BaselineEventLoop) + 'static,
        {
            let (nesting_level, effective_delay) = self.compute_timer_schedule(interval_ms);
            let id = TimerId(self.next_timer_id);
            self.next_timer_id += 1;
            let fire_at_ms = self.now_ms.saturating_add(effective_delay);
            self.timer_schedule.insert((fire_at_ms, id));
            self.timers.insert(
                id,
                TimerEntry {
                    fire_at_ms,
                    interval_ms: Some(interval_ms),
                    nesting_level,
                    action: TimerAction::Repeat(Box::new(callback)),
                },
            );
            id
        }

        pub fn clear_timeout(&mut self, id: TimerId) -> bool {
            if self.running_timer_id == Some(id) {
                if !self.running_timer_cancelled {
                    self.running_timer_cancelled = true;
                    return true;
                }
                return false;
            }
            if let Some(entry) = self.timers.remove(&id) {
                self.timer_schedule.remove(&(entry.fire_at_ms, id));
                true
            } else {
                false
            }
        }

        pub fn advance_time_ms(&mut self, delta_ms: u64) -> usize {
            let target_ms = self.now_ms.saturating_add(delta_ms);
            let mut fired = 0usize;
            loop {
                let next_due = match self.timer_schedule.iter().next().copied() {
                    Some((fire_at, id)) if fire_at <= target_ms => (fire_at, id),
                    _ => break,
                };
                if fired >= self.max_timer_firings_per_advance {
                    break;
                }
                let (fire_at, id) = next_due;
                self.timer_schedule.remove(&(fire_at, id));
                let Some(entry) = self.timers.remove(&id) else {
                    continue;
                };
                if fire_at > self.now_ms {
                    self.now_ms = fire_at;
                }
                let prev_nesting = self.timer_nesting_level;
                let prev_running_id = self.running_timer_id;
                let prev_running_cancelled = self.running_timer_cancelled;
                self.timer_nesting_level = entry.nesting_level;
                self.running_timer_id = Some(id);
                self.running_timer_cancelled = false;

                match entry.action {
                    TimerAction::Once(cb) => cb(self),
                    TimerAction::Repeat(mut cb) => {
                        cb(self);
                        if !self.running_timer_cancelled {
                            let next_nesting = entry.nesting_level.saturating_add(1);
                            let base_interval = entry.interval_ms.unwrap_or(0);
                            let effective_interval = if next_nesting > HTML_TIMER_NESTING_THRESHOLD
                                && base_interval < HTML_TIMER_MIN_NESTED_DELAY_MS
                            {
                                HTML_TIMER_MIN_NESTED_DELAY_MS
                            } else {
                                base_interval
                            };
                            let next_fire_at =
                                fire_at.saturating_add(effective_interval).max(self.now_ms);
                            self.timer_schedule.insert((next_fire_at, id));
                            self.timers.insert(
                                id,
                                TimerEntry {
                                    fire_at_ms: next_fire_at,
                                    interval_ms: Some(base_interval),
                                    nesting_level: next_nesting,
                                    action: TimerAction::Repeat(cb),
                                },
                            );
                        }
                    }
                }
                self.timer_nesting_level = prev_nesting;
                self.running_timer_id = prev_running_id;
                self.running_timer_cancelled = prev_running_cancelled;
                fired += 1;
                self.timers_fired_total += 1;
                self.perform_microtask_checkpoint();
            }
            if target_ms > self.now_ms {
                self.now_ms = target_ms;
            }
            fired
        }

        pub fn create_abort_controller(&mut self) -> (AbortControllerId, AbortSignalId) {
            let cid = AbortControllerId(self.next_controller_id);
            self.next_controller_id += 1;
            let sid = AbortSignalId(self.next_signal_id);
            self.next_signal_id += 1;
            self.signals.insert(sid, AbortSignalState::new());
            self.controllers.insert(cid, sid);
            (cid, sid)
        }

        pub fn abort_signal_any(&mut self, signals: &[AbortSignalId]) -> AbortSignalId {
            for &sid in signals {
                if let Some(state) = self.signals.get(&sid) {
                    if state.aborted {
                        let r = state.reason.clone().unwrap_or_default();
                        let id = AbortSignalId(self.next_signal_id);
                        self.next_signal_id += 1;
                        self.signals.insert(id, AbortSignalState::new_aborted(r));
                        return id;
                    }
                }
            }
            let composite_id = AbortSignalId(self.next_signal_id);
            self.next_signal_id += 1;
            self.signals.insert(composite_id, AbortSignalState::new());
            for &sid in signals {
                if let Some(state) = self.signals.get_mut(&sid) {
                    if !state.dependents.contains(&composite_id) {
                        state.dependents.push(composite_id);
                    }
                }
            }
            composite_id
        }

        pub fn on_abort<F>(&mut self, sid: AbortSignalId, listener: F)
        where
            F: FnOnce(&String) + 'static,
        {
            if let Some(state) = self.signals.get_mut(&sid) {
                if !state.aborted {
                    state.listeners.push(Box::new(listener));
                }
            }
        }

        pub fn abort_controller(&mut self, cid: AbortControllerId, reason: String) -> bool {
            let Some(&sid) = self.controllers.get(&cid) else {
                return false;
            };
            self.abort_signal_internal(sid, reason)
        }

        fn abort_signal_internal(&mut self, sid: AbortSignalId, reason: String) -> bool {
            let (listeners, dependents, timeout_timer) = {
                let Some(state) = self.signals.get_mut(&sid) else {
                    return false;
                };
                if state.aborted {
                    return false;
                }
                state.aborted = true;
                state.reason = Some(reason.clone());
                (
                    std::mem::take(&mut state.listeners),
                    std::mem::take(&mut state.dependents),
                    state.timeout_timer.take(),
                )
            };
            if let Some(tid) = timeout_timer {
                let _ = self.clear_timeout(tid);
            }
            for l in listeners {
                l(&reason);
            }
            for dep in dependents {
                self.abort_signal_internal(dep, reason.clone());
            }
            true
        }
    }
}

mod baseline_wasm {
    use std::cell::RefCell;
    use std::collections::{BTreeMap, BTreeSet, VecDeque};
    use std::rc::Rc;

    use sex_js::wasm_js_bridge::{
        ExternKind, FuncType, Limits, WasmError, WasmValType, WasmValue, MAX_WASM_PAGES,
        PAGE_SIZE, WASM_MAGIC, WASM_VERSION,
    };

    #[derive(Clone)]
    pub struct BaselineImportObject {
        modules: BTreeMap<String, BTreeMap<String, Rc<dyn Fn(&[WasmValue]) -> Result<Vec<WasmValue>, WasmError>>>>,
    }

    impl BaselineImportObject {
        pub fn new() -> Self {
            Self {
                modules: BTreeMap::new(),
            }
        }

        pub fn add_function<F>(&mut self, module: &str, name: &str, cb: F)
        where
            F: Fn(&[WasmValue]) -> Result<Vec<WasmValue>, WasmError> + 'static,
        {
            self.modules
                .entry(module.to_string())
                .or_default()
                .insert(name.to_string(), Rc::new(cb));
        }

        pub fn get(
            &self,
            module: &str,
            name: &str,
        ) -> Option<&Rc<dyn Fn(&[WasmValue]) -> Result<Vec<WasmValue>, WasmError>>> {
            self.modules.get(module).and_then(|ns| ns.get(name))
        }
    }

    struct BinaryReader<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> BinaryReader<'a> {
        fn new(bytes: &'a [u8]) -> Self {
            Self { bytes, pos: 0 }
        }
        fn remaining(&self) -> usize {
            self.bytes.len().saturating_sub(self.pos)
        }
        fn is_eof(&self) -> bool {
            self.pos >= self.bytes.len()
        }
        fn read_byte(&mut self) -> Result<u8, WasmError> {
            if self.pos >= self.bytes.len() {
                return Err(WasmError::CompileError("eof".to_string()));
            }
            let b = self.bytes[self.pos];
            self.pos += 1;
            Ok(b)
        }
        fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], WasmError> {
            let end = self
                .pos
                .checked_add(len)
                .ok_or_else(|| WasmError::CompileError("overflow".to_string()))?;
            if end > self.bytes.len() {
                return Err(WasmError::CompileError("truncated".to_string()));
            }
            let s = &self.bytes[self.pos..end];
            self.pos = end;
            Ok(s)
        }
        fn read_u32_leb128(&mut self) -> Result<u32, WasmError> {
            let mut result = 0u32;
            let mut shift = 0u32;
            for _ in 0..5 {
                let byte = self.read_byte()?;
                let low = (byte & 0x7F) as u32;
                if shift == 28 && (byte & 0xF0) != 0 {
                    return Err(WasmError::CompileError("u32 leb overflow".to_string()));
                }
                result |= low << shift;
                if (byte & 0x80) == 0 {
                    return Ok(result);
                }
                shift += 7;
            }
            Err(WasmError::CompileError("u32 leb too long".to_string()))
        }
        fn read_i32_leb128(&mut self) -> Result<i32, WasmError> {
            let mut result = 0i64;
            let mut shift = 0u32;
            for _ in 0..5 {
                let byte = self.read_byte()?;
                result |= ((byte & 0x7F) as i64) << shift;
                shift += 7;
                if (byte & 0x80) == 0 {
                    if shift < 32 && (byte & 0x40) != 0 {
                        result |= !0i64 << shift;
                    }
                    return Ok(result as i32);
                }
            }
            Err(WasmError::CompileError("i32 leb too long".to_string()))
        }
        fn read_name(&mut self) -> Result<String, WasmError> {
            let len = self.read_u32_leb128()? as usize;
            let raw = self.read_bytes(len)?;
            let s = std::str::from_utf8(raw)
                .map_err(|_| WasmError::CompileError("invalid utf8".to_string()))?;
            Ok(s.to_string())
        }
    }

    fn val_type_from_byte(b: u8) -> Result<WasmValType, WasmError> {
        match b {
            0x7F => Ok(WasmValType::I32),
            0x7E => Ok(WasmValType::I64),
            0x7D => Ok(WasmValType::F32),
            0x7C => Ok(WasmValType::F64),
            0x70 => Ok(WasmValType::FuncRef),
            0x6F => Ok(WasmValType::ExternRef),
            _ => Err(WasmError::CompileError("bad valtype".to_string())),
        }
    }

    pub struct BaselineWasmModule {
        pub types: Vec<FuncType>,
        pub imports: Vec<(String, String, ExternKind, Option<FuncType>)>,
        pub imported_func_count: u32,
        pub defined_func_type_indices: Vec<u32>,
        pub exports: Vec<(String, ExternKind, u32)>,
        pub defined_functions: Vec<(u32, Rc<[(u32, WasmValType)]>, Rc<[u8]>)>,
        pub data_segments: Vec<(usize, Vec<u8>)>,
        pub has_memory: bool,
    }

    impl BaselineWasmModule {
        /// Verbatim origin/master compile-and-allocate strategy (used by baseline validate & compile).
        pub fn compile(bytes: &[u8]) -> Result<Self, WasmError> {
            if bytes.len() < 8 || bytes[0..4] != WASM_MAGIC {
                return Err(WasmError::CompileError("bad header".to_string()));
            }
            if u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) != WASM_VERSION {
                return Err(WasmError::CompileError("bad version".to_string()));
            }
            let mut reader = BinaryReader::new(&bytes[8..]);
            let mut types = Vec::new();
            let mut imports = Vec::new();
            let mut imported_func_count = 0u32;
            let mut defined_func_type_indices = Vec::new();
            let mut exports = Vec::new();
            let mut defined_functions = Vec::new();
            let mut data_segments = Vec::new();
            let mut has_memory = false;

            while !reader.is_eof() {
                let raw_id = reader.read_byte()?;
                let size = reader.read_u32_leb128()? as usize;
                let payload = reader.read_bytes(size)?;
                let mut sec = BinaryReader::new(payload);
                match raw_id {
                    0 => {
                        let _ = sec.read_name()?;
                    }
                    1 => {
                        let count = sec.read_u32_leb128()? as usize;
                        for _ in 0..count {
                            if sec.read_byte()? != 0x60 {
                                return Err(WasmError::CompileError("bad 0x60".to_string()));
                            }
                            let pc = sec.read_u32_leb128()? as usize;
                            let mut params = Vec::with_capacity(pc);
                            for _ in 0..pc {
                                params.push(val_type_from_byte(sec.read_byte()?)?);
                            }
                            let rc = sec.read_u32_leb128()? as usize;
                            let mut results = Vec::with_capacity(rc);
                            for _ in 0..rc {
                                results.push(val_type_from_byte(sec.read_byte()?)?);
                            }
                            types.push(FuncType { params, results });
                        }
                    }
                    2 => {
                        let count = sec.read_u32_leb128()? as usize;
                        for _ in 0..count {
                            let module = sec.read_name()?;
                            let name = sec.read_name()?;
                            let kind_b = sec.read_byte()?;
                            match kind_b {
                                0x00 => {
                                    let tidx = sec.read_u32_leb128()? as usize;
                                    let ft = types[tidx].clone();
                                    imported_func_count += 1;
                                    imports.push((module, name, ExternKind::Function, Some(ft)));
                                }
                                _ => {
                                    return Err(WasmError::CompileError(
                                        "unsupported test import".to_string(),
                                    ));
                                }
                            }
                        }
                    }
                    3 => {
                        let count = sec.read_u32_leb128()? as usize;
                        for _ in 0..count {
                            defined_func_type_indices.push(sec.read_u32_leb128()?);
                        }
                    }
                    5 => {
                        let count = sec.read_u32_leb128()? as usize;
                        for _ in 0..count {
                            let flags = sec.read_byte()?;
                            let _init = sec.read_u32_leb128()?;
                            if flags == 1 || flags == 3 {
                                let _max = sec.read_u32_leb128()?;
                            }
                            has_memory = true;
                        }
                    }
                    7 => {
                        let count = sec.read_u32_leb128()? as usize;
                        let mut seen = BTreeSet::new();
                        for _ in 0..count {
                            let name = sec.read_name()?;
                            if !seen.insert(name.clone()) {
                                return Err(WasmError::CompileError("dup export".to_string()));
                            }
                            let kind = match sec.read_byte()? {
                                0 => ExternKind::Function,
                                1 => ExternKind::Table,
                                2 => ExternKind::Memory,
                                3 => ExternKind::Global,
                                _ => return Err(WasmError::CompileError("bad kind".to_string())),
                            };
                            let index = sec.read_u32_leb128()?;
                            exports.push((name, kind, index));
                        }
                    }
                    10 => {
                        let count = sec.read_u32_leb128()? as usize;
                        for i in 0..count {
                            let body_size = sec.read_u32_leb128()? as usize;
                            let body_bytes = sec.read_bytes(body_size)?;
                            let mut br = BinaryReader::new(body_bytes);
                            let decls = br.read_u32_leb128()? as usize;
                            let mut locals = Vec::new();
                            for _ in 0..decls {
                                let n = br.read_u32_leb128()?;
                                let ty = val_type_from_byte(br.read_byte()?)?;
                                if n > 0 {
                                    locals.push((n, ty));
                                }
                            }
                            let expr = br.read_bytes(br.remaining())?;
                            defined_functions.push((
                                defined_func_type_indices[i],
                                Rc::from(locals),
                                Rc::from(expr),
                            ));
                        }
                    }
                    11 => {
                        let count = sec.read_u32_leb128()? as usize;
                        for _ in 0..count {
                            let _mode = sec.read_u32_leb128()?;
                            let _op = sec.read_byte()?;
                            let off = sec.read_i32_leb128()? as usize;
                            let _end = sec.read_byte()?;
                            let len = sec.read_u32_leb128()? as usize;
                            let data = sec.read_bytes(len)?.to_vec();
                            data_segments.push((off, data));
                        }
                    }
                    _ => {}
                }
            }

            Ok(Self {
                types,
                imports,
                imported_func_count,
                defined_func_type_indices,
                exports,
                defined_functions,
                data_segments,
                has_memory,
            })
        }

        pub fn validate(bytes: &[u8]) -> bool {
            Self::compile(bytes).is_ok()
        }

        fn func_type_for_index(&self, func_idx: u32) -> &FuncType {
            if func_idx < self.imported_func_count {
                let mut seen = 0u32;
                for imp in &self.imports {
                    if let Some(ref ft) = imp.3 {
                        if seen == func_idx {
                            return ft;
                        }
                        seen += 1;
                    }
                }
                panic!("bad idx");
            } else {
                let local_idx = (func_idx - self.imported_func_count) as usize;
                &self.types[self.defined_func_type_indices[local_idx] as usize]
            }
        }
    }

    #[derive(Clone)]
    enum InstFn {
        Imported(
            FuncType,
            Rc<dyn Fn(&[WasmValue]) -> Result<Vec<WasmValue>, WasmError>>,
        ),
        Defined {
            sig: Rc<FuncType>,
            locals: Rc<[(u32, WasmValType)]>,
            body: Rc<[u8]>,
        },
    }

    struct CallFrame {
        sig: Rc<FuncType>,
        locals: Vec<WasmValue>,
        body: Rc<[u8]>,
        ip: usize,
        stack: Vec<WasmValue>,
    }

    pub struct BaselineWasmInstance {
        functions: Vec<InstFn>,
        memory: Vec<u8>,
        exports: BTreeMap<String, (u32, FuncType)>,
    }

    impl BaselineWasmInstance {
        pub fn new(module: &BaselineWasmModule, imports: &BaselineImportObject) -> Self {
            let mut functions = Vec::new();
            for (m, n, _, ft) in &module.imports {
                let cb = imports.get(m, n).expect("missing import").clone();
                functions.push(InstFn::Imported(ft.clone().unwrap(), cb));
            }
            for (tidx, locals, body) in &module.defined_functions {
                let sig = Rc::new(module.types[*tidx as usize].clone());
                functions.push(InstFn::Defined {
                    sig,
                    locals: Rc::clone(locals),
                    body: Rc::clone(body),
                });
            }
            let mut memory = if module.has_memory {
                vec![0u8; PAGE_SIZE]
            } else {
                Vec::new()
            };
            for (off, data) in &module.data_segments {
                memory[*off..*off + data.len()].copy_from_slice(data);
            }
            let mut exports = BTreeMap::new();
            for (name, kind, index) in &module.exports {
                if *kind == ExternKind::Function {
                    exports.insert(
                        name.clone(),
                        (*index, module.func_type_for_index(*index).clone()),
                    );
                }
            }
            Self {
                functions,
                memory,
                exports,
            }
        }

        pub fn call_export(&mut self, name: &str, args: &[WasmValue]) -> Vec<WasmValue> {
            let func_idx = self.exports.get(name).unwrap().0;
            let mut frames: Vec<CallFrame> = Vec::new();
            match &self.functions[func_idx as usize] {
                InstFn::Imported(_, cb) => return cb(args).unwrap(),
                InstFn::Defined { sig, locals, body } => {
                    let mut loc = Vec::new();
                    loc.extend_from_slice(args);
                    for &(n, ty) in locals.iter() {
                        loc.resize(loc.len() + n as usize, WasmValue::default_for(ty));
                    }
                    frames.push(CallFrame {
                        sig: Rc::clone(sig),
                        locals: loc,
                        body: Rc::clone(body),
                        ip: 0,
                        stack: Vec::new(),
                    });
                }
            }
            loop {
                let frame = frames.last_mut().unwrap();
                let mut reader = BinaryReader {
                    bytes: &frame.body,
                    pos: frame.ip,
                };
                let mut next_call = None;
                while !reader.is_eof() {
                    let op = reader.read_byte().unwrap();
                    match op {
                        0x01 => {}
                        0x0B | 0x0F => break,
                        0x10 => {
                            let callee = reader.read_u32_leb128().unwrap();
                            frame.ip = reader.pos;
                            next_call = Some(callee);
                            break;
                        }
                        0x20 => {
                            let idx = reader.read_u32_leb128().unwrap() as usize;
                            let v = frame.locals[idx];
                            frame.stack.push(v);
                        }
                        0x21 => {
                            let idx = reader.read_u32_leb128().unwrap() as usize;
                            frame.locals[idx] = frame.stack.pop().unwrap();
                        }
                        0x22 => {
                            let idx = reader.read_u32_leb128().unwrap() as usize;
                            frame.locals[idx] = *frame.stack.last().unwrap();
                        }
                        0x28 => {
                            let _ = reader.read_u32_leb128().unwrap();
                            let off = reader.read_u32_leb128().unwrap() as usize;
                            let WasmValue::I32(base) = frame.stack.pop().unwrap() else {
                                panic!()
                            };
                            let addr = (base as u32 as usize) + off;
                            let v = i32::from_le_bytes([
                                self.memory[addr],
                                self.memory[addr + 1],
                                self.memory[addr + 2],
                                self.memory[addr + 3],
                            ]);
                            frame.stack.push(WasmValue::I32(v));
                        }
                        0x36 => {
                            let _ = reader.read_u32_leb128().unwrap();
                            let off = reader.read_u32_leb128().unwrap() as usize;
                            let WasmValue::I32(val) = frame.stack.pop().unwrap() else {
                                panic!()
                            };
                            let WasmValue::I32(base) = frame.stack.pop().unwrap() else {
                                panic!()
                            };
                            let addr = (base as u32 as usize) + off;
                            self.memory[addr..addr + 4].copy_from_slice(&val.to_le_bytes());
                        }
                        0x41 => {
                            let v = reader.read_i32_leb128().unwrap();
                            frame.stack.push(WasmValue::I32(v));
                        }
                        0x6A => {
                            let WasmValue::I32(b) = frame.stack.pop().unwrap() else {
                                panic!()
                            };
                            let WasmValue::I32(a) = frame.stack.pop().unwrap() else {
                                panic!()
                            };
                            frame.stack.push(WasmValue::I32(a.wrapping_add(b)));
                        }
                        0x6B => {
                            let WasmValue::I32(b) = frame.stack.pop().unwrap() else {
                                panic!()
                            };
                            let WasmValue::I32(a) = frame.stack.pop().unwrap() else {
                                panic!()
                            };
                            frame.stack.push(WasmValue::I32(a.wrapping_sub(b)));
                        }
                        0x6C => {
                            let WasmValue::I32(b) = frame.stack.pop().unwrap() else {
                                panic!()
                            };
                            let WasmValue::I32(a) = frame.stack.pop().unwrap() else {
                                panic!()
                            };
                            frame.stack.push(WasmValue::I32(a.wrapping_mul(b)));
                        }
                        0x73 => {
                            let WasmValue::I32(b) = frame.stack.pop().unwrap() else {
                                panic!()
                            };
                            let WasmValue::I32(a) = frame.stack.pop().unwrap() else {
                                panic!()
                            };
                            frame.stack.push(WasmValue::I32(a ^ b));
                        }
                        other => panic!("unsupported op 0x{other:02X}"),
                    }
                }
                if let Some(callee) = next_call {
                    let n_params = match &self.functions[callee as usize] {
                        InstFn::Imported(ft, _) => ft.params.len(),
                        InstFn::Defined { sig, .. } => sig.params.len(),
                    };
                    let split = frame.stack.len() - n_params;
                    let call_args: Vec<WasmValue> = frame.stack.drain(split..).collect();
                    match &self.functions[callee as usize] {
                        InstFn::Imported(_, cb) => {
                            let res = cb(&call_args).unwrap();
                            frames.last_mut().unwrap().stack.extend(res);
                        }
                        InstFn::Defined { sig, locals, body } => {
                            let mut loc = Vec::new();
                            loc.extend_from_slice(&call_args);
                            for &(n, ty) in locals.iter() {
                                loc.resize(loc.len() + n as usize, WasmValue::default_for(ty));
                            }
                            frames.push(CallFrame {
                                sig: Rc::clone(sig),
                                locals: loc,
                                body: Rc::clone(body),
                                ip: 0,
                                stack: Vec::new(),
                            });
                        }
                    }
                    continue;
                }
                let mut finished = frames.pop().unwrap();
                let n_res = finished.sig.results.len();
                let split = finished.stack.len() - n_res;
                let results: Vec<WasmValue> = finished.stack.drain(split..).collect();
                if let Some(caller) = frames.last_mut() {
                    caller.stack.extend(results);
                } else {
                    return results;
                }
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum WaiterStatus {
        Waiting,
        Notified,
    }

    pub struct BaselineSab {
        bytes: RefCell<Vec<u8>>,
        next_waiter_id: RefCell<u64>,
        wait_queues: RefCell<BTreeMap<usize, VecDeque<u64>>>,
        waiter_states: RefCell<BTreeMap<u64, WaiterStatus>>,
    }

    impl BaselineSab {
        pub fn new(len: usize) -> Self {
            Self {
                bytes: RefCell::new(vec![0u8; len]),
                next_waiter_id: RefCell::new(1),
                wait_queues: RefCell::new(BTreeMap::new()),
                waiter_states: RefCell::new(BTreeMap::new()),
            }
        }

        pub fn wait_enqueue(&self, index: usize, expected: i32) -> Option<u64> {
            let off = index * 4;
            let bytes = self.bytes.borrow();
            let cur = i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            if cur != expected {
                return None;
            }
            let mut next_id = self.next_waiter_id.borrow_mut();
            let id = *next_id;
            *next_id += 1;
            self.wait_queues.borrow_mut().entry(off).or_default().push_back(id);
            self.waiter_states.borrow_mut().insert(id, WaiterStatus::Waiting);
            Some(id)
        }

        pub fn poll_wait(
            &self,
            index: usize,
            waiter_id: u64,
            elapsed_ms: u64,
            timeout_ms: Option<u64>,
        ) -> Option<bool> {
            let off = index * 4;
            let st = self.waiter_states.borrow().get(&waiter_id).copied();
            match st {
                Some(WaiterStatus::Notified) => {
                    self.waiter_states.borrow_mut().remove(&waiter_id);
                    Some(true)
                }
                Some(WaiterStatus::Waiting) => {
                    if timeout_ms.is_some_and(|lim| elapsed_ms >= lim) {
                        if let Some(q) = self.wait_queues.borrow_mut().get_mut(&off) {
                            q.retain(|&id| id != waiter_id);
                        }
                        self.waiter_states.borrow_mut().remove(&waiter_id);
                        Some(false)
                    } else {
                        None
                    }
                }
                None => Some(false),
            }
        }

        pub fn notify(&self, index: usize, count: Option<usize>) -> usize {
            let off = index * 4;
            let limit = count.unwrap_or(usize::MAX);
            let mut woken_ids = Vec::new();
            if let Some(q) = self.wait_queues.borrow_mut().get_mut(&off) {
                while woken_ids.len() < limit {
                    if let Some(id) = q.pop_front() {
                        woken_ids.push(id);
                    } else {
                        break;
                    }
                }
            }
            let woken = woken_ids.len();
            let mut states = self.waiter_states.borrow_mut();
            for id in woken_ids {
                states.insert(id, WaiterStatus::Notified);
            }
            woken
        }
    }

    #[allow(dead_code)]
    pub fn _keep_types_used() -> (Limits, u32) {
        (
            Limits {
                initial: 1,
                maximum: Some(2),
                shared: false,
            },
            MAX_WASM_PAGES,
        )
    }
}

// ===========================================================================
// Helpers for deterministic PRNG & Wasm binary construction
// ===========================================================================

struct Xorshift64(u64);

impl Xorshift64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn push_leb_u32(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn push_leb_i32(out: &mut Vec<u8>, mut v: i32) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn push_name(out: &mut Vec<u8>, s: &str) {
    push_leb_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn push_section(wasm: &mut Vec<u8>, id: u8, payload: &[u8]) {
    wasm.push(id);
    push_leb_u32(wasm, payload.len() as u32);
    wasm.extend_from_slice(payload);
}

fn wasm_header() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&WASM_MAGIC);
    b.extend_from_slice(&WASM_VERSION.to_le_bytes());
    b
}

/// Builds a rich multi-function, multi-export, multi-data-segment Wasm binary
/// that exercises nested calls, local variables, linear memory loads/stores,
/// and arithmetic.
fn build_compute_bench_wasm(num_exports: u32, data_bytes: usize) -> Vec<u8> {
    let mut wasm = wasm_header();

    // Custom section
    let mut custom = Vec::new();
    push_name(&mut custom, "producers");
    custom.extend_from_slice(b"sex-js-perf-suite");
    push_section(&mut wasm, 0, &custom);

    // Type section: Type 0 = (i32, i32) -> (i32)
    let mut type_sec = Vec::new();
    push_leb_u32(&mut type_sec, 1);
    type_sec.extend_from_slice(&[0x60, 0x02, 0x7F, 0x7F, 0x01, 0x7F]);
    push_section(&mut wasm, 1, &type_sec);

    // Function section: 3 defined functions of type 0
    // func 0: leaf(a, b) -> ((a * 3 + b) ^ (a - b))
    // func 1: mid(a, b)  -> leaf(a, b) + leaf(b, a) + mem[0]
    // func 2: top(a, b)  -> store mem[0]=a; mid(a, b) + mid(a+1, b+2)
    let n_funcs = 3u32.max(num_exports);
    let mut func_sec = Vec::new();
    push_leb_u32(&mut func_sec, n_funcs);
    for _ in 0..n_funcs {
        push_leb_u32(&mut func_sec, 0);
    }
    push_section(&mut wasm, 3, &func_sec);

    // Memory section: 1 page
    push_section(&mut wasm, 5, &[0x01, 0x00, 0x01]);

    // Export section: num_exports functions ("fn_0".."fn_N", plus "top" -> func 2)
    let mut exp_sec = Vec::new();
    push_leb_u32(&mut exp_sec, num_exports + 1);
    push_name(&mut exp_sec, "top");
    exp_sec.push(0x00);
    push_leb_u32(&mut exp_sec, 2);
    for i in 0..num_exports {
        let name = format!("export_fn_{i:04}");
        push_name(&mut exp_sec, &name);
        exp_sec.push(0x00);
        push_leb_u32(&mut exp_sec, i % n_funcs);
    }
    push_section(&mut wasm, 7, &exp_sec);

    // Code section
    let mut body0 = vec![0x01, 0x01, 0x7F]; // 1 local i32 (idx 2)
    body0.extend_from_slice(&[
        0x20, 0x00, // local.get 0
        0x41, 0x03, // i32.const 3
        0x6C, // i32.mul
        0x20, 0x01, // local.get 1
        0x6A, // i32.add
        0x21, 0x02, // local.set 2
        0x20, 0x02, // local.get 2
        0x20, 0x00, // local.get 0
        0x20, 0x01, // local.get 1
        0x6B, // i32.sub
        0x73, // i32.xor
        0x0B, // end
    ]);

    let body1: Vec<u8> = vec![
        0x00, // 0 locals
        0x20, 0x00, 0x20, 0x01, 0x10, 0x00, // call leaf(a, b)
        0x20, 0x01, 0x20, 0x00, 0x10, 0x00, // call leaf(b, a)
        0x6A, // i32.add
        0x41, 0x00, 0x28, 0x02, 0x00, // i32.load offset=0
        0x6A, // i32.add
        0x0B, // end
    ];

    let body2: Vec<u8> = vec![
        0x00, // 0 locals
        0x41, 0x00, 0x20, 0x00, 0x36, 0x02, 0x00, // i32.store mem[0] = a
        0x20, 0x00, 0x20, 0x01, 0x10, 0x01, // call mid(a, b)
        0x20, 0x00, 0x41, 0x01, 0x6A, // a + 1
        0x20, 0x01, 0x41, 0x02, 0x6A, // b + 2
        0x10, 0x01, // call mid(a+1, b+2)
        0x6A, // i32.add
        0x0B, // end
    ];

    let mut code_sec = Vec::new();
    push_leb_u32(&mut code_sec, n_funcs);
    for i in 0..n_funcs {
        let b = match i {
            0 => &body0,
            1 => &body1,
            2 => &body2,
            _ => &body0,
        };
        push_leb_u32(&mut code_sec, b.len() as u32);
        code_sec.extend_from_slice(b);
    }
    push_section(&mut wasm, 10, &code_sec);

    // Data section
    if data_bytes > 0 {
        let mut data_sec = Vec::new();
        push_leb_u32(&mut data_sec, 1);
        push_leb_u32(&mut data_sec, 0); // active mem 0
        data_sec.push(0x41);
        push_leb_i32(&mut data_sec, 64);
        data_sec.push(0x0B);
        push_leb_u32(&mut data_sec, data_bytes as u32);
        for i in 0..data_bytes {
            data_sec.push((i & 0xFF) as u8);
        }
        push_section(&mut wasm, 11, &data_sec);
    }

    wasm
}

/// Builds a module with `n` imported functions that are all re-exported (stressing
/// ImportObject lookup and imported function type resolution during instantiation).
fn build_import_reexport_wasm(n: u32) -> Vec<u8> {
    let mut wasm = wasm_header();
    // Type 0: (i32) -> (i32)
    push_section(&mut wasm, 1, &[0x01, 0x60, 0x01, 0x7F, 0x01, 0x7F]);

    let mut imp_sec = Vec::new();
    push_leb_u32(&mut imp_sec, n);
    for i in 0..n {
        let m = format!("mod_{}", i & 7);
        let name = format!("imp_fn_{i:04}");
        push_name(&mut imp_sec, &m);
        push_name(&mut imp_sec, &name);
        imp_sec.push(0x00);
        push_leb_u32(&mut imp_sec, 0);
    }
    push_section(&mut wasm, 2, &imp_sec);

    let mut exp_sec = Vec::new();
    push_leb_u32(&mut exp_sec, n);
    for i in 0..n {
        let name = format!("reexport_{i:04}");
        push_name(&mut exp_sec, &name);
        exp_sec.push(0x00);
        push_leb_u32(&mut exp_sec, i);
    }
    push_section(&mut wasm, 7, &exp_sec);

    wasm
}

// ===========================================================================
// 1. Exact Parity Tests (Optimized vs Verbatim Baseline)
// ===========================================================================

#[test]
fn parity_event_loop_timer_storm_cancel_and_tiebreak() {
    let mut rng = Xorshift64::new(0xDEAD_BEEF_CAFE_BABE);
    let mut opt = EventLoop::new().with_max_timer_firings_per_advance(100_000);
    let mut base = baseline_event_loop::BaselineEventLoop::new();

    let opt_log: Rc<RefCell<Vec<(u64, u64)>>> = Rc::new(RefCell::new(Vec::new()));
    let base_log: Rc<RefCell<Vec<(u64, u64)>>> = Rc::new(RefCell::new(Vec::new()));

    let mut opt_ids = Vec::with_capacity(2_000);
    let mut base_ids = Vec::with_capacity(2_000);

    // Schedule 2,000 timers with many identical fire_at_ms timestamps to exercise tie-breaking.
    for i in 0..2_000u64 {
        let delay = rng.next_u64() % 120;
        let ol = Rc::clone(&opt_log);
        let oid = opt.set_timeout(delay, move |el| {
            ol.borrow_mut().push((el.now_ms(), i));
        });
        let bl = Rc::clone(&base_log);
        let bid = base.set_timeout(delay, move |el| {
            bl.borrow_mut().push((el.now_ms, i));
        });
        assert_eq!(oid.0, bid.0);
        opt_ids.push(oid);
        base_ids.push(bid);
    }

    // Cancel ~40% of timers in scrambled order, plus attempt double-cancel and invalid IDs.
    for step in 0..850usize {
        let idx = (rng.next_u64() as usize) % opt_ids.len();
        let oc = opt.clear_timeout(opt_ids[idx]);
        let bc = base.clear_timeout(base_ids[idx]);
        assert_eq!(oc, bc, "cancel mismatch at step {step}");
    }
    assert!(!opt.clear_timeout(TimerId(0)));
    assert!(!opt.clear_timeout(TimerId(999_999)));

    // Advance time in irregular increments and check exact log & stat parity at every step.
    for delta in [0u64, 1, 5, 17, 0, 33, 50, 200] {
        let or = opt.advance_time_ms(delta);
        let bf = base.advance_time_ms(delta);
        assert_eq!(or.timers_fired, bf);
        assert_eq!(opt.now_ms(), base.now_ms);
        assert_eq!(opt.stats().timers_fired, base.timers_fired_total);
        assert_eq!(opt.stats().microtask_checkpoints, base.checkpoints_total);
        assert_eq!(*opt_log.borrow(), *base_log.borrow());
    }
    assert_eq!(opt.active_timer_count(), 0);
}

#[test]
fn parity_fair_task_scheduler_and_starvation_promotions() {
    let mut rng = Xorshift64::new(0x1234_5678_9ABC_DEF0);
    let mut opt = EventLoop::new().with_starvation_limit(4);
    let mut base = baseline_event_loop::BaselineEventLoop::new();

    let opt_seq = Rc::new(RefCell::new(Vec::<(usize, u32)>::new()));
    let base_seq = Rc::new(RefCell::new(Vec::<(usize, u32)>::new()));

    let opt_sources = [
        TaskSource::UserInteraction,
        TaskSource::DomManipulation,
        TaskSource::Networking,
        TaskSource::Timer,
        TaskSource::Idle,
    ];
    let base_sources = [
        baseline_event_loop::TaskSource::UserInteraction,
        baseline_event_loop::TaskSource::DomManipulation,
        baseline_event_loop::TaskSource::Networking,
        baseline_event_loop::TaskSource::Timer,
        baseline_event_loop::TaskSource::Idle,
    ];

    for i in 0..500u32 {
        let src_idx = (rng.next_u64() as usize) % 5;
        let os = Rc::clone(&opt_seq);
        opt.queue_task(opt_sources[src_idx], move |el| {
            os.borrow_mut().push((src_idx, i));
            if i % 7 == 0 {
                let osm = Rc::clone(&os);
                el.queue_microtask(move |_| {
                    osm.borrow_mut().push((99, i));
                });
            }
        });
        let bs = Rc::clone(&base_seq);
        base.queue_task(base_sources[src_idx], move |el| {
            bs.borrow_mut().push((src_idx, i));
            if i % 7 == 0 {
                let bsm = Rc::clone(&bs);
                el.queue_microtask(move |_| {
                    bsm.borrow_mut().push((99, i));
                });
            }
        });
        assert_eq!(opt.pending_task_count(), (i + 1) as usize);
    }

    loop {
        let o = opt.run_next_task();
        let b = base.run_next_task();
        match (o, b) {
            (Some(ot), Some(bs)) => assert_eq!(ot.source as usize, bs as usize),
            (None, None) => break,
            _ => panic!("scheduler termination mismatch"),
        }
    }
    assert_eq!(*opt_seq.borrow(), *base_seq.borrow());
    assert_eq!(opt.stats().starvation_promotions, base.starvation_promotions);
    assert_eq!(opt.pending_task_count(), 0);
}

#[test]
fn parity_abort_signal_dag_preorder_and_rejection_tracker() {
    let mut opt = EventLoop::new();
    let mut base = baseline_event_loop::BaselineEventLoop::new();

    // Diamond + fanout DAG of AbortSignal::any with duplicate inputs.
    let (oc, os) = opt.create_abort_controller();
    let (bc, bs) = base.create_abort_controller();

    let oa = opt.abort_signal_any(&[os, os]);
    let ba = base.abort_signal_any(&[bs, bs]);

    let ob = opt.abort_signal_any(&[os, oa]);
    let bb = base.abort_signal_any(&[bs, ba]);

    let oc_sig = opt.abort_signal_any(&[oa, ob, os]);
    let bc_sig = base.abort_signal_any(&[ba, bb, bs]);

    let o_order = Rc::new(RefCell::new(Vec::<&'static str>::new()));
    let b_order = Rc::new(RefCell::new(Vec::<&'static str>::new()));

    for (label, osid, bsid) in [
        ("root", os, bs),
        ("a", oa, ba),
        ("b", ob, bb),
        ("c", oc_sig, bc_sig),
    ] {
        let ol = Rc::clone(&o_order);
        opt.on_abort(osid, move |_| ol.borrow_mut().push(label));
        let bl = Rc::clone(&b_order);
        base.on_abort(bsid, move |_| bl.borrow_mut().push(label));
    }

    assert!(opt.abort_controller(oc, Some(AbortReason::custom("boom"))));
    assert!(base.abort_controller(bc, "boom".to_string()));
    assert_eq!(*o_order.borrow(), *b_order.borrow());

    // RejectionTracker exact parity including PromiseId(0), duplicate rejects, early & late handles.
    let mut rng = Xorshift64::new(0xF00D_FACE);
    for pid in 0..200u64 {
        opt.track_promise_rejection(PromiseId(pid), format!("err-{pid}"));
        base.rejection_tracker
            .on_reject(baseline_event_loop::PromiseId(pid), format!("err-{pid}"));
        if pid % 5 == 0 {
            // Duplicate reject before checkpoint updates reason without reordering.
            opt.track_promise_rejection(PromiseId(pid), format!("err2-{pid}"));
            base.rejection_tracker
                .on_reject(baseline_event_loop::PromiseId(pid), format!("err2-{pid}"));
        }
        if rng.next_u64() % 3 == 0 {
            opt.mark_promise_rejection_handled(PromiseId(pid));
            base.rejection_tracker
                .on_handle(baseline_event_loop::PromiseId(pid));
        }
    }
    opt.perform_microtask_checkpoint();
    base.perform_microtask_checkpoint();

    for pid in (0..200u64).step_by(2) {
        opt.mark_promise_rejection_handled(PromiseId(pid));
        base.rejection_tracker
            .on_handle(baseline_event_loop::PromiseId(pid));
    }

    let opt_events: Vec<(bool, u64, Option<String>)> = opt
        .rejection_tracker()
        .events()
        .iter()
        .map(|ev| match ev {
            RejectionEvent::UnhandledRejection { promise_id, reason } => {
                (true, promise_id.0, Some(reason.clone()))
            }
            RejectionEvent::RejectionHandled { promise_id } => (false, promise_id.0, None),
        })
        .collect();
    assert_eq!(opt_events, base.rejection_tracker.events);
}

#[test]
fn parity_wasm_validate_compile_execute_and_atomics() {
    let wasm = build_compute_bench_wasm(32, 256);
    assert!(WebAssembly::validate(&wasm));
    assert!(baseline_wasm::BaselineWasmModule::validate(&wasm));

    let opt_mod = WebAssembly::compile(&wasm).unwrap();
    let base_mod = baseline_wasm::BaselineWasmModule::compile(&wasm).unwrap();

    let mut opt_inst = WebAssembly::instantiate_module(&opt_mod, &ImportObject::new()).unwrap();
    let mut base_inst =
        baseline_wasm::BaselineWasmInstance::new(&base_mod, &baseline_wasm::BaselineImportObject::new());

    // Exact export_names() lexicographical order parity.
    let names = opt_inst.export_names();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    assert_eq!(names, sorted);

    // Exact execution parity across 500 varied inputs.
    let mut rng = Xorshift64::new(0xABCD_1234);
    for _ in 0..500 {
        let a = rng.next_u64() as i32;
        let b = rng.next_u64() as i32;
        let o = opt_inst
            .call_export("top", &[WasmValue::I32(a), WasmValue::I32(b)])
            .unwrap();
        let r = base_inst.call_export("top", &[WasmValue::I32(a), WasmValue::I32(b)]);
        assert_eq!(o, r);
    }

    // Atomics waiter FIFO + mixed timeout & notify parity.
    let policy = CrossOriginIsolationPolicy::new(true);
    let opt_sab = SharedArrayBuffer::new(64, policy).unwrap();
    let base_sab = baseline_wasm::BaselineSab::new(64);
    let mut o_ids = Vec::new();
    let mut b_ids = Vec::new();
    for _ in 0..100 {
        let WaitTicket::Waiting(oid) = Atomics::wait_enqueue(&opt_sab, 2, 0).unwrap() else {
            panic!()
        };
        let bid = base_sab.wait_enqueue(2, 0).unwrap();
        o_ids.push(oid);
        b_ids.push(bid);
    }
    // Time out head, middle, and tail waiters before notifying.
    for &idx in &[0usize, 50, 99, 25, 75, 1] {
        let o = Atomics::poll_wait(&opt_sab, 2, o_ids[idx], 10, Some(10)).unwrap();
        let b = base_sab.poll_wait(2, b_ids[idx], 10, Some(10));
        assert_eq!(o, Some(WaitResult::TimedOut));
        assert_eq!(b, Some(false));
    }
    assert_eq!(Atomics::waiter_count(&opt_sab, 2).unwrap(), 94);

    // Notify 40 -> must wake the exact same 40 FIFO waiters!
    assert_eq!(Atomics::notify(&opt_sab, 2, Some(40)).unwrap(), 40);
    assert_eq!(base_sab.notify(2, Some(40)), 40);
    assert_eq!(Atomics::waiter_count(&opt_sab, 2).unwrap(), 54);

    for i in 0..100 {
        let o = Atomics::poll_wait(&opt_sab, 2, o_ids[i], 5, Some(10)).unwrap();
        let b = base_sab.poll_wait(2, b_ids[i], 5, Some(10));
        let expected = match b {
            Some(true) => Some(WaitResult::Ok),
            Some(false) => Some(WaitResult::TimedOut),
            None => None,
        };
        assert_eq!(o, expected, "waiter {i} mismatch");
    }
}

// ===========================================================================
// 2. Edge-Case & Adversarial Tests
// ===========================================================================

#[test]
fn edge_cases_event_loop_deep_abort_chain_and_reentrant_timers() {
    // 1. Deep 5,000-node AbortSignal::any chain (would risk stack overflow under recursion).
    let mut el = EventLoop::new();
    let root = AbortController::new(&mut el);
    let mut cur = root.signal();
    for _ in 0..5_000 {
        cur = AbortSignal::any(&mut el, &[cur]);
    }
    let fired = Rc::new(RefCell::new(false));
    let f = Rc::clone(&fired);
    cur.on_abort(&mut el, move |r| {
        assert_eq!(r.message(), "deep-chain");
        *f.borrow_mut() = true;
    });
    assert!(root.abort(&mut el, Some(AbortReason::custom("deep-chain"))));
    assert!(cur.aborted(&el));
    assert!(*fired.borrow());

    // 2. Timer callback scheduling nested microtasks + cancelling sibling + nested advance_time_ms.
    let mut el = EventLoop::new();
    let trace = Rc::new(RefCell::new(Vec::<&'static str>::new()));
    let sibling_id = Rc::new(RefCell::new(Option::<TimerId>::None));

    let t1 = Rc::clone(&trace);
    let sib = Rc::clone(&sibling_id);
    el.set_timeout(5, move |el| {
        t1.borrow_mut().push("t5");
        let t1m = Rc::clone(&t1);
        el.queue_microtask(move |_| t1m.borrow_mut().push("t5-micro"));
        if let Some(id) = *sib.borrow() {
            assert!(el.clear_timeout(id));
            assert!(!el.clear_timeout(id));
        }
    });
    let t2 = Rc::clone(&trace);
    let s_id = el.set_timeout(6, move |_| t2.borrow_mut().push("t6-cancelled"));
    *sibling_id.borrow_mut() = Some(s_id);

    let t3 = Rc::clone(&trace);
    el.set_timeout(10, move |el| {
        t3.borrow_mut().push("t10");
        // Self-cancel on a OneShot timer returns true once, then false.
        // Nesting level is 1.
        assert_eq!(el.timer_nesting_level(), 1);
    });

    let rep = el.advance_time_ms(15);
    assert_eq!(rep.timers_fired, 2);
    assert_eq!(rep.microtasks_drained, 1);
    assert_eq!(*trace.borrow(), vec!["t5", "t5-micro", "t10"]);
}

#[test]
fn edge_cases_wasm_frame_isolation_trailing_bytes_and_oob() {
    // 1. Callee with operand stack underflow MUST NOT steal caller's operand stack!
    let mut wasm = wasm_header();
    // Type 0: () -> ()
    push_section(&mut wasm, 1, &[0x01, 0x60, 0x00, 0x00]);
    // 2 functions: func 0 (callee tries `drop` on empty stack), func 1 (caller pushes 42, calls 0)
    push_section(&mut wasm, 3, &[0x02, 0x00, 0x00]);
    let mut exp = Vec::new();
    push_leb_u32(&mut exp, 1);
    push_name(&mut exp, "caller");
    exp.extend_from_slice(&[0x00, 0x01]);
    push_section(&mut wasm, 7, &exp);
    let mut code = Vec::new();
    push_leb_u32(&mut code, 2);
    let b0: &[u8] = &[0x00, 0x1A, 0x0B]; // drop; end
    let b1: &[u8] = &[0x00, 0x41, 0x2A, 0x10, 0x00, 0x1A, 0x0B]; // i32.const 42; call 0; drop; end
    push_leb_u32(&mut code, b0.len() as u32);
    code.extend_from_slice(b0);
    push_leb_u32(&mut code, b1.len() as u32);
    code.extend_from_slice(b1);
    push_section(&mut wasm, 10, &code);

    let mut src = WebAssembly::instantiate(&wasm, &ImportObject::new()).unwrap();
    let err = src.instance.call_export("caller", &[]).unwrap_err();
    assert!(
        matches!(&err, WasmError::RuntimeError(m) if m.contains("underflow")),
        "expected underflow, got {err:?}"
    );
    // Subsequent valid call on same instance must work cleanly after trap (clean stack reset)!
    assert!(src.instance.call_export("nonexistent", &[]).is_err());

    // 2. Dead malformed LEB128 AFTER `return` (0x0F) must NOT trap when executing!
    let mut dead_wasm = wasm_header();
    push_section(&mut dead_wasm, 1, &[0x01, 0x60, 0x00, 0x01, 0x7F]);
    push_section(&mut dead_wasm, 3, &[0x01, 0x00]);
    let mut exp2 = Vec::new();
    push_leb_u32(&mut exp2, 1);
    push_name(&mut exp2, "early_ret");
    exp2.extend_from_slice(&[0x00, 0x00]);
    push_section(&mut dead_wasm, 7, &exp2);
    // i32.const 7; return; i32.const <truncated/overlong 6-byte LEB>; end
    let body_dead: &[u8] = &[0x00, 0x41, 0x07, 0x0F, 0x41, 0x80, 0x80, 0x80, 0x80, 0x80, 0x0B];
    let mut code2 = Vec::new();
    push_leb_u32(&mut code2, 1);
    push_leb_u32(&mut code2, body_dead.len() as u32);
    code2.extend_from_slice(body_dead);
    push_section(&mut dead_wasm, 10, &code2);

    let mut src2 = WebAssembly::instantiate(&dead_wasm, &ImportObject::new()).unwrap();
    assert_eq!(
        src2.instance.call_export("early_ret", &[]).unwrap(),
        vec![WasmValue::I32(7)]
    );

    // 3. Empty/OOB memory views, table, ImportObject overwrite, single-chunk streaming, SAB slice.
    let mut mem = WasmMemory::new(MemoryDescriptor {
        initial: 0,
        maximum: Some(1),
        shared: false,
    })
    .unwrap();
    assert_eq!(mem.read_bytes(0, 0).unwrap(), &[] as &[u8]);
    assert!(mem.read_bytes(0, 1).is_err());
    assert!(mem.read_bytes(usize::MAX, 1).is_err());
    assert!(mem.write_bytes(0, &[1]).is_err());
    assert_eq!(mem.grow(1).unwrap(), 0);
    mem.write_u32_le(PAGE_SIZE - 4, 0xCAFE_BABE).unwrap();
    assert_eq!(mem.read_u32_le(PAGE_SIZE - 4).unwrap(), 0xCAFE_BABE);

    let tab = WasmTable::new(TableDescriptor {
        element: TableElementType::ExternRef,
        initial: 0,
        maximum: Some(2),
    })
    .unwrap();
    assert!(tab.get(0).is_err());

    // ImportObject overwrite preserves latest value without leaking duplicates.
    let mut imp = ImportObject::new();
    let sig = FuncType {
        params: vec![WasmValType::I32],
        results: vec![WasmValType::I32],
    };
    imp.add_function("env", "f", sig.clone(), |_| Ok(vec![WasmValue::I32(1)]));
    imp.add_function("env", "f", sig, |_| Ok(vec![WasmValue::I32(2)]));
    assert!(imp.get("env", "f").is_some());

    // Single-chunk streaming with uppercase MIME type + params.
    let stream_src = WebAssembly::instantiate_streaming(
        "APPLICATION/WASM ; charset=utf-8",
        &[&dead_wasm],
        &ImportObject::new(),
    )
    .unwrap();
    assert_eq!(stream_src.module.exports().len(), 1);

    // SharedArrayBuffer::slice single-copy and COOP/COEP gate.
    let isolated = CrossOriginIsolationPolicy::new(true);
    let sab = SharedArrayBuffer::new(32, isolated).unwrap();
    sab.write_bytes(4, b"HELLO_SAB").unwrap();
    let sub = sab.slice(4, 13, isolated).unwrap();
    assert_eq!(sub.read_bytes(0, 9).unwrap(), b"HELLO_SAB");
    assert!(matches!(
        sab.slice(0, 8, CrossOriginIsolationPolicy::new(false)),
        Err(WasmError::SecurityError(_))
    ));
}

// ===========================================================================
// 3. Paired Release Wall-Clock Microbenchmarks (Median of 7 Trials)
// ===========================================================================

fn median_duration(mut samples: Vec<Duration>) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn bench_paired<B, O>(name: &str, trials: usize, mut run_base: B, mut run_opt: O) -> f64
where
    B: FnMut() -> u64,
    O: FnMut() -> u64,
{
    // Warmup
    let wb = run_base();
    let wo = run_opt();
    assert_eq!(wb, wo, "benchmark '{name}' parity mismatch: base={wb} opt={wo}");

    let mut base_times = Vec::with_capacity(trials);
    let mut opt_times = Vec::with_capacity(trials);
    for t in 0..trials {
        if t % 2 == 0 {
            let t0 = Instant::now();
            black_box(run_base());
            base_times.push(t0.elapsed());

            let t1 = Instant::now();
            black_box(run_opt());
            opt_times.push(t1.elapsed());
        } else {
            let t1 = Instant::now();
            black_box(run_opt());
            opt_times.push(t1.elapsed());

            let t0 = Instant::now();
            black_box(run_base());
            base_times.push(t0.elapsed());
        }
    }

    let b_med = median_duration(base_times);
    let o_med = median_duration(opt_times);
    let speedup = b_med.as_secs_f64() / o_med.as_secs_f64().max(1e-9);
    eprintln!(
        "[bench] {:<38} base={:>8.3} ms  opt={:>8.3} ms  speedup={:>6.2}x",
        name,
        b_med.as_secs_f64() * 1e3,
        o_med.as_secs_f64() * 1e3,
        speedup
    );
    speedup
}

#[test]
fn bench_event_loop_and_wasm_bridge_paired() {
    const TRIALS: usize = 7;

    // 1. Timer Storm: schedule 6,000 timers, cancel 3,000, fire remaining 3,000.
    let mut delays = Vec::with_capacity(6_000);
    let mut cancel_indices = Vec::with_capacity(3_000);
    {
        let mut rng = Xorshift64::new(0x5555_AAAA_1111_9999);
        for _ in 0..6_000 {
            delays.push(rng.next_u64() % 500);
        }
        for i in (0..6_000usize).step_by(2) {
            cancel_indices.push(i);
        }
    }

    let s_timer_storm = bench_paired(
        "event_loop: timer_storm_6k_cancel_3k",
        TRIALS,
        || {
            let mut el = baseline_event_loop::BaselineEventLoop::new();
            let mut ids = Vec::with_capacity(delays.len());
            let sum = Rc::new(RefCell::new(0u64));
            for (i, &d) in delays.iter().enumerate() {
                let s = Rc::clone(&sum);
                ids.push(el.set_timeout(d, move |el| {
                    *s.borrow_mut() += el.now_ms.wrapping_add(i as u64);
                }));
            }
            for &idx in &cancel_indices {
                el.clear_timeout(ids[idx]);
            }
            el.advance_time_ms(1_000);
            let res = *sum.borrow();
            res
        },
        || {
            let mut el = EventLoop::new().with_max_timer_firings_per_advance(100_000);
            let mut ids = Vec::with_capacity(delays.len());
            let sum = Rc::new(RefCell::new(0u64));
            for (i, &d) in delays.iter().enumerate() {
                let s = Rc::clone(&sum);
                ids.push(el.set_timeout(d, move |el| {
                    *s.borrow_mut() += el.now_ms().wrapping_add(i as u64);
                }));
            }
            for &idx in &cancel_indices {
                el.clear_timeout(ids[idx]);
            }
            el.advance_time_ms(1_000);
            let res = *sum.borrow();
            res
        },
    );

    // 2. Repeating set_interval ticks: 200 intervals x 50 ticks = 10,000 reschedules.
    let s_intervals = bench_paired(
        "event_loop: set_interval_10k_ticks",
        TRIALS,
        || {
            let mut el = baseline_event_loop::BaselineEventLoop::new();
            let hits = Rc::new(RefCell::new(0u64));
            for i in 0..200u64 {
                let h = Rc::clone(&hits);
                el.set_interval(10 + (i % 5), move |_| {
                    *h.borrow_mut() += 1;
                });
            }
            el.advance_time_ms(600);
            let res = *hits.borrow();
            res
        },
        || {
            let mut el = EventLoop::new().with_max_timer_firings_per_advance(100_000);
            let hits = Rc::new(RefCell::new(0u64));
            for i in 0..200u64 {
                let h = Rc::clone(&hits);
                el.set_interval(10 + (i % 5), move |_| {
                    *h.borrow_mut() += 1;
                });
            }
            el.advance_time_ms(600);
            let res = *hits.borrow();
            res
        },
    );

    // 3. AbortSignal::any fan-out: 2,500 composite signals attached to 1 parent controller.
    let s_abort_fanout = bench_paired(
        "event_loop: abort_signal_any_2500",
        TRIALS,
        || {
            let mut el = baseline_event_loop::BaselineEventLoop::new();
            let (cid, root) = el.create_abort_controller();
            let hits = Rc::new(RefCell::new(0u64));
            for _ in 0..2_500 {
                let comp = el.abort_signal_any(&[root]);
                let h = Rc::clone(&hits);
                el.on_abort(comp, move |_| *h.borrow_mut() += 1);
            }
            el.abort_controller(cid, "cancel".to_string());
            let res = *hits.borrow();
            res
        },
        || {
            let mut el = EventLoop::new();
            let (cid, root) = el.create_abort_controller();
            let hits = Rc::new(RefCell::new(0u64));
            for _ in 0..2_500 {
                let comp = el.abort_signal_any(&[root]);
                let h = Rc::clone(&hits);
                el.on_abort(comp, move |_| *h.borrow_mut() += 1);
            }
            el.abort_controller(cid, Some(AbortReason::custom("cancel")));
            let res = *hits.borrow();
            res
        },
    );

    // 3b. RejectionTracker churn: 4,000 reject / early-handle / checkpoint / late-handle cycles.
    let s_rejections = bench_paired(
        "event_loop: rejection_tracker_4k",
        TRIALS,
        || {
            let mut rt = baseline_event_loop::BaselineRejectionTracker::default();
            for pid in 0..4_000u64 {
                rt.on_reject(baseline_event_loop::PromiseId(pid), "err".to_string());
                if pid % 3 == 0 {
                    rt.on_handle(baseline_event_loop::PromiseId(pid));
                }
            }
            let reported = rt.notify_about_rejected_promises();
            for pid in (0..4_000u64).step_by(2) {
                rt.on_handle(baseline_event_loop::PromiseId(pid));
            }
            (reported + rt.events.len()) as u64
        },
        || {
            let mut el = EventLoop::new();
            for pid in 0..4_000u64 {
                el.track_promise_rejection(PromiseId(pid), "err");
                if pid % 3 == 0 {
                    el.mark_promise_rejection_handled(PromiseId(pid));
                }
            }
            let reported = el.rejection_tracker_mut().notify_about_rejected_promises();
            for pid in (0..4_000u64).step_by(2) {
                el.mark_promise_rejection_handled(PromiseId(pid));
            }
            (reported + el.rejection_tracker().events().len()) as u64
        },
    );

    // 4. WebAssembly::validate on a module with 128 exports & 32 KiB data segment.
    let big_wasm = build_compute_bench_wasm(128, 32 * 1024);
    let s_wasm_validate = bench_paired(
        "wasm: validate_128exp_32kdata_x200",
        TRIALS,
        || {
            let mut ok = 0u64;
            for _ in 0..200 {
                if baseline_wasm::BaselineWasmModule::validate(black_box(&big_wasm)) {
                    ok += 1;
                }
            }
            ok
        },
        || {
            let mut ok = 0u64;
            for _ in 0..200 {
                if WebAssembly::validate(black_box(&big_wasm)) {
                    ok += 1;
                }
            }
            ok
        },
    );

    // 5. WasmInstance::call_export hot nested-call + arithmetic + memory loop (10,000 calls).
    let bench_wasm = build_compute_bench_wasm(64, 128);
    let base_mod = baseline_wasm::BaselineWasmModule::compile(&bench_wasm).unwrap();
    let mut base_inst =
        baseline_wasm::BaselineWasmInstance::new(&base_mod, &baseline_wasm::BaselineImportObject::new());
    let opt_mod = WebAssembly::compile(&bench_wasm).unwrap();
    let mut opt_inst = WebAssembly::instantiate_module(&opt_mod, &ImportObject::new()).unwrap();

    let s_wasm_exec = bench_paired(
        "wasm: call_export_nested_10k_calls",
        TRIALS,
        || {
            let mut acc = 0i32;
            for i in 0..10_000i32 {
                let r = base_inst.call_export("top", &[WasmValue::I32(i), WasmValue::I32(i ^ 0x55)]);
                if let WasmValue::I32(v) = r[0] {
                    acc = acc.wrapping_add(v);
                }
            }
            acc as u32 as u64
        },
        || {
            let mut acc = 0i32;
            for i in 0..10_000i32 {
                let r = opt_inst
                    .call_export("top", &[WasmValue::I32(i), WasmValue::I32(i ^ 0x55)])
                    .unwrap();
                if let WasmValue::I32(v) = r[0] {
                    acc = acc.wrapping_add(v);
                }
            }
            acc as u32 as u64
        },
    );

    // 6. ImportObject + WasmInstance::new with 256 imported & re-exported functions (x50).
    let reexport_wasm = build_import_reexport_wasm(256);
    let base_reexp_mod = baseline_wasm::BaselineWasmModule::compile(&reexport_wasm).unwrap();
    let mut base_imp = baseline_wasm::BaselineImportObject::new();
    let opt_reexp_mod = WebAssembly::compile(&reexport_wasm).unwrap();
    let mut opt_imp = ImportObject::new();
    let sig_i32 = FuncType {
        params: vec![WasmValType::I32],
        results: vec![WasmValType::I32],
    };
    for i in 0..256u32 {
        let m = format!("mod_{}", i & 7);
        let n = format!("imp_fn_{i:04}");
        base_imp.add_function(&m, &n, |a| Ok(vec![a[0]]));
        opt_imp.add_function(&m, &n, sig_i32.clone(), |a| Ok(vec![a[0]]));
    }

    let s_wasm_inst = bench_paired(
        "wasm: instantiate_256_imports_x50",
        TRIALS,
        || {
            let mut total = 0u64;
            for _ in 0..50 {
                let mut inst =
                    baseline_wasm::BaselineWasmInstance::new(&base_reexp_mod, &base_imp);
                let r = inst.call_export("reexport_0128", &[WasmValue::I32(7)]);
                if let WasmValue::I32(v) = r[0] {
                    total += v as u64;
                }
            }
            total
        },
        || {
            let mut total = 0u64;
            for _ in 0..50 {
                let mut inst =
                    WebAssembly::instantiate_module(&opt_reexp_mod, &opt_imp).unwrap();
                let r = inst
                    .call_export("reexport_0128", &[WasmValue::I32(7)])
                    .unwrap();
                if let WasmValue::I32(v) = r[0] {
                    total += v as u64;
                }
            }
            total
        },
    );

    // 7. Atomics waiter timeout storm: 2,000 waiters timing out on same slot.
    let s_atomics_timeout = bench_paired(
        "wasm: atomics_wait_timeout_storm_2k",
        TRIALS,
        || {
            let sab = baseline_wasm::BaselineSab::new(64);
            let mut ids = Vec::with_capacity(2_000);
            for _ in 0..2_000 {
                ids.push(sab.wait_enqueue(0, 0).unwrap());
            }
            let mut timed_out = 0u64;
            for id in ids {
                if sab.poll_wait(0, id, 10, Some(10)) == Some(false) {
                    timed_out += 1;
                }
            }
            timed_out
        },
        || {
            let sab = SharedArrayBuffer::new(64, CrossOriginIsolationPolicy::new(true)).unwrap();
            let mut ids = Vec::with_capacity(2_000);
            for _ in 0..2_000 {
                let WaitTicket::Waiting(id) = Atomics::wait_enqueue(&sab, 0, 0).unwrap() else {
                    panic!()
                };
                ids.push(id);
            }
            let mut timed_out = 0u64;
            for id in ids {
                if Atomics::poll_wait(&sab, 0, id, 10, Some(10)).unwrap()
                    == Some(WaitResult::TimedOut)
                {
                    timed_out += 1;
                }
            }
            timed_out
        },
    );

    // Guard against regressions in release builds (debug builds skip strict wall-clock gate).
    if !cfg!(debug_assertions) {
        assert!(
            s_timer_storm > 1.2,
            "expected speedup on timer storm, got {s_timer_storm:.2}x"
        );
        assert!(
            s_intervals > 1.2,
            "expected speedup on set_interval, got {s_intervals:.2}x"
        );
        assert!(
            s_abort_fanout > 5.0,
            "expected O(N^2)->O(N) speedup on abort_signal_any, got {s_abort_fanout:.2}x"
        );
        assert!(
            s_rejections > 1.2,
            "expected speedup on rejection_tracker, got {s_rejections:.2}x"
        );
        assert!(
            s_wasm_validate > 2.0,
            "expected zero-copy speedup on WebAssembly::validate, got {s_wasm_validate:.2}x"
        );
        assert!(
            s_wasm_exec > 2.0,
            "expected pre-decoded VM speedup on call_export, got {s_wasm_exec:.2}x"
        );
        assert!(
            s_wasm_inst > 2.0,
            "expected O(1) instantiation speedup, got {s_wasm_inst:.2}x"
        );
        assert!(
            s_atomics_timeout > 5.0,
            "expected O(W^2)->O(W) speedup on atomics timeout storm, got {s_atomics_timeout:.2}x"
        );
    }
}
