// SPDX-License-Identifier: GPL-3.0-only
//! Generation-safe Vulkan bind cache and deterministic dirty-bind coalescer for
//! `crossdress-vk`.
//!
//! Eliminates redundant identical Vulkan bind calls (`vkBindBufferMemory`,
//! `vkBindImageMemory`, `vkCmdBindPipeline`, `vkCmdBindIndexBuffer`,
//! `vkCmdBindVertexBuffers`, `vkCmdBindDescriptorSets`) so cache hits skip the
//! driver / GPU-service PDX round-trip completely while preserving exact Vulkan
//! semantics.
//!
//! Safety invariants:
//! - Bounded fixed-cap tables (`MAX_CMD_BUFFERS`, `MAX_MEM_BINDINGS`, `MAX_DIRTY_BATCH`);
//!   eviction only causes conservative cache misses, never false hits.
//! - Monotonic `epoch`, `cmd_generation`, `mem_generation`, and `descriptor_generation`
//!   invalidate cached bindings on destroy/free/reset/update/device/instance lifecycle
//!   events so stale handles can never hit across lifecycles or instances.
//! - `VkResult`-returning memory binds are committed only after the host driver returns
//!   `VK_SUCCESS` (`0`).

pub const MAX_CMD_BUFFERS: usize = 128;
pub const MAX_MEM_BINDINGS: usize = 1024;
pub const MAX_PIPELINE_BIND_POINTS: usize = 3;
pub const MAX_VERTEX_BINDINGS: usize = 16;
pub const MAX_DESCRIPTOR_SETS: usize = 8;
pub const MAX_DYNAMIC_OFFSETS: usize = 16;
pub const MAX_DIRTY_BATCH: usize = 256;

const VK_PIPELINE_BIND_POINT_GRAPHICS: u32 = 0;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR: u32 = 1000165000;

/// Kind of Vulkan resource bound to `VkDeviceMemory`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceKind {
    Buffer,
    Image,
}

/// Supported Vulkan pipeline bind points tracked per command buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum BindPoint {
    Graphics = 0,
    Compute = 1,
    RayTracing = 2,
}

impl BindPoint {
    pub fn from_vk(raw: u32) -> Option<Self> {
        match raw {
            VK_PIPELINE_BIND_POINT_GRAPHICS => Some(Self::Graphics),
            VK_PIPELINE_BIND_POINT_COMPUTE => Some(Self::Compute),
            VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR => Some(Self::RayTracing),
            _ => None,
        }
    }

    #[inline]
    fn idx(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryBindKey {
    pub device: u64,
    pub kind: ResourceKind,
    pub resource: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MemoryBindEntry {
    key: MemoryBindKey,
    memory: u64,
    offset: u64,
    mem_gen: u64,
    epoch: u64,
    last_used: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexSlot {
    pub buffer: u64,
    pub offset: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexBind {
    pub buffer: u64,
    pub offset: u64,
    pub index_type: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DescriptorDynBind {
    layout: u64,
    first_set: u32,
    set_count: u8,
    sets: [u64; MAX_DESCRIPTOR_SETS],
    dyn_count: u8,
    dyn_offsets: [u32; MAX_DYNAMIC_OFFSETS],
    desc_gen: u64,
}

#[derive(Clone)]
struct CmdBindState {
    cmd: u64,
    epoch: u64,
    cmd_gen: u64,
    last_used: u64,
    pipelines: [Option<u64>; MAX_PIPELINE_BIND_POINTS],
    index: Option<IndexBind>,
    vertex: [Option<VertexSlot>; MAX_VERTEX_BINDINGS],
    desc_layout: [u64; MAX_PIPELINE_BIND_POINTS],
    desc_static: [[Option<(u64, u64)>; MAX_DESCRIPTOR_SETS]; MAX_PIPELINE_BIND_POINTS],
    desc_dyn: [Option<DescriptorDynBind>; MAX_PIPELINE_BIND_POINTS],
}

impl CmdBindState {
    fn fresh(cmd: u64, epoch: u64, cmd_gen: u64, tick: u64) -> Self {
        Self {
            cmd,
            epoch,
            cmd_gen,
            last_used: tick,
            pipelines: [None; MAX_PIPELINE_BIND_POINTS],
            index: None,
            vertex: [None; MAX_VERTEX_BINDINGS],
            desc_layout: [0; MAX_PIPELINE_BIND_POINTS],
            desc_static: [[None; MAX_DESCRIPTOR_SETS]; MAX_PIPELINE_BIND_POINTS],
            desc_dyn: [None; MAX_PIPELINE_BIND_POINTS],
        }
    }

    fn clear_descriptors(&mut self, bp: usize) {
        self.desc_layout[bp] = 0;
        self.desc_static[bp] = [None; MAX_DESCRIPTOR_SETS];
        self.desc_dyn[bp] = None;
    }
}

/// Coalesceable bind operation staged in a deterministic dirty batch before a draw,
/// barrier, or command-buffer boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirtyKey {
    Pipeline { cmd: u64, bind_point: BindPoint },
    IndexBuffer { cmd: u64 },
    Memory { device: u64, kind: ResourceKind, resource: u64 },
}

/// Payload of a staged dirty bind operation ready for deterministic flush.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyBindOp {
    pub key: DirtyKey,
    pub cmd_index: u64,
    pub slots_va: u64,
    pub commit: PendingCommit,
}

/// Deferred cache update committed only after the host driver succeeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PendingCommit {
    Memory {
        key: MemoryBindKey,
        memory: u64,
        offset: u64,
    },
    Pipeline {
        cmd: u64,
        bind_point: BindPoint,
        pipeline: u64,
    },
    IndexBuffer {
        cmd: u64,
        bind: IndexBind,
    },
    VertexBuffers {
        cmd: u64,
        first: usize,
        count: usize,
        slots: [VertexSlot; MAX_VERTEX_BINDINGS],
    },
    DescriptorStatic {
        cmd: u64,
        bind_point: BindPoint,
        layout: u64,
        first_set: usize,
        count: usize,
        sets: [u64; MAX_DESCRIPTOR_SETS],
    },
    DescriptorDyn {
        cmd: u64,
        bind_point: BindPoint,
        layout: u64,
        first_set: u32,
        set_count: u8,
        sets: [u64; MAX_DESCRIPTOR_SETS],
        dyn_count: u8,
        dyn_offsets: [u32; MAX_DYNAMIC_OFFSETS],
    },
}

/// Action the caller should take for an inspected Vulkan call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// Identical generation-valid binding is already active: skip the driver/PDX call
    /// and return `0` (`VK_SUCCESS` / `void`).
    HitReturnZero,
    /// Forward to the driver, then call [`BindCache::commit`] with the driver's return value.
    Dispatch(Option<PendingCommit>),
}

/// Telemetry counters for `[crossdress.vk.bindcache]` diagnostics and tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BindCacheStats {
    pub lookups: u64,
    pub hits: u64,
    pub misses: u64,
    pub elided_batched: u64,
    pub invalidations: u64,
    pub evictions: u64,
    pub dirty_flushes: u64,
    pub dirty_coalesced: u64,
}

/// Generation-safe bounded Vulkan bind cache with deterministic dirty-batch coalescing.
pub struct BindCache {
    enabled: bool,
    epoch: u64,
    cmd_generation: u64,
    mem_generation: u64,
    descriptor_generation: u64,
    tick: u64,
    cmds: Vec<CmdBindState>,
    mem_binds: Vec<MemoryBindEntry>,
    dirty: Vec<DirtyBindOp>,
    stats: BindCacheStats,
}

impl BindCache {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            epoch: 1,
            cmd_generation: 1,
            mem_generation: 1,
            descriptor_generation: 1,
            tick: 0,
            cmds: Vec::new(),
            mem_binds: Vec::new(),
            dirty: Vec::new(),
            stats: BindCacheStats::default(),
        }
    }

    /// Parses `CROSSDRESS_BIND_CACHE` (`0`/`false`/`off`/`no` disables; default enabled).
    pub fn from_env() -> Self {
        let val = std::env::var("CROSSDRESS_BIND_CACHE").ok();
        Self::from_env_val(val.as_deref())
    }

    pub fn from_env_val(val: Option<&str>) -> Self {
        let enabled = match val.map(str::trim) {
            Some(v) if v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("no") => false,
            _ => true,
        };
        Self::new(enabled)
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub fn stats(&self) -> BindCacheStats {
        self.stats
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub fn pending_dirty_len(&self) -> usize {
        self.dirty.len()
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn bump_gen(gen: &mut u64, full_reset: &mut bool) {
        if *gen == u64::MAX {
            *full_reset = true;
            *gen = 1;
        } else {
            *gen += 1;
        }
    }

    /// Drops all cached bindings and bumps the global epoch (e.g. instance destroy/create).
    pub fn invalidate_all(&mut self) {
        self.cmds.clear();
        self.mem_binds.clear();
        self.dirty.clear();
        self.epoch = self.epoch.checked_add(1).unwrap_or(1);
        self.cmd_generation = self.cmd_generation.checked_add(1).unwrap_or(1);
        self.mem_generation = self.mem_generation.checked_add(1).unwrap_or(1);
        self.descriptor_generation = self.descriptor_generation.checked_add(1).unwrap_or(1);
        self.stats.invalidations = self.stats.invalidations.saturating_add(1);
    }

    fn bump_cmd_generation(&mut self) {
        let mut reset = false;
        Self::bump_gen(&mut self.cmd_generation, &mut reset);
        self.cmds.clear();
        self.dirty.retain(|op| matches!(op.key, DirtyKey::Memory { .. }));
        if reset {
            self.invalidate_all();
        } else {
            self.stats.invalidations = self.stats.invalidations.saturating_add(1);
        }
    }

    fn bump_mem_generation(&mut self) {
        let mut reset = false;
        Self::bump_gen(&mut self.mem_generation, &mut reset);
        self.mem_binds.clear();
        self.dirty.retain(|op| !matches!(op.key, DirtyKey::Memory { .. }));
        if reset {
            self.invalidate_all();
        } else {
            self.stats.invalidations = self.stats.invalidations.saturating_add(1);
        }
    }

    fn bump_descriptor_generation(&mut self) {
        let mut reset = false;
        Self::bump_gen(&mut self.descriptor_generation, &mut reset);
        if reset {
            self.invalidate_all();
        } else {
            self.stats.invalidations = self.stats.invalidations.saturating_add(1);
        }
    }

    fn find_cmd(&mut self, cmd: u64) -> Option<usize> {
        let epoch = self.epoch;
        let cmd_gen = self.cmd_generation;
        if let Some(pos) = self.cmds.iter().position(|c| c.cmd == cmd) {
            if self.cmds[pos].epoch == epoch && self.cmds[pos].cmd_gen == cmd_gen {
                let tick = self.next_tick();
                self.cmds[pos].last_used = tick;
                return Some(pos);
            }
            self.cmds.swap_remove(pos);
        }
        None
    }

    fn get_or_insert_cmd(&mut self, cmd: u64) -> usize {
        if let Some(pos) = self.find_cmd(cmd) {
            return pos;
        }
        let tick = self.next_tick();
        if self.cmds.len() >= MAX_CMD_BUFFERS {
            let victim = self
                .cmds
                .iter()
                .enumerate()
                .min_by_key(|(_, c)| c.last_used)
                .map(|(i, _)| i)
                .unwrap_or(0);
            self.cmds[victim] = CmdBindState::fresh(cmd, self.epoch, self.cmd_generation, tick);
            self.stats.evictions = self.stats.evictions.saturating_add(1);
            return victim;
        }
        self.cmds.push(CmdBindState::fresh(cmd, self.epoch, self.cmd_generation, tick));
        self.cmds.len() - 1
    }

    fn invalidate_cmd(&mut self, cmd: u64) {
        if let Some(pos) = self.cmds.iter().position(|c| c.cmd == cmd) {
            self.cmds.swap_remove(pos);
        }
        self.dirty.retain(|op| match op.key {
            DirtyKey::Pipeline { cmd: c, .. } | DirtyKey::IndexBuffer { cmd: c } => c != cmd,
            DirtyKey::Memory { .. } => true,
        });
        self.stats.invalidations = self.stats.invalidations.saturating_add(1);
    }

    fn invalidate_buffer(&mut self, device: u64, buffer: u64) {
        if buffer == 0 {
            return;
        }
        self.mem_binds.retain(|e| {
            !(e.key.kind == ResourceKind::Buffer
                && e.key.resource == buffer
                && (device == 0 || e.key.device == device))
        });
        for c in &mut self.cmds {
            if c.index.is_some_and(|ib| ib.buffer == buffer) {
                c.index = None;
            }
            for slot in &mut c.vertex {
                if slot.is_some_and(|vb| vb.buffer == buffer) {
                    *slot = None;
                }
            }
        }
        self.dirty.retain(|op| match op.commit {
            PendingCommit::Memory { key, .. } => {
                !(key.kind == ResourceKind::Buffer && key.resource == buffer)
            }
            PendingCommit::IndexBuffer { bind, .. } => bind.buffer != buffer,
            _ => true,
        });
        self.stats.invalidations = self.stats.invalidations.saturating_add(1);
    }

    fn invalidate_image(&mut self, device: u64, image: u64) {
        if image == 0 {
            return;
        }
        self.mem_binds.retain(|e| {
            !(e.key.kind == ResourceKind::Image
                && e.key.resource == image
                && (device == 0 || e.key.device == device))
        });
        self.dirty.retain(|op| match op.commit {
            PendingCommit::Memory { key, .. } => {
                !(key.kind == ResourceKind::Image && key.resource == image)
            }
            _ => true,
        });
        self.stats.invalidations = self.stats.invalidations.saturating_add(1);
    }

    fn invalidate_memory(&mut self, device: u64, memory: u64) {
        if memory == 0 {
            return;
        }
        self.mem_binds
            .retain(|e| !(e.memory == memory && (device == 0 || e.key.device == device)));
        self.dirty.retain(|op| match op.commit {
            PendingCommit::Memory { memory: m, .. } => m != memory,
            _ => true,
        });
        self.stats.invalidations = self.stats.invalidations.saturating_add(1);
    }

    fn invalidate_pipeline(&mut self, pipeline: u64) {
        if pipeline == 0 {
            return;
        }
        for c in &mut self.cmds {
            for p in &mut c.pipelines {
                if *p == Some(pipeline) {
                    *p = None;
                }
            }
        }
        self.dirty.retain(|op| match op.commit {
            PendingCommit::Pipeline { pipeline: p, .. } => p != pipeline,
            _ => true,
        });
        self.stats.invalidations = self.stats.invalidations.saturating_add(1);
    }

    fn invalidate_pipeline_layout(&mut self, layout: u64) {
        if layout == 0 {
            return;
        }
        for c in &mut self.cmds {
            for bp in 0..MAX_PIPELINE_BIND_POINTS {
                if c.desc_layout[bp] == layout
                    || c.desc_dyn[bp].is_some_and(|d| d.layout == layout)
                {
                    c.clear_descriptors(bp);
                }
            }
        }
        self.stats.invalidations = self.stats.invalidations.saturating_add(1);
    }

    fn invalidate_device(&mut self, device: u64) {
        self.mem_binds.retain(|e| e.key.device != device);
        self.dirty
            .retain(|op| !matches!(op.key, DirtyKey::Memory { device: d, .. } if d == device));
        self.bump_cmd_generation();
        self.bump_descriptor_generation();
    }

    fn invalidate_push_constants_incompatible(&mut self, cmd: u64, layout: u64) {
        if cmd == 0 {
            return;
        }
        if let Some(pos) = self.find_cmd(cmd) {
            let mut cleared = false;
            for bp in 0..MAX_PIPELINE_BIND_POINTS {
                let static_incompat =
                    self.cmds[pos].desc_layout[bp] != 0 && self.cmds[pos].desc_layout[bp] != layout;
                let dyn_incompat = self.cmds[pos].desc_dyn[bp]
                    .is_some_and(|d| d.layout != layout);
                if static_incompat || dyn_incompat {
                    self.cmds[pos].clear_descriptors(bp);
                    cleared = true;
                }
            }
            if cleared {
                self.stats.invalidations = self.stats.invalidations.saturating_add(1);
            }
        }
    }

    fn lookup_memory(&mut self, key: MemoryBindKey, memory: u64, offset: u64) -> bool {
        let epoch = self.epoch;
        let mem_gen = self.mem_generation;
        if let Some(pos) = self.mem_binds.iter().position(|e| e.key == key) {
            let e = self.mem_binds[pos];
            if e.epoch == epoch && e.mem_gen == mem_gen {
                let tick = self.next_tick();
                self.mem_binds[pos].last_used = tick;
                return e.memory == memory && e.offset == offset;
            }
            self.mem_binds.swap_remove(pos);
        }
        false
    }

    fn store_memory(&mut self, key: MemoryBindKey, memory: u64, offset: u64) {
        let tick = self.next_tick();
        let entry = MemoryBindEntry {
            key,
            memory,
            offset,
            mem_gen: self.mem_generation,
            epoch: self.epoch,
            last_used: tick,
        };
        if let Some(pos) = self.mem_binds.iter().position(|e| e.key == key) {
            self.mem_binds[pos] = entry;
            return;
        }
        if self.mem_binds.len() >= MAX_MEM_BINDINGS {
            let victim = self
                .mem_binds
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
                .unwrap_or(0);
            self.mem_binds[victim] = entry;
            self.stats.evictions = self.stats.evictions.saturating_add(1);
            return;
        }
        self.mem_binds.push(entry);
    }

    fn read_slots<F>(slots_va: u64, count: usize, read_guest: &mut F) -> Option<[u64; 8]>
    where
        F: FnMut(u64, &mut [u8]) -> bool,
    {
        if slots_va == 0 || count > 8 {
            return None;
        }
        let mut raw = [0u8; 64];
        if !read_guest(slots_va, &mut raw[..count * 8]) {
            return None;
        }
        let mut out = [0u64; 8];
        for i in 0..count {
            out[i] = u64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap());
        }
        Some(out)
    }

    /// Inspects a single Vulkan call (direct or batch entry).
    ///
    /// Returns [`Decision::HitReturnZero`] if the exact binding is already active at the
    /// current generation, or [`Decision::Dispatch`] with an optional [`PendingCommit`]
    /// to record once the host driver returns `VK_SUCCESS`.
    pub fn inspect_call<F>(
        &mut self,
        raw_name: &str,
        slots_va: u64,
        is_batched: bool,
        read_guest: &mut F,
    ) -> Decision
    where
        F: FnMut(u64, &mut [u8]) -> bool,
    {
        if !self.enabled {
            return Decision::Dispatch(None);
        }
        let name = raw_name.trim_end_matches('\0');
        match name {
            "vkBindBufferMemory" => self.inspect_mem_bind(ResourceKind::Buffer, slots_va, read_guest),
            "vkBindImageMemory" => self.inspect_mem_bind(ResourceKind::Image, slots_va, read_guest),
            "vkBindBufferMemory2"
            | "vkBindBufferMemory2KHR"
            | "vkBindImageMemory2"
            | "vkBindImageMemory2KHR" => {
                self.bump_mem_generation();
                Decision::Dispatch(None)
            }
            "vkCmdBindPipeline" => self.inspect_pipeline(slots_va, is_batched, read_guest),
            "vkCmdBindIndexBuffer" => self.inspect_index_buffer(slots_va, is_batched, read_guest),
            "vkCmdBindVertexBuffers" => self.inspect_vertex_buffers(slots_va, is_batched, read_guest),
            "vkCmdBindDescriptorSets" => self.inspect_descriptor_sets(slots_va, is_batched, read_guest),
            "vkCmdPushConstants" => {
                if let Some(s) = Self::read_slots(slots_va, 2, read_guest) {
                    self.invalidate_push_constants_incompatible(s[0], s[1]);
                } else {
                    self.bump_descriptor_generation();
                }
                Decision::Dispatch(None)
            }
            // Extended / push bind & DGC commands disturb bound state: conservatively invalidate cmd.
            "vkCmdBindDescriptorSets2"
            | "vkCmdBindDescriptorSets2KHR"
            | "vkCmdBindVertexBuffers2"
            | "vkCmdBindVertexBuffers2EXT"
            | "vkCmdBindIndexBuffer2"
            | "vkCmdBindIndexBuffer2KHR"
            | "vkCmdPushConstants2"
            | "vkCmdPushConstants2KHR"
            | "vkCmdPushDescriptorSet"
            | "vkCmdPushDescriptorSetKHR"
            | "vkCmdPushDescriptorSet2"
            | "vkCmdPushDescriptorSet2KHR"
            | "vkCmdPushDescriptorSetWithTemplate"
            | "vkCmdPushDescriptorSetWithTemplateKHR"
            | "vkCmdPushDescriptorSetWithTemplate2"
            | "vkCmdPushDescriptorSetWithTemplate2KHR"
            | "vkCmdBindDescriptorBufferEmbeddedSamplersEXT"
            | "vkCmdBindDescriptorBufferEmbeddedSamplers2EXT"
            | "vkCmdBindPipelineShaderGroupNV"
            | "vkCmdExecuteGeneratedCommandsNV"
            | "vkCmdExecuteGeneratedCommandsEXT"
            | "vkCmdBindShadersEXT"
            | "vkCmdBindDescriptorBuffersEXT"
            | "vkCmdExecuteCommands"
            | "vkBeginCommandBuffer"
            | "vkEndCommandBuffer"
            | "vkResetCommandBuffer" => {
                if let Some(s) = Self::read_slots(slots_va, 1, read_guest) {
                    self.invalidate_cmd(s[0]);
                } else {
                    self.bump_cmd_generation();
                }
                Decision::Dispatch(None)
            }
            "vkFreeCommandBuffers" => {
                if let Some(s) = Self::read_slots(slots_va, 4, read_guest) {
                    let count = s[2] as u32 as usize;
                    if count == 0 || count > MAX_CMD_BUFFERS || s[3] == 0 {
                        self.bump_cmd_generation();
                    } else {
                        let mut buf = [0u8; 8];
                        let mut ok = true;
                        for i in 0..count {
                            let Some(addr) = s[3].checked_add((i as u64) * 8) else {
                                ok = false;
                                break;
                            };
                            if !read_guest(addr, &mut buf) {
                                ok = false;
                                break;
                            }
                            self.invalidate_cmd(u64::from_le_bytes(buf));
                        }
                        if !ok {
                            self.bump_cmd_generation();
                        }
                    }
                } else {
                    self.bump_cmd_generation();
                }
                Decision::Dispatch(None)
            }
            "vkResetCommandPool" | "vkDestroyCommandPool" => {
                self.bump_cmd_generation();
                Decision::Dispatch(None)
            }
            "vkDestroyBuffer" => {
                if let Some(s) = Self::read_slots(slots_va, 2, read_guest) {
                    self.invalidate_buffer(s[0], s[1]);
                } else {
                    self.bump_mem_generation();
                    self.bump_cmd_generation();
                }
                Decision::Dispatch(None)
            }
            "vkDestroyImage" => {
                if let Some(s) = Self::read_slots(slots_va, 2, read_guest) {
                    self.invalidate_image(s[0], s[1]);
                } else {
                    self.bump_mem_generation();
                }
                Decision::Dispatch(None)
            }
            "vkFreeMemory" => {
                if let Some(s) = Self::read_slots(slots_va, 2, read_guest) {
                    self.invalidate_memory(s[0], s[1]);
                } else {
                    self.bump_mem_generation();
                }
                Decision::Dispatch(None)
            }
            "vkDestroyPipeline" => {
                if let Some(s) = Self::read_slots(slots_va, 2, read_guest) {
                    self.invalidate_pipeline(s[1]);
                } else {
                    self.bump_cmd_generation();
                }
                Decision::Dispatch(None)
            }
            "vkDestroyPipelineLayout" => {
                if let Some(s) = Self::read_slots(slots_va, 2, read_guest) {
                    self.invalidate_pipeline_layout(s[1]);
                } else {
                    self.bump_descriptor_generation();
                }
                Decision::Dispatch(None)
            }
            "vkDestroyDescriptorPool"
            | "vkResetDescriptorPool"
            | "vkFreeDescriptorSets"
            | "vkUpdateDescriptorSets"
            | "vkUpdateDescriptorSetWithTemplate"
            | "vkUpdateDescriptorSetWithTemplateKHR" => {
                self.bump_descriptor_generation();
                Decision::Dispatch(None)
            }
            "vkDestroySwapchainKHR" => {
                self.bump_mem_generation();
                Decision::Dispatch(None)
            }
            "vkDestroyDevice" => {
                if let Some(s) = Self::read_slots(slots_va, 1, read_guest) {
                    self.invalidate_device(s[0]);
                } else {
                    self.invalidate_all();
                }
                Decision::Dispatch(None)
            }
            "vkDestroyInstance" | "vkCreateInstance" => {
                self.invalidate_all();
                Decision::Dispatch(None)
            }
            _ => Decision::Dispatch(None),
        }
    }

    fn inspect_mem_bind<F>(
        &mut self,
        kind: ResourceKind,
        slots_va: u64,
        read_guest: &mut F,
    ) -> Decision
    where
        F: FnMut(u64, &mut [u8]) -> bool,
    {
        let Some(s) = Self::read_slots(slots_va, 4, read_guest) else {
            return Decision::Dispatch(None);
        };
        let (device, resource, memory, offset) = (s[0], s[1], s[2], s[3]);
        if device == 0 || resource == 0 || memory == 0 {
            return Decision::Dispatch(None);
        }
        let key = MemoryBindKey { device, kind, resource };
        let dirty_key = DirtyKey::Memory { device, kind, resource };
        self.stats.lookups = self.stats.lookups.saturating_add(1);
        let committed_matches = self.lookup_memory(key, memory, offset);
        if let Some(pos) = self.dirty.iter().position(|d| d.key == dirty_key) {
            if matches!(
                self.dirty[pos].commit,
                PendingCommit::Memory { memory: m, offset: o, .. } if m == memory && o == offset
            ) {
                self.stats.hits = self.stats.hits.saturating_add(1);
                self.stats.dirty_coalesced = self.stats.dirty_coalesced.saturating_add(1);
                return Decision::HitReturnZero;
            }
            if committed_matches {
                self.dirty.remove(pos);
                self.stats.hits = self.stats.hits.saturating_add(1);
                self.stats.dirty_coalesced = self.stats.dirty_coalesced.saturating_add(1);
                return Decision::HitReturnZero;
            }
            self.stats.misses = self.stats.misses.saturating_add(1);
            return Decision::Dispatch(Some(PendingCommit::Memory { key, memory, offset }));
        }
        if committed_matches {
            self.stats.hits = self.stats.hits.saturating_add(1);
            return Decision::HitReturnZero;
        }
        self.stats.misses = self.stats.misses.saturating_add(1);
        Decision::Dispatch(Some(PendingCommit::Memory { key, memory, offset }))
    }

    fn inspect_pipeline<F>(
        &mut self,
        slots_va: u64,
        is_batched: bool,
        read_guest: &mut F,
    ) -> Decision
    where
        F: FnMut(u64, &mut [u8]) -> bool,
    {
        let Some(s) = Self::read_slots(slots_va, 3, read_guest) else {
            return Decision::Dispatch(None);
        };
        let (cmd, bp_raw, pipeline) = (s[0], s[1] as u32, s[2]);
        let Some(bind_point) = BindPoint::from_vk(bp_raw) else {
            if cmd != 0 {
                self.invalidate_cmd(cmd);
            }
            return Decision::Dispatch(None);
        };
        if cmd == 0 {
            return Decision::Dispatch(None);
        }
        let dirty_key = DirtyKey::Pipeline { cmd, bind_point };
        if pipeline == 0 {
            let mut cleared = false;
            if let Some(pos) = self.find_cmd(cmd) {
                if self.cmds[pos].pipelines[bind_point.idx()].take().is_some() {
                    cleared = true;
                }
            }
            if let Some(dpos) = self.dirty.iter().position(|d| d.key == dirty_key) {
                self.dirty.remove(dpos);
                cleared = true;
            }
            if cleared {
                self.stats.invalidations = self.stats.invalidations.saturating_add(1);
            }
            return Decision::Dispatch(None);
        }
        self.stats.lookups = self.stats.lookups.saturating_add(1);
        let committed_matches = self
            .find_cmd(cmd)
            .is_some_and(|pos| self.cmds[pos].pipelines[bind_point.idx()] == Some(pipeline));
        if let Some(dpos) = self.dirty.iter().position(|d| d.key == dirty_key) {
            if matches!(
                self.dirty[dpos].commit,
                PendingCommit::Pipeline { pipeline: p, .. } if p == pipeline
            ) {
                self.stats.hits = self.stats.hits.saturating_add(1);
                self.stats.dirty_coalesced = self.stats.dirty_coalesced.saturating_add(1);
                if is_batched {
                    self.stats.elided_batched = self.stats.elided_batched.saturating_add(1);
                }
                return Decision::HitReturnZero;
            }
            if committed_matches {
                self.dirty.remove(dpos);
                self.stats.hits = self.stats.hits.saturating_add(1);
                self.stats.dirty_coalesced = self.stats.dirty_coalesced.saturating_add(1);
                if is_batched {
                    self.stats.elided_batched = self.stats.elided_batched.saturating_add(1);
                }
                return Decision::HitReturnZero;
            }
            self.stats.misses = self.stats.misses.saturating_add(1);
            return Decision::Dispatch(Some(PendingCommit::Pipeline {
                cmd,
                bind_point,
                pipeline,
            }));
        }
        if committed_matches {
            self.stats.hits = self.stats.hits.saturating_add(1);
            if is_batched {
                self.stats.elided_batched = self.stats.elided_batched.saturating_add(1);
            }
            return Decision::HitReturnZero;
        }
        self.stats.misses = self.stats.misses.saturating_add(1);
        Decision::Dispatch(Some(PendingCommit::Pipeline {
            cmd,
            bind_point,
            pipeline,
        }))
    }

    fn inspect_index_buffer<F>(
        &mut self,
        slots_va: u64,
        is_batched: bool,
        read_guest: &mut F,
    ) -> Decision
    where
        F: FnMut(u64, &mut [u8]) -> bool,
    {
        let Some(s) = Self::read_slots(slots_va, 4, read_guest) else {
            return Decision::Dispatch(None);
        };
        let (cmd, buffer, offset, index_type) = (s[0], s[1], s[2], s[3] as u32);
        if cmd == 0 {
            return Decision::Dispatch(None);
        }
        let dirty_key = DirtyKey::IndexBuffer { cmd };
        if buffer == 0 {
            let mut cleared = false;
            if let Some(pos) = self.find_cmd(cmd) {
                if self.cmds[pos].index.take().is_some() {
                    cleared = true;
                }
            }
            if let Some(dpos) = self.dirty.iter().position(|d| d.key == dirty_key) {
                self.dirty.remove(dpos);
                cleared = true;
            }
            if cleared {
                self.stats.invalidations = self.stats.invalidations.saturating_add(1);
            }
            return Decision::Dispatch(None);
        }
        let bind = IndexBind { buffer, offset, index_type };
        self.stats.lookups = self.stats.lookups.saturating_add(1);
        let committed_matches = self
            .find_cmd(cmd)
            .is_some_and(|pos| self.cmds[pos].index == Some(bind));
        if let Some(dpos) = self.dirty.iter().position(|d| d.key == dirty_key) {
            if matches!(
                self.dirty[dpos].commit,
                PendingCommit::IndexBuffer { bind: b, .. } if b == bind
            ) {
                self.stats.hits = self.stats.hits.saturating_add(1);
                self.stats.dirty_coalesced = self.stats.dirty_coalesced.saturating_add(1);
                if is_batched {
                    self.stats.elided_batched = self.stats.elided_batched.saturating_add(1);
                }
                return Decision::HitReturnZero;
            }
            if committed_matches {
                self.dirty.remove(dpos);
                self.stats.hits = self.stats.hits.saturating_add(1);
                self.stats.dirty_coalesced = self.stats.dirty_coalesced.saturating_add(1);
                if is_batched {
                    self.stats.elided_batched = self.stats.elided_batched.saturating_add(1);
                }
                return Decision::HitReturnZero;
            }
            self.stats.misses = self.stats.misses.saturating_add(1);
            return Decision::Dispatch(Some(PendingCommit::IndexBuffer { cmd, bind }));
        }
        if committed_matches {
            self.stats.hits = self.stats.hits.saturating_add(1);
            if is_batched {
                self.stats.elided_batched = self.stats.elided_batched.saturating_add(1);
            }
            return Decision::HitReturnZero;
        }
        self.stats.misses = self.stats.misses.saturating_add(1);
        Decision::Dispatch(Some(PendingCommit::IndexBuffer { cmd, bind }))
    }

    fn inspect_vertex_buffers<F>(
        &mut self,
        slots_va: u64,
        is_batched: bool,
        read_guest: &mut F,
    ) -> Decision
    where
        F: FnMut(u64, &mut [u8]) -> bool,
    {
        let Some(s) = Self::read_slots(slots_va, 5, read_guest) else {
            return Decision::Dispatch(None);
        };
        let (cmd, first, count, bufs_va, offs_va) = (
            s[0],
            s[1] as u32 as usize,
            s[2] as u32 as usize,
            s[3],
            s[4],
        );
        if cmd == 0 || count == 0 || bufs_va == 0 || offs_va == 0 {
            return Decision::Dispatch(None);
        }
        if first.saturating_add(count) > MAX_VERTEX_BINDINGS {
            if let Some(pos) = self.find_cmd(cmd) {
                self.cmds[pos].vertex = [None; MAX_VERTEX_BINDINGS];
            }
            return Decision::Dispatch(None);
        }
        let mut raw_bufs = [0u8; MAX_VERTEX_BINDINGS * 8];
        let mut raw_offs = [0u8; MAX_VERTEX_BINDINGS * 8];
        if !read_guest(bufs_va, &mut raw_bufs[..count * 8])
            || !read_guest(offs_va, &mut raw_offs[..count * 8])
        {
            return Decision::Dispatch(None);
        }
        let mut slots = [VertexSlot { buffer: 0, offset: 0 }; MAX_VERTEX_BINDINGS];
        for i in 0..count {
            slots[i] = VertexSlot {
                buffer: u64::from_le_bytes(raw_bufs[i * 8..i * 8 + 8].try_into().unwrap()),
                offset: u64::from_le_bytes(raw_offs[i * 8..i * 8 + 8].try_into().unwrap()),
            };
        }
        self.stats.lookups = self.stats.lookups.saturating_add(1);
        if let Some(pos) = self.find_cmd(cmd) {
            let mut all_match = true;
            for i in 0..count {
                if self.cmds[pos].vertex[first + i] != Some(slots[i]) {
                    all_match = false;
                    break;
                }
            }
            if all_match {
                self.stats.hits = self.stats.hits.saturating_add(1);
                if is_batched {
                    self.stats.elided_batched = self.stats.elided_batched.saturating_add(1);
                }
                return Decision::HitReturnZero;
            }
        }
        self.stats.misses = self.stats.misses.saturating_add(1);
        Decision::Dispatch(Some(PendingCommit::VertexBuffers {
            cmd,
            first,
            count,
            slots,
        }))
    }

    fn inspect_descriptor_sets<F>(
        &mut self,
        slots_va: u64,
        is_batched: bool,
        read_guest: &mut F,
    ) -> Decision
    where
        F: FnMut(u64, &mut [u8]) -> bool,
    {
        let Some(s) = Self::read_slots(slots_va, 8, read_guest) else {
            return Decision::Dispatch(None);
        };
        let (cmd, bp_raw, layout, first_set, set_count, sets_va, dyn_count, dyn_va) = (
            s[0],
            s[1] as u32,
            s[2],
            s[3] as u32 as usize,
            s[4] as u32 as usize,
            s[5],
            s[6] as u32 as usize,
            s[7],
        );
        let Some(bind_point) = BindPoint::from_vk(bp_raw) else {
            if cmd != 0 {
                self.invalidate_cmd(cmd);
            }
            return Decision::Dispatch(None);
        };
        if cmd == 0 || layout == 0 || set_count == 0 || sets_va == 0 {
            return Decision::Dispatch(None);
        }
        if first_set.saturating_add(set_count) > MAX_DESCRIPTOR_SETS
            || dyn_count > MAX_DYNAMIC_OFFSETS
            || (dyn_count > 0 && dyn_va == 0)
        {
            if let Some(pos) = self.find_cmd(cmd) {
                self.cmds[pos].clear_descriptors(bind_point.idx());
            }
            return Decision::Dispatch(None);
        }
        let mut raw_sets = [0u8; MAX_DESCRIPTOR_SETS * 8];
        if !read_guest(sets_va, &mut raw_sets[..set_count * 8]) {
            return Decision::Dispatch(None);
        }
        let mut sets = [0u64; MAX_DESCRIPTOR_SETS];
        for i in 0..set_count {
            sets[i] = u64::from_le_bytes(raw_sets[i * 8..i * 8 + 8].try_into().unwrap());
        }
        let mut dyn_offsets = [0u32; MAX_DYNAMIC_OFFSETS];
        if dyn_count > 0 {
            let mut raw_dyn = [0u8; MAX_DYNAMIC_OFFSETS * 4];
            if !read_guest(dyn_va, &mut raw_dyn[..dyn_count * 4]) {
                return Decision::Dispatch(None);
            }
            for i in 0..dyn_count {
                dyn_offsets[i] = u32::from_le_bytes(raw_dyn[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        let cur_desc_gen = self.descriptor_generation;
        self.stats.lookups = self.stats.lookups.saturating_add(1);
        if let Some(pos) = self.find_cmd(cmd) {
            let bp = bind_point.idx();
            if dyn_count == 0 {
                if self.cmds[pos].desc_layout[bp] == layout {
                    let mut all_match = true;
                    for i in 0..set_count {
                        if self.cmds[pos].desc_static[bp][first_set + i]
                            != Some((sets[i], cur_desc_gen))
                        {
                            all_match = false;
                            break;
                        }
                    }
                    if all_match {
                        self.stats.hits = self.stats.hits.saturating_add(1);
                        if is_batched {
                            self.stats.elided_batched = self.stats.elided_batched.saturating_add(1);
                        }
                        return Decision::HitReturnZero;
                    }
                }
            } else if let Some(prev) = self.cmds[pos].desc_dyn[bp] {
                if prev.desc_gen == cur_desc_gen
                    && prev.layout == layout
                    && prev.first_set == first_set as u32
                    && prev.set_count as usize == set_count
                    && prev.dyn_count as usize == dyn_count
                    && prev.sets[..set_count] == sets[..set_count]
                    && prev.dyn_offsets[..dyn_count] == dyn_offsets[..dyn_count]
                {
                    self.stats.hits = self.stats.hits.saturating_add(1);
                    if is_batched {
                        self.stats.elided_batched = self.stats.elided_batched.saturating_add(1);
                    }
                    return Decision::HitReturnZero;
                }
            }
        }
        self.stats.misses = self.stats.misses.saturating_add(1);
        if dyn_count == 0 {
            Decision::Dispatch(Some(PendingCommit::DescriptorStatic {
                cmd,
                bind_point,
                layout,
                first_set,
                count: set_count,
                sets,
            }))
        } else {
            Decision::Dispatch(Some(PendingCommit::DescriptorDyn {
                cmd,
                bind_point,
                layout,
                first_set: first_set as u32,
                set_count: set_count as u8,
                sets,
                dyn_count: dyn_count as u8,
                dyn_offsets,
            }))
        }
    }

    /// Commits a pending binding update after the host driver returns.
    ///
    /// - If `refused` is `true`, the bridge never executed the command (do not cache).
    /// - For `VkResult`-returning calls (`PendingCommit::Memory`), caches only when
    ///   `(vk_result as u32 as i32) == 0` (`VK_SUCCESS`).
    /// - For `void`-returning `vkCmdBind*` calls, `Bridge::plain()` returns uninitialized
    ///   scratch `RAX`, so `vk_result` MUST NOT be inspected; commit whenever `!refused`.
    pub fn commit(&mut self, pending: Option<PendingCommit>, vk_result: u64, refused: bool) {
        if !self.enabled || refused {
            return;
        }
        let Some(p) = pending else { return };
        if matches!(p, PendingCommit::Memory { .. }) && (vk_result as u32 as i32) != 0 {
            return;
        }
        match p {
            PendingCommit::Memory { key, memory, offset } => {
                self.store_memory(key, memory, offset);
            }
            PendingCommit::Pipeline { cmd, bind_point, pipeline } => {
                let pos = self.get_or_insert_cmd(cmd);
                self.cmds[pos].pipelines[bind_point.idx()] = Some(pipeline);
            }
            PendingCommit::IndexBuffer { cmd, bind } => {
                let pos = self.get_or_insert_cmd(cmd);
                self.cmds[pos].index = Some(bind);
            }
            PendingCommit::VertexBuffers { cmd, first, count, slots } => {
                let pos = self.get_or_insert_cmd(cmd);
                for i in 0..count {
                    self.cmds[pos].vertex[first + i] = Some(slots[i]);
                }
            }
            PendingCommit::DescriptorStatic {
                cmd,
                bind_point,
                layout,
                first_set,
                count,
                sets,
            } => {
                let cur_gen = self.descriptor_generation;
                let pos = self.get_or_insert_cmd(cmd);
                let bp = bind_point.idx();
                if self.cmds[pos].desc_layout[bp] != layout {
                    self.cmds[pos].clear_descriptors(bp);
                    self.cmds[pos].desc_layout[bp] = layout;
                }
                for i in 0..count {
                    self.cmds[pos].desc_static[bp][first_set + i] = Some((sets[i], cur_gen));
                }
                if let Some(prev) = self.cmds[pos].desc_dyn[bp] {
                    let p_start = prev.first_set as usize;
                    let p_end = p_start + prev.set_count as usize;
                    if first_set < p_end && p_start < first_set + count {
                        self.cmds[pos].desc_dyn[bp] = None;
                    }
                }
            }
            PendingCommit::DescriptorDyn {
                cmd,
                bind_point,
                layout,
                first_set,
                set_count,
                sets,
                dyn_count,
                dyn_offsets,
            } => {
                let cur_gen = self.descriptor_generation;
                let pos = self.get_or_insert_cmd(cmd);
                let bp = bind_point.idx();
                if self.cmds[pos].desc_layout[bp] != layout {
                    self.cmds[pos].clear_descriptors(bp);
                    self.cmds[pos].desc_layout[bp] = layout;
                }
                let start = first_set as usize;
                for i in 0..set_count as usize {
                    self.cmds[pos].desc_static[bp][start + i] = None;
                }
                self.cmds[pos].desc_dyn[bp] = Some(DescriptorDynBind {
                    layout,
                    first_set,
                    set_count,
                    sets,
                    dyn_count,
                    dyn_offsets,
                    desc_gen: cur_gen,
                });
            }
        }
    }

    /// Stages a coalesceable bind inside a command batch before a draw/barrier boundary.
    ///
    /// Returns `true` if staged (or coalesced onto an existing pending op), or `false` if
    /// the dirty queue is full and the caller must flush first.
    pub fn stage_dirty(&mut self, op: DirtyBindOp) -> bool {
        if !self.enabled {
            return false;
        }
        if let Some(existing) = self.dirty.iter_mut().find(|d| d.key == op.key) {
            *existing = op;
            self.stats.dirty_coalesced = self.stats.dirty_coalesced.saturating_add(1);
            return true;
        }
        if self.dirty.len() >= MAX_DIRTY_BATCH {
            return false;
        }
        self.dirty.push(op);
        true
    }

    /// Flushes all staged dirty bindings in deterministic submission order, invoking
    /// `exec(op)` for each op and committing based on `(vk_result, refused)`.
    pub fn flush_dirty_with<F>(&mut self, mut exec: F) -> usize
    where
        F: FnMut(DirtyBindOp) -> (u64, bool),
    {
        if self.dirty.is_empty() {
            return 0;
        }
        let ops = core::mem::take(&mut self.dirty);
        let n = ops.len();
        for op in ops {
            let (r, refused) = exec(op);
            self.commit(Some(op.commit), r, refused);
        }
        self.stats.dirty_flushes = self.stats.dirty_flushes.saturating_add(1);
        n
    }

    /// Returns `true` if `raw_name` is safe to stage in the intra-batch dirty coalescer
    /// before flushing at the next draw/barrier/non-stageable command boundary.
    pub fn is_stageable_cmd(raw_name: &str) -> bool {
        matches!(
            raw_name.trim_end_matches('\0'),
            "vkCmdBindPipeline" | "vkCmdBindIndexBuffer"
        )
    }

    /// Extracts a [`DirtyKey`] if `commit` is eligible for intra-batch coalescing.
    pub fn dirty_key_of(commit: PendingCommit) -> Option<DirtyKey> {
        match commit {
            PendingCommit::Pipeline { cmd, bind_point, .. } => {
                Some(DirtyKey::Pipeline { cmd, bind_point })
            }
            PendingCommit::IndexBuffer { cmd, .. } => Some(DirtyKey::IndexBuffer { cmd }),
            PendingCommit::Memory { key, .. } => Some(DirtyKey::Memory {
                device: key.device,
                kind: key.kind,
                resource: key.resource,
            }),
            _ => None,
        }
    }
}
