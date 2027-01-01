// SPDX-License-Identifier: GPL-3.0-only
//! Parity, adversarial edge-case, and paired baseline-vs-optimized microbenchmarks
//! for `sex_crossdress::winevulkan`.

use drag_vmm::memory::Ram;
use sex_crossdress::cell::{self, Access, Cell, PAGE};
use sex_crossdress::process::{self, Host, WinProcess};
use sex_crossdress::window::{read_cstr, win64_arg};
use sex_crossdress::winevulkan::{
    self, build_trampoline_dll, build_winevulkan_dll, dispatch, entrypoint_id, entrypoint_va,
    unix_call, CmdRecord, DxvkFrameTelemetry, DxvkPacer, HandleKind, HandleMap, PhysDevInfo,
    SexosVulkanBackend, SurfaceCaps, SwapchainCreateParams, VulkanBackend, DEVICE_EXTENSIONS,
    INSTANCE_EXTENSIONS, VK_API_VERSION_1_3, VK_ENTRYPOINTS, VK_ERROR_DEVICE_LOST,
    VK_ERROR_EXTENSION_NOT_PRESENT, VK_ERROR_INITIALIZATION_FAILED, VK_ERROR_OUT_OF_DATE_KHR,
    VK_ERROR_OUT_OF_HOST_MEMORY, VK_ERROR_SURFACE_LOST_KHR, VK_FORMAT_B8G8R8A8_UNORM,
    VK_HANDLE_VA, VK_ICD_LOADER_MAGIC, VK_NOT_READY, VK_PRESENT_MODE_FIFO_KHR,
    VK_PRESENT_MODE_MAILBOX_KHR, VK_SUCCESS, VK_TRAMP_VA,
};
use sex_pdx::vm::Regs;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

// ============================================================================
// Verbatim origin/master baseline implementations for exact parity & paired benchmarks
// ============================================================================
mod baseline {
    use super::*;

    const VK_HANDLE_PAGES: u64 = 4;

    pub fn entrypoint_id(name: &str) -> Option<u32> {
        VK_ENTRYPOINTS.iter().position(|&n| n == name).map(|i| i as u32)
    }

    pub fn entrypoint_va(name: &str) -> Option<u64> {
        entrypoint_id(name).map(|id| VK_TRAMP_VA + (id as u64) * 16)
    }

    #[derive(Default)]
    pub struct HandleMap {
        next_slot: u64,
        next_non_disp: u64,
        disp_g2h: BTreeMap<u64, (HandleKind, u64)>,
        disp_h2g: BTreeMap<(HandleKind, u64), u64>,
        non_g2h: BTreeMap<u64, (HandleKind, u64)>,
        non_h2g: BTreeMap<(HandleKind, u64), u64>,
    }

    impl HandleMap {
        pub fn alloc_dispatchable(
            &mut self,
            cell: &mut Cell,
            kind: HandleKind,
            host_handle: u64,
            handles_mapped: &mut bool,
        ) -> Option<u64> {
            if host_handle == 0 {
                return Some(0);
            }
            if let Some(&existing) = self.disp_h2g.get(&(kind, host_handle)) {
                return Some(existing);
            }
            if !*handles_mapped {
                cell.map(VK_HANDLE_VA, VK_HANDLE_PAGES, Access::USER_RW).ok()?;
                *handles_mapped = true;
            }
            let slot = self.next_slot;
            if slot * 16 + 16 > VK_HANDLE_PAGES * PAGE {
                return None;
            }
            self.next_slot += 1;
            let guest_va = VK_HANDLE_VA + slot * 16;
            let mut block = [0u8; 16];
            block[0..8].copy_from_slice(&VK_ICD_LOADER_MAGIC.to_le_bytes());
            block[8..16].copy_from_slice(&host_handle.to_le_bytes());
            cell.write_user(guest_va, &block)?;
            self.disp_g2h.insert(guest_va, (kind, host_handle));
            self.disp_h2g.insert((kind, host_handle), guest_va);
            Some(guest_va)
        }

        pub fn get_dispatchable(&self, guest: u64, expected: HandleKind) -> Option<u64> {
            let &(k, h) = self.disp_g2h.get(&guest)?;
            (k == expected).then_some(h)
        }

        pub fn remove_dispatchable(&mut self, guest: u64, expected: HandleKind) -> Option<u64> {
            let &(k, _) = self.disp_g2h.get(&guest)?;
            if k != expected {
                return None;
            }
            let (k, h) = self.disp_g2h.remove(&guest)?;
            self.disp_h2g.remove(&(k, h));
            Some(h)
        }

        pub fn alloc_non_dispatchable(&mut self, kind: HandleKind, host_handle: u64) -> u64 {
            if host_handle == 0 {
                return 0;
            }
            if let Some(&existing) = self.non_h2g.get(&(kind, host_handle)) {
                return existing;
            }
            self.next_non_disp += 1;
            let token = 0x5E00_0000_0000_0000u64 | (((kind as u64) + 1) << 40) | self.next_non_disp;
            self.non_g2h.insert(token, (kind, host_handle));
            self.non_h2g.insert((kind, host_handle), token);
            token
        }

        pub fn get_non_dispatchable(&self, guest: u64, expected: HandleKind) -> Option<u64> {
            let &(k, h) = self.non_g2h.get(&guest)?;
            (k == expected).then_some(h)
        }

        pub fn remove_non_dispatchable(&mut self, guest: u64, expected: HandleKind) -> Option<u64> {
            let &(k, _) = self.non_g2h.get(&guest)?;
            if k != expected {
                return None;
            }
            let (k, h) = self.non_g2h.remove(&guest)?;
            self.non_h2g.remove(&(k, h));
            Some(h)
        }
    }

    #[derive(Clone)]
    struct SwapchainState {
        surface: u64,
        width: u32,
        height: u32,
        present_mode: u32,
        images: Vec<u64>,
        next_idx: u32,
        in_flight_mask: u8,
        pending_mailbox: bool,
    }

    pub struct BaselineBackend {
        next_id: u64,
        instances: BTreeMap<u64, Vec<String>>,
        surfaces: BTreeMap<u64, u64>,
        swapchains: BTreeMap<u64, SwapchainState>,
        fences: BTreeMap<u64, bool>,
        semaphores: BTreeMap<u64, u64>,
        bda_addrs: BTreeMap<u64, u64>,
        pacer: DxvkPacer,
        last_present_mode: u32,
        last_superseded: bool,
        pub cmd_log: BTreeMap<u64, Vec<CmdRecord>>,
        pub submits: u64,
        pub presents: u64,
    }

    impl Default for BaselineBackend {
        fn default() -> Self {
            Self {
                next_id: 1,
                instances: BTreeMap::new(),
                surfaces: BTreeMap::new(),
                swapchains: BTreeMap::new(),
                fences: BTreeMap::new(),
                semaphores: BTreeMap::new(),
                bda_addrs: BTreeMap::new(),
                pacer: DxvkPacer::default(),
                last_present_mode: VK_PRESENT_MODE_FIFO_KHR,
                last_superseded: false,
                cmd_log: BTreeMap::new(),
                submits: 0,
                presents: 0,
            }
        }
    }

    impl BaselineBackend {
        fn next_handle(&mut self) -> u64 {
            let id = self.next_id;
            self.next_id += 1;
            id
        }
    }

    impl VulkanBackend for BaselineBackend {
        fn create_instance(&mut self, _api_version: u32, exts: &[String]) -> Result<u64, i32> {
            let mut translated = Vec::with_capacity(exts.len());
            for ext in exts {
                if ext == "VK_KHR_win32_surface" {
                    translated.push(String::from("VK_SEXOS_surface"));
                } else if INSTANCE_EXTENSIONS.iter().any(|&(name, _)| name == ext) {
                    translated.push(ext.clone());
                } else {
                    return Err(VK_ERROR_EXTENSION_NOT_PRESENT);
                }
            }
            let h = 0x1000_0000 + self.next_handle();
            self.instances.insert(h, translated);
            Ok(h)
        }

        fn destroy_instance(&mut self, inst: u64) {
            self.instances.remove(&inst);
        }

        fn enumerate_physical_devices(&mut self, inst: u64) -> Result<Vec<u64>, i32> {
            if !self.instances.contains_key(&inst) {
                return Err(VK_ERROR_INITIALIZATION_FAILED);
            }
            Ok(vec![0x2000_0001])
        }

        fn physical_device_info(&mut self, _phys: u64) -> PhysDevInfo {
            PhysDevInfo::default()
        }

        fn create_device(&mut self, _phys: u64, exts: &[String]) -> Result<u64, i32> {
            for ext in exts {
                if !DEVICE_EXTENSIONS.iter().any(|&(name, _)| name == ext) {
                    return Err(VK_ERROR_EXTENSION_NOT_PRESENT);
                }
            }
            Ok(0x3000_0000 + self.next_handle())
        }

        fn destroy_device(&mut self, _dev: u64) {}

        fn get_device_queue(&mut self, dev: u64, family: u32, index: u32) -> u64 {
            0x4000_0000 | ((dev & 0xFFFF) << 16) | ((family as u64) << 8) | (index as u64)
        }

        fn create_sexos_surface(&mut self, inst: u64, surface_id: u64) -> Result<u64, i32> {
            if !self.instances.contains_key(&inst) || surface_id == 0 {
                return Err(VK_ERROR_SURFACE_LOST_KHR);
            }
            let h = 0x5000_0000 + self.next_handle();
            self.surfaces.insert(h, surface_id);
            Ok(h)
        }

        fn destroy_surface(&mut self, _inst: u64, surface: u64) {
            self.surfaces.remove(&surface);
        }

        fn presentation_support(&mut self, _phys: u64, family: u32) -> bool {
            family == 0
        }

        fn surface_capabilities(&mut self, _phys: u64, surface: u64) -> Result<SurfaceCaps, i32> {
            if !self.surfaces.contains_key(&surface) {
                return Err(VK_ERROR_SURFACE_LOST_KHR);
            }
            Ok(SurfaceCaps {
                min_image_count: 2,
                max_image_count: 8,
                width: 1920,
                height: 1080,
                supported_usage_flags: 0x1F,
            })
        }

        fn create_swapchain(&mut self, _dev: u64, params: SwapchainCreateParams) -> Result<(u64, Vec<u64>), i32> {
            if !self.surfaces.contains_key(&params.surface) {
                return Err(VK_ERROR_SURFACE_LOST_KHR);
            }
            let count = params.min_image_count.clamp(2, 8);
            let mut imgs = Vec::with_capacity(count as usize);
            for _ in 0..count {
                imgs.push(0x6100_0000 + self.next_handle());
            }
            let sc = 0x6000_0000 + self.next_handle();
            self.swapchains.insert(
                sc,
                SwapchainState {
                    surface: params.surface,
                    width: params.width.max(1),
                    height: params.height.max(1),
                    present_mode: params.present_mode,
                    images: imgs.clone(),
                    next_idx: 0,
                    in_flight_mask: 0,
                    pending_mailbox: false,
                },
            );
            Ok((sc, imgs))
        }

        fn destroy_swapchain(&mut self, _dev: u64, swapchain: u64) {
            self.swapchains.remove(&swapchain);
        }

        fn acquire_next_image(
            &mut self,
            _dev: u64,
            swapchain: u64,
            semaphore: u64,
            fence: u64,
        ) -> Result<(i32, u32), i32> {
            let Some(sc) = self.swapchains.get_mut(&swapchain) else {
                return Err(VK_ERROR_OUT_OF_DATE_KHR);
            };
            let n = sc.images.len() as u32;
            let mut chosen = None;
            for step in 0..n {
                let cand = (sc.next_idx + step) % n;
                if (sc.in_flight_mask & (1u8 << cand)) == 0 {
                    chosen = Some(cand);
                    break;
                }
            }
            let idx = match chosen {
                Some(c) => c,
                None => {
                    let c = sc.next_idx;
                    sc.in_flight_mask &= !(1u8 << c);
                    c
                }
            };
            sc.in_flight_mask |= 1u8 << idx;
            sc.next_idx = (idx + 1) % n;
            if fence != 0 {
                self.fences.insert(fence, true);
            }
            if semaphore != 0 {
                let v = self.semaphores.get(&semaphore).copied().unwrap_or(0);
                self.semaphores.insert(semaphore, v + 1);
            }
            Ok((VK_SUCCESS, idx))
        }

        fn queue_present(
            &mut self,
            _queue: u64,
            swapchains: &[u64],
            image_indices: &[u32],
        ) -> Vec<(u64, u32, u32, u32, i32)> {
            let mut results = Vec::with_capacity(swapchains.len());
            self.last_superseded = false;
            for (i, &sc_h) in swapchains.iter().enumerate() {
                let img_idx = image_indices.get(i).copied().unwrap_or(0);
                if let Some(sc) = self.swapchains.get_mut(&sc_h) {
                    sc.in_flight_mask &= !(1u8 << (img_idx % 8));
                    self.last_present_mode = sc.present_mode;
                    if sc.present_mode == VK_PRESENT_MODE_MAILBOX_KHR {
                        if sc.pending_mailbox {
                            self.last_superseded = true;
                        }
                        sc.pending_mailbox = true;
                    } else {
                        sc.pending_mailbox = false;
                    }
                    if let Some(&sid) = self.surfaces.get(&sc.surface) {
                        self.presents += 1;
                        results.push((sid, sc.width, sc.height, img_idx, VK_SUCCESS));
                        continue;
                    }
                }
                results.push((0, 0, 0, img_idx, VK_ERROR_OUT_OF_DATE_KHR));
            }
            results
        }

        fn swapchain_images(&self, _dev: u64, swapchain: u64) -> Option<Vec<u64>> {
            self.swapchains.get(&swapchain).map(|s| s.images.clone())
        }

        fn alloc_object(&mut self, kind: HandleKind, _dev: u64, size_hint: u64) -> Result<u64, i32> {
            let h = (((kind as u64) + 1) << 32) | self.next_handle();
            match kind {
                HandleKind::Fence => {
                    self.fences.insert(h, size_hint != 0);
                }
                HandleKind::Semaphore => {
                    self.semaphores.insert(h, size_hint);
                }
                HandleKind::Buffer => {
                    let bda = 0x8000_0000_0000u64 + (self.next_id << 20);
                    self.bda_addrs.insert(h, bda);
                }
                _ => {}
            }
            Ok(h)
        }

        fn destroy_object(&mut self, kind: HandleKind, handle: u64) {
            match kind {
                HandleKind::Fence => {
                    self.fences.remove(&handle);
                }
                HandleKind::Semaphore => {
                    self.semaphores.remove(&handle);
                }
                HandleKind::Buffer => {
                    self.bda_addrs.remove(&handle);
                }
                HandleKind::CommandBuffer => {
                    self.cmd_log.remove(&handle);
                }
                _ => {}
            }
        }

        fn signal_fence(&mut self, fence: u64, signaled: bool) {
            self.fences.insert(fence, signaled);
        }

        fn fence_signaled(&mut self, fence: u64) -> bool {
            self.fences.get(&fence).copied().unwrap_or(false)
        }

        fn semaphore_counter(&mut self, sem: u64) -> u64 {
            self.semaphores.get(&sem).copied().unwrap_or(0)
        }

        fn signal_semaphore(&mut self, sem: u64, value: u64) {
            self.semaphores.insert(sem, value);
        }

        fn buffer_device_address(&mut self, buf: u64) -> u64 {
            self.bda_addrs.get(&buf).copied().unwrap_or(0)
        }

        fn record_cmd(&mut self, cmd: u64, rec: CmdRecord) {
            self.cmd_log.entry(cmd).or_default().push(rec);
        }

        fn queue_submit(&mut self, _queue: u64, _cmds: &[u64], fence: u64, signal_sems: &[u64]) -> i32 {
            self.submits += 1;
            if fence != 0 {
                self.fences.insert(fence, true);
            }
            for &s in signal_sems {
                let v = self.semaphores.get(&s).copied().unwrap_or(0);
                self.semaphores.insert(s, v + 1);
            }
            VK_SUCCESS
        }

        fn pace_after_present(&mut self, now_us: u64) -> u64 {
            let superseded = self.last_superseded;
            self.last_superseded = false;
            self.pacer.record_present(self.last_present_mode, now_us, superseded)
        }

        fn telemetry(&self) -> DxvkFrameTelemetry {
            self.pacer.telemetry
        }
    }

    pub struct BaselineTranslator {
        pub handles: HandleMap,
        pub tramps_mapped: bool,
        pub handles_mapped: bool,
        pub calls: u64,
    }

    impl Default for BaselineTranslator {
        fn default() -> Self {
            Self {
                handles: HandleMap::default(),
                tramps_mapped: false,
                handles_mapped: false,
                calls: 0,
            }
        }
    }

    fn read_u32(cell: &Cell, va: u64) -> Option<u32> {
        let mut b = [0u8; 4];
        cell.read_user(va, &mut b)?;
        Some(u32::from_le_bytes(b))
    }

    fn read_u64(cell: &Cell, va: u64) -> Option<u64> {
        let mut b = [0u8; 8];
        cell.read_user(va, &mut b)?;
        Some(u64::from_le_bytes(b))
    }

    fn write_u32(cell: &mut Cell, va: u64, v: u32) -> bool {
        va != 0 && cell.write_user(va, &v.to_le_bytes()).is_some()
    }

    fn write_u64(cell: &mut Cell, va: u64, v: u64) -> bool {
        va != 0 && cell.write_user(va, &v.to_le_bytes()).is_some()
    }

    fn read_string_array(cell: &Cell, ptr_array: u64, count: u32) -> Vec<String> {
        let mut out = Vec::new();
        if ptr_array == 0 {
            return out;
        }
        for i in 0..count.min(128) as u64 {
            let Some(s_va) = read_u64(cell, ptr_array + i * 8) else {
                break;
            };
            if let Some(s) = read_cstr(cell, s_va, 128) {
                out.push(s);
            }
        }
        out
    }

    /// Verbatim baseline `dispatch_with_backend` (eager 6-arg `win64_arg`, `&str` match, `BTreeMap`s).
    pub fn dispatch(
        cell: &mut Cell,
        vk: &mut BaselineTranslator,
        backend: &mut BaselineBackend,
        entry_id: u32,
        regs: &Regs,
        host: &mut impl Host,
    ) -> u64 {
        vk.calls += 1;
        let mut pending_presents = Vec::new();
        let Some(&name) = VK_ENTRYPOINTS.get(entry_id as usize) else {
            return VK_ERROR_INITIALIZATION_FAILED as i64 as u64;
        };
        let args_arr = [
            win64_arg(cell, regs, 0).unwrap_or(0),
            win64_arg(cell, regs, 1).unwrap_or(0),
            win64_arg(cell, regs, 2).unwrap_or(0),
            win64_arg(cell, regs, 3).unwrap_or(0),
            win64_arg(cell, regs, 4).unwrap_or(0),
            win64_arg(cell, regs, 5).unwrap_or(0),
        ];
        let a = |i: usize| -> u64 { args_arr.get(i).copied().unwrap_or(0) };

        let res: i64 = match name {
            "vkGetInstanceProcAddr" | "vkGetDeviceProcAddr" | "wine_vk_get_device_proc_addr" => {
                let fn_name = read_cstr(cell, a(1), 128).unwrap_or_default();
                let Some(va) = entrypoint_va(&fn_name) else {
                    return 0;
                };
                if !vk.tramps_mapped {
                    if cell.map(VK_TRAMP_VA, 4, Access::USER_RX).is_err() {
                        return 0;
                    }
                    vk.tramps_mapped = true;
                }
                return va;
            }
            "vkCreateInstance" => {
                let ci_va = a(0);
                let inst_out = a(2);
                let ext_count = read_u32(cell, ci_va + 48).unwrap_or(0);
                let ext_pp = read_u64(cell, ci_va + 56).unwrap_or(0);
                let exts = read_string_array(cell, ext_pp, ext_count);
                match backend.create_instance(VK_API_VERSION_1_3, &exts) {
                    Ok(h) => {
                        let g = vk
                            .handles
                            .alloc_dispatchable(cell, HandleKind::Instance, h, &mut vk.handles_mapped)
                            .unwrap_or(0);
                        if g != 0 && write_u64(cell, inst_out, g) {
                            VK_SUCCESS as i64
                        } else {
                            VK_ERROR_OUT_OF_HOST_MEMORY as i64
                        }
                    }
                    Err(e) => e as i64,
                }
            }
            "vkEnumeratePhysicalDevices" => {
                let Some(inst) = vk.handles.get_dispatchable(a(0), HandleKind::Instance) else {
                    return VK_ERROR_INITIALIZATION_FAILED as i64 as u64;
                };
                let (count_va, devs_va) = (a(1), a(2));
                let Ok(phys) = backend.enumerate_physical_devices(inst) else {
                    return VK_ERROR_INITIALIZATION_FAILED as i64 as u64;
                };
                if devs_va == 0 {
                    write_u32(cell, count_va, phys.len() as u32);
                    VK_SUCCESS as i64
                } else {
                    let req = read_u32(cell, count_va).unwrap_or(0) as usize;
                    let n = req.min(phys.len());
                    for (i, &ph) in phys.iter().take(n).enumerate() {
                        let g = vk
                            .handles
                            .alloc_dispatchable(cell, HandleKind::PhysicalDevice, ph, &mut vk.handles_mapped)
                            .unwrap_or(0);
                        write_u64(cell, devs_va + (i as u64) * 8, g);
                    }
                    write_u32(cell, count_va, n as u32);
                    if n < phys.len() { 5 } else { VK_SUCCESS as i64 }
                }
            }
            "vkCreateDevice" => {
                let Some(phys) = vk.handles.get_dispatchable(a(0), HandleKind::PhysicalDevice) else {
                    return VK_ERROR_INITIALIZATION_FAILED as i64 as u64;
                };
                let ci_va = a(1);
                let dev_out = a(3);
                let ext_count = read_u32(cell, ci_va + 40).unwrap_or(0);
                let ext_pp = read_u64(cell, ci_va + 48).unwrap_or(0);
                let exts = read_string_array(cell, ext_pp, ext_count);
                match backend.create_device(phys, &exts) {
                    Ok(h) => {
                        let g = vk
                            .handles
                            .alloc_dispatchable(cell, HandleKind::Device, h, &mut vk.handles_mapped)
                            .unwrap_or(0);
                        if g != 0 && write_u64(cell, dev_out, g) {
                            VK_SUCCESS as i64
                        } else {
                            VK_ERROR_OUT_OF_HOST_MEMORY as i64
                        }
                    }
                    Err(e) => e as i64,
                }
            }
            "vkGetDeviceQueue" => {
                if let Some(dev) = vk.handles.get_dispatchable(a(0), HandleKind::Device) {
                    let h = backend.get_device_queue(dev, a(1) as u32, a(2) as u32);
                    let g = vk
                        .handles
                        .alloc_dispatchable(cell, HandleKind::Queue, h, &mut vk.handles_mapped)
                        .unwrap_or(0);
                    write_u64(cell, a(3), g);
                }
                0
            }
            "vkCreateSexosSurfaceSEX" => {
                let Some(inst) = vk.handles.get_dispatchable(a(0), HandleKind::Instance) else {
                    return VK_ERROR_INITIALIZATION_FAILED as i64 as u64;
                };
                let sid = read_u64(cell, a(1) + 24).unwrap_or(0);
                match backend.create_sexos_surface(inst, sid) {
                    Ok(hs) => {
                        let gs = vk.handles.alloc_non_dispatchable(HandleKind::Surface, hs);
                        write_u64(cell, a(3), gs);
                        VK_SUCCESS as i64
                    }
                    Err(e) => e as i64,
                }
            }
            "vkCreateSwapchainKHR" => {
                let Some(dev) = vk.handles.get_dispatchable(a(0), HandleKind::Device) else {
                    return VK_ERROR_DEVICE_LOST as i64 as u64;
                };
                let ci = a(1);
                let g_surf = read_u64(cell, ci + 24).unwrap_or(0);
                let Some(h_surf) = vk.handles.get_non_dispatchable(g_surf, HandleKind::Surface) else {
                    return VK_ERROR_SURFACE_LOST_KHR as i64 as u64;
                };
                let params = SwapchainCreateParams {
                    surface: h_surf,
                    min_image_count: read_u32(cell, ci + 32).unwrap_or(2),
                    image_format: read_u32(cell, ci + 36).unwrap_or(VK_FORMAT_B8G8R8A8_UNORM),
                    image_color_space: read_u32(cell, ci + 40).unwrap_or(0),
                    width: read_u32(cell, ci + 44).unwrap_or(1920),
                    height: read_u32(cell, ci + 48).unwrap_or(1080),
                    image_usage: read_u32(cell, ci + 56).unwrap_or(0x10),
                    present_mode: read_u32(cell, ci + 96).unwrap_or(VK_PRESENT_MODE_FIFO_KHR),
                };
                match backend.create_swapchain(dev, params) {
                    Ok((hsc, _)) => {
                        let gsc = vk.handles.alloc_non_dispatchable(HandleKind::Swapchain, hsc);
                        write_u64(cell, a(3), gsc);
                        VK_SUCCESS as i64
                    }
                    Err(e) => e as i64,
                }
            }
            "vkAcquireNextImageKHR" | "vkAcquireNextImage2KHR" => {
                let Some(dev) = vk.handles.get_dispatchable(a(0), HandleKind::Device) else {
                    return VK_ERROR_DEVICE_LOST as i64 as u64;
                };
                let (g_sc, g_sem, g_fence, idx_va) = if name == "vkAcquireNextImage2KHR" {
                    let info = a(1);
                    (
                        read_u64(cell, info + 16).unwrap_or(0),
                        read_u64(cell, info + 32).unwrap_or(0),
                        read_u64(cell, info + 40).unwrap_or(0),
                        a(2),
                    )
                } else {
                    (a(1), a(3), a(4), a(5))
                };
                let Some(h_sc) = vk.handles.get_non_dispatchable(g_sc, HandleKind::Swapchain) else {
                    return VK_ERROR_OUT_OF_DATE_KHR as i64 as u64;
                };
                let h_sem = vk.handles.get_non_dispatchable(g_sem, HandleKind::Semaphore).unwrap_or(0);
                let h_fence = vk.handles.get_non_dispatchable(g_fence, HandleKind::Fence).unwrap_or(0);
                match backend.acquire_next_image(dev, h_sc, h_sem, h_fence) {
                    Ok((status, idx)) => {
                        write_u32(cell, idx_va, idx);
                        status as i64
                    }
                    Err(e) => e as i64,
                }
            }
            "vkQueuePresentKHR" => {
                let Some(hq) = vk.handles.get_dispatchable(a(0), HandleKind::Queue) else {
                    return VK_ERROR_DEVICE_LOST as i64 as u64;
                };
                let pi = a(1);
                let sc_count = read_u32(cell, pi + 32).unwrap_or(0).min(16);
                let sc_pp = read_u64(cell, pi + 40).unwrap_or(0);
                let idx_pp = read_u64(cell, pi + 48).unwrap_or(0);
                let res_pp = read_u64(cell, pi + 56).unwrap_or(0);
                let mut h_scs = Vec::with_capacity(sc_count as usize);
                let mut idxs = Vec::with_capacity(sc_count as usize);
                for i in 0..sc_count as u64 {
                    let g_sc = read_u64(cell, sc_pp + i * 8).unwrap_or(0);
                    let h_sc = vk.handles.get_non_dispatchable(g_sc, HandleKind::Swapchain).unwrap_or(0);
                    let img_idx = read_u32(cell, idx_pp + i * 4).unwrap_or(0);
                    h_scs.push(h_sc);
                    idxs.push(img_idx);
                }
                let results = backend.queue_present(hq, &h_scs, &idxs);
                let mut overall = VK_SUCCESS;
                for (i, &(sid, w, h, img_idx, r)) in results.iter().enumerate() {
                    if res_pp != 0 {
                        write_u32(cell, res_pp + (i as u64) * 4, r as u32);
                    }
                    if sid != 0 && r >= 0 {
                        pending_presents.push((sid, w, h, img_idx));
                    }
                    if r < 0 && overall >= 0 {
                        overall = r;
                    }
                }
                overall as i64
            }
            "vkCreateBuffer" => {
                let Some(dev) = vk.handles.get_dispatchable(a(0), HandleKind::Device) else {
                    return VK_ERROR_DEVICE_LOST as i64 as u64;
                };
                let h = backend.alloc_object(HandleKind::Buffer, dev, 0).unwrap();
                let g = vk.handles.alloc_non_dispatchable(HandleKind::Buffer, h);
                write_u64(cell, a(3), g);
                VK_SUCCESS as i64
            }
            "vkGetBufferDeviceAddress" | "vkGetBufferDeviceAddressKHR" => {
                let g_buf = read_u64(cell, a(1) + 16).unwrap_or(0);
                let Some(hb) = vk.handles.get_non_dispatchable(g_buf, HandleKind::Buffer) else {
                    return 0;
                };
                return backend.buffer_device_address(hb);
            }
            "vkCreateFence" => {
                let Some(dev) = vk.handles.get_dispatchable(a(0), HandleKind::Device) else {
                    return VK_ERROR_DEVICE_LOST as i64 as u64;
                };
                let flags = read_u32(cell, a(1) + 16).unwrap_or(0);
                let h = backend.alloc_object(HandleKind::Fence, dev, (flags & 1) as u64).unwrap();
                let g = vk.handles.alloc_non_dispatchable(HandleKind::Fence, h);
                write_u64(cell, a(3), g);
                VK_SUCCESS as i64
            }
            "vkResetFences" => {
                let (count, ptr) = (a(1) as u32, a(2));
                for i in 0..count.min(64) as u64 {
                    if let Some(g) = read_u64(cell, ptr + i * 8) {
                        if let Some(h) = vk.handles.get_non_dispatchable(g, HandleKind::Fence) {
                            backend.signal_fence(h, false);
                        }
                    }
                }
                VK_SUCCESS as i64
            }
            "vkGetFenceStatus" => {
                let Some(h) = vk.handles.get_non_dispatchable(a(1), HandleKind::Fence) else {
                    return VK_ERROR_DEVICE_LOST as i64 as u64;
                };
                if backend.fence_signaled(h) { VK_SUCCESS as i64 } else { VK_NOT_READY as i64 }
            }
            "vkCreateSemaphore" => {
                let Some(dev) = vk.handles.get_dispatchable(a(0), HandleKind::Device) else {
                    return VK_ERROR_DEVICE_LOST as i64 as u64;
                };
                let h = backend.alloc_object(HandleKind::Semaphore, dev, 0).unwrap();
                let g = vk.handles.alloc_non_dispatchable(HandleKind::Semaphore, h);
                write_u64(cell, a(3), g);
                VK_SUCCESS as i64
            }
            "vkGetSemaphoreCounterValue" | "vkGetSemaphoreCounterValueKHR" => {
                let Some(h) = vk.handles.get_non_dispatchable(a(1), HandleKind::Semaphore) else {
                    return VK_ERROR_DEVICE_LOST as i64 as u64;
                };
                let v = backend.semaphore_counter(h);
                write_u64(cell, a(2), v);
                VK_SUCCESS as i64
            }
            "vkSignalSemaphore" | "vkSignalSemaphoreKHR" => {
                let info = a(1);
                let g_sem = read_u64(cell, info + 16).unwrap_or(0);
                let val = read_u64(cell, info + 24).unwrap_or(0);
                if let Some(h) = vk.handles.get_non_dispatchable(g_sem, HandleKind::Semaphore) {
                    backend.signal_semaphore(h, val);
                }
                VK_SUCCESS as i64
            }
            "vkAllocateCommandBuffers" => {
                let Some(dev) = vk.handles.get_dispatchable(a(0), HandleKind::Device) else {
                    return VK_ERROR_DEVICE_LOST as i64 as u64;
                };
                let count = read_u32(cell, a(1) + 28).unwrap_or(1).min(64);
                let out_va = a(2);
                let mut allocated = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    allocated.push(backend.alloc_object(HandleKind::CommandBuffer, dev, 0).unwrap());
                }
                for (i, h) in allocated.into_iter().enumerate() {
                    let g = vk
                        .handles
                        .alloc_dispatchable(cell, HandleKind::CommandBuffer, h, &mut vk.handles_mapped)
                        .unwrap_or(0);
                    write_u64(cell, out_va + i as u64 * 8, g);
                }
                VK_SUCCESS as i64
            }
            "vkUpdateDescriptorSets" => VK_SUCCESS as i64,
            "vkQueueSubmit" | "vkQueueSubmit2" | "vkQueueSubmit2KHR" => {
                let Some(hq) = vk.handles.get_dispatchable(a(0), HandleKind::Queue) else {
                    return VK_ERROR_DEVICE_LOST as i64 as u64;
                };
                let h_fence = vk.handles.get_non_dispatchable(a(3), HandleKind::Fence).unwrap_or(0);
                backend.queue_submit(hq, &[], h_fence, &[]) as i64
            }
            cmd if cmd.starts_with("vkCmd") => {
                if let Some(hcmd) = vk.handles.get_dispatchable(a(0), HandleKind::CommandBuffer) {
                    let rec = match cmd {
                        "vkCmdBeginRendering" | "vkCmdBeginRenderingKHR" => CmdRecord::BeginRendering,
                        "vkCmdEndRendering" | "vkCmdEndRenderingKHR" => CmdRecord::EndRendering,
                        "vkCmdPipelineBarrier" | "vkCmdPipelineBarrier2" | "vkCmdPipelineBarrier2KHR" => CmdRecord::Barrier,
                        "vkCmdBindPipeline" => CmdRecord::BindPipeline(a(1) as u32, a(2)),
                        "vkCmdDraw" => CmdRecord::Draw(a(1) as u32, a(2) as u32),
                        "vkCmdDrawIndexed" => CmdRecord::DrawIndexed(a(1) as u32, a(2) as u32),
                        "vkCmdDispatch" => CmdRecord::Dispatch(a(1) as u32, a(2) as u32, a(3) as u32),
                        "vkCmdBeginTransformFeedbackEXT" => CmdRecord::TransformFeedback(true),
                        "vkCmdEndTransformFeedbackEXT" => CmdRecord::TransformFeedback(false),
                        "vkCmdCopyBuffer" | "vkCmdCopyImage" | "vkCmdCopyBufferToImage"
                        | "vkCmdCopyImageToBuffer" | "vkCmdBlitImage" => CmdRecord::CopyOrBlit,
                        "vkCmdResetQueryPool" | "vkCmdBeginQuery" | "vkCmdEndQuery"
                        | "vkCmdWriteTimestamp" | "vkCmdWriteTimestamp2" | "vkCmdWriteTimestamp2KHR" => {
                            CmdRecord::Query
                        }
                        other => CmdRecord::DynamicState(other),
                    };
                    backend.record_cmd(hcmd, rec);
                }
                0
            }
            _ => VK_ERROR_EXTENSION_NOT_PRESENT as i64,
        };
        let wait_us = if !pending_presents.is_empty() {
            let now_us = host.now_ms().saturating_mul(1000);
            backend.pace_after_present(now_us)
        } else {
            0
        };
        for (sid, w, h, idx) in pending_presents {
            host.present_surface(sid, w, h, idx);
        }
        if wait_us >= 1000 {
            host.sleep((wait_us / 1000).min(16) as u32);
        }
        res as u64
    }

    pub fn build_trampoline_dll(image_base: u64, dll_name: &str, magic_tag: u32, exports: &[(&str, u32)]) -> Vec<u8> {
        let code_rva: u32 = 0x1000;
        let code_len = (exports.len() * 16).max(16) as u32;
        let edata_rva: u32 = code_rva + ((code_len + 0xFFF) & !0xFFF);
        let n = exports.len() as u32;
        let dir_size = 40u32;
        let eat_off = dir_size;
        let npt_off = eat_off + n * 4;
        let ord_off = npt_off + n * 4;
        let mut strs = Vec::new();
        let dll_name_off = strs.len() as u32;
        strs.extend_from_slice(dll_name.as_bytes());
        strs.push(0);

        let mut sorted: Vec<(usize, &str, u32)> = exports
            .iter()
            .enumerate()
            .map(|(i, &(name, id))| (i, name, id))
            .collect();
        sorted.sort_by(|a, b| a.1.cmp(b.1));

        let mut name_rvas = vec![0u32; exports.len()];
        let mut ords = vec![0u16; exports.len()];
        let strings_base_off = ord_off + n * 2;
        for (pos, &(orig_idx, name, _id)) in sorted.iter().enumerate() {
            name_rvas[pos] = edata_rva + strings_base_off + strs.len() as u32;
            ords[pos] = orig_idx as u16;
            strs.extend_from_slice(name.as_bytes());
            strs.push(0);
        }
        let edata_len = strings_base_off + strs.len() as u32;
        let image_size = edata_rva + ((edata_len + 0xFFF) & !0xFFF);
        let mut pe = vec![0u8; image_size as usize];

        pe[0..2].copy_from_slice(b"MZ");
        pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        let p = 0x80usize;
        pe[p..p + 4].copy_from_slice(b"PE\0\0");
        pe[p + 4..p + 6].copy_from_slice(&0x8664u16.to_le_bytes());
        pe[p + 6..p + 8].copy_from_slice(&2u16.to_le_bytes());
        pe[p + 20..p + 22].copy_from_slice(&240u16.to_le_bytes());
        pe[p + 22..p + 24].copy_from_slice(&0x2022u16.to_le_bytes());
        let opt = p + 24;
        pe[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
        pe[opt + 16..opt + 20].copy_from_slice(&0u32.to_le_bytes());
        pe[opt + 24..opt + 32].copy_from_slice(&image_base.to_le_bytes());
        pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[opt + 36..opt + 40].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[opt + 56..opt + 60].copy_from_slice(&image_size.to_le_bytes());
        pe[opt + 60..opt + 64].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
        pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
        pe[opt + 112..opt + 116].copy_from_slice(&edata_rva.to_le_bytes());
        pe[opt + 116..opt + 120].copy_from_slice(&edata_len.to_le_bytes());

        let sh0 = opt + 240;
        pe[sh0..sh0 + 8].copy_from_slice(b".text\0\0\0");
        pe[sh0 + 8..sh0 + 12].copy_from_slice(&code_len.to_le_bytes());
        pe[sh0 + 12..sh0 + 16].copy_from_slice(&code_rva.to_le_bytes());
        pe[sh0 + 16..sh0 + 20].copy_from_slice(&code_len.to_le_bytes());
        pe[sh0 + 20..sh0 + 24].copy_from_slice(&code_rva.to_le_bytes());
        pe[sh0 + 36..sh0 + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());

        let sh1 = sh0 + 40;
        pe[sh1..sh1 + 8].copy_from_slice(b".edata\0\0");
        pe[sh1 + 8..sh1 + 12].copy_from_slice(&edata_len.to_le_bytes());
        pe[sh1 + 12..sh1 + 16].copy_from_slice(&edata_rva.to_le_bytes());
        pe[sh1 + 16..sh1 + 20].copy_from_slice(&edata_len.to_le_bytes());
        pe[sh1 + 20..sh1 + 24].copy_from_slice(&edata_rva.to_le_bytes());
        pe[sh1 + 36..sh1 + 40].copy_from_slice(&0x4000_0040u32.to_le_bytes());

        for (i, &(_name, id)) in exports.iter().enumerate() {
            let at = code_rva as usize + i * 16;
            let tag = magic_tag | id;
            pe[at] = 0xB8;
            pe[at + 1..at + 5].copy_from_slice(&tag.to_le_bytes());
            pe[at + 5] = 0xE7;
            pe[at + 6] = cell::HYPERCALL_PORT;
            pe[at + 7] = 0xC3;
            let eat = (edata_rva + eat_off) as usize + i * 4;
            pe[eat..eat + 4].copy_from_slice(&(code_rva + (i as u32) * 16).to_le_bytes());
        }

        let ed = edata_rva as usize;
        pe[ed + 12..ed + 16].copy_from_slice(&(edata_rva + strings_base_off + dll_name_off).to_le_bytes());
        pe[ed + 16..ed + 20].copy_from_slice(&1u32.to_le_bytes());
        pe[ed + 20..ed + 24].copy_from_slice(&n.to_le_bytes());
        pe[ed + 24..ed + 28].copy_from_slice(&n.to_le_bytes());
        pe[ed + 28..ed + 32].copy_from_slice(&(edata_rva + eat_off).to_le_bytes());
        pe[ed + 32..ed + 36].copy_from_slice(&(edata_rva + npt_off).to_le_bytes());
        pe[ed + 36..ed + 40].copy_from_slice(&(edata_rva + ord_off).to_le_bytes());
        for (pos, &rva) in name_rvas.iter().enumerate() {
            let off = (edata_rva + npt_off) as usize + pos * 4;
            pe[off..off + 4].copy_from_slice(&rva.to_le_bytes());
            let ooff = (edata_rva + ord_off) as usize + pos * 2;
            pe[ooff..ooff + 2].copy_from_slice(&ords[pos].to_le_bytes());
        }
        let str_at = (edata_rva + strings_base_off) as usize;
        pe[str_at..str_at + strs.len()].copy_from_slice(&strs);
        pe
    }
}

#[derive(Default)]
struct BenchHost {
    now_ms: u64,
    presents: Vec<(u64, u32, u32, u32)>,
    sleeps: u64,
}

impl Host for BenchHost {
    fn output(&mut self, _: u32, _: &[u8]) {}
    fn now_ms(&mut self) -> u64 {
        self.now_ms
    }
    fn sleep(&mut self, ms: u32) {
        self.sleeps += 1;
        self.now_ms += ms as u64;
    }
    fn create_window(&mut self, _: &str, _: u32, _: u32, _: u32) -> u64 {
        0x5EC5_2001
    }
    fn present_surface(&mut self, sid: u64, w: u32, h: u32, idx: u32) {
        self.presents.push((sid, w, h, idx));
    }
}

fn new_test_process() -> WinProcess {
    WinProcess::load(Ram::new(16 << 20).unwrap(), sex_crossdress::TEST_EXE).unwrap()
}

fn read_u32_guest(cell: &Cell, va: u64) -> u32 {
    let mut b = [0u8; 4];
    cell.read_user(va, &mut b).unwrap();
    u32::from_le_bytes(b)
}

fn read_u64_guest(cell: &Cell, va: u64) -> u64 {
    let mut b = [0u8; 8];
    cell.read_user(va, &mut b).unwrap();
    u64::from_le_bytes(b)
}

fn call_opt(p: &mut WinProcess, host: &mut BenchHost, name: &str, args: [u64; 4], rsp: u64) -> u64 {
    let id = entrypoint_id(name).unwrap();
    let regs = Regs {
        rcx: args[0],
        rdx: args[1],
        r8: args[2],
        r9: args[3],
        rsp,
        ..Regs::default()
    };
    dispatch(p, id, &regs, host)
}

// ============================================================================
// 1. Exact Parity Tests (Optimized vs Verbatim Baseline)
// ============================================================================

#[test]
fn parity_entrypoint_lookup_and_pe_dll_image() {
    for (idx, &name) in VK_ENTRYPOINTS.iter().enumerate() {
        assert_eq!(entrypoint_id(name), baseline::entrypoint_id(name));
        assert_eq!(entrypoint_id(name), Some(idx as u32));
        assert_eq!(entrypoint_va(name), baseline::entrypoint_va(name));
    }
    for miss in [
        "",
        "vkNotReal",
        "vkCmdDraw2",
        "vkQueuePresentKHR ",
        "VK_KHR_swapchain",
        "vkGetInstanceProcAddr\0",
        "a_very_long_unknown_vulkan_entrypoint_name_exceeding_typical_length",
    ] {
        assert_eq!(entrypoint_id(miss), baseline::entrypoint_id(miss));
        assert_eq!(entrypoint_id(miss), None);
        assert_eq!(entrypoint_va(miss), None);
    }

    // PE32+ winevulkan.dll image must be byte-for-byte identical to baseline!
    let exports: Vec<(&str, u32)> = VK_ENTRYPOINTS
        .iter()
        .enumerate()
        .map(|(i, &n)| (n, i as u32))
        .collect();
    let base_dll = baseline::build_trampoline_dll(
        0x0000_0001_8000_0000,
        "winevulkan.dll",
        cell::VK_CALL,
        &exports,
    );
    let opt_dll = build_winevulkan_dll();
    assert_eq!(opt_dll, base_dll, "winevulkan.dll image must match baseline byte-for-byte");

    // Also verify custom export list byte-for-byte parity.
    let custom = [("z_export", 9), ("a_export", 1), ("m_export", 4)];
    assert_eq!(
        build_trampoline_dll(0x1_8000_0000, "custom.dll", 0xAB00_0000, &custom),
        baseline::build_trampoline_dll(0x1_8000_0000, "custom.dll", 0xAB00_0000, &custom)
    );
}

#[test]
fn parity_handle_map_dispatchable_and_non_dispatchable() {
    let mut cell_base = Cell::new(Ram::new(4 << 20).unwrap()).unwrap();
    let mut cell_opt = Cell::new(Ram::new(4 << 20).unwrap()).unwrap();
    let mut mapped_base = false;
    let mut mapped_opt = false;
    let mut hm_base = baseline::HandleMap::default();
    let mut hm_opt = HandleMap::default();

    // Zero handle returns 0 on both.
    assert_eq!(
        hm_opt.alloc_dispatchable(&mut cell_opt, HandleKind::Device, 0, &mut mapped_opt),
        hm_base.alloc_dispatchable(&mut cell_base, HandleKind::Device, 0, &mut mapped_base)
    );
    assert_eq!(
        hm_opt.alloc_non_dispatchable(HandleKind::Buffer, 0),
        hm_base.alloc_non_dispatchable(HandleKind::Buffer, 0)
    );

    // First 200 dispatchable handles: identical guest VAs, deduplication, lookup, removal, cross-kind rejection.
    let mut disp_pairs = Vec::new();
    for i in 1..=200u64 {
        let kind = match i % 5 {
            0 => HandleKind::Instance,
            1 => HandleKind::PhysicalDevice,
            2 => HandleKind::Device,
            3 => HandleKind::Queue,
            _ => HandleKind::CommandBuffer,
        };
        let host = 0x1000 + i;
        let g_b = hm_base
            .alloc_dispatchable(&mut cell_base, kind, host, &mut mapped_base)
            .unwrap();
        let g_o = hm_opt
            .alloc_dispatchable(&mut cell_opt, kind, host, &mut mapped_opt)
            .unwrap();
        assert_eq!(g_o, g_b);
        // Deduplication check
        assert_eq!(
            hm_opt.alloc_dispatchable(&mut cell_opt, kind, host, &mut mapped_opt),
            Some(g_o)
        );
        assert_eq!(hm_opt.get_dispatchable(g_o, kind), hm_base.get_dispatchable(g_b, kind));
        assert_eq!(hm_opt.get_dispatchable(g_o, HandleKind::Surface), None);
        disp_pairs.push((kind, host, g_b, g_o));
    }

    // Remove every other dispatchable handle and verify exact lookup parity.
    for (idx, &(kind, host, g_b, g_o)) in disp_pairs.iter().enumerate() {
        if idx % 2 == 0 {
            assert_eq!(hm_opt.remove_dispatchable(g_o, HandleKind::Buffer), None);
            assert_eq!(hm_opt.remove_dispatchable(g_o, kind), Some(host));
            assert_eq!(hm_base.remove_dispatchable(g_b, kind), Some(host));
            assert_eq!(hm_opt.get_dispatchable(g_o, kind), None);
            assert_eq!(hm_base.get_dispatchable(g_b, kind), None);
        } else {
            assert_eq!(hm_opt.get_dispatchable(g_o, kind), Some(host));
            assert_eq!(hm_base.get_dispatchable(g_b, kind), Some(host));
        }
    }

    // Non-dispatchable handles across all non-disp HandleKinds.
    let kinds = [
        HandleKind::Surface,
        HandleKind::Swapchain,
        HandleKind::Semaphore,
        HandleKind::Fence,
        HandleKind::DeviceMemory,
        HandleKind::Buffer,
        HandleKind::Image,
        HandleKind::ImageView,
        HandleKind::Sampler,
        HandleKind::ShaderModule,
        HandleKind::DescriptorSetLayout,
        HandleKind::PipelineLayout,
        HandleKind::DescriptorPool,
        HandleKind::DescriptorSet,
        HandleKind::Pipeline,
        HandleKind::PipelineCache,
        HandleKind::CommandPool,
        HandleKind::QueryPool,
    ];
    let mut non_pairs = Vec::new();
    for i in 1..=300u64 {
        let k = kinds[(i as usize) % kinds.len()];
        let h = 0x9000 + i;
        let g_b = hm_base.alloc_non_dispatchable(k, h);
        let g_o = hm_opt.alloc_non_dispatchable(k, h);
        assert_ne!(g_o, 0);
        // Deduplication
        assert_eq!(hm_opt.alloc_non_dispatchable(k, h), g_o);
        assert_eq!(hm_base.alloc_non_dispatchable(k, h), g_b);
        assert_eq!(hm_opt.get_non_dispatchable(g_o, k), Some(h));
        assert_eq!(hm_base.get_non_dispatchable(g_b, k), Some(h));
        // Wrong kind rejected
        let wrong = kinds[((i as usize) + 1) % kinds.len()];
        assert_eq!(hm_opt.get_non_dispatchable(g_o, wrong), None);
        assert_eq!(hm_base.get_non_dispatchable(g_b, wrong), None);
        non_pairs.push((k, h, g_b, g_o));
    }
    for (idx, &(k, h, g_b, g_o)) in non_pairs.iter().enumerate() {
        if idx % 3 == 0 {
            assert_eq!(hm_opt.remove_non_dispatchable(g_o, k), Some(h));
            assert_eq!(hm_base.remove_non_dispatchable(g_b, k), Some(h));
            assert_eq!(hm_opt.get_non_dispatchable(g_o, k), None);
            assert_eq!(hm_base.get_non_dispatchable(g_b, k), None);
        }
    }
}

#[test]
fn parity_full_frame_dispatch_cmd_recording_sync_and_present() {
    let mut p_opt = new_test_process();
    let mut p_base = new_test_process();
    let mut base_vk = baseline::BaselineTranslator::default();
    let mut base_be = baseline::BaselineBackend::default();
    let mut host_opt = BenchHost { now_ms: 1000, ..Default::default() };
    let mut host_base = BenchHost { now_ms: 1000, ..Default::default() };

    let scratch = process::STACK_TOP - 0x2000;
    let rsp = scratch + 0x1000;

    // Populate identical guest create-info structs in both processes.
    for cell in [&mut p_opt.cell, &mut p_base.cell] {
        cell.write_user(scratch + 0x00, b"VK_KHR_surface\0").unwrap();
        cell.write_user(scratch + 0x20, b"VK_KHR_win32_surface\0").unwrap();
        cell.write_user(scratch + 0x40, b"VK_KHR_swapchain\0").unwrap();
        cell.write_user(scratch + 0x60, b"VK_KHR_dynamic_rendering\0").unwrap();
        cell.write_user(scratch + 0x80, b"vkCmdDrawIndexed\0").unwrap();
        // Instance extensions array
        cell.write_user(scratch + 0x100, &(scratch + 0x00).to_le_bytes()).unwrap();
        cell.write_user(scratch + 0x108, &(scratch + 0x20).to_le_bytes()).unwrap();
        cell.write_user(scratch + 0x120 + 48, &2u32.to_le_bytes()).unwrap();
        cell.write_user(scratch + 0x120 + 56, &(scratch + 0x100).to_le_bytes()).unwrap();
        // Device extensions array
        cell.write_user(scratch + 0x180, &(scratch + 0x40).to_le_bytes()).unwrap();
        cell.write_user(scratch + 0x188, &(scratch + 0x60).to_le_bytes()).unwrap();
        cell.write_user(scratch + 0x1A0 + 40, &2u32.to_le_bytes()).unwrap();
        cell.write_user(scratch + 0x1A0 + 48, &(scratch + 0x180).to_le_bytes()).unwrap();
        // Phys dev count
        cell.write_user(scratch + 0x210, &1u32.to_le_bytes()).unwrap();
        // SexOS surface CI
        cell.write_user(scratch + 0x240 + 24, &777u64.to_le_bytes()).unwrap();
        // CmdBuf alloc info (count = 2)
        cell.write_user(scratch + 0x340 + 28, &2u32.to_le_bytes()).unwrap();
        // Fence CI (signaled = 1)
        cell.write_user(scratch + 0x380 + 16, &1u32.to_le_bytes()).unwrap();
    }

    let run_both = |p_o: &mut WinProcess,
                    h_o: &mut BenchHost,
                    p_b: &mut WinProcess,
                    vk_b: &mut baseline::BaselineTranslator,
                    be_b: &mut baseline::BaselineBackend,
                    h_b: &mut BenchHost,
                    name: &str,
                    ao: [u64; 4],
                    ab: [u64; 4]| {
        let id = entrypoint_id(name).unwrap();
        let ro = Regs { rcx: ao[0], rdx: ao[1], r8: ao[2], r9: ao[3], rsp, ..Regs::default() };
        let rb = Regs { rcx: ab[0], rdx: ab[1], r8: ab[2], r9: ab[3], rsp, ..Regs::default() };
        let r1 = dispatch(p_o, id, &ro, h_o);
        let r2 = baseline::dispatch(&mut p_b.cell, vk_b, be_b, id, &rb, h_b);
        assert_eq!(r1, r2, "return code mismatch on {name}");
        r1
    };

    // ProcAddr
    let va_o = run_both(
        &mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
        "vkGetInstanceProcAddr", [0, scratch + 0x80, 0, 0], [0, scratch + 0x80, 0, 0],
    );
    assert_eq!(va_o, entrypoint_va("vkCmdDrawIndexed").unwrap());

    // Instance -> Phys -> Device -> Queue
    let inst_out = scratch + 0x200;
    run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
        "vkCreateInstance", [scratch + 0x120, 0, inst_out, 0], [scratch + 0x120, 0, inst_out, 0]);
    let inst_o = read_u64_guest(&p_opt.cell, inst_out);
    let inst_b = read_u64_guest(&p_base.cell, inst_out);
    assert_eq!(inst_o, inst_b);

    let pd_out = scratch + 0x218;
    run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
        "vkEnumeratePhysicalDevices", [inst_o, scratch + 0x210, pd_out, 0], [inst_b, scratch + 0x210, pd_out, 0]);
    let pd_o = read_u64_guest(&p_opt.cell, pd_out);
    let pd_b = read_u64_guest(&p_base.cell, pd_out);

    let dev_out = scratch + 0x220;
    run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
        "vkCreateDevice", [pd_o, scratch + 0x1A0, 0, dev_out], [pd_b, scratch + 0x1A0, 0, dev_out]);
    let dev_o = read_u64_guest(&p_opt.cell, dev_out);
    let dev_b = read_u64_guest(&p_base.cell, dev_out);

    let q_out = scratch + 0x228;
    run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
        "vkGetDeviceQueue", [dev_o, 0, 0, q_out], [dev_b, 0, 0, q_out]);
    let q_o = read_u64_guest(&p_opt.cell, q_out);
    let q_b = read_u64_guest(&p_base.cell, q_out);

    // Surface + Swapchain
    let surf_out = scratch + 0x280;
    run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
        "vkCreateSexosSurfaceSEX", [inst_o, scratch + 0x240, 0, surf_out], [inst_b, scratch + 0x240, 0, surf_out]);
    let surf_o = read_u64_guest(&p_opt.cell, surf_out);
    let surf_b = read_u64_guest(&p_base.cell, surf_out);

    let sc_ci = scratch + 0x290;
    for (cell, surf) in [(&mut p_opt.cell, surf_o), (&mut p_base.cell, surf_b)] {
        cell.write_user(sc_ci + 24, &surf.to_le_bytes()).unwrap();
        cell.write_user(sc_ci + 32, &3u32.to_le_bytes()).unwrap();
        cell.write_user(sc_ci + 36, &VK_FORMAT_B8G8R8A8_UNORM.to_le_bytes()).unwrap();
        cell.write_user(sc_ci + 44, &1920u32.to_le_bytes()).unwrap();
        cell.write_user(sc_ci + 48, &1080u32.to_le_bytes()).unwrap();
        cell.write_user(sc_ci + 96, &VK_PRESENT_MODE_MAILBOX_KHR.to_le_bytes()).unwrap();
    }
    let sc_out = scratch + 0x320;
    run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
        "vkCreateSwapchainKHR", [dev_o, sc_ci, 0, sc_out], [dev_b, sc_ci, 0, sc_out]);
    let sc_o = read_u64_guest(&p_opt.cell, sc_out);
    let sc_b = read_u64_guest(&p_base.cell, sc_out);

    // Command buffers, Buffer + BDA, Fence, Semaphore
    let cmds_out = scratch + 0x360;
    run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
        "vkAllocateCommandBuffers", [dev_o, scratch + 0x340, cmds_out, 0], [dev_b, scratch + 0x340, cmds_out, 0]);
    let cmd0_o = read_u64_guest(&p_opt.cell, cmds_out);
    let cmd0_b = read_u64_guest(&p_base.cell, cmds_out);
    let cmd1_o = read_u64_guest(&p_opt.cell, cmds_out + 8);
    let cmd1_b = read_u64_guest(&p_base.cell, cmds_out + 8);

    let buf_out = scratch + 0x370;
    run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
        "vkCreateBuffer", [dev_o, 0, 0, buf_out], [dev_b, 0, 0, buf_out]);
    let buf_o = read_u64_guest(&p_opt.cell, buf_out);
    let buf_b = read_u64_guest(&p_base.cell, buf_out);
    let bda_info = scratch + 0x3A0;
    p_opt.cell.write_user(bda_info + 16, &buf_o.to_le_bytes()).unwrap();
    p_base.cell.write_user(bda_info + 16, &buf_b.to_le_bytes()).unwrap();
    let bda_val = run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
        "vkGetBufferDeviceAddress", [dev_o, bda_info, 0, 0], [dev_b, bda_info, 0, 0]);
    assert!(bda_val >= 0x8000_0000_0000);

    let fence_out = scratch + 0x3C0;
    run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
        "vkCreateFence", [dev_o, scratch + 0x380, 0, fence_out], [dev_b, scratch + 0x380, 0, fence_out]);
    let fence_o = read_u64_guest(&p_opt.cell, fence_out);
    let fence_b = read_u64_guest(&p_base.cell, fence_out);
    assert_eq!(
        run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
            "vkGetFenceStatus", [dev_o, fence_o, 0, 0], [dev_b, fence_b, 0, 0]),
        VK_SUCCESS as u64
    );
    let fence_arr = scratch + 0x3D0;
    p_opt.cell.write_user(fence_arr, &fence_o.to_le_bytes()).unwrap();
    p_base.cell.write_user(fence_arr, &fence_b.to_le_bytes()).unwrap();
    run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
        "vkResetFences", [dev_o, 1, fence_arr, 0], [dev_b, 1, fence_arr, 0]);
    assert_eq!(
        run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
            "vkGetFenceStatus", [dev_o, fence_o, 0, 0], [dev_b, fence_b, 0, 0]),
        VK_NOT_READY as u64
    );

    let sem_out = scratch + 0x3E0;
    run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
        "vkCreateSemaphore", [dev_o, 0, 0, sem_out], [dev_b, 0, 0, sem_out]);
    let sem_o = read_u64_guest(&p_opt.cell, sem_out);
    let sem_b = read_u64_guest(&p_base.cell, sem_out);

    // Record 20 frames of mixed commands + sync + acquire + present and verify 100% state parity!
    let sig_info = scratch + 0x400;
    let sem_val_out = scratch + 0x420;
    let acq_info = scratch + 0x440;
    let img_idx_out = scratch + 0x480;
    let sc_arr = scratch + 0x490;
    let res_arr = scratch + 0x4A0;
    let present_info = scratch + 0x4C0;
    p_opt.cell.write_user(sc_arr, &sc_o.to_le_bytes()).unwrap();
    p_base.cell.write_user(sc_arr, &sc_b.to_le_bytes()).unwrap();
    for (cell, sc, sem, fnc) in [
        (&mut p_opt.cell, sc_o, sem_o, fence_o),
        (&mut p_base.cell, sc_b, sem_b, fence_b),
    ] {
        cell.write_user(acq_info + 16, &sc.to_le_bytes()).unwrap();
        cell.write_user(acq_info + 32, &sem.to_le_bytes()).unwrap();
        cell.write_user(acq_info + 40, &fnc.to_le_bytes()).unwrap();
        cell.write_user(present_info + 32, &1u32.to_le_bytes()).unwrap();
        cell.write_user(present_info + 40, &sc_arr.to_le_bytes()).unwrap();
        cell.write_user(present_info + 48, &img_idx_out.to_le_bytes()).unwrap();
        cell.write_user(present_info + 56, &res_arr.to_le_bytes()).unwrap();
    }

    for frame in 1..=20u64 {
        host_opt.now_ms += 10;
        host_base.now_ms += 10;
        let (co, cb) = if frame % 2 == 0 { (cmd0_o, cmd0_b) } else { (cmd1_o, cmd1_b) };
        run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
            "vkCmdBeginRendering", [co, 0, 0, 0], [cb, 0, 0, 0]);
        run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
            "vkCmdBindPipeline", [co, 0, 0x100 + frame, 0], [cb, 0, 0x100 + frame, 0]);
        run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
            "vkCmdSetViewport", [co, 0, 1, 0], [cb, 0, 1, 0]);
        run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
            "vkCmdDraw", [co, 3 * frame, 1, 0], [cb, 3 * frame, 1, 0]);
        run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
            "vkCmdDrawIndexed", [co, 36, 2, 0], [cb, 36, 2, 0]);
        run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
            "vkCmdDispatch", [co, 8, 8, 1], [cb, 8, 8, 1]);
        run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
            "vkCmdPipelineBarrier2", [co, 0, 0, 0], [cb, 0, 0, 0]);
        run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
            "vkCmdEndRendering", [co, 0, 0, 0], [cb, 0, 0, 0]);

        p_opt.cell.write_user(sig_info + 16, &sem_o.to_le_bytes()).unwrap();
        p_opt.cell.write_user(sig_info + 24, &(frame * 10).to_le_bytes()).unwrap();
        p_base.cell.write_user(sig_info + 16, &sem_b.to_le_bytes()).unwrap();
        p_base.cell.write_user(sig_info + 24, &(frame * 10).to_le_bytes()).unwrap();
        run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
            "vkSignalSemaphore", [dev_o, sig_info, 0, 0], [dev_b, sig_info, 0, 0]);
        run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
            "vkGetSemaphoreCounterValue", [dev_o, sem_o, sem_val_out, 0], [dev_b, sem_b, sem_val_out, 0]);
        assert_eq!(
            read_u64_guest(&p_opt.cell, sem_val_out),
            read_u64_guest(&p_base.cell, sem_val_out)
        );

        run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
            "vkAcquireNextImage2KHR", [dev_o, acq_info, img_idx_out, 0], [dev_b, acq_info, img_idx_out, 0]);
        assert_eq!(
            read_u32_guest(&p_opt.cell, img_idx_out),
            read_u32_guest(&p_base.cell, img_idx_out)
        );
        run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
            "vkQueueSubmit", [q_o, 1, 0, fence_o], [q_b, 1, 0, fence_b]);
        run_both(&mut p_opt, &mut host_opt, &mut p_base, &mut base_vk, &mut base_be, &mut host_base,
            "vkQueuePresentKHR", [q_o, present_info, 0, 0], [q_b, present_info, 0, 0]);
        assert_eq!(
            read_u32_guest(&p_opt.cell, res_arr),
            read_u32_guest(&p_base.cell, res_arr)
        );
    }

    assert_eq!(p_opt.vk.backend.cmd_log, base_be.cmd_log);
    assert_eq!(p_opt.vk.backend.submits, base_be.submits);
    assert_eq!(p_opt.vk.backend.presents, base_be.presents);
    assert_eq!(p_opt.vk.backend.telemetry(), base_be.telemetry());
    assert_eq!(host_opt.presents, host_base.presents);
    assert_eq!(host_opt.sleeps, host_base.sleeps);
}

// ============================================================================
// 2. Adversarial & Kintsugi Edge-Case Tests
// ============================================================================

#[test]
fn adversarial_stale_forged_and_cross_kind_handles() {
    let mut cell = Cell::new(Ram::new(4 << 20).unwrap()).unwrap();
    let mut mapped = false;
    let mut hm = HandleMap::default();

    // Unaligned, below-range, above-range, and zero dispatchable probes.
    for bogus in [0u64, 1, VK_HANDLE_VA - 16, VK_HANDLE_VA + 1, VK_HANDLE_VA + 8, VK_HANDLE_VA + 4 * PAGE, u64::MAX] {
        assert_eq!(hm.get_dispatchable(bogus, HandleKind::Device), None);
        assert_eq!(hm.remove_dispatchable(bogus, HandleKind::Device), None);
    }

    // Generational ABA rejection on non-dispatchable handle slot reuse.
    let g1 = hm.alloc_non_dispatchable(HandleKind::Buffer, 0xAAAA);
    assert_eq!(hm.get_non_dispatchable(g1, HandleKind::Buffer), Some(0xAAAA));
    assert_eq!(hm.remove_non_dispatchable(g1, HandleKind::Image), None); // cross-kind rejected
    assert_eq!(hm.remove_non_dispatchable(g1, HandleKind::Buffer), Some(0xAAAA));
    // Reallocate into the exact same slot -> new generation!
    let g2 = hm.alloc_non_dispatchable(HandleKind::Buffer, 0xBBBB);
    assert_ne!(g1, g2, "reused slot must carry incremented generation");
    assert_eq!(hm.get_non_dispatchable(g1, HandleKind::Buffer), None, "stale handle must be rejected");
    assert_eq!(hm.remove_non_dispatchable(g1, HandleKind::Buffer), None, "stale handle must not remove new owner");
    assert_eq!(hm.get_non_dispatchable(g2, HandleKind::Buffer), Some(0xBBBB));

    // Forged token with flipped kind bits or bad magic must fail.
    let forged_bad_magic = g2 ^ 0x0100_0000_0000_0000;
    assert_eq!(hm.get_non_dispatchable(forged_bad_magic, HandleKind::Buffer), None);
    let forged_bad_gen = g2 ^ (1u64 << 24);
    assert_eq!(hm.get_non_dispatchable(forged_bad_gen, HandleKind::Buffer), None);
    let forged_oob_slot = (g2 & !0x00FF_FFFF) | 0x00FF_FFFE;
    assert_eq!(hm.get_non_dispatchable(forged_oob_slot, HandleKind::Buffer), None);

    // Dispatchable slot recycling past the 1,024-slot page limit!
    for iter in 0..2500u64 {
        let h = 0x5000_0000 + iter;
        let g = hm
            .alloc_dispatchable(&mut cell, HandleKind::CommandBuffer, h, &mut mapped)
            .expect("recycled dispatchable slots must not exhaust past 1024");
        assert_eq!(hm.get_dispatchable(g, HandleKind::CommandBuffer), Some(h));
        assert_eq!(hm.remove_dispatchable(g, HandleKind::CommandBuffer), Some(h));
        assert_eq!(hm.get_dispatchable(g, HandleKind::CommandBuffer), None);
    }
}

#[test]
fn adversarial_cmd_buffer_descriptor_and_resource_lifecycle_storms() {
    let mut p = new_test_process();
    let mut host = BenchHost::default();
    let scratch = process::STACK_TOP - 0x2000;
    let rsp = scratch + 0x1000;

    // Setup instance -> phys -> device -> queue
    let inst_out = scratch + 0x10;
    p.cell.write_user(scratch + 0x20, &[0u8; 64]).unwrap();
    assert_eq!(call_opt(&mut p, &mut host, "vkCreateInstance", [scratch + 0x20, 0, inst_out, 0], rsp), 0);
    let g_inst = read_u64_guest(&p.cell, inst_out);
    let pd_cnt = scratch + 0x80;
    let pd_out = scratch + 0x88;
    p.cell.write_user(pd_cnt, &1u32.to_le_bytes()).unwrap();
    assert_eq!(call_opt(&mut p, &mut host, "vkEnumeratePhysicalDevices", [g_inst, pd_cnt, pd_out, 0], rsp), 0);
    let g_phys = read_u64_guest(&p.cell, pd_out);
    let dev_out = scratch + 0x90;
    assert_eq!(call_opt(&mut p, &mut host, "vkCreateDevice", [g_phys, 0, 0, dev_out], rsp), 0);
    let g_dev = read_u64_guest(&p.cell, dev_out);
    let q_out = scratch + 0x98;
    call_opt(&mut p, &mut host, "vkGetDeviceQueue", [g_dev, 0, 0, q_out], rsp);
    let g_q = read_u64_guest(&p.cell, q_out);

    // 1. Command-buffer allocate / record / submit / reset / free storm (1,500 > 1,024 slots!)
    let cb_ai = scratch + 0x100;
    let cb_out = scratch + 0x140;
    p.cell.write_user(cb_ai + 28, &4u32.to_le_bytes()).unwrap();
    for round in 0..375u32 {
        assert_eq!(call_opt(&mut p, &mut host, "vkAllocateCommandBuffers", [g_dev, cb_ai, cb_out, 0], rsp), 0);
        for slot in 0..4u64 {
            let g_cb = read_u64_guest(&p.cell, cb_out + slot * 8);
            assert_ne!(g_cb, 0);
            call_opt(&mut p, &mut host, "vkCmdBeginRendering", [g_cb, 0, 0, 0], rsp);
            call_opt(&mut p, &mut host, "vkCmdDraw", [g_cb, 3, 1, 0], rsp);
            call_opt(&mut p, &mut host, "vkCmdEndRendering", [g_cb, 0, 0, 0], rsp);
            assert_eq!(call_opt(&mut p, &mut host, "vkQueueSubmit", [g_q, 1, 0, 0], rsp), 0);
            if round % 2 == 0 {
                // Verify reset clears recorded commands without destroying the handle.
                assert_eq!(call_opt(&mut p, &mut host, "vkResetCommandBuffer", [g_cb, 0, 0, 0], rsp), 0);
                let h_cb = p.vk.translator.handles.get_dispatchable(g_cb, HandleKind::CommandBuffer).unwrap();
                assert!(p.vk.backend.cmd_log.get(&h_cb).is_some_and(|v| v.is_empty()));
            }
        }
        assert_eq!(call_opt(&mut p, &mut host, "vkFreeCommandBuffers", [g_dev, 0, 4, cb_out], rsp), 0);
        // Stale cmd buffer must be ignored after free.
        let freed_cb = read_u64_guest(&p.cell, cb_out);
        assert_eq!(p.vk.translator.handles.get_dispatchable(freed_cb, HandleKind::CommandBuffer), None);
        call_opt(&mut p, &mut host, "vkCmdDraw", [freed_cb, 99, 1, 0], rsp);
    }
    assert!(p.vk.backend.cmd_log.is_empty(), "all freed command buffers must be cleaned from cmd_log");

    // 2. Descriptor-set allocate / update / free storm (2,000 sets)
    let ds_ai = scratch + 0x200;
    let ds_out = scratch + 0x240;
    p.cell.write_user(ds_ai + 24, &8u32.to_le_bytes()).unwrap();
    let mut prev_first = 0u64;
    for _ in 0..250 {
        assert_eq!(call_opt(&mut p, &mut host, "vkAllocateDescriptorSets", [g_dev, ds_ai, ds_out, 0], rsp), 0);
        let first = read_u64_guest(&p.cell, ds_out);
        assert_ne!(first, 0);
        if prev_first != 0 {
            assert_ne!(first, prev_first, "reused descriptor-set slot must bump generation");
            assert_eq!(
                p.vk.translator.handles.get_non_dispatchable(prev_first, HandleKind::DescriptorSet),
                None
            );
        }
        prev_first = first;
        assert_eq!(call_opt(&mut p, &mut host, "vkUpdateDescriptorSets", [g_dev, 4, 0, 0], rsp), 0);
        assert_eq!(call_opt(&mut p, &mut host, "vkFreeDescriptorSets", [g_dev, 0, 8, ds_out], rsp), 0);
    }

    // 3. Pipeline / Buffer / Image / Fence / Semaphore lifecycle churn
    let out_va = scratch + 0x300;
    let bda_info = scratch + 0x320;
    let pipe_out = scratch + 0x340;
    let sig_info = scratch + 0x380;
    for i in 0..200u64 {
        assert_eq!(call_opt(&mut p, &mut host, "vkCreateBuffer", [g_dev, 0, 0, out_va], rsp), 0);
        let buf = read_u64_guest(&p.cell, out_va);
        p.cell.write_user(bda_info + 16, &buf.to_le_bytes()).unwrap();
        assert_ne!(call_opt(&mut p, &mut host, "vkGetBufferDeviceAddress", [g_dev, bda_info, 0, 0], rsp), 0);
        call_opt(&mut p, &mut host, "vkDestroyBuffer", [g_dev, buf, 0, 0], rsp);
        assert_eq!(call_opt(&mut p, &mut host, "vkGetBufferDeviceAddress", [g_dev, bda_info, 0, 0], rsp), 0);

        assert_eq!(call_opt(&mut p, &mut host, "vkCreateImage", [g_dev, 0, 0, out_va], rsp), 0);
        let img = read_u64_guest(&p.cell, out_va);
        call_opt(&mut p, &mut host, "vkDestroyImage", [g_dev, img, 0, 0], rsp);

        // CreateGraphicsPipelines uses stack arg 5 (out_va at rsp + 0x30).
        p.cell.write_user(rsp + 0x30, &pipe_out.to_le_bytes()).unwrap();
        assert_eq!(call_opt(&mut p, &mut host, "vkCreateGraphicsPipelines", [g_dev, 0, 2, 0], rsp), 0);
        let p0 = read_u64_guest(&p.cell, pipe_out);
        let p1 = read_u64_guest(&p.cell, pipe_out + 8);
        assert_ne!(p0, 0);
        assert_ne!(p1, 0);
        call_opt(&mut p, &mut host, "vkDestroyPipeline", [g_dev, p0, 0, 0], rsp);
        call_opt(&mut p, &mut host, "vkDestroyPipeline", [g_dev, p1, 0, 0], rsp);

        // Semaphore timeline u64::MAX saturation safety
        if i == 0 {
            assert_eq!(call_opt(&mut p, &mut host, "vkCreateSemaphore", [g_dev, 0, 0, out_va], rsp), 0);
            let sem = read_u64_guest(&p.cell, out_va);
            p.cell.write_user(sig_info + 16, &sem.to_le_bytes()).unwrap();
            p.cell.write_user(sig_info + 24, &u64::MAX.to_le_bytes()).unwrap();
            assert_eq!(call_opt(&mut p, &mut host, "vkSignalSemaphore", [g_dev, sig_info, 0, 0], rsp), 0);
            let h_sem = p.vk.translator.handles.get_non_dispatchable(sem, HandleKind::Semaphore).unwrap();
            // Submitting with u64::MAX timeline semaphore must saturate instead of panicking!
            assert_eq!(p.vk.backend.queue_submit(0, &[], 0, &[h_sem]), VK_SUCCESS);
            assert_eq!(p.vk.backend.semaphore_counter(h_sem), u64::MAX);
            call_opt(&mut p, &mut host, "vkDestroySemaphore", [g_dev, sem, 0, 0], rsp);
        }
    }
}

#[test]
fn adversarial_malformed_guest_pointers_overflows_and_oob_indices() {
    let mut p = new_test_process();
    let mut host = BenchHost::default();
    let scratch = process::STACK_TOP - 0x2000;
    let rsp = scratch + 0x1000;

    // 1. Out-of-bounds entry_id
    let r = dispatch(&mut p, u32::MAX, &Regs::default(), &mut host);
    assert_eq!(r, VK_ERROR_INITIALIZATION_FAILED as i64 as u64);

    // 2. u64::MAX / near-overflow guest pointers must NEVER panic in debug or release!
    let evil_ptrs = [0u64, u64::MAX, u64::MAX - 7, u64::MAX - 16, u64::MAX - 48, 0xDEAD_BEEF_CAFE_0000];
    for &bad in &evil_ptrs {
        // vkGetInstanceProcAddr with bad string ptr
        assert_eq!(call_opt(&mut p, &mut host, "vkGetInstanceProcAddr", [0, bad, 0, 0], rsp), 0);
        // vkCreateInstance with bad ci_va and bad inst_out -> must fail cleanly & not leak!
        let rc = call_opt(&mut p, &mut host, "vkCreateInstance", [bad, 0, bad, 0], rsp);
        assert_eq!(rc, VK_ERROR_OUT_OF_HOST_MEMORY as i64 as u64);
        // Struct-offset entrypoints with near-u64::MAX pointers
        let _ = call_opt(&mut p, &mut host, "vkGetPhysicalDeviceFeatures2", [0, bad, 0, 0], rsp);
        let _ = call_opt(&mut p, &mut host, "vkGetPhysicalDeviceMemoryProperties2", [0, bad, 0, 0], rsp);
        let _ = call_opt(&mut p, &mut host, "vkGetPhysicalDeviceFormatProperties2", [0, 0, bad, 0], rsp);
        let _ = call_opt(&mut p, &mut host, "vkGetPhysicalDeviceImageFormatProperties2", [0, 0, bad, 0], rsp);
        let _ = call_opt(&mut p, &mut host, "vkGetBufferMemoryRequirements2", [0, 0, bad, 0], rsp);
        let _ = call_opt(&mut p, &mut host, "vkGetImageMemoryRequirements2", [0, 0, bad, 0], rsp);
        let _ = call_opt(&mut p, &mut host, "vkGetBufferDeviceAddress", [0, bad, 0, 0], rsp);
        let _ = call_opt(&mut p, &mut host, "vkSignalSemaphore", [0, bad, 0, 0], rsp);
        let _ = call_opt(&mut p, &mut host, "vkResetFences", [0, 64, bad, 0], rsp);
        let _ = call_opt(&mut p, &mut host, "vkFreeCommandBuffers", [0, 0, 64, bad], rsp);
        let _ = call_opt(&mut p, &mut host, "vkFreeDescriptorSets", [0, 0, 64, bad], rsp);
        let _ = call_opt(&mut p, &mut host, "vkEnumerateInstanceExtensionProperties", [0, bad, bad, 0], rsp);
        // unix_call with bad args pointer
        let _ = unix_call(&mut p, 0, bad, &mut host);
        let _ = unix_call(&mut p, 1, bad, &mut host);
        let _ = unix_call(&mut p, u32::MAX, bad, &mut host);
    }

    // 3. Cross-page C-string in vkGetInstanceProcAddr (starts 4 bytes before page end!)
    let page_va = 0x0000_0000_3000_0000u64;
    p.cell.map(page_va, 2, Access::USER_RW).unwrap();
    let cross_va = page_va + PAGE - 4;
    p.cell.write_user(cross_va, b"vkQueuePresentKHR\0").unwrap();
    assert_eq!(
        call_opt(&mut p, &mut host, "vkGetInstanceProcAddr", [0, cross_va, 0, 0], rsp),
        entrypoint_va("vkQueuePresentKHR").unwrap()
    );
    // Unterminated string at end of last mapped page must return 0 without panicking.
    let tail_va = page_va + 2 * PAGE - 4;
    p.cell.write_user(tail_va, b"vkCm").unwrap();
    assert_eq!(call_opt(&mut p, &mut host, "vkGetInstanceProcAddr", [0, tail_va, 0, 0], rsp), 0);

    // 4. Out-of-bounds image index in vkQueuePresentKHR must return VK_ERROR_OUT_OF_DATE_KHR.
    let inst_out = scratch + 0x10;
    p.cell.write_user(scratch + 0x20, &[0u8; 64]).unwrap();
    assert_eq!(call_opt(&mut p, &mut host, "vkCreateInstance", [scratch + 0x20, 0, inst_out, 0], rsp), 0);
    let g_inst = read_u64_guest(&p.cell, inst_out);
    let pd_cnt = scratch + 0x80;
    let pd_out = scratch + 0x88;
    p.cell.write_user(pd_cnt, &1u32.to_le_bytes()).unwrap();
    assert_eq!(call_opt(&mut p, &mut host, "vkEnumeratePhysicalDevices", [g_inst, pd_cnt, pd_out, 0], rsp), 0);
    let g_phys = read_u64_guest(&p.cell, pd_out);
    let dev_out = scratch + 0x90;
    assert_eq!(call_opt(&mut p, &mut host, "vkCreateDevice", [g_phys, 0, 0, dev_out], rsp), 0);
    let g_dev = read_u64_guest(&p.cell, dev_out);
    let q_out = scratch + 0x98;
    call_opt(&mut p, &mut host, "vkGetDeviceQueue", [g_dev, 0, 0, q_out], rsp);
    let g_q = read_u64_guest(&p.cell, q_out);

    let sex_ci = scratch + 0xA0;
    p.cell.write_user(sex_ci + 24, &55u64.to_le_bytes()).unwrap();
    let surf_out = scratch + 0xE0;
    assert_eq!(call_opt(&mut p, &mut host, "vkCreateSexosSurfaceSEX", [g_inst, sex_ci, 0, surf_out], rsp), 0);
    let g_surf = read_u64_guest(&p.cell, surf_out);

    let sc_ci = scratch + 0x100;
    p.cell.write_user(sc_ci + 24, &g_surf.to_le_bytes()).unwrap();
    p.cell.write_user(sc_ci + 32, &3u32.to_le_bytes()).unwrap();
    p.cell.write_user(sc_ci + 44, &800u32.to_le_bytes()).unwrap();
    p.cell.write_user(sc_ci + 48, &600u32.to_le_bytes()).unwrap();
    let sc_out = scratch + 0x180;
    assert_eq!(call_opt(&mut p, &mut host, "vkCreateSwapchainKHR", [g_dev, sc_ci, 0, sc_out], rsp), 0);
    let g_sc = read_u64_guest(&p.cell, sc_out);

    let sc_arr = scratch + 0x200;
    let idx_arr = scratch + 0x210;
    let pi = scratch + 0x220;
    p.cell.write_user(sc_arr, &g_sc.to_le_bytes()).unwrap();
    p.cell.write_user(idx_arr, &99u32.to_le_bytes()).unwrap(); // OOB: swapchain only has 3 images!
    p.cell.write_user(pi + 32, &1u32.to_le_bytes()).unwrap();
    p.cell.write_user(pi + 40, &sc_arr.to_le_bytes()).unwrap();
    p.cell.write_user(pi + 48, &idx_arr.to_le_bytes()).unwrap();
    let rc = call_opt(&mut p, &mut host, "vkQueuePresentKHR", [g_q, pi, 0, 0], rsp);
    assert_eq!(rc, VK_ERROR_OUT_OF_DATE_KHR as i64 as u64);
    assert!(host.presents.is_empty(), "OOB imageIndex must not present");
}

// ============================================================================
// 3. Paired Baseline vs Optimized Microbenchmarks (Median of Trials)
// ============================================================================

fn median_ns(mut samples: Vec<u128>) -> f64 {
    samples.sort_unstable();
    let mid = samples.len() / 2;
    if samples.len() % 2 == 1 {
        samples[mid] as f64
    } else {
        (samples[mid - 1] + samples[mid]) as f64 / 2.0
    }
}

fn bench_pair<F1, F2>(trials: usize, mut base_fn: F1, mut opt_fn: F2) -> (f64, f64, f64)
where
    F1: FnMut() -> u64,
    F2: FnMut() -> u64,
{
    let mut base_ns = Vec::with_capacity(trials);
    let mut opt_ns = Vec::with_capacity(trials);
    // Warmup + parity check
    let b0 = base_fn();
    let o0 = opt_fn();
    assert_eq!(b0, o0, "benchmark parity mismatch: baseline={b0} opt={o0}");

    for t in 0..trials {
        if t % 2 == 0 {
            let t0 = Instant::now();
            let b = black_box(base_fn());
            base_ns.push(t0.elapsed().as_nanos());
            let t1 = Instant::now();
            let o = black_box(opt_fn());
            opt_ns.push(t1.elapsed().as_nanos());
            assert_eq!(b, o);
        } else {
            let t1 = Instant::now();
            let o = black_box(opt_fn());
            opt_ns.push(t1.elapsed().as_nanos());
            let t0 = Instant::now();
            let b = black_box(base_fn());
            base_ns.push(t0.elapsed().as_nanos());
            assert_eq!(b, o);
        }
    }
    let bm = median_ns(base_ns);
    let om = median_ns(opt_ns);
    let speedup = bm / om.max(1.0);
    (bm, om, speedup)
}

#[test]
fn bench_winevulkan_hot_paths() {
    let is_debug = cfg!(debug_assertions);
    let trials = if is_debug { 3 } else { 9 };

    // 1. entrypoint_id lookup (all 179 entrypoints + misses)
    let ep_rounds = if is_debug { 10 } else { 500 };
    let queries: Vec<&str> = VK_ENTRYPOINTS
        .iter()
        .copied()
        .chain(["vkMissingFoo", "vkNotFoundBar", "vkCmdUnknownEXT"])
        .collect();
    let (b1, o1, s1) = bench_pair(
        trials,
        || {
            let mut acc = 0u64;
            for _ in 0..ep_rounds {
                for &q in &queries {
                    acc = acc.wrapping_add(baseline::entrypoint_id(black_box(q)).unwrap_or(999) as u64);
                }
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..ep_rounds {
                for &q in &queries {
                    acc = acc.wrapping_add(entrypoint_id(black_box(q)).unwrap_or(999) as u64);
                }
            }
            acc
        },
    );

    // 2. HandleMap hot-path lookup (dispatchable + non-dispatchable across 512 live handles)
    let mut c_b = Cell::new(Ram::new(4 << 20).unwrap()).unwrap();
    let mut c_o = Cell::new(Ram::new(4 << 20).unwrap()).unwrap();
    let mut mb = false;
    let mut mo = false;
    let mut hm_b = baseline::HandleMap::default();
    let mut hm_o = HandleMap::default();
    let mut disp_b = Vec::with_capacity(128);
    let mut disp_o = Vec::with_capacity(128);
    let mut non_b = Vec::with_capacity(384);
    let mut non_o = Vec::with_capacity(384);
    for i in 1..=128u64 {
        disp_b.push(hm_b.alloc_dispatchable(&mut c_b, HandleKind::CommandBuffer, 0x1000 + i, &mut mb).unwrap());
        disp_o.push(hm_o.alloc_dispatchable(&mut c_o, HandleKind::CommandBuffer, 0x1000 + i, &mut mo).unwrap());
    }
    for i in 1..=384u64 {
        non_b.push(hm_b.alloc_non_dispatchable(HandleKind::Buffer, 0x8000 + i));
        non_o.push(hm_o.alloc_non_dispatchable(HandleKind::Buffer, 0x8000 + i));
    }
    let hm_rounds = if is_debug { 20 } else { 1500 };
    let (b2, o2, s2) = bench_pair(
        trials,
        || {
            let mut acc = 0u64;
            for _ in 0..hm_rounds {
                for &g in &disp_b {
                    acc = acc.wrapping_add(hm_b.get_dispatchable(black_box(g), HandleKind::CommandBuffer).unwrap_or(0));
                }
                for &g in &non_b {
                    acc = acc.wrapping_add(hm_b.get_non_dispatchable(black_box(g), HandleKind::Buffer).unwrap_or(0));
                }
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..hm_rounds {
                for &g in &disp_o {
                    acc = acc.wrapping_add(hm_o.get_dispatchable(black_box(g), HandleKind::CommandBuffer).unwrap_or(0));
                }
                for &g in &non_o {
                    acc = acc.wrapping_add(hm_o.get_non_dispatchable(black_box(g), HandleKind::Buffer).unwrap_or(0));
                }
            }
            acc
        },
    );

    // 3. Non-dispatchable lifecycle churn (alloc + get + remove)
    let churn_n = if is_debug { 500u64 } else { 25_000u64 };
    let (b3, o3, s3) = bench_pair(
        trials,
        || {
            let mut m = baseline::HandleMap::default();
            let mut acc = 0u64;
            for i in 1..=churn_n {
                let g = m.alloc_non_dispatchable(HandleKind::DescriptorSet, i);
                acc = acc.wrapping_add(m.get_non_dispatchable(g, HandleKind::DescriptorSet).unwrap_or(0));
                acc = acc.wrapping_add(m.remove_non_dispatchable(g, HandleKind::DescriptorSet).unwrap_or(0));
            }
            acc
        },
        || {
            let mut m = HandleMap::default();
            let mut acc = 0u64;
            for i in 1..=churn_n {
                let g = m.alloc_non_dispatchable(HandleKind::DescriptorSet, i);
                acc = acc.wrapping_add(m.get_non_dispatchable(g, HandleKind::DescriptorSet).unwrap_or(0));
                acc = acc.wrapping_add(m.remove_non_dispatchable(g, HandleKind::DescriptorSet).unwrap_or(0));
            }
            acc
        },
    );

    // 4. Full dispatch() command-recording storm (vkCmdBeginRendering + vkCmdBindPipeline +
    //    vkCmdSetViewport + vkCmdDraw + vkCmdDrawIndexed + vkCmdEndRendering + vkQueueSubmit)
    let mut p_opt = new_test_process();
    let mut p_base = new_test_process();
    let mut vk_base = baseline::BaselineTranslator::default();
    let mut be_base = baseline::BaselineBackend::default();
    let mut h_opt = BenchHost { now_ms: 1000, ..Default::default() };
    let mut h_base = BenchHost { now_ms: 1000, ..Default::default() };
    let scratch = process::STACK_TOP - 0x2000;
    let rsp = scratch + 0x1000;

    // Setup identical instance/device/queue/swapchain/cmdbuf/fence/buffer/procname in both.
    let setup_pair = |p_o: &mut WinProcess,
                      h_o: &mut BenchHost,
                      p_b: &mut WinProcess,
                      vk_b: &mut baseline::BaselineTranslator,
                      be_b: &mut baseline::BaselineBackend,
                      h_b: &mut BenchHost| {
        for c in [&mut p_o.cell, &mut p_b.cell] {
            c.write_user(scratch + 0x20, &[0u8; 64]).unwrap();
            c.write_user(scratch + 0x80, &1u32.to_le_bytes()).unwrap();
            c.write_user(scratch + 0xB0 + 24, &55u64.to_le_bytes()).unwrap();
            c.write_user(scratch + 0x240 + 28, &1u32.to_le_bytes()).unwrap();
            c.write_user(scratch + 0x300, b"vkGetPhysicalDeviceWin32PresentationSupportKHR\0").unwrap();
        }
        let step = |p_o: &mut WinProcess, h_o: &mut BenchHost, p_b: &mut WinProcess, vk_b: &mut baseline::BaselineTranslator, be_b: &mut baseline::BaselineBackend, h_b: &mut BenchHost, name: &str, ao: [u64; 4], ab: [u64; 4]| {
            let id = entrypoint_id(name).unwrap();
            let ro = Regs { rcx: ao[0], rdx: ao[1], r8: ao[2], r9: ao[3], rsp, ..Regs::default() };
            let rb = Regs { rcx: ab[0], rdx: ab[1], r8: ab[2], r9: ab[3], rsp, ..Regs::default() };
            assert_eq!(dispatch(p_o, id, &ro, h_o), 0);
            assert_eq!(baseline::dispatch(&mut p_b.cell, vk_b, be_b, id, &rb, h_b), 0);
        };
        step(p_o, h_o, p_b, vk_b, be_b, h_b, "vkCreateInstance", [scratch + 0x20, 0, scratch + 0x70, 0], [scratch + 0x20, 0, scratch + 0x70, 0]);
        let (io, ib) = (read_u64_guest(&p_o.cell, scratch + 0x70), read_u64_guest(&p_b.cell, scratch + 0x70));
        step(p_o, h_o, p_b, vk_b, be_b, h_b, "vkEnumeratePhysicalDevices", [io, scratch + 0x80, scratch + 0x88, 0], [ib, scratch + 0x80, scratch + 0x88, 0]);
        let (po, pb) = (read_u64_guest(&p_o.cell, scratch + 0x88), read_u64_guest(&p_b.cell, scratch + 0x88));
        step(p_o, h_o, p_b, vk_b, be_b, h_b, "vkCreateDevice", [po, 0, 0, scratch + 0x90], [pb, 0, 0, scratch + 0x90]);
        let (do_, db) = (read_u64_guest(&p_o.cell, scratch + 0x90), read_u64_guest(&p_b.cell, scratch + 0x90));
        step(p_o, h_o, p_b, vk_b, be_b, h_b, "vkGetDeviceQueue", [do_, 0, 0, scratch + 0x98], [db, 0, 0, scratch + 0x98]);
        let (qo, qb) = (read_u64_guest(&p_o.cell, scratch + 0x98), read_u64_guest(&p_b.cell, scratch + 0x98));
        step(p_o, h_o, p_b, vk_b, be_b, h_b, "vkCreateSexosSurfaceSEX", [io, scratch + 0xB0, 0, scratch + 0xF0], [ib, scratch + 0xB0, 0, scratch + 0xF0]);
        let (so, sb) = (read_u64_guest(&p_o.cell, scratch + 0xF0), read_u64_guest(&p_b.cell, scratch + 0xF0));
        for (c, s) in [(&mut p_o.cell, so), (&mut p_b.cell, sb)] {
            c.write_user(scratch + 0x100 + 24, &s.to_le_bytes()).unwrap();
            c.write_user(scratch + 0x100 + 32, &3u32.to_le_bytes()).unwrap();
            c.write_user(scratch + 0x100 + 44, &1920u32.to_le_bytes()).unwrap();
            c.write_user(scratch + 0x100 + 48, &1080u32.to_le_bytes()).unwrap();
            c.write_user(scratch + 0x100 + 96, &VK_PRESENT_MODE_MAILBOX_KHR.to_le_bytes()).unwrap();
        }
        step(p_o, h_o, p_b, vk_b, be_b, h_b, "vkCreateSwapchainKHR", [do_, scratch + 0x100, 0, scratch + 0x180], [db, scratch + 0x100, 0, scratch + 0x180]);
        let (sco, scb) = (read_u64_guest(&p_o.cell, scratch + 0x180), read_u64_guest(&p_b.cell, scratch + 0x180));
        step(p_o, h_o, p_b, vk_b, be_b, h_b, "vkAllocateCommandBuffers", [do_, scratch + 0x240, scratch + 0x280, 0], [db, scratch + 0x240, scratch + 0x280, 0]);
        let (cbo, cbb) = (read_u64_guest(&p_o.cell, scratch + 0x280), read_u64_guest(&p_b.cell, scratch + 0x280));
        step(p_o, h_o, p_b, vk_b, be_b, h_b, "vkCreateFence", [do_, 0, 0, scratch + 0x288], [db, 0, 0, scratch + 0x288]);
        let (fo, fb) = (read_u64_guest(&p_o.cell, scratch + 0x288), read_u64_guest(&p_b.cell, scratch + 0x288));
        step(p_o, h_o, p_b, vk_b, be_b, h_b, "vkCreateBuffer", [do_, 0, 0, scratch + 0x290], [db, 0, 0, scratch + 0x290]);
        let (bufo, bufb) = (read_u64_guest(&p_o.cell, scratch + 0x290), read_u64_guest(&p_b.cell, scratch + 0x290));
        (do_, db, qo, qb, sco, scb, cbo, cbb, fo, fb, bufo, bufb)
    };

    let (dev_o, dev_b, q_o, q_b, sc_o, sc_b, cmd_o, cmd_b, fence_o, fence_b, buf_o, buf_b) =
        setup_pair(&mut p_opt, &mut h_opt, &mut p_base, &mut vk_base, &mut be_base, &mut h_base);

    let id_begin = entrypoint_id("vkCmdBeginRendering").unwrap();
    let id_bind = entrypoint_id("vkCmdBindPipeline").unwrap();
    let id_vp = entrypoint_id("vkCmdSetViewport").unwrap();
    let id_draw = entrypoint_id("vkCmdDraw").unwrap();
    let id_draw_idx = entrypoint_id("vkCmdDrawIndexed").unwrap();
    let id_end = entrypoint_id("vkCmdEndRendering").unwrap();
    let id_submit = entrypoint_id("vkQueueSubmit").unwrap();
    let id_gipa = entrypoint_id("vkGetInstanceProcAddr").unwrap();
    let id_acq2 = entrypoint_id("vkAcquireNextImage2KHR").unwrap();
    let id_pres = entrypoint_id("vkQueuePresentKHR").unwrap();
    let id_bda = entrypoint_id("vkGetBufferDeviceAddress").unwrap();
    let id_fstat = entrypoint_id("vkGetFenceStatus").unwrap();

    let cmd_draws = if is_debug { 200u64 } else { 15_000u64 };
    let (b4, o4, s4) = bench_pair(
        trials,
        || {
            be_base.cmd_log.clear();
            let mut acc = 0u64;
            let r_beg = Regs { rcx: cmd_b, rsp, ..Regs::default() };
            let r_bind = Regs { rcx: cmd_b, rdx: 0, r8: 42, rsp, ..Regs::default() };
            let r_vp = Regs { rcx: cmd_b, rdx: 0, r8: 1, rsp, ..Regs::default() };
            let r_draw = Regs { rcx: cmd_b, rdx: 36, r8: 1, rsp, ..Regs::default() };
            let r_end = Regs { rcx: cmd_b, rsp, ..Regs::default() };
            let r_sub = Regs { rcx: q_b, rdx: 1, r8: 0, r9: fence_b, rsp, ..Regs::default() };
            for _ in 0..cmd_draws {
                acc |= baseline::dispatch(&mut p_base.cell, &mut vk_base, &mut be_base, id_begin, &r_beg, &mut h_base);
                acc |= baseline::dispatch(&mut p_base.cell, &mut vk_base, &mut be_base, id_bind, &r_bind, &mut h_base);
                acc |= baseline::dispatch(&mut p_base.cell, &mut vk_base, &mut be_base, id_vp, &r_vp, &mut h_base);
                acc |= baseline::dispatch(&mut p_base.cell, &mut vk_base, &mut be_base, id_draw, &r_draw, &mut h_base);
                acc |= baseline::dispatch(&mut p_base.cell, &mut vk_base, &mut be_base, id_draw_idx, &r_draw, &mut h_base);
                acc |= baseline::dispatch(&mut p_base.cell, &mut vk_base, &mut be_base, id_end, &r_end, &mut h_base);
            }
            acc |= baseline::dispatch(&mut p_base.cell, &mut vk_base, &mut be_base, id_submit, &r_sub, &mut h_base);
            acc + be_base.cmd_log.values().map(|v| v.len() as u64).sum::<u64>()
        },
        || {
            p_opt.vk.backend.cmd_log.clear();
            let mut acc = 0u64;
            let r_beg = Regs { rcx: cmd_o, rsp, ..Regs::default() };
            let r_bind = Regs { rcx: cmd_o, rdx: 0, r8: 42, rsp, ..Regs::default() };
            let r_vp = Regs { rcx: cmd_o, rdx: 0, r8: 1, rsp, ..Regs::default() };
            let r_draw = Regs { rcx: cmd_o, rdx: 36, r8: 1, rsp, ..Regs::default() };
            let r_end = Regs { rcx: cmd_o, rsp, ..Regs::default() };
            let r_sub = Regs { rcx: q_o, rdx: 1, r8: 0, r9: fence_o, rsp, ..Regs::default() };
            for _ in 0..cmd_draws {
                acc |= dispatch(&mut p_opt, id_begin, &r_beg, &mut h_opt);
                acc |= dispatch(&mut p_opt, id_bind, &r_bind, &mut h_opt);
                acc |= dispatch(&mut p_opt, id_vp, &r_vp, &mut h_opt);
                acc |= dispatch(&mut p_opt, id_draw, &r_draw, &mut h_opt);
                acc |= dispatch(&mut p_opt, id_draw_idx, &r_draw, &mut h_opt);
                acc |= dispatch(&mut p_opt, id_end, &r_end, &mut h_opt);
            }
            acc |= dispatch(&mut p_opt, id_submit, &r_sub, &mut h_opt);
            acc + p_opt.vk.backend.cmd_log.values().map(|v| v.len() as u64).sum::<u64>()
        },
    );

    // 5. vkGetInstanceProcAddr (guest C-string read + entrypoint_id)
    let gipa_iters = if is_debug { 200 } else { 20_000 };
    let r_gipa = Regs { rcx: 0, rdx: scratch + 0x300, rsp, ..Regs::default() };
    let (b5, o5, s5) = bench_pair(
        trials,
        || {
            let mut acc = 0u64;
            for _ in 0..gipa_iters {
                acc = acc.wrapping_add(baseline::dispatch(
                    &mut p_base.cell, &mut vk_base, &mut be_base, id_gipa, &r_gipa, &mut h_base,
                ));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..gipa_iters {
                acc = acc.wrapping_add(dispatch(&mut p_opt, id_gipa, &r_gipa, &mut h_opt));
            }
            acc
        },
    );

    // 6. Frame Present + Sync + BDA loop (vkAcquireNextImage2KHR + vkGetBufferDeviceAddress +
    //    vkGetFenceStatus + vkQueuePresentKHR)
    let acq_info = scratch + 0x400;
    let img_idx_va = scratch + 0x440;
    let sc_arr = scratch + 0x450;
    let res_arr = scratch + 0x460;
    let pres_info = scratch + 0x480;
    let bda_info = scratch + 0x500;
    for (c, sc, buf) in [(&mut p_opt.cell, sc_o, buf_o), (&mut p_base.cell, sc_b, buf_b)] {
        c.write_user(acq_info + 16, &sc.to_le_bytes()).unwrap();
        c.write_user(sc_arr, &sc.to_le_bytes()).unwrap();
        c.write_user(pres_info + 32, &1u32.to_le_bytes()).unwrap();
        c.write_user(pres_info + 40, &sc_arr.to_le_bytes()).unwrap();
        c.write_user(pres_info + 48, &img_idx_va.to_le_bytes()).unwrap();
        c.write_user(pres_info + 56, &res_arr.to_le_bytes()).unwrap();
        c.write_user(bda_info + 16, &buf.to_le_bytes()).unwrap();
    }
    let pres_frames = if is_debug { 100 } else { 10_000 };
    let (b6, o6, s6) = bench_pair(
        trials,
        || {
            h_base.presents.clear();
            let mut acc = 0u64;
            let r_acq = Regs { rcx: dev_b, rdx: acq_info, r8: img_idx_va, rsp, ..Regs::default() };
            let r_bda = Regs { rcx: dev_b, rdx: bda_info, rsp, ..Regs::default() };
            let r_f = Regs { rcx: dev_b, rdx: fence_b, rsp, ..Regs::default() };
            let r_pr = Regs { rcx: q_b, rdx: pres_info, rsp, ..Regs::default() };
            for _ in 0..pres_frames {
                acc = acc.wrapping_add(baseline::dispatch(&mut p_base.cell, &mut vk_base, &mut be_base, id_acq2, &r_acq, &mut h_base));
                acc = acc.wrapping_add(baseline::dispatch(&mut p_base.cell, &mut vk_base, &mut be_base, id_bda, &r_bda, &mut h_base));
                acc = acc.wrapping_add(baseline::dispatch(&mut p_base.cell, &mut vk_base, &mut be_base, id_fstat, &r_f, &mut h_base));
                acc = acc.wrapping_add(baseline::dispatch(&mut p_base.cell, &mut vk_base, &mut be_base, id_pres, &r_pr, &mut h_base));
            }
            acc.wrapping_add(h_base.presents.len() as u64)
        },
        || {
            h_opt.presents.clear();
            let mut acc = 0u64;
            let r_acq = Regs { rcx: dev_o, rdx: acq_info, r8: img_idx_va, rsp, ..Regs::default() };
            let r_bda = Regs { rcx: dev_o, rdx: bda_info, rsp, ..Regs::default() };
            let r_f = Regs { rcx: dev_o, rdx: fence_o, rsp, ..Regs::default() };
            let r_pr = Regs { rcx: q_o, rdx: pres_info, rsp, ..Regs::default() };
            for _ in 0..pres_frames {
                acc = acc.wrapping_add(dispatch(&mut p_opt, id_acq2, &r_acq, &mut h_opt));
                acc = acc.wrapping_add(dispatch(&mut p_opt, id_bda, &r_bda, &mut h_opt));
                acc = acc.wrapping_add(dispatch(&mut p_opt, id_fstat, &r_f, &mut h_opt));
                acc = acc.wrapping_add(dispatch(&mut p_opt, id_pres, &r_pr, &mut h_opt));
            }
            acc.wrapping_add(h_opt.presents.len() as u64)
        },
    );

    // 7. build_winevulkan_dll PE32+ generation
    let dll_iters = if is_debug { 10 } else { 500 };
    let exports: Vec<(&str, u32)> = VK_ENTRYPOINTS.iter().enumerate().map(|(i, &n)| (n, i as u32)).collect();
    let (b7, o7, s7) = bench_pair(
        trials,
        || {
            let mut acc = 0u64;
            for _ in 0..dll_iters {
                let pe = baseline::build_trampoline_dll(0x1_8000_0000, "winevulkan.dll", cell::VK_CALL, &exports);
                acc = acc.wrapping_add(pe.len() as u64);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..dll_iters {
                let pe = build_winevulkan_dll();
                acc = acc.wrapping_add(pe.len() as u64);
            }
            acc
        },
    );

    let mode = if is_debug { "debug" } else { "release" };
    println!("\n=== sex-crossdress winevulkan benchmarks ({mode}, median of {trials} trials) ===");
    println!("{:<42} | {:>12} | {:>12} | {:>8}", "Benchmark", "Baseline us", "Opt us", "Speedup");
    println!("{:-<42}-+-{:-<12}-+-{:-<12}-+-{:-<8}", "", "", "", "");
    for (label, b, o, s) in [
        ("entrypoint_id (182 queries x N)", b1, o1, s1),
        ("HandleMap lookup (512 live handles x N)", b2, o2, s2),
        ("HandleMap lifecycle churn (alloc/get/rm)", b3, o3, s3),
        ("dispatch() vkCmd* recording storm (6xN)", b4, o4, s4),
        ("dispatch() vkGetInstanceProcAddr (cstr)", b5, o5, s5),
        ("dispatch() Acquire+BDA+Fence+Present", b6, o6, s6),
        ("build_winevulkan_dll() PE32+ emit", b7, o7, s7),
    ] {
        println!("{:<42} | {:>12.2} | {:>12.2} | {:>7.2}x", label, b / 1000.0, o / 1000.0, s);
    }

    // Sanity check unused import silence
    let _ = winevulkan::is_vulkan_dll("winevulkan.dll");
    let _ = SexosVulkanBackend::default();
}
