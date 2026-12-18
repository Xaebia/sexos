// SPDX-License-Identifier: GPL-3.0-only
//! `run bobbinscene`: Heavier 3D scene (>100k vertices, multi-mesh indexed + instanced
//! geometry, compute cull, `0xC797` AMPERE_A 3D vertex/fragment/depth pass, compute
//! post-process checksum) compiled on-device by Bobbin and submitted through Satin to
//! the NVK v3 GPU service on the RTX 3070.
#![no_std]
#![no_main]

extern crate alloc;

use alloc::vec;
use core::sync::atomic::{AtomicBool, Ordering};
use sex_bobbin::abi;
use sex_bobbin::scene::{build_heavy_scene, compile_scene_shaders, SceneVertex};
use sex_pdx::nvidia_gpu::{ring_v3 as ring, v3, GPU_PD, SWEEP_SLOT};
use sex_satin::dispatch::{self, Slots};
use sex_satin::graphics::{
    self, ColorTarget, CompareOp, CullMode, DepthTarget, FrontFace, IndexType, PrimitiveTopology,
    ShaderSlot, VertexAttr, Viewport,
};
use sex_satin::push::{self, Push};
use sex_satin::root::Root;

/// GPU VAS base inside `sex-gpu-nv`'s `VA_USABLE_START` (`[0x1_2000_0000, 1 << 38)`).
const BIND_VA: u64 = 0x1_2000_0000;
const SCENE_PAGES: u64 = 4096;
const SCENE_BYTES: u64 = SCENE_PAGES * 4096;

// Offsets inside the 16 MiB loan:
const PUSH_CULL_AT: u64 = 0x00_0000;
const PUSH_3D_AT: u64 = 0x01_0000;
const PUSH_POST_AT: u64 = 0x02_0000;
const PROG_CULL_AT: u64 = 0x03_0000;
const PROG_VS_AT: u64 = 0x03_4000;
const PROG_FS_AT: u64 = 0x03_8000;
const PROG_POST_AT: u64 = 0x03_c000;
const ROOT_CULL_AT: u64 = 0x04_0000;
const QMD_CULL_AT: u64 = 0x04_0400;
const ROOT_POST_AT: u64 = 0x04_1000;
const QMD_POST_AT: u64 = 0x04_1400;
const ROOT_3D_BASE: u64 = 0x04_2000; // 4 draws * 0x400 = 0x1000
const META_AT: u64 = 0x05_0000;
const VIS_AT: u64 = 0x05_1000;
const VIS_CNT_AT: u64 = 0x05_2000;
const CHK_AT: u64 = 0x05_3000;
const FENCE_AT: u64 = 0x05_4000;
const LOCAL_AT: u64 = 0x06_0000;
const LOCAL_BYTES: u64 = 0x1_0000;
const VB_AT: u64 = 0x10_0000; // ~2.5 MiB vertices
const IB_AT: u64 = 0x40_0000; // ~2.5 MiB indices
const COLOR_AT: u64 = 0x70_0000; // 640x480 RGBA8 = 1.2 MiB
const DEPTH_AT: u64 = 0x84_0000; // 640x480 Z32 = 1.2 MiB
const POST_AT: u64 = 0x98_0000; // 640x480 RGBA8 = 1.2 MiB

const WIDTH: u32 = 640;
const HEIGHT: u32 = 480;
const MAX_SM_COUNT: u32 = 40;
const QUEUE_3D_COMPUTE: u64 = v3::ENGINE_COPY | v3::ENGINE_3D | v3::ENGINE_COMPUTE;
const TIMEOUT_MS: u64 = 5000;

// 16 MiB compiler/scene heap arena for building >100k vertices + SPIR-V shaders cleanly.
const HEAP_BYTES: usize = 16 << 20;
static mut ARENA: [u8; HEAP_BYTES] = [0; HEAP_BYTES];

struct Lock(AtomicBool);
unsafe impl talc::lock_api::RawMutex for Lock {
    #[allow(clippy::declare_interior_mutable_const)]
    const INIT: Self = Lock(AtomicBool::new(false));
    type GuardMarker = talc::lock_api::GuardSend;
    fn lock(&self) {
        while !self.try_lock() {
            core::hint::spin_loop();
        }
    }
    fn try_lock(&self) -> bool {
        self.0.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok()
    }
    unsafe fn unlock(&self) {
        self.0.store(false, Ordering::Release);
    }
}

#[global_allocator]
static HEAP: talc::TalcLock<Lock, talc::source::Claim> =
    talc::TalcLock::new(unsafe { talc::source::Claim::array(&raw mut ARENA) });

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    sex_pdx::serial_record!("[bobbinscene.fatal] {}", info);
    sex_pdx::task_finish(1);
}

fn stop(step: &str, why: &str) -> ! {
    sex_pdx::serial_record!("[bobbinscene] stopped step={} reason={}", step, why);
    sex_pdx::task_finish(2);
}

fn must<T, E: core::fmt::Debug>(step: &str, r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(err) => {
            sex_pdx::serial_record!("[bobbinscene] failed step={} err={:?}", step, err);
            sex_pdx::task_finish(2);
        }
    }
}

fn call(c: v3::Call) -> Result<u64, &'static str> {
    let w = c.wire();
    let deadline = sex_pdx::get_ticks().saturating_add(TIMEOUT_MS);
    let mut cur = sex_pdx::ipc_recv::pdx_call_recv(SWEEP_SLOT, w.opcode, w.args[0], w.args[1], w.args[2])
        .map_err(|_| "no_route")?;
    loop {
        if let Some(m) = cur {
            if m.type_id == 1 && m.caller_pd == GPU_PD {
                return match m.arg0 {
                    v if !v3::is_error(v) => Ok(v),
                    v3::BUSY => Err("busy"),
                    v3::STALE => Err("stale"),
                    v3::LOST => Err("lost"),
                    v3::DENIED => Err("denied"),
                    v3::UNSUPPORTED => Err("unsupported"),
                    _ => Err("invalid"),
                };
            }
        }
        if sex_pdx::get_ticks() > deadline {
            return Err("timeout");
        }
        cur = sex_pdx::pdx_try_listen_raw(0);
        if cur.is_none() {
            sex_pdx::sys_yield();
        }
    }
}

fn push_records(ring_pg: *mut ring::Ring, records: &[ring::Record]) {
    unsafe {
        let tail = core::ptr::addr_of!((*ring_pg).tail).read_volatile();
        for (i, rec) in records.iter().enumerate() {
            core::ptr::addr_of_mut!((*ring_pg).records[(tail as usize + i) % ring::RECORDS]).write_volatile(*rec);
        }
        core::sync::atomic::fence(Ordering::Release);
        core::ptr::addr_of_mut!((*ring_pg).tail).write_volatile(tail.wrapping_add(records.len() as u32));
    }
    core::sync::atomic::fence(Ordering::SeqCst);
}

fn rec_bind(va: u64, object: u64, bytes: u64) -> ring::Record {
    ring::Record {
        op: ring::OP_BIND,
        flags: 0,
        w: [va, object, 0, bytes, 0, 0, 0],
    }
}

fn rec_exec(va: u64, bytes: u32) -> ring::Record {
    ring::Record {
        op: ring::OP_EXEC,
        flags: 0,
        w: [va, bytes as u64, 0, 0, 0, 0, 0],
    }
}

fn rec_seal(point: u64) -> ring::Record {
    ring::Record {
        op: ring::OP_SEAL,
        flags: 0,
        w: [point, 0, 0, 0, 0, 0, 0],
    }
}

unsafe fn write_bytes(base: *mut u8, off: u64, data: &[u8]) {
    core::ptr::copy_nonoverlapping(data.as_ptr(), base.add(off as usize), data.len());
}

unsafe fn write_u32s(base: *mut u8, off: u64, words: &[u32]) {
    let bytes = core::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4);
    write_bytes(base, off, bytes);
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    let scene = build_heavy_scene();
    let shaders = match compile_scene_shaders() {
        Ok(s) => s,
        Err(_) => stop("compile", "bobbin_err"),
    };
    sex_pdx::serial_record!(
        "[bobbinscene] compiled verts={} indices={} draws={} regs=({},{},{},{})",
        scene.total_effective_vertices,
        scene.indices.len(),
        scene.draws.len(),
        shaders.cull.regs,
        shaders.vertex.regs,
        shaders.fragment.regs,
        shaders.post.regs
    );

    let epoch = match call(v3::Call::Open) {
        Ok(e) => e,
        Err(why) => stop("open", why),
    };
    let ctx_bind = match call(v3::Call::CtxCreate { epoch, engines: v3::ENGINE_BIND }) {
        Ok(c) => c,
        Err(why) => stop("ctx_bind", why),
    };
    let ring_bind = match call(v3::Call::CtxPage { context: ctx_bind, which: v3::PAGE_RING }) {
        Ok(a) => a as *mut ring::Ring,
        Err(why) => stop("ring_bind", why),
    };
    let ctx = match call(v3::Call::CtxCreate { epoch, engines: QUEUE_3D_COMPUTE }) {
        Ok(c) => c,
        Err(why) => stop("ctx_create", why),
    };
    let ring_va = match call(v3::Call::CtxPage { context: ctx, which: v3::PAGE_RING }) {
        Ok(a) => a as *mut ring::Ring,
        Err(why) => stop("ring_page", why),
    };

    // Allocate, offer to GPU_PD, and pin the 16 MiB GPU scene buffer.
    let base = match sex_pdx::program_memory::grow(SCENE_PAGES) {
        Ok(m) if m.pages >= SCENE_PAGES => m.end() - SCENE_BYTES,
        _ => stop("grow", "oom"),
    };
    let loan_cpu = base as *mut u8;
    if let Err(status) = sex_pdx::dma_lend::offer(base, SCENE_BYTES) {
        sex_pdx::serial_record!("[bobbinscene] offer status={:#x}", status);
        stop("offer", "kernel");
    }
    let obj = match call(v3::Call::MemPin { epoch, address: base, pages: SCENE_PAGES }) {
        Ok(o) => o,
        Err(why) => stop("mem_pin", why),
    };

    let n_pixels = (WIDTH * HEIGHT) as usize;
    let bg_color = [0.06f32, 0.08, 0.14, 1.0];
    let mut bg_packed = 0u32;
    for (k, &c) in bg_color.iter().enumerate() {
        bg_packed |= ((c.clamp(0.0, 1.0) * 255.0 + 0.5) as u32) << (k * 8);
    }

    unsafe {
        let vbytes = core::slice::from_raw_parts(
            scene.vertices.as_ptr() as *const u8,
            scene.vertices.len() * core::mem::size_of::<SceneVertex>(),
        );
        write_bytes(loan_cpu, VB_AT, vbytes);
        write_u32s(loan_cpu, IB_AT, &scene.indices);
        let vs_prog = shaders.vertex.program_bytes_with_sph();
        let fs_prog = shaders.fragment.program_bytes_with_sph();
        write_bytes(loan_cpu, PROG_CULL_AT, &shaders.cull.bytes);
        write_bytes(loan_cpu, PROG_VS_AT, &vs_prog);
        write_bytes(loan_cpu, PROG_FS_AT, &fs_prog);
        write_bytes(loan_cpu, PROG_POST_AT, &shaders.post.bytes);

        let mut meta = vec![0u32; scene.draws.len() * 8];
        for (i, d) in scene.draws.iter().enumerate() {
            meta[i * 8] = d.aabb_center[0].to_bits();
            meta[i * 8 + 1] = d.aabb_center[1].to_bits();
            meta[i * 8 + 2] = d.aabb_center[2].to_bits();
            meta[i * 8 + 3] = d.aabb_radius.to_bits();
            meta[i * 8 + 4] = ((d.vertex_count * d.instance_count) as f32).to_bits();
        }
        write_u32s(loan_cpu, META_AT, &meta);
        write_u32s(loan_cpu, VIS_CNT_AT, &[0]);
        write_u32s(loan_cpu, CHK_AT, &[0, 0]);

        // Build Pass 1: Compute Cull
        let mut cull_root = Root::default();
        must("cull_root.set_buffer(0)", cull_root.set_buffer(0, BIND_VA + META_AT, (meta.len() * 4) as u32));
        must("cull_root.set_buffer(1)", cull_root.set_buffer(1, BIND_VA + VIS_AT, (scene.draws.len() * 4) as u32));
        must("cull_root.set_buffer(2)", cull_root.set_buffer(2, BIND_VA + VIS_CNT_AT, 4));
        must("cull_root.set_push", cull_root.set_push(0, &[scene.draws.len() as u32]));
        let mut pb1 = vec![0u32; 2048];
        let mut p1 = Push::new(&mut pb1);
        must(
            "cull.compute_setup",
            push::compute_setup(
                &mut p1,
                &push::ComputeSetup {
                    local_memory: BIND_VA + LOCAL_AT,
                    local_memory_bytes: LOCAL_BYTES,
                    local_per_tpc: 0,
                    max_sm_count: MAX_SM_COUNT,
                },
            ),
        );
        must(
            "cull.dispatch",
            dispatch::record(
                &mut p1,
                &shaders.cull,
                &mut cull_root,
                Slots {
                    program: BIND_VA + PROG_CULL_AT,
                    root: BIND_VA + ROOT_CULL_AT,
                    qmd: BIND_VA + QMD_CULL_AT,
                },
                [1, 1, 1],
                Some((BIND_VA + FENCE_AT, 1)),
            ),
        );
        write_u32s(loan_cpu, ROOT_CULL_AT, &cull_root.0);
        write_u32s(loan_cpu, PUSH_CULL_AT, p1.words());

        // Build Pass 2: 0xC797 AMPERE_A 3D Scene Render
        let mut pb3d = vec![0u32; 2048];
        let mut p3 = Push::new(&mut pb3d);
        must("3d.init", graphics::init(&mut p3));
        must(
            "3d.render_targets",
            graphics::set_render_targets(
                &mut p3,
                Some(&ColorTarget {
                    va: BIND_VA + COLOR_AT,
                    width: WIDTH,
                    height: HEIGHT,
                    pitch: WIDTH * 4,
                    format: graphics::RGBA8_UNORM,
                }),
                Some(&DepthTarget {
                    va: BIND_VA + DEPTH_AT,
                    width: WIDTH,
                    height: HEIGHT,
                    format: graphics::Z32_FLOAT,
                }),
            ),
        );
        must("3d.clear", graphics::clear_surface(&mut p3, WIDTH, HEIGHT, Some(bg_color), Some(1.0)));
        must(
            "3d.viewport",
            graphics::set_viewport_and_scissor(
                &mut p3,
                &Viewport { x: 0.0, y: 0.0, width: WIDTH as f32, height: HEIGHT as f32, min_depth: 0.0, max_depth: 1.0 },
            ),
        );
        must(
            "3d.raster",
            graphics::set_raster_depth_blend(
                &mut p3,
                true,
                true,
                CompareOp::Less,
                CullMode::Back,
                FrontFace::CounterClockwise,
                false,
            ),
        );
        must(
            "3d.vstream",
            graphics::set_vertex_stream(
                &mut p3,
                0,
                BIND_VA + VB_AT,
                vbytes.len() as u32,
                core::mem::size_of::<SceneVertex>() as u32,
                false,
            ),
        );
        must(
            "3d.vattrs",
            graphics::set_vertex_attributes(
                &mut p3,
                &[
                    VertexAttr { location: 0, stream: 0, offset: 0, components: 3 },
                    VertexAttr { location: 1, stream: 0, offset: 12, components: 3 },
                ],
            ),
        );
        must(
            "3d.ib",
            graphics::set_index_buffer(
                &mut p3,
                BIND_VA + IB_AT,
                (scene.indices.len() * 4) as u32,
                IndexType::U32,
            ),
        );
        must("3d.bind_vs", graphics::bind_shader(&mut p3, ShaderSlot::Vertex, BIND_VA + PROG_VS_AT, shaders.vertex.regs));
        must("3d.bind_fs", graphics::bind_shader(&mut p3, ShaderSlot::Fragment, BIND_VA + PROG_FS_AT, shaders.fragment.regs));
        for (i, draw) in scene.draws.iter().enumerate() {
            let mut r = Root::default();
            must(
                "3d.draw_push",
                r.set_push(
                    0,
                    &[
                        draw.offset_xyz[0].to_bits(),
                        draw.offset_xyz[1].to_bits(),
                        draw.offset_xyz[2].to_bits(),
                        draw.scale.to_bits(),
                        draw.base_color[0].to_bits(),
                        draw.base_color[1].to_bits(),
                        draw.base_color[2].to_bits(),
                        draw.base_color[3].to_bits(),
                        draw.instance_step_x.to_bits(),
                        1.45f32.to_bits(),
                        (1.45f32 * WIDTH as f32 / HEIGHT as f32).to_bits(),
                        0,
                        0.36f32.to_bits(),
                        0.80f32.to_bits(),
                        (-0.48f32).to_bits(),
                        draw.alpha_cutout.to_bits(),
                    ],
                ),
            );
            let r_va = BIND_VA + ROOT_3D_BASE + (i as u64) * (abi::ROOT_SIZE as u64);
            write_u32s(loan_cpu, ROOT_3D_BASE + (i as u64) * (abi::ROOT_SIZE as u64), &r.0);
            must("3d.bind_cb_vs", graphics::bind_root_cb(&mut p3, ShaderSlot::Vertex, r_va, abi::ROOT_SIZE));
            must("3d.bind_cb_fs", graphics::bind_root_cb(&mut p3, ShaderSlot::Fragment, r_va, abi::ROOT_SIZE));
            must(
                "3d.draw",
                graphics::draw_indexed(
                    &mut p3,
                    PrimitiveTopology::Triangles,
                    draw.first_index,
                    draw.index_count,
                    draw.vertex_offset,
                    draw.instance_count,
                    0,
                ),
            );
        }
        must("3d.fence", graphics::release_fence(&mut p3, BIND_VA + FENCE_AT, 2));
        write_u32s(loan_cpu, PUSH_3D_AT, p3.words());

        // Build Pass 3: Compute Post-Process + Checksum
        let mut post_root = Root::default();
        must("post_root.set_buffer(0)", post_root.set_buffer(0, BIND_VA + COLOR_AT, (n_pixels * 4) as u32));
        must("post_root.set_buffer(1)", post_root.set_buffer(1, BIND_VA + POST_AT, (n_pixels * 4) as u32));
        must("post_root.set_buffer(2)", post_root.set_buffer(2, BIND_VA + CHK_AT, 8));
        must("post_root.set_push", post_root.set_push(0, &[n_pixels as u32, bg_packed]));
        let mut pb_post = vec![0u32; 1024];
        let mut pp = Push::new(&mut pb_post);
        must(
            "post.dispatch",
            dispatch::record(
                &mut pp,
                &shaders.post,
                &mut post_root,
                Slots {
                    program: BIND_VA + PROG_POST_AT,
                    root: BIND_VA + ROOT_POST_AT,
                    qmd: BIND_VA + QMD_POST_AT,
                },
                [(n_pixels as u32).div_ceil(32), 1, 1],
                Some((BIND_VA + FENCE_AT, 3)),
            ),
        );
        write_u32s(loan_cpu, ROOT_POST_AT, &post_root.0);
        write_u32s(loan_cpu, PUSH_POST_AT, pp.words());

        // Submit BIND on ENGINE_BIND, then 3 EXECs + SEAL on QUEUE_3D_COMPUTE
        push_records(ring_bind, &[rec_bind(BIND_VA, obj, SCENE_BYTES), rec_seal(1)]);
        if let Err(why) = call(v3::Call::Kick { context: ctx_bind }) {
            stop("kick_bind", why);
        }
        loop {
            match call(v3::Call::WaitPoint { context: ctx_bind, point: 1 }) {
                Ok(v3::WAIT_DONE) => break,
                Ok(v3::WAIT_AGAIN) => continue,
                Ok(_) => stop("wait_bind", "unexpected"),
                Err(why) => stop("wait_bind", why),
            }
        }

        push_records(
            ring_va,
            &[
                rec_exec(BIND_VA + PUSH_CULL_AT, (p1.len() * 4) as u32),
                rec_exec(BIND_VA + PUSH_3D_AT, (p3.len() * 4) as u32),
                rec_exec(BIND_VA + PUSH_POST_AT, (pp.len() * 4) as u32),
                rec_seal(1),
            ],
        );

        if let Err(why) = call(v3::Call::Kick { context: ctx }) {
            stop("kick", why);
        }
        loop {
            match call(v3::Call::WaitPoint { context: ctx, point: 1 }) {
                Ok(v3::WAIT_DONE) => break,
                Ok(v3::WAIT_AGAIN) => continue,
                Ok(_) => stop("wait", "unexpected"),
                Err(why) => stop("wait", why),
            }
        }

        let vis_verts = core::ptr::read_volatile(loan_cpu.add(VIS_CNT_AT as usize) as *const u32);
        let checksum = core::ptr::read_volatile(loan_cpu.add(CHK_AT as usize) as *const u32);
        let fg_pixels = core::ptr::read_volatile(loan_cpu.add(CHK_AT as usize + 4) as *const u32);
        sex_pdx::serial_record!(
            "[bobbinscene] done vis_verts={} fg_pixels={} checksum={:#010x}",
            vis_verts,
            fg_pixels,
            checksum
        );
        if vis_verts == 0 || fg_pixels == 0 || checksum == 0 {
            stop("verify", "zero_output");
        }
    }

    must("mem_unpin", call(v3::Call::MemUnpin { epoch, object: obj }));
    must("ctx_destroy", call(v3::Call::CtxDestroy { context: ctx }));
    must("ctx_bind_destroy", call(v3::Call::CtxDestroy { context: ctx_bind }));
    must("close", call(v3::Call::Close { epoch }));
    sex_pdx::task_finish(0);
}
