// SPDX-License-Identifier: GPL-3.0-only
//! `run bobbinscene`: Reference heavier 3D scene builder (>100k vertices, multi-mesh
//! indexed + instanced geometry), RDNA 3.5 (`gfx1151`) SPIR-V shader compilation,
//! and Satin `0xC797` (`AMPERE_A`) + `0x80` Ampere SPH pushbuffer encoder.
//!
//! Per the 2026-12-18 architectural decision, live RTX 3D renders via Mesa NVK
//! (`claude/rtx-zebra-run-x17`), while Bobbin SM86 graphics ops (`ALD`/`AST`/`KIL`)
//! stay reference-only until verified against `ptxas`/`nvdisasm 13.5`. Accordingly,
//! this binary constructs and verifies the full >100k-vertex scene, `gfx1151`
//! shaders, `Sph`, `Root`/`ExtRoot`, and `0xC797` pushbuffer in memory without
//! submitting un-oracled SM86 3D SASS to RTX hardware.
#![no_std]
#![no_main]

extern crate alloc;

use alloc::vec;
use core::sync::atomic::{AtomicBool, Ordering};
use sex_bobbin::abi;
use sex_bobbin::scene::{build_heavy_scene, compile_scene_shaders_gfx1151, SceneVertex};
use sex_bobbin::sph::{
    Sph, SHADER_TYPE_PIXEL, SHADER_TYPE_VERTEX, SPH_TYPE_PS, SPH_TYPE_VTG, SPH_VERSION_AMPERE,
};
use sex_satin::graphics::{
    self, ColorTarget, CompareOp, CullMode, DepthTarget, FrontFace, IndexType, PrimitiveTopology,
    ShaderSlot, VertexAttr, Viewport,
};
use sex_satin::push::Push;
use sex_satin::root::{ExtRoot, Root};

/// GPU VAS base inside `sex-gpu-nv`'s `VA_USABLE_START` (`[0x1_2000_0000, 1 << 38)`).
const BIND_VA: u64 = 0x1_2000_0000;
const PROG_VS_AT: u64 = 0x03_4000;
const PROG_FS_AT: u64 = 0x03_8000;
const ROOT_3D_BASE: u64 = 0x04_2000;
const EXT_ROOT_AT: u64 = 0x04_4000;
const FENCE_AT: u64 = 0x05_4000;
const VB_AT: u64 = 0x10_0000;
const IB_AT: u64 = 0x40_0000;
const COLOR_AT: u64 = 0x70_0000;
const DEPTH_AT: u64 = 0x84_0000;

const WIDTH: u32 = 640;
const HEIGHT: u32 = 480;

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

fn must<T, E: core::fmt::Debug>(step: &str, r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(err) => {
            sex_pdx::serial_record!("[bobbinscene] failed step={} err={:?}", step, err);
            sex_pdx::task_finish(2);
        }
    }
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    let scene = build_heavy_scene();
    if scene.total_effective_vertices <= 100_000 {
        sex_pdx::serial_record!("[bobbinscene] insufficient verts={}", scene.total_effective_vertices);
        sex_pdx::task_finish(2);
    }

    let shaders = must("compile_gfx1151", compile_scene_shaders_gfx1151());
    let vs_sph = Sph::vertex(40, 2, 0b11, true, true, true, false);
    let fs_sph = Sph::fragment(0, 2, 1, true, true, true, false);
    if vs_sph.get_bits(4, 0) != SPH_TYPE_VTG
        || vs_sph.get_bits(9, 5) != SPH_VERSION_AMPERE
        || vs_sph.get_bits(13, 10) != SHADER_TYPE_VERTEX
        || fs_sph.get_bits(4, 0) != SPH_TYPE_PS
        || fs_sph.get_bits(9, 5) != SPH_VERSION_AMPERE
        || fs_sph.get_bits(13, 10) != SHADER_TYPE_PIXEL
    {
        sex_pdx::serial_record!("[bobbinscene] invalid sph header");
        sex_pdx::task_finish(2);
    }

    let mut ext = ExtRoot::default();
    must("ext.set_image", ext.set_image(0, BIND_VA + COLOR_AT, WIDTH as u16, HEIGHT as u16, WIDTH * 4, 1));
    let mut pb3d = vec![0u32; 4096];
    let mut p3 = Push::new(&mut pb3d);
    let bg_color = [0.06f32, 0.08, 0.14, 1.0];
    let vb_bytes = (scene.vertices.len() * core::mem::size_of::<SceneVertex>()) as u32;
    let ib_bytes = (scene.indices.len() * 4) as u32;

    must("3d.init", graphics::init(&mut p3));
    must("3d.upload_vs_sph", graphics::upload_graphics_program(&mut p3, BIND_VA + PROG_VS_AT, &vs_sph, &[0u8; 16]));
    must("3d.upload_fs_sph", graphics::upload_graphics_program(&mut p3, BIND_VA + PROG_FS_AT, &fs_sph, &[0u8; 16]));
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
            vb_bytes,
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
        graphics::set_index_buffer(&mut p3, BIND_VA + IB_AT, ib_bytes, IndexType::U32),
    );
    must("3d.bind_vs", graphics::bind_shader(&mut p3, ShaderSlot::Vertex, BIND_VA + PROG_VS_AT, 24));
    must("3d.bind_fs", graphics::bind_shader(&mut p3, ShaderSlot::Fragment, BIND_VA + PROG_FS_AT, 24));

    let mut root_checksum = 0u32;
    for (i, draw) in scene.draws.iter().enumerate() {
        let mut r = Root::default();
        must("3d.set_ext_table", r.set_ext_table(BIND_VA + EXT_ROOT_AT));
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
        for &w in &r.0 {
            root_checksum = root_checksum.wrapping_add(w);
        }
        let r_va = BIND_VA + ROOT_3D_BASE + (i as u64) * (abi::ROOT_SIZE as u64);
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
    must("3d.fence", graphics::release_fence(&mut p3, BIND_VA + FENCE_AT, 1));

    let push_words = p3.len();
    if push_words == 0 || root_checksum == 0 {
        sex_pdx::serial_record!("[bobbinscene] empty pushbuffer or root");
        sex_pdx::task_finish(2);
    }
    sex_pdx::serial_record!(
        "[bobbinscene.ref] verts={} indices={} draws={} gfx1151_bytes=({},{},{},{}) push_words={} va={:#x}",
        scene.total_effective_vertices,
        scene.indices.len(),
        scene.draws.len(),
        shaders.cull.bytes.len(),
        shaders.vertex.bytes.len(),
        shaders.fragment.bytes.len(),
        shaders.post.bytes.len(),
        push_words,
        BIND_VA
    );
    sex_pdx::task_finish(0);
}
