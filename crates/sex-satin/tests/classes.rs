// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Every QMD field and method offset Satin uses, checked against NVIDIA's own class
//! headers (open-gpu-doc / open-gpu-kernel-modules, MIT) committed in `nvidia-classes/`.
use sex_satin::{push, qmd, ring};

const QMD_H: &str = include_str!("../nvidia-classes/clc7c0qmd.h");
const COMPUTE_H: &str = include_str!("../nvidia-classes/clc7c0.h");
const GPFIFO_H: &str = include_str!("../nvidia-classes/clc56f.h");
const USERMODE_H: &str = include_str!("../nvidia-classes/clc361.h");

fn define<'a>(h: &'a str, name: &str) -> Option<&'a str> {
    h.lines().find_map(|l| {
        let mut it = l.split_whitespace();
        (it.next() == Some("#define") && it.next() == Some(name)).then(|| it.collect::<Vec<_>>().join(" ")).map(|s| {
            let start = l.find(&s[..s.len().min(4)]).unwrap();
            &l[start..]
        })
    })
}

fn num(s: &str) -> u64 {
    let s = s.trim().trim_start_matches('(').trim_end_matches(')');
    if let Some(h) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(h, 16).unwrap()
    } else {
        s.parse().unwrap()
    }
}

/// `MW(hi:lo)`, or the indexed form `MW((a+(i)*s):(b+(i)*s))` at i = 0.
fn mw(s: &str) -> (u32, u32) {
    let inner = s.trim().strip_prefix("MW(").unwrap().strip_suffix(')').unwrap();
    let (hi, lo) = inner.split_once(':').unwrap();
    let eval = |e: &str| -> u32 {
        let e = e.trim().trim_start_matches('(');
        let base = e.split('+').next().unwrap().trim_end_matches(')');
        base.parse().unwrap()
    };
    (eval(hi), eval(lo))
}

#[test]
fn qmd_fields_match_nvidia() {
    for &(name, hi, lo) in qmd::FIELDS {
        let d = define(QMD_H, &format!("NVC7C0_QMDV03_00_{name}")).unwrap_or_else(|| panic!("{name} not in clc7c0qmd.h"));
        assert_eq!(mw(d), (hi, lo), "{name}");
    }
    for f in [qmd::cb_valid(0), qmd::cb_addr_lower(0), qmd::cb_addr_upper(0), qmd::cb_size_shifted4(0)] {
        let d = define(QMD_H, &format!("NVC7C0_QMDV03_00_{}(i)", f.0)).unwrap();
        assert_eq!(mw(d), (f.1, f.2), "{}", f.0);
    }
    // The indexed fields step by the header's stride.
    let d = define(QMD_H, "NVC7C0_QMDV03_00_CONSTANT_BUFFER_ADDR_LOWER(i)").unwrap();
    assert!(d.contains("(i)*64"));
    assert_eq!(qmd::cb_addr_lower(1).2, 1024 + 64);
    for (name, v) in [
        ("RELEASE0_STRUCTURE_SIZE_SEMAPHORE_ONE_WORD", qmd::STRUCTURE_SIZE_ONE_WORD),
        ("RELEASE0_MEMBAR_TYPE_FE_SYSMEMBAR", qmd::MEMBAR_FE_SYSMEMBAR),
        ("API_VISIBLE_CALL_LIMIT_NO_CHECK", qmd::API_VISIBLE_CALL_LIMIT_NO_CHECK),
        ("SAMPLER_INDEX_INDEPENDENTLY", qmd::SAMPLER_INDEX_INDEPENDENTLY),
    ] {
        assert_eq!(num(define(QMD_H, &format!("NVC7C0_QMDV03_00_{name}")).unwrap()), v as u64, "{name}");
    }
}

#[test]
fn compute_methods_match_nvidia() {
    use push::method::*;
    for (name, v) in [
        ("SET_OBJECT", SET_OBJECT),
        ("SET_REPORT_SEMAPHORE_A", SET_REPORT_SEMAPHORE_A),
        ("SET_REPORT_SEMAPHORE_B", SET_REPORT_SEMAPHORE_B),
        ("SET_REPORT_SEMAPHORE_C", SET_REPORT_SEMAPHORE_C),
        ("SET_REPORT_SEMAPHORE_D", SET_REPORT_SEMAPHORE_D),
        ("LINE_LENGTH_IN", LINE_LENGTH_IN),
        ("LINE_COUNT", LINE_COUNT),
        ("OFFSET_OUT_UPPER", OFFSET_OUT_UPPER),
        ("OFFSET_OUT", OFFSET_OUT),
        ("LAUNCH_DMA", LAUNCH_DMA),
        ("LOAD_INLINE_DATA", LOAD_INLINE_DATA),
        ("SET_SHADER_SHARED_MEMORY_WINDOW_A", SET_SHADER_SHARED_MEMORY_WINDOW_A),
        ("SET_SHADER_SHARED_MEMORY_WINDOW_B", SET_SHADER_SHARED_MEMORY_WINDOW_B),
        ("SEND_PCAS_A", SEND_PCAS_A),
        ("SEND_SIGNALING_PCAS2_B", SEND_SIGNALING_PCAS2_B),
        ("INVALIDATE_SKED_CACHES", INVALIDATE_SKED_CACHES),
        ("SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A", SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A),
        ("SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B", SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B),
        ("SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C", SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C),
        ("SET_SHADER_LOCAL_MEMORY_A", SET_SHADER_LOCAL_MEMORY_A),
        ("SET_SHADER_LOCAL_MEMORY_B", SET_SHADER_LOCAL_MEMORY_B),
        ("SET_SHADER_LOCAL_MEMORY_WINDOW_A", SET_SHADER_LOCAL_MEMORY_WINDOW_A),
        ("SET_SHADER_LOCAL_MEMORY_WINDOW_B", SET_SHADER_LOCAL_MEMORY_WINDOW_B),
        ("INVALIDATE_SHADER_CACHES_NO_WFI", INVALIDATE_SHADER_CACHES_NO_WFI),
    ] {
        let d = define(COMPUTE_H, &format!("NVC7C0_{name}")).unwrap_or_else(|| panic!("{name}"));
        assert_eq!(num(d), v as u64, "{name}");
    }
    assert_eq!(
        num(define(COMPUTE_H, "NVC7C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE").unwrap()),
        push::PCAS_ACTION_INVALIDATE_COPY_SCHEDULE as u64
    );
    assert_eq!(define(COMPUTE_H, "NVC7C0_SET_REPORT_SEMAPHORE_D_STRUCTURE_SIZE").unwrap().trim(), "28:28");
    assert_eq!(push::REPORT_SEMAPHORE_D_ONE_WORD, 1 << 28);
    assert_eq!(define(COMPUTE_H, "NVC7C0_INVALIDATE_SHADER_CACHES_NO_WFI_INSTRUCTION").unwrap().trim(), "0:0");
    assert_eq!(define(COMPUTE_H, "NVC7C0_INVALIDATE_SHADER_CACHES_NO_WFI_GLOBAL_DATA").unwrap().trim(), "4:4");
    assert_eq!(define(COMPUTE_H, "NVC7C0_INVALIDATE_SHADER_CACHES_NO_WFI_CONSTANT").unwrap().trim(), "12:12");
    assert_eq!(define(COMPUTE_H, "NVC7C0_LAUNCH_DMA_SEMAPHORE_STRUCT_SIZE").unwrap().trim(), "12:12");
    assert_eq!(num(define(COMPUTE_H, "NVC7C0_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH").unwrap()), 1);
}

#[test]
fn gpfifo_formats_match_nvidia() {
    assert_eq!(define(GPFIFO_H, "NVC56F_GP_ENTRY0_GET").unwrap().trim(), "31:2");
    assert_eq!(define(GPFIFO_H, "NVC56F_GP_ENTRY1_GET_HI").unwrap().trim(), "7:0");
    assert_eq!(define(GPFIFO_H, "NVC56F_GP_ENTRY1_LENGTH").unwrap().trim(), "30:10");
    assert_eq!(define(GPFIFO_H, "NVC56F_DMA_METHOD_ADDRESS").unwrap().trim(), "11:0");
    assert_eq!(define(GPFIFO_H, "NVC56F_DMA_METHOD_SUBCHANNEL").unwrap().trim(), "15:13");
    assert_eq!(define(GPFIFO_H, "NVC56F_DMA_METHOD_COUNT").unwrap().trim(), "28:16");
    assert_eq!(define(GPFIFO_H, "NVC56F_DMA_SEC_OP").unwrap().trim(), "31:29");
    assert_eq!(num(define(GPFIFO_H, "NVC56F_DMA_SEC_OP_INC_METHOD").unwrap()), 1);
    assert_eq!(num(define(GPFIFO_H, "NVC56F_DMA_SEC_OP_NON_INC_METHOD").unwrap()), 3);
    assert_eq!(num(define(GPFIFO_H, "NVC56F_DMA_SEC_OP_IMMD_DATA_METHOD").unwrap()), 4);
    assert_eq!(num(define(GPFIFO_H, "NVC56F_DMA_SEC_OP_ONE_INC").unwrap()), 5);
    // USERD: GPGet at 0x88, GPPut at 0x8c in Nvc56fControl.
    assert!(GPFIFO_H.contains("NvU32 GPGet;                   /* GP FIFO get offset, read only    0088-008b*/"));
    assert!(GPFIFO_H.contains("NvU32 GPPut;                   /* GP FIFO put offset               008c-008f*/"));
    assert_eq!((ring::USERD_GP_GET, ring::USERD_GP_PUT), (0x88, 0x8c));
    assert_eq!(num(define(USERMODE_H, "NVC361_NOTIFY_CHANNEL_PENDING").unwrap()), push::USERMODE_NOTIFY_CHANNEL_PENDING as u64);
}

#[test]
fn copy_packet_matches_nvidia() {
    let h = include_str!("../nvidia-classes/clc7b5.h");
    let value = |name: &str| num(define(h, name).unwrap()) as u32;
    assert_eq!(value("AMPERE_DMA_COPY_B"), push::AMPERE_DMA_COPY_B);
    let words = push::copy_linear(0x1000, 0x2000, 64, 0x3000, 1).unwrap();
    for (index, name) in [
        (0, "NVC7B5_SET_SEMAPHORE_A"), (4, "NVC7B5_OFFSET_IN_UPPER"),
        (9, "NVC7B5_LINE_LENGTH_IN"), (11, "NVC7B5_LAUNCH_DMA"),
    ] {
        assert_eq!((words[index] & 0xfff) << 2, value(name), "{name}");
    }
    let mut launch = 0;
    for (field, setting) in [
        ("DATA_TRANSFER_TYPE", "NON_PIPELINED"), ("FLUSH_ENABLE", "TRUE"),
        ("SEMAPHORE_TYPE", "RELEASE_ONE_WORD_SEMAPHORE"), ("SRC_MEMORY_LAYOUT", "PITCH"),
        ("DST_MEMORY_LAYOUT", "PITCH"), ("SRC_TYPE", "VIRTUAL"), ("DST_TYPE", "VIRTUAL"),
        ("DISABLE_PLC", "TRUE"),
    ] {
        let name = format!("NVC7B5_LAUNCH_DMA_{field}");
        let shift: u32 = define(h, &name).unwrap().trim().split_once(':').unwrap().1.parse().unwrap();
        launch |= value(&format!("{name}_{setting}")) << shift;
    }
    assert_eq!(words[12], launch);
}

const GRAPHICS_H: &str = include_str!("../nvidia-classes/clc797.h");
const SPH_H: &str = include_str!("../nvidia-classes/clc797sph.h");

#[test]
fn graphics_3d_and_sph_match_nvidia() {
    use sex_bobbin::sph::{
        Sph, SHADER_TYPE_PIXEL, SHADER_TYPE_VERTEX, SPH_BYTES, SPH_CORE_BYTES, SPH_TYPE_PS,
        SPH_TYPE_VTG, SPH_VERSION_AMPERE,
    };
    use sex_satin::graphics::{
        self, method, ColorTarget, CompareOp, CullMode, DepthTarget, FrontFace, IndexType,
        ShaderSlot, VertexAttr, Viewport,
    };
    use sex_satin::push::{header, Push, AMPERE_A, SUBC_3D};

    assert_eq!(num(define(GRAPHICS_H, "AMPERE_B").unwrap()), AMPERE_A as u64);

    // Every method offset in `graphics::method` verified directly against `clc797.h`.
    for (hdr_name, val) in [
        ("SET_OBJECT", method::SET_OBJECT),
        ("WAIT_FOR_IDLE", method::WAIT_FOR_IDLE),
        ("SET_REPORT_SEMAPHORE_PAYLOAD_LOWER", method::SET_REPORT_SEMAPHORE_PAYLOAD_LOWER),
        ("SET_REPORT_SEMAPHORE_PAYLOAD_UPPER", method::SET_REPORT_SEMAPHORE_PAYLOAD_UPPER),
        ("SET_REPORT_SEMAPHORE_ADDRESS_LOWER", method::SET_REPORT_SEMAPHORE_ADDRESS_LOWER),
        ("SET_REPORT_SEMAPHORE_ADDRESS_UPPER", method::SET_REPORT_SEMAPHORE_ADDRESS_UPPER),
        ("REPORT_SEMAPHORE_EXECUTE", method::REPORT_SEMAPHORE_EXECUTE),
        ("LINE_LENGTH_IN", method::LINE_LENGTH_IN),
        ("LINE_COUNT", method::LINE_COUNT),
        ("OFFSET_OUT_UPPER", method::OFFSET_OUT_UPPER),
        ("OFFSET_OUT", method::OFFSET_OUT),
        ("LAUNCH_DMA", method::LAUNCH_DMA),
        ("LOAD_INLINE_DATA", method::LOAD_INLINE_DATA),
        ("SET_INSTANCE_COUNT", method::SET_INSTANCE_COUNT),
        ("SET_INDEX_BUFFER_SIZE_A", method::SET_INDEX_BUFFER_SIZE_A),
        ("SET_INDEX_BUFFER_SIZE_B", method::SET_INDEX_BUFFER_SIZE_B),
        ("SET_SURFACE_CLIP_HORIZONTAL", method::SET_SURFACE_CLIP_HORIZONTAL),
        ("SET_SURFACE_CLIP_VERTICAL", method::SET_SURFACE_CLIP_VERTICAL),
        ("SET_CLEAR_SURFACE_CONTROL", method::SET_CLEAR_SURFACE_CONTROL),
        ("SET_CT_SELECT", method::SET_CT_SELECT),
        ("SET_CLEAR_RECT_HORIZONTAL", method::SET_CLEAR_RECT_HORIZONTAL),
        ("SET_CLEAR_RECT_VERTICAL", method::SET_CLEAR_RECT_VERTICAL),
        ("SET_VERTEX_ARRAY_START", method::SET_VERTEX_ARRAY_START),
        ("DRAW_VERTEX_ARRAY", method::DRAW_VERTEX_ARRAY),
        ("SET_Z_CLEAR_VALUE", method::SET_Z_CLEAR_VALUE),
        ("SET_ZT_A", method::SET_ZT_A),
        ("SET_ZT_B", method::SET_ZT_B),
        ("SET_ZT_FORMAT", method::SET_ZT_FORMAT),
        ("SET_ZT_BLOCK_SIZE", method::SET_ZT_BLOCK_SIZE),
        ("SET_ZT_ARRAY_PITCH", method::SET_ZT_ARRAY_PITCH),
        ("SET_ZT_SIZE_A", method::SET_ZT_SIZE_A),
        ("SET_ZT_SIZE_B", method::SET_ZT_SIZE_B),
        ("SET_ZT_SIZE_C", method::SET_ZT_SIZE_C),
        ("SET_ZT_SELECT", method::SET_ZT_SELECT),
        ("SET_DEPTH_TEST", method::SET_DEPTH_TEST),
        ("SET_DEPTH_WRITE", method::SET_DEPTH_WRITE),
        ("SET_DEPTH_FUNC", method::SET_DEPTH_FUNC),
        ("SET_BLEND_SEPARATE_FOR_ALPHA", method::SET_BLEND_SEPARATE_FOR_ALPHA),
        ("SET_BLEND_COLOR_OP", method::SET_BLEND_COLOR_OP),
        ("SET_BLEND_COLOR_SOURCE_COEFF", method::SET_BLEND_COLOR_SOURCE_COEFF),
        ("SET_BLEND_COLOR_DEST_COEFF", method::SET_BLEND_COLOR_DEST_COEFF),
        ("SET_BLEND_ALPHA_OP", method::SET_BLEND_ALPHA_OP),
        ("SET_BLEND_ALPHA_SOURCE_COEFF", method::SET_BLEND_ALPHA_SOURCE_COEFF),
        ("SET_BLEND_ALPHA_DEST_COEFF", method::SET_BLEND_ALPHA_DEST_COEFF),
        ("SET_GLOBAL_BASE_VERTEX_INDEX", method::SET_GLOBAL_BASE_VERTEX_INDEX),
        ("SET_GLOBAL_BASE_INSTANCE_INDEX", method::SET_GLOBAL_BASE_INSTANCE_INDEX),
        ("SET_ANTI_ALIAS", method::SET_ANTI_ALIAS),
        ("END", method::END),
        ("BEGIN", method::BEGIN),
        ("SET_INDEX_BUFFER_A", method::SET_INDEX_BUFFER_A),
        ("SET_INDEX_BUFFER_B", method::SET_INDEX_BUFFER_B),
        ("SET_INDEX_BUFFER_E", method::SET_INDEX_BUFFER_E),
        ("SET_INDEX_BUFFER_F", method::SET_INDEX_BUFFER_F),
        ("DRAW_INDEX_BUFFER", method::DRAW_INDEX_BUFFER),
        ("OGL_SET_CULL", method::OGL_SET_CULL),
        ("OGL_SET_FRONT_FACE", method::OGL_SET_FRONT_FACE),
        ("OGL_SET_CULL_FACE", method::OGL_SET_CULL_FACE),
        ("CLEAR_SURFACE", method::CLEAR_SURFACE),
        ("SET_CONSTANT_BUFFER_SELECTOR_A", method::SET_CONSTANT_BUFFER_SELECTOR_A),
        ("SET_CONSTANT_BUFFER_SELECTOR_B", method::SET_CONSTANT_BUFFER_SELECTOR_B),
        ("SET_CONSTANT_BUFFER_SELECTOR_C", method::SET_CONSTANT_BUFFER_SELECTOR_C),
    ] {
        let d = define(GRAPHICS_H, &format!("NVC797_{hdr_name}"))
            .unwrap_or_else(|| panic!("{hdr_name} not in clc797.h"));
        assert_eq!(num(d), val as u64, "{hdr_name}");
    }

    // Indexed methods at base j=0 / i=0 verified against `(base+(j)*stride)` macros in `clc797.h`.
    for (macro_name, val) in [
        ("SET_COLOR_TARGET_A(j)", method::SET_COLOR_TARGET_A),
        ("SET_COLOR_TARGET_FORMAT(j)", method::SET_COLOR_TARGET_FORMAT),
        ("SET_COLOR_TARGET_MEMORY(j)", method::SET_COLOR_TARGET_MEMORY),
        ("SET_VIEWPORT_SCALE_X(j)", method::SET_VIEWPORT_SCALE_X),
        ("SET_VIEWPORT_OFFSET_X(j)", method::SET_VIEWPORT_OFFSET_X),
        ("SET_VIEWPORT_CLIP_HORIZONTAL(j)", method::SET_VIEWPORT_CLIP_HORIZONTAL),
        ("SET_SCISSOR_ENABLE(j)", method::SET_SCISSOR_ENABLE),
        ("SET_VERTEX_STREAM_SIZE_A(j)", method::SET_VERTEX_STREAM_SIZE_A),
        ("SET_VERTEX_STREAM_A_FORMAT(j)", method::SET_VERTEX_STREAM_A_FORMAT),
        ("SET_VERTEX_STREAM_A_LOCATION_A(j)", method::SET_VERTEX_STREAM_A_LOCATION_A),
        ("SET_VERTEX_STREAM_A_LOCATION_B(j)", method::SET_VERTEX_STREAM_A_LOCATION_B),
        ("SET_VERTEX_STREAM_A_FREQUENCY(j)", method::SET_VERTEX_STREAM_A_FREQUENCY),
        ("SET_VERTEX_STREAM_INSTANCE_A(i)", method::SET_VERTEX_STREAM_INSTANCE_A),
        ("SET_VERTEX_ATTRIBUTE_A(i)", method::SET_VERTEX_ATTRIBUTE_A),
        ("SET_BLEND(i)", method::SET_BLEND),
        ("SET_PIPELINE_SHADER(j)", method::SET_PIPELINE_SHADER),
        ("SET_PIPELINE_REGISTER_COUNT(j)", method::SET_PIPELINE_REGISTER_COUNT),
        ("SET_PIPELINE_BINDING(j)", method::SET_PIPELINE_BINDING),
        ("SET_PIPELINE_PROGRAM_ADDRESS_A(j)", method::SET_PIPELINE_PROGRAM_ADDRESS_A),
        ("SET_PIPELINE_PROGRAM_ADDRESS_B(j)", method::SET_PIPELINE_PROGRAM_ADDRESS_B),
        ("SET_PIPELINE_PROGRAM_PREFETCH(j)", method::SET_PIPELINE_PROGRAM_PREFETCH),
        ("BIND_GROUP_CONSTANT_BUFFER(j)", method::BIND_GROUP_CONSTANT_BUFFER),
        ("SET_COLOR_CLEAR_VALUE(i)", method::SET_COLOR_CLEAR_VALUE),
        ("SET_COLOR_COMPRESSION(i)", method::SET_COLOR_COMPRESSION),
    ] {
        let d = define(GRAPHICS_H, &format!("NVC797_{macro_name}"))
            .unwrap_or_else(|| panic!("{macro_name} not in clc797.h"));
        let base_hex = d.trim().trim_start_matches('(').split('+').next().unwrap();
        assert_eq!(num(base_hex), val as u64, "{macro_name}");
    }

    assert_eq!(num(define(GRAPHICS_H, "NVC797_SET_DEPTH_FUNC_V_OGL_LESS").unwrap()), CompareOp::Less as u64);
    assert_eq!(num(define(GRAPHICS_H, "NVC797_SET_DEPTH_FUNC_V_OGL_LEQUAL").unwrap()), CompareOp::LessOrEqual as u64);
    assert_eq!(num(define(GRAPHICS_H, "NVC797_SET_PIPELINE_SHADER_TYPE_VERTEX").unwrap()), ShaderSlot::Vertex as u64);
    assert_eq!(num(define(GRAPHICS_H, "NVC797_SET_PIPELINE_SHADER_TYPE_PIXEL").unwrap()), ShaderSlot::Fragment as u64);
    assert_eq!(num(define(GRAPHICS_H, "NVC797_SET_ZT_FORMAT_V_ZF32").unwrap()), graphics::Z32_FLOAT as u64);

    // Verify SPH v4 (`0x50`-byte core + `0x80`-byte Ampere total) fields against `clc797sph.h`.
    assert_eq!(SPH_CORE_BYTES, 0x50);
    assert_eq!(SPH_BYTES, 0x80);
    assert_eq!(num(define(SPH_H, "NVC797_SPHV4T1_SPH_TYPE_TYPE_01_VTG").unwrap()), SPH_TYPE_VTG as u64);
    assert_eq!(num(define(SPH_H, "NVC797_SPHV4T1_SPH_TYPE_TYPE_02_PS").unwrap()), SPH_TYPE_PS as u64);
    assert_eq!(num(define(SPH_H, "NVC797_SPHV4T1_SHADER_TYPE_VERTEX").unwrap()), SHADER_TYPE_VERTEX as u64);
    assert_eq!(num(define(SPH_H, "NVC797_SPHV4T1_SHADER_TYPE_PIXEL").unwrap()), SHADER_TYPE_PIXEL as u64);
    assert_eq!(mw(define(SPH_H, "NVC797_SPHV4T1_SPH_TYPE").unwrap()), (4, 0));
    assert_eq!(mw(define(SPH_H, "NVC797_SPHV4T1_VERSION").unwrap()), (9, 5));
    assert_eq!(mw(define(SPH_H, "NVC797_SPHV4T1_SHADER_TYPE").unwrap()), (13, 10));
    assert_eq!(mw(define(SPH_H, "NVC797_SPHV4T2_MRT_ENABLE").unwrap()), (14, 14));
    assert_eq!(mw(define(SPH_H, "NVC797_SPHV4T2_KILLS_PIXELS").unwrap()), (15, 15));
    assert_eq!(mw(define(SPH_H, "NVC797_SPHV4T1_SASS_VERSION").unwrap()), (20, 17));
    assert_eq!(mw(define(SPH_H, "NVC797_SPHV4T1_SHADER_LOCAL_MEMORY_LOW_SIZE").unwrap()), (55, 32));
    assert_eq!(mw(define(SPH_H, "NVC797_SPHV4T1_IMAP_INSTANCE_ID").unwrap()), (350, 350));
    assert_eq!(mw(define(SPH_H, "NVC797_SPHV4T1_IMAP_VERTEX_ID").unwrap()), (351, 351));
    assert_eq!(mw(define(SPH_H, "NVC797_SPHV4T1_OMAP_POSITION_X").unwrap()), (428, 428));
    assert_eq!(mw(define(SPH_H, "NVC797_SPHV4T1_OMAP_POSITION_W").unwrap()), (431, 431));
    assert_eq!(mw(define(SPH_H, "NVC797_SPHV4T2_IMAP_POSITION_X").unwrap()), (188, 188));
    assert_eq!(mw(define(SPH_H, "NVC797_SPHV4T2_OMAP_DEPTH").unwrap()), (609, 609));

    let vs_sph = Sph::vertex(64, 2, 1, true, true, true, false);
    assert_eq!(vs_sph.get_bits(4, 0), SPH_TYPE_VTG);
    assert_eq!(vs_sph.get_bits(9, 5), SPH_VERSION_AMPERE);
    assert_eq!(vs_sph.get_bits(13, 10), SHADER_TYPE_VERTEX);
    assert_eq!(vs_sph.get_bits(55, 32), 64);
    assert_eq!(vs_sph.get_bits(350, 350), 1);
    assert_eq!(vs_sph.get_bits(351, 351), 1);
    assert_eq!(vs_sph.get_bits(431, 428), 0xf);
    assert_eq!(vs_sph.core_bytes().len(), 0x50);
    assert_eq!(vs_sph.to_bytes().len(), 0x80);

    let fs_sph = Sph::fragment(0, 1, 1, true, false, true, false);
    assert_eq!(fs_sph.get_bits(4, 0), SPH_TYPE_PS);
    assert_eq!(fs_sph.get_bits(14, 14), 1);
    assert_eq!(fs_sph.get_bits(15, 15), 1);
    assert_eq!(fs_sph.get_bits(191, 188), 0xf);
    assert_eq!(fs_sph.get_bits(579, 576), 0xf);

    // Verify exact emitted method/payload words for release_fence matching clc797.h.
    let mut fbuf = [0u32; 16];
    let mut fp = Push::new(&mut fbuf);
    let fence_va = 0x12_3456_7890u64;
    graphics::release_fence(&mut fp, fence_va, 0x42).unwrap();
    assert_eq!(
        fp.words(),
        &[
            header(4, SUBC_3D, method::WAIT_FOR_IDLE, 0),
            header(1, SUBC_3D, method::SET_REPORT_SEMAPHORE_PAYLOAD_LOWER, 5),
            0x42,
            0,
            fence_va as u32,
            (fence_va >> 32) as u32,
            1 << 13,
        ]
    );

    // Verify emitted method headers for render targets + depth, raster/depth, vertex streams/attrs, index, pipeline, root CB.
    let mut buf = [0u32; 256];
    let mut p = Push::new(&mut buf);
    graphics::init(&mut p).unwrap();
    graphics::set_render_targets(
        &mut p,
        Some(&ColorTarget {
            va: 0x2000_0000,
            width: 640,
            height: 480,
            pitch: 640 * 4,
            format: graphics::RGBA8_UNORM,
        }),
        Some(&DepthTarget {
            va: 0x2040_0000,
            width: 640,
            height: 480,
            format: graphics::Z32_FLOAT,
        }),
    )
    .unwrap();
    graphics::clear_surface(&mut p, 640, 480, Some([0.1, 0.2, 0.3, 1.0]), Some(1.0)).unwrap();
    graphics::set_viewport_and_scissor(
        &mut p,
        &Viewport { x: 0.0, y: 0.0, width: 640.0, height: 480.0, min_depth: 0.0, max_depth: 1.0 },
    )
    .unwrap();
    graphics::set_raster_depth_blend(&mut p, true, true, CompareOp::Less, CullMode::Back, FrontFace::CounterClockwise, false).unwrap();
    graphics::set_vertex_stream(&mut p, 0, 0x3000_0000, 4096, 24, false).unwrap();
    graphics::set_vertex_attributes(&mut p, &[VertexAttr { location: 0, stream: 0, offset: 0, components: 3 }]).unwrap();
    graphics::set_index_buffer(&mut p, 0x3001_0000, 2048, IndexType::U32).unwrap();
    graphics::bind_shader(&mut p, ShaderSlot::Vertex, 0x3002_0000, 32).unwrap();
    graphics::bind_root_cb(&mut p, ShaderSlot::Vertex, 0x3003_0000, 1024).unwrap();

    let words = p.words();
    assert_eq!(words[0], header(1, SUBC_3D, method::SET_OBJECT, 1));
    assert_eq!(words[1], AMPERE_A);
    assert!(words.contains(&header(1, SUBC_3D, method::SET_ZT_A, 5)));
    assert!(words.contains(&header(1, SUBC_3D, method::SET_ZT_SIZE_A, 3)));
    assert!(words.contains(&header(1, SUBC_3D, method::SET_ZT_SELECT, 1)));
    assert!(words.contains(&header(1, SUBC_3D, method::SET_DEPTH_TEST, 1)));
    assert!(words.contains(&header(1, SUBC_3D, method::SET_DEPTH_WRITE, 1)));
    assert!(words.contains(&header(1, SUBC_3D, method::SET_DEPTH_FUNC, 1)));
    assert!(words.contains(&header(1, SUBC_3D, method::SET_VERTEX_STREAM_A_FORMAT, 4)));
    assert!(words.contains(&header(1, SUBC_3D, method::SET_VERTEX_ATTRIBUTE_A, 1)));
    assert!(words.contains(&header(1, SUBC_3D, method::SET_INDEX_BUFFER_A, 2)));
    assert!(words.contains(&header(1, SUBC_3D, method::SET_PIPELINE_SHADER + 0x40, 1)));
    assert!(words.contains(&header(1, SUBC_3D, method::SET_PIPELINE_REGISTER_COUNT + 0x40, 5)));
    assert!(words.contains(&header(1, SUBC_3D, method::SET_CONSTANT_BUFFER_SELECTOR_A, 3)));
    assert!(words.contains(&header(1, SUBC_3D, method::BIND_GROUP_CONSTANT_BUFFER, 1)));
}
