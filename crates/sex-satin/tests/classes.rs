// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Every QMD field and method offset Satin uses, checked against NVIDIA's own class
//! headers (open-gpu-doc / open-gpu-kernel-modules, MIT) committed in `nvidia-classes/`.
use sex_satin::{push, qmd, ring};

const QMD_H: &str = include_str!("../nvidia-classes/clc7c0qmd.h");
const COMPUTE_H: &str = include_str!("../nvidia-classes/clc7c0.h");
const TEXTURE_H: &str = include_str!("../nvidia-classes/clc797tex.h");
const DRAW_H: &str = include_str!("../nvidia-classes/clc797.h");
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
        ("SET_TEX_SAMPLER_POOL_A", SET_TEX_SAMPLER_POOL_A),
        ("SET_TEX_HEADER_POOL_A", SET_TEX_HEADER_POOL_A),
        ("INVALIDATE_SAMPLER_CACHE_NO_WFI", INVALIDATE_SAMPLER_CACHE_NO_WFI),
        ("INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI", INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI),
        ("INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI", INVALIDATE_TEXTURE_DATA_CACHE_NO_WFI),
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

#[test]
fn texture_headers_and_samplers_match_nvidia() {
    use sex_satin::{image, tiled};
    for (kind, fields, values) in [
        ("PITCH", image::HEADER_FIELDS, image::HEADER_VALUES),
        ("BL", tiled::HEADER_FIELDS, tiled::HEADER_VALUES),
        // Both kinds of header take the format fields from one place.
        ("BL", &image::HEADER_FIELDS[..9], &image::HEADER_VALUES[5..]),
    ] {
        for &(name, hi, lo) in fields {
            let d = define(TEXTURE_H, &format!("NVC797_TEXHEAD_{kind}_{name}")).unwrap_or_else(|| panic!("{name} not in clc797tex.h"));
            assert_eq!(mw(d), (hi, lo), "{kind} {name}");
        }
        for &(name, v) in values {
            let d = define(TEXTURE_H, &format!("NVC797_TEXHEAD_{kind}_{name}")).unwrap_or_else(|| panic!("{name}"));
            assert_eq!(num(d), v as u64, "{kind} {name}");
        }
    }
    for &(word, (name, hi, lo)) in image::SAMPLER_FIELDS {
        let d = define(TEXTURE_H, &format!("NVC797_TEXSAMP{word}_{name}")).unwrap_or_else(|| panic!("{name}"));
        assert_eq!(d.trim(), format!("{hi}:{lo}"), "TEXSAMP{word}_{name}");
    }
    for &(name, v) in image::SAMPLER_VALUES {
        assert_eq!(num(define(TEXTURE_H, &format!("NVC797_{name}")).unwrap_or_else(|| panic!("{name}"))), v as u64, "{name}");
    }
}

#[test]
fn drawing_methods_match_nvidia() {
    use sex_satin::draw::{self, method, Blend, Compare, Cull, Factor, Topology};
    // An array's name has its index in it; its offset is `(0x....+(i)*stride)`.
    let offset = |name: &str| {
        let whole = format!("NVC797_{name}");
        let line = DRAW_H.lines().find(|l| l.split_whitespace().nth(1).is_some_and(|n| n.split('(').next() == Some(whole.as_str())));
        let line = line.unwrap_or_else(|| panic!("{name} not in clc797.h"));
        let at = line.find("0x").unwrap() + 2;
        u32::from_str_radix(&line[at..at + 4], 16).unwrap()
    };
    for &(name, at) in method::ALL {
        assert_eq!(offset(name), at, "{name}");
    }
    // Methods written in one go follow each other.
    for run in [
        "SET_COLOR_TARGET_A SET_COLOR_TARGET_B SET_COLOR_TARGET_WIDTH SET_COLOR_TARGET_HEIGHT SET_COLOR_TARGET_FORMAT SET_COLOR_TARGET_MEMORY SET_COLOR_TARGET_THIRD_DIMENSION SET_COLOR_TARGET_ARRAY_PITCH SET_COLOR_TARGET_LAYER",
        "SET_ZT_A SET_ZT_B SET_ZT_FORMAT SET_ZT_BLOCK_SIZE SET_ZT_ARRAY_PITCH",
        "SET_ZT_SIZE_A SET_ZT_SIZE_B SET_ZT_SIZE_C",
        "SET_SURFACE_CLIP_HORIZONTAL SET_SURFACE_CLIP_VERTICAL",
        "SET_VIEWPORT_SCALE_X SET_VIEWPORT_SCALE_Y SET_VIEWPORT_SCALE_Z SET_VIEWPORT_OFFSET_X SET_VIEWPORT_OFFSET_Y SET_VIEWPORT_OFFSET_Z SET_VIEWPORT_COORDINATE_SWIZZLE",
        "SET_VIEWPORT_CLIP_HORIZONTAL SET_VIEWPORT_CLIP_VERTICAL SET_VIEWPORT_CLIP_MIN_Z SET_VIEWPORT_CLIP_MAX_Z",
        "SET_SCISSOR_ENABLE SET_SCISSOR_HORIZONTAL SET_SCISSOR_VERTICAL",
        "SET_CLEAR_RECT_HORIZONTAL SET_CLEAR_RECT_VERTICAL",
        "OGL_SET_CULL OGL_SET_FRONT_FACE OGL_SET_CULL_FACE",
        "SET_BLEND_PER_TARGET_SEPARATE_FOR_ALPHA SET_BLEND_PER_TARGET_COLOR_OP SET_BLEND_PER_TARGET_COLOR_SOURCE_COEFF SET_BLEND_PER_TARGET_COLOR_DEST_COEFF SET_BLEND_PER_TARGET_ALPHA_OP SET_BLEND_PER_TARGET_ALPHA_SOURCE_COEFF SET_BLEND_PER_TARGET_ALPHA_DEST_COEFF",
        "SET_PIPELINE_REGISTER_COUNT SET_PIPELINE_BINDING SET_PIPELINE_PROGRAM_ADDRESS_A SET_PIPELINE_PROGRAM_ADDRESS_B SET_PIPELINE_PROGRAM_PREFETCH",
        "SET_CONSTANT_BUFFER_SELECTOR_A SET_CONSTANT_BUFFER_SELECTOR_B SET_CONSTANT_BUFFER_SELECTOR_C LOAD_CONSTANT_BUFFER_OFFSET LOAD_CONSTANT_BUFFER",
        "SET_INDEX_BUFFER_A SET_INDEX_BUFFER_B",
        "SET_INDEX_BUFFER_SIZE_A SET_INDEX_BUFFER_SIZE_B",
        "SET_DRAW_CONTROL_A SET_DRAW_CONTROL_B",
        "DRAW_VERTEX_ARRAY_BEGIN_END_A DRAW_VERTEX_ARRAY_BEGIN_END_B",
        "DRAW_INDEX_BUFFER_BEGIN_END_A DRAW_INDEX_BUFFER_BEGIN_END_B",
        "SET_TEX_HEADER_POOL_A SET_TEX_HEADER_POOL_B SET_TEX_HEADER_POOL_C",
        "SET_TEX_SAMPLER_POOL_A SET_TEX_SAMPLER_POOL_B SET_TEX_SAMPLER_POOL_C",
        "SET_SHADER_LOCAL_MEMORY_A SET_SHADER_LOCAL_MEMORY_B SET_SHADER_LOCAL_MEMORY_C SET_SHADER_LOCAL_MEMORY_D SET_SHADER_LOCAL_MEMORY_E",
        "SET_WINDOW_OFFSET_X SET_WINDOW_OFFSET_Y",
        "SET_FRONT_POLYGON_MODE SET_BACK_POLYGON_MODE",
        "SET_POLY_OFFSET_POINT SET_POLY_OFFSET_LINE SET_POLY_OFFSET_FILL",
        "SET_SAMPLE_MASK_X0_Y0 SET_SAMPLE_MASK_X1_Y0 SET_SAMPLE_MASK_X0_Y1 SET_SAMPLE_MASK_X1_Y1",
        "SET_LINE_WIDTH_FLOAT SET_ALIASED_LINE_WIDTH_FLOAT",
        "SET_SUBTILING_PERF_KNOB_A SET_SUBTILING_PERF_KNOB_B",
    ] {
        let mut names = run.split(' ');
        let first = offset(names.next().unwrap());
        for (k, name) in names.enumerate() {
            assert_eq!(offset(name), first + 4 * (k as u32 + 1), "{name}");
        }
    }
    let value = |name: &str| num(define(DRAW_H, &format!("NVC797_{name}")).unwrap_or_else(|| panic!("{name}"))) as u32;
    assert_eq!(value("SET_OBJECT").wrapping_add(num(define(DRAW_H, "AMPERE_B").unwrap()) as u32), draw::AMPERE_B);
    for (name, v) in [
        ("SET_DEPTH_FUNC_V_OGL_LESS", Compare::Less as u32),
        ("SET_DEPTH_FUNC_V_OGL_EQUAL", Compare::Equal as u32),
        ("SET_DEPTH_FUNC_V_OGL_LEQUAL", Compare::LessEqual as u32),
        ("SET_DEPTH_FUNC_V_OGL_GREATER", Compare::Greater as u32),
        ("SET_DEPTH_FUNC_V_OGL_NOTEQUAL", Compare::NotEqual as u32),
        ("SET_DEPTH_FUNC_V_OGL_GEQUAL", Compare::GreaterEqual as u32),
        ("SET_DEPTH_FUNC_V_OGL_ALWAYS", Compare::Always as u32),
        ("OGL_SET_CULL_FACE_V_FRONT", Cull::Front as u32),
        ("OGL_SET_CULL_FACE_V_BACK", Cull::Back as u32),
        ("OGL_SET_FRONT_FACE_V_CCW", 0x901),
        ("SET_PRIMITIVE_TOPOLOGY_V_POINTLIST", Topology::Points as u32),
        ("SET_PRIMITIVE_TOPOLOGY_V_LINELIST", Topology::Lines as u32),
        ("SET_PRIMITIVE_TOPOLOGY_V_LINESTRIP", Topology::LineStrip as u32),
        ("SET_PRIMITIVE_TOPOLOGY_V_TRIANGLELIST", Topology::Triangles as u32),
        ("SET_PRIMITIVE_TOPOLOGY_V_TRIANGLESTRIP", Topology::TriangleStrip as u32),
        ("SET_BLEND_PER_TARGET_COLOR_OP_V_OGL_FUNC_ADD", 0x8006),
        ("SET_BLEND_PER_TARGET_COLOR_SOURCE_COEFF_V_OGL_ZERO", Factor::Zero as u32),
        ("SET_BLEND_PER_TARGET_COLOR_SOURCE_COEFF_V_OGL_ONE", Factor::One as u32),
        ("SET_BLEND_PER_TARGET_COLOR_SOURCE_COEFF_V_OGL_SRC_COLOR", Factor::Color as u32),
        ("SET_BLEND_PER_TARGET_COLOR_SOURCE_COEFF_V_OGL_ONE_MINUS_SRC_COLOR", Factor::OneMinusColor as u32),
        ("SET_BLEND_PER_TARGET_COLOR_SOURCE_COEFF_V_OGL_SRC_ALPHA", Blend::OVER.color.0 as u32),
        ("SET_BLEND_PER_TARGET_COLOR_SOURCE_COEFF_V_OGL_ONE_MINUS_SRC_ALPHA", Blend::OVER.color.1 as u32),
        ("SET_BLEND_PER_TARGET_COLOR_SOURCE_COEFF_V_OGL_DST_ALPHA", Factor::TargetAlpha as u32),
        ("SET_BLEND_PER_TARGET_COLOR_SOURCE_COEFF_V_OGL_ONE_MINUS_DST_ALPHA", Factor::OneMinusTargetAlpha as u32),
        ("SET_BLEND_PER_TARGET_COLOR_SOURCE_COEFF_V_OGL_DST_COLOR", Factor::TargetColor as u32),
        ("SET_BLEND_PER_TARGET_COLOR_SOURCE_COEFF_V_OGL_ONE_MINUS_DST_COLOR", Factor::OneMinusTargetColor as u32),
        ("SET_ZT_FORMAT_V_ZF32", 0xa),
        ("SET_INDEX_BUFFER_E_INDEX_SIZE_FOUR_BYTES", 2),
        ("SET_FRONT_POLYGON_MODE_V_FILL", 0x1b02),
        ("SET_SHADE_MODE_V_OGL_SMOOTH", 0x1d01),
        ("SET_WINDOW_ORIGIN_MODE_UPPER_LEFT", 0),
    ] {
        assert_eq!(value(name), v, "{name}");
    }
    // Every VkFormat a target can have, by NVIDIA's name for it.
    for (vk, name) in [
        (9, "R8"), (10, "RN8"), (13, "RU8"), (14, "RS8"), (16, "G8R8"), (17, "GN8RN8"), (20, "GU8RU8"), (21, "GS8RS8"),
        (37, "A8B8G8R8"), (38, "AN8BN8GN8RN8"), (41, "AU8BU8GU8RU8"), (42, "AS8BS8GS8RS8"), (43, "A8BL8GL8RL8"),
        (44, "A8R8G8B8"), (50, "A8RL8GL8BL8"), (64, "A2B10G10R10"), (68, "AU2BU10GU10RU10"),
        (70, "R16"), (71, "RN16"), (74, "RU16"), (75, "RS16"), (76, "RF16"),
        (77, "R16_G16"), (78, "RN16_GN16"), (81, "RU16_GU16"), (82, "RS16_GS16"), (83, "RF16_GF16"),
        (91, "R16_G16_B16_A16"), (92, "RN16_GN16_BN16_AN16"), (95, "RU16_GU16_BU16_AU16"), (96, "RS16_GS16_BS16_AS16"), (97, "RF16_GF16_BF16_AF16"),
        (98, "RU32"), (99, "RS32"), (100, "RF32"), (101, "RU32_GU32"), (102, "RS32_GS32"), (103, "RF32_GF32"),
        (107, "RU32_GU32_BU32_AU32"), (108, "RS32_GS32_BS32_AS32"), (109, "RF32_GF32_BF32_AF32"), (122, "BF10GF11RF11"),
    ] {
        let f = sex_satin::image::Format::from_vk(vk).unwrap();
        // The array's index is part of the name in NVIDIA's header.
        assert_eq!(draw::color_format(f), Some(value(&format!("SET_COLOR_TARGET_FORMAT_V_{name}"))), "VkFormat {vk}");
    }
}
