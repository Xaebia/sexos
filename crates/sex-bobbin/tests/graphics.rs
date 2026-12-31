// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Vertex and fragment shaders: what they read and write, and the header in front.

use sex_bobbin::{compile_graphics, compile_pair, graphics::Spread, samples, sm86, Options, Stage};

/// `scripts/satin_oracle.py` compares these with nvdisasm.
fn keep(name: &str, k: &sex_bobbin::Kernel) {
    if let Ok(dir) = std::env::var("BOBBIN_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(format!("{dir}/{name}.bin"), &k.bytes).unwrap();
        std::fs::write(format!("{dir}/{name}.sass"), sm86::listing(&k.code)).unwrap();
    }
}

#[test]
fn a_vertex_shader_declares_its_attributes() {
    let k = compile_graphics(&samples::scene_vert(), &Options::default()).unwrap();
    keep("scene_vert", &k);
    assert_eq!(k.stage, Stage::Vertex);
    let mut inputs: Vec<u16> = k.io.inputs.iter().map(|i| i.0).collect();
    inputs.sort_unstable();
    assert_eq!(inputs, [0x2f8, 0x2fc]);
    let mut outputs = k.io.outputs.clone();
    outputs.sort_unstable();
    assert_eq!(outputs, [0x70, 0x74, 0x78, 0x7c, 0x80, 0x84, 0x88, 0x90, 0x94, 0xa0]);
}

#[test]
fn a_fragment_shader_declares_how_its_inputs_spread() {
    let k = compile_graphics(&samples::scene_frag(), &Options::default()).unwrap();
    keep("scene_frag", &k);
    assert_eq!(k.stage, Stage::Fragment);
    let spread = |addr: u16| k.io.inputs.iter().find(|i| i.0 == addr).map(|i| i.1);
    assert_eq!(spread(0x80), Some(Spread::Perspective));
    assert_eq!(spread(0x94), Some(Spread::Perspective));
    assert_eq!(spread(0xa0), Some(Spread::Constant));
    assert_eq!(spread(0x78), Some(Spread::Screen));
    // Multiplies the perspective inputs back.
    assert_eq!(spread(0x7c), Some(Spread::Screen));
    assert!(k.io.colors == 1 && k.io.discards && !k.io.depth);
}

#[test]
fn compute_shaders_stay_out() {
    assert!(compile_graphics(&samples::vector_add(), &Options::default()).is_err());
    assert!(sex_bobbin::compile(&samples::scene_vert()).is_err());
}

#[test]
fn a_fragment_shader_takes_levels_and_slopes_from_its_neighbours() {
    let k = compile_graphics(&samples::textured_frag(), &Options::default()).unwrap();
    keep("textured_frag", &k);
    assert!(k.io.colors == 1 && k.io.depth);
    assert_eq!(k.io.inputs.iter().find(|i| i.0 == 0x90).map(|i| i.1), Some(Spread::Screen));
    let count = |f: &dyn Fn(&sm86::Op) -> bool| k.code.iter().filter(|i| f(&i.op)).count();
    assert_eq!(count(&|o| matches!(o, sm86::Op::Fswzadd { .. })), 6);
    assert_eq!(count(&|o| matches!(o, sm86::Op::Tex { op: sm86::TexOp::SampleBias, .. })), 1);
}

#[test]
fn a_pipeline_keeps_only_what_its_fragment_shader_reads() {
    let (v, f) = compile_pair(&samples::scene_vert(), &samples::scene_frag(), &Options::default()).unwrap();
    assert!(v.io.outputs.contains(&0xa0) && f.io.discards);
    // This one reads other places than the vertex shader writes.
    assert!(compile_pair(&samples::scene_vert(), &samples::textured_frag(), &Options::default()).is_err());
    assert!(compile_pair(&samples::scene_frag(), &samples::scene_vert(), &Options::default()).is_err());
}

#[test]
fn colors_leave_in_the_order_of_their_locations() {
    for max_regs in [16, 24, 255] {
        let k = compile_graphics(&samples::targets_frag(), &Options { max_regs, ..Options::default() }).unwrap();
        if max_regs == 255 {
            keep("targets_frag", &k);
        }
        assert_eq!((k.io.colors, k.io.depth), (0b1101, true));
        assert_eq!((k.header[18], k.header[19]), (0xff0f, 2));
        // Three colors, no sample mask, the depth.
        assert!(k.code.iter().all(|i| !matches!(i.op, sm86::Op::ExitWith { results } if results != 14)));
        assert!(k.regs >= 16);
    }
}

#[test]
fn the_resolve_shaders_compile() {
    let (v, f) = compile_pair(&samples::resolve_vert(), &samples::resolve_frag(), &Options::default()).unwrap();
    keep("resolve_vert", &v);
    keep("resolve_frag", &f);
    assert_eq!((v.io.outputs.len(), f.io.colors), (4, 1));
}

#[test]
fn drawing_shaders_ask_the_ray_tracing_cores() {
    for ray_cores in [false, true] {
        let how = Options { ray_cores, ..Options::default() };
        let (_, f) = compile_pair(&samples::ray_drawn_vert(), &samples::ray_drawn_frag(), &how).unwrap();
        let (v, _) = compile_pair(&samples::ray_vertex_vert(), &samples::ray_vertex_frag(), &how).unwrap();
        for (name, k) in [("ray_drawn_frag", &f), ("ray_vertex_vert", &v)] {
            keep(&format!("{name}_{ray_cores}"), k);
            assert_eq!(k.code.iter().any(|i| matches!(i.op, sm86::Op::TtuGo)), ray_cores, "{name}");
        }
    }
}
