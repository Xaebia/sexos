// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Coverage checks for Ampere `0xC797` SPH v4 / Root ABI (`0x280`), RDNA 3.5
//! (`gfx1151`) heavier 3D scene compilation, and `llvm-mc` verification.
//!
//! SM86 compute/graphics lowering stays untouched vs `origin/master` here so it
//! does not conflict with the active x17 RTX compiler chain (`claude/rtx-zebra-run-x17`)
//! or emit un-oracled `ALD`/`AST`/`KIL`/`TLD`/`REDUX.SUM`/`IDP.4A` encodings.

use sex_bobbin::gfx1151::listing;
use sex_bobbin::scene::{build_heavy_scene, compile_scene_shaders_gfx1151};
use sex_bobbin::sph::{
    Sph, SHADER_TYPE_PIXEL, SHADER_TYPE_VERTEX, SPH_BYTES, SPH_CORE_BYTES, SPH_TYPE_PS,
    SPH_TYPE_VTG, SPH_VERSION_AMPERE,
};
use sex_bobbin::{abi, ShaderStage};

fn llvm_mc_disassemble(bytes: &[u8]) -> Option<Vec<String>> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let spawn = |bin: &str| {
        Command::new(bin)
            .args([
                "-disassemble",
                "-arch=amdgcn",
                "-mcpu=gfx1151",
                "-mattr=+wavefrontsize32,+real-true16",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
    };
    let Ok(mut child) = spawn("llvm-mc").or_else(|_| spawn("/opt/homebrew/bin/llvm-mc")) else {
        return None;
    };
    {
        let stdin = child.stdin.as_mut().unwrap();
        let hex: Vec<String> = bytes.iter().map(|b| format!("0x{b:02x}")).collect();
        stdin.write_all(hex.join(" ").as_bytes()).unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "llvm-mc rejected gfx1151 bytes:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    Some(
        stdout
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect(),
    )
}

#[test]
fn graphics_sph_and_root_abi_match_ampere() {
    assert_eq!(abi::ROOT_SIZE, 0x280, "Satin CB0 ROOT_SIZE must remain 0x280");
    assert_eq!(abi::EXT_PTR, 0x0a0);
    assert_eq!(abi::VIEWPORT, 0x090);

    let vs_sph = Sph::vertex(40, 2, 0b11, true, true, true, false);
    assert_eq!(vs_sph.core_bytes().len(), SPH_CORE_BYTES);
    assert_eq!(vs_sph.to_bytes().len(), SPH_BYTES);
    assert_eq!(vs_sph.get_bits(4, 0), SPH_TYPE_VTG);
    assert_eq!(vs_sph.get_bits(9, 5), SPH_VERSION_AMPERE);
    assert_eq!(vs_sph.get_bits(13, 10), SHADER_TYPE_VERTEX);
    assert_eq!(vs_sph.get_bits(431, 428), 0xf);

    let fs_sph = Sph::fragment(0, 2, 1, true, true, true, false);
    assert_eq!(fs_sph.core_bytes().len(), SPH_CORE_BYTES);
    assert_eq!(fs_sph.to_bytes().len(), SPH_BYTES);
    assert_eq!(fs_sph.get_bits(4, 0), SPH_TYPE_PS);
    assert_eq!(fs_sph.get_bits(9, 5), SPH_VERSION_AMPERE);
    assert_eq!(fs_sph.get_bits(13, 10), SHADER_TYPE_PIXEL);
    assert_eq!(fs_sph.get_bits(579, 576), 0xf);
    assert_eq!(fs_sph.get_bits(15, 15), 1, "fragment SPH kills bit must match OpKill");
}

/// LLVM <23 omits the comma after the `exp` target (`exp pos0 v0, ...`) while
/// LLVM 23+ prints `exp pos0, v0, ...` for the identical encoding.
fn normalize_llvm_alias(line: &str) -> String {
    if let Some(rest) = line.strip_prefix("exp ") {
        if let Some((target, operands)) = rest.split_once(", ") {
            if !target.contains(' ') {
                return format!("exp {target} {operands}");
            }
        }
    }
    line.to_string()
}

#[test]
fn heavy_3d_scene_builds_and_compiles_to_gfx1151() {
    let scene = build_heavy_scene();
    assert!(
        scene.vertices.len() > 100_000,
        "expected >100k vertices, got {}",
        scene.vertices.len()
    );
    assert!(!scene.indices.is_empty());
    assert!(scene.draws.len() >= 4);

    let shaders = compile_scene_shaders_gfx1151().expect("compile_scene_shaders_gfx1151 failed");
    assert_eq!(shaders.cull.stage, ShaderStage::Compute);
    assert_eq!(shaders.vertex.stage, ShaderStage::Vertex);
    assert_eq!(shaders.fragment.stage, ShaderStage::Fragment);
    assert_eq!(shaders.post.stage, ShaderStage::Compute);

    for (name, k) in [
        ("scene_cull", &shaders.cull),
        ("scene_vertex", &shaders.vertex),
        ("scene_fragment", &shaders.fragment),
        ("scene_post", &shaders.post),
    ] {
        assert_eq!(k.bytes.len() % 256, 0, "{name}: must be 256-byte aligned");
        if let Some(theirs) = llvm_mc_disassemble(&k.bytes) {
            let theirs: Vec<String> = theirs
                .iter()
                .map(|l| normalize_llvm_alias(l.trim()))
                .collect();
            let ours: Vec<String> = listing(&k.code)
                .lines()
                .map(|l| normalize_llvm_alias(l.trim()))
                .filter(|l| !l.is_empty())
                .collect();
            assert_eq!(ours, theirs, "{name} disassembly mismatch vs llvm-mc");
        }
    }
}
