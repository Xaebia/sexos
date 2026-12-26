// SPDX-License-Identifier: GPL-3.0-only
//! Security & OOM-bomb regression tests for `sex-3d::io` loaders:
//! PLY, glTF/GLB, FBX (binary & ASCII), PNG/JPEG, STL, and `.blend`.
use base64::Engine as _;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use sex_3d::io::{self, decode_image, encode_png, export, import, no_files, Format};
use sex_3d::math::{Vec2, Vec3};
use sex_3d::mesh::{Face, Mesh};
use sex_3d::primitives;
use sex_3d::scene::{Image, ObjectData, Scene};
use std::io::Write as _;

// ---------------------------------------------------------------------------
// Helpers to craft minimal valid & adversarial binary fixtures.

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + data.len());
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(kind);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
    out
}

fn craft_png(width: u32, height: u32, color_type: u8, interlace: u8, idat: &[u8]) -> Vec<u8> {
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(color_type);
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(interlace);
    out.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    if !idat.is_empty() {
        out.extend_from_slice(&png_chunk(b"IDAT", idat));
    }
    out.extend_from_slice(&png_chunk(b"IEND", &[]));
    out
}

fn craft_fbx_binary_with_array(type_code: u8, array_len: u32, encoding: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(io::fbx::tree::BINARY_MAGIC);
    out.extend_from_slice(&7400u32.to_le_bytes());

    let node_start = out.len();
    out.extend_from_slice(&[0u8; 12]); // end_offset, num_props, prop_list_len
    let name = b"Vertices";
    out.push(name.len() as u8);
    out.extend_from_slice(name);

    let prop_start = out.len();
    out.push(type_code);
    out.extend_from_slice(&array_len.to_le_bytes());
    out.extend_from_slice(&encoding.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    let prop_len = (out.len() - prop_start) as u32;

    let end_offset = out.len() as u32;
    out[node_start..node_start + 4].copy_from_slice(&end_offset.to_le_bytes());
    out[node_start + 4..node_start + 8].copy_from_slice(&1u32.to_le_bytes());
    out[node_start + 8..node_start + 12].copy_from_slice(&prop_len.to_le_bytes());
    out.extend_from_slice(&[0u8; 13]); // null record
    out
}

fn zlib_zeros(nbytes: usize) -> Vec<u8> {
    let mut z = ZlibEncoder::new(Vec::new(), Compression::best());
    let chunk = [0u8; 65536];
    let mut rem = nbytes;
    while rem > 0 {
        let take = rem.min(chunk.len());
        z.write_all(&chunk[..take]).unwrap();
        rem -= take;
    }
    z.finish().unwrap()
}

// ---------------------------------------------------------------------------
// 1. PLY OOM bombs & round-trip.

#[test]
fn ply_55b_vertex_oom_bomb_binary() {
    // ~55 bytes declaring 1 trillion vertices with float x/y/z.
    let bomb = b"ply\nformat binary_little_endian 1.0\nelement vertex 1000000000000\nproperty float x\nproperty float y\nproperty float z\nend_header\n";
    let err = import(bomb, Format::Ply, &no_files).unwrap_err();
    assert!(err.to_string().contains("exceeds limit") || err.to_string().contains("unexpected end of data"), "{err}");
}

#[test]
fn ply_55b_vertex_oom_bomb_zero_props() {
    // 55 bytes declaring 10M vertices with NO properties (twin crack).
    let bomb = b"ply\nformat binary_little_endian 1.0\nelement vertex 10000000\nend_header\n";
    assert!(bomb.len() <= 80);
    let err = import(bomb, Format::Ply, &no_files).unwrap_err();
    assert!(err.to_string().contains("invalid count") || err.to_string().contains("exceeds limit"), "{err}");
}

#[test]
fn ply_face_oom_bomb_within_element_cap() {
    // Within MAX_ELEMENTS (16M), but body has 0 bytes -> rejected before reserve().
    let bomb = b"ply\nformat binary_little_endian 1.0\nelement vertex 10000000\nproperty float x\nproperty float y\nproperty float z\nelement face 10000000\nproperty list uchar uint vertex_indices\nend_header\n";
    let err = import(bomb, Format::Ply, &no_files).unwrap_err();
    assert!(err.to_string().contains("unexpected end of data"), "{err}");
}

#[test]
fn ply_ascii_oom_bomb_rejected() {
    let bomb = b"ply\nformat ascii 1.0\nelement vertex 15000000\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n";
    let err = import(bomb, Format::Ply, &no_files).unwrap_err();
    assert!(err.to_string().contains("unexpected end of data"), "{err}");
}

#[test]
fn ply_list_length_bomb_binary() {
    let mut bytes = b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uint uint vertex_indices\nend_header\n".to_vec();
    bytes.extend_from_slice(&[0u8; 12]); // 1 vertex
    bytes.extend_from_slice(&u32::MAX.to_le_bytes()); // huge list length
    let err = import(&bytes, Format::Ply, &no_files).unwrap_err();
    assert!(err.to_string().contains("invalid list length"), "{err}");
}

#[test]
fn ply_valid_binary_and_ascii_round_trip() {
    let mut mesh = primitives::cube(2.0);
    mesh.loose_edges.push([0, 1]);
    let mut scene = Scene::new();
    scene.add_mesh_object("Cube", mesh.clone());
    for bytes in [export(&scene, Format::Ply).unwrap(), io::ply::export_ascii(&scene)] {
        let back = import(&bytes, Format::Ply, &no_files).unwrap();
        let ObjectData::Mesh(mi) = back.objects[0].data else { panic!("expected mesh") };
        let got = &back.meshes[mi];
        assert_eq!(got.positions, mesh.positions);
        assert_eq!(got.face_count(), mesh.face_count());
        assert_eq!(got.loose_edges, mesh.loose_edges);
    }
}

// ---------------------------------------------------------------------------
// 2. glTF / GLB OOM bombs & round-trip.

#[test]
fn gltf_100b_64gib_oom_bomb_no_buffer_view() {
    // 1. ~100 bytes JSON via inverseBindMatrices (MAT4, 1_000_000_000 * 16 * 4 = 64 GiB).
    let bomb_mat4 = br#"{"asset":{"version":"2.0"},"nodes":[{}],"skins":[{"joints":[0],"inverseBindMatrices":0}],"accessors":[{"componentType":5126,"type":"MAT4","count":1000000000}]}"#;
    let err = import(bomb_mat4, Format::Gltf, &no_files).unwrap_err();
    assert!(err.to_string().contains("exceeds limit") || err.to_string().contains("count"), "{err}");

    // 2. ~100 bytes JSON via POSITION (VEC3, 1_000_000_000 * 3 * 4 = 12 GiB).
    let bomb_vec3 = br#"{"asset":{"version":"2.0"},"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"accessors":[{"componentType":5126,"type":"VEC3","count":1000000000}]}"#;
    let err = import(bomb_vec3, Format::Gltf, &no_files).unwrap_err();
    assert!(err.to_string().contains("exceeds limit") || err.to_string().contains("count"), "{err}");
}

#[test]
fn gltf_unbacked_medium_count_oom_bomb() {
    // Missing bufferView with count within MAX_ACCESSOR_ELEMENTS (10M VEC3 = 120 MiB > 4 MiB cap).
    let bomb = br#"{"asset":{"version":"2.0"},"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"accessors":[{"componentType":5126,"type":"VEC3","count":10000000}]}"#;
    let err = import(bomb, Format::Gltf, &no_files).unwrap_err();
    assert!(err.to_string().contains("unbacked accessor"), "{err}");
}

#[test]
fn gltf_backed_oom_bomb_checked_before_alloc() {
    // Tiny 12-byte bufferView, accessor claims 10_000_000 VEC3s (120 MiB).
    let b64 = base64::engine::general_purpose::STANDARD.encode([0u8; 12]);
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],"buffers":[{{"byteLength":12,"uri":"data:application/octet-stream;base64,{b64}"}}],"bufferViews":[{{"buffer":0,"byteLength":12}}],"accessors":[{{"bufferView":0,"componentType":5126,"type":"VEC3","count":10000000}}]}}"#
    );
    let err = import(json.as_bytes(), Format::Gltf, &no_files).unwrap_err();
    assert!(err.to_string().contains("reads"), "{err}");
}

#[test]
fn gltf_stride_offset_and_buffer_view_overflow_no_panic() {
    let b64 = base64::engine::general_purpose::STANDARD.encode([0u8; 16]);
    // bufferView offset + length overflow previously panicked inside format!().
    let bv_overflow = format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":16,"uri":"data:application/octet-stream;base64,{b64}"}}],"bufferViews":[{{"buffer":0,"byteOffset":18446744073709551615,"byteLength":16}}]}}"#
    );
    assert!(import(bv_overflow.as_bytes(), Format::Gltf, &no_files).is_err());

    // Accessor byteOffset + stride*(count-1) + elem overflow.
    let acc_overflow = format!(
        r#"{{"asset":{{"version":"2.0"}},"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],"buffers":[{{"byteLength":16,"uri":"data:application/octet-stream;base64,{b64}"}}],"bufferViews":[{{"buffer":0,"byteLength":16,"byteStride":1000000000000}}],"accessors":[{{"bufferView":0,"byteOffset":18446744073709551600,"componentType":5126,"type":"VEC3","count":10000000}}]}}"#
    );
    assert!(import(acc_overflow.as_bytes(), Format::Gltf, &no_files).is_err());
}

#[test]
fn gltf_sparse_overflow_and_huge_joints_oom_bomb() {
    // JOINTS_0 with u32 joint index 4_000_000_000 previously pushed 4B Strings.
    let mut bin = Vec::new();
    for v in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    // 3 vertices * 4 u32 joints = 48 bytes; put 4_000_000_000 as joint 0.
    bin.extend_from_slice(&4_000_000_000u32.to_le_bytes());
    bin.extend_from_slice(&[0u8; 44]);
    // 3 vertices * 4 f32 weights = 48 bytes; weight 1.0 on joint 0.
    bin.extend_from_slice(&1.0f32.to_le_bytes());
    bin.extend_from_slice(&[0u8; 44]);
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);
    let json = format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "nodes": [{{"mesh": 0}}],
          "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}}}}]}}],
          "buffers": [{{"byteLength": {}, "uri": "data:application/octet-stream;base64,{b64}"}}],
          "bufferViews": [
            {{"buffer": 0, "byteOffset": 0, "byteLength": 36}},
            {{"buffer": 0, "byteOffset": 36, "byteLength": 48}},
            {{"buffer": 0, "byteOffset": 84, "byteLength": 48}}
          ],
          "accessors": [
            {{"bufferView": 0, "componentType": 5126, "type": "VEC3", "count": 3}},
            {{"bufferView": 1, "componentType": 5125, "type": "VEC4", "count": 3}},
            {{"bufferView": 2, "componentType": 5126, "type": "VEC4", "count": 3}}
          ]
        }}"#,
        bin.len()
    );
    let err = import(json.as_bytes(), Format::Gltf, &no_files).unwrap_err();
    assert!(err.to_string().contains("joint index"), "{err}");
}

#[test]
fn glb_chunk_length_overflow_no_panic() {
    let mut glb = b"glTF".to_vec();
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&64u32.to_le_bytes());
    glb.extend_from_slice(&u32::MAX.to_le_bytes()); // chunk len
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // JSON chunk
    glb.extend_from_slice(b"{}");
    assert!(import(&glb, Format::Glb, &no_files).is_err());
}

#[test]
fn gltf_valid_unbacked_sparse_and_glb_round_trip() {
    // Valid glTF with a small unbacked (no bufferView) sparse POSITION accessor.
    let mut bin = Vec::new();
    bin.extend_from_slice(&[1u8, 2u8, 0, 0]); // sparse indices
    for v in [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0] {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);
    let json = format!(
        r#"{{
          "asset": {{"version": "2.0"}},
          "nodes": [{{"name": "SparseTri", "mesh": 0}}],
          "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}}}]}}],
          "buffers": [{{"byteLength": {}, "uri": "data:application/octet-stream;base64,{b64}"}}],
          "bufferViews": [
            {{"buffer": 0, "byteOffset": 0, "byteLength": 4}},
            {{"buffer": 0, "byteOffset": 4, "byteLength": 24}}
          ],
          "accessors": [{{
            "componentType": 5126, "type": "VEC3", "count": 3,
            "sparse": {{
              "count": 2,
              "indices": {{"bufferView": 0, "componentType": 5121}},
              "values": {{"bufferView": 1}}
            }}
          }}]
        }}"#,
        bin.len()
    );
    let s = import(json.as_bytes(), Format::Gltf, &no_files).unwrap();
    let ObjectData::Mesh(mi) = s.objects[0].data else { panic!("expected mesh") };
    assert_eq!(s.meshes[mi].vertex_count(), 3);
    assert_eq!(s.meshes[mi].face_count(), 1);

    // GLB round-trip.
    let glb = export(&Scene::startup(), Format::Glb).unwrap();
    let back = import(&glb, Format::Glb, &no_files).unwrap();
    assert_eq!(back.objects.len(), Scene::startup().objects.len());
}

// ---------------------------------------------------------------------------
// 3. FBX OOM bombs & round-trip.

#[test]
fn fbx_binary_2gib_array_header_bomb() {
    // 1 << 28 f64 elements = 2 GiB declared with 2-byte payload.
    let bomb = craft_fbx_binary_with_array(b'd', 1 << 28, 1, &[0x78, 0x9c]);
    let err = io::fbx::tree::parse(&bomb).unwrap_err();
    assert!(err.contains("too large") || err.contains("exceeds limit"), "{err}");
}

#[test]
fn fbx_binary_within_cap_corrupt_zlib_no_prealloc() {
    // 16_000_000 f64s = 128 MiB declared (at cap), 2-byte corrupt zlib -> fails fast with tiny alloc.
    let bomb = craft_fbx_binary_with_array(b'd', 16_000_000, 1, &[0x78, 0x9c]);
    assert!(io::fbx::tree::parse(&bomb).is_err());
}

#[test]
fn fbx_binary_zlib_bomb_exceeds_declared_size() {
    // Zlib stream decompresses to 256 KiB, but header declares only 4 f64s (32 bytes).
    let payload = zlib_zeros(256 * 1024);
    let bomb = craft_fbx_binary_with_array(b'd', 4, 1, &payload);
    let err = io::fbx::tree::parse(&bomb).unwrap_err();
    assert!(err.contains("more than expected") || err.contains("holds"), "{err}");
}

#[test]
fn fbx_binary_raw_array_size_mismatch_rejected() {
    let bomb = craft_fbx_binary_with_array(b'd', 1_000_000, 0, &[0u8; 8]);
    let err = io::fbx::tree::parse(&bomb).unwrap_err();
    assert!(err.contains("expected"), "{err}");
}

#[test]
fn fbx_ascii_array_count_oom_bomb() {
    // 28-byte ASCII FBX declaring *268435456 previously pre-allocated 2 GiB.
    let bomb = b"Vertices: *268435456 { a: }\n";
    assert!(io::fbx::tree::parse(bomb).is_err());
    // Also test a count within MAX_ARRAY (15M) on tiny empty input: must not allocate 120 MiB.
    let bomb2 = b"Vertices: *15000000 { a: }\n";
    let doc = io::fbx::tree::parse(bomb2).unwrap();
    assert_eq!(doc.nodes[0].props[0].to_i64s().unwrap().len(), 0);
}

#[test]
fn fbx_polygon_vertex_index_i64_min_no_panic() {
    // ASCII FBX with i64::MIN in PolygonVertexIndex previously panicked on `-raw - 1`.
    let text = r#"; FBX 7.4.0 project file
FBXHeaderExtension: { FBXVersion: 7400 }
Objects: {
    Geometry: 10, "Geometry::Bad", "Mesh" {
        Vertices: *9 { a: 0,0,0, 1,0,0, 0,1,0 }
        PolygonVertexIndex: *3 { a: 0, 1, -9223372036854775808 }
    }
    Model: 20, "Model::Bad", "Mesh" {}
}
Connections: {
    C: "OO", 10, 20
    C: "OO", 20, 0
}
"#;
    let err = import(text.as_bytes(), Format::Fbx, &no_files).unwrap_err();
    assert!(err.to_string().contains("out of range"), "{err}");
}

#[test]
fn fbx_valid_binary_round_trip() {
    let mut scene = Scene::startup();
    let mut tex = Image::new("checker", 2, 2);
    tex.pixels = vec![[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]];
    scene.images.push(tex);
    scene.materials[0].base_color_texture = Some(0);
    let bytes = export(&scene, Format::Fbx).unwrap();
    let back = import(&bytes, Format::Fbx, &no_files).unwrap();
    assert_eq!(back.objects.len(), scene.objects.len());
    assert_eq!(back.images.len(), 1);
    assert_eq!((back.images[0].width, back.images[0].height), (2, 2));
}

// ---------------------------------------------------------------------------
// 4. PNG / JPEG OOM bombs & valid round-trips.

#[test]
fn png_oversized_dimensions_ihdr_bomb() {
    // 67-byte PNG with valid IHDR + minimal IDAT claiming 1_000_000 x 1_000_000 RGBA (~4 TiB).
    let idat = zlib_zeros(1);
    let bomb = craft_png(1_000_000, 1_000_000, 6, 0, &idat);
    assert!(bomb.len() < 100);
    let err = decode_image("bomb.png", &bomb).unwrap_err();
    assert!(err.contains("exceed limit"), "{err}");
}

#[test]
fn png_16384x16384_pixel_budget_bomb() {
    // Valid per-axis dimension (16384), but 268M pixels = 4.3 GiB as [f32; 4].
    // Test both non-interlaced and Adam7 interlaced.
    let idat = zlib_zeros(1);
    for interlace in [0u8, 1u8] {
        let bomb = craft_png(16_384, 16_384, 6, interlace, &idat);
        let err = decode_image("huge.png", &bomb).unwrap_err();
        assert!(err.contains("exceeds limit"), "interlace={interlace}: {err}");
    }
}

#[test]
fn png_zero_dimensions_rejected() {
    let idat = zlib_zeros(1);
    let bomb = craft_png(0, 16, 6, 0, &idat);
    assert!(decode_image("zero.png", &bomb).is_err());
}

#[test]
fn png_truncated_4096x4096_fails_without_huge_alloc() {
    // 4096x4096 is at the pixel budget, with a tiny IDAT -> fails immediately on row 0 without 64 MiB alloc.
    let idat = zlib_zeros(16);
    let bomb = craft_png(4096, 4096, 6, 0, &idat);
    assert!(decode_image("trunc.png", &bomb).is_err());
}

#[test]
fn png_zlib_bomb_rejected() {
    // 10_000 x 10_000 = 100M pixels (> 16.7M cap) with compressed zero scanlines.
    let idat = zlib_zeros(1024 * 1024);
    let bomb = craft_png(10_000, 10_000, 2, 0, &idat);
    let err = decode_image("zlib_bomb.png", &bomb).unwrap_err();
    assert!(err.contains("exceeds limit"), "{err}");
}

#[test]
fn jpeg_oversized_sof_bomb() {
    // Minimal JPEG SOI + SOF0 declaring 65535 x 65535 (3 components) + EOI.
    let bomb: Vec<u8> = vec![
        0xff, 0xd8, // SOI
        0xff, 0xc0, 0x00, 0x11, // SOF0, len = 17
        0x08, // 8-bit precision
        0xff, 0xff, // height = 65535
        0xff, 0xff, // width = 65535
        0x03, // 3 components
        0x01, 0x11, 0x00,
        0x02, 0x11, 0x01,
        0x03, 0x11, 0x01,
        0xff, 0xd9, // EOI
    ];
    let err = decode_image("bomb.jpg", &bomb).unwrap_err();
    assert!(err.contains("JPEG"), "{err}");
}

#[test]
fn png_valid_non_interlaced_and_interlaced_round_trip() {
    // Standard encode_png -> decode_image round-trip.
    let mut img = Image::new("grad", 4, 3);
    img.pixels = (0..12)
        .map(|i| [i as f32 / 11.0, 1.0 - i as f32 / 11.0, 0.25, if i % 2 == 0 { 1.0 } else { 0.5 }])
        .collect();
    let encoded = encode_png(&img);
    let decoded = decode_image("grad", &encoded).unwrap();
    assert_eq!((decoded.width, decoded.height), (4, 3));
    for (a, b) in img.pixels.iter().zip(&decoded.pixels) {
        for c in 0..4 {
            assert!((a[c] - b[c]).abs() < 0.01, "{a:?} vs {b:?}");
        }
    }

    // Valid Adam7 interlaced 2x2 RGBA PNG (exercises the interlaced decode branch).
    // For a 2x2 image, Adam7 passes with non-zero dimensions are:
    // Pass 1 (0,0): 1x1 -> filter 0 + 4 bytes
    // Pass 5 (0,1): 1x1 -> filter 0 + 4 bytes (Wait: Adam7 for 2x2:
    //   Pass 1: (0,0) -> 1x1
    //   Pass 2: (4,0) -> empty
    //   Pass 3: (0,4) -> empty
    //   Pass 4: (2,0) -> empty
    //   Pass 5: (0,2) -> empty
    //   Pass 6: (1,0) -> 1x1 (col 1, row 0)
    //   Pass 7: (0,1) -> 2x1 (cols 0..2, row 1)
    // )
    let mut raw = Vec::new();
    raw.extend_from_slice(&[0, 255, 0, 0, 255]); // Pass 1: (0,0) = red
    raw.extend_from_slice(&[0, 0, 255, 0, 255]); // Pass 6: (1,0) = green
    raw.extend_from_slice(&[0, 0, 0, 255, 255, 255, 255, 255, 255]); // Pass 7: (0,1)=blue, (1,1)=white
    let mut z = ZlibEncoder::new(Vec::new(), Compression::default());
    z.write_all(&raw).unwrap();
    let idat = z.finish().unwrap();
    let interlaced = craft_png(2, 2, 6, 1, &idat);
    let dec = decode_image("interlaced", &interlaced).unwrap();
    assert_eq!((dec.width, dec.height), (2, 2));
    assert!((dec.pixels[0][0] - 1.0).abs() < 1e-4 && dec.pixels[0][1] < 1e-4); // red
    assert!((dec.pixels[1][1] - 1.0).abs() < 1e-4 && dec.pixels[1][0] < 1e-4); // green
    assert!((dec.pixels[2][2] - 1.0).abs() < 1e-4 && dec.pixels[2][0] < 1e-4); // blue
    assert!((dec.pixels[3][0] - 1.0).abs() < 1e-4 && (dec.pixels[3][2] - 1.0).abs() < 1e-4); // white
}

// ---------------------------------------------------------------------------
// 5. Sibling loaders (STL, .blend).

#[test]
fn stl_truncated_header_bomb_rejected() {
    let mut bytes = vec![b' '; 80];
    bytes.extend_from_slice(&u32::MAX.to_le_bytes());
    let err = import(&bytes, Format::Stl, &no_files).unwrap_err();
    assert!(err.to_string().contains("declares"), "{err}");
}

#[test]
fn blend_corrupt_compressed_headers_rejected() {
    // Truncated gzip & zstd headers must return Err without panic or OOM.
    assert!(import(&[0x1f, 0x8b, 0x08, 0x00], Format::Blend, &no_files).is_err());
    assert!(import(&[0x28, 0xb5, 0x2f, 0xfd, 0x00], Format::Blend, &no_files).is_err());
}

#[test]
fn ply_multi_vertex_element_and_uv_corner_round_trip() {
    // 1. Canonical binary little-endian corner texcoord round-trip.
    let mut m = Mesh::new();
    m.positions = vec![Vec3::ZERO, Vec3::X, Vec3::Y];
    let mut f = Face::new(vec![0, 1, 2]);
    f.uvs = vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)];
    m.faces.push(f);
    let mut s = Scene::new();
    s.add_mesh_object("Tri", m.clone());
    let bin = export(&s, Format::Ply).unwrap();
    let back = import(&bin, Format::Ply, &no_files).unwrap();
    let ObjectData::Mesh(mi) = back.objects[0].data else { panic!("expected mesh") };
    assert_eq!(back.meshes[mi].faces[0].uvs, m.faces[0].uvs);

    // 2. Binary big-endian with two separate `element vertex` blocks and an odd-length `texcoord` list.
    let mut be = b"ply\nformat binary_big_endian 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar uint vertex_indices\nproperty list uchar float texcoord\nend_header\n".to_vec();
    for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for c in p {
            be.extend_from_slice(&c.to_be_bytes());
        }
    }
    be.push(3);
    for idx in [0u32, 1, 2] {
        be.extend_from_slice(&idx.to_be_bytes());
    }
    // 7 floats = 3 UV pairs + 1 odd trailing float (discarded cleanly).
    be.push(7);
    for v in [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 99.0] {
        be.extend_from_slice(&v.to_be_bytes());
    }
    let back_be = import(&be, Format::Ply, &no_files).unwrap();
    let ObjectData::Mesh(mi) = back_be.objects[0].data else { panic!("expected mesh") };
    assert_eq!(back_be.meshes[mi].vertex_count(), 3);
    assert_eq!(back_be.meshes[mi].faces[0].uvs, vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)]);
}

// ---------------------------------------------------------------------------
// 6. GAP_AUDITOR PoC regressions.

#[test]
fn gltf_zero_count_oob_byte_offset_no_panic() {
    // PoC #1: count == 0 with byteOffset == 9999 on a 16-byte bufferView previously panicked
    // in read_f32's fast path (`bytes[9999..9999]`).
    let b64 = base64::engine::general_purpose::STANDARD.encode([0u8; 16]);
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],"buffers":[{{"byteLength":16,"uri":"data:application/octet-stream;base64,{b64}"}}],"bufferViews":[{{"buffer":0,"byteLength":16}}],"accessors":[{{"bufferView":0,"byteOffset":9999,"componentType":5126,"type":"VEC3","count":0}}]}}"#
    );
    let err = import(json.as_bytes(), Format::Gltf, &no_files).unwrap_err();
    assert!(err.to_string().contains("reads"), "{err}");
}

#[test]
fn fbx_binary_end_before_pos_no_panic() {
    // PoC #2a: node with start < end < start + 13 + nlen previously underflowed `end - self.pos`.
    let mut out = Vec::new();
    out.extend_from_slice(io::fbx::tree::BINARY_MAGIC);
    out.extend_from_slice(&7400u32.to_le_bytes());
    let start = out.len() as u32; // 27
    // end = 30 > start (27), but header (13) + name (4) puts pos at 44 > 30.
    out.extend_from_slice(&(start + 3).to_le_bytes()); // end_offset
    out.extend_from_slice(&1u32.to_le_bytes()); // num_props
    out.extend_from_slice(&0u32.to_le_bytes()); // prop_list_len
    out.push(4); // name len
    out.extend_from_slice(b"Node");
    out.extend_from_slice(&[0u8; 16]);
    let err = io::fbx::tree::parse(&out).unwrap_err();
    assert!(err.contains("invalid end offset"), "{err}");
}

#[test]
fn fbx_binary_overlapping_node_rewind_rejected() {
    // PoC #2b: overlapping nodes where each node's `enc = 0` array payload reads past `end`
    // and then rewinds `self.pos = end` into the next node header, amplifying 100 KB -> 141 MiB.
    let mut out = Vec::new();
    out.extend_from_slice(io::fbx::tree::BINARY_MAGIC);
    out.extend_from_slice(&7400u32.to_le_bytes());
    let count = 2000u32;
    let header_size = 13 + 1; // 12 + 1 + 1-byte name "A"
    let prop_header = 1 + 12; // 'd' + len + enc + clen
    let node_stride = header_size + prop_header; // 27 bytes per overlapping node
    let array_elems = 8000u32; // 64 KiB array payload overlapping subsequent nodes
    let array_bytes = array_elems * 8;
    for i in 0..count {
        let start = out.len() as u32;
        let end = start + node_stride as u32; // ends BEFORE array payload!
        out.extend_from_slice(&end.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // 1 prop
        out.extend_from_slice(&0u32.to_le_bytes());
        out.push(1);
        out.push(b'A');
        out.push(b'd');
        out.extend_from_slice(&array_elems.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // enc = 0
        out.extend_from_slice(&array_bytes.to_le_bytes());
        if i + 1 == count {
            out.resize(out.len() + array_bytes as usize, 0);
        }
    }
    out.extend_from_slice(&[0u8; 13]);
    let err = io::fbx::tree::parse(&out).unwrap_err();
    assert!(err.contains("truncated") || err.contains("overruns") || err.contains("too many properties"), "{err}");
}

#[test]
fn gltf_primitive_amplification_unbacked_and_backed_capped() {
    // PoC #3: 1,000 primitives referencing ONE 4 MiB unbacked accessor (~30 KB JSON -> 4+ GiB without cumulative budget).
    let prims = vec![r#"{"attributes":{"POSITION":0}}"#; 1000].join(",");
    let unbacked = format!(
        r#"{{"asset":{{"version":"2.0"}},"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{prims}]}}],"accessors":[{{"componentType":5126,"type":"VEC3","count":349525}}]}}"#
    );
    let err = import(unbacked.as_bytes(), Format::Gltf, &no_files).unwrap_err();
    assert!(err.to_string().contains("cumulative unbacked") || err.to_string().contains("vertex count exceeds"), "{err}");

    // Also verify backed-accessor primitive amplification (200 primitives x 100_000 verts = 20M > 16M cap).
    let verts = 100_000usize;
    let bin = vec![0u8; verts * 12];
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);
    let prims2 = vec![r#"{"attributes":{"POSITION":0}}"#; 200].join(",");
    let backed = format!(
        r#"{{"asset":{{"version":"2.0"}},"nodes":[{{"mesh":0}}],"meshes":[{{"primitives":[{prims2}]}}],"buffers":[{{"byteLength":{},"uri":"data:application/octet-stream;base64,{b64}"}}],"bufferViews":[{{"buffer":0,"byteLength":{}}}],"accessors":[{{"bufferView":0,"componentType":5126,"type":"VEC3","count":{verts}}}]}}"#,
        bin.len(),
        bin.len()
    );
    let err = import(backed.as_bytes(), Format::Gltf, &no_files).unwrap_err();
    assert!(err.to_string().contains("total vertex count exceeds limit"), "{err}");
}
