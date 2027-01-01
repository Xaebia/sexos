// SPDX-License-Identifier: GPL-3.0-only
//! The 3D view's "Solid" mode (Workbench): a multithreaded, tiled CPU
//! rasterizer.
//!
//! [`ViewportScene`] caches the evaluated, triangulated, world-space geometry
//! of a scene (rebuild it when the scene changes; [`ViewportScene::sync_selection`]
//! is enough for selection changes, [`ViewportScene::patch_object`] for
//! sculpting). [`ViewportScene::draw`] renders it from an orbit
//! [`ViewCamera`], [`ViewportScene::draw_camera`] from any [`RasterCamera`]:
//!
//! 1. culling: objects whose bounds are outside the view frustum are skipped
//!    entirely;
//! 2. vertex stage: every remaining vertex to view space, with the studio
//!    lighting of smooth normals (parallel chunks);
//! 3. setup stage: per triangle lighting at the corners (headlight, key,
//!    fill, rim and specular on the Workbench colour), back-face culling,
//!    near clipping, projection, fixed-point edge setup and binning into
//!    32 x 32 pixel tiles (parallel pieces, see `raster`);
//! 4. raster stage: each tile is owned by one worker which depth tests its
//!    triangles into a per-tile visibility buffer (nearest triangle id);
//!    X-ray accumulates every fragment with weighted blended transparency;
//! 5. resolve: per pixel, the triangle's perspective-correct barycentrics
//!    interpolate the lit corner colours (or the texture, or a MatCap from
//!    the interpolated normal), with the shadow map; then cavity, object
//!    outlines, the floor grid, axes, gizmos and the wireframe as
//!    depth-tested lines, and Blender's orange silhouette of selected objects.
//!
//! The output does not depend on the thread count. No allocation happens
//! per pixel or per triangle in the hot loops; per-frame buffers are reused.
use super::bvh::{Bvh, TriGeom};
use super::raster::{fceil, ffloor, split_ranges, Bins, Facing, Layout, RasterCamera, SVert, SetupTri, NO_ID, TILE, TILE_PX};
use super::shadow::ShadowMap;
use super::tonemap::srgb_encode;
use super::workbench::{self, CavityType, ColorType, Lighting, Workbench};
use super::{parallel_for_each, resolve_threads};
use crate::math::{Aabb, Vec2, Vec3};
use crate::mesh::{Mesh, Tri};
use crate::nodes::Prop;
use crate::scene::{Image, ObjectData, Scene};
use std::sync::{Mutex, OnceLock};

const _: () = assert!(TILE == 32);

/// Orbit view: the camera circles `target` at `distance`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewCamera {
    pub target: Vec3,
    pub distance: f32,
    /// Azimuth in radians around +Z, measured from +X.
    pub yaw: f32,
    /// Elevation in radians above the XY plane.
    pub pitch: f32,
    /// Vertical field of view in radians.
    pub fov_y: f32,
    pub ortho: bool,
}

impl Default for ViewCamera {
    /// Roughly Blender's startup view, looking at the origin from +X -Y +Z
    /// (a little above and beside the startup camera, which stays in view).
    fn default() -> Self {
        ViewCamera { target: Vec3::ZERO, distance: 15.0, yaw: -0.6, pitch: 0.55, fov_y: 0.7, ortho: false }
    }
}

impl ViewCamera {
    /// Unit vector from the target towards the eye.
    pub fn back(&self) -> Vec3 {
        let (sp, cp) = self.pitch.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(cp * cy, cp * sy, sp)
    }
    pub fn right(&self) -> Vec3 {
        Vec3::new(-self.yaw.sin(), self.yaw.cos(), 0.0)
    }
    pub fn up(&self) -> Vec3 {
        self.back().cross(self.right())
    }
    pub fn eye(&self) -> Vec3 {
        self.target + self.back() * self.distance
    }
    /// Frame `bounds` (keeps the angles).
    pub fn frame(&mut self, bounds: Aabb) {
        if bounds.is_empty() {
            return;
        }
        self.target = bounds.center();
        let r = (bounds.size().length() * 0.5).max(1e-3);
        self.distance = r / (self.fov_y * 0.5).sin().max(1e-3) * 1.1;
    }
    fn tan_half(&self) -> f32 {
        (self.fov_y.clamp(1e-3, 3.0) * 0.5).tan()
    }
    /// World-space ray through pixel position (`x`, `y`) of a `w` x `h` view.
    pub fn ray(&self, x: f32, y: f32, w: u32, h: u32) -> (Vec3, Vec3) {
        let aspect = w as f32 / h.max(1) as f32;
        let sx = 2.0 * x / w.max(1) as f32 - 1.0;
        let sy = 1.0 - 2.0 * y / h.max(1) as f32;
        let (right, up, back) = (self.right(), self.up(), self.back());
        let t = self.tan_half();
        if self.ortho {
            let half = self.distance * t;
            let o = self.eye() + right * (sx * half * aspect) + up * (sy * half) + back * (self.distance * 1000.0);
            (o, -back)
        } else {
            (self.eye(), (-back + right * (sx * t * aspect) + up * (sy * t)).normalize())
        }
    }
}

/// Viewport drawing options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewportSettings {
    pub width: u32,
    pub height: u32,
    /// Draw every mesh edge on top of the shading.
    pub wireframe: bool,
    /// Floor grid and the X/Y axis lines.
    pub grid: bool,
    /// Skip triangles facing away from the view.
    pub backface_culling: bool,
    /// 0 = all cores.
    pub threads: usize,
    /// A flat background colour (display-space RGB 0..1) instead of the
    /// default vertical gradient, like Blender 4.x's "Single Color" theme.
    pub background: Option<[f32; 3]>,
    /// Lighting, colour and the Workbench options.
    pub workbench: Workbench,
    /// Background pixels get alpha 0.
    pub transparent: bool,
    /// Gizmos of lights, cameras and empties, loose edges and selection outlines.
    pub overlays: bool,
    /// Attenuate the ground plane (`z = 0`) where scene geometry casts shadows.
    pub shadow_catcher: bool,
    /// Darkness factor of ground shadow-catcher attenuation in `0..=1`.
    pub shadow_catcher_intensity: f32,
}

impl Default for ViewportSettings {
    fn default() -> Self {
        ViewportSettings {
            width: 1280,
            height: 720,
            wireframe: false,
            grid: true,
            backface_culling: false,
            threads: 0,
            background: None,
            workbench: Workbench::default(),
            transparent: false,
            overlays: true,
            shadow_catcher: false,
            shadow_catcher_intensity: 0.55,
        }
    }
}

const BG_TOP: [f32; 3] = [0.28, 0.28, 0.28];
const BG_BOTTOM: [f32; 3] = [0.20, 0.20, 0.20];
const SELECT: [f32; 3] = [0.93, 0.36, 0.0];
const ACTIVE: [f32; 3] = [1.0, 0.63, 0.16];
const WIRE: [f32; 3] = [0.0, 0.0, 0.0];
const GIZMO: [f32; 3] = [0.05, 0.05, 0.05];
const NONE: u32 = u32::MAX;

#[inline(always)]
fn is_finite_vec3(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

#[inline(always)]
fn cam_is_finite(c: &RasterCamera) -> bool {
    is_finite_vec3(c.eye)
        && is_finite_vec3(c.right)
        && is_finite_vec3(c.up)
        && is_finite_vec3(c.back)
        && c.scale.is_finite()
        && c.scale > 0.0
        && c.cx.is_finite()
        && c.cy.is_finite()
        && c.near.is_finite()
        && c.near > 0.0
}

#[derive(Clone, Copy, Debug)]
struct VTri {
    v: [u32; 3],
    /// Display-space material base colour.
    color: Vec3,
    smooth: bool,
    /// Object slot in [`ViewportScene::objects`].
    obj: u32,
    /// Index into [`ViewportScene::corner_colors`] (NONE: none).
    corners: u32,
    /// Index into [`ViewportScene::attr_colors`] (NONE: none).
    attr: u32,
    /// Index into [`ViewportScene::tex_uvs`] (NONE: no texture).
    tex: u32,
}

/// Per-object display extras: corner colours (Vertex Paint, the sculpt mask
/// and face sets) and hiding sculpt-hidden faces.
#[derive(Clone, Debug, Default)]
pub struct ObjectOverlay {
    /// Linear RGB base colour per triangle corner, in the order of
    /// `Mesh::triangulate` of the evaluated mesh (replaces the material).
    pub corner_colors: Option<Vec<[[f32; 3]; 3]>>,
    /// Leave out faces flagged in `Mesh::hidden_faces`.
    pub hide_hidden: bool,
}

#[derive(Clone, Copy, Debug)]
struct ObjInfo {
    /// Index into `Scene::objects`.
    index: usize,
    selected: bool,
    active: bool,
    /// First vertex and vertex count in [`ViewportScene::positions`].
    verts: (u32, u32),
    /// First triangle and triangle count in [`ViewportScene::tris`].
    tris: (u32, u32),
    /// First mesh edge and edge count in [`ViewportScene::edges`].
    edges: (u32, u32),
    /// First loose edge and count in [`ViewportScene::loose`].
    loose: (u32, u32),
    /// World matrix and its normal matrix (meshes).
    world: crate::math::Mat4,
    normal: crate::math::Mat4,
    smooth: bool,
    /// World-space bounds of the cached vertices.
    bounds: Aabb,
    /// Display colour for Random colouring.
    random: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct Line {
    a: Vec3,
    b: Vec3,
    color: [f32; 3],
    alpha: f32,
}

/// An image reduced for the Texture colour mode (display RGB, at most 256
/// pixels a side, point sampled).
#[derive(Clone, Debug)]
struct DispTex {
    w: usize,
    h: usize,
    px: Vec<Vec3>,
}

impl DispTex {
    fn from(img: &Image) -> Option<DispTex> {
        let (iw, ih) = (img.width as usize, img.height as usize);
        if iw == 0 || ih == 0 || img.pixels.len() != iw * ih {
            return None;
        }
        let (w, h) = (iw.min(256), ih.min(256));
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            let sy = (y * ih / h) * iw;
            for x in 0..w {
                let p = img.pixels[sy + x * iw / w];
                let ch = |v: f32| if v.is_finite() { srgb_encode(v.clamp(0.0, 1.0)) } else { 0.0 };
                px.push(Vec3::new(ch(p[0]), ch(p[1]), ch(p[2])));
            }
        }
        Some(DispTex { w, h, px })
    }
    /// Bilinear, repeating; v = 0 at the bottom like the renderer.
    #[inline]
    fn sample(&self, u: f32, v: f32) -> Vec3 {
        if !(u.is_finite() && v.is_finite()) {
            return Vec3::ZERO;
        }
        #[inline(always)]
        fn fract(t: f32) -> f32 {
            if t.abs() < 1e9 { t - ffloor(t) } else { t - t.floor() }
        }
        let (wf, hf) = (self.w as f32, self.h as f32);
        let x = fract(u) * wf - 0.5;
        let y = (1.0 - fract(v)) * hf - 0.5;
        let (x0, y0) = (ffloor(x), ffloor(y));
        let (fx, fy) = (x - x0, y - y0);
        let wrap = |i: i64, n: usize| -> (usize, usize) {
            let i0 = if i < 0 {
                (i.rem_euclid(n as i64)) as usize
            } else if (i as usize) < n {
                i as usize
            } else {
                (i as usize) % n
            };
            let i1 = if i0 + 1 < n { i0 + 1 } else { 0 };
            (i0, i1)
        };
        let (xi0, xi1) = wrap(x0 as i64, self.w);
        let (yi0, yi1) = wrap(y0 as i64, self.h);
        let r0 = yi0 * self.w;
        let r1 = yi1 * self.w;
        let c0 = self.px[r0 + xi0] * (1.0 - fx) + self.px[r0 + xi1] * fx;
        let c1 = self.px[r1 + xi0] * (1.0 - fx) + self.px[r1 + xi1] * fx;
        c0 * (1.0 - fy) + c1 * fy
    }
}

/// The image a material shows in Texture colour mode: its base colour
/// texture, else the first Image Texture node's image.
fn material_image(m: &crate::scene::Material) -> Option<usize> {
    m.base_color_texture.or_else(|| {
        m.node_tree.as_ref()?.nodes.iter().filter(|n| n.idname == "ShaderNodeTexImage" && !n.mute).find_map(|n| match n.prop("image") {
            Some(Prop::Id(Some(i))) => Some(*i),
            _ => None,
        })
    })
}

/// Cached viewport geometry for one scene state.
#[derive(Debug, Default)]
pub struct ViewportScene {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    tris: Vec<VTri>,
    /// Mesh edges (unique), with their object slot, for the wireframe.
    edges: Vec<([u32; 2], u32)>,
    /// Loose edges (always drawn).
    loose: Vec<([u32; 2], u32)>,
    objects: Vec<ObjInfo>,
    /// Gizmos of lights, cameras and empties: (object slot, world origin, world lines).
    gizmos: Vec<(u32, Vec3, Vec<(Vec3, Vec3)>)>,
    /// Display-space corner colours of triangles with an overlay.
    corner_colors: Vec<[Vec3; 3]>,
    /// Display-space corner colours of the meshes' colour attributes.
    attr_colors: Vec<[Vec3; 3]>,
    /// Corner UVs and texture of triangles whose material has an image.
    tex_uvs: Vec<([Vec2; 3], u32)>,
    textures: Vec<DispTex>,
    /// World bounds of all mesh geometry.
    bounds: Aabb,
    /// Bumped by every geometry patch (keeps the shadow map & pick BVH current).
    generation: u64,
    scratch: Mutex<Scratch>,
}

impl Clone for ViewportScene {
    fn clone(&self) -> Self {
        ViewportScene {
            positions: self.positions.clone(),
            normals: self.normals.clone(),
            tris: self.tris.clone(),
            edges: self.edges.clone(),
            loose: self.loose.clone(),
            objects: self.objects.clone(),
            gizmos: self.gizmos.clone(),
            corner_colors: self.corner_colors.clone(),
            attr_colors: self.attr_colors.clone(),
            tex_uvs: self.tex_uvs.clone(),
            textures: self.textures.clone(),
            bounds: self.bounds,
            generation: self.generation,
            scratch: Mutex::default(),
        }
    }
}

#[inline(always)]
fn encode3(c: [f32; 3]) -> Vec3 {
    Vec3::new(srgb_encode(c[0]), srgb_encode(c[1]), srgb_encode(c[2]))
}

impl ViewportScene {
    pub fn new(scene: &Scene) -> ViewportScene {
        ViewportScene::new_with(scene, &|_, _, _| None)
    }

    /// [`ViewportScene::new`] with per-object extras: `overlay` gets the scene
    /// object index, its evaluated world-space mesh and its triangles.
    pub fn new_with(scene: &Scene, overlay: &dyn Fn(usize, &Mesh, &[Tri]) -> Option<ObjectOverlay>) -> ViewportScene {
        let mut vs = ViewportScene { bounds: Aabb::EMPTY, ..Default::default() };
        vs.objects.reserve(scene.objects.len());
        let mut tex_of_image = vec![NONE; scene.images.len()];
        let mut colors: Vec<Vec3> = Vec::new();
        let mut images: Vec<Option<u32>> = Vec::new();
        let default_color = Vec3::splat(srgb_encode(0.8));

        for oi in 0..scene.objects.len() {
            if !scene.is_visible(oi) {
                continue;
            }
            let slot = vs.objects.len() as u32;
            let m = scene.world_matrix(oi);
            let random = workbench::random_color(oi as u32 ^ scene.objects[oi].name.bytes().fold(0u32, |h, b| h.wrapping_mul(31).wrapping_add(b as u32)));
            match &scene.objects[oi].data {
                ObjectData::Mesh(_) => {
                    let Some((mesh, slots)) = scene.world_mesh(oi) else { continue };
                    let base = vs.positions.len() as u32;
                    let smooth = mesh.faces.iter().any(|f| f.smooth);
                    let mut bounds = Aabb::EMPTY;
                    for &p in &mesh.positions {
                        if is_finite_vec3(p) {
                            bounds.grow(p);
                        }
                    }
                    vs.bounds = vs.bounds.union(bounds);
                    let tri0 = vs.tris.len() as u32;
                    vs.positions.extend_from_slice(&mesh.positions);
                    if smooth {
                        vs.normals.extend(mesh.vertex_normals());
                    } else {
                        vs.normals.resize(vs.positions.len(), Vec3::ZERO);
                    }
                    colors.clear();
                    colors.extend(slots.iter().map(|&s| {
                        let c = scene.materials.get(s).map_or([0.8; 4], |m| m.base_color);
                        encode3([c[0], c[1], c[2]])
                    }));
                    images.clear();
                    images.extend(slots.iter().map(|&s| {
                        let img = scene.materials.get(s).and_then(material_image)?;
                        if img < tex_of_image.len() && tex_of_image[img] != NONE {
                            return Some(tex_of_image[img]);
                        }
                        let t = DispTex::from(scene.images.get(img)?)?;
                        vs.textures.push(t);
                        let k = vs.textures.len() as u32 - 1;
                        if img < tex_of_image.len() {
                            tex_of_image[img] = k;
                        }
                        Some(k)
                    }));
                    let tris = mesh.triangulate();
                    let ov = overlay(oi, &mesh, &tris).unwrap_or_default();
                    let cc = ov.corner_colors.filter(|c| c.len() == tris.len());
                    let offsets = if mesh.color_attributes.is_empty() { Vec::new() } else { mesh.corner_offsets() };
                    vs.tris.reserve(tris.len());
                    for (ti, t) in tris.iter().enumerate() {
                        if ov.hide_hidden && mesh.is_face_hidden(t.face as usize) {
                            continue;
                        }
                        let f = &mesh.faces[t.face as usize];
                        let color = colors.get(f.material as usize).copied().unwrap_or(default_color);
                        let corners = match &cc {
                            Some(c) => {
                                vs.corner_colors.push(c[ti].map(encode3));
                                (vs.corner_colors.len() - 1) as u32
                            }
                            None => NONE,
                        };
                        let attr = if offsets.is_empty() {
                            NONE
                        } else {
                            vs.attr_colors.push(t.corners.map(|c| {
                                let k = mesh.corner_color(mesh.render_color, &offsets, t.face as usize, c as usize);
                                encode3([k[0].clamp(0.0, 1.0), k[1].clamp(0.0, 1.0), k[2].clamp(0.0, 1.0)])
                            }));
                            (vs.attr_colors.len() - 1) as u32
                        };
                        let tex = match images.get(f.material as usize).copied().flatten() {
                            Some(img) if f.uvs.len() == f.verts.len() => {
                                vs.tex_uvs.push((t.corners.map(|c| f.uvs[c as usize]), img));
                                (vs.tex_uvs.len() - 1) as u32
                            }
                            _ => NONE,
                        };
                        vs.tris.push(VTri { v: t.verts.map(|v| v + base), color, smooth: f.smooth, obj: slot, corners, attr, tex });
                    }
                    let tri_count = vs.tris.len() as u32 - tri0;
                    let edge0 = vs.edges.len() as u32;
                    let mesh_edges = mesh.edges();
                    vs.edges.reserve(mesh_edges.len());
                    vs.edges.extend(mesh_edges.into_iter().map(|e| ([e[0] + base, e[1] + base], slot)));
                    let edge_count = vs.edges.len() as u32 - edge0;
                    let loose0 = vs.loose.len() as u32;
                    vs.loose.reserve(mesh.loose_edges.len());
                    vs.loose.extend(mesh.loose_edges.iter().map(|e| ([e[0] + base, e[1] + base], slot)));
                    let loose_count = vs.loose.len() as u32 - loose0;
                    vs.objects.push(ObjInfo {
                        index: oi,
                        selected: false,
                        active: false,
                        verts: (base, mesh.positions.len() as u32),
                        tris: (tri0, tri_count),
                        edges: (edge0, edge_count),
                        loose: (loose0, loose_count),
                        world: m,
                        normal: m.inverse().transpose(),
                        smooth,
                        bounds,
                        random,
                    });
                }
                data => {
                    vs.objects.push(ObjInfo {
                        index: oi,
                        selected: false,
                        active: false,
                        verts: (0, 0),
                        tris: (0, 0),
                        edges: (0, 0),
                        loose: (0, 0),
                        world: m,
                        normal: m,
                        smooth: false,
                        bounds: Aabb::EMPTY,
                        random,
                    });
                    let o = m.transform_point(Vec3::ZERO);
                    let lines = gizmo_lines(data).into_iter().map(|(a, b)| (m.transform_point(a), m.transform_point(b))).collect();
                    vs.gizmos.push((slot, o, lines));
                }
            }
        }
        vs.sync_selection(scene);
        vs
    }

    /// Refresh selection highlighting without rebuilding geometry.
    pub fn sync_selection(&mut self, scene: &Scene) {
        if scene.selected.len() > 16 && !scene.objects.is_empty() {
            let mut mask = vec![false; scene.objects.len()];
            for &idx in &scene.selected {
                if let Some(m) = mask.get_mut(idx) {
                    *m = true;
                }
            }
            for o in &mut self.objects {
                o.selected = mask.get(o.index).copied().unwrap_or(false);
                o.active = scene.active_object == Some(o.index) && o.selected;
            }
        } else {
            for o in &mut self.objects {
                o.selected = scene.selected.contains(&o.index);
                o.active = scene.active_object == Some(o.index) && o.selected;
            }
        }
    }

    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    /// Vertex count of scene object `object` in the cache (None: not cached).
    pub fn object_vertex_count(&self, object: usize) -> Option<usize> {
        self.objects.iter().find(|o| o.index == object && o.verts.1 > 0).map(|o| o.verts.1 as usize)
    }

    /// Update the cached positions (and smooth normals) of `verts` of scene
    /// object `object` from its evaluated mesh in object space, without a
    /// rebuild (sculpting). `normals` are object-space vertex normals,
    /// indexed like `positions`. False when the topology does not match.
    pub fn patch_object(&mut self, object: usize, positions: &[Vec3], normals: &[Vec3], verts: &[u32]) -> bool {
        let Some(slot) = self.objects.iter().position(|o| o.index == object && o.verts.1 > 0) else { return false };
        let o = self.objects[slot];
        if o.verts.1 as usize != positions.len() {
            return false;
        }
        let base = o.verts.0 as usize;
        let mut bounds = o.bounds;
        for &v in verts {
            let v = v as usize;
            let Some(&p) = positions.get(v) else { continue };
            let w = o.world.transform_point(p);
            self.positions[base + v] = w;
            if is_finite_vec3(w) {
                bounds.grow(w);
            }
            if o.smooth {
                if let Some(&n) = normals.get(v) {
                    self.normals[base + v] = o.normal.transform_vector(n).normalize();
                }
            }
        }
        // Bounds only grow while sculpting (a rebuild tightens them).
        self.objects[slot].bounds = bounds;
        self.bounds = self.bounds.union(bounds);
        self.generation += 1;
        true
    }

    /// Render to tightly packed RGBA8 rows (top row first).
    pub fn draw(&self, view: &ViewCamera, settings: &ViewportSettings) -> Vec<u8> {
        let mut out = Vec::new();
        self.draw_into(view, settings, &mut out);
        out
    }

    /// [`ViewportScene::draw`] into a reusable buffer. Per-frame working
    /// memory is kept inside the scene and reused, so steady-state redraws
    /// do not allocate (fresh pages cost more than the drawing itself).
    pub fn draw_into(&self, view: &ViewCamera, s: &ViewportSettings, out: &mut Vec<u8>) {
        let cam = RasterCamera::from_view(view, s.width, s.height);
        self.draw_camera(&cam, Some(view), s, out);
    }

    /// Draw from any camera (`view` places the floor grid; without it there
    /// is none).
    pub fn draw_camera(&self, cam: &RasterCamera, view: Option<&ViewCamera>, s: &ViewportSettings, out: &mut Vec<u8>) {
        self.draw_impl(cam, view, s, None, out);
    }

    /// The overlays (grid, gizmos, wires, selection outlines) of
    /// [`ViewportScene::draw_into`] over `image` (RGBA, `s.width` x
    /// `s.height`) instead of the Solid surfaces: Material Preview and
    /// Rendered shading. The surfaces still hide what is behind them.
    pub fn draw_over(&self, view: &ViewCamera, s: &ViewportSettings, image: &[u8], out: &mut Vec<u8>) {
        let cam = RasterCamera::from_view(view, s.width, s.height);
        let under = (image.len() >= s.width as usize * s.height as usize * 4).then_some(image);
        let st = ViewportSettings { shadow_catcher: false, workbench: Workbench { xray: false, shadow: false, cavity: false, outline: false, ..s.workbench }, ..*s };
        self.draw_impl(&cam, Some(view), &st, under, out);
    }

    fn draw_impl(&self, cam: &RasterCamera, view: Option<&ViewCamera>, s: &ViewportSettings, under: Option<&[u8]>, out: &mut Vec<u8>) {
        let (w, h) = (s.width as usize, s.height as usize);
        out.resize(w * h * 4, 0);
        if w == 0 || h == 0 {
            return;
        }
        let cam = *cam;
        if !cam_is_finite(&cam) {
            if let Some(u) = under {
                out.copy_from_slice(&u[..w * h * 4]);
            } else {
                let alpha = if s.transparent { 0 } else { 255 };
                for y in 0..h {
                    let t = y as f32 / (h.max(2) - 1) as f32;
                    let bg = match s.background {
                        Some(bg) => bg,
                        None => [0, 1, 2].map(|i| BG_TOP[i] + (BG_BOTTOM[i] - BG_TOP[i]) * t),
                    };
                    let bgb = [to_byte(bg[0]), to_byte(bg[1]), to_byte(bg[2]), alpha];
                    for px in out[y * w * 4..(y + 1) * w * 4].chunks_exact_mut(4) {
                        px.copy_from_slice(&bgb);
                    }
                }
            }
            return;
        }
        let mut guard = self.scratch.try_lock();
        let mut local = Scratch::default();
        let sc: &mut Scratch = match guard {
            Ok(ref mut g) => g,
            Err(_) => &mut local, // drawn concurrently from another thread
        };
        let threads = resolve_threads(s.threads);
        let wb = &s.workbench;
        let layout = Layout::new(w, h);
        let has_under = under.is_some();

        // 1. Frustum culling per object (reusing scratch buffer).
        sc.visible.clear();
        for (k, o) in self.objects.iter().enumerate() {
            if o.verts.1 > 0 && cam.sees_box(o.bounds.min, o.bounds.max) {
                sc.visible.push(k);
            }
        }

        // 2. Vertex stage over the visible objects' vertices.
        sc.verts.resize(self.positions.len(), VertOut::default());
        let studio = !has_under && wb.lighting == Lighting::Studio && !wb.world_normals;
        let need_normal = !has_under && (studio || wb.lighting == Lighting::MatCap || wb.cavity);
        if !sc.visible.is_empty() {
            let vchunk = 8192;
            let mut jobs: Vec<(usize, &mut [VertOut])> = Vec::new();
            let mut rest: &mut [VertOut] = &mut sc.verts;
            let mut offset = 0usize;
            for &k in &sc.visible {
                let (start, count) = (self.objects[k].verts.0 as usize, self.objects[k].verts.1 as usize);
                let (_, tail) = core::mem::take(&mut rest).split_at_mut(start - offset);
                let (mine, tail) = tail.split_at_mut(count);
                rest = tail;
                offset = start + count;
                for (ci, ch) in mine.chunks_mut(vchunk).enumerate() {
                    jobs.push((start + ci * vchunk, ch));
                }
            }
            parallel_for_each(jobs.into_iter(), threads, |(first, out)| {
                for (k, o) in out.iter_mut().enumerate() {
                    let i = first + k;
                    let v = cam.to_view(self.positions[i]);
                    let sv = cam.svert(v);
                    let mut n = Vec3::ZERO;
                    let (mut diff, mut add, mut bdiff, mut badd) = (0.0, 0.0, f32::NAN, 0.0);
                    if need_normal {
                        let nw = self.normals[i];
                        if nw != Vec3::ZERO {
                            n = cam.rotate(nw);
                            if studio {
                                let e = to_eye_at(&cam, v);
                                (diff, add) = workbench::studio_terms(n, e, wb);
                                // Back faces see the reversed normal (when it faces the eye).
                                if (-n).dot(e) > 0.0 {
                                    (bdiff, badd) = workbench::studio_terms(-n, e, wb);
                                }
                            }
                        }
                    }
                    *o = VertOut { v, s: sv, n, diff, add, bdiff, badd };
                }
            });
        }

        // 3. Setup stage: shaded, clipped, projected triangles binned by tile.
        sc.ranges.clear();
        let mut total = 0usize;
        for &k in &sc.visible {
            let (t0, tc) = (self.objects[k].tris.0 as usize, self.objects[k].tris.1 as usize);
            if tc > 0 {
                sc.ranges.push((t0, t0 + tc));
                total += tc;
            }
        }
        let parts = split_ranges(&sc.ranges, (threads * 2).min(total.div_ceil(2048)).clamp(1, 250));
        sc.bins.begin(layout, parts.len());
        {
            let verts = &sc.verts;
            let cull = s.backface_culling;
            sc.bins.setup(threads, |k, piece| {
                for &(a, b) in &parts[k] {
                    for ti in a..b {
                        self.setup_tri(ti, verts, &cam, cull, wb, has_under, piece);
                    }
                }
            });
        }

        // 4. Raster stage: per-tile visibility buffer.
        {
            sc.depth.resize(layout.len(), 0.0);
            sc.ids.resize(layout.len(), 0);
            sc.colors.resize(layout.len(), 0);
            let bins = &sc.bins;
            let items = sc.depth.chunks_mut(TILE_PX).zip(sc.ids.chunks_mut(TILE_PX)).zip(sc.colors.chunks_mut(TILE_PX)).enumerate();
            parallel_for_each(items, threads, |(t, ((d, id), col))| {
                d.fill(f32::NEG_INFINITY);
                id.fill(NO_ID);
                let rect = layout.tile_rect(t);
                bins.for_tile(t, |tid, tri, p| {
                    if has_under {
                        super::raster::raster_tile(tri, rect, |k, x, y| {
                            let z = tri.z.at(x, y);
                            if z > d[k] {
                                d[k] = z;
                                id[k] = tid;
                            }
                        });
                    } else if p.kind == KIND_COLOR && p.obj < 256 {
                        // Uniform-color fast path skips per-pixel barycentrics & color packing.
                        if p.c[0] == p.c[1] && p.c[1] == p.c[2] {
                            let flat = pack_obj(p.c[0], p.obj);
                            super::raster::raster_tile(tri, rect, |k, x, y| {
                                let z = tri.z.at(x, y);
                                if z > d[k] {
                                    d[k] = z;
                                    id[k] = tid;
                                    col[k] = flat;
                                }
                            });
                        } else {
                            super::raster::raster_tile(tri, rect, |k, x, y| {
                                let z = tri.z.at(x, y);
                                if z > d[k] {
                                    d[k] = z;
                                    id[k] = tid;
                                    let b = tri.bary(x, y);
                                    col[k] = pack_obj(p.c[0] * b[0] + p.c[1] * b[1] + p.c[2] * b[2], p.obj);
                                }
                            });
                        }
                    } else {
                        super::raster::raster_tile(tri, rect, |k, x, y| {
                            let z = tri.z.at(x, y);
                            if z > d[k] {
                                d[k] = z;
                                id[k] = tid;
                                col[k] = 0;
                            }
                        });
                    }
                });
            });
        }
        let xray = wb.xray;
        if xray {
            sc.accum.resize(layout.len(), [0.0; 4]);
            sc.reveal.resize(layout.len(), 1.0);
            let (bins, verts, depth) = (&sc.bins, &sc.verts, &sc.depth);
            let alpha = wb.xray_alpha.clamp(0.0, 1.0);
            let one_minus_alpha = 1.0 - alpha;
            parallel_for_each(sc.accum.chunks_mut(TILE_PX).zip(sc.reveal.chunks_mut(TILE_PX)).enumerate(), threads, |(t, (acc, rev))| {
                acc.fill([0.0; 4]);
                rev.fill(1.0);
                let rect = layout.tile_rect(t);
                let near = &depth[t * TILE_PX..(t + 1) * TILE_PX];
                bins.for_tile(t, |_, tri, p| {
                    super::raster::raster_tile(tri, rect, |k, x, y| {
                        let c = self.shade(tri, p, x, y, verts, &cam, wb);
                        let (d, dn) = (cam.depth_of(tri.z.at(x, y)), cam.depth_of(near[k]));
                        let wgt = alpha * (-(d - dn).max(0.0) / (0.1 * dn.abs() + 1e-3)).exp().max(1e-4);
                        let a = &mut acc[k];
                        a[0] += c.x * wgt;
                        a[1] += c.y * wgt;
                        a[2] += c.z * wgt;
                        a[3] += wgt;
                        rev[k] *= one_minus_alpha;
                    });
                });
            });
        }

        // Shadow map from the light direction (kept while the geometry is).
        let want_surface_shadow = wb.shadow && !wb.world_normals;
        let want_ground_shadow = s.shadow_catcher && !wb.world_normals;
        let shadow = if (want_surface_shadow || want_ground_shadow) && !xray && !self.bounds.is_empty() {
            let dir = wb.light_direction.normalize();
            let key = (self.generation, dir.to_array().map(f32::to_bits), self.positions.len());
            if sc.shadow.as_ref().is_none_or(|(k, _)| *k != key) {
                let lc = light_camera(dir, self.bounds, 2048);
                let sm = ShadowMap::render(lc, threads, self.tris.len(), &mut sc.shadow_bins, |i| Some(self.tris[i].v.map(|v| self.positions[v as usize])));
                sc.shadow = Some((key, sm));
            }
            sc.shadow.as_ref().map(|s| &s.1)
        } else {
            None
        };

        // 5. Resolve: background, surfaces, shadow; object ids and normals (tile-span scans).
        let band_h = TILE;
        let cavity = wb.cavity && !xray;
        sc.obj.resize(w * h, 0);
        if cavity {
            sc.normals.resize(w * h, Vec3::ZERO);
        }
        {
            let (bins, verts, depth, ids, colors) = (&sc.bins, &sc.verts, &sc.depth, &sc.ids, &sc.colors);
            let normals_out: Option<&mut [Vec3]> = if cavity { Some(&mut sc.normals[..]) } else { None };
            let mut normal_chunks = normals_out.map(|n| n.chunks_mut(w * band_h));
            let jobs: Vec<_> = out.chunks_mut(w * 4 * band_h).zip(sc.obj.chunks_mut(w * band_h)).map(|(a, b)| (a, b, normal_chunks.as_mut().and_then(|n| n.next()))).enumerate().collect();
            let surf_shadow = shadow.is_some() && want_surface_shadow;
            let ground_shadow = shadow.is_some() && want_ground_shadow;
            let shadow_int = wb.shadow_intensity.clamp(0.0, 1.0);
            parallel_for_each(jobs.into_iter(), threads, |(b, (rgba, objs, mut nrm))| {
                let y0 = b * band_h;
                let rows = objs.len() / w;
                let tile_row_base = b * layout.tx;
                let bg_alpha = if s.transparent { 0 } else { 255 };
                for ry in 0..rows {
                    let y = y0 + ry;
                    let row_rgba = &mut rgba[ry * w * 4..(ry + 1) * w * 4];
                    let row_objs = &mut objs[ry * w..(ry + 1) * w];
                    let mut row_nrm = nrm.as_deref_mut().map(|n| &mut n[ry * w..(ry + 1) * w]);
                    if let Some(u) = under {
                        row_rgba.copy_from_slice(&u[y * w * 4..(y + 1) * w * 4]);
                        for tx in 0..layout.tx {
                            let x0 = tx * TILE;
                            let span = TILE.min(w - x0);
                            let tbase = (tile_row_base + tx) * TILE_PX + ry * TILE;
                            let tids = &ids[tbase..tbase + span];
                            for sx in 0..span {
                                let id = tids[sx];
                                row_objs[x0 + sx] = if id == NO_ID { 0 } else { bins.get(id).1.obj };
                            }
                        }
                        continue;
                    }
                    let t = y as f32 / (h.max(2) - 1) as f32;
                    let bg = match s.background {
                        Some(bg) => bg,
                        None => [0, 1, 2].map(|i| BG_TOP[i] + (BG_BOTTOM[i] - BG_TOP[i]) * t),
                    };
                    let bgb = [to_byte(bg[0]), to_byte(bg[1]), to_byte(bg[2]), bg_alpha];
                    for tx in 0..layout.tx {
                        let x0 = tx * TILE;
                        let span = TILE.min(w - x0);
                        let tbase = (tile_row_base + tx) * TILE_PX + ry * TILE;
                        let tids = &ids[tbase..tbase + span];
                        let tcols = &colors[tbase..tbase + span];
                        let tdep = &depth[tbase..tbase + span];
                        for sx in 0..span {
                            let x = x0 + sx;
                            let id = tids[sx];
                            let px = &mut row_rgba[x * 4..x * 4 + 4];
                            if id == NO_ID {
                                if ground_shadow {
                                    let sm = shadow.unwrap();
                                    let mut att = 1.0f32;
                                    if let Some(wp) = ground_hit_z0(&cam, x, y) {
                                        let rot = ((x.wrapping_mul(1973).wrapping_add(y.wrapping_mul(9277))) & 1023) as f32 * (core::f32::consts::TAU / 1024.0);
                                        let lit = sm.lit(wp, Vec3::Z, 2.5, rot);
                                        att = workbench::shadow_catcher_attenuation(wp, self.bounds, wb.light_direction, lit, s.shadow_catcher_intensity);
                                    }
                                    if att < 1.0 {
                                        if s.transparent {
                                            px.copy_from_slice(&[0, 0, 0, to_byte(1.0 - att)]);
                                        } else {
                                            px.copy_from_slice(&[to_byte(bg[0] * att), to_byte(bg[1] * att), to_byte(bg[2] * att), 255]);
                                        }
                                    } else {
                                        px.copy_from_slice(&bgb);
                                    }
                                } else {
                                    px.copy_from_slice(&bgb);
                                }
                                row_objs[x] = 0;
                                if let Some(n) = row_nrm.as_deref_mut() {
                                    n[x] = Vec3::ZERO;
                                }
                                continue;
                            }
                            if xray {
                                row_objs[x] = bins.get(id).1.obj;
                                px.copy_from_slice(&bgb);
                                continue;
                            }
                            let packed = tcols[sx];
                            if packed != 0 && !surf_shadow && row_nrm.is_none() {
                                row_objs[x] = packed >> 24;
                                let [r, g, b2, _] = packed.to_le_bytes();
                                px.copy_from_slice(&[r, g, b2, 255]);
                                continue;
                            }
                            let (tri, p) = bins.get(id);
                            row_objs[x] = p.obj;
                            let mut c = if packed != 0 {
                                let [r, g, b2, _] = packed.to_le_bytes();
                                Vec3::new(r as f32, g as f32, b2 as f32) * (1.0 / 255.0)
                            } else {
                                self.shade(tri, p, x, y, verts, &cam, wb)
                            };
                            if let Some(n) = row_nrm.as_deref_mut() {
                                n[x] = self.pixel_normal(p.src, tri.bary(x, y), verts, &cam);
                            }
                            if surf_shadow {
                                let sm = shadow.unwrap();
                                let wp = cam.to_world(cam.unproject(x, y, tdep[sx]));
                                let [a, b2, c2] = self.tris[p.src as usize].v.map(|v| self.positions[v as usize]);
                                let ng = (b2 - a).cross(c2 - a).normalize();
                                let lit = sm.lit(wp, ng, 1.0, 0.0);
                                c = c * (1.0 - shadow_int * (1.0 - lit));
                            }
                            px.copy_from_slice(&[to_byte(c.x), to_byte(c.y), to_byte(c.z), 255]);
                        }
                    }
                }
            });
        }

        // 6. Cavity and outlines (read neighbours, write this band).
        if cavity {
            let (normals, depth) = (&sc.normals, &sc.depth);
            let taps = cavity_taps();
            parallel_for_each(out.chunks_mut(w * 4 * band_h).enumerate(), threads, |(b, rgba)| {
                let y0 = b * band_h;
                let tile_row_base = b * layout.tx;
                for (ry, row) in rgba.chunks_exact_mut(w * 4).enumerate() {
                    let y = y0 + ry;
                    let n_row = &normals[y * w..(y + 1) * w];
                    for (x, px) in row.chunks_exact_mut(4).enumerate() {
                        if n_row[x] == Vec3::ZERO {
                            continue;
                        }
                        let key = depth[(tile_row_base + (x >> 5)) * TILE_PX + (ry << 5) + (x & 31)];
                        let f = cavity_factor(wb, normals, depth, &layout, &cam, w, h, x, y, n_row[x], key, taps);
                        if f != 1.0 {
                            let scale = f * (1.0 / 255.0);
                            px[0] = to_byte(px[0] as f32 * scale);
                            px[1] = to_byte(px[1] as f32 * scale);
                            px[2] = to_byte(px[2] as f32 * scale);
                        }
                    }
                }
            });
        }
        if wb.outline {
            let (objs, depth) = (&sc.obj, &sc.depth);
            parallel_for_each(out.chunks_mut(w * 4 * band_h).enumerate(), threads, |(b, rgba)| {
                let y0 = b * band_h;
                for (ry, row) in rgba.chunks_exact_mut(w * 4).enumerate() {
                    let y = y0 + ry;
                    let (line, up, dn) = rows3(objs, w, h, y);
                    if line.iter().all(|&v| v == 0) {
                        continue;
                    }
                    for (x, px) in row.chunks_exact_mut(4).enumerate() {
                        let id = line[x];
                        // Inside a region or the background: not an edge (most pixels).
                        if id == 0 || (up[x] == id && dn[x] == id && (x == 0 || line[x - 1] == id) && (x + 1 == w || line[x + 1] == id)) {
                            continue;
                        }
                        if object_edge(objs, depth, &layout, w, h, x, y) {
                            px[0] = (px[0] as u32 * 64 / 255) as u8;
                            px[1] = (px[1] as u32 * 64 / 255) as u8;
                            px[2] = (px[2] as u32 * 64 / 255) as u8;
                            px[3] = 255;
                        }
                    }
                }
            });
        }

        // 7. Lines: grid, gizmos, wireframe, loose edges — projected once, 2D-clipped, and band-binned.
        let n_bands = h.div_ceil(band_h);
        let (wf, hf) = (w as f32, h as f32);
        sc.lines.clear();
        sc.screen_lines.clear();
        if s.grid {
            if let Some(v) = view {
                grid_lines(v, &mut sc.lines);
            }
        }
        for l in &sc.lines {
            if let Some(sl) = line_to_screen(&cam, l, wf, hf, n_bands) {
                sc.screen_lines.push(sl);
            }
        }
        let grid_screen = sc.screen_lines.len();
        if s.overlays {
            for (slot, _, gl) in &self.gizmos {
                let c = self.highlight(*slot).unwrap_or(GIZMO);
                for &(a, b) in gl {
                    let l = Line { a, b, color: c, alpha: 1.0 };
                    if let Some(sl) = line_to_screen(&cam, &l, wf, hf, n_bands) {
                        sc.screen_lines.push(sl);
                    }
                }
            }
        }
        if s.wireframe || s.overlays {
            let nz = cam.near_z();
            for &ok in &sc.visible {
                let o = &self.objects[ok];
                let color = self.highlight(ok as u32).unwrap_or(WIRE);
                if s.wireframe {
                    let (e0, ec) = (o.edges.0 as usize, o.edges.1 as usize);
                    for &(e, _) in &self.edges[e0..e0 + ec] {
                        let va = &sc.verts[e[0] as usize];
                        let vb = &sc.verts[e[1] as usize];
                        if let Some(sl) = view_edge_to_screen(&cam, va, vb, nz, color, 0.6, wf, hf, n_bands) {
                            sc.screen_lines.push(sl);
                        }
                    }
                }
                if s.overlays {
                    let (l0, lc) = (o.loose.0 as usize, o.loose.1 as usize);
                    for &(e, _) in &self.loose[l0..l0 + lc] {
                        let va = &sc.verts[e[0] as usize];
                        let vb = &sc.verts[e[1] as usize];
                        if let Some(sl) = view_edge_to_screen(&cam, va, vb, nz, color, 0.6, wf, hf, n_bands) {
                            sc.screen_lines.push(sl);
                        }
                    }
                }
            }
        }
        if xray {
            // The grid shows through the see-through surfaces, which are
            // composited over it; gizmos and wires stay on top.
            draw_binned_lines(out, &sc.screen_lines[..grid_screen], &sc.depth, &mut sc.band_offsets, &mut sc.band_cursor, &mut sc.band_lines, w, band_h, n_bands, layout, threads, false);
            let (acc, rev) = (&sc.accum, &sc.reveal);
            parallel_for_each(out.chunks_mut(w * 4 * band_h).enumerate(), threads, |(b, rgba)| {
                let tile_row_base = b * layout.tx;
                for (ry, row) in rgba.chunks_exact_mut(w * 4).enumerate() {
                    for tx in 0..layout.tx {
                        let x0 = tx * TILE;
                        let span = TILE.min(w - x0);
                        let tbase = (tile_row_base + tx) * TILE_PX + ry * TILE;
                        let tacc = &acc[tbase..tbase + span];
                        let trev = &rev[tbase..tbase + span];
                        for sx in 0..span {
                            let a = tacc[sx];
                            if a[3] <= 0.0 {
                                continue;
                            }
                            let r = trev[sx];
                            let one_minus_r = 1.0 - r;
                            let inv = one_minus_r / a[3];
                            let r_scale = r * (1.0 / 255.0);
                            let px = &mut row[(x0 + sx) * 4..(x0 + sx) * 4 + 4];
                            px[0] = to_byte(a[0] * inv + px[0] as f32 * r_scale);
                            px[1] = to_byte(a[1] * inv + px[1] as f32 * r_scale);
                            px[2] = to_byte(a[2] * inv + px[2] as f32 * r_scale);
                            px[3] = px[3].max(to_byte(one_minus_r));
                        }
                    }
                }
            });
            draw_binned_lines(out, &sc.screen_lines[grid_screen..], &sc.depth, &mut sc.band_offsets, &mut sc.band_cursor, &mut sc.band_lines, w, band_h, n_bands, layout, threads, false);
        } else {
            draw_binned_lines(out, &sc.screen_lines, &sc.depth, &mut sc.band_offsets, &mut sc.band_cursor, &mut sc.band_lines, w, band_h, n_bands, layout, threads, true);
        }

        // 8. Selection outlines.
        if s.overlays && self.objects.iter().any(|o| o.selected) {
            let ids = &sc.obj;
            parallel_for_each(out.chunks_mut(w * 4 * band_h).enumerate(), threads, |(b, rgba)| {
                let y0 = b * band_h;
                for (ry, row) in rgba.chunks_exact_mut(w * 4).enumerate() {
                    let y = y0 + ry;
                    let (line, up, dn) = rows3(ids, w, h, y);
                    // A row whose ids match its neighbours' has no outline pixels.
                    if line == up && line == dn && line.windows(2).all(|p| p[0] == p[1]) {
                        continue;
                    }
                    for (x, px) in row.chunks_exact_mut(4).enumerate() {
                        let id = line[x];
                        let left = if x > 0 { line[x - 1] } else { id };
                        let right = if x + 1 < w { line[x + 1] } else { id };
                        let u = up[x];
                        let d = dn[x];
                        if u == id && d == id && left == id && right == id {
                            continue;
                        }
                        if let Some(c) = self.outline_from_neighbors(id, left, right, u, d) {
                            px[..3].copy_from_slice(&c.map(to_byte));
                            px[3] = 255;
                        }
                    }
                }
            });
        }
    }

    /// The display colour of a covered pixel (before shadow and cavity).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn shade(&self, tri: &SetupTri, p: &SolidTri, x: usize, y: usize, verts: &[VertOut], cam: &RasterCamera, wb: &Workbench) -> Vec3 {
        let b = tri.bary(x, y);
        let c = p.c[0] * b[0] + p.c[1] * b[1] + p.c[2] * b[2];
        let tex = |k: &Self| {
            let (uv, img) = k.tex_uvs[k.tris[p.src as usize].tex as usize];
            let u = uv[0] * b[0] + uv[1] * b[1] + uv[2] * b[2];
            k.textures[img as usize].sample(u.x, u.y)
        };
        match p.kind {
            KIND_COLOR => c,
            KIND_TEX_STUDIO => tex(self) * c.x + Vec3::splat(c.y),
            KIND_TEX_FLAT => tex(self),
            KIND_MATCAP => c.mul_elem(workbench::matcap(wb.matcap, self.pixel_normal(p.src, b, verts, cam))),
            KIND_TEX_MATCAP => tex(self).mul_elem(workbench::matcap(wb.matcap, self.pixel_normal(p.src, b, verts, cam))),
            _ => self.pixel_world_normal(p.src, b, cam) * 0.5 + Vec3::splat(0.5),
        }
    }

    /// World-space unit normal facing the viewer at barycentrics `b` of
    /// triangle `src`.
    #[inline]
    fn pixel_world_normal(&self, src: u32, b: [f32; 3], cam: &RasterCamera) -> Vec3 {
        let t = &self.tris[src as usize];
        let p = t.v.map(|i| self.positions[i as usize]);
        let mut fnorm = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
        let to_eye_w = if cam.ortho { cam.back } else { (cam.eye - p[0]).normalize() };
        if fnorm.dot(to_eye_w) < 0.0 {
            fnorm = -fnorm;
        }
        if !t.smooth {
            return fnorm;
        }
        let n = self.normals[t.v[0] as usize] * b[0]
            + self.normals[t.v[1] as usize] * b[1]
            + self.normals[t.v[2] as usize] * b[2];
        let n = if n.dot(fnorm) < 0.0 { -n } else { n }.normalize();
        if n == Vec3::ZERO { fnorm } else { n }
    }

    /// View-space unit normal facing the viewer at barycentrics `b` of
    /// triangle `src`.
    #[inline]
    fn pixel_normal(&self, src: u32, b: [f32; 3], verts: &[VertOut], cam: &RasterCamera) -> Vec3 {
        let t = &self.tris[src as usize];
        let vo = t.v.map(|i| &verts[i as usize]);
        let mut fnorm = (vo[1].v - vo[0].v).cross(vo[2].v - vo[0].v).normalize();
        if fnorm.dot(to_eye_at(cam, vo[0].v)) < 0.0 {
            fnorm = -fnorm;
        }
        if !t.smooth {
            return fnorm;
        }
        let n = vo[0].n * b[0] + vo[1].n * b[1] + vo[2].n * b[2];
        let n = if n.dot(fnorm) < 0.0 { -n } else { n }.normalize();
        if n == Vec3::ZERO { fnorm } else { n }
    }

    /// Base colours (display space) of a triangle's corners.
    fn base_colors(&self, t: &VTri, wb: &Workbench) -> [Vec3; 3] {
        if let Some(c) = self.corner_colors.get(t.corners as usize) {
            return *c;
        }
        let c = match wb.color {
            ColorType::Material => t.color,
            ColorType::Object => Vec3::ONE,
            ColorType::Attribute => return self.attr_colors.get(t.attr as usize).copied().unwrap_or([Vec3::splat(srgb_encode(0.8)); 3]),
            ColorType::Single => encode3(wb.single_color.map(|v| v.clamp(0.0, 1.0))),
            ColorType::Random => self.objects[t.obj as usize].random,
            ColorType::Texture => {
                if t.tex != NONE {
                    Vec3::ONE
                } else {
                    t.color
                }
            }
        };
        [c; 3]
    }

    #[inline]
    fn outline_from_neighbors(&self, id: u32, left: u32, right: u32, up: u32, dn: u32) -> Option<[f32; 3]> {
        let mine = id.checked_sub(1).and_then(|s| self.highlight(s));
        let mut neighbour = None;
        for q in [left, right, up, dn] {
            if q == id {
                continue;
            }
            if mine.is_some() {
                return mine;
            }
            neighbour = neighbour.or_else(|| q.checked_sub(1).and_then(|s| self.highlight(s)));
        }
        neighbour
    }

    #[inline]
    fn highlight(&self, slot: u32) -> Option<[f32; 3]> {
        let o = &self.objects[slot as usize];
        if o.active {
            Some(ACTIVE)
        } else if o.selected {
            Some(SELECT)
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn setup_tri(&self, ti: usize, verts: &[VertOut], cam: &RasterCamera, cull: bool, wb: &Workbench, depth_only: bool, out: &mut super::raster::Piece<SolidTri>) {
        let t = &self.tris[ti];
        let vo = t.v.map(|i| &verts[i as usize]);
        let p = vo.map(|v| v.v);
        if !(is_finite_vec3(p[0]) && is_finite_vec3(p[1]) && is_finite_vec3(p[2])) {
            return;
        }
        let fnorm = (p[1] - p[0]).cross(p[2] - p[0]);
        let to_eye = if cam.ortho { Vec3::Z } else { -p[0] };
        let front = fnorm.dot(to_eye) >= 0.0;
        if cull && !front {
            return;
        }
        let near = cam.near_z();
        let inside = p.map(|q| q.z <= near);
        if !inside.iter().any(|&i| i) {
            return;
        }
        let all_inside = inside.iter().all(|&i| i);
        if all_inside && !covers_pixel(&cam_size(cam), [vo[0].s, vo[1].s, vo[2].s]) {
            return;
        }
        let fnorm = if front { fnorm } else { -fnorm }.normalize();
        if fnorm == Vec3::ZERO {
            return;
        }
        let (kind, c) = if depth_only {
            (KIND_COLOR, [Vec3::ZERO; 3])
        } else if wb.world_normals {
            (KIND_WORLD_NORMAL, [Vec3::ZERO; 3])
        } else {
            let base = self.base_colors(t, wb);
            let textured = wb.color == ColorType::Texture && t.tex != NONE && t.corners == NONE;
            match wb.lighting {
                Lighting::Studio => {
                    // Corner lighting: per vertex for smooth front faces, else per face.
                    let terms: [(f32, f32); 3] = if t.smooth && front {
                        [0, 1, 2].map(|k| (vo[k].diff, vo[k].add))
                    } else if t.smooth {
                        [0, 1, 2].map(|k| if vo[k].bdiff.is_nan() { workbench::studio_terms(fnorm, to_eye_at(cam, p[k]), wb) } else { (vo[k].bdiff, vo[k].badd) })
                    } else {
                        // Flat: the face normal, but the view direction per corner, so the
                        // triangles of one polygon shade seamlessly.
                        [0, 1, 2].map(|k| workbench::studio_terms(fnorm, to_eye_at(cam, p[k]), wb))
                    };
                    if textured {
                        (KIND_TEX_STUDIO, terms.map(|(d, a)| Vec3::new(d, a, 0.0)))
                    } else {
                        (KIND_COLOR, [0, 1, 2].map(|k| base[k] * terms[k].0 + Vec3::splat(terms[k].1)))
                    }
                }
                Lighting::Flat => (if textured { KIND_TEX_FLAT } else { KIND_COLOR }, base),
                Lighting::MatCap => (if textured { KIND_TEX_MATCAP } else { KIND_MATCAP }, base),
            }
        };
        let data = SolidTri { c, obj: t.obj + 1, src: ti as u32, kind };
        if all_inside {
            out.push([vo[0].s, vo[1].s, vo[2].s], [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], Facing::Both, data);
            return;
        }
        cam.clip_emit(p, |v, b| {
            out.push(v, b, Facing::Both, data);
        });
    }

    /// The depth buffer of the last [`ViewportScene::draw_into`]: per pixel
    /// the depth key (1/distance in perspective, view z in ortho; larger is
    /// closer, -inf where nothing was drawn). Empty if never drawn.
    pub fn last_depth(&self) -> Vec<f32> {
        self.scratch.lock().map(|s| s.depth.clone()).unwrap_or_default()
    }

    /// Object-AABB culled, front-to-back ray-triangle intersection (tier-1 pick).
    fn pick_tris_aabb(&self, o: Vec3, d: Vec3) -> Option<(f32, u32)> {
        let mut hits: Vec<(f32, u32)> = Vec::new();
        for (slot, obj) in self.objects.iter().enumerate() {
            if obj.tris.1 == 0 {
                continue;
            }
            if let Some(t_near) = ray_aabb(o, d, obj.bounds, f32::INFINITY) {
                hits.push((t_near, slot as u32));
            }
        }
        if hits.is_empty() {
            return None;
        }
        if hits.len() > 1 {
            hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        }
        let mut best_t = f32::INFINITY;
        let mut best_obj = NONE;
        for &(t_near, slot) in &hits {
            if t_near >= best_t {
                break;
            }
            let (t0, tc) = self.objects[slot as usize].tris;
            let end = t0 as usize + tc as usize;
            for t in &self.tris[t0 as usize..end] {
                let a = self.positions[t.v[0] as usize];
                let b = self.positions[t.v[1] as usize];
                let c = self.positions[t.v[2] as usize];
                let g = TriGeom::new(a, b, c);
                if let Some((dist, _, _)) = g.intersect(o, d, best_t) {
                    best_t = dist;
                    best_obj = t.obj;
                }
            }
        }
        (best_obj != NONE).then_some((best_t, best_obj))
    }

    /// The object (scene index) under pixel (`x`, `y`): meshes by ray cast,
    /// lights, cameras and empties within 8 pixels of their origin.
    pub fn pick(&self, view: &ViewCamera, width: u32, height: u32, x: f32, y: f32) -> Option<usize> {
        if width == 0 || height == 0 || !x.is_finite() || !y.is_finite() {
            return None;
        }
        let (o, d) = view.ray(x, y, width, height);
        if !(is_finite_vec3(o) && is_finite_vec3(d)) {
            return None;
        }
        let mut best: Option<(f32, u32)> = None;
        if !self.tris.is_empty() && ray_aabb(o, d, self.bounds, f32::INFINITY).is_some() {
            let axis_aligned = d.x == 0.0 || d.y == 0.0 || d.z == 0.0;
            let mut used_bvh = false;
            if !axis_aligned && self.tris.len() >= 512 {
                if let Ok(mut sc) = self.scratch.try_lock() {
                    let gen = self.generation;
                    if sc.pick_bvh.as_ref().is_some_and(|(g, _, _)| *g == gen) {
                        let (_, bvh, prim_objs) = sc.pick_bvh.as_ref().unwrap();
                        best = bvh.intersect(o, d, f32::INFINITY).map(|h| (h.t, prim_objs[h.prim as usize]));
                        used_bvh = true;
                    } else if sc.pick_bvh_gen == gen && sc.pick_hits >= 1 {
                        // Repeated picks on the same geometry upgrade to a cached SAH-BVH.
                        let geoms: Vec<TriGeom> = self
                            .tris
                            .iter()
                            .map(|t| TriGeom::new(self.positions[t.v[0] as usize], self.positions[t.v[1] as usize], self.positions[t.v[2] as usize]))
                            .collect();
                        let (bvh, order) = Bvh::build(geoms);
                        let prim_objs: Vec<u32> = order.iter().map(|&i| self.tris[i as usize].obj).collect();
                        best = bvh.intersect(o, d, f32::INFINITY).map(|h| (h.t, prim_objs[h.prim as usize]));
                        sc.pick_bvh = Some((gen, bvh, prim_objs));
                        used_bvh = true;
                    } else {
                        sc.pick_bvh_gen = gen;
                        sc.pick_hits = 1;
                    }
                }
            }
            if !used_bvh {
                best = self.pick_tris_aabb(o, d);
            }
        }
        let proj = RasterCamera::from_view(view, width, height);
        if cam_is_finite(&proj) {
            for (slot, origin, _) in &self.gizmos {
                if !is_finite_vec3(*origin) {
                    continue;
                }
                let v = proj.to_view(*origin);
                if let Some((sx, sy, _)) = proj.project(v) {
                    let dist = -v.z;
                    if (sx - x).hypot(sy - y) <= 8.0 && (proj.ortho || dist > 0.0) && best.is_none_or(|b| dist < b.0) {
                        best = Some((dist, *slot));
                    }
                }
            }
        }
        best.map(|(_, s)| self.objects[s as usize].index)
    }
}

/// Draw the scene from `view` (builds a [`ViewportScene`] first).
pub fn draw(scene: &Scene, view: &ViewCamera, settings: &ViewportSettings) -> Vec<u8> {
    ViewportScene::new(scene).draw(view, settings)
}

/// Object under pixel (`x`, `y`) of a `width` x `height` view, if any.
pub fn pick(scene: &Scene, view: &ViewCamera, width: u32, height: u32, x: f32, y: f32) -> Option<usize> {
    ViewportScene::new(scene).pick(view, width, height, x, y)
}

/// Entry distance of ray `(o, d)` into `b`, if hit before `tmax`.
/// Explicitly handles exact `d_i == 0.0` so rays lying on an AABB face never hit `0 * inf = NaN`.
#[inline(always)]
fn ray_aabb(o: Vec3, d: Vec3, b: Aabb, tmax: f32) -> Option<f32> {
    if b.is_empty() {
        return None;
    }
    let mut t0 = 0.0f32;
    let mut t1 = tmax;
    for axis in 0..3 {
        let da = d[axis];
        let oa = o[axis];
        let lo = b.min[axis];
        let hi = b.max[axis];
        if da == 0.0 {
            if oa < lo || oa > hi {
                return None;
            }
        } else {
            let inv = 1.0 / da;
            let a = (lo - oa) * inv;
            let c = (hi - oa) * inv;
            let (n, f) = if a < c { (a, c) } else { (c, a) };
            if n > t0 {
                t0 = n;
            }
            if f < t1 {
                t1 = f;
            }
            if t0 > t1 {
                return None;
            }
        }
    }
    Some(t0)
}

#[inline(always)]
fn cam_size(cam: &RasterCamera) -> (f32, f32) {
    (cam.width as f32, cam.height as f32)
}

/// Cheap early test: can the triangle's bounds contain a pixel centre of
/// the frame? (Most triangles of dense meshes are smaller than a pixel.)
#[inline(always)]
fn covers_pixel(size: &(f32, f32), v: [SVert; 3]) -> bool {
    let (xmin, xmax) = (v[0].x.min(v[1].x).min(v[2].x), v[0].x.max(v[1].x).max(v[2].x));
    let (ymin, ymax) = (v[0].y.min(v[1].y).min(v[2].y), v[0].y.max(v[1].y).max(v[2].y));
    let x0 = fceil(xmin - 0.5).max(0.0);
    let x1 = ffloor(xmax - 0.5).min(size.0 - 1.0);
    let y0 = fceil(ymin - 0.5).max(0.0);
    let y1 = ffloor(ymax - 0.5).min(size.1 - 1.0);
    x1 >= x0 && y1 >= y0
}

#[inline(always)]
fn to_eye_at(cam: &RasterCamera, p: Vec3) -> Vec3 {
    if cam.ortho { Vec3::Z } else { (-p).normalize() }
}

/// An orthographic light camera looking along `-dir` over `bounds`.
pub(crate) fn light_camera(dir: Vec3, bounds: Aabb, res: u32) -> RasterCamera {
    let back = dir.normalize();
    let right = back.any_orthonormal().normalize();
    let up = back.cross(right).normalize();
    let r = (bounds.size().length() * 0.5).max(1e-3) * 1.02;
    let eye = bounds.center() + back * (r * 2.0);
    let half = res as f32 * 0.5;
    RasterCamera { eye, right, up, back, ortho: true, scale: half / r, cx: half, cy: half, near: 1e-4, width: res, height: res }
}

/// Intersect the ray through pixel `(x, y)` with the `z = 0` ground plane.
#[inline]
fn ground_hit_z0(cam: &RasterCamera, x: usize, y: usize) -> Option<Vec3> {
    let (ro, rd) = if cam.ortho {
        let px = x as f32 + 0.5 - cam.cx;
        let py = cam.cy - (y as f32 + 0.5);
        (cam.eye + cam.right * (px / cam.scale) + cam.up * (py / cam.scale), -cam.back)
    } else {
        let vd = cam.view_dir(x, y);
        (cam.eye, (cam.right * vd.x + cam.up * vd.y + cam.back * vd.z).normalize())
    };
    if rd.z.abs() <= 1e-4 {
        return None;
    }
    let t = -ro.z / rd.z;
    if !cam.ortho && (t <= cam.near || ro.z <= 0.0) {
        return None;
    }
    Some(ro + rd * t)
}

const KIND_COLOR: u8 = 0;
const KIND_TEX_STUDIO: u8 = 1;
const KIND_TEX_FLAT: u8 = 2;
const KIND_MATCAP: u8 = 3;
const KIND_TEX_MATCAP: u8 = 4;
const KIND_WORLD_NORMAL: u8 = 5;

/// What the Solid resolve needs of a triangle: corner values (lit colours,
/// base colours for MatCap, or diffuse/add factors over a texture), the
/// object slot + 1 and the source triangle.
#[derive(Clone, Copy, Debug)]
struct SolidTri {
    c: [Vec3; 3],
    obj: u32,
    src: u32,
    kind: u8,
}

/// Precomputed 16-rotation x 12-tap spiral offsets `(cos(a) * r, sin(a) * r)`
/// for world cavity (eliminates 36 transcendental `sin`/`cos`/`sqrt` calls per pixel).
fn cavity_taps() -> &'static [[(f32, f32); 12]; 16] {
    static TAPS: OnceLock<[[(f32, f32); 12]; 16]> = OnceLock::new();
    TAPS.get_or_init(|| {
        core::array::from_fn(|r| {
            let rot = (r as f32) * 0.3927;
            core::array::from_fn(|k| {
                let a = rot + k as f32 * 2.399_963;
                let rad = ((k as f32 + 0.5) / 12.0).sqrt();
                (a.cos() * rad, a.sin() * rad)
            })
        })
    })
}

/// Screen-space cavity (curvature) and world cavity (ambient occlusion
/// over the depth buffer) at a pixel: a factor on the colour.
#[allow(clippy::too_many_arguments)]
#[inline]
fn cavity_factor(wb: &Workbench, normals: &[Vec3], depth: &[f32], l: &Layout, cam: &RasterCamera, w: usize, h: usize, x: usize, y: usize, n: Vec3, key: f32, taps: &[[(f32, f32); 12]; 16]) -> f32 {
    let mut f = 1.0;
    if matches!(wb.cavity_type, CavityType::Screen | CavityType::Both) {
        let at = |xx: usize, yy: usize| {
            let q = normals[yy * w + xx];
            if q == Vec3::ZERO { n } else { q }
        };
        let (l_, r) = (at(x.saturating_sub(1), y), at((x + 1).min(w - 1), y));
        let (u, d) = (at(x, y.saturating_sub(1)), at(x, (y + 1).min(h - 1)));
        let curv = 0.5 * ((r.x - l_.x) + (u.y - d.y));
        let c = if curv > 0.0 { curv * wb.curvature_ridge } else { curv * wb.curvature_valley };
        f *= 1.0 + c.clamp(-0.6, 0.6);
    }
    if matches!(wb.cavity_type, CavityType::World | CavityType::Both) {
        let p = cam.unproject(x, y, key);
        let dist = 0.2 * (1.0 + 0.02 * cam.depth_of(key).abs());
        let r_px = if cam.ortho { dist * cam.scale } else { dist * cam.scale / (-p.z).max(1e-4) };
        if r_px >= 1.0 {
            let max_d = dist * 2.0;
            let max_d_sq = max_d * max_d;
            let inv_max_d = 1.0 / max_d;
            let inv_scale = 1.0 / cam.scale;
            let (cx, cy) = (cam.cx, cam.cy);
            let ortho = cam.ortho;
            let r_clamped = r_px.min(64.0);
            let (xf, yf) = (x as f32, y as f32);
            let (wf, hf) = (w as f32, h as f32);
            let ring = &taps[(x * 7 + y * 13) & 15];
            let (mut valley, mut ridge) = (0.0, 0.0);
            for &(ox, oy) in ring {
                let (sx, sy) = (xf + ox * r_clamped, yf + oy * r_clamped);
                if !(sx >= 0.0 && sy >= 0.0 && sx < wf && sy < hf) {
                    continue;
                }
                let (qx, qy) = (sx as usize, sy as usize);
                let qk = depth[l.index(qx, qy)];
                if qk == f32::NEG_INFINITY {
                    continue;
                }
                let px = qx as f32 + 0.5 - cx;
                let py = cy - (qy as f32 + 0.5);
                let qp = if ortho {
                    Vec3::new(px * inv_scale, py * inv_scale, qk)
                } else {
                    let inv_qk = 1.0 / qk;
                    let k = inv_qk * inv_scale;
                    Vec3::new(px * k, py * k, -inv_qk)
                };
                let d = qp - p;
                let len_sq = d.length_squared();
                if !(len_sq > 1e-12) || len_sq > max_d_sq {
                    continue;
                }
                let len = len_sq.sqrt();
                let cos = n.dot(d) / len;
                let fall = 1.0 - len * inv_max_d;
                valley += (cos - 0.1).max(0.0) * fall;
                ridge += (-cos - 0.1).max(0.0) * fall;
            }
            f *= (1.0 - wb.cavity_valley * valley * (1.5 / 12.0)).clamp(0.2, 1.0) * (1.0 + wb.cavity_ridge * ridge * (0.8 / 12.0));
        }
    }
    f
}

/// Row `y` of a `w`-wide id buffer with the rows above and below (the row
/// itself stands in past the top and bottom edges).
#[inline]
fn rows3(ids: &[u32], w: usize, h: usize, y: usize) -> (&[u32], &[u32], &[u32]) {
    let line = &ids[y * w..(y + 1) * w];
    let up = if y > 0 { &ids[(y - 1) * w..y * w] } else { line };
    let dn = if y + 1 < h { &ids[(y + 1) * w..(y + 2) * w] } else { line };
    (line, up, dn)
}

/// Whether a pixel is on the near side of an object's silhouette.
fn object_edge(objs: &[u32], depth: &[f32], l: &Layout, w: usize, h: usize, x: usize, y: usize) -> bool {
    let id = objs[y * w + x];
    if id == 0 {
        return false;
    }
    let d = depth[l.index(x, y)];
    for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
        let (xx, yy) = (x as i32 + dx, y as i32 + dy);
        if xx < 0 || yy < 0 || xx >= w as i32 || yy >= h as i32 {
            continue;
        }
        let q = objs[yy as usize * w + xx as usize];
        if q != id && (q == 0 || depth[l.index(xx as usize, yy as usize)] < d) {
            return true;
        }
    }
    false
}

/// Vertex-stage output.
#[derive(Clone, Copy, Debug, Default)]
struct VertOut {
    /// View-space position.
    v: Vec3,
    /// Projected (valid when in front of the near plane).
    s: SVert,
    /// View-space smooth normal (zero for flat-shaded objects).
    n: Vec3,
    /// Studio lighting of the smooth vertex normal.
    diff: f32,
    add: f32,
    /// The same for the reversed normal (back faces); NaN when it faces away.
    bdiff: f32,
    badd: f32,
}

/// Per-frame working memory, reused between draws.
#[derive(Debug, Default)]
struct Scratch {
    visible: Vec<usize>,
    ranges: Vec<(usize, usize)>,
    verts: Vec<VertOut>,
    bins: Bins<SolidTri>,
    /// Tile-major visibility buffer.
    depth: Vec<f32>,
    ids: Vec<u32>,
    /// Colours interpolated during rasterization: RGB and the object slot
    /// + 1 in the top byte (0: shade in the resolve).
    colors: Vec<u32>,
    /// Row-major object slot + 1 per pixel (0: background).
    obj: Vec<u32>,
    /// Row-major view normals (cavity).
    normals: Vec<Vec3>,
    /// X-ray accumulation (tile-major).
    accum: Vec<[f32; 4]>,
    reveal: Vec<f32>,
    lines: Vec<Line>,
    screen_lines: Vec<ScreenLine>,
    /// Flat CSR band-line bins (reused across frames).
    band_offsets: Vec<u32>,
    band_cursor: Vec<u32>,
    band_lines: Vec<u32>,
    shadow: Option<((u64, [u32; 3], usize), ShadowMap)>,
    shadow_bins: Bins<()>,
    /// Lazy SAH-BVH for repeated picks on dense scenes.
    pick_bvh_gen: u64,
    pick_hits: u32,
    pick_bvh: Option<(u64, Bvh, Vec<u32>)>,
}

/// Clip a 2D projected segment against `[-1, w + 1] x [-1, h + 1]` (Liang-Barsky),
/// rejecting completely off-screen lines and recording the exact band range touched.
#[inline]
#[allow(clippy::too_many_arguments)]
fn clip_screen_line(pa: (f32, f32, f32), pb: (f32, f32, f32), color: [f32; 3], alpha: f32, w: f32, h: f32, n_bands: usize) -> Option<ScreenLine> {
    if !(pa.0.is_finite() && pa.1.is_finite() && pa.2.is_finite() && pb.0.is_finite() && pb.1.is_finite() && pb.2.is_finite()) {
        return None;
    }
    let (dx, dy) = (pb.0 - pa.0, pb.1 - pa.1);
    let mut t0 = 0.0f32;
    let mut t1 = 1.0f32;
    #[inline(always)]
    fn clip_edge(p: f32, q: f32, t0: &mut f32, t1: &mut f32) -> bool {
        if p == 0.0 {
            q >= 0.0
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > *t1 {
                    return false;
                }
                if r > *t0 {
                    *t0 = r;
                }
            } else {
                if r < *t0 {
                    return false;
                }
                if r < *t1 {
                    *t1 = r;
                }
            }
            true
        }
    }
    if !clip_edge(-dx, pa.0 + 1.0, &mut t0, &mut t1)
        || !clip_edge(dx, w + 1.0 - pa.0, &mut t0, &mut t1)
        || !clip_edge(-dy, pa.1 + 1.0, &mut t0, &mut t1)
        || !clip_edge(dy, h + 1.0 - pa.1, &mut t0, &mut t1)
    {
        return None;
    }
    let cy0 = pa.1 + dy * t0;
    let cy1 = pa.1 + dy * t1;
    let ymin = ffloor(cy0.min(cy1)) as i32;
    let ymax = fceil(cy0.max(cy1)) as i32;
    if ymax < 0 || ymin >= h as i32 {
        return None;
    }
    let y0_band = (ymin.max(0) as usize / TILE).min(n_bands - 1) as u16;
    let y1_band = ((ymax.min(h as i32 - 1).max(0)) as usize / TILE).min(n_bands - 1) as u16;
    // If the unclipped segment would exceed the DDA step cap (e.g. close to the
    // near plane), replace endpoints with the exact screen-clipped segment so it
    // never drops out.
    let steps = dx.abs().max(dy.abs()).ceil();
    let (a, b) = if !steps.is_finite() || steps > 1e5 {
        let dz = pb.2 - pa.2;
        ((pa.0 + dx * t0, pa.1 + dy * t0, pa.2 + dz * t0), (pa.0 + dx * t1, pa.1 + dy * t1, pa.2 + dz * t1))
    } else {
        (pa, pb)
    };
    Some(ScreenLine { a, b, color, alpha, y0_band, y1_band })
}

#[inline]
fn line_to_screen(cam: &RasterCamera, l: &Line, w: f32, h: f32, n_bands: usize) -> Option<ScreenLine> {
    if !(is_finite_vec3(l.a) && is_finite_vec3(l.b)) {
        return None;
    }
    let (mut a, mut b) = (cam.to_view(l.a), cam.to_view(l.b));
    let nz = cam.near_z();
    if a.z > nz && b.z > nz {
        return None;
    }
    if a.z > nz {
        a = b.lerp(a, (nz - b.z) / (a.z - b.z));
        a.z = nz;
    } else if b.z > nz {
        b = a.lerp(b, (nz - a.z) / (b.z - a.z));
        b.z = nz;
    }
    let (pa, pb) = (cam.project(a)?, cam.project(b)?);
    clip_screen_line(pa, pb, l.color, l.alpha, w, h, n_bands)
}

/// Project a mesh edge using pre-transformed/projected `VertOut` cache (skips
/// `to_view` and `project` whenever both endpoints are in front of `near_z`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn view_edge_to_screen(cam: &RasterCamera, va: &VertOut, vb: &VertOut, nz: f32, color: [f32; 3], alpha: f32, w: f32, h: f32, n_bands: usize) -> Option<ScreenLine> {
    let (mut a, mut b) = (va.v, vb.v);
    if !(is_finite_vec3(a) && is_finite_vec3(b)) {
        return None;
    }
    if a.z <= nz && b.z <= nz {
        return clip_screen_line((va.s.x, va.s.y, va.s.z), (vb.s.x, vb.s.y, vb.s.z), color, alpha, w, h, n_bands);
    }
    if a.z > nz && b.z > nz {
        return None;
    }
    if a.z > nz {
        a = b.lerp(a, (nz - b.z) / (a.z - b.z));
        a.z = nz;
        let pa = cam.project(a)?;
        clip_screen_line(pa, (vb.s.x, vb.s.y, vb.s.z), color, alpha, w, h, n_bands)
    } else {
        b = a.lerp(b, (nz - a.z) / (b.z - a.z));
        b.z = nz;
        let pb = cam.project(b)?;
        clip_screen_line((va.s.x, va.s.y, va.s.z), pb, color, alpha, w, h, n_bands)
    }
}

/// Bin `lines` into horizontal `TILE`-high bands (CSR layout) and rasterize in parallel.
#[allow(clippy::too_many_arguments)]
fn draw_binned_lines(
    out: &mut [u8],
    lines: &[ScreenLine],
    depth: &[f32],
    offsets: &mut Vec<u32>,
    cursor: &mut Vec<u32>,
    indices: &mut Vec<u32>,
    w: usize,
    band_h: usize,
    n_bands: usize,
    layout: Layout,
    threads: usize,
    depth_test: bool,
) {
    if lines.is_empty() {
        return;
    }
    offsets.clear();
    offsets.resize(n_bands + 1, 0);
    for l in lines {
        for b in l.y0_band as usize..=l.y1_band as usize {
            offsets[b + 1] += 1;
        }
    }
    let mut sum = 0u32;
    for b in 0..n_bands {
        sum += offsets[b + 1];
        offsets[b + 1] = sum;
    }
    if sum == 0 {
        return;
    }
    cursor.clear();
    cursor.extend_from_slice(&offsets[..n_bands]);
    indices.resize(sum as usize, 0);
    for (li, l) in lines.iter().enumerate() {
        let idx = li as u32;
        for b in l.y0_band as usize..=l.y1_band as usize {
            let pos = cursor[b] as usize;
            indices[pos] = idx;
            cursor[b] += 1;
        }
    }
    let offsets_ref = offsets.as_slice();
    let indices_ref = indices.as_slice();
    parallel_for_each(out.chunks_mut(w * 4 * band_h).enumerate(), threads, |(b, rgba)| {
        let start = offsets_ref[b] as usize;
        let end = offsets_ref[b + 1] as usize;
        if start == end {
            return;
        }
        let y0 = b * band_h;
        let rows = rgba.len() / (w * 4);
        let mut band = Band { w, y0, y1: y0 + rows, rgba, depth, tile_row_base: b * layout.tx, depth_test };
        for &li in &indices_ref[start..end] {
            band.line(&lines[li as usize]);
        }
    });
}

#[derive(Clone, Copy, Debug)]
struct ScreenLine {
    a: (f32, f32, f32),
    b: (f32, f32, f32),
    color: [f32; 3],
    alpha: f32,
    y0_band: u16,
    y1_band: u16,
}

/// RGB bytes and the object slot + 1 (when it fits a byte; else it is
/// looked up) in the top byte; 0 means "not packed".
#[inline(always)]
fn pack_obj(c: Vec3, obj: u32) -> u32 {
    u32::from_le_bytes([to_byte(c.x), to_byte(c.y), to_byte(c.z), obj as u8])
}

#[inline(always)]
fn to_byte(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// The rows `y0..y1` of the frame, owned by one worker while drawing lines.
struct Band<'a> {
    w: usize,
    y0: usize,
    y1: usize,
    rgba: &'a mut [u8],
    /// The whole frame's depth keys (tile-major).
    depth: &'a [f32],
    tile_row_base: usize,
    depth_test: bool,
}

impl Band<'_> {
    /// Depth-tested, alpha-blended one-pixel line (DDA), clipped to the band in X & Y.
    #[inline]
    fn line(&mut self, l: &ScreenLine) {
        let ((xa, ya, za), (xb, yb, zb)) = (l.a, l.b);
        let (dx, dy) = (xb - xa, yb - ya);
        let steps = dx.abs().max(dy.abs()).ceil();
        if !steps.is_finite() || steps > 1e5 {
            return;
        }
        let steps = steps.max(1.0);
        let (y0f, y1f, wf) = (self.y0 as f32, self.y1 as f32, self.w as f32);
        // Fast path: both endpoints lie strictly inside an interior 1px margin of this band
        // and viewport width, so IEEE-754 `xa + dx * t` / `ya + dy * t` can never round onto a boundary.
        let inside = xa >= 1.0 && xb >= 1.0 && xa <= wf - 1.0 && xb <= wf - 1.0 && ya >= y0f + 1.0 && yb >= y0f + 1.0 && ya <= y1f - 1.0 && yb <= y1f - 1.0;
        let (k0, k1) = if inside {
            (0i64, steps as i64)
        } else {
            let (mut t0, mut t1) = (0.0f32, 1.0f32);
            if dy.abs() > 1e-6 {
                let inv_dy = 1.0 / dy;
                let (ta, tb) = ((y0f - 1.0 - ya) * inv_dy, (y1f + 1.0 - ya) * inv_dy);
                t0 = t0.max(ta.min(tb));
                t1 = t1.min(ta.max(tb));
            } else if ya < y0f - 1.0 || ya > y1f + 1.0 {
                return;
            }
            if dx.abs() > 1e-6 {
                let inv_dx = 1.0 / dx;
                let (ta, tb) = ((-1.0 - xa) * inv_dx, (wf + 1.0 - xa) * inv_dx);
                t0 = t0.max(ta.min(tb));
                t1 = t1.min(ta.max(tb));
            } else if xa < -1.0 || xa > wf + 1.0 {
                return;
            }
            if t1 < t0 {
                return;
            }
            ((t0 * steps).floor() as i64, (t1 * steps).ceil() as i64)
        };
        let inv_steps = 1.0 / steps;
        let dz = zb - za;
        let a = l.alpha;
        let alpha_b = to_byte(a);
        let opaque = a >= 1.0;
        let (lr, lg, lb) = if opaque {
            (to_byte(l.color[0]), to_byte(l.color[1]), to_byte(l.color[2]))
        } else {
            (0, 0, 0)
        };
        let one_minus_a = 1.0 - a;
        let (la0, la1, la2) = (l.color[0] * a * 255.0, l.color[1] * a * 255.0, l.color[2] * a * 255.0);
        for k in k0..=k1 {
            let t = (k as f32 * inv_steps).min(1.0);
            let (px, py) = if inside {
                ((xa + dx * t) as usize, (ya + dy * t) as usize)
            } else {
                let (pxf, pyf) = (ffloor(xa + dx * t), ffloor(ya + dy * t));
                if pxf < 0.0 || pyf < y0f || pxf >= wf || pyf >= y1f {
                    continue;
                }
                (pxf as usize, pyf as usize)
            };
            let ry = py - self.y0;
            if self.depth_test {
                let d = za + dz * t;
                let zbuf = self.depth[(self.tile_row_base + (px >> 5)) * TILE_PX + (ry << 5) + (px & 31)];
                if d < zbuf - zbuf.abs() * 2e-3 - 1e-7 {
                    continue;
                }
            }
            let o = (ry * self.w + px) * 4;
            if opaque {
                self.rgba[o] = lr;
                self.rgba[o + 1] = lg;
                self.rgba[o + 2] = lb;
                self.rgba[o + 3] = 255;
            } else {
                self.rgba[o] = ((self.rgba[o] as f32 * one_minus_a + la0).clamp(0.0, 255.0) + 0.5) as u8;
                self.rgba[o + 1] = ((self.rgba[o + 1] as f32 * one_minus_a + la1).clamp(0.0, 255.0) + 0.5) as u8;
                self.rgba[o + 2] = ((self.rgba[o + 2] as f32 * one_minus_a + la2).clamp(0.0, 255.0) + 0.5) as u8;
                self.rgba[o + 3] = self.rgba[o + 3].max(alpha_b);
            }
        }
    }
}

/// Floor grid on z = 0 around the view target with X (red) and Y (green) axes.
fn grid_lines(view: &ViewCamera, out: &mut Vec<Line>) {
    if !(view.distance.is_finite() && is_finite_vec3(view.target)) {
        return;
    }
    let spacing = 10f32.powf((view.distance / 15.0).max(1e-3).log10().floor().max(0.0));
    let extent = (view.distance * 2.0 / spacing).ceil().clamp(10.0, 100.0) as i32;
    let (cx, cy) = ((view.target.x / spacing).round() as i32, (view.target.y / spacing).round() as i32);
    let radius = extent as f32 * spacing;
    let inv_radius = 1.0 / radius;
    let max_r_sq = radius * radius;
    let (tx, ty) = (view.target.x, view.target.y);
    let mut seg = |a: Vec3, b: Vec3, color: [f32; 3], alpha: f32| {
        let mx = (a.x + b.x) * 0.5 - tx;
        let my = (a.y + b.y) * 0.5 - ty;
        let d2 = mx * mx + my * my;
        if d2 >= max_r_sq {
            return;
        }
        let al = alpha * (1.0 - d2.sqrt() * inv_radius);
        if al > 0.01 {
            out.push(Line { a, b, color, alpha: al });
        }
    };
    const GRID: [f32; 3] = [0.38, 0.38, 0.38];
    const XAXIS: [f32; 3] = [0.85, 0.24, 0.29];
    const YAXIS: [f32; 3] = [0.45, 0.68, 0.18];
    // Each line is split into a few segments so the fade can follow distance.
    const SEGMENTS: i32 = 12;
    let span = 2.0 * radius;
    let step = span / SEGMENTS as f32;
    let x_base = (cx - extent) as f32 * spacing;
    let y_base = (cy - extent) as f32 * spacing;
    for i in -extent..=extent {
        let x = (cx + i) as f32 * spacing;
        let y = (cy + i) as f32 * spacing;
        let (cy_col, cy_a) = if cx + i == 0 { (YAXIS, 1.0) } else { (GRID, 0.6) };
        let (cx_col, cx_a) = if cy + i == 0 { (XAXIS, 1.0) } else { (GRID, 0.6) };
        for k in 0..SEGMENTS {
            let t0 = k as f32 * step;
            let t1 = (k + 1) as f32 * step;
            // Lines parallel to Y at x, and parallel to X at y.
            seg(Vec3::new(x, y_base + t0, 0.0), Vec3::new(x, y_base + t1, 0.0), cy_col, cy_a);
            seg(Vec3::new(x_base + t0, y, 0.0), Vec3::new(x_base + t1, y, 0.0), cx_col, cx_a);
        }
    }
}

/// Wire gizmo for non-mesh objects, in object space.
fn gizmo_lines(data: &ObjectData) -> Vec<(Vec3, Vec3)> {
    let mut l = Vec::new();
    match data {
        ObjectData::Camera(c) => {
            let d = 1.0;
            let hy = d * (c.fov_y * 0.5).tan();
            let hx = hy * 16.0 / 9.0;
            let corners = [Vec3::new(-hx, -hy, -d), Vec3::new(hx, -hy, -d), Vec3::new(hx, hy, -d), Vec3::new(-hx, hy, -d)];
            for k in 0..4 {
                l.push((Vec3::ZERO, corners[k]));
                l.push((corners[k], corners[(k + 1) % 4]));
            }
            // Up triangle.
            l.push((Vec3::new(-hx * 0.5, hy * 1.1, -d), Vec3::new(0.0, hy * 1.6, -d)));
            l.push((Vec3::new(0.0, hy * 1.6, -d), Vec3::new(hx * 0.5, hy * 1.1, -d)));
        }
        ObjectData::Light(_) => {
            let r = 0.2;
            for k in 0..16 {
                let (a0, a1) = (k as f32 / 16.0 * core::f32::consts::TAU, (k + 1) as f32 / 16.0 * core::f32::consts::TAU);
                l.push((Vec3::new(a0.cos() * r, a0.sin() * r, 0.0), Vec3::new(a1.cos() * r, a1.sin() * r, 0.0)));
            }
            l.push((Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0)));
        }
        _ => {
            for a in [Vec3::X, Vec3::Y, Vec3::Z] {
                l.push((-a, a));
            }
        }
    }
    l
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives;
    use crate::render::workbench::ShadingPreset;

    #[test]
    fn world_normals_preset_renders_world_axis_colors() {
        let mut s = Scene::new();
        let mut cube = primitives::cube(2.0);
        for p in &mut cube.positions {
            p.z += 1.0;
        }
        s.add_mesh_object("Cube", cube);
        let vs = ViewportScene::new(&s);
        let cam = ViewCamera { target: Vec3::new(0.0, 0.0, 1.0), distance: 6.0, yaw: -0.6, pitch: 0.5, ..ViewCamera::default() };
        let mut st = ViewportSettings { width: 96, height: 72, grid: false, overlays: false, threads: 1, background: Some([0.0; 3]), ..ViewportSettings::default() };
        ShadingPreset::WorldNormals.apply_to_viewport(&mut st);
        let img = vs.draw(&cam, &st);
        // Must have strongly blue-dominant top face (+Z -> (0.5, 0.5, 1.0)) and distinct faces.
        let top_face = img.chunks_exact(4).filter(|p| p[2] > 230 && p[0] > 100 && p[0] < 160).count();
        assert!(top_face > 20, "expected world +Z face pixels, found {top_face}");
        // Must stay thread-count independent.
        let mt = vs.draw(&cam, &ViewportSettings { threads: 4, ..st });
        assert_eq!(img, mt);
    }

    #[test]
    fn shadow_catcher_darkens_ground_plane_shadow_without_floor_mesh() {
        let mut s = Scene::new();
        let mut cube = primitives::cube(2.0);
        for p in &mut cube.positions {
            p.z += 1.0;
        }
        s.add_mesh_object("Cube", cube);
        let vs = ViewportScene::new(&s);
        let cam = ViewCamera { target: Vec3::new(0.0, 0.0, 0.5), distance: 8.0, yaw: 0.4, pitch: 0.55, ..ViewCamera::default() };
        let base = ViewportSettings { width: 120, height: 80, grid: false, overlays: false, threads: 1, background: Some([0.6, 0.6, 0.6]), ..ViewportSettings::default() };
        let no_sc = vs.draw(&cam, &base);
        let with_sc = vs.draw(&cam, &ViewportSettings { shadow_catcher: true, shadow_catcher_intensity: 0.7, ..base });
        let darkened = no_sc.chunks_exact(4).zip(with_sc.chunks_exact(4)).filter(|(a, b)| b[0] + 20 < a[0]).count();
        assert!(darkened > 30, "expected ground shadow catcher pixels, got {darkened}");
        // Multi-threaded determinism check.
        assert_eq!(with_sc, vs.draw(&cam, &ViewportSettings { threads: 5, shadow_catcher: true, shadow_catcher_intensity: 0.7, ..base }));
    }

    #[test]
    fn band_line_boundary_endpoints_never_panic() {
        let w = 64usize;
        let layout = Layout::new(w, TILE);
        let depth = vec![f32::NEG_INFINITY; layout.len()];
        let mut rgba = vec![0u8; w * TILE * 4];
        let mut band = Band { w, y0: 0, y1: TILE, rgba: &mut rgba, depth: &depth, tile_row_base: 0, depth_test: true };
        // Exact IEEE-754 rounding counterexamples right below `w` and `y1`.
        let near_w = f32::from_bits((w as f32).to_bits() - 1);
        let near_y1 = f32::from_bits((TILE as f32).to_bits() - 1);
        for l in [
            ScreenLine { a: (3.0 * 2.0f32.powi(-19), 31.0, 1.0), b: (near_w, 31.0, 1.0), color: [1.0; 3], alpha: 1.0, y0_band: 0, y1_band: 0 },
            ScreenLine { a: (10.0, 3.0 * 2.0f32.powi(-20), 1.0), b: (10.0, near_y1, 1.0), color: [1.0; 3], alpha: 0.6, y0_band: 0, y1_band: 0 },
            ScreenLine { a: (near_w, near_y1, 1.0), b: (0.0, 0.0, 1.0), color: [1.0; 3], alpha: 0.6, y0_band: 0, y1_band: 0 },
        ] {
            band.line(&l);
        }
        assert!(rgba.iter().any(|&b| b > 0));
    }

    #[test]
    fn disp_tex_sample_large_and_nan_uvs_are_valid() {
        let img = Image { name: "t".into(), width: 2, height: 2, pixels: vec![[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]] };
        let tex = DispTex::from(&img).unwrap();
        let ref0 = tex.sample(0.0, 0.0);
        let big = tex.sample(1e10, -1e10);
        assert!((big - ref0).length() < 1e-5, "big UV drifted: {big:?} vs {ref0:?}");
        assert_eq!(tex.sample(f32::NAN, 0.5), Vec3::ZERO);
    }
}
