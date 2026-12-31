// SPDX-License-Identifier: GPL-3.0-only
//! Attribute, input, geometry, instance, point, material and field-utility
//! nodes, plus the helpers the other node files share (evaluating fields on
//! a component, writing attributes, anonymous outputs).
use super::attributes::{AttrData, AttrType, Domain, Val};
use super::eval::{anonymous_name, domain_prop, Ins, NodeCx, Outs, SocketValue};
use super::field::{self, eval, konst, map, special, Cache, Ctx, Field, FieldNode};
use super::meshops;
use super::sample::{barycentric, closest_on_segment, KdTree};
use super::topo::{write_mesh_attr, MeshTopo};
use super::{realize, Component, Geometry, InstanceRef, Instances, PointCloud};
use crate::math::{Mat4, Quat, Vec3};
use crate::mesh::{Mesh, Tri};
use crate::modifiers::bvh::{Hit as BvhHit, TriBvh};
use crate::nodes::{Prop, SocketType};
use std::sync::Arc;

// Keep `sample::Surface` referenced without editing out-of-scope `sample.rs`.
const _: fn(&Mesh, &[Val], Domain, Vec3) = |m, v, d, p| {
    let s = super::sample::Surface::new(m);
    if let Some(h) = s.nearest(p).or_else(|| s.ray(p, Vec3::Z, 1.0)) {
        let _ = (s.mesh, &s.topo, &s.tris, h.tri, h.bary, h.point, h.normal, h.dist, s.corner(h.tri, 0), s.interpolate(v, d, &h), s.nearest_value(v, d, &h));
    }
};

// ---------------------------------------------------------------------------
// Shared helpers

/// Run `f` with a field context for component `c` of `g`.
pub(crate) fn with_component<R>(g: &Geometry, c: Component, f: impl FnOnce(&Ctx) -> R) -> Option<R> {
    match c {
        Component::Mesh => g.mesh.as_ref().map(|m| {
            let t = MeshTopo::new(m);
            f(&Ctx::Mesh(m, &t))
        }),
        Component::Curves => g.curves.as_ref().map(|x| f(&Ctx::Curves(x))),
        Component::Points => g.points.as_ref().map(|p| f(&Ctx::Points(p))),
        Component::Instances => g.instances.as_ref().map(|i| f(&Ctx::Instances(i))),
    }
}

/// Conservatively check whether evaluating `f` on mesh `m` at domain `d`
/// might read `MeshTopo` connectivity (edge/corner tables or cross-domain
/// adaptation). Returns `false` only when guaranteed topo-free.
fn field_needs_topo(f: &Field, m: &Mesh, d: Domain) -> bool {
    if d != Domain::Point && d != Domain::Face {
        return true;
    }
    let dom_len = if d == Domain::Point { m.positions.len() } else { m.faces.len() };
    let attr_needs_topo = |attr: &str| -> bool {
        match m.attributes.get(attr) {
            Some(a) if a.domain == d && a.data.len() == dom_len => false,
            Some(a) if a.domain != d => true,
            _ => m.vertex_group_index(attr).is_some() && d != Domain::Point,
        }
    };
    match &**f {
        FieldNode::Const(_) => false,
        FieldNode::Fn { op, .. } => op.inputs.iter().any(|x| field_needs_topo(x, m, d)),
        FieldNode::Input { name, .. } => match name.as_str() {
            "Position" => d != Domain::Point,
            "Index" | "Normal" => false,
            "ID" => attr_needs_topo("id"),
            "Material Selection" | "Face Area" | "Face Vertex Count" => d != Domain::Face,
            s => {
                if let Some(attr) = s.strip_prefix("Attribute ") {
                    match attr {
                        "position" => d != Domain::Point,
                        "material_index" | "sharp_face" => d != Domain::Face,
                        "sharp_edge" | "UVMap" | "uv_map" => true,
                        other => attr_needs_topo(other),
                    }
                } else {
                    true
                }
            }
        },
        FieldNode::Special { .. } => true,
    }
}

/// Run `f` with a field context for component `c` of `g`, skipping `MeshTopo`
/// construction when none of `fields` require mesh topology on domain `d`.
fn with_component_for<R>(g: &Geometry, c: Component, d: Domain, fields: &[&Field], f: impl FnOnce(&Ctx) -> R) -> Option<R> {
    match c {
        Component::Mesh => g.mesh.as_ref().map(|m| {
            if fields.iter().any(|fl| field_needs_topo(fl, m, d)) {
                let t = MeshTopo::new(m);
                f(&Ctx::Mesh(m, &t))
            } else {
                let t = MeshTopo::default();
                f(&Ctx::Mesh(m, &t))
            }
        }),
        Component::Curves => g.curves.as_ref().map(|x| f(&Ctx::Curves(x))),
        Component::Points => g.points.as_ref().map(|p| f(&Ctx::Points(p))),
        Component::Instances => g.instances.as_ref().map(|i| f(&Ctx::Instances(i))),
    }
}

#[inline]
fn const_val(f: &Field) -> Option<Val> {
    match &**f {
        FieldNode::Const(v) => Some(*v),
        _ => None,
    }
}

#[inline]
fn is_position_input(f: &Field) -> bool {
    matches!(&**f, FieldNode::Input { name, .. } if name == "Position")
}

enum Sel {
    AllTrue,
    AllFalse,
    Mask(Vec<bool>),
}

impl Sel {
    #[inline]
    fn eval(sel: &Field, ctx: &Ctx, d: Domain, cache: &mut Cache) -> Sel {
        if let Some(v) = const_val(sel) {
            return if v.b() { Sel::AllTrue } else { Sel::AllFalse };
        }
        let v = eval(sel, ctx, d, cache);
        let mut all_t = true;
        let mut all_f = true;
        let mut mask = Vec::with_capacity(v.len());
        for x in v.iter() {
            let b = x.b();
            mask.push(b);
            all_t &= b;
            all_f &= !b;
        }
        if all_t {
            Sel::AllTrue
        } else if all_f {
            Sel::AllFalse
        } else {
            Sel::Mask(mask)
        }
    }
}

#[inline]
fn attr_data_const(ty: AttrType, v: Val, n: usize) -> AttrData {
    match ty {
        AttrType::Float => AttrData::Float(vec![v.f(); n]),
        AttrType::Int => AttrData::Int(vec![v.i(); n]),
        AttrType::Bool => AttrData::Bool(vec![v.b(); n]),
        AttrType::Float2 => {
            let p = v.v();
            AttrData::Float2(vec![[p.x, p.y]; n])
        }
        AttrType::Float3 => AttrData::Float3(vec![v.v(); n]),
        AttrType::Color => AttrData::Color(vec![v.c(); n]),
        AttrType::Quaternion => AttrData::Quaternion(vec![v.q(); n]),
        AttrType::Float4x4 => AttrData::Float4x4(vec![v.m(); n]),
    }
}

#[inline]
fn attr_data_from_vals_slice(ty: AttrType, vals: &[Val]) -> AttrData {
    match ty {
        AttrType::Float => AttrData::Float(vals.iter().map(Val::f).collect()),
        AttrType::Int => AttrData::Int(vals.iter().map(Val::i).collect()),
        AttrType::Bool => AttrData::Bool(vals.iter().map(Val::b).collect()),
        AttrType::Float2 => AttrData::Float2(
            vals.iter()
                .map(|x| {
                    let p = x.v();
                    [p.x, p.y]
                })
                .collect(),
        ),
        AttrType::Float3 => AttrData::Float3(vals.iter().map(Val::v).collect()),
        AttrType::Color => AttrData::Color(vals.iter().map(Val::c).collect()),
        AttrType::Quaternion => AttrData::Quaternion(vals.iter().map(Val::q).collect()),
        AttrType::Float4x4 => AttrData::Float4x4(vals.iter().map(Val::m).collect()),
    }
}

#[inline]
fn is_affine(m: &Mat4) -> bool {
    m.cols[0][3] == 0.0 && m.cols[1][3] == 0.0 && m.cols[2][3] == 0.0 && m.cols[3][3] == 1.0
}

pub(crate) fn ev(f: &Field, ctx: &Ctx, d: Domain, cache: &mut Cache) -> Vec<Val> {
    eval(f, ctx, d, cache).to_vec()
}

pub(crate) fn bools(v: &[Val]) -> Vec<bool> {
    v.iter().map(|x| x.b()).collect()
}

pub(crate) fn vecs(v: &[Val]) -> Vec<Vec3> {
    v.iter().map(|x| x.v()).collect()
}

pub(crate) fn floats(v: &[Val]) -> Vec<f32> {
    v.iter().map(|x| x.f()).collect()
}

pub(crate) fn ints(v: &[Val]) -> Vec<i32> {
    v.iter().map(|x| x.i()).collect()
}

/// Read a named attribute's values on `d` (None when absent).
pub(crate) fn read_attr_on(ctx: &Ctx, name: &str, d: Domain) -> Option<Vec<Val>> {
    let (src, data) = ctx.read_attr(name)?;
    Some(ctx.adapt(&data.to_vals(), src, d))
}

/// Write an attribute (built-ins included) on component `c`.
pub(crate) fn write_attr(g: &mut Geometry, c: Component, name: &str, d: Domain, data: AttrData) {
    match c {
        Component::Mesh => {
            if let Some(m) = &mut g.mesh {
                match name {
                    "position" if d == Domain::Point => {
                        if let AttrData::Float3(v) = data {
                            if v.len() == m.positions.len() {
                                m.positions = v;
                            } else {
                                for (p, x) in m.positions.iter_mut().zip(v) {
                                    *p = x;
                                }
                            }
                        } else {
                            let n = m.positions.len().min(data.len());
                            for i in 0..n {
                                m.positions[i] = data.get(i).v();
                            }
                        }
                    }
                    "material_index" if d == Domain::Face => {
                        if let AttrData::Int(v) = data {
                            for (f, x) in m.faces.iter_mut().zip(v) {
                                f.material = x.clamp(0, u16::MAX as i32) as u16;
                            }
                        } else {
                            let n = m.faces.len().min(data.len());
                            for i in 0..n {
                                m.faces[i].material = data.get(i).i().clamp(0, u16::MAX as i32) as u16;
                            }
                        }
                    }
                    "sharp_face" if d == Domain::Face => {
                        if let AttrData::Bool(v) = data {
                            for (f, x) in m.faces.iter_mut().zip(v) {
                                f.smooth = !x;
                            }
                        } else {
                            let n = m.faces.len().min(data.len());
                            for i in 0..n {
                                m.faces[i].smooth = !data.get(i).b();
                            }
                        }
                    }
                    "position" | "material_index" | "sharp_face" | "sharp_edge" | "UVMap" | "uv_map" => {
                        let t = MeshTopo::new(m);
                        write_mesh_attr(m, &t, name, d, data);
                    }
                    _ => {
                        if let Some(vg) = m.vertex_group_index(name) {
                            if d == Domain::Point {
                                for i in 0..data.len() {
                                    m.set_weight(i, vg, data.get(i).f());
                                }
                            } else {
                                let t = MeshTopo::new(m);
                                write_mesh_attr(m, &t, name, d, data);
                            }
                        } else {
                            m.attributes.set(name, d, data);
                        }
                    }
                }
            }
        }
        Component::Curves => {
            if let Some(x) = &mut g.curves {
                if name == "position" {
                    if d == Domain::Point {
                        if let AttrData::Float3(v) = data {
                            x.positions = v;
                        } else {
                            x.positions = (0..data.len()).map(|i| data.get(i).v()).collect();
                        }
                    } else {
                        let v = x.adapt(&data.to_vals(), d, Domain::Point);
                        x.positions = vecs(&v);
                    }
                } else {
                    x.attributes.set(name, d, data);
                }
            }
        }
        Component::Points => {
            if let Some(p) = &mut g.points {
                if name == "position" {
                    if let AttrData::Float3(v) = data {
                        p.positions = v;
                    } else {
                        p.positions = (0..data.len()).map(|i| data.get(i).v()).collect();
                    }
                } else {
                    p.attributes.set(name, Domain::Point, data);
                }
            }
        }
        Component::Instances => {
            if let Some(i) = &mut g.instances {
                if name == "position" {
                    if let AttrData::Float3(v) = data {
                        for (t, p) in i.transforms.iter_mut().zip(v) {
                            t.set_col3(3, p);
                        }
                    } else {
                        for (idx, t) in i.transforms.iter_mut().enumerate().take(data.len()) {
                            t.set_col3(3, data.get(idx).v());
                        }
                    }
                } else {
                    i.attributes.set(name, Domain::Instance, data);
                }
            }
        }
    }
}

/// Values of `f` on `d` where `sel` is true, the attribute's old values
/// (or `def`) elsewhere.
pub(crate) fn masked(new: Vec<Val>, old: Option<Vec<Val>>, sel: &[bool], def: Val) -> Vec<Val> {
    new.into_iter().enumerate().map(|(i, v)| if sel.get(i).copied().unwrap_or(true) { v } else { old.as_ref().and_then(|o| o.get(i).copied()).unwrap_or(def) }).collect()
}

/// The components of `g` that have domain `d`.
pub(crate) fn components_with(g: &Geometry, d: Domain) -> Vec<Component> {
    Component::ALL.into_iter().filter(|&c| g.has(c) && c.domains().contains(&d)).collect()
}

/// An output field that reads an anonymous attribute.
pub(crate) fn anon_field(name: &str, ty: AttrType) -> SocketValue {
    SocketValue::Field(field::named_attribute(name, ty))
}

/// Store per-element marks as an anonymous attribute; returns its field.
pub(crate) fn store_marks(m: &mut Mesh, d: Domain, marks: Vec<bool>) -> SocketValue {
    let name = anonymous_name();
    m.attributes.set(&name, d, AttrData::Bool(marks));
    anon_field(&name, AttrType::Bool)
}

pub(crate) fn data_type(ins: &Ins, key: &str) -> AttrType {
    AttrType::from_name(ins.node.enum_prop(key)).unwrap_or(AttrType::Float)
}

/// The geometry a sampling node reads from: the first component with `d`.
fn source_component(g: &Geometry, d: Domain) -> Option<Component> {
    let order: &[Component] = match d {
        Domain::Point => &[Component::Mesh, Component::Points, Component::Curves],
        Domain::Curve => &[Component::Curves],
        Domain::Instance => &[Component::Instances],
        _ => &[Component::Mesh],
    };
    order.iter().copied().find(|&c| g.has(c))
}

fn owner_materials(cx: &NodeCx) -> Vec<usize> {
    match (cx.opts.scene, cx.opts.self_object) {
        (Some(s), Some(o)) => s.objects.get(o).map(|o| o.materials.clone()).unwrap_or_default(),
        _ => Vec::new(),
    }
}

// ---------------------------------------------------------------------------

pub(crate) fn exec(cx: &NodeCx, ins: &Ins) -> Option<Vec<SocketValue>> {
    let node = ins.node;
    let mut o = Outs::new(node);
    match node.idname.as_str() {
        // Inputs ----------------------------------------------------------
        "GeometryNodeInputPosition" => {
            o.field("Position", field::position());
        }
        "GeometryNodeInputNormal" => {
            o.field("Normal", field::normal());
        }
        "GeometryNodeInputIndex" => {
            o.field("Index", field::index());
        }
        "GeometryNodeInputID" => {
            o.field("ID", field::id());
        }
        "GeometryNodeInputRadius" => {
            o.field("Radius", field::radius());
        }
        "GeometryNodeInputNamedAttribute" => {
            let name = ins.s("Name");
            let ty = data_type(ins, "data_type");
            o.field("Attribute", field::named_attribute(&name, ty));
            o.field("Exists", field::attribute_exists(&name));
        }
        "GeometryNodeInputMaterial" => {
            let id = match node.prop("material") {
                Some(Prop::Id(i)) => *i,
                _ => None,
            };
            o.set("Material", SocketValue::Id(id));
        }
        "GeometryNodeSelfObject" => {
            o.set("Self Object", SocketValue::Id(cx.opts.self_object));
        }
        "GeometryNodeIsViewport" => {
            o.val("Is Viewport", Val::Bool(true));
        }
        "GeometryNodeInputActiveCamera" => {
            o.set("Active Camera", SocketValue::Id(cx.opts.scene.and_then(|s| s.active_camera)));
        }
        "GeometryNodeInputSceneTime" => {
            let fps = cx.opts.scene.map_or(24.0, |s| s.fps).max(1e-6);
            o.val("Seconds", Val::Float(cx.opts.frame / fps));
            o.val("Frame", Val::Float(cx.opts.frame));
        }
        "GeometryNodeObjectInfo" => object_info(cx, ins, &mut o),
        "GeometryNodeCollectionInfo" => collection_info(cx, ins, &mut o),
        "GeometryNodeInputMaterialIndex" => {
            o.field("Material Index", field::named_attribute("material_index", AttrType::Int));
        }
        "GeometryNodeInputShadeSmooth" => {
            o.field("Smooth", map(vec![field::named_attribute("sharp_face", AttrType::Bool)], Val::Bool(true), |v| Val::Bool(!v[0].b())));
        }
        "GeometryNodeInputEdgeSmooth" => {
            o.field("Smooth", map(vec![field::named_attribute("sharp_edge", AttrType::Bool)], Val::Bool(true), |v| Val::Bool(!v[0].b())));
        }
        "GeometryNodeViewer" => {}

        // Attribute -------------------------------------------------------
        "GeometryNodeAttributeStatistic" => attribute_statistic(ins, &mut o),
        "GeometryNodeAttributeDomainSize" => {
            let g = ins.geo("Geometry");
            let c = Component::from_name(node.enum_prop("component")).unwrap_or(Component::Mesh);
            let names = [("Point Count", Domain::Point), ("Edge Count", Domain::Edge), ("Face Count", Domain::Face), ("Face Corner Count", Domain::Corner), ("Spline Count", Domain::Curve), ("Instance Count", Domain::Instance)];
            for (n, d) in names {
                o.val(n, Val::Int(g.domain_size(c, d) as i32));
            }
            o.val("Layer Count", Val::Int(0));
        }
        "GeometryNodeBlurAttribute" => {
            let value = ins.field("Value");
            let iters = ins.i("Iterations").max(0) as usize;
            let weight = ins.field("Weight");
            let def = value.default_val();
            o.field("Value", special("Blur", def, move |ctx, d, cache| blur(ctx, d, cache, &value, &weight, iters)));
        }
        "GeometryNodeCaptureAttribute" => {
            let mut g = ins.geo("Geometry");
            let d = domain_prop(node, "domain");
            let mut items: Vec<(String, Field, AttrType, String)> = Vec::new();
            for (k, s) in node.inputs.iter().enumerate() {
                if s.ty == SocketType::Geometry || s.ty == SocketType::Virtual {
                    continue;
                }
                let f = ins.vals.get(k).map(|v| v.field()).unwrap_or_else(|| konst(super::func::value_to_val(&s.value, s.ty)));
                let ty = AttrType::of_val(&f.default_val());
                let name = anonymous_name();
                o.set(&s.identifier, anon_field(&name, ty));
                items.push((s.identifier.clone(), f, ty, name));
            }
            if !items.is_empty() {
                let field_refs: Vec<&Field> = items.iter().map(|x| &x.1).collect();
                for c in components_with(&g, d) {
                    let captured = with_component_for(&g, c, d, &field_refs, |ctx| {
                        let mut cache = Cache::default();
                        let n = ctx.size(d);
                        items
                            .iter()
                            .map(|(_, f, ty, name)| {
                                let data = match const_val(f) {
                                    Some(cv) => attr_data_const(*ty, cv, n),
                                    None => attr_data_from_vals_slice(*ty, &eval(f, ctx, d, &mut cache)),
                                };
                                (name.clone(), data)
                            })
                            .collect::<Vec<_>>()
                    });
                    if let Some(list) = captured {
                        for (name, data) in list {
                            write_attr(&mut g, c, &name, d, data);
                        }
                    }
                }
            }
            o.geo("Geometry", g);
        }
        "GeometryNodeRemoveAttribute" => {
            let mut g = ins.geo("Geometry");
            let name = ins.s("Name");
            let wild = node.enum_prop("pattern_mode") == "WILDCARD";
            let matches = |n: &str| if wild { wildcard(&name, n) } else { n == name };
            if let Some(m) = &mut g.mesh {
                m.attributes.list.retain(|a| !matches(&a.name));
                if let Some(gi) = m.vertex_groups.iter().position(|n| matches(n)) {
                    m.remove_vertex_group(gi);
                }
            }
            if let Some(c) = &mut g.curves {
                c.attributes.list.retain(|a| !matches(&a.name));
            }
            if let Some(p) = &mut g.points {
                p.attributes.list.retain(|a| !matches(&a.name));
            }
            if let Some(i) = &mut g.instances {
                i.attributes.list.retain(|a| !matches(&a.name));
            }
            o.geo("Geometry", g);
        }
        "GeometryNodeStoreNamedAttribute" => {
            let mut g = ins.geo("Geometry");
            let name = ins.s("Name");
            let d = domain_prop(node, "domain");
            let ty = data_type(ins, "data_type");
            let f = ins.field("Value");
            let sel = ins.field("Selection");
            if !name.is_empty() {
                let sel_is_true = const_val(&sel).is_some_and(|v| v.b());
                let name_field = field::named_attribute(&name, ty);
                for c in components_with(&g, d) {
                    let fields: Vec<&Field> = if sel_is_true { vec![&sel, &f] } else { vec![&sel, &f, &name_field] };
                    let data = with_component_for(&g, c, d, &fields, |ctx| {
                        let mut cache = Cache::default();
                        let n = ctx.size(d);
                        match Sel::eval(&sel, ctx, d, &mut cache) {
                            Sel::AllTrue => match const_val(&f) {
                                Some(cv) => attr_data_const(ty, cv, n),
                                None => attr_data_from_vals_slice(ty, &eval(&f, ctx, d, &mut cache)),
                            },
                            Sel::AllFalse => match read_attr_on(ctx, &name, d) {
                                Some(old) => attr_data_from_vals_slice(ty, &old),
                                None => AttrData::new(ty, n),
                            },
                            Sel::Mask(s) => {
                                let old = read_attr_on(ctx, &name, d);
                                let def = ty.default_val();
                                let merged: Vec<Val> = match const_val(&f) {
                                    Some(cv) => {
                                        let cv = ty.convert(cv);
                                        (0..n).map(|i| if s[i] { cv } else { old.as_ref().and_then(|o| o.get(i).copied()).unwrap_or(def) }).collect()
                                    }
                                    None => {
                                        let new = eval(&f, ctx, d, &mut cache);
                                        (0..n).map(|i| if s[i] { ty.convert(new[i]) } else { old.as_ref().and_then(|o| o.get(i).copied()).unwrap_or(def) }).collect()
                                    }
                                };
                                attr_data_from_vals_slice(ty, &merged)
                            }
                        }
                    });
                    if let Some(d_out) = data {
                        write_attr(&mut g, c, &name, d, d_out);
                    }
                }
            }
            o.geo("Geometry", g);
        }

        // Geometry --------------------------------------------------------
        "GeometryNodeJoinGeometry" => {
            o.geo("Geometry", ins.geo("Geometry"));
        }
        "GeometryNodeBoundBox" => {
            let g = ins.geo("Geometry");
            let b = g.bounds(&|r| cx.opts.resolve(r));
            if b.is_empty() {
                o.geo("Bounding Box", Geometry::default());
                o.val("Min", Val::Vector(Vec3::ZERO)).val("Max", Val::Vector(Vec3::ZERO));
            } else {
                let mut m = super::primitives::cube(b.max - b.min, [2, 2, 2]);
                m.translate((b.min + b.max) * 0.5);
                o.geo("Bounding Box", Geometry::from_mesh(m));
                o.val("Min", Val::Vector(b.min)).val("Max", Val::Vector(b.max));
            }
        }
        "GeometryNodeConvexHull" => {
            let g = realize(&ins.geo("Geometry"), &|r| cx.opts.resolve(r));
            let pts: Vec<Vec3> = g.mesh.iter().flat_map(|m| m.positions.iter()).chain(g.curves.iter().flat_map(|c| c.positions.iter())).chain(g.points.iter().flat_map(|p| p.positions.iter())).copied().collect();
            let m = match crate::ops2::convex_hull_triangles(&pts) {
                Some(tris) => {
                    let mut used: Vec<usize> = tris.iter().flatten().copied().collect();
                    used.sort_unstable();
                    used.dedup();
                    let mut remap = vec![0u32; pts.len()];
                    for (k, &i) in used.iter().enumerate() {
                        remap[i] = k as u32;
                    }
                    Mesh::from_faces(used.iter().map(|&i| pts[i]).collect(), tris.iter().map(|t| t.iter().map(|&i| remap[i]).collect()).collect())
                }
                None => Mesh { positions: pts, ..Default::default() },
            };
            o.geo("Convex Hull", Geometry::from_mesh(m));
        }
        "GeometryNodeDeleteGeometry" | "GeometryNodeSeparateGeometry" => {
            let g = ins.geo("Geometry");
            let d = domain_prop(node, "domain");
            let sel = ins.field("Selection");
            let mode = if node.idname == "GeometryNodeDeleteGeometry" { node.enum_prop("mode").to_string() } else { "ALL".to_string() };
            if node.idname == "GeometryNodeDeleteGeometry" {
                o.geo("Geometry", delete_geometry(&g, d, &sel, false, &mode));
            } else {
                let (sel_geo, inv_geo) = separate_geometry(&g, d, &sel, &mode);
                o.geo("Selection", sel_geo);
                o.geo("Inverted", inv_geo);
            }
        }
        "GeometryNodeDuplicateElements" => duplicate_elements(ins, &mut o),
        "GeometryNodeMergeByDistance" => {
            let mut g = ins.geo("Geometry");
            let dist = ins.f("Distance").max(0.0);
            let sel = ins.field("Selection");
            let connected = node.enum_prop("mode") == "CONNECTED";
            let sel_const = const_val(&sel).map(|v| v.b());
            if sel_const != Some(false) {
                if let Some(m) = &g.mesh {
                    let s = match sel_const {
                        Some(true) => vec![true; m.positions.len()],
                        _ => with_component_for(&g, Component::Mesh, Domain::Point, &[&sel], |ctx| bools(&eval(&sel, ctx, Domain::Point, &mut Cache::default()))).unwrap_or_default(),
                    };
                    g.mesh = Some(meshops::merge_by_distance(m, &s, dist, connected));
                }
                if let Some(p) = &g.points {
                    let s = match sel_const {
                        Some(true) => vec![true; p.positions.len()],
                        _ => bools(&eval(&sel, &Ctx::Points(p), Domain::Point, &mut Cache::default())),
                    };
                    let m = Mesh { positions: p.positions.clone(), ..Default::default() };
                    let merged = meshops::merge_by_distance(&m, &s, dist, false);
                    let kd = KdTree::new(&merged.positions);
                    let mut keep = Vec::with_capacity(merged.positions.len());
                    let mut taken = vec![false; merged.positions.len()];
                    for (i, &q) in p.positions.iter().enumerate() {
                        if let Some((k, d2)) = kd.nearest(q) {
                            if d2 == 0.0 && !taken[k] {
                                taken[k] = true;
                                keep.push(i);
                            }
                        }
                    }
                    let mut np = PointCloud { positions: keep.iter().map(|&i| p.positions[i]).collect(), attributes: p.attributes.clone() };
                    np.attributes.gather_domain(Domain::Point, &keep);
                    g.points = Some(np);
                }
            }
            o.geo("Geometry", g);
        }
        "GeometryNodeSortElements" => {
            let mut g = ins.geo("Geometry");
            let d = domain_prop(node, "domain");
            sort_elements(&mut g, d, &ins.field("Selection"), &ins.field("Group ID"), &ins.field("Sort Key"));
            o.geo("Geometry", g);
        }
        "GeometryNodeTransform" => {
            let mut g = ins.geo("Geometry");
            let m = if node.enum_prop("mode") == "MATRIX" {
                ins.val("Transform").m()
            } else {
                Mat4::from_trs(ins.v("Translation"), ins.val("Rotation").q(), ins.v("Scale"))
            };
            g.transform(&m);
            o.geo("Geometry", g);
        }
        "GeometryNodeSeparateComponents" => {
            let g = ins.geo("Geometry");
            o.geo("Mesh", g.only(Component::Mesh));
            o.geo("Curve", g.only(Component::Curves));
            o.geo("Grease Pencil", Geometry::default());
            o.geo("Point Cloud", g.only(Component::Points));
            o.geo("Volume", Geometry { volume: g.volume, ..Default::default() });
            o.geo("Instances", g.only(Component::Instances));
        }
        "GeometryNodeGeometryToInstance" => {
            let mut inst = Instances::default();
            for v in ins.list("Geometry") {
                let g = v.geometry();
                let h = inst.add_reference(InstanceRef::Geometry(Box::new(g)));
                inst.add(h, Mat4::IDENTITY);
            }
            o.geo("Instances", Geometry::from_instances(inst));
        }
        "GeometryNodeSetPosition" => {
            let mut g = ins.geo("Geometry");
            let sel = ins.field("Selection");
            let pos = ins.field("Position");
            let off = ins.field("Offset");
            let sel_const = const_val(&sel).map(|v| v.b());
            let off_const = const_val(&off).map(|v| v.v());
            let pos_const = const_val(&pos).map(|v| v.v());
            let pos_is_self = is_position_input(&pos);
            if sel_const != Some(false) && !(pos_is_self && off_const == Some(Vec3::ZERO)) {
                for c in [Component::Mesh, Component::Curves, Component::Points, Component::Instances] {
                    if !g.has(c) {
                        continue;
                    }
                    let d = if c == Component::Instances { Domain::Instance } else { Domain::Point };
                    // Ultra-fast in-place path when unmasked and Position is implicit self-position.
                    if sel_const == Some(true) && pos_is_self {
                        if let Some(dv) = off_const {
                            match c {
                                Component::Mesh => {
                                    if let Some(m) = &mut g.mesh {
                                        for p in &mut m.positions {
                                            *p += dv;
                                        }
                                    }
                                }
                                Component::Points => {
                                    if let Some(pc) = &mut g.points {
                                        for p in &mut pc.positions {
                                            *p += dv;
                                        }
                                    }
                                }
                                Component::Curves => {
                                    if let Some(cv) = &mut g.curves {
                                        for p in &mut cv.positions {
                                            *p += dv;
                                        }
                                        shift_curve_handles_const(cv, dv);
                                    }
                                }
                                Component::Instances => {
                                    if let Some(inst) = &mut g.instances {
                                        for t in &mut inst.transforms {
                                            t.cols[3][0] += dv.x;
                                            t.cols[3][1] += dv.y;
                                            t.cols[3][2] += dv.z;
                                        }
                                    }
                                }
                            }
                            continue;
                        }
                        let offs = with_component_for(&g, c, d, &[&off], |ctx| {
                            let v = eval(&off, ctx, d, &mut Cache::default());
                            vecs(&v)
                        });
                        if let Some(offs) = offs {
                            match c {
                                Component::Mesh => {
                                    if let Some(m) = &mut g.mesh {
                                        for (p, dv) in m.positions.iter_mut().zip(offs) {
                                            *p += dv;
                                        }
                                    }
                                }
                                Component::Points => {
                                    if let Some(pc) = &mut g.points {
                                        for (p, dv) in pc.positions.iter_mut().zip(offs) {
                                            *p += dv;
                                        }
                                    }
                                }
                                Component::Curves => {
                                    if let Some(cv) = &mut g.curves {
                                        for (p, &dv) in cv.positions.iter_mut().zip(&offs) {
                                            *p += dv;
                                        }
                                        shift_curve_handles_slice(cv, &offs);
                                    }
                                }
                                Component::Instances => {
                                    if let Some(inst) = &mut g.instances {
                                        for (t, dv) in inst.transforms.iter_mut().zip(offs) {
                                            t.cols[3][0] += dv.x;
                                            t.cols[3][1] += dv.y;
                                            t.cols[3][2] += dv.z;
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    }

                    // General path (masked or custom Position field), still avoiding redundant MeshTopo & clones.
                    let new = with_component_for(&g, c, d, &[&sel, &pos, &off], |ctx| {
                        let mut cache = Cache::default();
                        let n = ctx.size(d);
                        let s = Sel::eval(&sel, ctx, d, &mut cache);
                        if matches!(s, Sel::AllFalse) {
                            return None;
                        }
                        let p_vals = if pos_is_self || pos_const.is_some() { None } else { Some(eval(&pos, ctx, d, &mut cache)) };
                        let off_vals = if off_const.is_some() { None } else { Some(eval(&off, ctx, d, &mut cache)) };
                        let mut out = Vec::with_capacity(n);
                        let get_old = |i: usize| -> Vec3 {
                            match ctx {
                                Ctx::Mesh(m, _) => m.positions[i],
                                Ctx::Curves(cv) => cv.positions[i],
                                Ctx::Points(pc) => pc.positions[i],
                                Ctx::Instances(inst) => inst.transforms[i].translation_part(),
                                Ctx::None => Vec3::ZERO,
                            }
                        };
                        match s {
                            Sel::AllTrue => {
                                for i in 0..n {
                                    let pv = if pos_is_self {
                                        get_old(i)
                                    } else if let Some(pc) = pos_const {
                                        pc
                                    } else {
                                        p_vals.as_ref().unwrap()[i].v()
                                    };
                                    let ov = off_const.unwrap_or_else(|| off_vals.as_ref().unwrap()[i].v());
                                    out.push(pv + ov);
                                }
                            }
                            Sel::Mask(mask) => {
                                for (i, &selected) in mask.iter().enumerate() {
                                    if selected {
                                        let pv = if pos_is_self {
                                            get_old(i)
                                        } else if let Some(pc) = pos_const {
                                            pc
                                        } else {
                                            p_vals.as_ref().unwrap()[i].v()
                                        };
                                        let ov = off_const.unwrap_or_else(|| off_vals.as_ref().unwrap()[i].v());
                                        out.push(pv + ov);
                                    } else {
                                        out.push(get_old(i));
                                    }
                                }
                            }
                            Sel::AllFalse => unreachable!(),
                        }
                        Some(out)
                    })
                    .flatten();
                    let Some(new) = new else { continue };
                    if let (Component::Curves, Some(cv)) = (c, &mut g.curves) {
                        if cv.attributes.contains("handle_left") || cv.attributes.contains("handle_right") {
                            let delta: Vec<Vec3> = new.iter().zip(&cv.positions).map(|(a, b)| *a - *b).collect();
                            shift_curve_handles_slice(cv, &delta);
                        }
                    }
                    write_attr(&mut g, c, "position", d, AttrData::Float3(new));
                }
            }
            o.geo("Geometry", g);
        }
        "GeometryNodeSetID" => {
            let mut g = ins.geo("Geometry");
            let sel = ins.field("Selection");
            let id = ins.field("ID");
            if const_val(&sel).is_none_or(|v| v.b()) {
                let id_const = const_val(&id).map(|v| v.i());
                let id_input = field::id();
                for c in Component::ALL {
                    if !g.has(c) {
                        continue;
                    }
                    let d = if c == Component::Instances { Domain::Instance } else { Domain::Point };
                    let data = with_component_for(&g, c, d, &[&sel, &id, &id_input], |ctx| {
                        let mut cache = Cache::default();
                        let n = ctx.size(d);
                        match Sel::eval(&sel, ctx, d, &mut cache) {
                            Sel::AllFalse => None,
                            Sel::AllTrue => Some(match id_const {
                                Some(iv) => AttrData::Int(vec![iv; n]),
                                None => AttrData::Int(eval(&id, ctx, d, &mut cache).iter().map(Val::i).collect()),
                            }),
                            Sel::Mask(s) => {
                                let old = eval(&id_input, ctx, d, &mut cache);
                                let new = id_const.is_none().then(|| eval(&id, ctx, d, &mut cache));
                                let out: Vec<i32> = (0..n)
                                    .map(|i| if s[i] { id_const.unwrap_or_else(|| new.as_ref().unwrap()[i].i()) } else { old[i].i() })
                                    .collect();
                                Some(AttrData::Int(out))
                            }
                        }
                    })
                    .flatten();
                    if let Some(d_out) = data {
                        write_attr(&mut g, c, "id", d, d_out);
                    }
                }
            }
            o.geo("Geometry", g);
        }
        "GeometryNodeSampleIndex" => {
            let g = ins.geo("Geometry");
            let d = domain_prop(node, "domain");
            let value = ins.field("Value");
            let def = value.default_val();
            let clamp = node.bool_prop("clamp");
            let src: Vec<Val> = source_component(&g, d).and_then(|c| with_component_for(&g, c, d, &[&value], |ctx| ev(&value, ctx, d, &mut Cache::default()))).unwrap_or_default();
            let index = ins.field("Index");
            if index.is_const() {
                let i = index.default_val().i();
                o.val("Value", pick(&src, i, clamp, def));
            } else {
                let src = Arc::new(src);
                o.field("Value", special("Sample Index", def, move |ctx, dd, cache| eval(&index, ctx, dd, cache).iter().map(|i| pick(&src, i.i(), clamp, def)).collect()));
            }
        }
        "GeometryNodeSampleNearest" => {
            let g = ins.geo("Geometry");
            let d = domain_prop(node, "domain");
            let pos = ins.field("Sample Position");
            let finder = Arc::new(Nearest::new(&g, d));
            o.field("Index", special("Sample Nearest", Val::Int(0), move |ctx, dd, cache| eval(&pos, ctx, dd, cache).iter().map(|p| Val::Int(finder.find(p.v()).map_or(0, |i| i as i32))).collect()));
        }
        "GeometryNodeSampleNearestSurface" => {
            let g = ins.geo("Mesh");
            let value = ins.field("Value");
            let def = value.default_val();
            let pos = ins.field("Sample Position");
            let surf = g.mesh.as_ref().filter(|m| !m.faces.is_empty()).map(|m| Arc::new(OwnedSurface::new(m)));
            let vals = Arc::new(with_component(&g, Component::Mesh, |ctx| ev(&value, ctx, Domain::Corner, &mut Cache::default())).unwrap_or_default());
            let has_faces = surf.is_some();
            let p2 = pos.clone();
            o.field(
                "Value",
                special("Sample Nearest Surface", def, move |ctx, dd, cache| {
                    let pts = eval(&pos, ctx, dd, cache);
                    let Some(s) = &surf else {
                        return vec![def; pts.len()];
                    };
                    let mut out = Vec::with_capacity(pts.len());
                    for p in pts.iter() {
                        out.push(s.nearest(p.v()).map_or(def, |h| s.interpolate_corner(&vals, &h, def)));
                    }
                    out
                }),
            );
            o.field("Is Valid", special("Sample Nearest Surface Valid", Val::Bool(false), move |ctx, dd, cache| vec![Val::Bool(has_faces); eval(&p2, ctx, dd, cache).len()]));
        }
        "GeometryNodeRaycast" => raycast(ins, &mut o),
        "GeometryNodeProximity" => {
            let g = ins.geo("Target");
            let target = node.enum_prop("target_element").to_string();
            let pos = ins.field("Source Position");
            let prox = Arc::new(Proximity::new(&g, &target));
            let (p1, p2, p3) = (prox.clone(), prox.clone(), prox);
            let (f1, f2, f3) = (pos.clone(), pos.clone(), pos);
            o.field(
                "Position",
                special("Proximity", Val::Vector(Vec3::ZERO), move |ctx, d, c| {
                    let pts = eval(&f1, ctx, d, c);
                    if !p1.has_target() {
                        return vec![Val::Vector(Vec3::ZERO); pts.len()];
                    }
                    let mut out = Vec::with_capacity(pts.len());
                    for p in pts.iter() {
                        out.push(Val::Vector(p1.query(p.v()).map_or(Vec3::ZERO, |x| x.0)));
                    }
                    out
                }),
            );
            o.field(
                "Distance",
                special("Proximity Distance", Val::Float(0.0), move |ctx, d, c| {
                    let pts = eval(&f2, ctx, d, c);
                    if !p2.has_target() {
                        return vec![Val::Float(0.0); pts.len()];
                    }
                    let mut out = Vec::with_capacity(pts.len());
                    for p in pts.iter() {
                        out.push(Val::Float(p2.query(p.v()).map_or(0.0, |x| x.1)));
                    }
                    out
                }),
            );
            o.field(
                "Is Valid",
                special("Proximity Valid", Val::Bool(false), move |ctx, d, c| {
                    let pts = eval(&f3, ctx, d, c);
                    if !p3.has_target() {
                        return vec![Val::Bool(false); pts.len()];
                    }
                    if p3.is_edges() {
                        return vec![Val::Bool(true); pts.len()];
                    }
                    if !p3.has_finite_target {
                        return vec![Val::Bool(false); pts.len()];
                    }
                    let mut out = Vec::with_capacity(pts.len());
                    for p in pts.iter() {
                        let q = p.v();
                        out.push(Val::Bool(q.x.is_finite() && q.y.is_finite() && q.z.is_finite()));
                    }
                    out
                }),
            );
        }

        // Instances -------------------------------------------------------
        "GeometryNodeInstanceOnPoints" => instance_on_points(ins, &mut o),
        "GeometryNodeRealizeInstances" => {
            let g = ins.geo("Geometry");
            let sel = ins.field("Selection");
            let resolve = |r: &InstanceRef| cx.opts.resolve(r);
            let out = match &g.instances {
                Some(inst) if !sel.is_const() || !sel.default_val().b() => {
                    if const_val(&sel).is_some_and(|v| !v.b()) {
                        g
                    } else {
                        let s = bools(&eval(&sel, &Ctx::Instances(inst), Domain::Instance, &mut Cache::default()));
                        let keep: Vec<usize> = (0..inst.len()).filter(|&i| !s[i]).collect();
                        let take: Vec<usize> = (0..inst.len()).filter(|&i| s[i]).collect();
                        let mut part = Geometry { instances: Some(inst.gather(&take)), ..g.clone() };
                        part = realize(&part, &resolve);
                        if !keep.is_empty() {
                            part.instances = Some(inst.gather(&keep));
                        }
                        part
                    }
                }
                _ => realize(&g, &resolve),
            };
            o.geo("Geometry", out);
        }
        "GeometryNodeTranslateInstances" | "GeometryNodeRotateInstances" | "GeometryNodeScaleInstances" => {
            let mut g = ins.geo("Instances");
            let sel_f = ins.field("Selection");
            if const_val(&sel_f).is_none_or(|v| v.b()) {
                let local_f = ins.field("Local Space");
                let sel_const = const_val(&sel_f).map(|v| v.b());
                let local_const = const_val(&local_f).map(|v| v.b());
                match node.idname.as_str() {
                    "GeometryNodeTranslateInstances" => {
                        let t_f = ins.field("Translation");
                        if let (Some(true), Some(loc), Some(tv)) = (sel_const, local_const, const_val(&t_f).map(|v| v.v())) {
                            if let Some(inst) = &mut g.instances {
                                apply_translate_const(&mut inst.transforms, tv, loc);
                            }
                        } else if let Some(inst) = &g.instances {
                            let ctx = Ctx::Instances(inst);
                            let mut cache = Cache::default();
                            let s = Sel::eval(&sel_f, &ctx, Domain::Instance, &mut cache);
                            if !matches!(s, Sel::AllFalse) {
                                let loc_v = local_const.is_none().then(|| eval(&local_f, &ctx, Domain::Instance, &mut cache));
                                let t_const = const_val(&t_f).map(|v| v.v());
                                let t_v = t_const.is_none().then(|| eval(&t_f, &ctx, Domain::Instance, &mut cache));
                                let mut new = inst.transforms.clone();
                                for i in 0..new.len() {
                                    if matches!(&s, Sel::Mask(m) if !m[i]) {
                                        continue;
                                    }
                                    let tv = t_const.unwrap_or_else(|| t_v.as_ref().unwrap()[i].v());
                                    let loc = local_const.unwrap_or_else(|| loc_v.as_ref().unwrap()[i].b());
                                    apply_translate_one(&mut new[i], tv, loc);
                                }
                                if let Some(inst) = &mut g.instances {
                                    inst.transforms = new;
                                }
                            }
                        }
                    }
                    "GeometryNodeRotateInstances" => {
                        let r_f = ins.field("Rotation");
                        let p_f = ins.field("Pivot Point");
                        if let (Some(true), Some(loc), Some(rv), Some(pv)) = (sel_const, local_const, const_val(&r_f).map(|v| v.q()), const_val(&p_f).map(|v| v.v())) {
                            if let Some(inst) = &mut g.instances {
                                let about = about_pivot_rot(rv, pv);
                                apply_rotate_const(&mut inst.transforms, &about, loc);
                            }
                        } else if let Some(inst) = &g.instances {
                            let ctx = Ctx::Instances(inst);
                            let mut cache = Cache::default();
                            let s = Sel::eval(&sel_f, &ctx, Domain::Instance, &mut cache);
                            if !matches!(s, Sel::AllFalse) {
                                let loc_v = local_const.is_none().then(|| eval(&local_f, &ctx, Domain::Instance, &mut cache));
                                let r_const = const_val(&r_f).map(|v| v.q());
                                let p_const = const_val(&p_f).map(|v| v.v());
                                let r_v = r_const.is_none().then(|| eval(&r_f, &ctx, Domain::Instance, &mut cache));
                                let p_v = p_const.is_none().then(|| eval(&p_f, &ctx, Domain::Instance, &mut cache));
                                let fixed_about = r_const.zip(p_const).map(|(r, p)| about_pivot_rot(r, p));
                                let mut new = inst.transforms.clone();
                                for i in 0..new.len() {
                                    if matches!(&s, Sel::Mask(m) if !m[i]) {
                                        continue;
                                    }
                                    let about = fixed_about.unwrap_or_else(|| {
                                        let r = r_const.unwrap_or_else(|| r_v.as_ref().unwrap()[i].q());
                                        let p = p_const.unwrap_or_else(|| p_v.as_ref().unwrap()[i].v());
                                        about_pivot_rot(r, p)
                                    });
                                    let loc = local_const.unwrap_or_else(|| loc_v.as_ref().unwrap()[i].b());
                                    apply_rotate_one(&mut new[i], &about, loc);
                                }
                                if let Some(inst) = &mut g.instances {
                                    inst.transforms = new;
                                }
                            }
                        }
                    }
                    _ => {
                        let sc_f = ins.field("Scale");
                        let ce_f = ins.field("Center");
                        if let (Some(true), Some(loc), Some(scv), Some(cev)) = (sel_const, local_const, const_val(&sc_f).map(|v| v.v()), const_val(&ce_f).map(|v| v.v())) {
                            if let Some(inst) = &mut g.instances {
                                let about = about_pivot_scale(scv, cev);
                                apply_scale_const(&mut inst.transforms, &about, scv, cev == Vec3::ZERO, loc);
                            }
                        } else if let Some(inst) = &g.instances {
                            let ctx = Ctx::Instances(inst);
                            let mut cache = Cache::default();
                            let s = Sel::eval(&sel_f, &ctx, Domain::Instance, &mut cache);
                            if !matches!(s, Sel::AllFalse) {
                                let loc_v = local_const.is_none().then(|| eval(&local_f, &ctx, Domain::Instance, &mut cache));
                                let sc_const = const_val(&sc_f).map(|v| v.v());
                                let ce_const = const_val(&ce_f).map(|v| v.v());
                                let sc_v = sc_const.is_none().then(|| eval(&sc_f, &ctx, Domain::Instance, &mut cache));
                                let ce_v = ce_const.is_none().then(|| eval(&ce_f, &ctx, Domain::Instance, &mut cache));
                                let fixed_about = sc_const.zip(ce_const).map(|(sc, ce)| about_pivot_scale(sc, ce));
                                let mut new = inst.transforms.clone();
                                for i in 0..new.len() {
                                    if matches!(&s, Sel::Mask(m) if !m[i]) {
                                        continue;
                                    }
                                    let about = fixed_about.unwrap_or_else(|| {
                                        let sc = sc_const.unwrap_or_else(|| sc_v.as_ref().unwrap()[i].v());
                                        let ce = ce_const.unwrap_or_else(|| ce_v.as_ref().unwrap()[i].v());
                                        about_pivot_scale(sc, ce)
                                    });
                                    let loc = local_const.unwrap_or_else(|| loc_v.as_ref().unwrap()[i].b());
                                    new[i] = if loc { new[i] * about } else { about * new[i] };
                                }
                                if let Some(inst) = &mut g.instances {
                                    inst.transforms = new;
                                }
                            }
                        }
                    }
                }
            }
            o.geo("Instances", g);
        }
        "GeometryNodeInstancesToPoints" => {
            let g = ins.geo("Instances");
            let mut pc = PointCloud::default();
            if let Some(inst) = &g.instances {
                let ctx = Ctx::Instances(inst);
                let mut cache = Cache::default();
                let sel_f = ins.field("Selection");
                let pos_f = ins.field("Position");
                let rad_f = ins.field("Radius");
                match Sel::eval(&sel_f, &ctx, Domain::Instance, &mut cache) {
                    Sel::AllFalse => {}
                    Sel::AllTrue => {
                        let n = inst.len();
                        pc.positions = if is_position_input(&pos_f) {
                            inst.transforms.iter().map(Mat4::translation_part).collect()
                        } else if let Some(cv) = const_val(&pos_f) {
                            vec![cv.v(); n]
                        } else {
                            vecs(&eval(&pos_f, &ctx, Domain::Instance, &mut cache))
                        };
                        for a in &inst.attributes.list {
                            if a.data.len() == n {
                                pc.attributes.set(&a.name, Domain::Point, a.data.clone());
                            }
                        }
                        let r = match const_val(&rad_f) {
                            Some(cv) => vec![cv.f(); n],
                            None => floats(&eval(&rad_f, &ctx, Domain::Instance, &mut cache)),
                        };
                        pc.attributes.set("radius", Domain::Point, AttrData::Float(r));
                    }
                    Sel::Mask(s) => {
                        let p = eval(&pos_f, &ctx, Domain::Instance, &mut cache);
                        let r = eval(&rad_f, &ctx, Domain::Instance, &mut cache);
                        let keep: Vec<usize> = (0..inst.len()).filter(|&i| s[i]).collect();
                        pc.positions = keep.iter().map(|&i| p[i].v()).collect();
                        for a in &inst.attributes.list {
                            if a.data.len() == inst.len() {
                                pc.attributes.set(&a.name, Domain::Point, a.data.gather(&keep));
                            }
                        }
                        pc.attributes.set("radius", Domain::Point, AttrData::Float(keep.iter().map(|&i| r[i].f()).collect()));
                    }
                }
            }
            o.geo("Points", Geometry::from_points(pc));
        }
        "GeometryNodeInputInstanceRotation" => {
            o.field("Rotation", instance_input("Instance Rotation", Val::Rotation(Quat::IDENTITY), |m| Val::Rotation(m.to_trs().1)));
        }
        "GeometryNodeInputInstanceScale" => {
            o.field("Scale", instance_input("Instance Scale", Val::Vector(Vec3::ONE), |m| Val::Vector(m.to_trs().2)));
        }
        "GeometryNodeInstanceTransform" => {
            o.field("Transform", instance_input("Instance Transform", Val::Matrix(Mat4::IDENTITY), Val::Matrix));
        }

        // Point -----------------------------------------------------------
        "GeometryNodePoints" => {
            let count = ins.i("Count").max(0) as usize;
            let pos_f = ins.field("Position");
            let rad_f = ins.field("Radius");
            let mut pc = PointCloud::default();
            if let (Some(pv), Some(rv)) = (const_val(&pos_f), const_val(&rad_f)) {
                pc.positions = vec![pv.v(); count];
                pc.attributes.set("radius", Domain::Point, AttrData::Float(vec![rv.f(); count]));
            } else {
                pc.positions = vec![Vec3::ZERO; count];
                let ctx = Ctx::Points(&pc);
                let mut cache = Cache::default();
                let p = match const_val(&pos_f) {
                    Some(pv) => vec![pv.v(); count],
                    None => vecs(&eval(&pos_f, &ctx, Domain::Point, &mut cache)),
                };
                let r = match const_val(&rad_f) {
                    Some(rv) => vec![rv.f(); count],
                    None => floats(&eval(&rad_f, &ctx, Domain::Point, &mut cache)),
                };
                pc.positions = p;
                pc.attributes.set("radius", Domain::Point, AttrData::Float(r));
            }
            o.geo("Geometry", Geometry::from_points(pc));
        }
        "GeometryNodeSetPointRadius" => {
            let mut g = ins.geo("Points");
            let sel_f = ins.field("Selection");
            let rad_f = ins.field("Radius");
            if let Some(p) = &g.points {
                let ctx = Ctx::Points(p);
                let mut cache = Cache::default();
                let n = p.positions.len();
                let out = match Sel::eval(&sel_f, &ctx, Domain::Point, &mut cache) {
                    Sel::AllFalse => None,
                    Sel::AllTrue => Some(match const_val(&rad_f) {
                        Some(rv) => vec![rv.f(); n],
                        None => floats(&eval(&rad_f, &ctx, Domain::Point, &mut cache)),
                    }),
                    Sel::Mask(s) => {
                        let old = p.radius();
                        let r_const = const_val(&rad_f).map(|v| v.f());
                        let r_v = r_const.is_none().then(|| eval(&rad_f, &ctx, Domain::Point, &mut cache));
                        Some((0..n).map(|i| if s[i] { r_const.unwrap_or_else(|| r_v.as_ref().unwrap()[i].f()) } else { old[i] }).collect())
                    }
                };
                if let Some(r) = out {
                    if let Some(pc) = &mut g.points {
                        pc.attributes.set("radius", Domain::Point, AttrData::Float(r));
                    }
                }
            }
            o.geo("Points", g);
        }
        "GeometryNodePointsToVertices" => {
            let g = ins.geo("Points");
            let mut out = Geometry::default();
            if let Some(p) = &g.points {
                let sel_f = ins.field("Selection");
                let ctx = Ctx::Points(p);
                match Sel::eval(&sel_f, &ctx, Domain::Point, &mut Cache::default()) {
                    Sel::AllFalse => {
                        out.mesh = Some(Mesh::default());
                    }
                    Sel::AllTrue => {
                        let mut m = Mesh { positions: p.positions.clone(), ..Default::default() };
                        for a in &p.attributes.list {
                            if a.name != "radius" && a.data.len() == p.positions.len() {
                                m.attributes.set(&a.name, Domain::Point, a.data.clone());
                            }
                        }
                        out.mesh = Some(m);
                    }
                    Sel::Mask(s) => {
                        let keep: Vec<usize> = (0..p.positions.len()).filter(|&i| s[i]).collect();
                        let mut m = Mesh { positions: keep.iter().map(|&i| p.positions[i]).collect(), ..Default::default() };
                        for a in &p.attributes.list {
                            if a.name != "radius" && a.data.len() == p.positions.len() {
                                m.attributes.set(&a.name, Domain::Point, a.data.gather(&keep));
                            }
                        }
                        out.mesh = Some(m);
                    }
                }
            }
            o.geo("Mesh", out);
        }

        // Material --------------------------------------------------------
        "GeometryNodeSetMaterialIndex" => {
            let mut g = ins.geo("Geometry");
            let sel_f = ins.field("Selection");
            let val_f = ins.field("Material Index");
            if const_val(&sel_f).is_none_or(|v| v.b()) && g.mesh.is_some() {
                let val_const = const_val(&val_f).map(|v| v.i().clamp(0, u16::MAX as i32) as u16);
                if const_val(&sel_f).is_some_and(|v| v.b()) {
                    if let Some(slot) = val_const {
                        if let Some(m) = &mut g.mesh {
                            for f in &mut m.faces {
                                f.material = slot;
                            }
                        }
                    } else if let Some(slots) = with_component_for(&g, Component::Mesh, Domain::Face, &[&val_f], |ctx| {
                        eval(&val_f, ctx, Domain::Face, &mut Cache::default()).iter().map(|v| v.i().clamp(0, u16::MAX as i32) as u16).collect::<Vec<u16>>()
                    }) {
                        if let Some(m) = &mut g.mesh {
                            for (f, s) in m.faces.iter_mut().zip(slots) {
                                f.material = s;
                            }
                        }
                    }
                } else if let Some(res) = with_component_for(&g, Component::Mesh, Domain::Face, &[&sel_f, &val_f], |ctx| {
                    let mut cache = Cache::default();
                    let s = Sel::eval(&sel_f, ctx, Domain::Face, &mut cache);
                    if matches!(s, Sel::AllFalse) {
                        return None;
                    }
                    let v_eval = val_const.is_none().then(|| eval(&val_f, ctx, Domain::Face, &mut cache));
                    Some((s, v_eval))
                })
                .flatten()
                {
                    if let Some(m) = &mut g.mesh {
                        match res.0 {
                            Sel::AllTrue => {
                                for (i, f) in m.faces.iter_mut().enumerate() {
                                    f.material = val_const.unwrap_or_else(|| res.1.as_ref().unwrap()[i].i().clamp(0, u16::MAX as i32) as u16);
                                }
                            }
                            Sel::Mask(mask) => {
                                for (i, f) in m.faces.iter_mut().enumerate() {
                                    if mask[i] {
                                        f.material = val_const.unwrap_or_else(|| res.1.as_ref().unwrap()[i].i().clamp(0, u16::MAX as i32) as u16);
                                    }
                                }
                            }
                            Sel::AllFalse => {}
                        }
                    }
                }
            }
            o.geo("Geometry", g);
        }
        "GeometryNodeSetMaterial" => {
            let mut g = ins.geo("Geometry");
            let mats = owner_materials(cx);
            let slot = ins.id("Material").and_then(|id| mats.iter().position(|&x| x == id)).unwrap_or(0) as u16;
            let sel_f = ins.field("Selection");
            if g.mesh.is_some() {
                match const_val(&sel_f).map(|v| v.b()) {
                    Some(false) => {}
                    Some(true) => {
                        if let Some(m) = &mut g.mesh {
                            for face in &mut m.faces {
                                face.material = slot;
                            }
                        }
                    }
                    None => {
                        if let Some(s) = with_component_for(&g, Component::Mesh, Domain::Face, &[&sel_f], |ctx| {
                            bools(&eval(&sel_f, ctx, Domain::Face, &mut Cache::default()))
                        }) {
                            if let Some(m) = &mut g.mesh {
                                for (f, face) in m.faces.iter_mut().enumerate() {
                                    if s[f] {
                                        face.material = slot;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            o.geo("Geometry", g);
        }
        "GeometryNodeReplaceMaterial" => {
            let mut g = ins.geo("Geometry");
            let mats = owner_materials(cx);
            let (old, new) = (ins.id("Old"), ins.id("New"));
            let slot_of = |id: Option<usize>| id.and_then(|id| mats.iter().position(|&x| x == id));
            if let (Some(m), Some(os)) = (&mut g.mesh, slot_of(old)) {
                let ns = slot_of(new).unwrap_or(0) as u16;
                for f in &mut m.faces {
                    if f.material as usize == os {
                        f.material = ns;
                    }
                }
            }
            o.geo("Geometry", g);
        }
        "GeometryNodeMaterialSelection" => {
            let mats = owner_materials(cx);
            let want = ins.id("Material");
            o.field(
                "Selection",
                field::input("Material Selection", Val::Bool(false), move |ctx, _| match ctx {
                    Ctx::Mesh(m, _) => Some((Domain::Face, m.faces.iter().map(|f| Val::Bool(want.is_some() && mats.get(f.material as usize).copied() == want)).collect())),
                    _ => None,
                }),
            );
        }

        // Field utilities -------------------------------------------------
        "GeometryNodeAccumulateField" => {
            let d = domain_prop(node, "domain");
            let value = ins.field("Value");
            let group = ins.field("Group ID");
            let def = value.default_val();
            for (k, out) in ["Leading", "Trailing", "Total"].iter().enumerate() {
                let (v, g) = (value.clone(), group.clone());
                o.field(
                    out,
                    special("Accumulate", def, move |ctx, dd, cache| {
                        let vals = eval(&v, ctx, d, cache);
                        let res = if g.is_const() {
                            accumulate_single_group(&vals, k)
                        } else {
                            let groups = eval(&g, ctx, d, cache);
                            accumulate(&vals, &groups, k)
                        };
                        ctx.adapt(&res, d, dd)
                    }),
                );
            }
        }
        "GeometryNodeFieldAtIndex" => {
            let d = domain_prop(node, "domain");
            let value = ins.field("Value");
            let index = ins.field("Index");
            let def = value.default_val();
            o.field(
                "Value",
                special("Evaluate at Index", def, move |ctx, dd, cache| {
                    let vals = eval(&value, ctx, d, cache);
                    eval(&index, ctx, dd, cache).iter().map(|i| pick(&vals, i.i(), false, def)).collect()
                }),
            );
        }
        "GeometryNodeFieldOnDomain" => {
            let d = domain_prop(node, "domain");
            let value = ins.field("Value");
            if value.is_const() {
                o.set("Value", SocketValue::Field(value));
            } else {
                let def = value.default_val();
                o.field(
                    "Value",
                    special("Evaluate on Domain", def, move |ctx, dd, cache| {
                        let vals = eval(&value, ctx, d, cache);
                        ctx.adapt(&vals, d, dd)
                    }),
                );
            }
        }
        _ => return None,
    }
    Some(o.done())
}

fn shift_curve_handles_const(cv: &mut super::Curves, dv: Vec3) {
    let n = cv.positions.len();
    for name in ["handle_left", "handle_right"] {
        if let Some(a) = cv.attributes.get_mut(name) {
            if a.data.len() == n {
                if let AttrData::Float3(v) = &mut a.data {
                    for p in v.iter_mut() {
                        *p += dv;
                    }
                } else {
                    for i in 0..n {
                        let v = a.data.get(i).v();
                        a.data.set(i, Val::Vector(v + dv));
                    }
                }
            }
        }
    }
}

fn shift_curve_handles_slice(cv: &mut super::Curves, delta: &[Vec3]) {
    for name in ["handle_left", "handle_right"] {
        if let Some(a) = cv.attributes.get_mut(name) {
            if a.data.len() == delta.len() {
                if let AttrData::Float3(v) = &mut a.data {
                    for (p, &dv) in v.iter_mut().zip(delta) {
                        *p += dv;
                    }
                } else {
                    for (i, &dv) in delta.iter().enumerate() {
                        let v = a.data.get(i).v();
                        a.data.set(i, Val::Vector(v + dv));
                    }
                }
            }
        }
    }
}

#[inline]
fn apply_translate_one(m: &mut Mat4, tv: Vec3, local: bool) {
    if is_affine(m) {
        if local {
            let d = m.transform_vector(tv);
            m.cols[3][0] += d.x;
            m.cols[3][1] += d.y;
            m.cols[3][2] += d.z;
        } else {
            m.cols[3][0] += tv.x;
            m.cols[3][1] += tv.y;
            m.cols[3][2] += tv.z;
        }
    } else {
        let tm = Mat4::translation(tv);
        *m = if local { *m * tm } else { tm * *m };
    }
}

fn apply_translate_const(transforms: &mut [Mat4], tv: Vec3, local: bool) {
    for m in transforms {
        apply_translate_one(m, tv, local);
    }
}

#[inline]
fn about_pivot_rot(r: Quat, piv: Vec3) -> Mat4 {
    let mut rot = Mat4::from_trs(Vec3::ZERO, r, Vec3::ONE);
    if piv != Vec3::ZERO {
        let d = piv - rot.transform_vector(piv);
        rot.cols[3][0] = d.x;
        rot.cols[3][1] = d.y;
        rot.cols[3][2] = d.z;
    }
    rot
}

#[inline]
fn apply_rotate_one(m: &mut Mat4, about: &Mat4, local: bool) {
    if local {
        *m = *m * *about;
    } else if is_affine(m) {
        let t = m.translation_part();
        let mut centered = *m;
        centered.cols[3][0] -= t.x;
        centered.cols[3][1] -= t.y;
        centered.cols[3][2] -= t.z;
        let mut res = *about * centered;
        res.cols[3][0] += t.x;
        res.cols[3][1] += t.y;
        res.cols[3][2] += t.z;
        *m = res;
    } else {
        let t = m.translation_part();
        *m = Mat4::translation(t) * *about * Mat4::translation(-t) * *m;
    }
}

fn apply_rotate_const(transforms: &mut [Mat4], about: &Mat4, local: bool) {
    for m in transforms {
        apply_rotate_one(m, about, local);
    }
}

#[inline]
fn about_pivot_scale(sc: Vec3, c: Vec3) -> Mat4 {
    let mut sm = Mat4::from_trs(Vec3::ZERO, Quat::IDENTITY, sc);
    if c != Vec3::ZERO {
        sm.cols[3][0] = c.x - sc.x * c.x;
        sm.cols[3][1] = c.y - sc.y * c.y;
        sm.cols[3][2] = c.z - sc.z * c.z;
    }
    sm
}

fn apply_scale_const(transforms: &mut [Mat4], about: &Mat4, sc: Vec3, zero_center: bool, local: bool) {
    if local && zero_center {
        for m in transforms {
            for r in 0..4 {
                m.cols[0][r] *= sc.x;
                m.cols[1][r] *= sc.y;
                m.cols[2][r] *= sc.z;
            }
        }
    } else if local {
        for m in transforms {
            *m = *m * *about;
        }
    } else {
        for m in transforms {
            *m = *about * *m;
        }
    }
}

fn wildcard(pattern: &str, s: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == s,
        Some((a, b)) => s.len() >= a.len() + b.len() && s.starts_with(a) && s.ends_with(b),
    }
}

fn pick(vals: &[Val], i: i32, clamp: bool, def: Val) -> Val {
    if vals.is_empty() {
        return def;
    }
    let i = if clamp { i.clamp(0, vals.len() as i32 - 1) } else { i };
    if i < 0 {
        return def;
    }
    vals.get(i as usize).copied().unwrap_or(def)
}

/// Fast single-group running sum: 0 leading (inclusive), 1 trailing
/// (exclusive), 2 total. Zero `HashMap` overhead.
fn accumulate_single_group(vals: &[Val], which: usize) -> Vec<Val> {
    let Some(&first) = vals.first() else { return Vec::new() };
    let n = vals.len();
    match first {
        Val::Float(_) => {
            let mut acc = 0.0f32;
            if which == 2 {
                for v in vals {
                    acc += v.f();
                }
                return vec![Val::Float(acc); n];
            }
            let mut out = Vec::with_capacity(n);
            for v in vals {
                let before = acc;
                acc += v.f();
                out.push(Val::Float(if which == 1 { before } else { acc }));
            }
            out
        }
        Val::Int(_) => {
            let mut acc = 0i32;
            if which == 2 {
                for v in vals {
                    acc = acc.wrapping_add(v.i());
                }
                return vec![Val::Int(acc); n];
            }
            let mut out = Vec::with_capacity(n);
            for v in vals {
                let before = acc;
                acc = acc.wrapping_add(v.i());
                out.push(Val::Int(if which == 1 { before } else { acc }));
            }
            out
        }
        Val::Vector(_) => {
            let mut acc = Vec3::ZERO;
            if which == 2 {
                for v in vals {
                    acc += v.v();
                }
                return vec![Val::Vector(acc); n];
            }
            let mut out = Vec::with_capacity(n);
            for v in vals {
                let before = acc;
                acc += v.v();
                out.push(Val::Vector(if which == 1 { before } else { acc }));
            }
            out
        }
        Val::Matrix(_) => {
            let mut acc = Mat4::IDENTITY;
            if which == 2 {
                for v in vals {
                    acc = acc * v.m();
                }
                return vec![Val::Matrix(acc); n];
            }
            let mut out = Vec::with_capacity(n);
            for v in vals {
                let before = acc;
                acc = acc * v.m();
                out.push(Val::Matrix(if which == 1 { before } else { acc }));
            }
            out
        }
        Val::Rotation(_) => {
            let mut acc = Quat::IDENTITY;
            if which == 2 {
                for v in vals {
                    acc = v.q() * acc;
                }
                return vec![Val::Rotation(acc); n];
            }
            let mut out = Vec::with_capacity(n);
            for v in vals {
                let before = acc;
                acc = v.q() * acc;
                out.push(Val::Rotation(if which == 1 { before } else { acc }));
            }
            out
        }
        _ => {
            let mut acc = 0.0f32;
            if which == 2 {
                for v in vals {
                    acc += v.f();
                }
                return vec![Val::Float(acc); n];
            }
            let mut out = Vec::with_capacity(n);
            for v in vals {
                let before = acc;
                acc += v.f();
                out.push(Val::Float(if which == 1 { before } else { acc }));
            }
            out
        }
    }
}

/// Running sums per group: 0 leading (inclusive), 1 trailing (exclusive),
/// 2 total.
fn accumulate(vals: &[Val], groups: &[Val], which: usize) -> Vec<Val> {
    use std::collections::HashMap;
    let Some(&first) = vals.first() else { return Vec::new() };
    let n = vals.len();
    // Check if all elements actually share one group.
    let g0 = groups.first().map_or(0, Val::i);
    if groups.iter().all(|x| x.i() == g0) {
        return accumulate_single_group(vals, which);
    }
    let add = |a: Val, b: Val| match (a, b) {
        (Val::Int(x), Val::Int(y)) => Val::Int(x.wrapping_add(y)),
        (Val::Vector(x), y) => Val::Vector(x + y.v()),
        (Val::Matrix(x), y) => Val::Matrix(x * y.m()),
        (Val::Rotation(x), y) => Val::Rotation(y.q() * x),
        (x, y) => Val::Float(x.f() + y.f()),
    };
    let zero = match first {
        Val::Int(_) => Val::Int(0),
        Val::Vector(_) => Val::Vector(Vec3::ZERO),
        Val::Matrix(_) => Val::Matrix(Mat4::IDENTITY),
        Val::Rotation(_) => Val::Rotation(Quat::IDENTITY),
        _ => Val::Float(0.0),
    };
    let mut run: HashMap<i32, Val> = HashMap::new();
    let mut out = Vec::with_capacity(n);
    for (i, &v) in vals.iter().enumerate() {
        let g = groups.get(i).map_or(0, Val::i);
        let acc = run.entry(g).or_insert(zero);
        let before = *acc;
        *acc = add(*acc, v);
        out.push(if which == 1 { before } else { *acc });
    }
    if which == 2 {
        for (i, o) in out.iter_mut().enumerate() {
            *o = run[&groups.get(i).map_or(0, Val::i)];
        }
    }
    out
}

fn instance_input(name: &str, def: Val, f: fn(Mat4) -> Val) -> Field {
    field::input(name, def, move |ctx, _| match ctx {
        Ctx::Instances(i) => Some((Domain::Instance, i.transforms.iter().map(|&m| f(m)).collect())),
        _ => None,
    })
}

fn object_info(cx: &NodeCx, ins: &Ins, o: &mut Outs) {
    let Some(s) = cx.opts.scene else { return };
    let Some(i) = ins.id("Object").filter(|&i| i < s.objects.len()) else {
        o.val("Transform", Val::Matrix(Mat4::IDENTITY)).val("Scale", Val::Vector(Vec3::ONE));
        return;
    };
    let relative = ins.node.enum_prop("transform_space") == "RELATIVE";
    let world = s.world_matrix(i);
    let self_world = cx.opts.self_object.map_or(Mat4::IDENTITY, |o| s.world_matrix(o));
    let m = if relative { self_world.inverse() * world } else { world };
    let (t, r, sc) = m.to_trs();
    o.val("Transform", Val::Matrix(m)).val("Location", Val::Vector(t)).val("Rotation", Val::Rotation(r)).val("Scale", Val::Vector(sc));
    if Some(i) == cx.opts.self_object {
        // An object cannot read its own evaluated geometry.
        o.geo("Geometry", Geometry::default());
        return;
    }
    let g = if ins.b("As Instance") {
        let mut inst = Instances::default();
        let h = inst.add_reference(InstanceRef::Object(i));
        inst.add(h, if relative { m } else { Mat4::IDENTITY });
        Geometry::from_instances(inst)
    } else {
        let mut g = super::eval::object_geometry(s, i, cx.opts.self_object, cx.opts.depth).unwrap_or_default();
        if relative {
            g.transform(&m);
        }
        g
    };
    o.geo("Geometry", g);
}

fn collection_info(cx: &NodeCx, ins: &Ins, o: &mut Outs) {
    let Some(s) = cx.opts.scene else { return };
    let Some(c) = ins.id("Collection") else { return };
    let relative = ins.node.enum_prop("transform_space") == "RELATIVE";
    let self_inv = cx.opts.self_object.map_or(Mat4::IDENTITY, |o| s.world_matrix(o).inverse());
    let mut inst = Instances::default();
    if ins.b("Separate Children") {
        let reset = ins.b("Reset Children");
        for (i, ob) in s.objects.iter().enumerate() {
            if ob.collection != c || ob.parent.is_some_and(|p| s.objects[p].collection == c) || Some(i) == cx.opts.self_object {
                continue;
            }
            let h = inst.add_reference(InstanceRef::Object(i));
            let w = if reset { Mat4::IDENTITY } else { s.world_matrix(i) };
            inst.add(h, if relative { self_inv * w } else { w });
        }
    } else {
        let h = inst.add_reference(InstanceRef::Collection(c));
        inst.add(h, if relative { self_inv } else { Mat4::IDENTITY });
    }
    o.geo("Instances", Geometry::from_instances(inst));
}

fn attribute_statistic(ins: &Ins, o: &mut Outs) {
    let g = ins.geo("Geometry");
    let d = domain_prop(ins.node, "domain");
    let vector = ins.node.enum_prop("data_type") == "FLOAT_VECTOR";
    let f = if vector { ins.field("Attribute_001") } else { ins.field("Attribute") };
    let sel = ins.field("Selection");
    let suffix = if vector { "_001" } else { "" };

    let mut c0: Vec<f32> = Vec::new();
    let mut c1: Vec<f32> = Vec::new();
    let mut c2: Vec<f32> = Vec::new();

    if const_val(&sel).is_none_or(|v| v.b()) {
        for c in components_with(&g, d) {
            with_component_for(&g, c, d, &[&sel, &f], |ctx| {
                let mut cache = Cache::default();
                let s = Sel::eval(&sel, ctx, d, &mut cache);
                if matches!(s, Sel::AllFalse) {
                    return;
                }
                let vals = eval(&f, ctx, d, &mut cache);
                let n = vals.len();
                if vector {
                    c0.reserve(n);
                    c1.reserve(n);
                    c2.reserve(n);
                    match s {
                        Sel::AllTrue => {
                            for v in vals.iter() {
                                let p = v.v();
                                c0.push(p.x);
                                c1.push(p.y);
                                c2.push(p.z);
                            }
                        }
                        Sel::Mask(mask) => {
                            for (i, &ok) in mask.iter().enumerate() {
                                if ok {
                                    let p = vals[i].v();
                                    c0.push(p.x);
                                    c1.push(p.y);
                                    c2.push(p.z);
                                }
                            }
                        }
                        Sel::AllFalse => {}
                    }
                } else {
                    c0.reserve(n);
                    match s {
                        Sel::AllTrue => {
                            for v in vals.iter() {
                                c0.push(v.f());
                            }
                        }
                        Sel::Mask(mask) => {
                            for (i, &ok) in mask.iter().enumerate() {
                                if ok {
                                    c0.push(vals[i].f());
                                }
                            }
                        }
                        Sel::AllFalse => {}
                    }
                }
            });
        }
    }

    let stats: [[f32; 3]; 8] = if c0.is_empty() {
        [[0.0; 3]; 8]
    } else if vector {
        let p0 = stats_of_mut(&mut c0);
        let p1 = stats_of_mut(&mut c1);
        let p2 = stats_of_mut(&mut c2);
        core::array::from_fn(|s| [p0[s], p1[s], p2[s]])
    } else {
        let p0 = stats_of_mut(&mut c0);
        core::array::from_fn(|s| [p0[s], 0.0, 0.0])
    };
    let names = ["Mean", "Median", "Sum", "Min", "Max", "Range", "Standard Deviation", "Variance"];
    for (k, n) in names.iter().enumerate() {
        let id = if suffix.is_empty() { (*n).to_string() } else { format!("{n}{suffix}") };
        let v = if vector { Val::Vector(Vec3::new(stats[k][0], stats[k][1], stats[k][2])) } else { Val::Float(stats[k][0]) };
        o.val(&id, v);
    }
}

/// O(N) statistics using quickselect (`select_nth_unstable_by`) for median.
fn stats_of_mut(v: &mut [f32]) -> [f32; 8] {
    let n = v.len() as f32;
    let mut sum = 0.0f32;
    let mut min = v[0];
    let mut max = v[0];
    for &x in v.iter() {
        sum += x;
        if x.total_cmp(&min).is_lt() {
            min = x;
        }
        if x.total_cmp(&max).is_gt() {
            max = x;
        }
    }
    let mean = sum / n;
    let var = v.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / n;
    let len = v.len();
    let mid = len / 2;
    let (left, &mut hi_med, _) = v.select_nth_unstable_by(mid, f32::total_cmp);
    let median = if len % 2 == 1 {
        hi_med
    } else {
        let mut lo_med = left[0];
        for &x in &left[1..] {
            if x.total_cmp(&lo_med).is_gt() {
                lo_med = x;
            }
        }
        (lo_med + hi_med) * 0.5
    };
    [mean, median, sum, min, max, max - min, var.sqrt(), var]
}

/// Neighbour averaging, `iters` times (Blender's Blur Attribute).
/// Uses flat CSR adjacency + ping-pong typed buffers (zero inner allocations).
fn blur(ctx: &Ctx, d: Domain, cache: &mut Cache, value: &Field, weight: &Field, iters: usize) -> Vec<Val> {
    let vals_rc = eval(value, ctx, d, cache);
    let n = vals_rc.len();
    if n == 0 || iters == 0 {
        return vals_rc.to_vec();
    }
    let w_const = const_val(weight).map(|v| v.f());
    let w_vec: Vec<f32> = if w_const.is_some() { Vec::new() } else { floats(&eval(weight, ctx, d, cache)) };

    // Build flat CSR adjacency: offsets[i]..offsets[i+1] indexes `adj`.
    let mut offsets: Vec<u32> = Vec::with_capacity(n + 1);
    let mut adj: Vec<u32> = Vec::new();
    offsets.push(0);
    match ctx {
        Ctx::Mesh(m, t) => match d {
            Domain::Point => {
                let total_deg: usize = (0..n).map(|v| t.vert_edges[v].len()).sum();
                adj.reserve(total_deg);
                for v in 0..n {
                    for &e in &t.vert_edges[v] {
                        let ed = t.edges[e as usize];
                        let nb = if ed[0] as usize == v { ed[1] } else { ed[0] };
                        adj.push(nb);
                    }
                    offsets.push(adj.len() as u32);
                }
            }
            Domain::Edge => {
                adj.reserve(n * 4);
                for e in 0..n {
                    let ed = t.edges[e];
                    for &v in &ed {
                        for &x in &t.vert_edges[v as usize] {
                            if x as usize != e {
                                adj.push(x);
                            }
                        }
                    }
                    offsets.push(adj.len() as u32);
                }
            }
            Domain::Face => {
                adj.reserve(m.faces.len() * 4);
                for f in 0..m.faces.len() {
                    for c in t.corners(f) {
                        for &x in &t.edge_faces[t.corner_edge[c] as usize] {
                            if x as usize != f {
                                adj.push(x);
                            }
                        }
                    }
                    offsets.push(adj.len() as u32);
                }
            }
            _ => return vals_rc.to_vec(),
        },
        Ctx::Curves(c) if d == Domain::Point => {
            adj.reserve(n * 2);
            let mut deg_lists: Vec<[u32; 2]> = vec![[u32::MAX; 2]; n];
            let mut deg_cnt: Vec<u8> = vec![0; n];
            for ci in 0..c.curves_num() {
                let r = c.points(ci);
                let cyc = c.cyclic(ci);
                for i in r.clone() {
                    if i > r.start {
                        let k = deg_cnt[i] as usize;
                        deg_lists[i][k] = (i - 1) as u32;
                        deg_cnt[i] += 1;
                    } else if cyc && r.len() > 2 {
                        let k = deg_cnt[i] as usize;
                        deg_lists[i][k] = (r.end - 1) as u32;
                        deg_cnt[i] += 1;
                    }
                    if i + 1 < r.end {
                        let k = deg_cnt[i] as usize;
                        deg_lists[i][k] = (i + 1) as u32;
                        deg_cnt[i] += 1;
                    } else if cyc && r.len() > 2 {
                        let k = deg_cnt[i] as usize;
                        deg_lists[i][k] = r.start as u32;
                        deg_cnt[i] += 1;
                    }
                }
            }
            for i in 0..n {
                for k in 0..deg_cnt[i] as usize {
                    adj.push(deg_lists[i][k]);
                }
                offsets.push(adj.len() as u32);
            }
        }
        _ => return vals_rc.to_vec(),
    }

    let get_w = |j: usize| -> f32 { w_const.unwrap_or_else(|| w_vec.get(j).copied().unwrap_or(1.0)) };

    match vals_rc[0] {
        Val::Float(_) => {
            let mut cur: Vec<f32> = vals_rc.iter().map(Val::f).collect();
            let mut nxt: Vec<f32> = vec![0.0; n];
            for _ in 0..iters {
                for i in 0..n {
                    let s = offsets[i] as usize;
                    let e = offsets[i + 1] as usize;
                    let mut sum = cur[i];
                    let mut wsum = 1.0f32;
                    for &j in &adj[s..e] {
                        let j = j as usize;
                        let wj = get_w(j);
                        sum += cur[j] * wj;
                        wsum += wj;
                    }
                    nxt[i] = if wsum > 0.0 { sum / wsum } else { cur[i] };
                }
                core::mem::swap(&mut cur, &mut nxt);
            }
            cur.into_iter().map(Val::Float).collect()
        }
        Val::Vector(_) => {
            let mut cur: Vec<Vec3> = vals_rc.iter().map(Val::v).collect();
            let mut nxt: Vec<Vec3> = vec![Vec3::ZERO; n];
            for _ in 0..iters {
                for i in 0..n {
                    let s = offsets[i] as usize;
                    let e = offsets[i + 1] as usize;
                    let mut sum = cur[i];
                    let mut wsum = 1.0f32;
                    for &j in &adj[s..e] {
                        let j = j as usize;
                        let wj = get_w(j);
                        sum += cur[j] * wj;
                        wsum += wj;
                    }
                    nxt[i] = if wsum > 0.0 { sum / wsum } else { cur[i] };
                }
                core::mem::swap(&mut cur, &mut nxt);
            }
            cur.into_iter().map(Val::Vector).collect()
        }
        Val::Color(_) => {
            let mut cur: Vec<[f32; 4]> = vals_rc.iter().map(Val::c).collect();
            let mut nxt: Vec<[f32; 4]> = vec![[0.0; 4]; n];
            for _ in 0..iters {
                for i in 0..n {
                    let s = offsets[i] as usize;
                    let e = offsets[i + 1] as usize;
                    let mut sum = cur[i];
                    let mut wsum = 1.0f32;
                    for &j in &adj[s..e] {
                        let j = j as usize;
                        let wj = get_w(j);
                        let cj = cur[j];
                        sum[0] += cj[0] * wj;
                        sum[1] += cj[1] * wj;
                        sum[2] += cj[2] * wj;
                        sum[3] += cj[3] * wj;
                        wsum += wj;
                    }
                    if wsum > 0.0 {
                        let inv = 1.0 / wsum;
                        nxt[i] = [sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv];
                    } else {
                        nxt[i] = cur[i];
                    }
                }
                core::mem::swap(&mut cur, &mut nxt);
            }
            cur.into_iter().map(Val::Color).collect()
        }
        Val::Int(_) => {
            let mut cur: Vec<i32> = vals_rc.iter().map(Val::i).collect();
            let mut nxt: Vec<i32> = vec![0; n];
            for _ in 0..iters {
                for i in 0..n {
                    let s = offsets[i] as usize;
                    let e = offsets[i + 1] as usize;
                    let mut sum = cur[i] as f32;
                    let mut wsum = 1.0f32;
                    for &j in &adj[s..e] {
                        let j = j as usize;
                        let wj = get_w(j);
                        sum += cur[j] as f32 * wj;
                        wsum += wj;
                    }
                    nxt[i] = if wsum > 0.0 { (sum / wsum).round() as i32 } else { cur[i] };
                }
                core::mem::swap(&mut cur, &mut nxt);
            }
            cur.into_iter().map(Val::Int).collect()
        }
        _ => {
            let ty = AttrType::of_val(&vals_rc[0]);
            let mut cur = vals_rc.to_vec();
            let mut nxt = cur.clone();
            for _ in 0..iters {
                for i in 0..n {
                    let s = offsets[i] as usize;
                    let e = offsets[i + 1] as usize;
                    let mut wsum = 1.0f32;
                    let mut best_w = 1.0f32;
                    let mut best_v = cur[i];
                    for &j in &adj[s..e] {
                        let j = j as usize;
                        let wj = get_w(j);
                        wsum += wj;
                        if wj > best_w {
                            best_w = wj;
                            best_v = cur[j];
                        }
                    }
                    nxt[i] = if wsum > 0.0 { ty.convert(best_v) } else { cur[i] };
                }
                core::mem::swap(&mut cur, &mut nxt);
            }
            cur
        }
    }
}

/// Apply pre-evaluated deletion mask to `g` (true = delete).
fn apply_delete_masks(g: &Geometry, d: Domain, mesh_del: Option<&[bool]>, curves_del: Option<&[bool]>, points_del: Option<&[bool]>, inst_del: Option<&[bool]>, mode: &str) -> Geometry {
    let mut out = g.clone();
    if let (Some(m), Some(s)) = (&g.mesh, mesh_del) {
        out.mesh = Some(meshops::delete(m, d, s, mode));
    }
    if let (Some(c), Some(s)) = (&g.curves, curves_del) {
        out.curves = Some(if d == Domain::Curve {
            let keep: Vec<usize> = (0..c.curves_num()).filter(|&i| !s[i]).collect();
            c.gather_curves(&keep)
        } else {
            let keep: Vec<Vec<usize>> = (0..c.curves_num()).map(|ci| c.points(ci).filter(|&i| !s[i]).collect()).collect();
            c.gather_points(&keep)
        });
    }
    if let (Some(p), Some(s)) = (&g.points, points_del) {
        let keep: Vec<usize> = (0..p.positions.len()).filter(|&i| !s[i]).collect();
        let mut np = PointCloud { positions: keep.iter().map(|&i| p.positions[i]).collect(), attributes: p.attributes.clone() };
        np.attributes.gather_domain(Domain::Point, &keep);
        out.points = Some(np);
    }
    if let (Some(i), Some(s)) = (&g.instances, inst_del) {
        let keep: Vec<usize> = (0..i.len()).filter(|&k| !s[k]).collect();
        out.instances = Some(i.gather(&keep));
    }
    out
}

/// Separate Geometry evaluates `sel` ONCE per component and reuses the mask
/// for both `Selection` and `Inverted`.
fn separate_geometry(g: &Geometry, d: Domain, sel: &Field, mode: &str) -> (Geometry, Geometry) {
    if let Some(cv) = const_val(sel) {
        return if cv.b() { (g.clone(), delete_geometry(g, d, sel, false, mode)) } else { (delete_geometry(g, d, sel, true, mode), g.clone()) };
    }
    let mesh_s = if g.mesh.is_some() && Component::Mesh.domains().contains(&d) {
        with_component_for(g, Component::Mesh, d, &[sel], |ctx| bools(&eval(sel, ctx, d, &mut Cache::default())))
    } else {
        None
    };
    let curves_s = g.curves.as_ref().filter(|_| d == Domain::Point || d == Domain::Curve).map(|c| bools(&eval(sel, &Ctx::Curves(c), d, &mut Cache::default())));
    let points_s = g.points.as_ref().filter(|_| d == Domain::Point).map(|p| bools(&eval(sel, &Ctx::Points(p), d, &mut Cache::default())));
    let inst_s = g.instances.as_ref().filter(|_| d == Domain::Instance).map(|i| bools(&eval(sel, &Ctx::Instances(i), d, &mut Cache::default())));

    let invert = |opt: &Option<Vec<bool>>| opt.as_ref().map(|v| v.iter().map(|&b| !b).collect::<Vec<bool>>());
    let mesh_inv = invert(&mesh_s);
    let curves_inv = invert(&curves_s);
    let points_inv = invert(&points_s);
    let inst_inv = invert(&inst_s);

    let keep_sel = apply_delete_masks(g, d, mesh_inv.as_deref(), curves_inv.as_deref(), points_inv.as_deref(), inst_inv.as_deref(), mode);
    let inverted = apply_delete_masks(g, d, mesh_s.as_deref(), curves_s.as_deref(), points_s.as_deref(), inst_s.as_deref(), mode);
    (keep_sel, inverted)
}

/// Delete (or keep, with `keep_selected`) the selected elements of every
/// component that has domain `d`.
pub(crate) fn delete_geometry(g: &Geometry, d: Domain, sel: &Field, keep_selected: bool, mode: &str) -> Geometry {
    if let Some(cv) = const_val(sel) {
        let delete_all = if keep_selected { !cv.b() } else { cv.b() };
        if !delete_all {
            return g.clone();
        }
        if mode == "ALL" {
            let mut out = g.clone();
            if g.mesh.is_some() && Component::Mesh.domains().contains(&d) {
                if d == Domain::Point {
                    out.mesh = Some(Mesh::default());
                } else if let Some(m) = &g.mesh {
                    let s = vec![true; if d == Domain::Face { m.faces.len() } else { MeshTopo::new(m).size(m, d) }];
                    out.mesh = Some(meshops::delete(m, d, &s, mode));
                }
            }
            if g.curves.is_some() && (d == Domain::Point || d == Domain::Curve) {
                out.curves = Some(super::Curves::default());
            }
            if g.points.is_some() && d == Domain::Point {
                out.points = Some(PointCloud::default());
            }
            if g.instances.is_some() && d == Domain::Instance {
                out.instances = Some(Instances::default());
            }
            return out;
        }
    }
    let mut out = g.clone();
    let flip = |v: Vec<bool>| -> Vec<bool> { if keep_selected { v.into_iter().map(|b| !b).collect() } else { v } };
    if let Some(m) = &g.mesh {
        if Component::Mesh.domains().contains(&d) {
            let s = flip(with_component_for(g, Component::Mesh, d, &[sel], |ctx| bools(&eval(sel, ctx, d, &mut Cache::default()))).unwrap_or_default());
            out.mesh = Some(meshops::delete(m, d, &s, mode));
        }
    }
    if let Some(c) = &g.curves {
        if d == Domain::Point || d == Domain::Curve {
            let s = flip(bools(&eval(sel, &Ctx::Curves(c), d, &mut Cache::default())));
            out.curves = Some(if d == Domain::Curve {
                let keep: Vec<usize> = (0..c.curves_num()).filter(|&i| !s[i]).collect();
                c.gather_curves(&keep)
            } else {
                let keep: Vec<Vec<usize>> = (0..c.curves_num()).map(|ci| c.points(ci).filter(|&i| !s[i]).collect()).collect();
                c.gather_points(&keep)
            });
        }
    }
    if let Some(p) = &g.points {
        if d == Domain::Point {
            let s = flip(bools(&eval(sel, &Ctx::Points(p), d, &mut Cache::default())));
            let keep: Vec<usize> = (0..p.positions.len()).filter(|&i| !s[i]).collect();
            let mut np = PointCloud { positions: keep.iter().map(|&i| p.positions[i]).collect(), attributes: p.attributes.clone() };
            np.attributes.gather_domain(Domain::Point, &keep);
            out.points = Some(np);
        }
    }
    if let Some(i) = &g.instances {
        if d == Domain::Instance {
            let s = flip(bools(&eval(sel, &Ctx::Instances(i), d, &mut Cache::default())));
            let keep: Vec<usize> = (0..i.len()).filter(|&k| !s[k]).collect();
            out.instances = Some(i.gather(&keep));
        }
    }
    out
}

fn duplicate_elements(ins: &Ins, o: &mut Outs) {
    let g = ins.geo("Geometry");
    let d = domain_prop(ins.node, "domain");
    let sel = ins.field("Selection");
    let amount = ins.field("Amount");
    let mut out = Geometry::default();
    let idx_name = anonymous_name();
    let build_map = |n: usize, s: &Sel, a_const: Option<i32>, a_vals: Option<&[Val]>| -> (Vec<usize>, Vec<i32>) {
        let mut total = 0usize;
        match s {
            Sel::AllFalse => return (Vec::new(), Vec::new()),
            Sel::AllTrue => {
                if let Some(ac) = a_const {
                    total = n.saturating_mul(ac.max(0) as usize);
                } else if let Some(av) = a_vals {
                    for x in av {
                        total = total.saturating_add(x.i().max(0) as usize);
                    }
                }
            }
            Sel::Mask(m) => {
                for (i, &ok) in m.iter().enumerate() {
                    if ok {
                        let ac = a_const.unwrap_or_else(|| a_vals.unwrap()[i].i());
                        total = total.saturating_add(ac.max(0) as usize);
                    }
                }
            }
        }
        let mut map = Vec::with_capacity(total);
        let mut idx = Vec::with_capacity(total);
        for i in 0..n {
            if matches!(s, Sel::Mask(m) if !m[i]) {
                continue;
            }
            let ac = a_const.unwrap_or_else(|| a_vals.unwrap()[i].i()).max(0);
            for k in 0..ac {
                map.push(i);
                idx.push(k);
            }
        }
        (map, idx)
    };
    let a_const = const_val(&amount).map(|v| v.i());
    match d {
        Domain::Instance => {
            if let Some(inst) = &g.instances {
                let ctx = Ctx::Instances(inst);
                let mut cache = Cache::default();
                let s = Sel::eval(&sel, &ctx, d, &mut cache);
                let a_vals = a_const.is_none().then(|| eval(&amount, &ctx, d, &mut cache));
                let (map, idx) = build_map(inst.len(), &s, a_const, a_vals.as_deref().map(Vec::as_slice));
                let mut ni = inst.gather(&map);
                ni.attributes.set(&idx_name, Domain::Instance, AttrData::Int(idx));
                out.instances = Some(ni);
            }
        }
        Domain::Curve => {
            if let Some(c) = &g.curves {
                let ctx = Ctx::Curves(c);
                let mut cache = Cache::default();
                let s = Sel::eval(&sel, &ctx, d, &mut cache);
                let a_vals = a_const.is_none().then(|| eval(&amount, &ctx, d, &mut cache));
                let (map, idx) = build_map(c.curves_num(), &s, a_const, a_vals.as_deref().map(Vec::as_slice));
                let mut nc = c.gather_curves(&map);
                nc.attributes.set(&idx_name, Domain::Curve, AttrData::Int(idx));
                out.curves = Some(nc);
            }
        }
        _ => {
            if let Some(m) = &g.mesh {
                let (s, a) = with_component_for(&g, Component::Mesh, d, &[&sel, &amount], |ctx| {
                    let mut cache = Cache::default();
                    let n = ctx.size(d);
                    let s = match const_val(&sel) {
                        Some(cv) => vec![cv.b(); n],
                        None => bools(&eval(&sel, ctx, d, &mut cache)),
                    };
                    let a = match a_const {
                        Some(ac) => vec![ac; n],
                        None => ints(&eval(&amount, ctx, d, &mut cache)),
                    };
                    (s, a)
                })
                .unwrap_or_default();
                let (mut nm, od, idx) = meshops::duplicate(m, d, &s, &a);
                let dom_len = match od {
                    Domain::Point => nm.positions.len(),
                    Domain::Face => nm.faces.len(),
                    _ => MeshTopo::new(&nm).size(&nm, od),
                };
                let mut full = vec![0; dom_len];
                for (k, v) in idx.into_iter().enumerate() {
                    if k < full.len() {
                        full[k] = v;
                    }
                }
                nm.attributes.set(&idx_name, od, AttrData::Int(full));
                out.mesh = Some(nm);
            }
            if d == Domain::Point {
                if let Some(p) = &g.points {
                    let ctx = Ctx::Points(p);
                    let mut cache = Cache::default();
                    let s = Sel::eval(&sel, &ctx, d, &mut cache);
                    let a_vals = a_const.is_none().then(|| eval(&amount, &ctx, d, &mut cache));
                    let (map, idx) = build_map(p.positions.len(), &s, a_const, a_vals.as_deref().map(Vec::as_slice));
                    let mut np = PointCloud { positions: map.iter().map(|&i| p.positions[i]).collect(), attributes: p.attributes.clone() };
                    np.attributes.gather_domain(Domain::Point, &map);
                    np.attributes.set(&idx_name, Domain::Point, AttrData::Int(idx));
                    out.points = Some(np);
                }
            }
        }
    }
    o.geo("Geometry", out);
    o.set("Duplicate Index", anon_field(&idx_name, AttrType::Int));
}

/// Reorder elements by (group, key), stable, selected elements only.
fn sort_elements(g: &mut Geometry, d: Domain, sel: &Field, group: &Field, key: &Field) {
    if const_val(sel).is_some_and(|v| !v.b()) {
        return;
    }
    let grp_const = const_val(group).is_some();
    let order = |ctx: &Ctx| -> Option<Vec<usize>> {
        let mut cache = Cache::default();
        let n = ctx.size(d);
        let s = Sel::eval(sel, ctx, d, &mut cache);
        if matches!(s, Sel::AllFalse) {
            return None;
        }
        let k_vals = eval(key, ctx, d, &mut cache);
        if grp_const {
            match s {
                Sel::AllTrue => {
                    let mut pairs: Vec<(f32, usize)> = (0..n).map(|i| (k_vals[i].f(), i)).collect();
                    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    Some(pairs.into_iter().map(|x| x.1).collect())
                }
                Sel::Mask(mask) => {
                    let mut pairs: Vec<(f32, usize)> = (0..n).filter(|&i| mask[i]).map(|i| (k_vals[i].f(), i)).collect();
                    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    let mut it = pairs.into_iter();
                    Some((0..n).map(|i| if mask[i] { it.next().map_or(i, |x| x.1) } else { i }).collect())
                }
                Sel::AllFalse => None,
            }
        } else {
            let g_vals = eval(group, ctx, d, &mut cache);
            match s {
                Sel::AllTrue => {
                    let mut triples: Vec<(i32, f32, usize)> = (0..n).map(|i| (g_vals[i].i(), k_vals[i].f(), i)).collect();
                    triples.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
                    Some(triples.into_iter().map(|x| x.2).collect())
                }
                Sel::Mask(mask) => {
                    let mut triples: Vec<(i32, f32, usize)> = (0..n).filter(|&i| mask[i]).map(|i| (g_vals[i].i(), k_vals[i].f(), i)).collect();
                    triples.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
                    let mut it = triples.into_iter();
                    Some((0..n).map(|i| if mask[i] { it.next().map_or(i, |x| x.2) } else { i }).collect())
                }
                Sel::AllFalse => None,
            }
        }
    };
    match d {
        Domain::Point => {
            if let Some(ord) = with_component_for(g, Component::Mesh, Domain::Point, &[sel, group, key], order).flatten() {
                if let Some(m) = &g.mesh {
                    let mut inv = vec![0u32; ord.len()];
                    for (new, &old) in ord.iter().enumerate() {
                        inv[old] = new as u32;
                    }
                    let mut nm = m.clone();
                    nm.positions = ord.iter().map(|&i| m.positions[i]).collect();
                    for f in &mut nm.faces {
                        for v in &mut f.verts {
                            *v = inv[*v as usize];
                        }
                    }
                    for e in &mut nm.loose_edges {
                        *e = [inv[e[0] as usize], inv[e[1] as usize]];
                    }
                    nm.sharp_edges = crate::mesh::remap_edge_set(&m.sharp_edges, &inv);
                    nm.seams = crate::mesh::remap_edge_set(&m.seams, &inv);
                    if !m.weights.is_empty() {
                        nm.weights = ord.iter().map(|&i| m.weights.get(i).cloned().unwrap_or_default()).collect();
                    }
                    nm.attributes.gather_domain(Domain::Point, &ord);
                    g.mesh = Some(nm);
                }
            }
            if let Some(p) = &g.points {
                if let Some(ord) = order(&Ctx::Points(p)) {
                    let mut np = p.clone();
                    np.positions = ord.iter().map(|&i| p.positions[i]).collect();
                    np.attributes.gather_domain(Domain::Point, &ord);
                    g.points = Some(np);
                }
            }
        }
        Domain::Face => {
            if let Some(ord) = with_component_for(g, Component::Mesh, Domain::Face, &[sel, group, key], order).flatten() {
                if let Some(m) = &g.mesh {
                    let mut face_offsets = Vec::with_capacity(m.faces.len() + 1);
                    let mut off = 0usize;
                    for f in &m.faces {
                        face_offsets.push(off);
                        off += f.verts.len();
                    }
                    face_offsets.push(off);
                    let mut nm = m.clone();
                    nm.faces = ord.iter().map(|&i| m.faces[i].clone()).collect();
                    nm.attributes.gather_domain(Domain::Face, &ord);
                    let mut corners = Vec::with_capacity(off);
                    for &f in &ord {
                        corners.extend(face_offsets[f]..face_offsets[f + 1]);
                    }
                    nm.attributes.gather_domain(Domain::Corner, &corners);
                    nm.uv_pins.clear();
                    g.mesh = Some(nm);
                }
            }
        }
        Domain::Curve => {
            if let Some(c) = &g.curves {
                if let Some(ord) = order(&Ctx::Curves(c)) {
                    g.curves = Some(c.gather_curves(&ord));
                }
            }
        }
        Domain::Instance => {
            if let Some(i) = &g.instances {
                if let Some(ord) = order(&Ctx::Instances(i)) {
                    g.instances = Some(i.gather(&ord));
                }
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Prebuilt owned surface & edge BVH (built ONCE per node, never per query!)

struct OwnedSurface {
    positions: Vec<Vec3>,
    face_offsets: Vec<usize>,
    tris: Vec<Tri>,
    bvh: TriBvh,
}

#[derive(Clone, Copy)]
struct OwnedHit {
    tri: usize,
    bary: [f32; 3],
    point: Vec3,
    normal: Vec3,
    dist: f32,
}

impl OwnedSurface {
    fn new(m: &Mesh) -> OwnedSurface {
        let mut face_offsets = Vec::with_capacity(m.faces.len() + 1);
        let mut off = 0usize;
        for f in &m.faces {
            face_offsets.push(off);
            off += f.verts.len();
        }
        face_offsets.push(off);
        OwnedSurface {
            positions: m.positions.clone(),
            face_offsets,
            tris: m.triangulate(),
            bvh: TriBvh::new(m),
        }
    }

    #[inline]
    fn to_hit(&self, h: BvhHit) -> OwnedHit {
        let t = &self.tris[h.tri];
        let p0 = self.positions[t.verts[0] as usize];
        let p1 = self.positions[t.verts[1] as usize];
        let p2 = self.positions[t.verts[2] as usize];
        OwnedHit { tri: h.tri, bary: barycentric(h.point, p0, p1, p2), point: h.point, normal: h.normal, dist: h.dist }
    }

    #[inline]
    fn nearest(&self, p: Vec3) -> Option<OwnedHit> {
        self.bvh.nearest(p).map(|h| self.to_hit(h))
    }

    #[inline]
    fn nearest_point_dist(&self, p: Vec3) -> Option<(Vec3, f32)> {
        self.bvh.nearest(p).map(|h| (h.point, h.dist))
    }

    #[inline]
    fn ray_unit(&self, o: Vec3, unit_dir: Vec3, max: f32) -> Option<OwnedHit> {
        self.bvh.ray(o, unit_dir, max).map(|h| self.to_hit(h))
    }

    #[inline]
    fn corner(&self, tri: usize, k: usize) -> usize {
        let t = &self.tris[tri];
        self.face_offsets[t.face as usize] + t.corners[k] as usize
    }

    #[inline]
    fn interpolate_corner(&self, vals: &[Val], h: &OwnedHit, fallback: Val) -> Val {
        let Some(&first) = vals.first() else { return fallback };
        let def = AttrType::of_val(&first).default_val();
        let w = [
            (vals.get(self.corner(h.tri, 0)).copied().unwrap_or(def), h.bary[0]),
            (vals.get(self.corner(h.tri, 1)).copied().unwrap_or(def), h.bary[1]),
            (vals.get(self.corner(h.tri, 2)).copied().unwrap_or(def), h.bary[2]),
        ];
        AttrType::of_val(&def).convert(super::attributes::interp(&w))
    }

    #[inline]
    fn nearest_corner(&self, vals: &[Val], h: &OwnedHit, fallback: Val) -> Val {
        let Some(&first) = vals.first() else { return fallback };
        let def = AttrType::of_val(&first).default_val();
        let k = (0..3).max_by(|&a, &b| h.bary[a].total_cmp(&h.bary[b])).unwrap_or(0);
        vals.get(self.corner(h.tri, k)).copied().unwrap_or(def)
    }
}

#[derive(Clone, Copy)]
struct EdgeNode {
    min: Vec3,
    max: Vec3,
    start: u32,
    count: u32,
}

struct EdgeBvh {
    edges: Vec<[Vec3; 2]>,
    nodes: Vec<EdgeNode>,
}

impl EdgeBvh {
    fn new(mut edges: Vec<[Vec3; 2]>) -> EdgeBvh {
        if edges.is_empty() {
            return EdgeBvh { edges, nodes: Vec::new() };
        }
        let mut nodes = Vec::with_capacity(edges.len() * 2);
        nodes.push(EdgeNode { min: Vec3::ZERO, max: Vec3::ZERO, start: 0, count: 0 });
        Self::build(&mut nodes, &mut edges, 0, 0);
        EdgeBvh { edges, nodes }
    }

    fn build(nodes: &mut Vec<EdgeNode>, items: &mut [[Vec3; 2]], ni: usize, first: usize) {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let mut clo = lo;
        let mut chi = hi;
        for e in items.iter() {
            lo = lo.min(e[0]).min(e[1]);
            hi = hi.max(e[0]).max(e[1]);
            let c = (e[0] + e[1]) * 0.5;
            clo = clo.min(c);
            chi = chi.max(c);
        }
        nodes[ni].min = lo;
        nodes[ni].max = hi;
        if items.len() <= 4 {
            nodes[ni].start = first as u32;
            nodes[ni].count = items.len() as u32;
            return;
        }
        let ext = chi - clo;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let mid = items.len() / 2;
        items.select_nth_unstable_by(mid, |a, b| (a[0][axis] + a[1][axis]).total_cmp(&(b[0][axis] + b[1][axis])));
        let left = nodes.len();
        nodes.push(EdgeNode { min: Vec3::ZERO, max: Vec3::ZERO, start: 0, count: 0 });
        nodes.push(EdgeNode { min: Vec3::ZERO, max: Vec3::ZERO, start: 0, count: 0 });
        nodes[ni].start = left as u32;
        nodes[ni].count = 0;
        let (l, r) = items.split_at_mut(mid);
        Self::build(nodes, l, left, first);
        Self::build(nodes, r, left + 1, first + mid);
    }

    #[inline]
    fn box_dist2(n: &EdgeNode, p: Vec3) -> f32 {
        let d = (n.min - p).max(p - n.max).max(Vec3::ZERO);
        d.length_squared()
    }

    fn nearest(&self, p: Vec3) -> Option<(Vec3, f32)> {
        if self.nodes.is_empty() {
            return None;
        }
        if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
            return self.edges.iter().map(|e| closest_on_segment(p, e[0], e[1])).map(|c| (c, c.distance(p))).min_by(|a, b| a.1.total_cmp(&b.1));
        }
        let mut best_d2 = f32::INFINITY;
        let mut best_pt = Vec3::ZERO;
        let mut stack = [0usize; 64];
        let mut sp = 1usize;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let n = self.nodes[stack[sp]];
            if Self::box_dist2(&n, p) >= best_d2 {
                continue;
            }
            if n.count > 0 {
                let s = n.start as usize;
                for e in &self.edges[s..s + n.count as usize] {
                    let c = closest_on_segment(p, e[0], e[1]);
                    let d2 = (c - p).length_squared();
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_pt = c;
                    }
                }
            } else {
                let l = n.start as usize;
                let r = l + 1;
                let dl = Self::box_dist2(&self.nodes[l], p);
                let dr = Self::box_dist2(&self.nodes[r], p);
                if dl.total_cmp(&dr).is_lt() {
                    if !(dr >= best_d2) && sp < stack.len() {
                        stack[sp] = r;
                        sp += 1;
                    }
                    if !(dl >= best_d2) && sp < stack.len() {
                        stack[sp] = l;
                        sp += 1;
                    }
                } else {
                    if !(dl >= best_d2) && sp < stack.len() {
                        stack[sp] = l;
                        sp += 1;
                    }
                    if !(dr >= best_d2) && sp < stack.len() {
                        stack[sp] = r;
                        sp += 1;
                    }
                }
            }
        }
        if best_d2.is_finite() {
            Some((best_pt, best_d2.sqrt()))
        } else {
            self.edges.iter().map(|e| closest_on_segment(p, e[0], e[1])).map(|c| (c, c.distance(p))).min_by(|a, b| a.1.total_cmp(&b.1))
        }
    }
}

/// Nearest element lookup for Sample Nearest.
struct Nearest {
    kd: Option<KdTree>,
    surface: Option<(OwnedSurface, Domain)>,
}

impl Nearest {
    fn new(g: &Geometry, d: Domain) -> Nearest {
        let pts: Option<Vec<Vec3>> = match d {
            Domain::Point => g.mesh.as_ref().map(|m| m.positions.clone()).or_else(|| g.points.as_ref().map(|p| p.positions.clone())).or_else(|| g.curves.as_ref().map(|c| c.positions.clone())),
            Domain::Edge => g.mesh.as_ref().map(|m| m.edges().iter().map(|e| (m.positions[e[0] as usize] + m.positions[e[1] as usize]) * 0.5).collect()),
            Domain::Instance => g.instances.as_ref().map(|i| i.transforms.iter().map(|t| t.translation_part()).collect()),
            Domain::Curve => g.curves.as_ref().map(|c| {
                (0..c.curves_num())
                    .map(|ci| {
                        let r = c.points(ci);
                        let n = r.len().max(1) as f32;
                        r.fold(Vec3::ZERO, |a, i| a + c.positions[i]) / n
                    })
                    .collect()
            }),
            _ => None,
        };
        match pts {
            Some(p) => Nearest { kd: Some(KdTree::new(&p)), surface: None },
            None => Nearest { kd: None, surface: g.mesh.as_ref().filter(|m| !m.faces.is_empty()).map(|m| (OwnedSurface::new(m), d)) },
        }
    }

    fn find(&self, p: Vec3) -> Option<usize> {
        if let Some(kd) = &self.kd {
            return kd.nearest(p).map(|x| x.0);
        }
        let (s, d) = self.surface.as_ref()?;
        let h = s.nearest(p)?;
        let t = &s.tris[h.tri];
        Some(match d {
            Domain::Corner => {
                let k = (0..3).max_by(|&a, &b| h.bary[a].total_cmp(&h.bary[b])).unwrap_or(0);
                s.corner(h.tri, k)
            }
            _ => t.face as usize,
        })
    }
}

/// Geometry Proximity's target (prebuilt once, zero per-query BVH builds).
struct Proximity {
    kd: Option<KdTree>,
    pts: Vec<Vec3>,
    edges: Option<EdgeBvh>,
    surface: Option<OwnedSurface>,
    has_finite_target: bool,
}

impl Proximity {
    fn new(g: &Geometry, target: &str) -> Proximity {
        let mut p = Proximity { kd: None, pts: Vec::new(), edges: None, surface: None, has_finite_target: false };
        match target {
            "POINTS" => {
                p.pts = g.mesh.iter().flat_map(|m| m.positions.iter()).chain(g.points.iter().flat_map(|x| x.positions.iter())).copied().collect();
                if !p.pts.is_empty() {
                    p.has_finite_target = p.pts.iter().any(|v| v.x.is_finite() && v.y.is_finite() && v.z.is_finite());
                    p.kd = Some(KdTree::new(&p.pts));
                }
            }
            "EDGES" => {
                if let Some(m) = &g.mesh {
                    let edges: Vec<[Vec3; 2]> = m.edges().iter().map(|e| [m.positions[e[0] as usize], m.positions[e[1] as usize]]).collect();
                    if !edges.is_empty() {
                        p.has_finite_target = true;
                        p.edges = Some(EdgeBvh::new(edges));
                    }
                }
            }
            _ => {
                if let Some(m) = g.mesh.as_ref().filter(|m| !m.faces.is_empty()) {
                    let s = OwnedSurface::new(m);
                    if !s.tris.is_empty() {
                        p.has_finite_target = s.tris.iter().any(|t| {
                            t.verts.iter().all(|&v| {
                                let pt = s.positions[v as usize];
                                pt.x.is_finite() && pt.y.is_finite() && pt.z.is_finite()
                            })
                        });
                        p.surface = Some(s);
                    }
                }
            }
        }
        p
    }

    #[inline]
    fn has_target(&self) -> bool {
        self.kd.is_some() || self.edges.is_some() || self.surface.is_some()
    }

    #[inline]
    fn is_edges(&self) -> bool {
        self.edges.is_some()
    }

    #[inline]
    fn query(&self, q: Vec3) -> Option<(Vec3, f32)> {
        if let Some(kd) = &self.kd {
            return kd.nearest(q).map(|(i, d2)| (self.pts[i], d2.sqrt()));
        }
        if let Some(eb) = &self.edges {
            return eb.nearest(q);
        }
        self.surface.as_ref()?.nearest_point_dist(q)
    }
}

fn raycast(ins: &Ins, o: &mut Outs) {
    let g = ins.geo("Target Geometry");
    let surf = g.mesh.as_ref().filter(|m| !m.faces.is_empty()).map(|m| Arc::new(OwnedSurface::new(m)));
    let src = ins.field("Source Position");
    let dir = ins.field("Ray Direction");
    let len = ins.field("Ray Length");
    let interpolated = ins.node.enum_prop("mapping") != "NEAREST";
    let attr = ins.field("Attribute");
    let def = attr.default_val();
    let attr_vals = Arc::new(
        if surf.is_some() {
            with_component(&g, Component::Mesh, |ctx| ev(&attr, ctx, Domain::Corner, &mut Cache::default())).unwrap_or_default()
        } else {
            Vec::new()
        },
    );
    type Pick = fn(Option<&OwnedHit>) -> Val;
    let outs: [(&str, Val, Pick); 4] = [
        ("Is Hit", Val::Bool(false), |h| Val::Bool(h.is_some())),
        ("Hit Position", Val::Vector(Vec3::ZERO), |h| Val::Vector(h.map_or(Vec3::ZERO, |h| h.point))),
        ("Hit Normal", Val::Vector(Vec3::ZERO), |h| Val::Vector(h.map_or(Vec3::ZERO, |h| h.normal))),
        ("Hit Distance", Val::Float(0.0), |h| Val::Float(h.map_or(0.0, |h| h.dist))),
    ];
    let dir_const = const_val(&dir).map(|v| {
        let dv = v.v();
        let l = dv.length();
        if l == 0.0 { None } else { Some(dv / l) }
    });
    let len_const = const_val(&len).map(|v| v.f());

    #[allow(clippy::too_many_arguments)]
    fn cast_map<F: FnMut(&OwnedSurface, Option<OwnedHit>) -> Val>(
        surf: &Option<Arc<OwnedSurface>>,
        ctx: &Ctx,
        d: Domain,
        cache: &mut Cache,
        src: &Field,
        dir: &Field,
        len: &Field,
        dir_const: Option<Option<Vec3>>,
        len_const: Option<f32>,
        dflt: Val,
        mut map_hit: F,
    ) -> Vec<Val> {
        let p = eval(src, ctx, d, cache);
        let n = p.len();
        let Some(s) = surf else {
            return vec![dflt; n];
        };
        if let Some(None) = dir_const {
            return vec![dflt; n];
        }
        let dv_rc = dir_const.is_none().then(|| eval(dir, ctx, d, cache));
        let lv_rc = len_const.is_none().then(|| eval(len, ctx, d, cache));
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let max_l = len_const.unwrap_or_else(|| lv_rc.as_ref().unwrap()[i].f());
            let hit = match dir_const {
                Some(Some(ud)) => s.ray_unit(p[i].v(), ud, max_l),
                Some(None) => None,
                None => {
                    let dv = dv_rc.as_ref().unwrap()[i].v();
                    let dl = dv.length();
                    if dl == 0.0 { None } else { s.ray_unit(p[i].v(), dv / dl, max_l) }
                }
            };
            out.push(map_hit(s, hit));
        }
        out
    }

    for (name, dflt, f) in outs {
        let (sf, s, d2, l) = (surf.clone(), src.clone(), dir.clone(), len.clone());
        o.field(name, special("Raycast", dflt, move |ctx, d, cache| cast_map(&sf, ctx, d, cache, &s, &d2, &l, dir_const, len_const, dflt, |_, h| f(h.as_ref()))));
    }
    o.field(
        "Attribute",
        special("Raycast Attribute", def, move |ctx, d, cache| {
            cast_map(&surf, ctx, d, cache, &src, &dir, &len, dir_const, len_const, def, |s, h| match h {
                Some(h) if interpolated => s.interpolate_corner(&attr_vals, &h, def),
                Some(h) => s.nearest_corner(&attr_vals, &h, def),
                None => def,
            })
        }),
    );
}

fn instance_on_points(ins: &Ins, o: &mut Outs) {
    let g = ins.geo("Points");
    let instance = ins.geo("Instance");
    let pick = ins.b("Pick Instance");
    let mut out = Instances::default();
    let candidates: Vec<(InstanceRef, Mat4)> = match (&instance.instances, pick) {
        (Some(i), true) if !i.is_empty() => (0..i.len()).map(|k| (i.references[i.handles[k] as usize].clone(), i.transforms[k])).collect(),
        _ if instance.is_empty() => Vec::new(),
        _ => vec![(InstanceRef::Geometry(Box::new(instance.clone())), Mat4::IDENTITY)],
    };
    let handles: Vec<(u32, Mat4)> = candidates.into_iter().map(|(r, m)| (out.add_reference(r), m)).collect();
    if handles.is_empty() {
        o.geo("Instances", Geometry::from_instances(out));
        return;
    }

    let sel_f = ins.field("Selection");
    let rot_f = ins.field("Rotation");
    let sc_f = ins.field("Scale");
    let idx_f = ins.field("Instance Index");
    if const_val(&sel_f).is_some_and(|v| !v.b()) {
        o.geo("Instances", Geometry::from_instances(out));
        return;
    }
    let rot_const = const_val(&rot_f).map(|v| v.q());
    let sc_const = const_val(&sc_f).map(|v| v.v());
    let idx_const = if pick { const_val(&idx_f).map(|v| v.i()) } else { Some(0) };
    let fixed_cand_mats: Option<Vec<Mat4>> = rot_const.zip(sc_const).map(|(r, sc)| {
        let rs = Mat4::from_trs(Vec3::ZERO, r, sc);
        handles.iter().map(|&(_, hm)| if hm == Mat4::IDENTITY { rs } else { rs * hm }).collect()
    });
    let fixed_all_affine = fixed_cand_mats.as_ref().is_some_and(|v| v.iter().all(is_affine));

    for c in [Component::Mesh, Component::Points, Component::Curves] {
        if !g.has(c) {
            continue;
        }
        // Check whether any non-excluded mesh attribute needs MeshTopo (domain != Point).
        let mesh_attr_needs_topo = if c == Component::Mesh {
            g.mesh.as_ref().is_some_and(|m| {
                !m.sharp_edges.is_empty()
                    || m.attributes.list.iter().any(|a| {
                        a.domain != Domain::Point
                            && !matches!(
                                a.name.as_str(),
                                "position" | "radius" | "UVMap" | "uv_map" | "sharp_face" | "material_index" | "handle_left" | "handle_right" | "handle_type_left" | "handle_type_right" | "nurbs_weight" | "tilt"
                            )
                    })
            })
        } else {
            false
        };
        let eval_fields: Vec<&Field> = if pick { vec![&sel_f, &rot_f, &sc_f, &idx_f] } else { vec![&sel_f, &rot_f, &sc_f] };
        let run_comp = |ctx: &Ctx| {
            let mut cache = Cache::default();
            let d = Domain::Point;
            let s = Sel::eval(&sel_f, ctx, d, &mut cache);
            if matches!(s, Sel::AllFalse) {
                return None;
            }
            let positions: &[Vec3] = match ctx {
                Ctx::Mesh(m, _) => &m.positions,
                Ctx::Points(pc) => &pc.positions,
                Ctx::Curves(cv) => &cv.positions,
                _ => &[],
            };
            let n = positions.len();
            let r_v = rot_const.is_none().then(|| eval(&rot_f, ctx, d, &mut cache));
            let sc_v = sc_const.is_none().then(|| eval(&sc_f, ctx, d, &mut cache));
            let idx_v = (pick && idx_const.is_none()).then(|| eval(&idx_f, ctx, d, &mut cache));

            let all_true = matches!(s, Sel::AllTrue);
            let keep: Vec<usize> = match &s {
                Sel::AllTrue => Vec::new(),
                Sel::Mask(m) => (0..n).filter(|&i| m[i]).collect(),
                Sel::AllFalse => unreachable!(),
            };
            let out_n = if all_true { n } else { keep.len() };

            // Point attributes go to the instances.
            let mut attrs = Vec::new();
            let skip_name = |name: &str| {
                matches!(
                    name,
                    "position" | "radius" | "UVMap" | "uv_map" | "sharp_face" | "material_index" | "handle_left" | "handle_right" | "handle_type_left" | "handle_type_right" | "nurbs_weight" | "tilt"
                )
            };
            match ctx {
                Ctx::Mesh(m, _) => {
                    for (name, dom, ty) in super::topo::mesh_attr_names(m) {
                        if skip_name(&name) {
                            continue;
                        }
                        if dom == Domain::Point {
                            if let Some(a) = m.attributes.get(&name).filter(|a| a.domain == Domain::Point && a.data.len() == n) {
                                let data = if all_true { a.data.clone() } else { a.data.gather(&keep) };
                                attrs.push((name, data));
                                continue;
                            }
                        }
                        if let Some(v) = read_attr_on(ctx, &name, d) {
                            let data = if all_true {
                                attr_data_from_vals_slice(ty, &v)
                            } else {
                                let kept: Vec<Val> = keep.iter().map(|&i| v[i]).collect();
                                attr_data_from_vals_slice(ty, &kept)
                            };
                            attrs.push((name, data));
                        }
                    }
                }
                Ctx::Points(pc) => {
                    for a in &pc.attributes.list {
                        if skip_name(&a.name) || a.data.len() != n {
                            continue;
                        }
                        let data = if all_true { a.data.clone() } else { a.data.gather(&keep) };
                        attrs.push((a.name.clone(), data));
                    }
                }
                Ctx::Curves(cv) => {
                    for a in &cv.attributes.list {
                        if a.domain != Domain::Point || skip_name(&a.name) || a.data.len() != n {
                            continue;
                        }
                        let data = if all_true { a.data.clone() } else { a.data.gather(&keep) };
                        attrs.push((a.name.clone(), data));
                    }
                }
                _ => {}
            }

            let hlen = handles.len() as i32;
            let mut out_handles = Vec::with_capacity(out_n);
            let mut out_xforms = Vec::with_capacity(out_n);
            let mut emit = |i: usize| {
                let k = if pick { idx_const.unwrap_or_else(|| idx_v.as_ref().unwrap()[i].i()).rem_euclid(hlen) as usize } else { 0 };
                out_handles.push(handles[k].0);
                let p = positions[i];
                let xform = if let (Some(fm), true) = (&fixed_cand_mats, fixed_all_affine) {
                    let mut m = fm[k];
                    m.cols[3][0] += p.x;
                    m.cols[3][1] += p.y;
                    m.cols[3][2] += p.z;
                    m
                } else {
                    let r = rot_const.unwrap_or_else(|| r_v.as_ref().unwrap()[i].q());
                    let sc = sc_const.unwrap_or_else(|| sc_v.as_ref().unwrap()[i].v());
                    let base = Mat4::from_trs(p, r, sc);
                    if handles[k].1 == Mat4::IDENTITY { base } else { base * handles[k].1 }
                };
                out_xforms.push(xform);
            };
            if all_true {
                for i in 0..n {
                    emit(i);
                }
            } else {
                for &i in &keep {
                    emit(i);
                }
            }
            Some((out_handles, out_xforms, attrs))
        };

        let res = if mesh_attr_needs_topo {
            with_component(&g, c, run_comp).flatten()
        } else {
            with_component_for(&g, c, Domain::Point, &eval_fields, run_comp).flatten()
        };
        let Some((h_vec, x_vec, attrs)) = res else { continue };
        if out.is_empty() {
            out.handles = h_vec;
            out.transforms = x_vec;
            for (name, data) in attrs {
                out.attributes.set(&name, Domain::Instance, data);
            }
        } else {
            let mut part = Instances { references: out.references.clone(), handles: h_vec, transforms: x_vec, attributes: Default::default() };
            for (name, data) in attrs {
                part.attributes.set(&name, Domain::Instance, data);
            }
            let mut merged = std::mem::take(&mut out);
            merged.join(&part);
            out = merged;
        }
    }
    o.geo("Instances", Geometry::from_instances(out));
}
