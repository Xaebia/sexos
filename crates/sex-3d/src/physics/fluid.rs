// SPDX-License-Identifier: GPL-3.0-only
//! Fluid (gas): a smoke and fire solver on a MAC grid filling the Domain
//! object's bounds, in place of Blender's Mantaflow.
//!
//! Each frame: Flow objects emit smoke (density, heat, colourless; Fire adds
//! fuel that burns into flame, heat and smoke), Effector objects and the
//! domain border are obstacles, buoyancy (Buoyancy Density and Heat against
//! gravity), vorticity confinement and force fields push the velocity,
//! which is advected semi-Lagrangian and made divergence-free with a
//! pressure solve (conjugate gradients, Jacobi preconditioner); then
//! density, heat, fuel and flame are advected and smoke dissolves.
//!
//! Not done: liquids (FLIP), noise upres, guiding, mesh/particle
//! export, Mantaflow's MacCormack advection. Cached frames keep density
//! and flame (what is drawn and rendered); only the last frame keeps the
//! full state to continue from.
use super::rigid::shape::TriMesh;
use super::settings::{FlowBehavior, FlowType, FluidSettings, FluidType};
use super::PhysicsModifier;
use crate::math::{Aabb, Vec3};
use crate::modifiers::Modifier;
use crate::render::volume::DensityGrid;
use crate::scene::Scene;
use std::sync::Arc;

/// The full solver state.
#[derive(Clone, Debug, Default)]
pub struct FluidState {
    pub density: Vec<f32>,
    pub heat: Vec<f32>,
    pub fuel: Vec<f32>,
    pub flame: Vec<f32>,
    pub u: Vec<f32>,
    pub v: Vec<f32>,
    pub w: Vec<f32>,
}

/// A cached frame of a domain.
#[derive(Clone, Debug)]
pub struct FluidFrame {
    pub res: [usize; 3],
    /// World position of the grid's minimum corner, and the cell size.
    pub min: Vec3,
    pub dx: f32,
    pub density: Arc<Vec<f32>>,
    pub flame: Option<Arc<Vec<f32>>>,
    /// Only on the frame the solver continues from.
    pub state: Option<Box<FluidState>>,
}

impl FluidFrame {
    pub fn bytes(&self) -> usize {
        self.density.len() * 4 + self.flame.as_ref().map_or(0, |f| f.len() * 4) + self.state.as_ref().map_or(0, |s| (s.density.len() * 4 + s.u.len() * 3) * 4)
    }

    /// The grid as the renderer samples it.
    pub fn grid(&self, color: Vec3) -> DensityGrid {
        DensityGrid::new(self.res, self.min, self.dx, self.density.clone(), self.flame.clone(), color)
    }

    pub fn total_density(&self) -> f32 {
        self.density.iter().sum::<f32>() * self.dx.powi(3)
    }
}

pub fn key(obj: &str, slot: usize) -> String {
    format!("{obj}/fluid{slot}")
}

/// The domains in the scene: (object, modifier slot, settings).
pub fn domains(scene: &Scene) -> Vec<(usize, usize, &FluidSettings)> {
    let mut out = Vec::new();
    for (i, o) in scene.objects.iter().enumerate() {
        for (k, m) in o.modifiers.iter().enumerate() {
            if let Modifier::Physics(PhysicsModifier::Fluid(f)) = m {
                if f.fluid_type == FluidType::Domain {
                    out.push((i, k, &**f));
                }
            }
        }
    }
    out
}

pub(super) struct Grid {
    pub(super) n: [usize; 3],
    pub(super) min: Vec3,
    pub(super) dx: f32,
}

impl Grid {
    #[inline(always)]
    pub(super) fn cells(&self) -> usize {
        self.n[0] * self.n[1] * self.n[2]
    }
    #[inline(always)]
    pub(super) fn center(&self, i: usize, j: usize, k: usize) -> Vec3 {
        self.min + Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32 + 0.5) * self.dx
    }
}

fn domain_grid(scene: &Scene, obj: usize, s: &FluidSettings) -> Option<Grid> {
    let (m, _) = scene.world_mesh(obj)?;
    let b = m.bounds();
    if b.is_empty() {
        return None;
    }
    let size = b.size();
    let longest = size.max_elem().max(1e-4);
    let res = s.resolution_max.clamp(4, 256) as f32;
    let dx = longest / res;
    let n = [(size.x / dx).round().max(1.0) as usize, (size.y / dx).round().max(1.0) as usize, (size.z / dx).round().max(1.0) as usize];
    Some(Grid { n, min: b.min, dx })
}

/// Trilinear sample of a grid of size `n` whose samples sit at
/// `(i + off.x, j + off.y, k + off.z)` in cell units.
#[inline(always)]
pub(super) fn sample(q: &[f32], n: [usize; 3], p: Vec3, off: Vec3) -> f32 {
    let [nx, ny, nz] = n;
    let nxy = nx * ny;
    let x = (p.x - off.x).clamp(0.0, (nx - 1) as f32);
    let y = (p.y - off.y).clamp(0.0, (ny - 1) as f32);
    let z = (p.z - off.z).clamp(0.0, (nz - 1) as f32);
    let i = x as usize;
    let j = y as usize;
    let k = z as usize;
    let di = usize::from(i + 1 < nx);
    let dj = if j + 1 < ny { nx } else { 0 };
    let dk = if k + 1 < nz { nxy } else { 0 };
    let fx = x - i as f32;
    let fy = y - j as f32;
    let fz = z - k as f32;
    let b00 = i + j * nx + k * nxy;
    let b10 = b00 + dj;
    let b01 = b00 + dk;
    let b11 = b10 + dk;
    let c00 = q[b00] + (q[b00 + di] - q[b00]) * fx;
    let c10 = q[b10] + (q[b10 + di] - q[b10]) * fx;
    let c01 = q[b01] + (q[b01 + di] - q[b01]) * fx;
    let c11 = q[b11] + (q[b11 + di] - q[b11]) * fx;
    let c0 = c00 + (c10 - c00) * fy;
    let c1 = c01 + (c11 - c01) * fy;
    c0 + (c1 - c0) * fz
}

#[inline(always)]
fn trilerp_at(q: &[f32], b00: usize, b10: usize, b01: usize, b11: usize, di: usize, fx: f32, fy: f32, fz: f32) -> f32 {
    let c00 = q[b00] + (q[b00 + di] - q[b00]) * fx;
    let c10 = q[b10] + (q[b10 + di] - q[b10]) * fx;
    let c01 = q[b01] + (q[b01 + di] - q[b01]) * fx;
    let c11 = q[b11] + (q[b11 + di] - q[b11]) * fx;
    let c0 = c00 + (c10 - c00) * fy;
    let c1 = c01 + (c11 - c01) * fy;
    c0 + (c1 - c0) * fz
}

struct SolverScratch {
    // Pressure topology (static for the frame once solid mask is built)
    diag: Vec<f32>,
    inv_diag: Vec<f32>,
    mask: Vec<u8>,
    row_all_open: Vec<bool>,
    fluid_count: usize,
    any_solid: bool,
    // PCG vectors
    x: Vec<f32>,
    r: Vec<f32>,
    p: Vec<f32>,
    ap: Vec<f32>,
    // Advection scratch
    nu: Vec<f32>,
    nv: Vec<f32>,
    nw: Vec<f32>,
    sd: Vec<f32>,
    sh: Vec<f32>,
    sf: Vec<f32>,
    // Force / vorticity scratch
    force: Vec<Vec3>,
    vc: Vec<Vec3>,
    omega: Vec<Vec3>,
    omega_mag: Vec<f32>,
}

impl SolverScratch {
    fn new(g: &Grid, solid: &[bool], border: bool) -> Self {
        let [nx, ny, nz] = g.n;
        let nxy = nx * ny;
        let cells = nxy * nz;
        let mut diag = vec![0.0f32; cells];
        let mut inv_diag = vec![0.0f32; cells];
        let mut mask = vec![0u8; cells];
        let mut fluid_count = 0usize;
        let mut any_solid = false;

        let mut id = 0usize;
        for k in 0..nz {
            let k_lo = k > 0;
            let k_hi = k + 1 < nz;
            for j in 0..ny {
                let j_lo = j > 0;
                let j_hi = j + 1 < ny;
                for i in 0..nx {
                    if solid[id] {
                        any_solid = true;
                        id += 1;
                        continue;
                    }
                    let mut d = 0.0f32;
                    let mut m = 0u8;
                    if i > 0 {
                        if !solid[id - 1] {
                            d += 1.0;
                            m |= 1;
                        }
                    } else if !border {
                        d += 1.0;
                    }
                    if i + 1 < nx {
                        if !solid[id + 1] {
                            d += 1.0;
                            m |= 2;
                        }
                    } else if !border {
                        d += 1.0;
                    }
                    if j_lo {
                        if !solid[id - nx] {
                            d += 1.0;
                            m |= 4;
                        }
                    } else if !border {
                        d += 1.0;
                    }
                    if j_hi {
                        if !solid[id + nx] {
                            d += 1.0;
                            m |= 8;
                        }
                    } else if !border {
                        d += 1.0;
                    }
                    if k_lo {
                        if !solid[id - nxy] {
                            d += 1.0;
                            m |= 16;
                        }
                    } else if !border {
                        d += 1.0;
                    }
                    if k_hi {
                        if !solid[id + nxy] {
                            d += 1.0;
                            m |= 32;
                        }
                    } else if !border {
                        d += 1.0;
                    }
                    diag[id] = d;
                    if d > 0.0 {
                        inv_diag[id] = 1.0 / d;
                        fluid_count += 1;
                    }
                    mask[id] = m;
                    id += 1;
                }
            }
        }

        let mut row_all_open = vec![false; ny * nz];
        if nx >= 3 && ny >= 3 && nz >= 3 {
            for k in 1..nz - 1 {
                let kz = k * nxy;
                for j in 1..ny - 1 {
                    let base = kz + j * nx;
                    row_all_open[k * ny + j] = mask[base + 1..base + nx - 1].iter().all(|&m| m == 0x3F);
                }
            }
        }

        Self {
            diag,
            inv_diag,
            mask,
            row_all_open,
            fluid_count,
            any_solid,
            x: vec![0.0; cells],
            r: vec![0.0; cells],
            p: vec![0.0; cells],
            ap: vec![0.0; cells],
            nu: Vec::new(),
            nv: Vec::new(),
            nw: Vec::new(),
            sd: Vec::new(),
            sh: Vec::new(),
            sf: Vec::new(),
            force: Vec::new(),
            vc: Vec::new(),
            omega: Vec::new(),
            omega_mag: Vec::new(),
        }
    }
}

struct Solver<'a> {
    g: Grid,
    st: FluidState,
    solid: Vec<bool>,
    s: &'a FluidSettings,
    sc: SolverScratch,
}

impl Solver<'_> {
    #[inline(always)]
    fn cell_vel(&self, i: usize, j: usize, k: usize) -> Vec3 {
        let [nx, ny, _] = self.g.n;
        let u_idx = i + (nx + 1) * (j + ny * k);
        let v_idx = i + nx * (j + (ny + 1) * k);
        let w_idx = i + nx * (j + ny * k);
        Vec3::new(
            (self.st.u[u_idx] + self.st.u[u_idx + 1]) * 0.5,
            (self.st.v[v_idx] + self.st.v[v_idx + nx]) * 0.5,
            (self.st.w[w_idx] + self.st.w[w_idx + nx * ny]) * 0.5,
        )
    }

    fn max_speed(&self) -> f32 {
        let m = |q: &[f32]| q.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        m(&self.st.u).max(m(&self.st.v)).max(m(&self.st.w))
    }

    /// Advect density, heat, and optionally fuel in a single pass, sharing the
    /// RK2 velocity backtrace and trilinear interpolation coordinates.
    fn advect_scalars(&mut self, dt: f32, with_fuel: bool) {
        let [nx, ny, nz] = self.g.n;
        let nxy = nx * ny;
        let cells = nxy * nz;
        let nx1 = nx + 1;
        let ny1 = ny + 1;
        let fn_u = [nx1, ny, nz];
        let fn_v = [nx, ny1, nz];
        let fn_w = [nx, ny, nz + 1];
        let dt_inv_dx = dt / self.g.dx;
        let half_dt_inv_dx = 0.5 * dt_inv_dx;
        let max_x = (nx - 1) as f32;
        let max_y = (ny - 1) as f32;
        let max_z = (nz - 1) as f32;

        self.sc.sd.resize(cells, 0.0);
        self.sc.sh.resize(cells, 0.0);
        if with_fuel {
            self.sc.sf.resize(cells, 0.0);
        }

        let u = &self.st.u;
        let v = &self.st.v;
        let w = &self.st.w;
        let den = &self.st.density;
        let heat = &self.st.heat;
        let fuel = &self.st.fuel;
        let solid = &self.solid;
        let out_d = &mut self.sc.sd;
        let out_h = &mut self.sc.sh;
        let out_f = &mut self.sc.sf;

        let u_plane = nx1 * ny;
        let v_plane = nx * ny1;

        let mut id = 0usize;
        for k in 0..nz {
            let kf = k as f32 + 0.5;
            let u_z = k * u_plane;
            let v_z = k * v_plane;
            let w_z = k * nxy;
            for j in 0..ny {
                let jf = j as f32 + 0.5;
                let u_row = u_z + j * nx1;
                let v_row = v_z + j * nx;
                let w_row = w_z + j * nx;
                for i in 0..nx {
                    if solid[id] {
                        out_d[id] = 0.0;
                        out_h[id] = 0.0;
                        if with_fuel {
                            out_f[id] = 0.0;
                        }
                        id += 1;
                        continue;
                    }
                    let pf = Vec3::new(i as f32 + 0.5, jf, kf);
                    let vx = (u[u_row + i] + u[u_row + i + 1]) * 0.5;
                    let vy = (v[v_row + i] + v[v_row + i + nx]) * 0.5;
                    let vz = (w[w_row + i] + w[w_row + i + nxy]) * 0.5;
                    let mid = Vec3::new(pf.x - vx * half_dt_inv_dx, pf.y - vy * half_dt_inv_dx, pf.z - vz * half_dt_inv_dx);
                    let mvx = sample(u, fn_u, mid, Vec3::new(0.0, 0.5, 0.5));
                    let mvy = sample(v, fn_v, mid, Vec3::new(0.5, 0.0, 0.5));
                    let mvz = sample(w, fn_w, mid, Vec3::new(0.5, 0.5, 0.0));
                    let bx = (pf.x - mvx * dt_inv_dx - 0.5).clamp(0.0, max_x);
                    let by = (pf.y - mvy * dt_inv_dx - 0.5).clamp(0.0, max_y);
                    let bz = (pf.z - mvz * dt_inv_dx - 0.5).clamp(0.0, max_z);
                    let bi = bx as usize;
                    let bj = by as usize;
                    let bk = bz as usize;
                    let di = usize::from(bi + 1 < nx);
                    let dj = if bj + 1 < ny { nx } else { 0 };
                    let dk = if bk + 1 < nz { nxy } else { 0 };
                    let fx = bx - bi as f32;
                    let fy = by - bj as f32;
                    let fz = bz - bk as f32;
                    let b00 = bi + bj * nx + bk * nxy;
                    let b10 = b00 + dj;
                    let b01 = b00 + dk;
                    let b11 = b10 + dk;
                    out_d[id] = trilerp_at(den, b00, b10, b01, b11, di, fx, fy, fz);
                    out_h[id] = trilerp_at(heat, b00, b10, b01, b11, di, fx, fy, fz);
                    if with_fuel {
                        out_f[id] = trilerp_at(fuel, b00, b10, b01, b11, di, fx, fy, fz);
                    }
                    id += 1;
                }
            }
        }

        std::mem::swap(&mut self.st.density, &mut self.sc.sd);
        std::mem::swap(&mut self.st.heat, &mut self.sc.sh);
        if with_fuel {
            std::mem::swap(&mut self.st.fuel, &mut self.sc.sf);
        }
    }

    fn advect_velocity(&mut self, dt: f32) {
        let [nx, ny, nz] = self.g.n;
        let nxy = nx * ny;
        let nx1 = nx + 1;
        let ny1 = ny + 1;
        let fn_u = [nx1, ny, nz];
        let fn_v = [nx, ny1, nz];
        let fn_w = [nx, ny, nz + 1];
        let u_plane = nx1 * ny;
        let v_plane = nx * ny1;
        let dt_inv_dx = dt / self.g.dx;

        self.sc.nu.resize(self.st.u.len(), 0.0);
        self.sc.nv.resize(self.st.v.len(), 0.0);
        self.sc.nw.resize(self.st.w.len(), 0.0);

        let u = &self.st.u;
        let v = &self.st.v;
        let w = &self.st.w;
        let nu = &mut self.sc.nu;
        let nv = &mut self.sc.nv;
        let nw = &mut self.sc.nw;

        // Axis 0: u-faces at (i, j + 0.5, k + 0.5)
        let off_u = Vec3::new(0.0, 0.5, 0.5);
        let mut uid = 0usize;
        for k in 0..nz {
            let kf = k as f32 + 0.5;
            let v_z = k * v_plane;
            let w_z = k * nxy;
            for j in 0..ny {
                let jf = j as f32 + 0.5;
                let v_row = v_z + j * nx;
                let w_row = w_z + j * nx;
                for i in 0..nx1 {
                    let ux = u[uid];
                    let (vy, wz) = if i == 0 {
                        (0.5 * (v[v_row] + v[v_row + nx]), 0.5 * (w[w_row] + w[w_row + nxy]))
                    } else if i == nx {
                        let im1 = i - 1;
                        (0.5 * (v[v_row + im1] + v[v_row + im1 + nx]), 0.5 * (w[w_row + im1] + w[w_row + im1 + nxy]))
                    } else {
                        let im1 = i - 1;
                        (
                            0.25 * (v[v_row + im1] + v[v_row + i] + v[v_row + im1 + nx] + v[v_row + i + nx]),
                            0.25 * (w[w_row + im1] + w[w_row + i] + w[w_row + im1 + nxy] + w[w_row + i + nxy]),
                        )
                    };
                    let back = Vec3::new(i as f32 - ux * dt_inv_dx, jf - vy * dt_inv_dx, kf - wz * dt_inv_dx);
                    nu[uid] = sample(u, fn_u, back, off_u);
                    uid += 1;
                }
            }
        }

        // Axis 1: v-faces at (i + 0.5, j, k + 0.5)
        let off_v = Vec3::new(0.5, 0.0, 0.5);
        let mut vid = 0usize;
        for k in 0..nz {
            let kf = k as f32 + 0.5;
            let u_z = k * u_plane;
            let w_z = k * nxy;
            for j in 0..ny1 {
                let jf = j as f32;
                if j == 0 {
                    let u_cur = u_z;
                    let w_cur = w_z;
                    for i in 0..nx {
                        let ux = 0.5 * (u[u_cur + i] + u[u_cur + i + 1]);
                        let vy = v[vid];
                        let wz = 0.5 * (w[w_cur + i] + w[w_cur + i + nxy]);
                        let back = Vec3::new(i as f32 + 0.5 - ux * dt_inv_dx, jf - vy * dt_inv_dx, kf - wz * dt_inv_dx);
                        nv[vid] = sample(v, fn_v, back, off_v);
                        vid += 1;
                    }
                } else if j == ny {
                    let u_prev = u_z + (j - 1) * nx1;
                    let w_prev = w_z + (j - 1) * nx;
                    for i in 0..nx {
                        let ux = 0.5 * (u[u_prev + i] + u[u_prev + i + 1]);
                        let vy = v[vid];
                        let wz = 0.5 * (w[w_prev + i] + w[w_prev + i + nxy]);
                        let back = Vec3::new(i as f32 + 0.5 - ux * dt_inv_dx, jf - vy * dt_inv_dx, kf - wz * dt_inv_dx);
                        nv[vid] = sample(v, fn_v, back, off_v);
                        vid += 1;
                    }
                } else {
                    let u_prev = u_z + (j - 1) * nx1;
                    let u_cur = u_prev + nx1;
                    let w_prev = w_z + (j - 1) * nx;
                    let w_cur = w_prev + nx;
                    for i in 0..nx {
                        let ux = 0.25 * (u[u_prev + i] + u[u_prev + i + 1] + u[u_cur + i] + u[u_cur + i + 1]);
                        let vy = v[vid];
                        let wz = 0.25 * (w[w_prev + i] + w[w_cur + i] + w[w_prev + i + nxy] + w[w_cur + i + nxy]);
                        let back = Vec3::new(i as f32 + 0.5 - ux * dt_inv_dx, jf - vy * dt_inv_dx, kf - wz * dt_inv_dx);
                        nv[vid] = sample(v, fn_v, back, off_v);
                        vid += 1;
                    }
                }
            }
        }

        // Axis 2: w-faces at (i + 0.5, j + 0.5, k)
        let off_w = Vec3::new(0.5, 0.5, 0.0);
        let mut wid = 0usize;
        for k in 0..=nz {
            let kf = k as f32;
            if k == 0 {
                for j in 0..ny {
                    let jf = j as f32 + 0.5;
                    let u_cur = j * nx1;
                    let v_cur = j * nx;
                    for i in 0..nx {
                        let ux = 0.5 * (u[u_cur + i] + u[u_cur + i + 1]);
                        let vy = 0.5 * (v[v_cur + i] + v[v_cur + i + nx]);
                        let wz = w[wid];
                        let back = Vec3::new(i as f32 + 0.5 - ux * dt_inv_dx, jf - vy * dt_inv_dx, kf - wz * dt_inv_dx);
                        nw[wid] = sample(w, fn_w, back, off_w);
                        wid += 1;
                    }
                }
            } else if k == nz {
                let u_prev_z = (k - 1) * u_plane;
                let v_prev_z = (k - 1) * v_plane;
                for j in 0..ny {
                    let jf = j as f32 + 0.5;
                    let u_prev = u_prev_z + j * nx1;
                    let v_prev = v_prev_z + j * nx;
                    for i in 0..nx {
                        let ux = 0.5 * (u[u_prev + i] + u[u_prev + i + 1]);
                        let vy = 0.5 * (v[v_prev + i] + v[v_prev + i + nx]);
                        let wz = w[wid];
                        let back = Vec3::new(i as f32 + 0.5 - ux * dt_inv_dx, jf - vy * dt_inv_dx, kf - wz * dt_inv_dx);
                        nw[wid] = sample(w, fn_w, back, off_w);
                        wid += 1;
                    }
                }
            } else {
                let u_prev_z = (k - 1) * u_plane;
                let u_cur_z = u_prev_z + u_plane;
                let v_prev_z = (k - 1) * v_plane;
                let v_cur_z = v_prev_z + v_plane;
                for j in 0..ny {
                    let jf = j as f32 + 0.5;
                    let u_prev = u_prev_z + j * nx1;
                    let u_cur = u_cur_z + j * nx1;
                    let v_prev = v_prev_z + j * nx;
                    let v_cur = v_cur_z + j * nx;
                    for i in 0..nx {
                        let ux = 0.25 * (u[u_prev + i] + u[u_prev + i + 1] + u[u_cur + i] + u[u_cur + i + 1]);
                        let vy = 0.25 * (v[v_prev + i] + v[v_prev + i + nx] + v[v_cur + i] + v[v_cur + i + nx]);
                        let wz = w[wid];
                        let back = Vec3::new(i as f32 + 0.5 - ux * dt_inv_dx, jf - vy * dt_inv_dx, kf - wz * dt_inv_dx);
                        nw[wid] = sample(w, fn_w, back, off_w);
                        wid += 1;
                    }
                }
            }
        }

        std::mem::swap(&mut self.st.u, &mut self.sc.nu);
        std::mem::swap(&mut self.st.v, &mut self.sc.nv);
        std::mem::swap(&mut self.st.w, &mut self.sc.nw);
    }

    fn add_cell_force_slice(st: &mut FluidState, n: [usize; 3], f: &[Vec3], dt: f32) {
        let [nx, ny, nz] = n;
        let nxy = nx * ny;
        let nx1 = nx + 1;
        let u_plane = nx1 * ny;
        let v_plane = nx * (ny + 1);
        let half_dt = 0.5 * dt;

        let mut id = 0usize;
        for k in 0..nz {
            let u_z = k * u_plane;
            let v_z = k * v_plane;
            let w_z = k * nxy;
            for j in 0..ny {
                let u_row = u_z + j * nx1;
                let v_row = v_z + j * nx;
                let w_row = w_z + j * nx;
                for i in 0..nx {
                    let a = f[id] * half_dt;
                    id += 1;
                    if a == Vec3::ZERO {
                        continue;
                    }
                    st.u[u_row + i] += a.x;
                    st.u[u_row + i + 1] += a.x;
                    st.v[v_row + i] += a.y;
                    st.v[v_row + i + nx] += a.y;
                    st.w[w_row + i] += a.z;
                    st.w[w_row + i + nxy] += a.z;
                }
            }
        }
    }

    fn forces(&mut self, dt: f32, gravity: Vec3, fields: &super::field::Effectors, t: f32) {
        let [nx, ny, nz] = self.g.n;
        let nxy = nx * ny;
        let cells = nxy * nz;
        self.sc.force.resize(cells, Vec3::ZERO);
        // Buoyancy: smoke and heat rise against gravity.
        let up = -gravity * 0.1;
        let alpha = self.s.alpha;
        let beta = self.s.beta;
        for id in 0..cells {
            if self.solid[id] {
                self.sc.force[id] = Vec3::ZERO;
            } else {
                self.sc.force[id] = up * (alpha * self.st.density[id] + beta * self.st.heat[id]);
            }
        }
        // Vorticity confinement.
        let eps = self.s.vorticity + if self.st.flame.iter().any(|&x| x > 0.0) { self.s.flame_vorticity } else { 0.0 };
        if eps > 0.0 && nx >= 3 && ny >= 3 && nz >= 3 {
            self.sc.vc.resize(cells, Vec3::ZERO);
            let nx1 = nx + 1;
            let u_plane = nx1 * ny;
            let v_plane = nx * (ny + 1);
            let mut id = 0usize;
            for k in 0..nz {
                let u_z = k * u_plane;
                let v_z = k * v_plane;
                let w_z = k * nxy;
                for j in 0..ny {
                    let u_row = u_z + j * nx1;
                    let v_row = v_z + j * nx;
                    let w_row = w_z + j * nx;
                    for i in 0..nx {
                        self.sc.vc[id] = Vec3::new(
                            (self.st.u[u_row + i] + self.st.u[u_row + i + 1]) * 0.5,
                            (self.st.v[v_row + i] + self.st.v[v_row + i + nx]) * 0.5,
                            (self.st.w[w_row + i] + self.st.w[w_row + i + nxy]) * 0.5,
                        );
                        id += 1;
                    }
                }
            }
            self.sc.omega.resize(cells, Vec3::ZERO);
            self.sc.omega.fill(Vec3::ZERO);
            self.sc.omega_mag.resize(cells, 0.0);
            self.sc.omega_mag.fill(0.0);
            let h = 0.5 / self.g.dx;
            let vc = &self.sc.vc;
            for k in 1..nz - 1 {
                let kz = k * nxy;
                for j in 1..ny - 1 {
                    let row = kz + j * nx;
                    for i in 1..nx - 1 {
                        let cid = row + i;
                        let xm = vc[cid - 1];
                        let xp = vc[cid + 1];
                        let ym = vc[cid - nx];
                        let yp = vc[cid + nx];
                        let zm = vc[cid - nxy];
                        let zp = vc[cid + nxy];
                        let om = Vec3::new(
                            (yp.z - ym.z - (zp.y - zm.y)) * h,
                            (zp.x - zm.x - (xp.z - xm.z)) * h,
                            (xp.y - xm.y - (yp.x - ym.x)) * h,
                        );
                        self.sc.omega[cid] = om;
                        self.sc.omega_mag[cid] = om.length();
                    }
                }
            }
            let scale = eps * self.g.dx * 2.0;
            let om_mag = &self.sc.omega_mag;
            let omega = &self.sc.omega;
            for k in 1..nz - 1 {
                let kz = k * nxy;
                for j in 1..ny - 1 {
                    let row = kz + j * nx;
                    for i in 1..nx - 1 {
                        let cid = row + i;
                        let grad = Vec3::new(
                            om_mag[cid + 1] - om_mag[cid - 1],
                            om_mag[cid + nx] - om_mag[cid - nx],
                            om_mag[cid + nxy] - om_mag[cid - nxy],
                        );
                        let l = grad.length();
                        if l < 1e-9 {
                            continue;
                        }
                        self.sc.force[cid] += (grad / l).cross(omega[cid]) * scale;
                    }
                }
            }
        }
        // Force fields.
        if !fields.is_empty() {
            let mut id = 0usize;
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        if self.st.density[id] > 1e-4 || self.st.heat[id].abs() > 1e-4 {
                            let df = fields.force(self.g.center(i, j, k), self.cell_vel(i, j, k), t);
                            self.sc.force[id] += df;
                        }
                        id += 1;
                    }
                }
            }
        }
        Self::add_cell_force_slice(&mut self.st, self.g.n, &self.sc.force, dt);
    }

    fn enforce_solid(&mut self) {
        let [nx, ny, nz] = self.g.n;
        let nxy = nx * ny;
        let nx1 = nx + 1;
        let ny1 = ny + 1;
        let border = self.s.use_collision_border;
        if !self.sc.any_solid {
            if !border {
                return;
            }
            let u_plane = nx1 * ny;
            for k in 0..nz {
                let u_z = k * u_plane;
                for j in 0..ny {
                    let r = u_z + j * nx1;
                    self.st.u[r] = 0.0;
                    self.st.u[r + nx] = 0.0;
                }
            }
            let v_plane = nx * ny1;
            for k in 0..nz {
                let v_z = k * v_plane;
                self.st.v[v_z..v_z + nx].fill(0.0);
                let top = v_z + ny * nx;
                self.st.v[top..top + nx].fill(0.0);
            }
            self.st.w[0..nxy].fill(0.0);
            let w_top = nz * nxy;
            self.st.w[w_top..w_top + nxy].fill(0.0);
            return;
        }
        let u_plane = nx1 * ny;
        let v_plane = nx * ny1;
        for k in 0..nz {
            let z_cell = k * nxy;
            let u_z = k * u_plane;
            for j in 0..ny {
                let c_row = z_cell + j * nx;
                let u_row = u_z + j * nx1;
                if border || self.solid[c_row] {
                    self.st.u[u_row] = 0.0;
                }
                for i in 1..nx {
                    if self.solid[c_row + i - 1] || self.solid[c_row + i] {
                        self.st.u[u_row + i] = 0.0;
                    }
                }
                if border || self.solid[c_row + nx - 1] {
                    self.st.u[u_row + nx] = 0.0;
                }
            }
        }
        for k in 0..nz {
            let z_cell = k * nxy;
            let v_z = k * v_plane;
            for i in 0..nx {
                if border || self.solid[z_cell + i] {
                    self.st.v[v_z + i] = 0.0;
                }
            }
            for j in 1..ny {
                let c_prev = z_cell + (j - 1) * nx;
                let c_cur = c_prev + nx;
                let v_row = v_z + j * nx;
                for i in 0..nx {
                    if self.solid[c_prev + i] || self.solid[c_cur + i] {
                        self.st.v[v_row + i] = 0.0;
                    }
                }
            }
            let c_last = z_cell + (ny - 1) * nx;
            let v_last = v_z + ny * nx;
            for i in 0..nx {
                if border || self.solid[c_last + i] {
                    self.st.v[v_last + i] = 0.0;
                }
            }
        }
        for j in 0..ny {
            let row = j * nx;
            for i in 0..nx {
                if border || self.solid[row + i] {
                    self.st.w[row + i] = 0.0;
                }
            }
        }
        for k in 1..nz {
            let c_prev = (k - 1) * nxy;
            let c_cur = c_prev + nxy;
            for idx in 0..nxy {
                if self.solid[c_prev + idx] || self.solid[c_cur + idx] {
                    self.st.w[c_cur + idx] = 0.0;
                }
            }
        }
        let c_last_z = (nz - 1) * nxy;
        let w_last_z = nz * nxy;
        for idx in 0..nxy {
            if border || self.solid[c_last_z + idx] {
                self.st.w[w_last_z + idx] = 0.0;
            }
        }
    }

    /// Make the velocity divergence-free.
    fn project(&mut self) {
        self.enforce_solid();
        let [nx, ny, nz] = self.g.n;
        let nxy = nx * ny;
        let cells = nxy * nz;
        let nx1 = nx + 1;
        let ny1 = ny + 1;
        let u_plane = nx1 * ny;
        let v_plane = nx * ny1;
        let dx = self.g.dx;
        let inv_dx = 1.0 / dx;
        let border = self.s.use_collision_border;

        // Build RHS directly into r; track mean over fluid cells for closed borders.
        let mut r_sum = 0.0f64;
        {
            let u = &self.st.u;
            let v = &self.st.v;
            let w = &self.st.w;
            let solid = &self.solid;
            let diag = &self.sc.diag;
            let r = &mut self.sc.r;
            let mut id = 0usize;
            for k in 0..nz {
                let u_z = k * u_plane;
                let v_z = k * v_plane;
                let w_z = k * nxy;
                for j in 0..ny {
                    let u_row = u_z + j * nx1;
                    let v_row = v_z + j * nx;
                    let w_row = w_z + j * nx;
                    for i in 0..nx {
                        if solid[id] {
                            r[id] = 0.0;
                        } else {
                            let div = (u[u_row + i + 1] - u[u_row + i]) + (v[v_row + i + nx] - v[v_row + i]) + (w[w_row + i + nxy] - w[w_row + i]);
                            let rhs = -div * dx;
                            r[id] = rhs;
                            if border && diag[id] > 0.0 {
                                r_sum += rhs as f64;
                            }
                        }
                        id += 1;
                    }
                }
            }
        }

        // Closed domains: remove the mean so the system is consistent.
        if border && self.sc.fluid_count > 0 {
            let mean = (r_sum / self.sc.fluid_count as f64) as f32;
            let diag = &self.sc.diag;
            let r = &mut self.sc.r;
            for id in 0..cells {
                if diag[id] > 0.0 {
                    r[id] -= mean;
                }
            }
        }

        // Conjugate gradients with a Jacobi preconditioner (reusing scratch, 6-bit neighbor mask).
        let diag = &self.sc.diag;
        let inv_diag = &self.sc.inv_diag;
        let mask = &self.sc.mask;
        let row_all_open = &self.sc.row_all_open;
        let x = &mut self.sc.x;
        let r = &mut self.sc.r;
        let p = &mut self.sc.p;
        let ap = &mut self.sc.ap;

        x.fill(0.0);
        let mut rz = 0.0f64;
        let mut r0_sq = 0.0f64;
        for i in 0..cells {
            let ri = r[i];
            let zi = ri * inv_diag[i];
            p[i] = zi;
            let r64 = ri as f64;
            rz += r64 * zi as f64;
            r0_sq += r64 * r64;
        }
        let r0 = r0_sq.sqrt();
        if r0 > 1e-12 {
            let tol_sq = (1e-5 * r0) * (1e-5 * r0);
            let use_row_fast = nx >= 3 && ny >= 3 && nz >= 3;
            for _ in 0..300 {
                // Pass 1: SpMV ap = A * p fused with pap = dot(p, ap)
                let mut pap = 0.0f64;
                if use_row_fast {
                    let apply_masked = |id: usize, p: &[f32], diag: &[f32], mask: &[u8]| -> f32 {
                        let m = mask[id];
                        if m == 0x3F {
                            return 6.0 * p[id] - p[id - 1] - p[id + 1] - p[id - nx] - p[id + nx] - p[id - nxy] - p[id + nxy];
                        }
                        let d = diag[id];
                        if d == 0.0 {
                            return 0.0;
                        }
                        let mut s = d * p[id];
                        if (m & 1) != 0 {
                            s -= p[id - 1];
                        }
                        if (m & 2) != 0 {
                            s -= p[id + 1];
                        }
                        if (m & 4) != 0 {
                            s -= p[id - nx];
                        }
                        if (m & 8) != 0 {
                            s -= p[id + nx];
                        }
                        if (m & 16) != 0 {
                            s -= p[id - nxy];
                        }
                        if (m & 32) != 0 {
                            s -= p[id + nxy];
                        }
                        s
                    };
                    // k == 0 face
                    for id in 0..nxy {
                        let s = apply_masked(id, p, diag, mask);
                        ap[id] = s;
                        pap += p[id] as f64 * s as f64;
                    }
                    // Interior k slices
                    let inner_len = nx - 2;
                    for k in 1..nz - 1 {
                        let kz = k * nxy;
                        // j == 0 edge
                        for id in kz..kz + nx {
                            let s = apply_masked(id, p, diag, mask);
                            ap[id] = s;
                            pap += p[id] as f64 * s as f64;
                        }
                        // Interior j rows
                        for j in 1..ny - 1 {
                            let base = kz + j * nx;
                            // i == 0
                            let s0 = apply_masked(base, p, diag, mask);
                            ap[base] = s0;
                            pap += p[base] as f64 * s0 as f64;
                            if row_all_open[k * ny + j] {
                                // Branchless SIMD interior i in 1..nx-1
                                let pc = &p[base + 1..base + 1 + inner_len];
                                let pxm = &p[base..base + inner_len];
                                let pxp = &p[base + 2..base + 2 + inner_len];
                                let pym = &p[base + 1 - nx..base + 1 - nx + inner_len];
                                let pyp = &p[base + 1 + nx..base + 1 + nx + inner_len];
                                let pzm = &p[base + 1 - nxy..base + 1 - nxy + inner_len];
                                let pzp = &p[base + 1 + nxy..base + 1 + nxy + inner_len];
                                let apc = &mut ap[base + 1..base + 1 + inner_len];
                                for ii in 0..inner_len {
                                    let s = 6.0 * pc[ii] - pxm[ii] - pxp[ii] - pym[ii] - pyp[ii] - pzm[ii] - pzp[ii];
                                    apc[ii] = s;
                                    pap += pc[ii] as f64 * s as f64;
                                }
                            } else {
                                for id in base + 1..base + nx - 1 {
                                    let s = apply_masked(id, p, diag, mask);
                                    ap[id] = s;
                                    pap += p[id] as f64 * s as f64;
                                }
                            }
                            // i == nx - 1
                            let last = base + nx - 1;
                            let sl = apply_masked(last, p, diag, mask);
                            ap[last] = sl;
                            pap += p[last] as f64 * sl as f64;
                        }
                        // j == ny - 1 edge
                        let top = kz + (ny - 1) * nx;
                        for id in top..top + nx {
                            let s = apply_masked(id, p, diag, mask);
                            ap[id] = s;
                            pap += p[id] as f64 * s as f64;
                        }
                    }
                    // k == nz - 1 face
                    let last_z = (nz - 1) * nxy;
                    for id in last_z..cells {
                        let s = apply_masked(id, p, diag, mask);
                        ap[id] = s;
                        pap += p[id] as f64 * s as f64;
                    }
                } else {
                    for id in 0..cells {
                        let m = mask[id];
                        let s = if m == 0x3F {
                            6.0 * p[id] - p[id - 1] - p[id + 1] - p[id - nx] - p[id + nx] - p[id - nxy] - p[id + nxy]
                        } else if diag[id] == 0.0 {
                            0.0
                        } else {
                            let mut s = diag[id] * p[id];
                            if (m & 1) != 0 {
                                s -= p[id - 1];
                            }
                            if (m & 2) != 0 {
                                s -= p[id + 1];
                            }
                            if (m & 4) != 0 {
                                s -= p[id - nx];
                            }
                            if (m & 8) != 0 {
                                s -= p[id + nx];
                            }
                            if (m & 16) != 0 {
                                s -= p[id - nxy];
                            }
                            if (m & 32) != 0 {
                                s -= p[id + nxy];
                            }
                            s
                        };
                        ap[id] = s;
                        pap += p[id] as f64 * s as f64;
                    }
                }
                if pap.abs() < 1e-30 {
                    break;
                }
                let alpha = (rz / pap) as f32;
                // Pass 2: update x and r, compute rn2 and rz2 in one sweep
                let mut rn_sq = 0.0f64;
                let mut rz_next = 0.0f64;
                for i in 0..cells {
                    x[i] += alpha * p[i];
                    let ri = r[i] - alpha * ap[i];
                    r[i] = ri;
                    let r64 = ri as f64;
                    rn_sq += r64 * r64;
                    rz_next += r64 * (ri * inv_diag[i]) as f64;
                }
                if rn_sq < tol_sq || rz.abs() < 1e-30 {
                    break;
                }
                let beta = (rz_next / rz) as f32;
                rz = rz_next;
                // Pass 3: update search direction p = inv_diag * r + beta * p
                for i in 0..cells {
                    p[i] = r[i] * inv_diag[i] + beta * p[i];
                }
            }
        }

        // Subtract the pressure gradient.
        {
            let x = &self.sc.x;
            let solid = &self.solid;
            let u = &mut self.st.u;
            let v = &mut self.st.v;
            let w = &mut self.st.w;
            let mut id = 0usize;
            for k in 0..nz {
                let u_z = k * u_plane;
                let v_z = k * v_plane;
                let w_z = k * nxy;
                for j in 0..ny {
                    let u_row = u_z + j * nx1;
                    let v_row = v_z + j * nx;
                    let w_row = w_z + j * nx;
                    for i in 0..nx {
                        if solid[id] {
                            id += 1;
                            continue;
                        }
                        let xi = x[id];
                        if i + 1 < nx && !solid[id + 1] {
                            u[u_row + i + 1] -= (x[id + 1] - xi) * inv_dx;
                        } else if i + 1 == nx && !border {
                            u[u_row + i + 1] += xi * inv_dx;
                        }
                        if i == 0 && !border {
                            u[u_row] -= xi * inv_dx;
                        }
                        if j + 1 < ny && !solid[id + nx] {
                            v[v_row + i + nx] -= (x[id + nx] - xi) * inv_dx;
                        } else if j + 1 == ny && !border {
                            v[v_row + i + nx] += xi * inv_dx;
                        }
                        if j == 0 && !border {
                            v[v_row + i] -= xi * inv_dx;
                        }
                        if k + 1 < nz && !solid[id + nxy] {
                            w[w_row + i + nxy] -= (x[id + nxy] - xi) * inv_dx;
                        } else if k + 1 == nz && !border {
                            w[w_row + i + nxy] += xi * inv_dx;
                        }
                        if k == 0 && !border {
                            w[w_row + i] -= xi * inv_dx;
                        }
                        id += 1;
                    }
                }
            }
        }
        self.enforce_solid();
    }

    /// Largest divergence magnitude (tests).
    fn max_divergence(&self) -> f32 {
        let [nx, ny, nz] = self.g.n;
        let nxy = nx * ny;
        let nx1 = nx + 1;
        let u_plane = nx1 * ny;
        let v_plane = nx * (ny + 1);
        let mut m = 0.0f32;
        let mut id = 0usize;
        for k in 0..nz {
            let u_z = k * u_plane;
            let v_z = k * v_plane;
            let w_z = k * nxy;
            for j in 0..ny {
                let u_row = u_z + j * nx1;
                let v_row = v_z + j * nx;
                let w_row = w_z + j * nx;
                for i in 0..nx {
                    if !self.solid[id] {
                        let d = (self.st.u[u_row + i + 1] - self.st.u[u_row + i]) + (self.st.v[v_row + i + nx] - self.st.v[v_row + i]) + (self.st.w[w_row + i + nxy] - self.st.w[w_row + i]);
                        m = m.max(d.abs());
                    }
                    id += 1;
                }
            }
        }
        m / self.g.dx
    }
}

/// A mesh rasterised onto the grid: per cell 0 (outside), 1 (surface band)
/// or `volume` (inside).
pub(super) fn rasterize(g: &Grid, mesh: &TriMesh, band: f32, volume: f32, plane: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; g.cells()];
    let b = mesh.bounds();
    if b.is_empty() {
        return out;
    }
    let inv_dx = 1.0 / g.dx;
    let lo = |x: f32, a: usize| (((x - band - g.min[a]) * inv_dx).floor().max(0.0) as usize).min(g.n[a]);
    let hi = |x: f32, a: usize| (((x + band - g.min[a]) * inv_dx).ceil().max(0.0) as usize).min(g.n[a]);
    let (k0, k1) = (lo(b.min.z, 2), hi(b.max.z, 2));
    let (j0, j1) = (lo(b.min.y, 1), hi(b.max.y, 1));
    let (i0, i1) = (lo(b.min.x, 0), hi(b.max.x, 0));
    if i0 >= i1 || j0 >= j1 || k0 >= k1 {
        return out;
    }

    struct RayTri {
        a: Vec3,
        e1: Vec3,
        e2: Vec3,
        h: Vec3,
        inv_det: f32,
        x_hi: f32,
        y_lo: f32,
        y_hi: f32,
        z_lo: f32,
        z_hi: f32,
    }

    let d = Vec3::new(1.0, 0.000_37, 0.000_19);
    let need_inside = !plane && volume > 0.0;
    let ray_tris: Vec<RayTri> = if need_inside {
        let max_t = (b.max.x - b.min.x) + 2.0 * band + g.dx;
        let dy_pad = max_t * 0.000_38;
        let dz_pad = max_t * 0.000_20;
        (0..mesh.tris.len())
            .filter_map(|t| {
                let [a, bb, c] = mesh.tri(t);
                let e1 = bb - a;
                let e2 = c - a;
                let h = d.cross(e2);
                let det = e1.dot(h);
                if det.abs() < 1e-12 {
                    return None;
                }
                let x_hi = a.x.max(bb.x).max(c.x);
                let y_min = a.y.min(bb.y).min(c.y);
                let y_hi = a.y.max(bb.y).max(c.y);
                let z_min = a.z.min(bb.z).min(c.z);
                let z_hi = a.z.max(bb.z).max(c.z);
                Some(RayTri {
                    a,
                    e1,
                    e2,
                    h,
                    inv_det: 1.0 / det,
                    x_hi,
                    y_lo: y_min - dy_pad,
                    y_hi,
                    z_lo: z_min - dz_pad,
                    z_hi,
                })
            })
            .collect()
    } else {
        Vec::new()
    };

    let band_sq = band * band;
    let band_v = Vec3::splat(band);
    let mut scratch = Vec::new();
    let [nx, ny, _] = g.n;
    let nxy = nx * ny;
    for k in k0..k1 {
        let pz = g.min.z + (k as f32 + 0.5) * g.dx;
        let kz = k * nxy;
        for j in j0..j1 {
            let py = g.min.y + (j as f32 + 0.5) * g.dx;
            let row = kz + j * nx;
            for i in i0..i1 {
                let p = Vec3::new(g.min.x + (i as f32 + 0.5) * g.dx, py, pz);
                // Surface band.
                scratch.clear();
                mesh.query(&Aabb { min: p - band_v, max: p + band_v }, &mut scratch);
                let near = scratch.iter().any(|&t| {
                    let [a, bb, c] = mesh.tri(t);
                    (super::collision::closest_on_triangle(p, a, bb, c) - p).length_squared() <= band_sq
                });
                let mut val = if near { 1.0f32 } else { 0.0 };
                if need_inside && !near {
                    // Inside test by parity along +X.
                    let mut hits = 0usize;
                    for rt in &ray_tris {
                        if p.x > rt.x_hi || p.y > rt.y_hi || p.z > rt.z_hi || p.y < rt.y_lo || p.z < rt.z_lo {
                            continue;
                        }
                        let s = p - rt.a;
                        let u = s.dot(rt.h) * rt.inv_det;
                        if !(0.0..=1.0).contains(&u) {
                            continue;
                        }
                        let q = s.cross(rt.e1);
                        let v = d.dot(q) * rt.inv_det;
                        if v < 0.0 || u + v > 1.0 {
                            continue;
                        }
                        if rt.e2.dot(q) * rt.inv_det > 0.0 {
                            hits += 1;
                        }
                    }
                    if hits & 1 == 1 {
                        val = val.max(volume);
                    }
                }
                out[row + i] = val;
            }
        }
    }
    out
}

pub(super) fn world_trimesh(scene: &Scene, i: usize) -> Option<TriMesh> {
    let (m, _) = scene.world_mesh(i)?;
    let tris: Vec<[u32; 3]> = m.triangulate().iter().map(|t| t.verts).collect();
    if tris.is_empty() {
        return None;
    }
    Some(TriMesh::new(m.positions, tris))
}

/// An empty domain at the start frame.
pub fn initial(scene: &Scene, obj: usize, s: &FluidSettings) -> Option<FluidFrame> {
    let g = domain_grid(scene, obj, s)?;
    let c = g.cells();
    let st = FluidState {
        density: vec![0.0; c],
        heat: vec![0.0; c],
        fuel: vec![0.0; c],
        flame: vec![0.0; c],
        u: vec![0.0; (g.n[0] + 1) * g.n[1] * g.n[2]],
        v: vec![0.0; g.n[0] * (g.n[1] + 1) * g.n[2]],
        w: vec![0.0; g.n[0] * g.n[1] * (g.n[2] + 1)],
    };
    let mut f = FluidFrame { res: g.n, min: g.min, dx: g.dx, density: Arc::new(st.density.clone()), flame: None, state: Some(Box::new(st)) };
    // Emit at the start frame too (Geometry flows only emit here).
    f = step_inner(scene, obj, s, &f, true)?;
    Some(f)
}

/// Advance a domain one frame.
pub fn step(scene: &Scene, obj: usize, s: &FluidSettings, prev: &FluidFrame) -> Option<FluidFrame> {
    step_inner(scene, obj, s, prev, false)
}

fn step_inner(scene: &Scene, obj: usize, s: &FluidSettings, prev: &FluidFrame, first: bool) -> Option<FluidFrame> {
    let st = prev.state.as_ref()?.as_ref().clone();
    let g = Grid { n: prev.res, min: prev.min, dx: prev.dx };
    let cells = g.cells();
    let mut solid = vec![false; cells];
    // Obstacles.
    for (i, o) in scene.objects.iter().enumerate() {
        for m in &o.modifiers {
            if let Modifier::Physics(PhysicsModifier::Fluid(f)) = m {
                if f.fluid_type == FluidType::Effector && f.use_effector && i != obj {
                    if let Some(tm) = world_trimesh(scene, i) {
                        let mask = rasterize(&g, &tm, (f.effector_surface_distance * g.dx).max(g.dx * 0.5), 1.0, f.use_plane_init);
                        for (sd, &mk) in solid.iter_mut().zip(&mask) {
                            if mk > 0.0 {
                                *sd = true;
                            }
                        }
                    }
                }
            }
        }
    }
    let sc = SolverScratch::new(&g, &solid, s.use_collision_border);
    let mut solver = Solver { g, st, solid, s, sc };
    // Flows (rasterised once per frame).
    struct Src {
        mask: Vec<f32>,
        s: FluidSettings,
        vel: Vec3,
    }
    let mut srcs = Vec::new();
    for (i, o) in scene.objects.iter().enumerate() {
        for m in &o.modifiers {
            if let Modifier::Physics(PhysicsModifier::Fluid(f)) = m {
                if f.fluid_type != FluidType::Flow || !f.use_flow || i == obj || f.flow_type == FlowType::Liquid {
                    continue;
                }
                if f.flow_behavior == FlowBehavior::Geometry && !first {
                    continue;
                }
                let Some(tm) = world_trimesh(scene, i) else { continue };
                let band = (f.surface_distance * solver.g.dx).max(solver.g.dx * 0.5);
                let mask = rasterize(&solver.g, &tm, band, f.volume_density, f.use_plane_init);
                let vel = Vec3::from_array(f.velocity_coord);
                srcs.push(Src { mask, s: (**f).clone(), vel });
            }
        }
    }
    let gs = &scene.physics.gravity;
    let gravity = if gs.use_gravity { Vec3::from_array(gs.gravity) * s.effector_weights.gravity } else { Vec3::ZERO };
    let fields = super::field::Effectors::collect(scene, Some(obj), &s.effector_weights);
    let dt_frame = s.time_scale / scene.fps.max(1e-3);
    let steps = if first {
        0
    } else if s.use_adaptive_timesteps {
        let need = (solver.max_speed() * dt_frame / (s.cfl_condition.max(0.1) * solver.g.dx)).ceil() as i32;
        {
            // Minimum and Maximum are edited separately: order them first.
            let (lo, hi) = (s.timesteps_min.max(1), s.timesteps_max.max(1));
            need.clamp(lo.min(hi), lo.max(hi)) as usize
        }
    } else {
        s.timesteps_min.max(1) as usize
    };
    let emit = |solver: &mut Solver, srcs: &[Src]| {
        for src in srcs {
            let f = &src.s;
            for id in 0..cells {
                let m = src.mask[id];
                if m <= 0.0 || solver.solid[id] {
                    continue;
                }
                match f.flow_behavior {
                    FlowBehavior::Outflow => {
                        solver.st.density[id] = 0.0;
                        solver.st.heat[id] = 0.0;
                        solver.st.fuel[id] = 0.0;
                        solver.st.flame[id] = 0.0;
                    }
                    _ => {
                        if matches!(f.flow_type, FlowType::Smoke | FlowType::Both) {
                            solver.st.density[id] = solver.st.density[id].max(f.density * m);
                        }
                        if matches!(f.flow_type, FlowType::Fire | FlowType::Both) {
                            solver.st.fuel[id] = solver.st.fuel[id].max(f.fuel_amount * m);
                        }
                        if f.temperature > 0.0 {
                            solver.st.heat[id] = solver.st.heat[id].max(f.temperature * m);
                        } else {
                            solver.st.heat[id] = solver.st.heat[id].min(f.temperature * m);
                        }
                    }
                }
            }
            if f.use_initial_velocity && src.vel != Vec3::ZERO {
                solver.sc.force.resize(cells, Vec3::ZERO);
                let v_init = src.vel * f.velocity_factor;
                for id in 0..cells {
                    solver.sc.force[id] = if src.mask[id] > 0.0 { v_init } else { Vec3::ZERO };
                }
                // Set (not add) the initial velocity: a one-step impulse towards it.
                Solver::add_cell_force_slice(&mut solver.st, solver.g.n, &solver.sc.force, 1.0 / steps.max(1) as f32);
            }
        }
    };
    if first {
        emit(&mut solver, &srcs);
    }
    let dt = if steps > 0 { dt_frame / steps as f32 } else { 0.0 };
    for _ in 0..steps {
        emit(&mut solver, &srcs);
        solver.forces(dt, gravity, &fields, scene.frame_current as f32);
        solver.project();
        solver.advect_velocity(dt);
        solver.project();
        let has_fire = solver.st.fuel.iter().any(|&x| x > 0.0) || solver.st.flame.iter().any(|&x| x > 0.0);
        solver.advect_scalars(dt, has_fire);
        if has_fire {
            // Burning: fuel turns into flame, heat and smoke.
            let burn_k = (s.burning_rate * dt * 4.0).min(1.0);
            let inv_dt_q = 0.25 / dt.max(1e-6);
            let max_temp = s.flame_max_temp;
            let smoke_k = s.flame_smoke * 0.25;
            for id in 0..cells {
                let burn = solver.st.fuel[id] * burn_k;
                solver.st.fuel[id] -= burn;
                solver.st.flame[id] = (solver.st.flame[id] * 0.5 + burn * inv_dt_q).min(1.0);
                solver.st.heat[id] += burn * max_temp;
                solver.st.density[id] += burn * smoke_k;
            }
        }
    }
    if !first && s.use_dissolve_smoke && s.dissolve_speed > 0.0 {
        let k = 1.0 / s.dissolve_speed;
        if s.use_dissolve_smoke_log {
            let keep = 1.0 - k;
            for d in solver.st.density.iter_mut() {
                *d *= keep;
            }
        } else {
            for d in solver.st.density.iter_mut() {
                *d = (*d - k).max(0.0);
            }
        }
    }
    if solver.sc.any_solid {
        for (d, &sd) in solver.st.density.iter_mut().zip(&solver.solid) {
            if sd {
                *d = 0.0;
            }
        }
    }
    let flame = solver.st.flame.iter().any(|&x| x > 0.0).then(|| Arc::new(solver.st.flame.clone()));
    let st = solver.st;
    Some(FluidFrame { res: prev.res, min: prev.min, dx: prev.dx, density: Arc::new(st.density.clone()), flame, state: Some(Box::new(st)) })
}

/// The divergence left after projection, for tests.
pub fn test_divergence(f: &FluidFrame, s: &FluidSettings) -> f32 {
    let Some(st) = &f.state else { return 0.0 };
    let g = Grid { n: f.res, min: f.min, dx: f.dx };
    let cells = g.cells();
    let solid = vec![false; cells];
    let sc = SolverScratch::new(&g, &solid, s.use_collision_border);
    let solver = Solver { g, st: (**st).clone(), solid, s, sc };
    solver.max_divergence()
}

/// A frame for the cache: drop the full state.
pub fn display_copy(f: &FluidFrame) -> FluidFrame {
    FluidFrame { res: f.res, min: f.min, dx: f.dx, density: f.density.clone(), flame: f.flame.clone(), state: None }
}

/// Domain's smoke colour for rendering: the colour of its flows.
pub fn smoke_color(scene: &Scene) -> Vec3 {
    for o in &scene.objects {
        for m in &o.modifiers {
            if let Modifier::Physics(PhysicsModifier::Fluid(f)) = m {
                if f.fluid_type == FluidType::Flow {
                    return Vec3::from_array(f.smoke_color);
                }
            }
        }
    }
    Vec3::splat(0.7)
}
