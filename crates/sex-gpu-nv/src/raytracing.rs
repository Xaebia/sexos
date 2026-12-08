// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Ampere GA104 Hardware Ray Tracing (`VK_KHR_ray_tracing_pipeline`, 2nd-Gen
//! RT Core BVH Builder, BLAS/TLAS, Shader Binding Table, and `vkCmdTraceRaysKHR`
//! dispatch encoder, `no_std` + `alloc`).
//!
//! Targets the RTX 3070 Laptop GPU (GA104, 40 2nd-gen RT Cores) on SexOS:
//! - 64-byte cacheline-aligned [`BvhNode`] with AABB bounds, child indices/GPU
//!   VAs, and leaf primitive/instance ranges.
//! - Surface Area Heuristic (SAH) binned BVH construction for triangle meshes
//!   ([`BvhBuilder::build_blas`]) and instanced scenes ([`TlasBuilder::build_tlas`])
//!   supporting 3×4 affine instance transforms, 8-bit visibility masks, and
//!   per-instance SBT hit-group record offsets.
//! - Direct GDDR6 residency allocation via [`VramAllocator`] with 256-byte
//!   aligned [`AccelerationStructure`] metadata and automatic `free_owner`
//!   reclamation on client exit or crash.
//! - Pure `no_std` software-verified ray-BVH intersection reference
//!   ([`trace_ray`] / [`trace_ray_blas`]) validating geometric correctness of
//!   every built BLAS and TLAS.
//! - GA104 Shader Binding Table ([`SbtLayout`]) enforcing
//!   `shaderGroupHandleSize = 32`, `shaderGroupBaseAlignment = 64`, and
//!   `maxRayRecursionDepth = 31`, plus [`TraceRaysDispatch`] encoding
//!   `AMPERE_COMPUTE_B` (`0xC7C0`) method streams for zero-syscall [`UserdRing`]
//!   submission.

extern crate alloc;

use alloc::vec::Vec;
use core::mem::{align_of, size_of};

use sex_satin::push as satin_push;

use crate::userd_ring::{DoorbellCommit, DoorbellTransport, GpEntry, RingError, UserdRing};
use crate::vram_alloc::{VramAlloc, VramAllocator, VramError};

/// Ampere GA104 compute + 2nd-gen RT Core dispatch class (`clc7c0.h`).
pub const AMPERE_COMPUTE_B: u32 = satin_push::AMPERE_COMPUTE_B;
/// Default compute subchannel for `AMPERE_COMPUTE_B` (`0xC7C0`).
pub const RT_COMPUTE_SUBCH: u32 = satin_push::SUBC_COMPUTE;

/// Cacheline size and required alignment of one [`BvhNode`] (64 bytes).
pub const BVH_NODE_BYTES: usize = 64;
/// Required GDDR6 base alignment for GA104 acceleration structures (256 bytes).
pub const AS_VRAM_ALIGN: u64 = 256;
/// Header size reserved at the start of every resident [`AccelerationStructure`] (256 bytes).
pub const AS_HEADER_BYTES: u64 = 256;

/// `VkPhysicalDeviceRayTracingPipelinePropertiesKHR::shaderGroupHandleSize` on GA104.
pub const SHADER_GROUP_HANDLE_SIZE: u32 = 32;
/// `VkPhysicalDeviceRayTracingPipelinePropertiesKHR::shaderGroupHandleAlignment` on GA104.
pub const SHADER_GROUP_HANDLE_ALIGNMENT: u32 = 32;
/// `VkPhysicalDeviceRayTracingPipelinePropertiesKHR::shaderGroupBaseAlignment` on GA104.
pub const SHADER_GROUP_BASE_ALIGNMENT: u32 = 64;
/// `VkPhysicalDeviceRayTracingPipelinePropertiesKHR::maxRayRecursionDepth` on GA104.
pub const MAX_RAY_RECURSION_DEPTH: u32 = 31;
/// `VkPhysicalDeviceRayTracingPipelinePropertiesKHR::maxRayDispatchInvocationCount`.
pub const MAX_RAY_DISPATCH_INVOCATIONS: u64 = 1u64 << 30;
/// Exclusive 40-bit GPU virtual address upper bound for GA104 RT / compute buffers.
pub const RT_VA_LIMIT: u64 = 1u64 << 40;
/// Required 256-byte alignment for `AMPERE_COMPUTE_B` QMD (`SEND_PCAS_A` = `va >> 8`).
pub const QMD_ALIGN: u64 = 256;

/// [`BvhNode::flags`] bit indicating a leaf node.
pub const BVH_NODE_FLAG_LEAF: u8 = 1 << 0;
/// [`BvhNode::flags`] bit indicating a top-level (TLAS) node.
pub const BVH_NODE_FLAG_TLAS: u8 = 1 << 1;

/// [`Ray::flags`]: default traversal behavior.
pub const RAY_FLAG_NONE: u32 = 0;
/// [`Ray::flags`]: stop traversal as soon as any valid hit is found (shadow rays).
pub const RAY_FLAG_TERMINATE_ON_FIRST_HIT: u32 = 1 << 2;
/// [`Ray::flags`]: cull back-facing triangles.
pub const RAY_FLAG_CULL_BACK_FACING: u32 = 1 << 4;
/// [`Ray::flags`]: cull front-facing triangles.
pub const RAY_FLAG_CULL_FRONT_FACING: u32 = 1 << 5;

/// [`TlasInstance::flags`]: disable front/back face culling for this instance.
pub const INSTANCE_FLAG_TRIANGLE_FACING_CULL_DISABLE: u8 = 1 << 0;
/// [`TlasInstance::flags`]: flip triangle winding order for front/back determination.
pub const INSTANCE_FLAG_TRIANGLE_FLIP_FACING: u8 = 1 << 1;
/// [`TlasInstance::flags`]: treat all geometry in this instance as opaque.
pub const INSTANCE_FLAG_FORCE_OPAQUE: u8 = 1 << 2;

/// Maximum iterative traversal stack depth (sufficient for balanced and deep trees).
const MAX_TRAVERSAL_STACK: usize = 64;
/// Number of 32-bit words in the inline [`RtLaunchParams`] constant upload (96 bytes).
pub const RT_LAUNCH_PARAMS_DWORDS: usize = 24;

/// `AMPERE_COMPUTE_B` (`0xC7C0`) method byte offsets re-exported for RT dispatch.
pub mod methods {
    pub use sex_satin::push::method::{
        INVALIDATE_SHADER_CACHES_NO_WFI, INVALIDATE_SKED_CACHES, LAUNCH_DMA, LINE_COUNT,
        LINE_LENGTH_IN, LOAD_INLINE_DATA, OFFSET_OUT, OFFSET_OUT_UPPER, SEND_PCAS_A,
        SEND_SIGNALING_PCAS2_B, SET_OBJECT, SET_REPORT_SEMAPHORE_A, SET_REPORT_SEMAPHORE_B,
        SET_REPORT_SEMAPHORE_C, SET_REPORT_SEMAPHORE_D,
    };
}

/// Encode an `AMPERE_CHANNEL_GPFIFO_A` incrementing method header (`DMA_SEC_OP_INC_METHOD`).
#[inline]
pub const fn method_inc(subch: u32, method: u32, count: u32) -> u32 {
    (1u32 << 29) | (count << 16) | (subch << 13) | (method >> 2)
}

/// Encode an `AMPERE_CHANNEL_GPFIFO_A` non-incrementing method header (`DMA_SEC_OP_NON_INC_METHOD`).
#[inline]
pub const fn method_non_inc(subch: u32, method: u32, count: u32) -> u32 {
    (3u32 << 29) | (count << 16) | (subch << 13) | (method >> 2)
}

/// Errors returned by GA104 ray tracing builders, SBT validation, and dispatch encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RtError {
    /// BLAS build attempted with zero triangles.
    EmptyGeometry,
    /// TLAS build attempted with zero instances.
    EmptyInstances,
    /// Instance references a BLAS index out of bounds of the supplied BLAS table.
    InvalidInstanceBlas { instance_index: usize, blas_index: usize },
    /// Instance 3×4 affine transform has a singular (non-invertible) 3×3 linear part.
    SingularTransform { instance_index: usize },
    /// Shader Binding Table region violates GA104 / `VK_KHR_ray_tracing_pipeline` rules.
    InvalidSbtRegion {
        region: &'static str,
        reason: &'static str,
    },
    /// Requested ray recursion depth exceeds GA104 hardware limit ([`MAX_RAY_RECURSION_DEPTH`]).
    RecursionDepthExceeded { requested: u32, max: u32 },
    /// Ray dispatch dimensions (`width * height * depth`) are zero or exceed hardware limits.
    InvalidDispatchDimensions { width: u32, height: u32, depth: u32 },
    /// GPU virtual address is not aligned to the required hardware boundary.
    UnalignedAddress { addr: u64, required_align: u64 },
    /// GPU virtual address is zero or exceeds the 40-bit GA104 VA space.
    AddressOutOfRange { addr: u64 },
    /// GDDR6 physical VRAM allocation or teardown failed.
    Vram(VramError),
    /// GPFIFO / `UserdRing` submission failed.
    Ring(RingError),
}

impl From<VramError> for RtError {
    fn from(e: VramError) -> Self {
        Self::Vram(e)
    }
}

impl From<RingError> for RtError {
    fn from(e: RingError) -> Self {
        Self::Ring(e)
    }
}

#[inline]
const fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

#[inline]
const fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    let mask = align - 1;
    match val.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

#[inline]
const fn align_up_u32(val: u32, align: u32) -> Option<u32> {
    let mask = align - 1;
    match val.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// 3D single-precision vector for BVH geometry, transforms, and ray traversal.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn from_array(a: [f32; 3]) -> Self {
        Self { x: a[0], y: a[1], z: a[2] }
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    #[inline]
    pub const fn axis(self, idx: usize) -> f32 {
        match idx {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[inline]
    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }

    #[inline]
    pub fn min(self, rhs: Self) -> Self {
        Self::new(self.x.min(rhs.x), self.y.min(rhs.y), self.z.min(rhs.z))
    }

    #[inline]
    pub fn max(self, rhs: Self) -> Self {
        Self::new(self.x.max(rhs.x), self.y.max(rhs.y), self.z.max(rhs.z))
    }
}

/// Axis-Aligned Bounding Box (AABB) primitive.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb {
    /// Inverted empty bounding box ready for point/AABB accumulation.
    pub const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    #[inline]
    pub const fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Self { min, max }
    }

    #[inline]
    pub fn from_point(p: Vec3) -> Self {
        Self {
            min: p.to_array(),
            max: p.to_array(),
        }
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.min[0] <= self.max[0] && self.min[1] <= self.max[1] && self.min[2] <= self.max[2]
    }

    #[inline]
    pub fn grow_point(&mut self, p: Vec3) {
        self.min[0] = self.min[0].min(p.x);
        self.min[1] = self.min[1].min(p.y);
        self.min[2] = self.min[2].min(p.z);
        self.max[0] = self.max[0].max(p.x);
        self.max[1] = self.max[1].max(p.y);
        self.max[2] = self.max[2].max(p.z);
    }

    #[inline]
    pub fn union(&self, other: &Self) -> Self {
        Self {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
                self.min[2].min(other.min[2]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
                self.max[2].max(other.max[2]),
            ],
        }
    }

    #[inline]
    pub fn centroid(&self) -> Vec3 {
        Vec3::new(
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        )
    }

    #[inline]
    pub fn extent(&self) -> Vec3 {
        Vec3::new(
            (self.max[0] - self.min[0]).max(0.0),
            (self.max[1] - self.min[1]).max(0.0),
            (self.max[2] - self.min[2]).max(0.0),
        )
    }

    /// Full surface area `2 * (dx*dy + dy*dz + dz*dx)` used by SAH splitting.
    #[inline]
    pub fn surface_area(&self) -> f32 {
        if !self.is_valid() {
            return 0.0;
        }
        let e = self.extent();
        2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
    }

    /// Slab ray-AABB intersection returning `Some((t_near, t_far))` if the ray
    /// intersects this box within `[t_min, t_max]`.
    #[inline]
    pub fn intersect_ray(&self, origin: Vec3, direction: Vec3, t_min: f32, t_max: f32) -> Option<(f32, f32)> {
        let mut t0 = t_min;
        let mut t1 = t_max;

        let orig = origin.to_array();
        let dir = direction.to_array();

        for axis in 0..3 {
            let d = dir[axis];
            if abs_f32(d) < 1e-12 {
                if orig[axis] < self.min[axis] || orig[axis] > self.max[axis] {
                    return None;
                }
            } else {
                let inv_d = 1.0 / d;
                let mut near = (self.min[axis] - orig[axis]) * inv_d;
                let mut far = (self.max[axis] - orig[axis]) * inv_d;
                if near > far {
                    core::mem::swap(&mut near, &mut far);
                }
                if near > t0 {
                    t0 = near;
                }
                if far < t1 {
                    t1 = far;
                }
                if t0 > t1 {
                    return None;
                }
            }
        }
        Some((t0, t1))
    }
}

/// Triangle geometry primitive stored in BLAS leaf payloads.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Triangle {
    pub v0: [f32; 3],
    pub v1: [f32; 3],
    pub v2: [f32; 3],
    /// Geometry index within the BLAS (`gl_GeometryIndexEXT`).
    pub geometry_index: u32,
    /// Original primitive index within the geometry (`gl_PrimitiveID`).
    pub primitive_index: u32,
    /// Per-primitive flags (reserved/opaque).
    pub flags: u32,
}

impl Triangle {
    #[inline]
    pub const fn new(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> Self {
        Self {
            v0,
            v1,
            v2,
            geometry_index: 0,
            primitive_index: 0,
            flags: 0,
        }
    }

    #[inline]
    pub const fn with_indices(
        v0: [f32; 3],
        v1: [f32; 3],
        v2: [f32; 3],
        geometry_index: u32,
        primitive_index: u32,
    ) -> Self {
        Self {
            v0,
            v1,
            v2,
            geometry_index,
            primitive_index,
            flags: 0,
        }
    }

    #[inline]
    pub fn aabb(&self) -> Aabb {
        let mut b = Aabb::from_point(Vec3::from_array(self.v0));
        b.grow_point(Vec3::from_array(self.v1));
        b.grow_point(Vec3::from_array(self.v2));
        b
    }

    #[inline]
    pub fn centroid(&self) -> Vec3 {
        Vec3::new(
            (self.v0[0] + self.v1[0] + self.v2[0]) * (1.0 / 3.0),
            (self.v0[1] + self.v1[1] + self.v2[1]) * (1.0 / 3.0),
            (self.v0[2] + self.v1[2] + self.v2[2]) * (1.0 / 3.0),
        )
    }

    /// Möller–Trumbore ray-triangle intersection returning `(t, u, v, front_face)`.
    #[inline]
    pub fn intersect_ray(
        &self,
        origin: Vec3,
        direction: Vec3,
        t_min: f32,
        t_max: f32,
    ) -> Option<(f32, f32, f32, bool)> {
        let p0 = Vec3::from_array(self.v0);
        let p1 = Vec3::from_array(self.v1);
        let p2 = Vec3::from_array(self.v2);

        let e1 = p1.sub(p0);
        let e2 = p2.sub(p0);
        let pvec = direction.cross(e2);
        let det = e1.dot(pvec);

        if abs_f32(det) < 1e-9 {
            return None;
        }
        let inv_det = 1.0 / det;
        let tvec = origin.sub(p0);
        let u = tvec.dot(pvec) * inv_det;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let qvec = tvec.cross(e1);
        let v = direction.dot(qvec) * inv_det;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = e2.dot(qvec) * inv_det;
        if t < t_min || t > t_max {
            return None;
        }
        // In right-handed coordinates, det > 0 corresponds to hitting the counter-clockwise front face.
        let front_face = det > 0.0;
        Some((t, u, v, front_face))
    }
}

/// Row-major 3×4 affine transformation matrix matching `VkTransformMatrixKHR`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3x4 {
    pub rows: [[f32; 4]; 3],
}

impl Mat3x4 {
    pub const IDENTITY: Self = Self {
        rows: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
    };

    #[inline]
    pub const fn from_rows(rows: [[f32; 4]; 3]) -> Self {
        Self { rows }
    }

    #[inline]
    pub const fn translation(tx: f32, ty: f32, tz: f32) -> Self {
        Self {
            rows: [
                [1.0, 0.0, 0.0, tx],
                [0.0, 1.0, 0.0, ty],
                [0.0, 0.0, 1.0, tz],
            ],
        }
    }

    #[inline]
    pub const fn scale(sx: f32, sy: f32, sz: f32) -> Self {
        Self {
            rows: [
                [sx, 0.0, 0.0, 0.0],
                [0.0, sy, 0.0, 0.0],
                [0.0, 0.0, sz, 0.0],
            ],
        }
    }

    #[inline]
    pub const fn scale_translate(sx: f32, sy: f32, sz: f32, tx: f32, ty: f32, tz: f32) -> Self {
        Self {
            rows: [
                [sx, 0.0, 0.0, tx],
                [0.0, sy, 0.0, ty],
                [0.0, 0.0, sz, tz],
            ],
        }
    }

    /// Transform a 3D point `(x, y, z, 1)`.
    #[inline]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.rows[0][0] * p.x + self.rows[0][1] * p.y + self.rows[0][2] * p.z + self.rows[0][3],
            self.rows[1][0] * p.x + self.rows[1][1] * p.y + self.rows[1][2] * p.z + self.rows[1][3],
            self.rows[2][0] * p.x + self.rows[2][1] * p.y + self.rows[2][2] * p.z + self.rows[2][3],
        )
    }

    /// Transform a 3D direction vector `(x, y, z, 0)`.
    #[inline]
    pub fn transform_vector(&self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.rows[0][0] * v.x + self.rows[0][1] * v.y + self.rows[0][2] * v.z,
            self.rows[1][0] * v.x + self.rows[1][1] * v.y + self.rows[1][2] * v.z,
            self.rows[2][0] * v.x + self.rows[2][1] * v.y + self.rows[2][2] * v.z,
        )
    }

    /// Transform an object-space [`Aabb`] into world space by transforming all 8 corners.
    pub fn transform_aabb(&self, aabb: &Aabb) -> Aabb {
        let mut out = Aabb::EMPTY;
        for ix in 0..2 {
            let x = if ix == 0 { aabb.min[0] } else { aabb.max[0] };
            for iy in 0..2 {
                let y = if iy == 0 { aabb.min[1] } else { aabb.max[1] };
                for iz in 0..2 {
                    let z = if iz == 0 { aabb.min[2] } else { aabb.max[2] };
                    out.grow_point(self.transform_point(Vec3::new(x, y, z)));
                }
            }
        }
        out
    }

    /// Compute the exact affine inverse of this 3×4 transform, returning `None`
    /// if the upper 3×3 linear matrix is singular.
    pub fn inverse(&self) -> Option<Self> {
        let m00 = self.rows[0][0];
        let m01 = self.rows[0][1];
        let m02 = self.rows[0][2];
        let m10 = self.rows[1][0];
        let m11 = self.rows[1][1];
        let m12 = self.rows[1][2];
        let m20 = self.rows[2][0];
        let m21 = self.rows[2][1];
        let m22 = self.rows[2][2];

        let c00 = m11 * m22 - m12 * m21;
        let c01 = -(m10 * m22 - m12 * m20);
        let c02 = m10 * m21 - m11 * m20;

        let det = m00 * c00 + m01 * c01 + m02 * c02;
        if abs_f32(det) < 1e-12 || !det.is_finite() {
            return None;
        }
        let inv_det = 1.0 / det;

        let c10 = -(m01 * m22 - m02 * m21);
        let c11 = m00 * m22 - m02 * m20;
        let c12 = -(m00 * m21 - m01 * m20);

        let c20 = m01 * m12 - m02 * m11;
        let c21 = -(m00 * m12 - m02 * m10);
        let c22 = m00 * m11 - m01 * m10;

        // Adj(M) = C^T
        let i00 = c00 * inv_det;
        let i01 = c10 * inv_det;
        let i02 = c20 * inv_det;

        let i10 = c01 * inv_det;
        let i11 = c11 * inv_det;
        let i12 = c21 * inv_det;

        let i20 = c02 * inv_det;
        let i21 = c12 * inv_det;
        let i22 = c22 * inv_det;

        let tx = self.rows[0][3];
        let ty = self.rows[1][3];
        let tz = self.rows[2][3];

        let itx = -(i00 * tx + i01 * ty + i02 * tz);
        let ity = -(i10 * tx + i11 * ty + i12 * tz);
        let itz = -(i20 * tx + i21 * ty + i22 * tz);

        Some(Self {
            rows: [
                [i00, i01, i02, itx],
                [i10, i11, i12, ity],
                [i20, i21, i22, itz],
            ],
        })
    }
}

/// 64-byte cacheline-aligned GA104 2nd-Gen RT Core BVH node.
///
/// Internal nodes have `prim_count == 0`, with `left_or_first` and `right_child`
/// holding child node indices and `left_child_gpu_va` / `right_child_gpu_va`
/// holding their resident GDDR6 virtual addresses.
///
/// Leaf nodes have `prim_count > 0` and `BVH_NODE_FLAG_LEAF` set, with
/// `left_or_first` giving the starting index into the reordered triangle
/// (BLAS) or instance (TLAS) array and `left_child_gpu_va` pointing to the
/// first primitive/instance record in GDDR6.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BvhNode {
    /// Minimum corner of this node's AABB.
    pub aabb_min: [f32; 3],
    /// Internal: left child node index. Leaf: first primitive/instance index.
    pub left_or_first: u32,
    /// Maximum corner of this node's AABB.
    pub aabb_max: [f32; 3],
    /// Internal: `0`. Leaf: number of primitives/instances in `[left_or_first .. +prim_count)`.
    pub prim_count: u32,
    /// Internal: right child node index. Leaf: `0`.
    pub right_child: u32,
    /// Internal: split axis (`0 = X, 1 = Y, 2 = Z`). Leaf: `0xFF`.
    pub split_axis: u8,
    /// Node flags ([`BVH_NODE_FLAG_LEAF`], [`BVH_NODE_FLAG_TLAS`]).
    pub flags: u8,
    /// Node depth from root (`0` = root).
    pub depth: u16,
    /// Resident GDDR6 GPU VA of the left child node (internal) or first payload record (leaf).
    pub left_child_gpu_va: u64,
    /// Resident GDDR6 GPU VA of the right child node (internal) or `0` (leaf).
    pub right_child_gpu_va: u64,
    /// Reserved padding for 64-byte cacheline alignment.
    pub _reserved: [u32; 2],
}

const _: () = {
    assert!(size_of::<BvhNode>() == BVH_NODE_BYTES);
    assert!(align_of::<BvhNode>() == BVH_NODE_BYTES);
};

impl BvhNode {
    #[inline]
    pub const fn is_leaf(&self) -> bool {
        self.prim_count > 0
    }

    #[inline]
    pub const fn aabb(&self) -> Aabb {
        Aabb {
            min: self.aabb_min,
            max: self.aabb_max,
        }
    }
}

/// Acceleration structure hierarchy level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccelerationStructureKind {
    /// Bottom-Level Acceleration Structure (triangle/procedural geometry BVH).
    BottomLevel,
    /// Top-Level Acceleration Structure (instanced scene BVH).
    TopLevel,
}

/// GDDR6-resident GA104 acceleration structure descriptor backed by [`VramAllocator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AccelerationStructure {
    /// Hierarchy level (BLAS or TLAS).
    pub kind: AccelerationStructureKind,
    /// Backing GDDR6 physical allocation (256-byte aligned; freed via `free` or `free_owner`).
    pub vram: VramAlloc,
    /// Base GPU virtual address of the 256-byte aligned AS header.
    pub device_address: u64,
    /// Base GPU virtual address of the 64-byte aligned [`BvhNode`] array.
    pub node_buffer_gpu_va: u64,
    /// Base GPU virtual address of the 64-byte aligned primitive/instance payload array.
    pub payload_gpu_va: u64,
    /// Total number of [`BvhNode`] entries in this tree.
    pub node_count: u32,
    /// Number of leaf nodes in this tree.
    pub leaf_count: u32,
    /// Total number of triangles (BLAS) or instances (TLAS).
    pub primitive_count: u32,
    /// Maximum tree depth (root = `0`).
    pub max_depth: u16,
    /// Tight world/object-space bounding box of the root node.
    pub root_aabb: Aabb,
}

impl AccelerationStructure {
    /// Explicitly free this acceleration structure's GDDR6 backing allocation.
    ///
    /// Note that client exit/crash can also reclaim all acceleration structures
    /// in bulk via [`VramAllocator::free_owner`].
    pub fn free(&self, vram: &mut VramAllocator) -> Result<VramAlloc, RtError> {
        Ok(vram.free_checked(self.vram.addr, self.vram.owner_pd)?)
    }
}

/// Configuration for Surface Area Heuristic (SAH) BVH construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BvhBuildConfig {
    /// Maximum primitives per leaf node (default: `4`, matching GA104 RT Core clusters).
    pub max_leaf_primitives: u32,
    /// Number of SAH spatial bins evaluated per axis (default: `12`).
    pub sah_bins: usize,
    /// Relative node traversal cost `C_trav` (default: `1.0`).
    pub traversal_cost: f32,
    /// Relative primitive intersection cost `C_isect` (default: `1.5`).
    pub intersection_cost: f32,
}

impl Default for BvhBuildConfig {
    fn default() -> Self {
        Self {
            max_leaf_primitives: 4,
            sah_bins: 12,
            traversal_cost: 1.0,
            intersection_cost: 1.5,
        }
    }
}

/// Built Bottom-Level Acceleration Structure (BLAS) containing a GDDR6-resident
/// SAH BVH and leaf-ordered triangles.
#[derive(Clone, Debug)]
pub struct Blas {
    pub accel: AccelerationStructure,
    pub nodes: Vec<BvhNode>,
    pub triangles: Vec<Triangle>,
}

impl Blas {
    #[inline]
    pub const fn device_address(&self) -> u64 {
        self.accel.device_address
    }

    #[inline]
    pub const fn root_aabb(&self) -> Aabb {
        self.accel.root_aabb
    }

    pub fn free(&self, vram: &mut VramAllocator) -> Result<VramAlloc, RtError> {
        self.accel.free(vram)
    }
}

/// Input instance descriptor for [`TlasBuilder::build_tlas`] (mirrors `VkAccelerationStructureInstanceKHR`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TlasInstance {
    /// Object-to-world 3×4 affine transformation matrix.
    pub transform: Mat3x4,
    /// 24-bit user-defined instance custom index (`gl_InstanceCustomIndexEXT`).
    pub instance_custom_index: u32,
    /// 8-bit visibility mask tested against [`Ray::cull_mask`].
    pub mask: u8,
    /// 24-bit hit-group Shader Binding Table record offset.
    pub sbt_record_offset: u32,
    /// Instance flags (`INSTANCE_FLAG_*`).
    pub flags: u8,
    /// Index into the caller's `&[Blas]` table.
    pub blas_index: usize,
}

impl TlasInstance {
    #[inline]
    pub const fn new(transform: Mat3x4, blas_index: usize) -> Self {
        Self {
            transform,
            instance_custom_index: 0,
            mask: 0xFF,
            sbt_record_offset: 0,
            flags: 0,
            blas_index,
        }
    }
}

/// Resolved TLAS instance stored in leaf-contiguous order with cached inverse
/// transform, world-space AABB, and resident BLAS device address.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedTlasInstance {
    pub transform: Mat3x4,
    pub inv_transform: Mat3x4,
    pub world_aabb: Aabb,
    pub instance_index: u32,
    pub instance_custom_index: u32,
    pub mask: u8,
    pub sbt_record_offset: u32,
    pub flags: u8,
    pub blas_index: usize,
    pub blas_device_address: u64,
}

/// Built Top-Level Acceleration Structure (TLAS) containing a GDDR6-resident
/// SAH BVH over world-space instance bounds.
#[derive(Clone, Debug)]
pub struct Tlas {
    pub accel: AccelerationStructure,
    pub nodes: Vec<BvhNode>,
    pub instances: Vec<ResolvedTlasInstance>,
}

impl Tlas {
    #[inline]
    pub const fn device_address(&self) -> u64 {
        self.accel.device_address
    }

    #[inline]
    pub const fn root_aabb(&self) -> Aabb {
        self.accel.root_aabb
    }

    pub fn free(&self, vram: &mut VramAllocator) -> Result<VramAlloc, RtError> {
        self.accel.free(vram)
    }
}

#[derive(Clone, Copy)]
struct PrimBound {
    aabb: Aabb,
    centroid: Vec3,
    orig_index: usize,
}

#[derive(Clone, Copy)]
struct SahBin {
    aabb: Aabb,
    count: u32,
}

impl SahBin {
    const EMPTY: Self = Self {
        aabb: Aabb::EMPTY,
        count: 0,
    };
}

/// Shared binned SAH BVH construction kernel used by both [`BvhBuilder`] and [`TlasBuilder`].
fn build_sah_bvh(
    bounds: &mut [PrimBound],
    config: BvhBuildConfig,
    tlas_flag: u8,
) -> (Vec<BvhNode>, u32, u16) {
    let max_leaf = config.max_leaf_primitives.max(1) as usize;
    let bin_count = config.sah_bins.clamp(2, 32);

    let mut nodes: Vec<BvhNode> = Vec::with_capacity(bounds.len() * 2);
    let mut leaf_count = 0u32;
    let mut max_depth = 0u16;

    #[allow(clippy::too_many_arguments)]
    fn build_recursive(
        bounds: &mut [PrimBound],
        start: usize,
        end: usize,
        depth: u16,
        max_leaf: usize,
        bin_count: usize,
        c_trav: f32,
        c_isect: f32,
        tlas_flag: u8,
        nodes: &mut Vec<BvhNode>,
        leaf_count: &mut u32,
        max_depth: &mut u16,
    ) -> u32 {
        let node_idx = nodes.len() as u32;
        if depth > *max_depth {
            *max_depth = depth;
        }

        let mut node_aabb = Aabb::EMPTY;
        let mut centroid_aabb = Aabb::EMPTY;
        for item in &bounds[start..end] {
            node_aabb = node_aabb.union(&item.aabb);
            centroid_aabb.grow_point(item.centroid);
        }

        let count = end - start;
        nodes.push(BvhNode {
            aabb_min: node_aabb.min,
            left_or_first: start as u32,
            aabb_max: node_aabb.max,
            prim_count: 0,
            right_child: 0,
            split_axis: 0xFF,
            flags: tlas_flag,
            depth,
            left_child_gpu_va: 0,
            right_child_gpu_va: 0,
            _reserved: [0; 2],
        });

        if count <= max_leaf || depth as usize >= MAX_TRAVERSAL_STACK - 2 {
            nodes[node_idx as usize].prim_count = count as u32;
            nodes[node_idx as usize].flags |= BVH_NODE_FLAG_LEAF;
            *leaf_count += 1;
            return node_idx;
        }

        let parent_sa = node_aabb.surface_area();
        let mut best_cost = f32::INFINITY;
        let mut best_axis: Option<usize> = None;
        let mut best_split_pos = 0.0f32;

        if parent_sa > 1e-12 {
            let mut bins = [SahBin::EMPTY; 32];
            let mut left_area = [0.0f32; 32];
            let mut left_count = [0u32; 32];

            for axis in 0..3 {
                let c_min = centroid_aabb.min[axis];
                let c_max = centroid_aabb.max[axis];
                let extent = c_max - c_min;
                if extent < 1e-7 {
                    continue;
                }

                for b in &mut bins[..bin_count] {
                    *b = SahBin::EMPTY;
                }

                let scale = (bin_count as f32) / extent;
                for item in &bounds[start..end] {
                    let c = item.centroid.axis(axis);
                    let mut b = ((c - c_min) * scale) as usize;
                    if b >= bin_count {
                        b = bin_count - 1;
                    }
                    bins[b].count += 1;
                    bins[b].aabb = bins[b].aabb.union(&item.aabb);
                }

                let mut acc_aabb = Aabb::EMPTY;
                let mut acc_count = 0u32;
                for i in 0..(bin_count - 1) {
                    acc_count += bins[i].count;
                    acc_aabb = acc_aabb.union(&bins[i].aabb);
                    left_count[i] = acc_count;
                    left_area[i] = acc_aabb.surface_area();
                }

                let mut right_aabb = Aabb::EMPTY;
                let mut right_count = 0u32;
                for i in (1..bin_count).rev() {
                    right_count += bins[i].count;
                    right_aabb = right_aabb.union(&bins[i].aabb);
                    let lc = left_count[i - 1];
                    if lc == 0 || right_count == 0 {
                        continue;
                    }
                    let cost = c_trav
                        + (left_area[i - 1] * (lc as f32) + right_aabb.surface_area() * (right_count as f32))
                            * (c_isect / parent_sa);
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = Some(axis);
                        best_split_pos = c_min + extent * (i as f32) / (bin_count as f32);
                    }
                }
            }
        }

        let leaf_cost = (count as f32) * c_isect;
        let mid: usize;
        let split_axis_u8: u8;

        if let Some(axis) = best_axis {
            if best_cost >= leaf_cost && count <= max_leaf * 2 {
                nodes[node_idx as usize].prim_count = count as u32;
                nodes[node_idx as usize].flags |= BVH_NODE_FLAG_LEAF;
                *leaf_count += 1;
                return node_idx;
            }
            split_axis_u8 = axis as u8;
            // Partition [start..end] around best_split_pos on `axis`.
            let mut i = start;
            let mut j = end;
            while i < j {
                if bounds[i].centroid.axis(axis) < best_split_pos {
                    i += 1;
                } else {
                    j -= 1;
                    bounds.swap(i, j);
                }
            }
            mid = if i == start || i == end {
                start + count / 2
            } else {
                i
            };
        } else {
            // Degenerate centroid bounds: fall back to object-median split on longest AABB axis.
            let e = node_aabb.extent();
            let axis = if e.x >= e.y && e.x >= e.z {
                0
            } else if e.y >= e.z {
                1
            } else {
                2
            };
            split_axis_u8 = axis as u8;
            bounds[start..end].sort_by(|a, b| {
                a.centroid
                    .axis(axis)
                    .total_cmp(&b.centroid.axis(axis))
            });
            mid = start + count / 2;
        }

        let left_child = build_recursive(
            bounds,
            start,
            mid,
            depth + 1,
            max_leaf,
            bin_count,
            c_trav,
            c_isect,
            tlas_flag,
            nodes,
            leaf_count,
            max_depth,
        );
        let right_child = build_recursive(
            bounds,
            mid,
            end,
            depth + 1,
            max_leaf,
            bin_count,
            c_trav,
            c_isect,
            tlas_flag,
            nodes,
            leaf_count,
            max_depth,
        );

        let node = &mut nodes[node_idx as usize];
        node.left_or_first = left_child;
        node.right_child = right_child;
        node.prim_count = 0;
        node.split_axis = split_axis_u8;

        node_idx
    }

    build_recursive(
        bounds,
        0,
        bounds.len(),
        0,
        max_leaf,
        bin_count,
        config.traversal_cost,
        config.intersection_cost,
        tlas_flag,
        &mut nodes,
        &mut leaf_count,
        &mut max_depth,
    );

    (nodes, leaf_count, max_depth)
}

/// Allocate GDDR6 residency for a built BVH and patch all node child/payload GPU VAs.
fn allocate_and_patch_as(
    kind: AccelerationStructureKind,
    nodes: &mut [BvhNode],
    primitive_count: u32,
    payload_record_bytes: usize,
    leaf_count: u32,
    max_depth: u16,
    vram: &mut VramAllocator,
    owner_pd: u32,
) -> Result<AccelerationStructure, RtError> {
    let nodes_raw_bytes = (nodes.len() as u64)
        .checked_mul(BVH_NODE_BYTES as u64)
        .ok_or(RtError::Vram(VramError::InvalidSize))?;
    let nodes_padded =
        align_up_u64(nodes_raw_bytes, AS_VRAM_ALIGN).ok_or(RtError::Vram(VramError::InvalidSize))?;

    let payload_raw_bytes = (primitive_count as u64)
        .checked_mul(payload_record_bytes as u64)
        .ok_or(RtError::Vram(VramError::InvalidSize))?;
    let payload_padded = align_up_u64(payload_raw_bytes, AS_VRAM_ALIGN)
        .ok_or(RtError::Vram(VramError::InvalidSize))?;

    let total_bytes = AS_HEADER_BYTES
        .checked_add(nodes_padded)
        .and_then(|v| v.checked_add(payload_padded))
        .ok_or(RtError::Vram(VramError::InvalidSize))?;

    let alloc = vram.alloc(total_bytes, AS_VRAM_ALIGN, owner_pd)?;
    debug_assert_eq!(alloc.addr % AS_VRAM_ALIGN, 0);

    let device_address = alloc.addr;
    let node_buffer_gpu_va = device_address + AS_HEADER_BYTES;
    let payload_gpu_va = node_buffer_gpu_va + nodes_padded;

    for node in nodes.iter_mut() {
        if node.is_leaf() {
            node.left_child_gpu_va =
                payload_gpu_va + (node.left_or_first as u64) * (payload_record_bytes as u64);
            node.right_child_gpu_va = 0;
        } else {
            node.left_child_gpu_va =
                node_buffer_gpu_va + (node.left_or_first as u64) * (BVH_NODE_BYTES as u64);
            node.right_child_gpu_va =
                node_buffer_gpu_va + (node.right_child as u64) * (BVH_NODE_BYTES as u64);
        }
    }

    let root_aabb = nodes[0].aabb();
    Ok(AccelerationStructure {
        kind,
        vram: alloc,
        device_address,
        node_buffer_gpu_va,
        payload_gpu_va,
        node_count: nodes.len() as u32,
        leaf_count,
        primitive_count,
        max_depth,
        root_aabb,
    })
}

/// GA104 2nd-Gen RT Core Bottom-Level Acceleration Structure (BLAS) builder.
pub struct BvhBuilder;

impl BvhBuilder {
    /// Build a balanced SAH BVH from `triangles` and allocate its GDDR6 residency
    /// in `vram` tagged with `owner_pd`.
    pub fn build_blas(
        triangles: &[Triangle],
        config: BvhBuildConfig,
        vram: &mut VramAllocator,
        owner_pd: u32,
    ) -> Result<Blas, RtError> {
        if triangles.is_empty() {
            return Err(RtError::EmptyGeometry);
        }

        let mut bounds: Vec<PrimBound> = triangles
            .iter()
            .enumerate()
            .map(|(idx, tri)| PrimBound {
                aabb: tri.aabb(),
                centroid: tri.centroid(),
                orig_index: idx,
            })
            .collect();

        let (mut nodes, leaf_count, max_depth) = build_sah_bvh(&mut bounds, config, 0);

        // Reorder triangles into leaf-contiguous layout matching node leaf ranges.
        let mut ordered_tris = Vec::with_capacity(triangles.len());
        for pb in &bounds {
            ordered_tris.push(triangles[pb.orig_index]);
        }

        let accel = allocate_and_patch_as(
            AccelerationStructureKind::BottomLevel,
            &mut nodes,
            ordered_tris.len() as u32,
            size_of::<Triangle>(),
            leaf_count,
            max_depth,
            vram,
            owner_pd,
        )?;

        Ok(Blas {
            accel,
            nodes,
            triangles: ordered_tris,
        })
    }

    /// Convenience wrapper using [`BvhBuildConfig::default`].
    pub fn build_blas_default(
        triangles: &[Triangle],
        vram: &mut VramAllocator,
        owner_pd: u32,
    ) -> Result<Blas, RtError> {
        Self::build_blas(triangles, BvhBuildConfig::default(), vram, owner_pd)
    }
}

/// GA104 2nd-Gen RT Core Top-Level Acceleration Structure (TLAS) builder.
pub struct TlasBuilder;

impl TlasBuilder {
    /// Build a balanced SAH TLAS over `instances` referencing `blases`, validating
    /// all 3×4 transforms and allocating 256-byte aligned GDDR6 residency in `vram`.
    pub fn build_tlas(
        instances: &[TlasInstance],
        blases: &[Blas],
        config: BvhBuildConfig,
        vram: &mut VramAllocator,
        owner_pd: u32,
    ) -> Result<Tlas, RtError> {
        if instances.is_empty() {
            return Err(RtError::EmptyInstances);
        }

        let mut resolved = Vec::with_capacity(instances.len());
        let mut bounds = Vec::with_capacity(instances.len());

        for (idx, inst) in instances.iter().enumerate() {
            let blas = blases.get(inst.blas_index).ok_or(RtError::InvalidInstanceBlas {
                instance_index: idx,
                blas_index: inst.blas_index,
            })?;
            let inv_transform = inst
                .transform
                .inverse()
                .ok_or(RtError::SingularTransform { instance_index: idx })?;
            let world_aabb = inst.transform.transform_aabb(&blas.root_aabb());

            resolved.push(ResolvedTlasInstance {
                transform: inst.transform,
                inv_transform,
                world_aabb,
                instance_index: idx as u32,
                instance_custom_index: inst.instance_custom_index & 0x00FF_FFFF,
                mask: inst.mask,
                sbt_record_offset: inst.sbt_record_offset & 0x00FF_FFFF,
                flags: inst.flags,
                blas_index: inst.blas_index,
                blas_device_address: blas.device_address(),
            });

            bounds.push(PrimBound {
                aabb: world_aabb,
                centroid: world_aabb.centroid(),
                orig_index: idx,
            });
        }

        let (mut nodes, leaf_count, max_depth) =
            build_sah_bvh(&mut bounds, config, BVH_NODE_FLAG_TLAS);

        let mut ordered_instances = Vec::with_capacity(resolved.len());
        for pb in &bounds {
            ordered_instances.push(resolved[pb.orig_index]);
        }

        // Hardware TLAS instance descriptor record size is 64 bytes (matching VkAccelerationStructureInstanceKHR).
        let accel = allocate_and_patch_as(
            AccelerationStructureKind::TopLevel,
            &mut nodes,
            ordered_instances.len() as u32,
            64,
            leaf_count,
            max_depth,
            vram,
            owner_pd,
        )?;

        Ok(Tlas {
            accel,
            nodes,
            instances: ordered_instances,
        })
    }

    /// Convenience wrapper using [`BvhBuildConfig::default`].
    pub fn build_tlas_default(
        instances: &[TlasInstance],
        blases: &[Blas],
        vram: &mut VramAllocator,
        owner_pd: u32,
    ) -> Result<Tlas, RtError> {
        Self::build_tlas(instances, blases, BvhBuildConfig::default(), vram, owner_pd)
    }
}

/// Ray query descriptor for software-verified BVH traversal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
    pub t_min: f32,
    pub t_max: f32,
    /// 8-bit visibility mask AND-ed with [`TlasInstance::mask`].
    pub cull_mask: u8,
    /// Traversal flags (`RAY_FLAG_*`).
    pub flags: u32,
}

impl Ray {
    #[inline]
    pub const fn new(origin: Vec3, direction: Vec3, t_min: f32, t_max: f32) -> Self {
        Self {
            origin,
            direction,
            t_min,
            t_max,
            cull_mask: 0xFF,
            flags: RAY_FLAG_NONE,
        }
    }

    #[inline]
    pub const fn with_mask_and_flags(mut self, cull_mask: u8, flags: u32) -> Self {
        self.cull_mask = cull_mask;
        self.flags = flags;
        self
    }

    #[inline]
    pub fn at(&self, t: f32) -> Vec3 {
        self.origin.add(self.direction.scale(t))
    }
}

/// Closest-hit intersection record returned by [`trace_ray`] and [`trace_ray_blas`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    /// Parametric hit distance along the ray (`origin + t * direction`).
    pub t: f32,
    /// Barycentric coordinates `[u, v]` on the hit triangle (`w = 1 - u - v`).
    pub barycentrics: [f32; 2],
    /// World-space (TLAS) or object-space (BLAS) hit position.
    pub position: Vec3,
    /// TLAS instance index (`0` for direct BLAS queries).
    pub instance_index: u32,
    /// `gl_InstanceCustomIndexEXT` from the hit instance.
    pub instance_custom_index: u32,
    /// Hit-group SBT record offset from the hit instance.
    pub sbt_record_offset: u32,
    /// `gl_GeometryIndexEXT` from the hit triangle.
    pub geometry_index: u32,
    /// `gl_PrimitiveID` from the hit triangle.
    pub primitive_index: u32,
    /// `true` if the ray hit the triangle's front face (accounting for instance flip).
    pub front_face: bool,
    /// Total BVH nodes visited during traversal (diagnostic efficiency metric).
    pub nodes_visited: u32,
    /// Total triangles tested during traversal (diagnostic efficiency metric).
    pub triangles_tested: u32,
}

/// Pure `no_std` software-verified ray-BLAS BVH intersection reference.
pub fn trace_ray_blas(blas: &Blas, ray: &Ray) -> Option<RayHit> {
    trace_blas_internal(
        blas,
        ray.origin,
        ray.direction,
        ray.t_min,
        ray.t_max,
        ray.flags,
        0,
        0,
        0,
        0,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
fn trace_blas_internal(
    blas: &Blas,
    origin: Vec3,
    direction: Vec3,
    t_min: f32,
    mut closest_t: f32,
    ray_flags: u32,
    instance_flags: u8,
    instance_index: u32,
    instance_custom_index: u32,
    sbt_record_offset: u32,
    base_nodes_visited: u32,
) -> Option<RayHit> {
    if blas.nodes.is_empty() {
        return None;
    }

    let root = &blas.nodes[0];
    root.aabb().intersect_ray(origin, direction, t_min, closest_t)?;

    let mut stack = [0u32; MAX_TRAVERSAL_STACK];
    let mut sp = 1usize;
    stack[0] = 0;

    let mut nodes_visited = base_nodes_visited;
    let mut triangles_tested = 0u32;
    let mut best_hit: Option<RayHit> = None;

    let terminate_first = (ray_flags & RAY_FLAG_TERMINATE_ON_FIRST_HIT) != 0;
    let cull_disabled = (instance_flags & INSTANCE_FLAG_TRIANGLE_FACING_CULL_DISABLE) != 0;
    let flip_facing = (instance_flags & INSTANCE_FLAG_TRIANGLE_FLIP_FACING) != 0;
    let cull_back = !cull_disabled && (ray_flags & RAY_FLAG_CULL_BACK_FACING) != 0;
    let cull_front = !cull_disabled && (ray_flags & RAY_FLAG_CULL_FRONT_FACING) != 0;

    while sp > 0 {
        sp -= 1;
        let node = &blas.nodes[stack[sp] as usize];
        nodes_visited += 1;

        if node.is_leaf() {
            let first = node.left_or_first as usize;
            let count = node.prim_count as usize;
            for tri in &blas.triangles[first..first + count] {
                triangles_tested += 1;
                if let Some((t, u, v, raw_front)) =
                    tri.intersect_ray(origin, direction, t_min, closest_t)
                {
                    let front_face = if flip_facing { !raw_front } else { raw_front };
                    if (cull_back && !front_face) || (cull_front && front_face) {
                        continue;
                    }
                    if best_hit.is_some() && t >= closest_t {
                        continue;
                    }
                    closest_t = t;
                    best_hit = Some(RayHit {
                        t,
                        barycentrics: [u, v],
                        position: origin.add(direction.scale(t)),
                        instance_index,
                        instance_custom_index,
                        sbt_record_offset,
                        geometry_index: tri.geometry_index,
                        primitive_index: tri.primitive_index,
                        front_face,
                        nodes_visited,
                        triangles_tested,
                    });
                    if terminate_first {
                        return best_hit;
                    }
                }
            }
        } else {
            let left_idx = node.left_or_first;
            let right_idx = node.right_child;
            let hit_left = blas.nodes[left_idx as usize]
                .aabb()
                .intersect_ray(origin, direction, t_min, closest_t);
            let hit_right = blas.nodes[right_idx as usize]
                .aabb()
                .intersect_ray(origin, direction, t_min, closest_t);

            match (hit_left, hit_right) {
                (Some((tl, _)), Some((tr, _))) => {
                    // Push farther child first so nearer child is popped first.
                    if tl <= tr {
                        if sp + 2 <= MAX_TRAVERSAL_STACK {
                            stack[sp] = right_idx;
                            stack[sp + 1] = left_idx;
                            sp += 2;
                        }
                    } else if sp + 2 <= MAX_TRAVERSAL_STACK {
                        stack[sp] = left_idx;
                        stack[sp + 1] = right_idx;
                        sp += 2;
                    }
                }
                (Some(_), None) => {
                    if sp < MAX_TRAVERSAL_STACK {
                        stack[sp] = left_idx;
                        sp += 1;
                    }
                }
                (None, Some(_)) => {
                    if sp < MAX_TRAVERSAL_STACK {
                        stack[sp] = right_idx;
                        sp += 1;
                    }
                }
                (None, None) => {}
            }
        }
    }

    if let Some(ref mut hit) = best_hit {
        hit.nodes_visited = nodes_visited;
        hit.triangles_tested = triangles_tested;
    }
    best_hit
}

/// Pure `no_std` software-verified two-level TLAS → BLAS ray-BVH intersection reference.
///
/// Traverses the TLAS BVH in world space, filters instances by `ray.cull_mask`,
/// transforms rays into each candidate instance's object space via its cached
/// inverse 3×4 matrix (preserving exact parametric `t`), and traverses the
/// referenced BLAS BVH.
pub fn trace_ray(tlas: &Tlas, blases: &[Blas], ray: &Ray) -> Option<RayHit> {
    if tlas.nodes.is_empty() {
        return None;
    }

    let mut closest_t = ray.t_max;
    tlas.nodes[0]
        .aabb()
        .intersect_ray(ray.origin, ray.direction, ray.t_min, closest_t)?;

    let mut stack = [0u32; MAX_TRAVERSAL_STACK];
    let mut sp = 1usize;
    stack[0] = 0;

    let mut total_nodes_visited = 0u32;
    let mut total_triangles_tested = 0u32;
    let mut best_hit: Option<RayHit> = None;
    let terminate_first = (ray.flags & RAY_FLAG_TERMINATE_ON_FIRST_HIT) != 0;

    while sp > 0 {
        sp -= 1;
        let node = &tlas.nodes[stack[sp] as usize];
        total_nodes_visited += 1;

        if node.is_leaf() {
            let first = node.left_or_first as usize;
            let count = node.prim_count as usize;
            for inst in &tlas.instances[first..first + count] {
                if (inst.mask & ray.cull_mask) == 0 {
                    continue;
                }
                if inst
                    .world_aabb
                    .intersect_ray(ray.origin, ray.direction, ray.t_min, closest_t)
                    .is_none()
                {
                    continue;
                }
                let Some(blas) = blases.get(inst.blas_index) else {
                    continue;
                };

                // Transform ray to object space without normalizing direction so
                // parametric `t` matches world space identically.
                let obj_origin = inst.inv_transform.transform_point(ray.origin);
                let obj_dir = inst.inv_transform.transform_vector(ray.direction);

                if let Some(mut hit) = trace_blas_internal(
                    blas,
                    obj_origin,
                    obj_dir,
                    ray.t_min,
                    closest_t,
                    ray.flags,
                    inst.flags,
                    inst.instance_index,
                    inst.instance_custom_index,
                    inst.sbt_record_offset,
                    0,
                ) {
                    total_nodes_visited += hit.nodes_visited;
                    total_triangles_tested += hit.triangles_tested;
                    if hit.t < closest_t {
                        closest_t = hit.t;
                        hit.position = ray.at(hit.t);
                        hit.nodes_visited = total_nodes_visited;
                        hit.triangles_tested = total_triangles_tested;
                        best_hit = Some(hit);
                        if terminate_first {
                            return best_hit;
                        }
                    }
                }
            }
        } else {
            let left_idx = node.left_or_first;
            let right_idx = node.right_child;
            let hit_left = tlas.nodes[left_idx as usize]
                .aabb()
                .intersect_ray(ray.origin, ray.direction, ray.t_min, closest_t);
            let hit_right = tlas.nodes[right_idx as usize]
                .aabb()
                .intersect_ray(ray.origin, ray.direction, ray.t_min, closest_t);

            match (hit_left, hit_right) {
                (Some((tl, _)), Some((tr, _))) => {
                    if tl <= tr {
                        if sp + 2 <= MAX_TRAVERSAL_STACK {
                            stack[sp] = right_idx;
                            stack[sp + 1] = left_idx;
                            sp += 2;
                        }
                    } else if sp + 2 <= MAX_TRAVERSAL_STACK {
                        stack[sp] = left_idx;
                        stack[sp + 1] = right_idx;
                        sp += 2;
                    }
                }
                (Some(_), None) => {
                    if sp < MAX_TRAVERSAL_STACK {
                        stack[sp] = left_idx;
                        sp += 1;
                    }
                }
                (None, Some(_)) => {
                    if sp < MAX_TRAVERSAL_STACK {
                        stack[sp] = right_idx;
                        sp += 1;
                    }
                }
                (None, None) => {}
            }
        }
    }

    if let Some(ref mut hit) = best_hit {
        hit.nodes_visited = total_nodes_visited;
        hit.triangles_tested = total_triangles_tested;
    }
    best_hit
}

/// One `VkStridedDeviceAddressRegionKHR` entry inside a [`SbtLayout`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SbtRegion {
    /// 64-byte aligned GPU virtual address of the first shader record (`0` if empty).
    pub device_address: u64,
    /// Stride in bytes between consecutive shader records (multiple of 32, `>= 32` if non-empty).
    pub stride: u64,
    /// Total byte size of this region (`0` if unused; must be a multiple of `stride`).
    pub size: u64,
}

impl SbtRegion {
    pub const EMPTY: Self = Self {
        device_address: 0,
        stride: 0,
        size: 0,
    };

    #[inline]
    pub const fn new(device_address: u64, stride: u64, size: u64) -> Self {
        Self {
            device_address,
            stride,
            size,
        }
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.size == 0
    }

    #[inline]
    pub const fn record_count(&self) -> u64 {
        if self.stride == 0 {
            0
        } else {
            self.size / self.stride
        }
    }

    fn validate(&self, region_name: &'static str, is_raygen: bool) -> Result<(), RtError> {
        if self.size == 0 {
            if is_raygen {
                return Err(RtError::InvalidSbtRegion {
                    region: region_name,
                    reason: "raygen SBT region must be non-empty",
                });
            }
            if self.device_address != 0 || self.stride != 0 {
                return Err(RtError::InvalidSbtRegion {
                    region: region_name,
                    reason: "empty SBT region must have zero device_address and stride",
                });
            }
            return Ok(());
        }

        if self.device_address == 0 {
            return Err(RtError::InvalidSbtRegion {
                region: region_name,
                reason: "non-empty SBT region has null device_address",
            });
        }
        if self.device_address % (SHADER_GROUP_BASE_ALIGNMENT as u64) != 0 {
            return Err(RtError::InvalidSbtRegion {
                region: region_name,
                reason: "device_address not aligned to shaderGroupBaseAlignment (64 B)",
            });
        }
        if self
            .device_address
            .checked_add(self.size)
            .is_none_or(|end| end > RT_VA_LIMIT)
        {
            return Err(RtError::InvalidSbtRegion {
                region: region_name,
                reason: "SBT region exceeds 40-bit GPU VA space",
            });
        }
        if self.stride < (SHADER_GROUP_HANDLE_SIZE as u64) {
            return Err(RtError::InvalidSbtRegion {
                region: region_name,
                reason: "stride smaller than shaderGroupHandleSize (32 B)",
            });
        }
        if self.stride % (SHADER_GROUP_HANDLE_ALIGNMENT as u64) != 0 {
            return Err(RtError::InvalidSbtRegion {
                region: region_name,
                reason: "stride not aligned to shaderGroupHandleAlignment (32 B)",
            });
        }
        if self.size % self.stride != 0 {
            return Err(RtError::InvalidSbtRegion {
                region: region_name,
                reason: "size is not a whole multiple of stride",
            });
        }
        if is_raygen && self.stride != self.size {
            return Err(RtError::InvalidSbtRegion {
                region: region_name,
                reason: "raygen region size must equal stride (single active raygen record)",
            });
        }
        Ok(())
    }
}

/// Shader Binding Table layout specification for [`SbtLayout::allocate_in_vram`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SbtBuildSpec {
    /// Inline record data bytes appended after the 32-byte handle for raygen.
    pub raygen_data_bytes: u32,
    /// Number of miss shader records.
    pub miss_count: u32,
    /// Inline record data bytes appended after the 32-byte handle per miss record.
    pub miss_data_bytes: u32,
    /// Number of hit-group records.
    pub hit_count: u32,
    /// Inline record data bytes appended after the 32-byte handle per hit record.
    pub hit_data_bytes: u32,
    /// Number of callable shader records (`0` if unused).
    pub callable_count: u32,
    /// Inline record data bytes appended after the 32-byte handle per callable record.
    pub callable_data_bytes: u32,
}

impl Default for SbtBuildSpec {
    fn default() -> Self {
        Self {
            raygen_data_bytes: 0,
            miss_count: 1,
            miss_data_bytes: 0,
            hit_count: 1,
            hit_data_bytes: 0,
            callable_count: 0,
            callable_data_bytes: 0,
        }
    }
}

/// Validated GA104 Shader Binding Table (SBT) covering raygen, miss, hit, and
/// callable shader regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SbtLayout {
    pub raygen: SbtRegion,
    pub miss: SbtRegion,
    pub hit: SbtRegion,
    pub callable: SbtRegion,
    /// Backing GDDR6 allocation when allocated via [`Self::allocate_in_vram`].
    pub vram: Option<VramAlloc>,
}

impl SbtLayout {
    /// Construct and validate an SBT from caller-provided GPU regions.
    pub fn from_regions(
        raygen: SbtRegion,
        miss: SbtRegion,
        hit: SbtRegion,
        callable: SbtRegion,
    ) -> Result<Self, RtError> {
        let layout = Self {
            raygen,
            miss,
            hit,
            callable,
            vram: None,
        };
        layout.validate()?;
        Ok(layout)
    }

    /// Validate all four SBT regions against GA104 RT Core & `VK_KHR_ray_tracing_pipeline` rules.
    pub fn validate(&self) -> Result<(), RtError> {
        self.raygen.validate("raygen", true)?;
        self.miss.validate("miss", false)?;
        self.hit.validate("hit", false)?;
        self.callable.validate("callable", false)?;
        Ok(())
    }

    /// Compute GA104-aligned strides/offsets and allocate a contiguous GDDR6 SBT
    /// buffer in `vram` tagged with `owner_pd`.
    pub fn allocate_in_vram(
        spec: SbtBuildSpec,
        vram: &mut VramAllocator,
        owner_pd: u32,
    ) -> Result<Self, RtError> {
        let record_stride = |data_bytes: u32| -> Result<u64, RtError> {
            let raw = SHADER_GROUP_HANDLE_SIZE
                .checked_add(data_bytes)
                .ok_or(RtError::Vram(VramError::InvalidSize))?;
            let aligned = align_up_u32(raw, SHADER_GROUP_HANDLE_ALIGNMENT)
                .ok_or(RtError::Vram(VramError::InvalidSize))?;
            Ok(aligned as u64)
        };

        let base_align = SHADER_GROUP_BASE_ALIGNMENT as u64;
        let raygen_stride = record_stride(spec.raygen_data_bytes)?;
        let raygen_size = raygen_stride;
        let mut cursor = align_up_u64(raygen_size, base_align)
            .ok_or(RtError::Vram(VramError::InvalidSize))?;

        let (miss_off, miss_stride, miss_size) = if spec.miss_count > 0 {
            let stride = record_stride(spec.miss_data_bytes)?;
            let size = stride
                .checked_mul(spec.miss_count as u64)
                .ok_or(RtError::Vram(VramError::InvalidSize))?;
            let off = cursor;
            cursor = align_up_u64(off + size, base_align)
                .ok_or(RtError::Vram(VramError::InvalidSize))?;
            (off, stride, size)
        } else {
            (0, 0, 0)
        };

        let (hit_off, hit_stride, hit_size) = if spec.hit_count > 0 {
            let stride = record_stride(spec.hit_data_bytes)?;
            let size = stride
                .checked_mul(spec.hit_count as u64)
                .ok_or(RtError::Vram(VramError::InvalidSize))?;
            let off = cursor;
            cursor = align_up_u64(off + size, base_align)
                .ok_or(RtError::Vram(VramError::InvalidSize))?;
            (off, stride, size)
        } else {
            (0, 0, 0)
        };

        let (call_off, call_stride, call_size) = if spec.callable_count > 0 {
            let stride = record_stride(spec.callable_data_bytes)?;
            let size = stride
                .checked_mul(spec.callable_count as u64)
                .ok_or(RtError::Vram(VramError::InvalidSize))?;
            let off = cursor;
            cursor = align_up_u64(off + size, base_align)
                .ok_or(RtError::Vram(VramError::InvalidSize))?;
            (off, stride, size)
        } else {
            (0, 0, 0)
        };

        let alloc = vram.alloc(cursor.max(base_align), base_align, owner_pd)?;
        let base = alloc.addr;

        let layout = Self {
            raygen: SbtRegion::new(base, raygen_stride, raygen_size),
            miss: if miss_size > 0 {
                SbtRegion::new(base + miss_off, miss_stride, miss_size)
            } else {
                SbtRegion::EMPTY
            },
            hit: if hit_size > 0 {
                SbtRegion::new(base + hit_off, hit_stride, hit_size)
            } else {
                SbtRegion::EMPTY
            },
            callable: if call_size > 0 {
                SbtRegion::new(base + call_off, call_stride, call_size)
            } else {
                SbtRegion::EMPTY
            },
            vram: Some(alloc),
        };
        layout.validate()?;
        Ok(layout)
    }

    /// Explicitly free the GDDR6 SBT buffer (if allocated via [`Self::allocate_in_vram`]).
    pub fn free(&self, vram: &mut VramAllocator) -> Result<Option<VramAlloc>, RtError> {
        match self.vram {
            Some(alloc) => Ok(Some(vram.free_checked(alloc.addr, alloc.owner_pd)?)),
            None => Ok(None),
        }
    }
}

/// Receipt returned by [`TraceRaysDispatch::submit_to_ring`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceRaysSubmission {
    /// Encoded 8-byte GPFIFO entry pushed to `UserdRing`.
    pub gp_entry: GpEntry,
    /// Hardware `USERD.GP_PUT` + doorbell publication receipt.
    pub commit: DoorbellCommit,
    /// Total raygen invocations (`width * height * depth`).
    pub total_rays: u64,
    /// Number of 32-bit method words written to the pushbuffer.
    pub pushbuf_dwords: u32,
}

/// `vkCmdTraceRaysKHR` dispatch descriptor targeting `AMPERE_COMPUTE_B` (`0xC7C0`)
/// and GA104's 2nd-gen RT Cores via [`UserdRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceRaysDispatch {
    /// Resident 256-byte aligned TLAS GPU virtual address.
    pub tlas_gpu_va: u64,
    /// Validated Shader Binding Table regions.
    pub sbt: SbtLayout,
    /// 256-byte aligned QMD GPU virtual address for the raygen compute/RT grid.
    pub qmd_gpu_va: u64,
    /// 64-byte aligned root constant buffer GPU VA receiving inline RT launch parameters.
    pub param_buf_gpu_va: u64,
    /// Ray dispatch grid width (`gl_LaunchSizeEXT.x`).
    pub width: u32,
    /// Ray dispatch grid height (`gl_LaunchSizeEXT.y`).
    pub height: u32,
    /// Ray dispatch grid depth (`gl_LaunchSizeEXT.z`).
    pub depth: u32,
    /// Pipeline ray recursion depth (`<= MAX_RAY_RECURSION_DEPTH = 31`).
    pub max_ray_recursion_depth: u32,
    /// Optional 4-byte aligned completion semaphore GPU VA (`0` to omit release).
    pub fence_gpu_va: u64,
    /// 32-bit fence payload written when `fence_gpu_va != 0`.
    pub fence_value: u32,
}

impl TraceRaysDispatch {
    /// Construct and validate a `vkCmdTraceRaysKHR` dispatch descriptor.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tlas_gpu_va: u64,
        sbt: SbtLayout,
        qmd_gpu_va: u64,
        param_buf_gpu_va: u64,
        width: u32,
        height: u32,
        depth: u32,
        max_ray_recursion_depth: u32,
    ) -> Result<Self, RtError> {
        let dispatch = Self {
            tlas_gpu_va,
            sbt,
            qmd_gpu_va,
            param_buf_gpu_va,
            width,
            height,
            depth,
            max_ray_recursion_depth,
            fence_gpu_va: 0,
            fence_value: 0,
        };
        dispatch.validate()?;
        Ok(dispatch)
    }

    /// Attach an optional 32-bit GPU completion semaphore release to this dispatch.
    pub fn with_fence(mut self, fence_gpu_va: u64, fence_value: u32) -> Result<Self, RtError> {
        if fence_gpu_va != 0 {
            if fence_gpu_va % 4 != 0 {
                return Err(RtError::UnalignedAddress {
                    addr: fence_gpu_va,
                    required_align: 4,
                });
            }
            if fence_gpu_va >= RT_VA_LIMIT {
                return Err(RtError::AddressOutOfRange { addr: fence_gpu_va });
            }
        }
        self.fence_gpu_va = fence_gpu_va;
        self.fence_value = fence_value;
        Ok(self)
    }

    /// Validate all GA104 RT Core alignment, address, recursion depth, and extent invariants.
    pub fn validate(&self) -> Result<(), RtError> {
        if self.tlas_gpu_va == 0 || self.tlas_gpu_va >= RT_VA_LIMIT {
            return Err(RtError::AddressOutOfRange {
                addr: self.tlas_gpu_va,
            });
        }
        if self.tlas_gpu_va % AS_VRAM_ALIGN != 0 {
            return Err(RtError::UnalignedAddress {
                addr: self.tlas_gpu_va,
                required_align: AS_VRAM_ALIGN,
            });
        }
        self.sbt.validate()?;

        if self.qmd_gpu_va == 0 || self.qmd_gpu_va >= RT_VA_LIMIT {
            return Err(RtError::AddressOutOfRange {
                addr: self.qmd_gpu_va,
            });
        }
        if self.qmd_gpu_va % QMD_ALIGN != 0 {
            return Err(RtError::UnalignedAddress {
                addr: self.qmd_gpu_va,
                required_align: QMD_ALIGN,
            });
        }

        if self.param_buf_gpu_va == 0 || self.param_buf_gpu_va >= RT_VA_LIMIT {
            return Err(RtError::AddressOutOfRange {
                addr: self.param_buf_gpu_va,
            });
        }
        if self.param_buf_gpu_va % (SHADER_GROUP_BASE_ALIGNMENT as u64) != 0 {
            return Err(RtError::UnalignedAddress {
                addr: self.param_buf_gpu_va,
                required_align: SHADER_GROUP_BASE_ALIGNMENT as u64,
            });
        }

        if self.max_ray_recursion_depth > MAX_RAY_RECURSION_DEPTH {
            return Err(RtError::RecursionDepthExceeded {
                requested: self.max_ray_recursion_depth,
                max: MAX_RAY_RECURSION_DEPTH,
            });
        }

        let total = (self.width as u64)
            .checked_mul(self.height as u64)
            .and_then(|v| v.checked_mul(self.depth as u64))
            .unwrap_or(u64::MAX);
        if total == 0 || total > MAX_RAY_DISPATCH_INVOCATIONS {
            return Err(RtError::InvalidDispatchDimensions {
                width: self.width,
                height: self.height,
                depth: self.depth,
            });
        }

        if self.fence_gpu_va != 0 {
            if self.fence_gpu_va % 4 != 0 {
                return Err(RtError::UnalignedAddress {
                    addr: self.fence_gpu_va,
                    required_align: 4,
                });
            }
            if self.fence_gpu_va >= RT_VA_LIMIT {
                return Err(RtError::AddressOutOfRange {
                    addr: self.fence_gpu_va,
                });
            }
        }
        Ok(())
    }

    /// Total raygen invocations (`width * height * depth`).
    #[inline]
    pub const fn total_rays(&self) -> u64 {
        (self.width as u64) * (self.height as u64) * (self.depth as u64)
    }

    /// Serialize the 96-byte (24-dword) inline RT launch parameter block uploaded
    /// to `param_buf_gpu_va` before launching the raygen QMD.
    pub const fn launch_params_words(&self) -> [u32; RT_LAUNCH_PARAMS_DWORDS] {
        [
            // [0..2] TLAS GPU VA
            self.tlas_gpu_va as u32,
            (self.tlas_gpu_va >> 32) as u32,
            // [2..6] Raygen SBT region
            self.sbt.raygen.device_address as u32,
            (self.sbt.raygen.device_address >> 32) as u32,
            self.sbt.raygen.stride as u32,
            self.sbt.raygen.size as u32,
            // [6..10] Miss SBT region
            self.sbt.miss.device_address as u32,
            (self.sbt.miss.device_address >> 32) as u32,
            self.sbt.miss.stride as u32,
            self.sbt.miss.size as u32,
            // [10..14] Hit SBT region
            self.sbt.hit.device_address as u32,
            (self.sbt.hit.device_address >> 32) as u32,
            self.sbt.hit.stride as u32,
            self.sbt.hit.size as u32,
            // [14..18] Callable SBT region
            self.sbt.callable.device_address as u32,
            (self.sbt.callable.device_address >> 32) as u32,
            self.sbt.callable.stride as u32,
            self.sbt.callable.size as u32,
            // [18..22] Launch dimensions + recursion depth
            self.width,
            self.height,
            self.depth,
            self.max_ray_recursion_depth,
            // [22..24] Reserved / alignment to 96 bytes
            0,
            0,
        ]
    }

    /// Encode the `AMPERE_COMPUTE_B` (`0xC7C0`) method stream for this `vkCmdTraceRaysKHR`
    /// dispatch into `out`.
    pub fn encode_pushbuffer(&self, out: &mut Vec<u32>, bind_object: bool) {
        let subc = RT_COMPUTE_SUBCH;

        if bind_object {
            out.push(method_inc(subc, methods::SET_OBJECT, 1));
            out.push(AMPERE_COMPUTE_B);
        }

        // 1. Inline DMA upload of the 96-byte RT launch parameter block to param_buf_gpu_va.
        let params = self.launch_params_words();
        let param_bytes = (RT_LAUNCH_PARAMS_DWORDS * 4) as u32;
        out.push(method_inc(subc, methods::LINE_LENGTH_IN, 4));
        out.push(param_bytes);
        out.push(1);
        out.push((self.param_buf_gpu_va >> 32) as u32);
        out.push(self.param_buf_gpu_va as u32);

        out.push(method_inc(subc, methods::LAUNCH_DMA, 1));
        out.push(satin_push::LAUNCH_DMA_PITCH_ONE_WORD);

        out.push(method_non_inc(
            subc,
            methods::LOAD_INLINE_DATA,
            RT_LAUNCH_PARAMS_DWORDS as u32,
        ));
        out.extend_from_slice(&params);

        // 2. Invalidate shader & SKED caches so SMs / RT Cores observe fresh BVH + SBT + params.
        out.push(method_inc(subc, methods::INVALIDATE_SHADER_CACHES_NO_WFI, 1));
        out.push(satin_push::INVALIDATE_NO_WFI_ALL);
        out.push(method_inc(subc, methods::INVALIDATE_SKED_CACHES, 1));
        out.push(0);

        // 3. Schedule raygen QMD on AMPERE_COMPUTE_B (256-byte shifted address).
        out.push(method_inc(subc, methods::SEND_PCAS_A, 1));
        out.push((self.qmd_gpu_va >> 8) as u32);
        out.push(method_inc(subc, methods::SEND_SIGNALING_PCAS2_B, 1));
        out.push(satin_push::PCAS_ACTION_INVALIDATE_COPY_SCHEDULE);

        // 4. Optional completion semaphore release.
        if self.fence_gpu_va != 0 {
            out.push(method_inc(subc, methods::SET_REPORT_SEMAPHORE_A, 4));
            out.push((self.fence_gpu_va >> 32) as u32);
            out.push(self.fence_gpu_va as u32);
            out.push(self.fence_value);
            out.push(satin_push::REPORT_SEMAPHORE_D_ONE_WORD);
        }
    }

    /// Encode this `vkCmdTraceRaysKHR` pushbuffer, wrap it in an 8-byte [`GpEntry`],
    /// and submit it directly through the client's zero-syscall [`UserdRing`].
    #[allow(clippy::too_many_arguments)]
    pub fn submit_to_ring(
        &self,
        pushbuf_gpu_va: u64,
        bind_object: bool,
        sync: bool,
        pushbuf_out: &mut Vec<u32>,
        ring: &mut UserdRing,
        ring_buf: &mut [GpEntry],
        transport: &mut impl DoorbellTransport,
    ) -> Result<TraceRaysSubmission, RtError> {
        self.validate()?;
        pushbuf_out.clear();
        self.encode_pushbuffer(pushbuf_out, bind_object);

        let dwords = pushbuf_out.len() as u32;
        let gp_entry = GpEntry::encode(pushbuf_gpu_va, dwords, sync)?;
        let commit = ring.submit_one(ring_buf, transport, gp_entry)?;

        Ok(TraceRaysSubmission {
            gp_entry,
            commit,
            total_rays: self.total_rays(),
            pushbuf_dwords: dwords,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bvh_node_is_exactly_64_byte_cacheline_aligned() {
        assert_eq!(size_of::<BvhNode>(), 64);
        assert_eq!(align_of::<BvhNode>(), 64);
    }

    #[test]
    fn mat3x4_inverse_round_trips_points_and_vectors() {
        let m = Mat3x4::from_rows([
            [2.0, 0.5, 0.0, 10.0],
            [0.0, 3.0, -1.0, -4.0],
            [0.25, 0.0, 4.0, 7.5],
        ]);
        let inv = m.inverse().expect("invertible matrix");
        let p = Vec3::new(1.5, -2.0, 3.25);
        let world = m.transform_point(p);
        let back = inv.transform_point(world);
        assert!(abs_f32(back.x - p.x) < 1e-5);
        assert!(abs_f32(back.y - p.y) < 1e-5);
        assert!(abs_f32(back.z - p.z) < 1e-5);

        let singular = Mat3x4::from_rows([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]);
        assert!(singular.inverse().is_none());
    }

    #[test]
    fn empty_geometry_and_instances_are_rejected() {
        let mut vram = VramAllocator::new(0x10_0000, 16 << 20).unwrap();
        assert!(matches!(
            BvhBuilder::build_blas_default(&[], &mut vram, 1),
            Err(RtError::EmptyGeometry)
        ));
        assert!(matches!(
            TlasBuilder::build_tlas_default(&[], &[], &mut vram, 1),
            Err(RtError::EmptyInstances)
        ));
    }

    #[test]
    fn sbt_validation_enforces_ga104_alignment_and_limits() {
        // Valid SBT
        let good = SbtLayout::from_regions(
            SbtRegion::new(0x1000, 32, 32),
            SbtRegion::new(0x1040, 32, 64),
            SbtRegion::new(0x1080, 64, 192),
            SbtRegion::EMPTY,
        );
        assert!(good.is_ok());

        // Unaligned base (not 64-byte aligned)
        assert!(matches!(
            SbtLayout::from_regions(
                SbtRegion::new(0x1020, 32, 32),
                SbtRegion::EMPTY,
                SbtRegion::EMPTY,
                SbtRegion::EMPTY,
            ),
            Err(RtError::InvalidSbtRegion { region: "raygen", .. })
        ));

        // Stride < 32
        assert!(matches!(
            SbtLayout::from_regions(
                SbtRegion::new(0x1000, 32, 32),
                SbtRegion::new(0x1040, 16, 16),
                SbtRegion::EMPTY,
                SbtRegion::EMPTY,
            ),
            Err(RtError::InvalidSbtRegion { region: "miss", .. })
        ));

        // Raygen size != stride
        assert!(matches!(
            SbtLayout::from_regions(
                SbtRegion::new(0x1000, 32, 64),
                SbtRegion::EMPTY,
                SbtRegion::EMPTY,
                SbtRegion::EMPTY,
            ),
            Err(RtError::InvalidSbtRegion { region: "raygen", .. })
        ));

        // Recursion depth > 31 rejected
        let sbt = good.unwrap();
        assert_eq!(
            TraceRaysDispatch::new(0x2000, sbt, 0x3000, 0x4000, 1920, 1080, 1, 32),
            Err(RtError::RecursionDepthExceeded {
                requested: 32,
                max: MAX_RAY_RECURSION_DEPTH,
            })
        );
    }
}
