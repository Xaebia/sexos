// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Integration tests for `sex_pdx::gpu_abi` canonical cross-crate GPU ABI types.

use core::mem::{align_of, offset_of, size_of};

use sex_pdx::gpu_abi::{
    GpuCapHandle, GpuEngineDomain, GpuSurfaceDesc, PixelFormat, SyncFence, SyncFenceState,
    CAP_FLAG_DMABUF, CAP_FLAG_IMPORTED, CAP_FLAG_READ, CAP_FLAG_SCANOUT, CAP_FLAG_SHARED,
    CAP_FLAG_WRITE, MODIFIER_INVALID, MODIFIER_LINEAR,
};

#[test]
fn canonical_gpu_abi_layout_invariants() {
    assert_eq!(size_of::<GpuCapHandle>(), 8);
    assert_eq!(align_of::<GpuCapHandle>(), 4);
    assert_eq!(size_of::<PixelFormat>(), 4);
    assert_eq!(align_of::<PixelFormat>(), 4);
    assert_eq!(size_of::<SyncFence>(), 24);
    assert_eq!(align_of::<SyncFence>(), 8);
    assert_eq!(size_of::<GpuSurfaceDesc>(), 80);
    assert_eq!(align_of::<GpuSurfaceDesc>(), 8);

    // Zero implicit padding across GpuSurfaceDesc.
    assert_eq!(offset_of!(GpuSurfaceDesc, handle), 0);
    assert_eq!(offset_of!(GpuSurfaceDesc, width), 8);
    assert_eq!(offset_of!(GpuSurfaceDesc, height), 12);
    assert_eq!(offset_of!(GpuSurfaceDesc, stride_bytes), 16);
    assert_eq!(offset_of!(GpuSurfaceDesc, format), 20);
    assert_eq!(offset_of!(GpuSurfaceDesc, modifier), 24);
    assert_eq!(offset_of!(GpuSurfaceDesc, acquire_fence), 32);
    assert_eq!(offset_of!(GpuSurfaceDesc, release_fence), 56);
}

#[test]
fn gpu_cap_handle_full_64bit_wire_roundtrip() {
    let all_flags = CAP_FLAG_READ
        | CAP_FLAG_WRITE
        | CAP_FLAG_SCANOUT
        | CAP_FLAG_DMABUF
        | CAP_FLAG_IMPORTED
        | CAP_FLAG_SHARED;

    let samples = [
        GpuCapHandle::NULL,
        GpuCapHandle::new(1, 0, CAP_FLAG_READ),
        GpuCapHandle::new(u32::MAX, u16::MAX, u16::MAX),
        GpuCapHandle::new(0x00C0_FFEE, 0xABCD, all_flags),
    ];

    for h in samples {
        let encoded = h.to_u64();
        let decoded = GpuCapHandle::from_u64(encoded);
        assert_eq!(decoded, h);
        let (lo, hi) = h.to_u32_pair();
        assert_eq!(GpuCapHandle::from_u32_pair(lo, hi), h);
    }
}

#[test]
fn pixel_format_matrix_and_hdr_planar_math() {
    assert_eq!(PixelFormat::Bgra8888.bytes_per_pixel(), 4);
    assert_eq!(PixelFormat::Rgba8888.bytes_per_pixel(), 4);
    assert_eq!(PixelFormat::Rgbx8888.bytes_per_pixel(), 4);
    assert_eq!(PixelFormat::Argb8888.bytes_per_pixel(), 4);
    assert_eq!(PixelFormat::Nv12.bytes_per_pixel(), 1);
    assert_eq!(PixelFormat::P010.bytes_per_pixel(), 2);
    assert_eq!(PixelFormat::Rgba16F.bytes_per_pixel(), 8);
    assert_eq!(PixelFormat::A8.bytes_per_pixel(), 1);

    assert!(PixelFormat::Nv12.is_planar());
    assert!(PixelFormat::P010.is_planar());
    assert!(!PixelFormat::Rgba16F.is_planar());
    assert!(!PixelFormat::Bgra8888.is_planar());

    assert!(PixelFormat::P010.is_hdr());
    assert!(PixelFormat::Rgba16F.is_hdr());
    assert!(!PixelFormat::Nv12.is_hdr());
    assert!(!PixelFormat::Rgba8888.is_hdr());

    assert_eq!(PixelFormat::Nv12.plane_count(), 2);
    assert_eq!(PixelFormat::P010.plane_count(), 2);
    assert_eq!(PixelFormat::Rgba16F.plane_count(), 1);
    assert_eq!(PixelFormat::A8.plane_count(), 1);

    // 4K 10-bit HDR NVDEC surface (P010) with 256-byte aligned pitch.
    let stride = PixelFormat::P010.aligned_stride_bytes(3840, 256).unwrap();
    assert_eq!(stride, 7680);
    assert_eq!(
        PixelFormat::P010.total_bytes(stride, 2160),
        Some(7680u64 * 2160 + 7680u64 * 1080)
    );
}

#[test]
fn surface_desc_with_acquire_and_release_timeline_fences() {
    let handle = GpuCapHandle::new(512, 9, CAP_FLAG_READ | CAP_FLAG_SCANOUT | CAP_FLAG_DMABUF);
    let acquire = SyncFence::unsignaled(0x1001, 77, GpuEngineDomain::VideoDecode);
    let release = SyncFence::signaled(0x1002, 76, GpuEngineDomain::Display);

    let surface = GpuSurfaceDesc::new(
        handle,
        3840,
        2160,
        3840,
        PixelFormat::Nv12,
        0x0300_0000_0000_0010, // tiled block-linear modifier
        acquire,
        release,
    );

    assert!(surface.is_valid());
    assert!(!surface.is_linear());
    assert_ne!(surface.modifier, MODIFIER_LINEAR);
    assert_ne!(surface.modifier, MODIFIER_INVALID);
    assert_eq!(surface.min_stride_bytes(), Some(3840));
    assert_eq!(surface.total_bytes(), Some(3840 * 2160 * 3 / 2));

    assert_eq!(
        SyncFence::from_wire_words(surface.acquire_fence.to_wire_words()),
        Some(acquire)
    );
    assert_eq!(
        SyncFence::from_wire_words(surface.release_fence.to_wire_words()),
        Some(release)
    );
    assert_eq!(surface.acquire_fence.state, SyncFenceState::Unsignaled);
    assert_eq!(surface.release_fence.state, SyncFenceState::Signaled);
}
