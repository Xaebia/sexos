// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Integration and unit tests for the Universal Zero-Copy Hardware Mesh
//! (`NVMe ↔ GDDR6 ↔ NVDEC/NVENC ↔ Display ↔ NIC`) and Shared Pre-Compiled
//! VRAM Shader / MSDF Font Atlas (`SystemVramAtlas`).

use sex_gpu_nv::hardware_mesh::{
    AtlasError, EndpointHealth, HardwareMesh, MeshEndpoint, MeshError, MeshRights,
    MsdfPageSpec, MsdfPixelFormat, PipelineKind, PipelineState, RevocationReason,
    SystemShaderKind, SystemVramAtlas, ATLAS_PAGE_ALIGNMENT, GA104_SM_ARCH, SASS_ALIGNMENT,
    TARGET_FIRST_FRAME_BUDGET_US,
};
use sex_gpu_nv::nvml_telemetry::{CapRights, EngineDomain, InteropError, InteropRegistry};
use sex_gpu_nv::vram_alloc::{VramAllocator, PAGE_64K};

fn make_vram() -> VramAllocator {
    // 512 MiB GDDR6 heap starting at 16 MiB (typical GA104 non-reserved region).
    VramAllocator::new(16 * 1024 * 1024, 512 * 1024 * 1024).unwrap()
}

fn default_msdf_pages() -> [MsdfPageSpec; 2] {
    [
        MsdfPageSpec {
            page_id: 0,
            width: 1024,
            height: 1024,
            format: MsdfPixelFormat::Rgba8Unorm,
            px_range: 4,
            glyph_count: 256,
            unicode_start: 0x0020,
            unicode_end: 0x00FF,
        },
        MsdfPageSpec {
            page_id: 1,
            width: 1024,
            height: 1024,
            format: MsdfPixelFormat::Rgba8Unorm,
            px_range: 4,
            glyph_count: 512,
            unicode_start: 0x2000,
            unicode_end: 0x27FF,
        },
    ]
}

#[test]
fn ai_weight_streaming_pipeline_zero_copy() {
    let mut vram = make_vram();
    let mut mesh = HardwareMesh::new();
    let initial_free = vram.stats().free_bytes;

    let rights = MeshRights::READ.union(MeshRights::WRITE);
    let pid = mesh
        .create_ai_weight_streaming_pipeline(&mut vram, 10, 64 * 1024 * 1024, rights)
        .unwrap();

    let pipe = mesh.pipeline(pid).unwrap();
    assert_eq!(pipe.kind, PipelineKind::AiWeightStreaming);
    assert_eq!(
        pipe.endpoints,
        vec![
            MeshEndpoint::NvmeStorage,
            MeshEndpoint::Gddr6Vram,
            MeshEndpoint::ComputeTensor,
        ]
    );
    assert_eq!(pipe.hops.len(), 2);
    assert_eq!(pipe.cpu_copies, 0);

    // Verify all hop handles share the exact same physical GDDR6 address.
    let phys_addr = pipe.vram_alloc.addr;
    assert_eq!(phys_addr % PAGE_64K, 0);
    for hop in &pipe.hops {
        assert_eq!(hop.src_handle.vram_addr, phys_addr);
        assert_eq!(hop.dst_handle.vram_addr, phys_addr);
        assert_eq!(hop.cpu_copies, 0);
    }

    // Stream 4 weight shards (16 MiB each) with 0 CPU copies and 0 syscalls.
    for _ in 0..4 {
        let receipt = mesh.execute_transfer(pid, 16 * 1024 * 1024).unwrap();
        assert_eq!(receipt.pipeline_id, pid);
        assert_eq!(receipt.kind, PipelineKind::AiWeightStreaming);
        assert_eq!(receipt.vram_addr, phys_addr);
        assert_eq!(receipt.hop_count, 2);
        assert_eq!(receipt.cpu_copies, 0);
        assert_eq!(receipt.syscalls, 0);
    }

    assert_eq!(mesh.total_cpu_copies(), 0);
    assert_eq!(mesh.interop().copies_performed(), 0);
    assert_eq!(mesh.interop().syscalls_performed(), 0);
    assert_eq!(mesh.pipeline(pid).unwrap().transfers_completed, 4);
    assert_eq!(
        mesh.pipeline(pid).unwrap().total_bytes_transferred,
        64 * 1024 * 1024
    );

    // Clean teardown reclaims 100% of GDDR6 VRAM.
    let freed = mesh.teardown_pipeline(pid, &mut vram).unwrap();
    assert_eq!(freed, 64 * 1024 * 1024);
    assert_eq!(vram.stats().free_bytes, initial_free);
    assert_eq!(vram.stats().active_allocations, 0);
}

#[test]
fn zero_cpu_video_playback_from_nic_and_nvme() {
    let mut vram = make_vram();
    let mut mesh = HardwareMesh::new();
    let initial_free = vram.stats().free_bytes;

    // 1) NetworkNic -> Nvdec -> DisplayScanout
    let nic_rights = MeshRights::READ
        .union(MeshRights::WRITE)
        .union(MeshRights::DMA_SCANOUT)
        .union(MeshRights::DMA_NET);
    let nic_pid = mesh
        .create_video_playback_pipeline(
            &mut vram,
            20,
            MeshEndpoint::NetworkNic,
            32 * 1024 * 1024,
            nic_rights,
        )
        .unwrap();

    // 2) NvmeStorage -> Nvdec -> DisplayScanout
    let nvme_rights = MeshRights::READ
        .union(MeshRights::WRITE)
        .union(MeshRights::DMA_SCANOUT);
    let nvme_pid = mesh
        .create_video_playback_pipeline(
            &mut vram,
            21,
            MeshEndpoint::NvmeStorage,
            32 * 1024 * 1024,
            nvme_rights,
        )
        .unwrap();

    // Invalid ingest endpoint must be rejected with 0 VRAM leaked.
    let bad = mesh.create_video_playback_pipeline(
        &mut vram,
        22,
        MeshEndpoint::ComputeTensor,
        4 * 1024 * 1024,
        MeshRights::ALL,
    );
    assert_eq!(
        bad,
        Err(MeshError::InvalidIngestEndpoint(MeshEndpoint::ComputeTensor))
    );

    let r1 = mesh.execute_transfer(nic_pid, 8 * 1024 * 1024).unwrap();
    let r2 = mesh.execute_transfer(nvme_pid, 8 * 1024 * 1024).unwrap();
    assert_eq!(r1.cpu_copies, 0);
    assert_eq!(r2.cpu_copies, 0);
    assert_eq!(r1.hop_count, 2);
    assert_eq!(r2.hop_count, 2);
    assert_ne!(r1.vram_addr, r2.vram_addr);

    mesh.teardown_pipeline(nic_pid, &mut vram).unwrap();
    mesh.teardown_pipeline(nvme_pid, &mut vram).unwrap();
    assert_eq!(vram.stats().free_bytes, initial_free);
    assert_eq!(vram.stats().active_allocations, 0);
}

#[test]
fn cabaret_4k60_hdr10_streaming_pipeline_zero_copy() {
    let mut vram = make_vram();
    let mut mesh = HardwareMesh::new();
    let initial_free = vram.stats().free_bytes;

    // 4K 10-bit HDR10 surface (~32 MiB double-buffered in GDDR6).
    let pid = mesh
        .create_cabaret_hdr10_stream_pipeline(&mut vram, 30, 32 * 1024 * 1024, MeshRights::ALL)
        .unwrap();

    let pipe = mesh.pipeline(pid).unwrap();
    assert_eq!(pipe.kind, PipelineKind::CabaretHdr10Streaming);
    assert_eq!(
        pipe.endpoints,
        vec![
            MeshEndpoint::DisplayScanout,
            MeshEndpoint::Nvenc,
            MeshEndpoint::NetworkNic,
        ]
    );

    // Simulate 1 second of 4K60 HDR10 broadcast (60 frames, ~512 KiB/frame encoded burst).
    for _ in 0..60 {
        let receipt = mesh.execute_transfer(pid, 512 * 1024).unwrap();
        assert_eq!(receipt.cpu_copies, 0);
        assert_eq!(receipt.syscalls, 0);
        assert_eq!(receipt.hop_count, 2);
    }

    assert_eq!(mesh.pipeline(pid).unwrap().transfers_completed, 60);
    assert_eq!(
        mesh.pipeline(pid).unwrap().total_bytes_transferred,
        60 * 512 * 1024
    );
    assert_eq!(mesh.total_cpu_copies(), 0);

    mesh.teardown_pipeline(pid, &mut vram).unwrap();
    assert_eq!(vram.stats().free_bytes, initial_free);
}

#[test]
fn capability_rights_enforcement_and_attenuation() {
    let mut vram = make_vram();
    let mut mesh = HardwareMesh::new();
    let initial_free = vram.stats().free_bytes;

    // Missing DMA_SCANOUT for DisplayScanout must fail cleanly.
    let err_scanout = mesh.create_cabaret_hdr10_stream_pipeline(
        &mut vram,
        40,
        16 * 1024 * 1024,
        MeshRights::READ.union(MeshRights::WRITE).union(MeshRights::DMA_NET),
    );
    assert_eq!(
        err_scanout,
        Err(MeshError::InsufficientRights {
            endpoint: MeshEndpoint::DisplayScanout,
            required: MeshRights::READ.union(MeshRights::DMA_SCANOUT),
            provided: MeshRights::READ.union(MeshRights::WRITE).union(MeshRights::DMA_NET),
        })
    );

    // Missing DMA_NET for NetworkNic must fail cleanly.
    let err_net = mesh.create_cabaret_hdr10_stream_pipeline(
        &mut vram,
        40,
        16 * 1024 * 1024,
        MeshRights::READ.union(MeshRights::WRITE).union(MeshRights::DMA_SCANOUT),
    );
    assert_eq!(
        err_net,
        Err(MeshError::InsufficientRights {
            endpoint: MeshEndpoint::NetworkNic,
            required: MeshRights::READ.union(MeshRights::DMA_NET),
            provided: MeshRights::READ.union(MeshRights::WRITE).union(MeshRights::DMA_SCANOUT),
        })
    );

    // Missing WRITE for NVMe weight ingestion must fail cleanly.
    let err_write = mesh.create_ai_weight_streaming_pipeline(
        &mut vram,
        40,
        16 * 1024 * 1024,
        MeshRights::READ,
    );
    assert_eq!(
        err_write,
        Err(MeshError::InsufficientRights {
            endpoint: MeshEndpoint::NvmeStorage,
            required: MeshRights::WRITE,
            provided: MeshRights::READ,
        })
    );

    // No VRAM should have been leaked by any rejected pipeline creation.
    assert_eq!(vram.stats().free_bytes, initial_free);
    assert_eq!(vram.stats().active_allocations, 0);

    // Verify per-hop capability attenuation: ComputeTensor only gets READ, not WRITE.
    let pid = mesh
        .create_ai_weight_streaming_pipeline(
            &mut vram,
            41,
            8 * 1024 * 1024,
            MeshRights::READ.union(MeshRights::WRITE),
        )
        .unwrap();
    let tensor_handle = mesh.pipeline(pid).unwrap().hops[1].dst_handle;
    assert_eq!(tensor_handle.rights, CapRights::READ);
    assert_eq!(
        mesh.interop()
            .resolve(tensor_handle, EngineDomain::Cuda, CapRights::WRITE),
        Err(InteropError::InsufficientRights {
            required: CapRights::WRITE,
            held: CapRights::READ,
        })
    );

    mesh.teardown_pipeline(pid, &mut vram).unwrap();
    assert_eq!(vram.stats().free_bytes, initial_free);
}

#[test]
fn atomic_revocation_on_endpoint_disconnect_fault_and_owner_exit() {
    let mut vram = make_vram();
    let mut mesh = HardwareMesh::new();
    let initial_free = vram.stats().free_bytes;

    // Bring up all 3 canonical pipelines concurrently.
    let ai_pid = mesh
        .create_ai_weight_streaming_pipeline(
            &mut vram,
            50,
            32 * 1024 * 1024,
            MeshRights::READ.union(MeshRights::WRITE),
        )
        .unwrap();
    let nic_video_pid = mesh
        .create_video_playback_pipeline(
            &mut vram,
            50,
            MeshEndpoint::NetworkNic,
            16 * 1024 * 1024,
            MeshRights::ALL,
        )
        .unwrap();
    let cabaret_pid = mesh
        .create_cabaret_hdr10_stream_pipeline(&mut vram, 51, 32 * 1024 * 1024, MeshRights::ALL)
        .unwrap();
    let nvme_video_pid = mesh
        .create_video_playback_pipeline(
            &mut vram,
            52,
            MeshEndpoint::NvmeStorage,
            16 * 1024 * 1024,
            MeshRights::READ
                .union(MeshRights::WRITE)
                .union(MeshRights::DMA_SCANOUT),
        )
        .unwrap();

    assert_eq!(mesh.active_pipeline_count(), 4);
    let cabaret_root_handle = mesh.pipeline(cabaret_pid).unwrap().root_handle;

    // 1) Disconnect NetworkNic -> atomically revokes nic_video_pid and cabaret_pid ONLY.
    let nic_report = mesh.disconnect_endpoint(MeshEndpoint::NetworkNic, &mut vram);
    assert_eq!(
        nic_report.reason,
        RevocationReason::EndpointDisconnected(MeshEndpoint::NetworkNic)
    );
    assert_eq!(nic_report.revoked_pipeline_ids, vec![nic_video_pid, cabaret_pid]);
    assert_eq!(nic_report.reclaimed_vram_bytes, 48 * 1024 * 1024);
    assert_eq!(
        mesh.endpoint_health(MeshEndpoint::NetworkNic),
        EndpointHealth::Disconnected
    );
    assert!(!mesh.interop().is_live(cabaret_root_handle));
    assert_eq!(
        mesh.execute_transfer(cabaret_pid, 4096),
        Err(MeshError::PipelineRevoked {
            pipeline_id: cabaret_pid,
            reason: RevocationReason::EndpointDisconnected(MeshEndpoint::NetworkNic),
        })
    );

    // Creating a new pipeline on the disconnected NIC must fail until reconnected.
    assert_eq!(
        mesh.create_cabaret_hdr10_stream_pipeline(&mut vram, 51, 8 * 1024 * 1024, MeshRights::ALL),
        Err(MeshError::EndpointOffline {
            endpoint: MeshEndpoint::NetworkNic,
            health: EndpointHealth::Disconnected,
        })
    );

    // Unaffected pipelines (ai_pid and nvme_video_pid) remain live and zero-copy!
    assert_eq!(mesh.active_pipeline_count(), 2);
    assert_eq!(
        mesh.execute_transfer(ai_pid, 4 * 1024 * 1024)
            .unwrap()
            .cpu_copies,
        0
    );
    assert_eq!(
        mesh.execute_transfer(nvme_video_pid, 4 * 1024 * 1024)
            .unwrap()
            .cpu_copies,
        0
    );

    // 2) Hardware fault on Nvdec -> atomically revokes nvme_video_pid.
    let nvdec_report = mesh.fault_endpoint(MeshEndpoint::Nvdec, &mut vram);
    assert_eq!(
        nvdec_report.reason,
        RevocationReason::EndpointFault(MeshEndpoint::Nvdec)
    );
    assert_eq!(nvdec_report.revoked_pipeline_ids, vec![nvme_video_pid]);
    assert_eq!(nvdec_report.reclaimed_vram_bytes, 16 * 1024 * 1024);
    assert_eq!(
        mesh.pipeline(nvme_video_pid).unwrap().state,
        PipelineState::Revoked(RevocationReason::EndpointFault(MeshEndpoint::Nvdec))
    );

    // 3) Owner PD 50 exits -> atomically revokes ai_pid and reclaims final 32 MiB.
    let owner_report = mesh.revoke_owner(50, &mut vram);
    assert_eq!(owner_report.revoked_pipeline_ids, vec![ai_pid]);
    assert_eq!(owner_report.reclaimed_vram_bytes, 32 * 1024 * 1024);
    assert_eq!(mesh.active_pipeline_count(), 0);
    assert_eq!(vram.stats().free_bytes, initial_free);
    assert_eq!(vram.stats().active_allocations, 0);

    // 4) Reconnecting NetworkNic restores pipeline creation.
    mesh.reconnect_endpoint(MeshEndpoint::NetworkNic);
    let recovered = mesh
        .create_cabaret_hdr10_stream_pipeline(&mut vram, 60, 8 * 1024 * 1024, MeshRights::ALL)
        .unwrap();
    assert_eq!(mesh.execute_transfer(recovered, 4096).unwrap().cpu_copies, 0);
    mesh.teardown_pipeline(recovered, &mut vram).unwrap();
    assert_eq!(vram.stats().free_bytes, initial_free);
}

#[test]
fn system_vram_atlas_shared_read_only_across_8_concurrent_apps_and_clean_teardown() {
    let mut vram = make_vram();
    let mut interop = InteropRegistry::new();
    let initial_free = vram.stats().free_bytes;

    let pages = default_msdf_pages();
    let mut atlas = SystemVramAtlas::initialize(&mut vram, &mut interop, 0, &pages).unwrap();

    // Entire atlas lives in ONE single 64 KiB-aligned physical GDDR6 allocation.
    assert_eq!(vram.stats().active_allocations, 1);
    let atlas_base = atlas.vram_alloc().addr;
    let atlas_size = atlas.vram_alloc().size;
    assert_eq!(atlas_base % PAGE_64K, 0);
    assert!(atlas_size >= 8 * 1024 * 1024);

    // Validate all 6 pre-compiled GA104 SM 86 SASS system shaders.
    let mut prev_end = atlas_base;
    for kind in SystemShaderKind::ALL {
        let entry = atlas.shaders()[kind as usize];
        assert_eq!(entry.kind, kind);
        assert_eq!(entry.sm_arch, GA104_SM_ARCH);
        assert_eq!(entry.vram_addr % SASS_ALIGNMENT, 0);
        assert!(entry.vram_addr >= prev_end);
        assert!(entry.code_size > 0 && entry.code_size % 16 == 0);
        assert!(!kind.name().is_empty());
        prev_end = entry.vram_addr + u64::from(entry.code_size);
    }

    // Validate MSDF glyph atlas pages are 4 KiB-aligned and non-overlapping inside the same region.
    for page in atlas.msdf_pages() {
        assert_eq!(page.vram_addr % ATLAS_PAGE_ALIGNMENT, 0);
        assert!(page.vram_addr >= prev_end);
        assert!(page.vram_addr + page.byte_size <= atlas_base + atlas_size);
        prev_end = page.vram_addr + page.byte_size;
    }

    // Attach 8 concurrent apps (PD 100..108) sharing the exact same GDDR6 region read-only.
    let mut bindings = Vec::new();
    for app_pd in 100u32..108 {
        let binding = atlas.attach_app(&mut interop, app_pd).unwrap();
        assert_eq!(binding.app_pd, app_pd);
        assert_eq!(binding.vram_base, atlas_base);
        assert_eq!(binding.vram_size, atlas_size);
        assert_eq!(binding.handle.vram_addr, atlas_base);
        assert_eq!(binding.handle.rights, CapRights::READ);
        assert!(binding.estimated_cold_start_us < TARGET_FIRST_FRAME_BUDGET_US);
        bindings.push(binding);
    }

    // Duplicate attach for an already-attached app must be rejected.
    assert_eq!(
        atlas.attach_app(&mut interop, 100),
        Err(AtlasError::AppAlreadyAttached(100))
    );

    assert_eq!(atlas.attached_app_count(), 8);
    // Ref count = 1 (system root) + 8 (concurrent apps) = 9.
    assert_eq!(interop.ref_count(atlas.root_handle()).unwrap(), 9);
    // Still only ONE physical GDDR6 allocation for all 8 apps!
    assert_eq!(vram.stats().active_allocations, 1);

    // Every app resolves all 6 system shaders and both MSDF pages with 0 copies & 0 syscalls,
    // and cannot escalate rights to WRITE.
    for binding in &bindings {
        for kind in SystemShaderKind::ALL {
            let shader = atlas.lookup_shader(&interop, binding, kind).unwrap();
            assert_eq!(shader.sm_arch, GA104_SM_ARCH);
            assert_eq!(shader.vram_addr, atlas_base + shader.vram_offset);
        }
        let latin = atlas.lookup_msdf_page(&interop, binding, 0).unwrap();
        assert_eq!(latin.glyph_count, 256);
        let symbols = atlas.lookup_msdf_page(&interop, binding, 1).unwrap();
        assert_eq!(symbols.glyph_count, 512);
        assert_eq!(
            atlas.lookup_msdf_page(&interop, binding, 99),
            Err(AtlasError::PageNotFound(99))
        );

        // Read-only enforcement: WRITE escalation MUST fail.
        assert_eq!(
            interop.resolve(binding.handle, EngineDomain::Vulkan, CapRights::WRITE),
            Err(InteropError::InsufficientRights {
                required: CapRights::WRITE,
                held: CapRights::READ,
            })
        );
    }

    assert_eq!(interop.copies_performed(), 0);
    assert_eq!(interop.syscalls_performed(), 0);

    // Detach app 103: its handle becomes revoked immediately while the other 7 apps stay live.
    atlas.detach_app(&mut interop, 103).unwrap();
    assert_eq!(atlas.attached_app_count(), 7);
    assert_eq!(interop.ref_count(atlas.root_handle()).unwrap(), 8);
    assert_eq!(
        atlas.lookup_shader(&interop, &bindings[3], SystemShaderKind::MsdfText),
        Err(AtlasError::Interop(InteropError::Revoked {
            handle_id: bindings[3].handle.id,
            owner_pd: 0,
        }))
    );
    // App 107 still resolves cleanly.
    assert!(atlas
        .lookup_shader(&interop, &bindings[7], SystemShaderKind::HdrToneMap)
        .is_ok());

    // Clean teardown detaches remaining 7 apps + root handle and reclaims 100% of GDDR6 VRAM.
    let report = atlas.teardown(&mut interop, &mut vram).unwrap();
    assert_eq!(report.detached_apps, 7);
    assert_eq!(report.released_handles, 8);
    assert_eq!(report.freed_vram_bytes, atlas_size);
    assert_eq!(vram.stats().free_bytes, initial_free);
    assert_eq!(vram.stats().allocated_bytes, 0);
    assert_eq!(vram.stats().active_allocations, 0);
}

#[test]
fn hardware_mesh_and_atlas_validation_edge_cases() {
    let mut vram = make_vram();
    let mut mesh = HardwareMesh::new();
    let mut interop = InteropRegistry::new();

    // Topology with <2 endpoints or self-loop is rejected.
    assert_eq!(
        mesh.create_pipeline(
            &mut vram,
            1,
            PipelineKind::Custom,
            &[MeshEndpoint::Gddr6Vram],
            PAGE_64K,
            MeshRights::ALL,
        ),
        Err(MeshError::InvalidTopology)
    );
    assert_eq!(
        mesh.create_pipeline(
            &mut vram,
            1,
            PipelineKind::Custom,
            &[MeshEndpoint::Gddr6Vram, MeshEndpoint::Gddr6Vram],
            PAGE_64K,
            MeshRights::ALL,
        ),
        Err(MeshError::InvalidTopology)
    );

    // Zero or oversize transfer is rejected.
    let pid = mesh
        .create_ai_weight_streaming_pipeline(
            &mut vram,
            1,
            PAGE_64K,
            MeshRights::READ.union(MeshRights::WRITE),
        )
        .unwrap();
    assert_eq!(
        mesh.execute_transfer(pid, 0),
        Err(MeshError::InvalidTransferSize)
    );
    assert_eq!(
        mesh.execute_transfer(pid, PAGE_64K + 1),
        Err(MeshError::InvalidTransferSize)
    );
    mesh.teardown_pipeline(pid, &mut vram).unwrap();

    // Empty or duplicate MSDF page specs are rejected without leaking VRAM.
    assert_eq!(
        SystemVramAtlas::initialize(&mut vram, &mut interop, 0, &[]).unwrap_err(),
        AtlasError::InvalidPageSpec
    );
    let dup = [default_msdf_pages()[0], default_msdf_pages()[0]];
    assert_eq!(
        SystemVramAtlas::initialize(&mut vram, &mut interop, 0, &dup).unwrap_err(),
        AtlasError::InvalidPageSpec
    );
    assert_eq!(vram.stats().active_allocations, 0);
}
