// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Simulated GA104 (Alienware x17 RTX 3070) integration tests for `gpudirect_compute`:
//! - `0xC7B5` CE2 GPUDirect Storage IOMMU-arena -> GDDR6 VRAM transfer & fence tracking
//! - `sm_86` (`0xC7C0`) QMD v03_00 + Satin/Bobbin root table + 64-bit timeline semaphore
//! - `VK_SEXOS_surface` swapchain acquire / present pacing across Immediate, Mailbox, Fifo, Vrr

use sex_gpu_nv::gpudirect_compute::*;
use sex_satin::{push, qmd, root};

/// Minimal simulated GA104 command processor validating `0xC7B5` CE2 and `0xC7C0` pushbuffers.
struct SimulatedGa104 {
    ce2_fence: u64,
    compute_fence: u64,
    vram_copies: Vec<(u64, u64, u64)>, // (src, dst, bytes)
    dispatched_qmds: Vec<u64>,
}

impl SimulatedGa104 {
    fn new() -> Self {
        Self {
            ce2_fence: 0,
            compute_fence: 0,
            vram_copies: Vec::new(),
            dispatched_qmds: Vec::new(),
        }
    }

    fn execute_ce2(&mut self, desc: &GdsTransferDescriptor, pkt: &C7b5PushPacket) {
        // Verify GPFIFO entry points to valid push segment length.
        let entry = pkt.gp_fifo_entry.expect("GPFIFO entry required");
        let encoded_words = ((entry >> 32) as u32) >> 10;
        assert_eq!(encoded_words as usize, pkt.words.len());

        // Verify LAUNCH_DMA word carries NON_PIPELINED + FLUSH + DISABLE_PLC + 2-word semaphore.
        let launch_word = *pkt.words.last().expect("LAUNCH_DMA arg");
        assert_eq!(launch_word & 0x3, 2); // NON_PIPELINED
        assert_ne!(launch_word & (1 << 2), 0); // FLUSH_ENABLE
        assert_ne!(launch_word & (1 << 3), 0); // SEMAPHORE_RELEASE_ONE_WORD
        assert_ne!(launch_word & (1 << 26), 0); // DISABLE_PLC
        assert_ne!(launch_word & (1 << 27), 0); // SEMAPHORE_PAYLOAD_TWO_WORD

        self.vram_copies
            .push((desc.src_iommu_va, desc.dst_vram_va, desc.byte_len));
        self.ce2_fence = pkt.fence_value;
    }

    fn execute_compute(
        &mut self,
        launch: &Sm86ComputeLaunchDesc,
        built: &BuiltComputeDispatch,
    ) -> Result<(), &'static str> {
        for wait in &launch.waits {
            if self.ce2_fence < wait.value && self.compute_fence < wait.value {
                return Err("semaphore wait not satisfied");
            }
        }
        assert!(built.gp_fifo_entry.is_some());
        assert!(built.push_words.contains(&push::AMPERE_COMPUTE_B));
        self.dispatched_qmds.push(launch.qmd_va);
        if let Some(sig) = &built.signal {
            self.compute_fence = sig.value;
        }
        Ok(())
    }
}

#[test]
fn end_to_end_ga104_gds_to_sm86_compute_to_vk_sexos_present() {
    let mut gpu = SimulatedGa104::new();

    // 1. Stream 20 MiB tensor chunk via 0xC7B5 CE2 from dma_lend IOMMU arena -> VRAM.
    let arena = IommuArenaWindow::new(0x7001, 0x0000_0001_0000_0000, 128 * 1024 * 1024).unwrap();
    let mut ce2_tracker = Ce2FenceTracker::new(MAX_IN_FLIGHT_GDS);
    let ce2_fence_va = 0x0000_0000_0030_0000; // 40-bit reachable for both CE2 and compute wait
    let vram_weights_va = 0x0000_0004_0000_0000; // >4 GiB GDDR6 VA (49-bit)
    let chunk_bytes = 20 * 1024 * 1024; // > 4 MiB -> exercises 2D multi-line CE2 encoding

    let ce2_fv = ce2_tracker.allocate_fence().unwrap();
    let gds_desc = GdsTransferDescriptor::new(
        &arena,
        0x0020_0000,
        vram_weights_va,
        chunk_bytes,
        2048,
        4096,
        GDS_FLAG_CE2_ASYNC | GDS_FLAG_BYPASS_L2 | GDS_FLAG_FENCE_AFTER,
        ce2_fence_va,
        ce2_fv,
    )
    .unwrap();
    let ce2_pkt = gds_desc
        .encode_c7b5_push(true, true, Some(0x0010_0000))
        .unwrap();
    let pdx_words = gds_desc.encode_pdx_words();
    assert_eq!(pdx_words[1], vram_weights_va);
    assert_eq!((pdx_words[2] >> 56) as u8, WIRE_VERSION_V1);

    ce2_tracker.submit(gds_desc, 1_000).unwrap();
    gpu.execute_ce2(&gds_desc, &ce2_pkt);
    let completions = ce2_tracker.poll_fence(gpu.ce2_fence, 1_250);
    assert_eq!(completions.len(), 1);
    assert_eq!(completions[0].status, GdsTransferStatus::Ok);
    assert_eq!(completions[0].bytes_transferred, chunk_bytes);
    assert_eq!(completions[0].elapsed_us, 250);
    let comp_words = completions[0].encode_pdx_words();
    assert_eq!(comp_words[1], ce2_fv);

    // 2. Dispatch sm_86 compute shader consuming weights in VRAM and rendering to swapchain slot.
    let swapchain_vram_0 = 0x0000_0005_0000_0000;
    let swapchain_vram_1 = 0x0000_0005_0200_0000;
    let compute_sem_va = 0x0000_0000_0030_0008;
    let render_done_point = 0x0000_0001_0000_0001u64;

    let launch = Sm86ComputeLaunchDesc {
        kernel: Sm86KernelDesc {
            program_va: 0x0020_0000,
            program_bytes: 512,
            regs_per_thread: 32,
            local_size: [16, 16, 1],
            shared_bytes: 16 * 1024,
            barriers: 2,
            required_bindings: vec![0, 1],
            push_constant_bytes: 16,
        },
        groups: [160, 90, 1],
        root_va: 0x0021_0000,
        qmd_va: 0x0022_0000,
        scratch_va: 0x0080_0000,
        scratch_per_tpc: 0x8000,
        tpc_count: 20,
        bindings: vec![
            StorageBufferBinding {
                binding: 0,
                gpu_va: vram_weights_va,
                byte_size: chunk_bytes as u32,
            },
            StorageBufferBinding {
                binding: 1,
                gpu_va: swapchain_vram_0,
                byte_size: 2560 * 1440 * 4,
            },
        ],
        push_constants: vec![2560, 1440, 0x3f80_0000, 1],
        extra_cbufs: vec![],
        waits: vec![TimelineSemaphoreOp {
            gpu_va: ce2_fence_va,
            value: ce2_fv,
            sysmem_bar: true,
            awaken: false,
        }],
        signal: Some(TimelineSemaphoreOp {
            gpu_va: compute_sem_va,
            value: render_done_point,
            sysmem_bar: true,
            awaken: false,
        }),
        emit_compute_setup: true,
    };

    let built = build_sm86_compute_dispatch(&launch, Some(0x0024_0000)).unwrap();
    // Check root table bindings & push constants match sex-satin ABI.
    assert_eq!(&built.root_words[0..3], &[160, 90, 1]);
    assert_eq!(built.root_words[0x10 / 4], 2560);
    assert_eq!(built.root_words[0x100 / 4], vram_weights_va as u32);
    assert_eq!(built.root_words[0x100 / 4 + 1], (vram_weights_va >> 32) as u32);
    assert_eq!(built.root_words[0x200 / 4], chunk_bytes as u32);
    assert_eq!(built.root_bytes().len(), root::WORDS * 4);
    assert_eq!(built.qmd_bytes().len(), qmd::QMD_BYTES);

    gpu.execute_compute(&launch, &built).unwrap();
    assert_eq!(gpu.compute_fence, render_done_point);
    assert_eq!(gpu.dispatched_qmds, vec![0x0022_0000]);

    // 3. Acquire + QueuePresent + VRR scanout flip on VK_SEXOS_surface.
    let caps = SurfaceCaps {
        surface_id: 42,
        min_image_count: 2,
        max_image_count: 3,
        max_width: 3840,
        max_height: 2160,
        max_refresh_hz: 240,
        min_vrr_refresh_hz: 48,
        supported_formats_mask: SwapchainFormat::ALL_MASK,
        supported_present_modes_mask: PresentMode::ALL_MASK,
        supports_direct_scanout: true,
        supports_vram_scanout: true,
    };
    let stride = 2560 * 4;
    let byte_len = ((u64::from(stride) * 1440) + PAGE_BYTES - 1) & !(PAGE_BYTES - 1);
    let mut pacer = SwapchainPacer::new(
        caps,
        SwapchainConfig {
            surface_id: 42,
            width: 2560,
            height: 1440,
            format: SwapchainFormat::A2Rgb10,
            present_mode: PresentMode::Vrr,
            images: vec![
                SwapchainImageSpec {
                    image_index: 0,
                    backing: ImageBacking::VramDirect,
                    backing_handle: swapchain_vram_0,
                    stride_bytes: stride,
                    byte_len,
                },
                SwapchainImageSpec {
                    image_index: 1,
                    backing: ImageBacking::VramDirect,
                    backing_handle: swapchain_vram_1,
                    stride_bytes: stride,
                    byte_len,
                },
            ],
        },
    )
    .unwrap();

    let acq = pacer.acquire_next_image(2_000, 0).unwrap();
    let (acq_pt, rel_pt) = pacer
        .queue_present(
            acq.image_index,
            PRESENT_FLAG_DIRECT_SCANOUT | PRESENT_FLAG_HDR_METADATA_DIRTY,
            2_500,
        )
        .unwrap();
    assert!(rel_pt > acq_pt);

    // Scanout waits until GPU signals acq_pt.
    assert!(pacer.tick_scanout(2_600, acq_pt - 1).is_none());
    let flip = pacer.tick_scanout(2_700, acq_pt).unwrap();
    assert_eq!(flip.image_index, acq.image_index);
    assert_eq!(flip.backing_handle, swapchain_vram_0);
    assert_eq!(pacer.active_scanout_image(), Some(acq.image_index));

    // Next frame after a long 30 ms stall (< 48 Hz min VRR) triggers LFC counter.
    let acq2 = pacer.acquire_next_image(32_000, 0).unwrap();
    let (acq_pt2, _rel_pt2) = pacer
        .queue_present(acq2.image_index, PRESENT_FLAG_DIRECT_SCANOUT, 32_500)
        .unwrap();
    let flip2 = pacer.tick_scanout(33_000, acq_pt2).unwrap();
    assert_eq!(flip2.released_image, Some((acq.image_index, rel_pt)));
    assert_eq!(pacer.telemetry().lfc_active_frames, 1);
    assert_eq!(pacer.telemetry().frames_presented, 2);
}

#[test]
fn ce2_and_sm86_validation_rejects_bad_inputs() {
    // Bad IOMMU arena configurations.
    assert_eq!(
        IommuArenaWindow::new(0, 0x1000_0000, 4096),
        Err(GdsError::InvalidLoanObject)
    );
    assert_eq!(
        IommuArenaWindow::new(1, 0x1000_0001, 4096),
        Err(GdsError::UnalignedAddress)
    );
    assert_eq!(
        IommuArenaWindow::new(1, 0x1000_0000, MAX_DMA_LEND_WINDOW_BYTES + PAGE_BYTES),
        Err(GdsError::LoanWindowExceeded)
    );

    let arena = IommuArenaWindow::new(1, 0x0000_0001_0000_0000, 8192).unwrap();
    assert_eq!(
        GdsTransferDescriptor::new(
            &arena,
            0,
            0x0000_0004_0000_0000,
            4096,
            0,
            512,
            0x80, // unknown flag
            0x0000_0002_0000_0000,
            1,
        ),
        Err(GdsError::UnknownFlags)
    );
    assert_eq!(
        GdsTransferDescriptor::new(
            &arena,
            0,
            0x0000_0004_0000_0000,
            8192,
            MAX_WIRE_LBA,
            4096,
            GDS_FLAG_CE2_ASYNC,
            0x0000_0002_0000_0000,
            1,
        ),
        Err(GdsError::LbaOverflow)
    );
    assert_eq!(
        GdsTransferDescriptor::new(
            &arena,
            0,
            0x0000_0004_0000_0000,
            4096,
            MAX_WIRE_LBA + 1,
            4096,
            GDS_FLAG_CE2_ASYNC,
            0x0000_0002_0000_0000,
            1,
        ),
        Err(GdsError::LbaOverflow)
    );

    // Bad sm_86 compute launch configurations.
    let valid = Sm86ComputeLaunchDesc {
        kernel: Sm86KernelDesc {
            program_va: 0x0020_0000,
            program_bytes: 128,
            regs_per_thread: 16,
            local_size: [32, 1, 1],
            shared_bytes: 0,
            barriers: 0,
            required_bindings: vec![0],
            push_constant_bytes: 0,
        },
        groups: [1, 1, 1],
        root_va: 0x0021_0000,
        qmd_va: 0x0022_0000,
        scratch_va: 0x0080_0000,
        scratch_per_tpc: 0x8000,
        tpc_count: 20,
        bindings: vec![StorageBufferBinding {
            binding: 0,
            gpu_va: 0x0000_0004_0000_0000,
            byte_size: 4096,
        }],
        push_constants: vec![],
        extra_cbufs: vec![],
        waits: vec![],
        signal: None,
        emit_compute_setup: false,
    };

    let mut missing_binding = valid.clone();
    missing_binding.bindings.clear();
    assert_eq!(
        build_sm86_compute_dispatch(&missing_binding, None),
        Err(ComputeLaunchError::MissingRequiredBinding(0))
    );

    let mut too_many_threads = valid.clone();
    too_many_threads.kernel.local_size = [32, 32, 2]; // 2048 > 1024
    assert_eq!(
        build_sm86_compute_dispatch(&too_many_threads, None),
        Err(ComputeLaunchError::InvalidBlockDim)
    );

    let mut bad_sem = valid.clone();
    bad_sem.signal = Some(TimelineSemaphoreOp {
        gpu_va: 0x0030_0004, // not 8-byte aligned
        value: 1,
        sysmem_bar: true,
        awaken: false,
    });
    assert_eq!(
        build_sm86_compute_dispatch(&bad_sem, None),
        Err(ComputeLaunchError::InvalidSemaphoreAddress)
    );
}

#[test]
fn vk_sexos_surface_fifo_immediate_and_error_cases() {
    let caps = SurfaceCaps {
        surface_id: 7,
        min_image_count: 2,
        max_image_count: 3,
        max_width: 1920,
        max_height: 1080,
        max_refresh_hz: 60,
        min_vrr_refresh_hz: 48,
        supported_formats_mask: SwapchainFormat::Fp16LinearRec2020.bit_mask(),
        supported_present_modes_mask: PresentMode::ALL_MASK,
        supports_direct_scanout: true,
        supports_vram_scanout: false, // force DmaLend only
    };
    let stride = 1920 * 8;
    let byte_len = ((u64::from(stride) * 1080) + PAGE_BYTES - 1) & !(PAGE_BYTES - 1);

    // Reject VramDirect when supports_vram_scanout == false.
    let vram_cfg = SwapchainConfig {
        surface_id: 7,
        width: 1920,
        height: 1080,
        format: SwapchainFormat::Fp16LinearRec2020,
        present_mode: PresentMode::Fifo,
        images: vec![
            SwapchainImageSpec {
                image_index: 0,
                backing: ImageBacking::VramDirect,
                backing_handle: 0x1000_0000,
                stride_bytes: stride,
                byte_len,
            },
            SwapchainImageSpec {
                image_index: 1,
                backing: ImageBacking::VramDirect,
                backing_handle: 0x2000_0000,
                stride_bytes: stride,
                byte_len,
            },
        ],
    };
    assert_eq!(
        SwapchainPacer::new(caps, vram_cfg).err(),
        Some(SwapchainError::InvalidBacking)
    );

    // Valid DmaLend FIFO swapchain.
    let fifo_cfg = SwapchainConfig {
        surface_id: 7,
        width: 1920,
        height: 1080,
        format: SwapchainFormat::Fp16LinearRec2020,
        present_mode: PresentMode::Fifo,
        images: (0..2)
            .map(|i| SwapchainImageSpec {
                image_index: i,
                backing: ImageBacking::DmaLend,
                backing_handle: 0x0000_0001_0000_0000 + u64::from(i) * 0x0200_0000,
                stride_bytes: stride,
                byte_len,
            })
            .collect(),
    };
    let mut pacer = SwapchainPacer::new(caps, fifo_cfg).unwrap();
    let i0 = pacer.acquire_next_image(0, 0).unwrap();
    let i1 = pacer.acquire_next_image(100, 0).unwrap();
    assert_eq!(
        pacer.acquire_next_image(200, 0),
        Err(SwapchainError::NoImageAvailable)
    );

    // Tearing disallowed in FIFO mode.
    assert_eq!(
        pacer.queue_present(
            i0.image_index,
            PRESENT_FLAG_DIRECT_SCANOUT | PRESENT_FLAG_ALLOW_TEARING,
            300,
        ),
        Err(SwapchainError::TearingNotAllowedForMode)
    );

    let (a0, _) = pacer
        .queue_present(i0.image_index, PRESENT_FLAG_DIRECT_SCANOUT, 300)
        .unwrap();
    let (a1, _) = pacer
        .queue_present(i1.image_index, PRESENT_FLAG_DIRECT_SCANOUT, 400)
        .unwrap();

    // First flip succeeds immediately; second waits for 60 Hz period (16666 us).
    let f0 = pacer.tick_scanout(1_000, a1).unwrap();
    assert_eq!(f0.image_index, i0.image_index);
    assert!(pacer.tick_scanout(10_000, a1).is_none());
    let f1 = pacer.tick_scanout(18_000, a1).unwrap();
    assert_eq!(f1.image_index, i1.image_index);
    assert!(a0 < a1);

    // OutOfDate transition blocks further acquires/presents.
    pacer.mark_out_of_date();
    assert_eq!(
        pacer.acquire_next_image(20_000, 0),
        Err(SwapchainError::OutOfDate)
    );
}
