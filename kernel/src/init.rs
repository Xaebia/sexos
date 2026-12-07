use crate::serial_println;
use sex_kernel_rules::init_plan::{
    self, BootServiceIds, BootTelemetryLine, BrowserSourcePlanRow, CoreSpawnLogLine,
    GenesisCapKind, GenesisGrant, GenesisGrantLogLine, OptionalServiceIds, RecorderCandidate,
    SpawnLogKind, SuccessorAppKind,
};

pub static mut SEXDISPLAY_PD_ID: u32 = 0;

// Pure typed INFO over actual BOOT table readback, never a fabricated runtime context.
fn browser_source_task(pd: &crate::capability::ProtectionDomain) -> u32 {
    let task = pd.main_task.load(core::sync::atomic::Ordering::Acquire);
    assert!(!task.is_null(), "BOOT_SOURCE_MAIN_TASK");
    assert_eq!(unsafe { (*task).context.pd_ptr }, pd as *const _, "BOOT_SOURCE_TASK_CONTEXT");
    let id = unsafe { (*task).id };
    assert!(id != 0, "BOOT_SOURCE_TASK_ZERO");
    id
}

fn browser_source_grants(
    holder: &crate::capability::ProtectionDomain,
    plan: sex_pdx::browser_sources::Plan,
) -> (
    sex_pdx::entropy_source::Grant,
    sex_pdx::clock_source::Grant,
    sex_pdx::trust_source::Grant,
) {
    let row = sex_pdx::app_catalog::by_surface(plan.target(), plan.surface())
        .expect("BOOT_SOURCE_CATALOG");
    assert_eq!(row.app, sex_pdx::app_catalog::App::Browser, "BOOT_SOURCE_FAMILY");
    assert_eq!(row.lifecycle_slot, plan.lifecycle_slot(), "BOOT_SOURCE_LIFECYCLE_SLOT");
    let consumer = crate::ipc::DOMAIN_REGISTRY.get(plan.target()).expect("BOOT_SOURCE_CONSUMER");
    let (ht, ct) = (browser_source_task(holder), browser_source_task(consumer));
    init_plan::validate_browser_source_status(
        crate::app_resources::status(holder, plan.lifecycle_slot() as u64, 1),
        plan.target(),
        ct,
        plan.surface(),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let (h, c) = (holder.id, plan.target());
    (
        sex_pdx::entropy_source::Grant {
            holder: sex_pdx::entropy_source::Identity { pd: h, task: ht },
            consumer: sex_pdx::entropy_source::Identity { pd: c, task: ct },
            source: sex_pdx::entropy_source::RDSEED,
        },
        sex_pdx::clock_source::Grant {
            holder: sex_pdx::clock_source::Identity { pd: h, task: ht },
            consumer: sex_pdx::clock_source::Identity { pd: c, task: ct },
            source: sex_pdx::clock_source::CMOS_UTC,
        },
        sex_pdx::trust_source::Grant {
            holder: sex_pdx::trust_source::Identity { pd: h, task: ht },
            consumer: sex_pdx::trust_source::Identity { pd: c, task: ct },
            profile: sex_pdx::trust_config::PROFILE,
        },
    )
}

fn verify_browser_source_grants(
    holder: &crate::capability::ProtectionDomain,
    plan: sex_pdx::browser_sources::Plan,
) -> sex_pdx::trust_source::Info {
    use crate::capability::CapabilityData;
    let expected = browser_source_grants(holder, plan);
    let read = |raw| {
        holder
            .find_capability(
                crate::capability_slot::decode_capability_slot(raw)
                    .expect("BOOT_SOURCE_SLOT_WIDTH"),
            )
            .expect("BOOT_SOURCE_READBACK")
            .data
    };
    let CapabilityData::EntropySource(entropy) = read(plan.entropy_slot()) else {
        panic!("BOOT_SOURCE_ENTROPY_KIND")
    };
    let CapabilityData::ClockSource(clock) = read(plan.clock_slot()) else {
        panic!("BOOT_SOURCE_CLOCK_KIND")
    };
    let CapabilityData::TrustPolicy(trust) = read(plan.trust_slot()) else {
        panic!("BOOT_SOURCE_TRUST_KIND")
    };
    assert_eq!(entropy, expected.0, "BOOT_SOURCE_ENTROPY_READBACK");
    assert_eq!(clock, expected.1, "BOOT_SOURCE_CLOCK_READBACK");
    assert_eq!(trust, expected.2, "BOOT_SOURCE_TRUST_READBACK");
    let available = unsafe {
        core::arch::x86_64::__cpuid(0).eax >= 7
            && core::arch::x86_64::__cpuid_count(7, 0).ebx & (1 << 18) != 0
    };
    let ei = sex_pdx::entropy_source::Info::decode(sex_pdx::entropy_source::invoke(
        Some(&entropy),
        expected.0.holder,
        sex_pdx::entropy_source::INFO,
        [0; 3],
        || available,
        || panic!("BOOT_INFO_SAMPLED_ENTROPY"),
    ))
    .expect("BOOT_SOURCE_ENTROPY_INFO");
    let ci = sex_pdx::clock_source::Info::decode(sex_pdx::clock_source::invoke(
        Some(&clock),
        expected.1.holder,
        sex_pdx::clock_source::INFO,
        [0; 3],
        || panic!("BOOT_INFO_SAMPLED_CLOCK"),
    ))
    .expect("BOOT_SOURCE_CLOCK_INFO");
    let ti = sex_pdx::trust_source::Info::decode(sex_pdx::trust_source::invoke(
        Some(&trust),
        expected.2.holder,
        sex_pdx::trust_source::INFO,
        [0; 3],
    ))
    .expect("BOOT_SOURCE_TRUST_INFO");
    init_plan::check_browser_source_info(
        (expected.0.consumer.pd, expected.0.consumer.task),
        ((ei.consumer.pd, ei.consumer.task), ei.available, available),
        ((ci.consumer.pd, ci.consumer.task), ci.source, sex_pdx::clock_source::CMOS_UTC),
        (
            (ti.consumer.pd, ti.consumer.task),
            (ti.profile, ti.root_bytes, ti.version),
            (
                sex_pdx::trust_config::PROFILE,
                sex_pdx::trust_config::ROOT_DER.len(),
                sex_pdx::trust_config::VERSION,
            ),
        ),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    ti
}

/// BOOT-only service edge for a fresh reserved Browser, with exact registered
/// holder/service context checks and actual table readback before any admission.
fn grant_browser_successor_route(
    pd: &crate::capability::ProtectionDomain,
    slot: u64,
    service: u32,
) {
    use crate::capability::CapabilityData;
    init_plan::validate_browser_route_preconditions(
        crate::ipc::BOOT_PHASE.load(core::sync::atomic::Ordering::Acquire),
        crate::ipc::BootPhase::RegistryBuild as u8,
        sex_pdx::app_catalog::by_target(pd.id)
            .is_some_and(|row| row.app == sex_pdx::app_catalog::App::Browser && row.ordinal != 0),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let task = browser_source_task(pd);
    let target = crate::ipc::DOMAIN_REGISTRY.get(service).expect("BOOT_BROWSER_ROUTE_SERVICE");
    let _ = browser_source_task(target);
    let decoded =
        crate::capability_slot::decode_capability_slot(slot).expect("BOOT_BROWSER_ROUTE_SLOT");
    assert!(pd.find_capability(decoded).is_none(), "BOOT_BROWSER_ROUTE_COLLISION");
    pd.grant_capability(slot, CapabilityData::Domain(service));
    assert!(
        matches!(
            pd.find_capability(decoded).map(|cap| cap.data),
            Some(CapabilityData::Domain(actual)) if actual == service
        ),
        "BOOT_BROWSER_ROUTE_READBACK"
    );
    serial_println!(
        "[boot.browser.service.route] target={} task={} slot={} service={} checked=1 readback=1 runtime_mint=0",
        pd.id, task, slot, service
    );
}

fn app_kind(app: sex_pdx::app_catalog::App) -> SuccessorAppKind {
    match app {
        sex_pdx::app_catalog::App::Quil => SuccessorAppKind::Quil,
        sex_pdx::app_catalog::App::Spindle => SuccessorAppKind::Spindle,
        sex_pdx::app_catalog::App::Browser => SuccessorAppKind::Browser,
        sex_pdx::app_catalog::App::Program => SuccessorAppKind::Program,
    }
}

fn apply_genesis_grant(spec: GenesisGrant) {
    use crate::capability::CapabilityData;
    let pd = if spec.skip_if_absent {
        let Some(pd) =
            (spec.holder != 0).then(|| crate::ipc::DOMAIN_REGISTRY.get(spec.holder)).flatten()
        else {
            return;
        };
        pd
    } else {
        crate::ipc::DOMAIN_REGISTRY.get(spec.holder).expect(spec.missing_err)
    };
    if spec.require_empty {
        assert!(pd.find_capability(spec.slot as u32).is_none(), "{}", spec.collision_err);
    }
    let data = match spec.kind {
        GenesisCapKind::Domain(target) => CapabilityData::Domain(target),
        GenesisCapKind::Power { rights, sets_flusher, sets_firmware, .. } => {
            if sets_flusher {
                crate::hal::acpi::set_flusher(spec.holder);
            }
            if sets_firmware {
                crate::hal::acpi::set_firmware(spec.holder);
            }
            CapabilityData::Power(sex_pdx::power::Grant { holder_pd: spec.holder, rights })
        }
        GenesisCapKind::Machine => {
            CapabilityData::Machine(sex_pdx::vm::Grant { holder_pd: spec.holder })
        }
        GenesisCapKind::SelfCatalog => {
            let task = pd.main_task.load(core::sync::atomic::Ordering::Acquire);
            CapabilityData::AppLifecycle(crate::app_resource_state::LifecycleGrant {
                target_pd: spec.holder,
                task_id: unsafe { (*task).id },
                holder_pd: spec.holder,
                rights: crate::app_resource_state::QUERY,
                ack_bit: 0,
            })
        }
        GenesisCapKind::Observer { target_pd, task_id } => {
            CapabilityData::AppLifecycle(crate::app_resource_state::LifecycleGrant {
                target_pd,
                task_id,
                holder_pd: spec.holder,
                rights: crate::app_resource_state::QUERY,
                ack_bit: 0,
            })
        }
        GenesisCapKind::BarClock => {
            let task = pd.main_task.load(core::sync::atomic::Ordering::Acquire);
            assert!(!task.is_null(), "BOOT_BAR_CLOCK_TASK");
            let id = sex_pdx::clock_source::Identity { pd: spec.holder, task: unsafe { (*task).id } };
            assert_eq!(id, sex_pdx::clock_source::STATUS_BAR, "BOOT_BAR_CLOCK_ROLE");
            serial_println!("{}", BootTelemetryLine::silkbar_clock(id.pd, id.task, spec.slot));
            CapabilityData::ClockSource(sex_pdx::clock_source::Grant {
                holder: id,
                consumer: id,
                source: sex_pdx::clock_source::CMOS_UTC,
            })
        }
    };
    pd.grant_capability(spec.slot, data);
    if spec.has_log() {
        serial_println!("{}", GenesisGrantLogLine(spec));
    }
}

pub fn init() {
    crate::boot_cost::begin();
    // Advance boot phase to allow registry insertion
    unsafe {
        crate::ipc::BOOT_CONTROLLER.advance(crate::ipc::BootPhase::RegistryBuild);
    }

    // Phase 1.5: Populate PRIMARY_GPU_LEASE exactly once
    {
        use crate::graphics::gpu_lease::{select_primary_gpu, PRIMARY_GPU_LEASE};
        if let Some(lease) = select_primary_gpu() {
            *PRIMARY_GPU_LEASE.lock() = Some(lease);
            serial_println!("init: PRIMARY_GPU_LEASE populated");
        }
    }

    let modules = crate::MODULE_REQUEST
        .response()
        .expect("FATAL: Limine returned no modules. Check limine.cfg and ISO layout.");
    serial_println!("init: Found {} Limine modules", modules.modules().len());

    let mut core = BootServiceIds::new();

    // Fixed Spawn Order (Deterministic IDs)
    crate::app_resources::plan_boot_apps(&sex_pdx::app_catalog::TARGETS);
    for spec in init_plan::CORE_SERVICES {
        let domain_id = spec.domain_id;
        let Some(module) = modules.modules().iter().find(|m| m.path().contains(spec.name)) else {
            continue;
        };
        let path = module.path();
        serial_println!("[bootgraph.pd.spawn.begin] pd={}", spec.name);
        let key = sex_pdx::organs::service_key(domain_id);
        let cost = crate::boot_cost::now();
        let spawned = if key != domain_id {
            crate::pd::create::create_boot_domain(path, None, domain_id, key)
        } else {
            pdx_spawn(path, domain_id)
        };
        crate::boot_cost::add(crate::boot_cost::Bucket::Spawn, cost, 1);
        match spawned {
            Ok(id) => {
                serial_println!("✓ Spawned PD {}: {} (Domain {})", id, path, domain_id);
                serial_println!(
                    "[bootgraph.pd.spawn.ok] pd={} id={} pkey={}",
                    spec.name, id, domain_id
                );
                core.record(domain_id, id);
                if domain_id == 1 {
                    unsafe {
                        SEXDISPLAY_PD_ID = id;
                    }
                    let lease = crate::graphics::gpu_lease::claim_primary_for_pd1();
                    let pd_ptr = crate::ipc::DOMAIN_REGISTRY.get(id).expect("PD1 not in registry");
                    let main_task_ptr =
                        (*pd_ptr).main_task.load(core::sync::atomic::Ordering::Acquire);
                    if !main_task_ptr.is_null() {
                        let main_task = unsafe { &mut *main_task_ptr };
                        main_task.ext_init =
                            Some(crate::scheduler::InitArg { display_lease: lease });
                    }
                }
                if spec.log_kind != SpawnLogKind::None {
                    serial_println!("{}", CoreSpawnLogLine { spec, id, path });
                }
            }
            Err(e) => {
                serial_println!("!! Spawn Error {}: {}", path, e);
                serial_println!("[bootgraph.pd.spawn.err] pd={} reason=spawn_failed", spec.name);
            }
        }
    }

    // Every BOOT-reserved successor incarnation in the app catalog, each with
    // its own layout; the boot incarnation's hardware key is reused only after
    // that predecessor has no private translations/custody.
    use sex_pdx::app_catalog::{self as apps, App};
    init_plan::validate_catalog_spawn_order(
        &core,
        apps::boot_incarnation(App::Quil).target,
        apps::boot_incarnation(App::Spindle).target,
        apps::boot_incarnation(App::Browser).target,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    for incarnation in apps::INCARNATIONS.iter().filter(|i| i.ordinal != 0 || i.app == App::Program)
    {
        let key = if incarnation.app == App::Program {
            sex_pdx::organs::program_key(incarnation.ordinal) as u32
        } else {
            apps::boot_incarnation(incarnation.app).target
        };
        let plan = init_plan::plan_successor_spawn(app_kind(incarnation.app), incarnation.target, key)
            .unwrap_or_else(|e| panic!("{e}"));
        let module = modules
            .modules()
            .iter()
            .find(|m| m.path().contains(plan.module_needle))
            .expect("BOOT_SUCCESSOR_MODULE");
        let created = crate::pd::create::create_boot_domain(
            module.path(),
            Some(incarnation.target),
            plan.layout,
            plan.pkey,
        )
        .expect("BOOT_SUCCESSOR");
        assert_eq!(created, incarnation.target, "BOOT_SUCCESSOR_IDENTITY");
    }

    // The ACPI service: firmware AML in ring 3, in the Senses organ (lid, battery,
    // thermal). Optional: without it the kernel still shuts down, restarts and hears
    // the power button from the tables alone.
    // Denim, compressed memory: a program's cold heap pages packed in Denim's own
    // memory. Optional: without it no page ever goes out.
    let mut opt = OptionalServiceIds::new();
    for spec in init_plan::OPTIONAL_SERVICES {
        let Some(m) = modules.modules().iter().find(|m| spec.matches_path(m.path())) else {
            continue;
        };
        match crate::pd::create::create_boot_domain(
            m.path(),
            Some(spec.pd_id),
            spec.pd_id as u8,
            spec.pku_key,
        ) {
            Ok(c) => {
                assert_eq!(c, spec.pd_id, "{}", spec.identity_err);
                serial_println!(
                    "[kernel.spawn.{}] id={} key={} organ={}",
                    spec.name, c, spec.pku_key, spec.organ
                );
                opt.record(spec.slot, c);
            }
            Err(e) => {
                serial_println!("[kernel.spawn.{}] failed={}", spec.name, e);
            }
        }
    }

    // The fixed service routes (`sex_pdx::boot_routes`), made here and never at run time.
    serial_println!("[bootgraph.phase25.begin]");
    init_plan::validate_genesis_identities(
        &core,
        sex_pdx::display_ready::DISPLAY_PD_ID,
        sex_pdx::shell_ready::SHELL_PD_ID,
        sex_pdx::shell_ready::INPUT_PD_ID,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    grant_routes(&sex_pdx::boot_routes::EARLY, core.as_route_ids());

    // Discrete GPUs no driver owns yet are powered off before leases are made.
    crate::hal::dgpu::init(opt.gpu != 0);

    // Hardware discovery and driver lease routing.
    // Includes XHCI discovery + lease to sexusb (slot SLOT_USB_HOST) when present.
    if core.drive() != 0 && core.display() != 0 {
        crate::devmgr::init(
            core.drive(),
            core.display(),
            core.usb(),
            core.net(),
            core.bell(),
            core.input(),
            opt.gpu,
        );
    }

    grant_routes(&sex_pdx::boot_routes::LATE, core.as_route_ids());
    serial_println!(
        "[kernel.sexnet.passive] spawned={} id={} slot_net_grant=0 browser_network=0",
        if core.net() != 0 { 1u64 } else { 0u64 },
        core.net() as u64
    );
    serial_println!("[bootgraph.phase25.complete]");
    // sexnet asks the network for the time (SNTP) and alone may set civil time.
    crate::clock_source::KEEPER.store(core.net(), core::sync::atomic::Ordering::Release);
    crate::boot_network::init(core.net());

    // Hand framebuffer to sexdisplay: Limine fb.address is ALREADY VIRTUAL.
    if core.display() != 0 {
        use crate::ipc::DOMAIN_REGISTRY;
        if let Some(fb_res) = crate::FB_REQUEST.response() {
            if let Some(fb) = fb_res.framebuffers().iter().next() {
                // Display's private frames are packed; the scanout may pad its rows.
                let fb_addr = fb.address() as u64;
                let plan = init_plan::plan_framebuffer_handoff(
                    fb_addr, fb.width, fb.height, fb.pitch, fb.bpp,
                )
                .unwrap_or_else(|e| panic!("{e}"));
                let layout =
                    sex_pdx::display_frames::Layout::new(fb.width, fb.height, plan.packed_pitch)
                        .expect("BOOT_DISPLAY_FRAME_GEOMETRY");
                let physical = sex_pdx::display_boot::Physical::from_edid(
                    fb.edid(),
                    fb.width as u32,
                    fb.height as u32,
                );
                report_display_modes(fb_res, fb.width, fb.height, physical);
                crate::boot_memory::init_display_frames(core.display(), layout);
                crate::boot_display::init(crate::boot_display_state::Info {
                    display: core.display(),
                    shell: core.shell(),
                    input: core.input(),
                    address: fb_addr,
                    width: fb.width as u32,
                    height: fb.height as u32,
                    pitch: fb.pitch as u32,
                    physical: physical.pack(),
                });

                // Remap FB pages USER_ACCESSIBLE — Ring-3 sexdisplay can't write without this.
                {
                    // Use manual page-table walk that handles huge pages (2MiB, 1GiB).
                    // The old mapper.update_flags(Page<Size4KiB>) silently returns
                    // Err(ParentEntryHugePage) when the framebuffer is mapped with huge pages,
                    // leaving USER_ACCESSIBLE unset and causing #GP from ring 3.
                    let pkey =
                        DOMAIN_REGISTRY.get(core.display()).expect("BOOT_DISPLAY_DOMAIN").pku_key;
                    for va in (plan.remap_start..plan.remap_end).step_by(4096) {
                        unsafe {
                            crate::pku::set_page_user_accessible(va, pkey);
                        }
                    }
                    serial_println!(
                        "init: FB remapped USER_ACCESSIBLE ({:#x}, {} bytes) key={}",
                        fb_addr, plan.fb_size, pkey
                    );
                }

                if let Some(pd) = DOMAIN_REGISTRY.get(core.display()) {
                    // Kind 0x11 from domain 1: address, width | height << 32, pitch in pixels.
                    pd.inbox.post(plan.inbox_msg, 0, || true);
                    serial_println!(
                        "init: FB handed to sexdisplay ({}x{} @ {:#x})",
                        fb.width, fb.height, fb_addr
                    );
                }
            }
        }
    }

    // Final BOOT_DAG memory edges precede sealing and every task admission.
    crate::boot_memory::init(core.drive(), core.display(), core.usb(), core.net(), core.files());
    crate::boot_memory::init_bluetooth(
        core.usb(),
        opt.cufflinks,
        core.files(),
        core.bell(),
        core.shell(),
    );
    crate::boot_memory::init_usb_uvc(core.usb(), opt.uvc);
    // UEFI firmware leaves network controllers bus-mastering (OVMF does, with or without
    // a network option ROM). The network service proves custody of a NIC only from idle,
    // so it gets its controllers as a restarted run does: bus mastering off first.
    if core.net() != 0 {
        if let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(core.net()) {
            crate::pci_command::quiesce(pd);
        }
    }
    crate::boot_memory::init_documents(core.files(), sex_pdx::app_catalog::QUIL_TARGETS);
    init_plan::validate_uiir_domains(&core, sex_pdx::uiir::SHELL_PD, sex_pdx::uiir::DISPLAY_PD)
        .unwrap_or_else(|e| panic!("{e}"));
    crate::boot_memory::init_uiir(core.shell(), core.display());
    crate::boot_memory::init_text_regions(core.display());
    crate::boot_memory::init_pixel_regions(core.display());
    crate::boot_memory::init_font_pack(core.display(), core.shell());
    crate::boot_memory::init_screen_capture(core.display());
    crate::boot_memory::init_screen_share(core.display());
    // Recorder authority exists only in the explicit profile with a retained,
    // exact image source and a uniquely private reusable key.
    let recorder_source = if sex_pdx::desktop_recording::ENABLED {
        let to_cand = |r: &apps::Incarnation| {
            let key = if r.app == App::Program { sex_pdx::organs::program_key(r.ordinal) } else { 0 };
            RecorderCandidate::new(r.app == App::Program, r.ordinal, r.target, key)
        };
        let row = apps::by_target(sex_pdx::desktop_recording::TARGET).expect("BOOT_RECORD_ROW");
        let all: [RecorderCandidate; apps::INCARNATIONS.len()] =
            core::array::from_fn(|i| to_cand(&apps::INCARNATIONS[i]));
        // The key5 anchor shares genesis only; normal successor admission
        // requires its complete retirement before row42 can execute/capture.
        init_plan::validate_recorder_profile(
            to_cand(row),
            apps::predecessor(row).map(to_cand),
            &all,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let image = init_plan::select_unique_by(
            modules.modules(),
            |m| m.path().ends_with("/programs/record"),
            "BOOT_RECORD_IMAGE_REQUIRED",
            "BOOT_RECORD_IMAGE_AMBIGUOUS",
        )
        .unwrap_or_else(|e| panic!("{e}"));
        Some(crate::boot_memory::retain_image_source(image.data()))
    } else {
        None
    };
    if recorder_source.is_some() {
        crate::boot_memory::init_recording_capture(core.display());
    }

    crate::boot_memory::init_sound_rings(core.bell());
    crate::boot_memory::init_usb_audio(core.bell(), core.usb());
    crate::boot_memory::init_program_image(core.files());
    crate::boot_memory::init_fs_regions(core.files());
    // Denim's store grows with what it holds.
    crate::service_memory::reserve(opt.denim);
    crate::boot_memory::init_boot_image(core.files());
    crate::boot_memory::init_boot_facts(core.files());
    crate::boot_memory::init_web_regions(core.net());
    crate::program_tenancy::claim_regions();
    // Service restart snapshots: Net, Files, Input, Bell, Display, Shell, Denim,
    // Saddle, Drive, USB, ACPI, Cufflinks, GPU.
    const _: () = assert!(crate::service_restart::SADDLE_PD == sex_pdx::pci_command::SADDLE_PD);
    for (id, dom) in init_plan::restart_capture_plan(&core, &opt) {
        crate::service_restart::capture(id, dom);
    }
    crate::program_records::init(core.shell());
    apply_genesis_grant(init_plan::shell_program_store_grant(&core));
    init_plan::validate_paging_domains(&core).unwrap_or_else(|e| panic!("{e}"));
    // Replace the client's initial self-management edge at static genesis.
    // The capability graph remains sealed throughout runtime fault recovery.
    // Kaleidoscope waits for Bell's normal service reply after Bell's paging
    // exercise. Native app service routes and Shell close requests are immutable
    // genesis edges; no runtime lookup/mint.
    let paging_and_app_grants = init_plan::paging_and_app_genesis_grants(&core);
    for grant in &paging_and_app_grants[..6] {
        apply_genesis_grant(*grant);
    }
    crate::boot_memory::init_paging(core.sext(), [core.kaleido(), core.bell()]);
    for grant in &paging_and_app_grants[6..] {
        apply_genesis_grant(*grant);
    }
    crate::app_resources::init(
        core.sext(),
        core.shell(),
        &sex_pdx::app_catalog::CONTENT,
        [core.shell(), core.display(), core.files(), core.net(), core.bell()],
    );
    // Each successor's service edges and Shell's close/route edges to it.
    for incarnation in
        sex_pdx::app_catalog::INCARNATIONS.iter().filter(|i| i.ordinal != 0 || i.app == App::Program)
    {
        let (grants, count) = init_plan::successor_grants(
            app_kind(incarnation.app),
            incarnation.target,
            incarnation.close_slot,
            incarnation.route_slot,
            &core,
        );
        // Every route slot must still be empty; nothing may collide.
        for grant in &grants[..count - 2] {
            apply_genesis_grant(*grant);
        }
        if incarnation.app == App::Browser {
            // Normal Browser startup and typed source protocols use Net. Bell
            // supports the existing configured cleanup exercise; successors do
            // not inherit the original's demand-paging grant or private leaves.
            let pd = crate::ipc::DOMAIN_REGISTRY.get(incarnation.target).unwrap();
            grant_browser_successor_route(pd, sex_pdx::SLOT_NET, core.net());
            grant_browser_successor_route(pd, sex_pdx::SLOT_BELL, core.bell());
        }
        for grant in &grants[count - 2..count] {
            apply_genesis_grant(*grant);
        }
    }
    for id in sex_pdx::app_catalog::TARGETS {
        apply_genesis_grant(init_plan::self_catalog_grant(id));
    }
    // All plans describe actual catalog Browsers. Preflight all slots before writing.
    init_plan::validate_source_genesis(
        crate::ipc::BOOT_PHASE.load(core::sync::atomic::Ordering::Acquire),
        crate::ipc::BootPhase::RegistryBuild as u8,
        core.net(),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let seed_holder = crate::ipc::DOMAIN_REGISTRY.get(core.net()).expect("BOOT_SEED_HOLDER");
    for plan in sex_pdx::browser_sources::PLANS.iter().copied() {
        let _ = browser_source_grants(seed_holder, plan);
    }
    let plan_rows: [BrowserSourcePlanRow; sex_pdx::browser_sources::PLANS.len()] =
        core::array::from_fn(|i| {
            let p = sex_pdx::browser_sources::PLANS[i];
            BrowserSourcePlanRow::new(
                p.target(),
                p.surface(),
                p.entropy_slot(),
                p.clock_slot(),
                p.trust_slot(),
            )
        });
    init_plan::preflight_browser_source_plans(
        &plan_rows,
        sex_pdx::app_catalog::count(App::Browser),
        crate::capability_slot::decode_capability_slot,
        |decoded| seed_holder.find_capability(decoded).is_some(),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    for plan in sex_pdx::browser_sources::PLANS.iter().copied() {
        let (seed_grant, clock_grant, trust_grant) = browser_source_grants(seed_holder, plan);
        seed_holder.grant_capability(
            plan.entropy_slot(),
            crate::capability::CapabilityData::EntropySource(seed_grant),
        );
        seed_holder.grant_capability(
            plan.clock_slot(),
            crate::capability::CapabilityData::ClockSource(clock_grant),
        );
        seed_holder.grant_capability(
            plan.trust_slot(),
            crate::capability::CapabilityData::TrustPolicy(trust_grant),
        );
        verify_browser_source_grants(seed_holder, plan);
        serial_println!(
            "{}",
            BootTelemetryLine::entropy(
                core.net(),
                seed_grant.holder.task,
                plan.entropy_slot(),
                plan.target(),
                seed_grant.consumer.task,
                sex_pdx::entropy_source::ATTEMPTS,
            )
        );
        serial_println!(
            "{}",
            BootTelemetryLine::clock(
                core.net(),
                clock_grant.holder.task,
                plan.clock_slot(),
                plan.target(),
                clock_grant.consumer.task,
            )
        );
    }
    // Independent, exact BOOT source for the status-bar publisher. Its bounded
    // read mechanism supplies explicit snapshots; neither timer cadence nor
    // renderer fallback confers civil-time authority.
    // Power: Shell may ask to shut down or restart, Files flushes first, the bar and the
    // panel (Display draws the battery) read sensors.
    for grant in init_plan::power_grant_plan(&core, opt.acpi) {
        apply_genesis_grant(grant);
    }
    // ACPI finds the touchpad (firmware alone knows its bus and address) and tells Input.
    if let Some(grant) = init_plan::touchpad_route_grant(&core, opt.acpi) {
        apply_genesis_grant(grant);
    }
    apply_genesis_grant(init_plan::bar_clock_grant(&core));
    for plan in sex_pdx::browser_sources::PLANS.iter().copied() {
        let (_, _, trust_grant) = browser_source_grants(seed_holder, plan);
        serial_println!(
            "{}",
            BootTelemetryLine::trust_policy(
                core.net(),
                trust_grant.holder.task,
                plan.trust_slot(),
                plan.target(),
                trust_grant.consumer.task,
                trust_grant.profile,
                sex_pdx::trust_config::ROOT_DER.len(),
            )
        );
        init_plan::validate_tls_boot_profile(
            sex_pdx::network_config::HOST_NAME,
            sex_pdx::trust_config::EXPECTED_NAME.as_bytes(),
            sex_pdx::network_config::Config::CONTROLLED.tls_endpoint().is_some(),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        serial_println!(
            "{}",
            BootTelemetryLine::network_tls(
                core.net(),
                trust_grant.holder.task,
                plan.target(),
                trust_grant.consumer.task,
            )
        );
    }
    // Two finite Spindle incarnations share only the fixed peer service edge.
    // This is BOOT genesis; neither app receives NIC metadata or config rights.
    assert!(core.net() != 0, "BOOT_SPINDLE_NETWORK_SERVICE");
    for target in sex_pdx::app_catalog::INCARNATIONS
        .iter()
        .filter(|i| i.app == App::Spindle)
        .map(|i| i.target)
    {
        for grant in init_plan::spindle_row_grants(target, &core) {
            apply_genesis_grant(grant);
        }
        let pd = crate::ipc::DOMAIN_REGISTRY.get(target).unwrap();
        let task = pd.main_task.load(core::sync::atomic::Ordering::Acquire);
        serial_println!(
            "[boot.spindle.net.route] target={} task={} slot=18 service={} fixed_peer=1 nic_metadata=0 runtime_mint=0",
            target, unsafe { (*task).id }, core.net()
        );
    }
    // Program rows hold the same fixed peer edge; the network service serves only the runs
    // Shell binds, and Shell holds a route there for that alone.
    // Drag: a program run may make VMs from its own heap pages (sex_pdx::vm, syscall 110).
    // Bell plays a program's sound from that program's own ring; the edge carries
    // only "my ring has sound" and Bell's own tone and notice calls.
    for row in sex_pdx::app_catalog::INCARNATIONS.iter().filter(|i| i.app == App::Program) {
        let (grants, count) = init_plan::program_row_grants(row.target, &core);
        for grant in &grants[..count] {
            apply_genesis_grant(*grant);
        }
    }
    // Leeloo keychain grants (sex_config::keychain::NET_OP): values go to the network
    // service from Files, never through the app whose request they fill.
    for grant in init_plan::post_program_static_grants(&core) {
        apply_genesis_grant(grant);
    }
    // One-shot activation chain: each successor is bound to its exact predecessor.
    for incarnation in sex_pdx::app_catalog::INCARNATIONS.iter().filter(|i| i.ordinal != 0) {
        let predecessor =
            sex_pdx::app_catalog::predecessor(incarnation).expect("BOOT_SUCCESSOR_PREDECESSOR");
        crate::app_resources::reserve_successor_from(
            predecessor.target,
            incarnation.target,
            core.shell(),
            incarnation.activation_slot.expect("BOOT_SUCCESSOR_ACTIVATION_SLOT"),
            if incarnation.target == sex_pdx::desktop_recording::TARGET {
                recorder_source
            } else {
                None
            },
        );
    }
    // Linen serves Spindle's existing async list/open/search route. A read-only
    // lifecycle observer fences queued requests after death without owning an ACK.
    let mut history_participants =
        [sex_pdx::history_recovery::Participant::EMPTY; sex_pdx::app_catalog::SPINDLE_COUNT];
    for (index, row) in sex_pdx::app_catalog::spindle_views().enumerate() {
        let domain = crate::ipc::DOMAIN_REGISTRY.get(row.target).expect("BOOT_HISTORY_DOMAIN");
        let main = domain.main_task.load(core::sync::atomic::Ordering::Acquire);
        assert!(!main.is_null(), "BOOT_HISTORY_MAIN_TASK");
        let task = unsafe { (*main).id };
        history_participants[index] =
            sex_pdx::history_recovery::Participant { target: row.target, task };
        apply_genesis_grant(init_plan::linen_observer_grant(
            core.linen(),
            row.target,
            task,
            row.lifecycle_slot as u64,
        ));
    }
    let files = crate::ipc::DOMAIN_REGISTRY.get(core.files()).expect("BOOT_HISTORY_FILES");
    assert!(files.find_capability(sex_pdx::history_recovery::SLOT as u32).is_none());
    let history_grant = sex_pdx::history_recovery::Grant {
        holder: core.files(),
        logical: sex_pdx::app_catalog::SPINDLE_TARGETS[0],
        participants: history_participants,
        base: sex_pdx::SPINDLE_HISTORY_BASE_LBA,
        sectors: sex_pdx::SPINDLE_HISTORY_SECTORS,
    };
    assert!(history_grant.valid(), "BOOT_HISTORY_ROSTER_INVALID");
    files.grant_capability(
        sex_pdx::history_recovery::SLOT as u64,
        crate::capability::CapabilityData::HistoryRecovery(history_grant),
    );
    // Compare every published field with the capability actually inserted.
    for kind in 0..history_participants.len() as u64 + 2 {
        assert_eq!(
            crate::history_recovery::query(
                &files,
                sex_pdx::history_recovery::SLOT as u64,
                kind
            ),
            history_grant.query(core.files(), kind),
            "BOOT_HISTORY_HELD_QUERY_MISMATCH"
        );
    }
    init_plan::validate_capability_budget(core::mem::size_of::<crate::capability::CapabilityData>())
        .unwrap_or_else(|e| panic!("{e}"));
    serial_println!(
        "{}",
        BootTelemetryLine::history_layout(
            core::mem::size_of::<sex_pdx::history_recovery::Grant>(),
            core::mem::size_of::<crate::capability::CapabilityData>(),
            core::mem::size_of::<crate::capability::Capability>(),
            history_participants.len(),
        )
    );
    serial_println!(
        "{}",
        BootTelemetryLine::history_recovery(
            core.files(),
            sex_pdx::history_recovery::SLOT,
            history_grant.logical,
            history_participants.len(),
            sex_pdx::history_recovery::VERSION,
            history_grant.base,
            history_grant.sectors,
        )
    );
    for (index, p) in history_participants.iter().enumerate() {
        serial_println!("{}", BootTelemetryLine::history_participant(index, p.target, p.task, core.files()));
    }
    crate::app_resources::audit_boot_catalog(core.shell());
    crate::scheduler::seal_self_wait_inventory();
    for plan in sex_pdx::browser_sources::PLANS.iter().copied() {
        let info = verify_browser_source_grants(seed_holder, plan);
        serial_println!(
            "{}",
            BootTelemetryLine::readback(
                core.net(),
                plan.target(),
                plan.entropy_slot(),
                plan.clock_slot(),
                plan.trust_slot(),
                info.profile,
                info.root_bytes,
                info.version,
            )
        );
    }
    // Every device lease and DMA pool exists now: give each driver its DMA domain.
    crate::iommu::init_boot();
    crate::boot_memory::seal_all();

    // Snapshot the actual kernel heap after all reserved images/grants exist.
    // Drop its allocator guard before formatting/serial I/O. This is heap
    // accounting at this BOOT point, not a physical free-frame watermark.
    crate::memory::kheap::ensure_headroom(32 * 1024 * 1024);
    let (heap_bytes, heap_used, heap_free) = {
        let heap = crate::ALLOCATOR.lock();
        (heap.size(), heap.used(), heap.free())
    };
    init_plan::validate_heap_budget(heap_bytes, heap_used, heap_free)
        .unwrap_or_else(|e| panic!("{e}"));
    serial_println!(
        "[boot.heap.budget] bytes={} used={} free={} limit={} apps={} point=after_grant_seal allocator_lock_released=1 physical_free_frames=unmeasured",
        heap_bytes, heap_used, heap_free, crate::memory::kheap::limit(), apps::COUNT
    );

    serial_println!("init: Revoking kernel write access...");

    // The old BOOT text apps (the diagnostic reader, Linen's object list, Quil's
    // text console) keep their BOOT identity and grants on the physical desktop,
    // but their tasks stay dormant: no window, no boot proofs, no disk traffic
    // ahead of the Shell's settings read. Kaleidoscope, Loom and Quil run as programs.
    let quiet = sex_pdx::display_boot::quiet_desktop();
    for pd_id in 1..crate::program_records::BASE {
        let n = init_plan::boot_domain_name(pd_id);
        if core.is_quiet_desktop_dormant(pd_id, quiet) {
            serial_println!("[bootgraph.boot.dormant] target={n} id={pd_id} reason=quiet_desktop");
            continue;
        }
        if let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(pd_id) {
            if !crate::app_resources::activation_permitted(pd_id) {
                continue;
            }
            let task_ptr = pd.main_task.load(core::sync::atomic::Ordering::Acquire);
            if !task_ptr.is_null() {
                let rip = unsafe { (*task_ptr).context.rip };
                serial_println!("[bootgraph.boot.handoff] target={n} id={pd_id} entry={rip:#x}");
                assert!(
                    crate::scheduler::SCHEDULERS[0].activate_task(task_ptr),
                    "BOOT_TASK_ALREADY_ADMITTED_OR_UNCONSTRUCTED"
                );
                // SCHEDULER_TICK_PD8_PF_FLAKE_V1 phase-2: task ptr + pd_ptr
                // field address, for hardware-watchpoint corruption capture.
                let t = task_ptr as u64;
                let f = unsafe { core::ptr::addr_of!((*task_ptr).context.pd_ptr) as u64 };
                serial_println!("scheduler.enqueue pd_id={pd_id} task={t:#x} pdptr_field={f:#x}");
            }
        }
    }

    unsafe {
        crate::ipc::BOOT_CONTROLLER.advance(crate::ipc::BootPhase::RegistryFrozen);
        crate::ipc::BOOT_CONTROLLER.advance(crate::ipc::BootPhase::SchedulerArmed);
        crate::ipc::BOOT_CONTROLLER.advance(crate::ipc::BootPhase::SchedulerRunning);
    }

    crate::boot_cost::report();
    serial_println!("init: Ready for Scheduler.");
}

/// Makes each route of a BOOT table whose services are present, and logs it.
fn grant_routes(routes: &[sex_pdx::boot_routes::Route], ids: &sex_pdx::boot_routes::Ids) {
    use sex_pdx::boot_routes::{Target, FRESH};
    let mut log = |line: &str| {
        serial_println!("{}", line);
    };
    for route in routes {
        let held = route
            .ends(ids)
            .and_then(|(to, target)| Some((crate::ipc::DOMAIN_REGISTRY.get(to)?, to, target)));
        let Some((pd, to, target)) = held else {
            route.absent(ids, &mut log);
            continue;
        };
        // A route marked FRESH never replaces a capability: BOOT stops instead.
        assert!(
            route.flags & FRESH == 0 || pd.find_capability(route.slot as u32).is_none(),
            "BOOT_ROUTE_SLOT_OCCUPIED"
        );
        pd.grant_capability(
            route.slot,
            match route.target {
                Target::Domain(_) => crate::capability::CapabilityData::Domain(target),
                Target::InputRing => crate::capability::CapabilityData::InputRing,
            },
        );
        route.granted(to, target, &mut log);
    }
}

fn pdx_spawn(name: &str, domain_id: u8) -> Result<u32, &'static str> {
    use crate::pd::create::create_protection_domain;
    create_protection_domain(name, None, domain_id)
}

/// Log the mode the firmware set, the monitor's size and the scale chosen, and
/// the other modes on offer (the boot menu's native entry takes the monitor's
/// own preferred mode).
fn report_display_modes(
    fb_res: &limine::request::FramebufferResponse,
    width: u64,
    height: u64,
    physical: sex_pdx::display_boot::Physical,
) {
    let modes = fb_res.framebuffers_rev1().and_then(|f| f.first().map(|fb| fb.modes())).unwrap_or(&[]);
    let largest = init_plan::select_largest_32bpp_mode(
        modes.iter().map(|m| (m.width, m.height, m.bpp)),
        (width, height),
    );
    serial_println!(
        "[display.mode] width={} height={} modes={} largest={}x{} width_mm={} height_mm={} scale={}",
        width, height, modes.len(), largest.0, largest.1, physical.width_mm, physical.height_mm, physical.scale
    );
}
