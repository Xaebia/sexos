# SPDX-License-Identifier: GPL-3.0-only
"""Reviewed source pins for check_self_wait.py, one per line.

Add a pin as one new line, with a blank line around it, anywhere among the
others: .gitattributes merges this file with merge=union, so two branches that
each add a pin keep both instead of conflicting. Never edit or reorder lines in
place; to retire a pin, delete its line. Order within a kind does not matter.

  ('timed', path, sha256 or wait-v1 fingerprint),  # why it was reviewed
      a reviewed timed-wait causal source (APPROVED_TIMED_WAIT_SOURCES)
  ('tree', '', sha256),  # why
      a reviewed whole kernel Rust tree digest, kept as a review receipt
  ('observer', path, sha256 or wait-v2 fingerprint),  # why
      a reviewed passive wait-observer source (PASSIVE_OBSERVER_SOURCES)
  ('acpi', sha256 of servers/sexacpi/src/main.rs, sha256 of crates/sex-pdx/src/power.rs),  # why
      a reviewed ACPI auxiliary cohort (ACPI_AUX_COHORTS): the two files together

Do not write a pin by hand: review the change, then run
  python3 scripts/self_wait_pin.py add KIND PATH "why it is safe"
which computes the fingerprint and inserts the line. `python3 scripts/self_wait_pin.py
check` lists every stale source with the exact command to re-pin it.
"""
PINS = (
    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:63e0e06fdf812f3ac08897c60e6cf87fa1d2f4a29e9230769c7825477847e968'),  # Kernel Slice 2: document current_ctx_ptr inline Task::context invariant in page_fault_handler; timer/wait unchanged., 2026-12-18

    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:294b66f8495909f9c74b063d4ec7dd91d7454f3320782aeb34b665022fbbadb5'),  # Kernel Slice 2: deduplicate page_fault_handler save_user_frame + kill teardown and drop unused faulted_task_halt; timer/wait unchanged., 2026-12-18

    ('observer', 'kernel/src/crash_log.rs', 'fa5f899acb2eaa7b913047c5401711ff55ce0a589148be7fdfd6c8d90fdb6016'),  # Merge #1544 + #1545 (ring-3 formatting fields in Record); observer semantics unchanged., 2026-12-18

    ('timed', 'kernel/src/smp.rs', '6c89301da1819329c9fcf0ec55aac5060e5b9be7e1def04a22caf0c2fd064beb'),  # Merge #1544 + #1545 (AP park/S3 resume + flush_pages_local removal); wait invariants unchanged., 2026-12-18

    ('timed', 'apps/spindle/src/main.rs', '45873c704c6f28301824c8e70b8071256cd7566bf8c84e4b2b2c0615e77a2bc2'),  # Merge #1544 + #1545 (who/since + ring-3 fault/restart formatting); wait/sleep bounds unchanged., 2026-12-18
    ('acpi', '47c916a1798df13d2077fc20dc4f327b010d1b07abe0965a49a4a83022f7b931', '82700d92f99c657a860081b6c690412378a6c8beb414cdba2dbc513477498ea5'),  # uses sex_kernel_rules::self_wait::tickless_sleep_coalesced_ms, Dekker SeqCst closure, sex_idle::summarize_usage, and psr_disabled boot flag, 2026-12-18

    ('timed', 'servers/sexnet/src/main.rs', '72a31af10243aa0518c11e3085b404fad8cab035d3c91edb425125c158fb07f6'),  # idle Wi-Fi PS 16-tick bounded branch preserves exact 2-tick clock envelope, 2026-12-18

    ('observer', 'kernel/src/cpu_account.rs', 'a8338707f62a73b99f026eb3d2260058e01645394d3af6da946f74d8f652685d'),  # idle_wakeups_authorized enforces wire::idle_wakeups_allowed before reading counters, 2026-12-18

    ('observer', 'crates/sex-pdx/src/system_stats.rs', '33f25c947bc23ad806eb21d7a14af3799eb582e5e3394a362486546494686fe8'),  # idle_wakeups_allowed + OP_IDLE_WAKEUPS gated on Shell/Spindle/Power(PROFILE|REQUEST|FIRMWARE), 2026-12-18

    ('observer', 'kernel/src/cpu_account.rs', '47d1ba5bcefa74879b0b15cd28df49e762c5271944f1e7297953dee25b7e1fad'),  # read-only OP_IDLE_WAKEUPS dispatch returning numeric idle/timer counters, 2026-12-18

    ('observer', 'crates/sex-pdx/src/system_stats.rs', '5b47492349d66ffc551822118f194ce702adde5a85bacc892a2a09c564ba8ad3'),  # read-only OP_IDLE_WAKEUPS numeric counter query matching OP_OVERVIEW, 2026-12-18

    ('timed', 'kernel/src/syscalls/mod.rs', 'fn-v1:818123de1fa7e7418a680ab84cea061736a798203badf246e7321cbba9a60387'),  # wake_timekeeper_within sends WAKE_VECTOR only after wait_for_message_ticks arms deadline, 2026-12-18

    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:677c5902747e55a08d7c46da283c448179e456a269dc03cd700fee446ebb7b84'),  # record_timer_irq relaxed increment only; timer deadlines untouched, 2026-12-18

    ('acpi', '489f5d5333e938c1725e922d91f3875967a948a90d8fdb21ec8694bbfe36aa91', 'a5a0416946e7362580065f1e70ab78c15c5d87d11dac9bbbb5cfca54f0e680fe'),  # coalesced tickless idle sleep (250ms BSP, 1000ms AP) + wake_timekeeper_within + idle_wakeups counter, 2026-12-18

    ('timed', 'servers/sexnet/src/main.rs', 'a5d545d438644684400a24ccd8ab2ca49a8ffe9879f5e4ce8c33fe43d7fb61f5'),  # idle Wi-Fi PS relaxes 2-tick poll to 16 ticks, snaps back to 2 on traffic/IPC, 2026-12-18

    ('acpi', '49c7a0910553c46f9c54838dbb964d2e48cd7a448afe82e085b1f03e35cadef2', 'a5a0416946e7362580065f1e70ab78c15c5d87d11dac9bbbb5cfca54f0e680fe'),  # PR #1544+#1528 merge: unified RAPL=8 with raw_32|esu<<32 reply and PLATYPUS PROFILE check; wait invariants unchanged, 2026-12-18

    ('timed', 'apps/spindle/src/main.rs', '9f6cce9388dbf227a6ded573d3888fcce1f9d71bbf3ddd954d89643f62999891'),  # PR #1544+#1530 merge: unified crashes parser; sleep_command wait invariant unchanged, 2026-12-18

    ('acpi', '49c7a0910553c46f9c54838dbb964d2e48cd7a448afe82e085b1f03e35cadef2', 'a809a59abf7832c5e7be9c387a540d385cb18daca765af36f0f3db08b527936f'),  # MW3 Lane 5: restricted power::RAPL against PLATYPUS (PROFILE full, FIRMWARE idle-only, SENSE/REQUEST denied), 2026-12-18

    ('timed', 'servers/sexnet/src/main.rs', 'ac4387325cca2d482fa910350afb0f1b2f8b13f15acdb0fabcb4f413a46ccb93'),  # MW3 Lane 5 + #1514 program pool merge: timed wait invariant unchanged (OP_DEVICE_SLEEP D3HOT|PME_WAKE + program pool routes), 2026-12-18

    ('acpi', '49c7a0910553c46f9c54838dbb964d2e48cd7a448afe82e085b1f03e35cadef2', '786315ee065a94018a753b2ba1564f192b0f4271a9baad6363444af1bd5ca061'),  # MW3 Lane 5: added DEFAULT_SLEEP_TIERS const in crates/sex-pdx/src/power.rs; power state contract preserved, 2026-12-18

    ('acpi', '15f0ea9dd894be2cfcbd9627643713848c9604a22015a67aa74218345334299c', '0d7d49b6a0b9acf39a55d00f3c682c59a1fc87fd4298719334795137438ced5f'),  # MW3 Lane 5: const tier_shift for sleep_tier_of/pack_sleep_tiers in crates/sex-pdx/src/power.rs; power state contract preserved, 2026-12-18

    ('acpi', '15f0ea9dd894be2cfcbd9627643713848c9604a22015a67aa74218345334299c', 'c0e171035ea544a73b39325ff2c4a9612c5ac403631af5026bc495cb82c9d3d6'),  # MW3 Lane 5: added sleep_tier_of/pack_sleep_tiers in crates/sex-pdx/src/power.rs; power state contract preserved, 2026-12-18

    ('timed', 'servers/sexusb/src/main.rs', 'b97839e5b77b8ae6ce07dc4669a38e1ed689fd97d6f90aff6e7f1a177936307f'),  # MW3 Lane 5: wired OP_SLEEP_ACK in OP_DEVICE_SLEEP handler; USB event loop unchanged, 2026-12-18

    ('timed', 'servers/sexnet/src/main.rs', '79203b890b7a1ddafe5e60e0149121729bc36bd3f89bb196210dcfd8745c54f3'),  # MW3 Lane 5: wired PME_WAKE D3hot/D0 in OP_DEVICE_SLEEP handler; event wait unchanged, 2026-12-18

    ('timed', 'kernel/src/smp.rs', '4c974bf30ab193e755bb303518e522e7140831b63629ce44db719e6998379177'),  # MW3 Lane 5: added per-AP S3 resume context/entry with ap_park_or_resume and sequential INIT-SIPI-SIPI rejoin; existing boot timeout unchanged, 2026-12-18

    ('acpi', 'bb371ad9324a0326f55692d5b342bac2055b73f268762d7053251a6d4e1d9ff2', '6a0c2b9a8a40ee4cfaceb7c869523b68aac056fc55f23003cfa8379a558e795e'),  # mw3 power-suspend: live AcpiPowerGovernor, SuspendOrchestrator, FW_SLEEP_COMMIT, FW_S3_TYP, RAPL; 64-tick wait unchanged, 2026-12-18

    ('timed', 'servers/sexnet/src/main.rs', '2b92412b707fece29bce164c98b95ec8b0800ab6f41f5b2bf58c41af200a3a65'),  # mw3 power-suspend: real OP_DEVICE_SLEEP IRQ disarm/D3hot/ack and resume D0; receive loop and two-tick envelope unchanged, 2026-12-18

    ('timed', 'kernel/src/smp.rs', '521239cf09cdcb6a4438ad0f59cd4aca6d092ec8be1c8264d179bd5e2c4a3d64'),  # mw3 power-suspend: AP park/unpark loop and S3 AP reset; tlb shootdown and wait invariants unchanged, 2026-12-18

    ('timed', 'kernel/src/program_workers.rs', 'fn-v1:65c77b49409936266386269339e4892ad21aeeaca0afd172075dd41bc5b86172'),  # mw3 power-suspend: K4 earliest-deadline atomic and sync_ticks on arm; wait/unpark invariants unchanged, 2026-12-18

    ('timed', 'kernel/src/program_records.rs', 'fn-v1:309a8c34cf038d3676cc3c0e804266d79f30ebede2ba7ff7fc0af7e2917f3b71'),  # mw3 power-suspend: K4 earliest-deadline atomic for tickless sleep bound; wheel and wake invariants unchanged, 2026-12-18

    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:be0b9eaabd622b5e58121df3c6cfa822b72520d2c87d5d12e53444f385728288'),  # mw3 power-suspend: K4 TSC-deadline catchup, park/rtc wake handlers, safe rdmsr/wrmsr; wait invariants unchanged, 2026-12-18
    ('observer', 'kernel/src/crash_log.rs', 'ac7d1b3d4d8d60ab12f3d223dfb6bf80008f18617b04216ff1565dc121052acb'),  # Gemini mw3: faults in optional BOOT services 50..=55 count as service faults; no wait change., 2026-12-18

    ('observer', 'crates/sex-pdx/src/crash_log.rs', '6e709ca65ecda495a9ec2d57f869022b7b50906fcff39da98dbb2fd2ab7a326e'),  # Gemini mw3: optional BOOT services 50..=55 get names and service_pd lookup; no wait change., 2026-12-18

    ('timed', 'apps/spindle/src/main.rs', '42047298aa9b356a77cb5e932ce11d4d63ea13b096b8685e9572c223a6a743a6'),  # Gemini mw3: crashes command gains clear/all, names the crashed domain; no wait or timer code changed., 2026-12-18
    ('timed', 'crates/sex-pdx/src/lib.rs', 'wait-v1:856f461efe3c31a8ca28bed97ba7a9a46919e7461cdcfa3e213d3db165d301d8'),  # Host-arch cfg(target_arch=x86_64) fail-closed guards around syscall0-6; no wait logic change, 2026-12-18

    ('observer', 'crates/sex-pdx/src/crash_log.rs', '234aed31cefa514e7d78c1413025b76bf7664072aa2247bd8fc554595e0a4bd8'),  # Host-arch cfg(target_arch=x86_64) guard only around syscall asm; no observer change, 2026-12-18

    ('timed', 'crates/sex-pdx/src/lib.rs', 'wait-v1:5e975a0433c9b7fdebaecf17e570badf3d756ce35687c285977197ca8554c9a4'),  # Host-arch cfg(target_arch=x86_64) guard only around syscall0-6 asm; no wait logic change, 2026-12-18

    ('observer', 'kernel/src/app_resources.rs', '5b5d6ba00793d6bcf63f583226727362211ee5ec3215bc7d9d864b8e6823a90f'),  # merge of master (RTX fold 1501) with the program pool lifecycle grants: both reviewed, grants only at BOOT, 2026-12-18

    ('observer', 'kernel/src/app_resources.rs', '02e686f6638e9ecc21b7d7c62405974c6d63882bfa03b3df91490555ce27f390'),  # master merged (rollup 1504 loader change) with the pool's per-holder lifecycle slot lookup in init; grant data unchanged, 2026-12-18

    ('timed', 'servers/sexnet/src/main.rs', '9353b830202ae8d41d5562f93f20f18efdf429366aed168cbe13f595b2bb3b4c'),  # master merged (rollup 1504): network_owner and exit custody use Net's own lifecycle slot list; no wait added or changed, 2026-12-18

    ('timed', 'servers/sexnet/src/main.rs', '1a13f39b140a9a08ec29e4d3ab7c844de71df26e77b8e4dfc877a3956b9dba37'),  # network_owner looks program rows up at Net's pool slots; same queries, no new waits, 2026-12-18

    ('timed', 'servers/sexnet/src/main.rs', '6d860e8e5571aa7d2df946a69701e0d1c1213b56cfbce339ac0c9d835ae4b567'),  # exit custody built with Net's own lifecycle slot list; no wait added or changed, 2026-12-18

    ('observer', 'kernel/src/app_resources.rs', 'fec3f8dd6c42115ef7c3f1d8c7847f511ed824e3d7f5f340fcb3fd7db71a98e7'),  # init grants each holder's lifecycle capability at the pool map's slot for program rows; same grant data, no observer path changed, 2026-12-18

    ('observer', 'crates/sex-pdx/src/web.rs', 'd78da4ae8ba5ffddb25707bf435c8213a59347386af8c07a5344c5ba24476c24'),  # provider_slot maps program rows to pool slots; pure arithmetic, no waits, 2026-12-18

    ('observer', 'crates/sex-pdx/src/app_catalog.rs', '96497d1aeae9f520758bbb14288c3b99316b7c34fb5b63de48e760f2e030fe19'),  # program rows use pool Shell slots 264+4r; data only, no waits, 2026-12-18

    ('timed', 'servers/sexnet/src/main.rs', '2b429f5c23c553cf976f865c60f946f29d29c4bb373da81f214ae6a59bcfa8f7'),  # program pool: browser/program lifecycle slot read through program_rows::holder_slot; no wait, yield or listen changed, 2026-12-18

    ('observer', 'crates/sex-pdx/src/web.rs', '7b7d45076cdac70750a6c5a7f9def7943e244a0030629751fb3421306e1a2ac1'),  # program pool: provider_slot helper maps program rows to their pool slots; data only, no waits, 2026-12-18

    ('observer', 'crates/sex-pdx/src/app_catalog.rs', '7c01b5bd3f0386491ef38fa66b36b062e22c848947b41f01291ae616cd0340b4'),  # program pool: Program rows' Shell slots moved to the pool map, holder_slot/pool_row helpers and const checks; data only, no waits, 2026-12-18

    ('timed', 'servers/sexnet/src/main.rs', '3bee5d491a84d4416a40f55067d917c5565f99db72005d6dc3f1d666a3def4c3'),  # program pool: browser/program lifecycle slot read through program_rows::holder_slot; no wait, yield or listen changed, 2026-12-18

    ('timed', 'crates/sex-pdx/src/lib.rs', 'wait-v1:5d67341567a6cc391eb8b204f050c703b6984d4fb7eb78c3271bb669b76e0ba3'),  # program pool: program_pool is now re-exported from app_catalog (pub use); no wait, yield or listen changed, 2026-12-18

    ('timed', 'crates/sex-pdx/src/lib.rs', 'wait-v1:4d14fb9c83a811b26ec54b9bf8dbc17bb95fa45d2fb2df446283b65037c5de80'),  # program_pool module line and a compile-time check that its call number equals app_lifecycle::SYS_INFO; no wait added or changed, 2026-12-18
    ('timed', 'kernel/src/pd/create.rs', 'fn-v1:3069fe4c303f21498011161234cd3066109e27b24d80ede3baba14880e8aed8b'),  # Keep load_elf + assert_user_rip_mapped_executable boundary; trim redundant boot_trace calls; no wait change, 2026-12-18

    ('timed', 'kernel/src/pd/create.rs', 'fn-v1:57a5accd279df6a9df17ef350385aad727d3b4dbe4a22b6ac523aa8bef26b87e'),  # Call unified crate::elf::load_elf and assert_user_rip_mapped_executable; no wait change, 2026-12-18

    ('timed', 'kernel/src/pd/create.rs', 'fn-v1:30667fb84b62ef27332c39ac8ec960d26d7d9e2e6654b8069c2c7f5f43655f02'),  # Call unified crate::elf::load_elf instead of duplicate loader/elf; no wait change, 2026-12-18

    ('observer', 'kernel/src/crash_log.rs', 'e1ce4515abd8b3fedf30daceb1b627e550f1dcc34cf7126e1a43c531661ba564'),  # Store raw fault reason and restart count in Record instead of ring-0 human formatting; no wait change, 2026-12-18

    ('observer', 'kernel/src/core_local.rs', '48dd596e8d66ef3b9885376eb30e4255aa8f1ae803bf577b4d2771ddd5f3d097'),  # Remove unused get_pd and validate_core_state dead helpers; no wait change, 2026-12-18

    ('timed', 'kernel/src/smp.rs', 'c86fee46b4530b3df8aba5fec6b34fe8787b1a4ebd9c5195cc0d9ea256219059'),  # Remove unused flush_pages_local dead helper; no wait change, 2026-12-18

    ('timed', 'kernel/src/pd/create.rs', 'fn-v1:f3fa5fa334cf860544b2f9982c76c52db99283f0837caa6032b17493334ec486'),  # Call unified crate::elf::load_boot_domain_elf instead of duplicate loader/elf; no wait change, 2026-12-18

    ('timed', 'kernel/src/init.rs', 'fn-v1:c1ea073b1cd9ae1aef15ed0eb9fc99c2a4a254f53fba493b5c68ec68cf498676'),  # Data-table consolidation of service spawn, optional spawn, restart capture, and route grants; no wait change, 2026-12-18

    ('timed', 'apps/spindle/src/main.rs', '3971372a6b39fa536778a537047d7625bb46d9fe34a810f310402a7239e05012'),  # Format crash fault/restart sentences in ring 3 crashes command; no wait change, 2026-12-18
    ('timed', 'apps/spindle/src/main.rs', '90f4bc2451fa8474ccdf0a15e087b4ca144aa13c8e430faebcc6fd90e71717de'),  # sleep_command waits bounded sys_wait_self_ticks(1..=500) around silk_ctl Sleep; main wait loop unchanged, 2026-12-18

    ('timed', 'apps/spindle/src/main.rs', '2a579bb8e90ff13f48fe90ed1864523ab4ce32ec2959e367293b4cf6e3caeea2'),  # crashes_command gains since <seq> cursor dump; main wait loop unchanged, 2026-12-18

    ('acpi', '830b1f7b748d7422beb32928c35b2177cd08c07da66c79cbbb07c0e8bdaa5c6b', '79d6d9b48bee5d84e868366b3e3454b3fab1436eed2bdb584712455d5dacc78c'),  # power.rs adds RAPL op 7 and rapl_delta_uj helper; sexacpi main loop self-wait unchanged, 2026-12-18

    ('observer', 'kernel/src/app_resources.rs', '619838006bec92261fcea4daf28b116b62f1fbe4bf182e5a8712f939895fca31'),  # Merge of the boot image capture change (PR 1504: capture_boot_image takes segment spans from the shared image parse) with the GPU memory loan (PR 1501: watches, end_loans). Both were pinned separately; no observer path changed by the merge., 2026-12-18

    ('timed', 'kernel/src/init.rs', 'fn-v1:63adcb843c3345307e10f18b1b940278a7bbef2f896805cf0c09412da7b1f346'),  # Merge of the boot route tables (PR 1504: PAGING, CLOSE, SEALED rows through grant_routes) with the GPU service additions (PR 1501: sexgpu_id in service_ids, service_memory::reserve, SWEEP_SLOT 265 grant loop). No wait or timer code changed., 2026-12-18

    ('observer', 'kernel/src/app_resources.rs', 'b3a941875178f967d8ab638117394d9208ce453246106a49b9f21db8446f9850'),  # watches(holder, client): a read of the watch table under the program table lock (no observer change; GPU memory loan), 2026-12-06, 2026-12-06
    ('timed', 'kernel/src/init.rs', 'fn-v1:d84f13ac54760bebbe8a0cc21f7d8242e0cc4b1b9fc71738903fff9fdb51a9c6'),  # GPU service joins boot routes (Files firmware read) and gets a service arena; no wait change, 2026-12-10
    ('observer', 'servers/silk-shell/src/main.rs', 'wait-v2:d51a2850b21e23655598c70aac239b3a6db6868c6e21fa73a9f71c6307d9ad1e'),  # x17 rollup: #1306 proof switch removal deletes yield spins from proof-only code; live observer path unchanged, 2026-12-17

    ('timed', 'servers/sexnet/src/main.rs', 'f86928ea80829d09493729fad56d317ee4fd2dd94f2c81a46ec2ed73ede16a23'),  # x17 rollup: #1293 proof-profile removal; live wait loop unchanged, 2026-12-17

    ('timed', 'apps/spindle/src/main.rs', '6e3f8d1cf5bfcff65c0e64540d809cb33b18c950a8b96cef63e6997a8e35896f'),  # x17 rollup: #1460 timed wait (sys_wait_self_ticks on the earliest deadline, wakes on any message) combined with #1301 switch removal, 2026-12-17

    ('observer', 'crates/sex-pdx/src/app_catalog.rs', '3079d8432443bcd46212ae535e4fe5a83a13e06e435e6b170faceff6d58b3fcd'),  # program rows 17-32 (no observer change), 2026-12-08
    ('timed', 'servers/sexnet/src/main.rs', 'de269b5bf9c9d256bc0151f41bb288f7a4a0b9086ba1af9a373e518b7e525101'),  # L13 merge: master's x9_dma_fast mod plus our mod hw_trace; no wait changed, 2026-12-12

    ('timed', 'servers/sexnet/src/main.rs', '05daf8b203e4de60382c2cd25d6503d58a905f89c9abd43058b6fc012e390043'),  # L13 adds mod hw_trace only; no wait changed, 2026-12-10
    ('timed', 'apps/spindle/src/main.rs', 'd07233e81608547dde4623822494a9035659d29364c4fcf479b26387dce899d8'),  # PR 1462 merged with 1460: only the tether help text differs from 1460's pinned wait loop, 2026-12-12

    ('acpi', '830b1f7b748d7422beb32928c35b2177cd08c07da66c79cbbb07c0e8bdaa5c6b', '45f445f56463a17f7698f94984c84164b2c6a1de47e1020ba473955908b2c377'),  # merge of master into #1300 (Tiger Lake C-states); no new wait, 2026-12-12, 2026-12-12

    ('acpi', 'f1d4db0b20e4c181b3bd2b3e72bea4244bbbda7177d8ec33bdb38ad7e8ed07a7', 'a4b0dae71dae0a8c6668e11daf8f888fe21929421390f9fb63b30358e22badea'),  # sexacpi logs raw _CST entries and drops 1000us _CST filter; self-wait unchanged, 2026-12-07
    ('acpi', 'b7c7df164903867943bd4e37e3068c7f6fafc8da4d3305af39671768518f143b', '45f445f56463a17f7698f94984c84164b2c6a1de47e1020ba473955908b2c377'),  # merge of master into #1291 (Tiger Lake C-states); no new wait, 2026-12-12, 2026-12-12

    ('acpi', '743793c85941e88d60a4ecfc2d72c12085483b0bd8c59a9bc7886e93fa1a5485', 'a4b0dae71dae0a8c6668e11daf8f888fe21929421390f9fb63b30358e22badea'),  # sexacpi boot-only _OSC/_PDC (0x031A) + _CST fallback; main loop self-wait unchanged, 2026-12-07

    ('acpi', 'c641b035679f8cc39d958ca6d72ec38cc60d050e80d20fdc3313f300aa67d3bc', 'a4b0dae71dae0a8c6668e11daf8f888fe21929421390f9fb63b30358e22badea'),  # sexacpi boot-only _OSC/_PDC + _CST fallback; main loop self-wait unchanged, 2026-12-07

    ('acpi', 'cce0148487b0f240206a90c8077b75d270240cec94cbcddaa90802b6e01f19ec', 'a4b0dae71dae0a8c6668e11daf8f888fe21929421390f9fb63b30358e22badea'),  # sexacpi boot-only _OSC/_PDC + _CST fallback; main loop self-wait unchanged, 2026-12-07

    ('acpi', '60ef59d415591cd7bb9ad75ed3dbc89dcd37b73b9c1e631d86efa491436e5cf4', 'a4b0dae71dae0a8c6668e11daf8f888fe21929421390f9fb63b30358e22badea'),  # sexacpi boot-only Tiger Lake MWAIT fallback; main loop self-wait unchanged, 2026-12-07

    ('acpi', '94a8b19c94d65fbf93e4785d9d054e4aa2ad484308f635b415f2fd91d192dd0b', 'a4b0dae71dae0a8c6668e11daf8f888fe21929421390f9fb63b30358e22badea'),  # sexacpi boot-only Tiger Lake MWAIT fallback; main loop self-wait unchanged, 2026-12-07
    ('timed', 'kernel/src/init.rs', 'fn-v1:ea50813f6b29c1a070ab256a2cc966cdec52f272cdf3a7901070070ac7a4e44b'),  # three plain route grants to the network service became rows of sex_pdx::boot_routes::SEALED; no wait, park or timer line changed, 2026-12-06
    ('observer', 'kernel/src/app_resources.rs', '04ce1d15d9d2932849776c818da8edefe94dc54e4d39b03b72bd1e38ad9970d5'),  # capture_boot_image takes the image spans from the one shared loader instead of parsing the ELF again; no wait or notice code changed, 2026-12-06

    ('timed', 'servers/sexnet/src/main.rs', '5863b3647af5c1e9a1b7745eaf0d39cbf38a6ec14daeeef2216a83abd30d5311'),  # merge origin/master with [net.engine] report every 10 s and link_tx_full counter (no wait change; PR #1191), 2026-12-13

    ('timed', 'servers/sexnet/src/main.rs', '31c4c02efb3e56283b382bd8ebec539de3fd593530c6a305557b17be16323e9a'),  # [net.engine] report every 10 s + link_tx_full count (no wait change; L06), 2026-12-06
    ('timed', 'servers/sexusb/src/main.rs', '9d06b3d878101bbaedf76a4261096b51537cd36b38cbae3d028536f356c789eb'),  # interrupt-driven xHCI idle wait (sys_wait_self or 64-tick coarse poll), 2026-12-07
    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:659ba88fff99c6a94c1f8b1020af9a5bace3457193e262f039be324fb0ec74b0'),  # page_fault_handler demand-pages sexfiles program image region; wait shape unchanged, 2026-12-08
    ('observer', 'servers/silk-shell/src/main.rs', 'wait-v2:05d0b0e3f7f2833591ff9eeef8d7feb210958631d8c27b26ac0bc902a8ba5d64'),  # full-screen pending check moved to its own yield/continue line before the idle check; same condition set, no new wait, 2026-12-10
    ('acpi', 'fc3a6d5b44582db2bfcb9199b6af6bf6365902106f4cb7b7797a651fd58fc014', '45f445f56463a17f7698f94984c84164b2c6a1de47e1020ba473955908b2c377'),  # merge of master into quieter GPU power log; no new wait, 2026-12-11

    ('acpi', 'fc3a6d5b44582db2bfcb9199b6af6bf6365902106f4cb7b7797a651fd58fc014', 'a4b0dae71dae0a8c6668e11daf8f888fe21929421390f9fb63b30358e22badea'),  # fw dump logged only on change; no new wait, 2026-12-10
    ('timed', 'servers/sexnet/src/main.rs', 'f24b4c4fca9a81bb28b6c68b44c58305b51496fe2cac5df63377b9f9c179fe2d'),  # declare x9_dma_fast module in sexnet; receive loop and two-tick wait envelope unchanged, 2026-12-11

    ('acpi', 'd86b7a0311882275476ee18f803f5bdb95ada42c8dc04b48ea839faa45f4ca74', '45f445f56463a17f7698f94984c84164b2c6a1de47e1020ba473955908b2c377'),  # power.rs adds BACKLIGHT_SET_PERCENT constant for absolute backlight percent; no wait or blocking change, 2026-12-09

    ('observer', 'kernel/src/service_restart.rs', '1012a6dd88daadf52f48a92c2f087d6ba0f974612fa6300395fa9948a7d0d69b'),  # zero-skipping pristine capture and 2 MiB PT walk (no observer/locking change), 2026-12-08
    ('timed', 'servers/sexnet/src/main.rs', '28846127f1d3e1a5993a30915ccff50b6b0f73834e8892b30bd1df51d8cc6046'),  # put wired PCI NIC into D3hot when Wi-Fi takes IP transport and restore D0 on drop; receive loop and two-tick envelope unchanged (#1335), 2026-12-08

    ('acpi', 'd86b7a0311882275476ee18f803f5bdb95ada42c8dc04b48ea839faa45f4ca74', 'a4b0dae71dae0a8c6668e11daf8f888fe21929421390f9fb63b30358e22badea'),  # merge of master (A14 s2idle) into the hybrid graphics broker; no new blocking wait, 2026-12-06

    ('acpi', '828d144dfaa844c585829e2ef9741a786695c6c32d1544dce3c8e24c01fd8fa2', 'a4b0dae71dae0a8c6668e11daf8f888fe21929421390f9fb63b30358e22badea'),  # sexacpi polls GPE0 status and runs the firmware's \_GPE._L0F for GPE 0x0f (HDMI hot-plug); no new blocking wait, 2026-12-06

    ('acpi', 'db812bf767b78ad6abbaae3f2b686457b634ec77b60afdab022c243d930bd691', 'a4b0dae71dae0a8c6668e11daf8f888fe21929421390f9fb63b30358e22badea'),  # RTX hybrid graphics H1: broker wakes PD 53 after power-on and asks it to release before a cut, waiting for its answer (64-tick main loop wait unchanged), 2026-12-06
    ('timed', 'apps/spindle/src/main.rs', '764688aa4d8f1ab3431ee1d8575831b34fd694b49ac0b37e47110638f4a42a29'),  # Pass cached loop tick to TETHER.receive; bounded sys_wait_self_ticks(1..=64) wait loop unchanged, 2026-12-07

    ('timed', 'apps/spindle/src/main.rs', 'f005173b49f0e553d51d9b11cbf61ce979ca1d76925058c6ff53c622df1560d7'),  # Main loop sleeps via bounded sys_wait_self_ticks(1..=64) computed from earliest subsystem timer and wakes immediately on any incoming PDX message, 2026-12-07

    ('timed', 'apps/spindle/src/main.rs', '2732ab771350b7fba1b396d809b1241de32fccd0b82f738115b6c77f9c535634'),  # Idle tether/recorder loop sleeps via bounded sys_wait_self_ticks(10) (keeping TETHER.in_call() on fast path) and wakes immediately on any incoming PDX message, 2026-12-07

    ('timed', 'apps/spindle/src/main.rs', 'bf930e96656c92a84e5871b5ac8d2cad77d78ae7b3c427cbe8a98a0a7be08a79'),  # Idle tether/recorder loop sleeps via bounded sys_wait_self_ticks(10) and wakes immediately on any incoming PDX message, 2026-12-07
    ('observer', 'servers/silk-shell/src/main.rs', 'wait-v2:ff2aeddd212dcab5441d148dc5a8192b64135bcdedac9abf016ef108b589be49'),  # Retired 25 zero-ref proof switches (batch 1g); main event loop and observer waits unchanged, 2026-12-07
    ('timed', 'servers/sexnet/src/main.rs', 'bc6b4554c2fb6b28191e5bcb50156eb133e1dffcd1ca653d26204f5a4df1e791'),  # Retired dead SEXNET_PROOF_PROFILE_ENABLED block and helpers (archived at archive/sexnet-proof-profile-2026-12-07); live sex_net::Engine receive loop and two-tick envelope unchanged, 2026-12-07

    ('acpi', '13b46d9af778b297818672a6dcc818fd3a58972494a8e3010e9719b8b388eba2', 'a4b0dae71dae0a8c6668e11daf8f888fe21929421390f9fb63b30358e22badea'),  # AMD s2idle (#1163) merged with dGPU lease handover; wait loop unchanged, 2026-12-06

    ('acpi', '141d89ec80747f965a056fcb768de6bf6a88ba48f76f9cfc4dfb8839d9e1c87f', 'd2aa4655ffa8ed42085f5b42b927b7dd2e7b4d1d711bc88fb63659efa57f06e4'),  # AMD s2idle path in amd.rs + laptop::lps0 split; sexacpi wait loop unchanged, 2026-12-06
    ('observer', 'kernel/src/crash_log.rs', '67b6675b3f60e0092dce27ca40648716efb8d0da63dd0cc075729328d6ccb97b'),  # Crash record ring and pstore observer; deduplicated fnv64 and OP_LOG_HEAD/OP_LOG_TAIL, no self-wait logic, 2026-12-07

    ('observer', 'crates/sex-pdx/src/crash_log.rs', '9ea798ee7c50826370c718b5d480496f155db01ca43ee57eec5305574c7b7f7f'),  # Pure wire/checksum definitions; deduplicated fnv() into fnv64(), no self-wait logic, 2026-12-07

    ('acpi', '8f846ae8af830a680f6134d961be167240561a1343a1bddc3eda6d136ac49cb9', 'a4b0dae71dae0a8c6668e11daf8f888fe21929421390f9fb63b30358e22badea'),  # RTX hybrid graphics: sexacpi skips driver-held GPUs at boot, QEMU gate loop waits for the lease hand-over (64-tick wait unchanged), 2026-12-06

    ('observer', 'kernel/src/service_restart.rs', 'cb4ebb5c3e5b78731be650d85d8b04d5a87025459126eaa85457c589a7ddcd65'),  # a dead holder's hand-over leases park (lease_handover::holder_died; no observer change), 2026-12-06

    ('acpi', 'bcc77f2bfae18a86fe82939b226457a18ac78d42056b1ff8e83108034e8336d0', 'd2aa4655ffa8ed42085f5b42b927b7dd2e7b4d1d711bc88fb63659efa57f06e4'),  # power.rs: firmware-window PCI gate also keeps bridge prefetchable upper halves and ROM, top-level port rule (security round 2, #1158; wait loop unchanged), 2026-12-05

    ('observer', 'kernel/src/service_restart.rs', '3a7c8a9fa789152e416daf980fca04622f6398fde4041860d0471c0174d9f77b'),  # a restarting lender's loans end before its frames are reused (no observer change; security round 2, #1158, reviewed there), 2026-12-05

    ('observer', 'kernel/src/app_resources.rs', '92ca590c8bf1ad54acb14f709dd5c5d769f6dba1d9659d011a01917c244e2acf'),  # a restarting lender's loans end before its frames are reused (no observer change; security round 2, #1158, reviewed there), 2026-12-05

    ('observer', 'kernel/src/service_restart.rs', '17ac2f68f0f6c6bd0f72bf6655a0aaa6168b6a69e07ddff0d1d8e22d4ff3a3c4'),  # one program loader shared by programs, records and replaced services (no observer change; #1137, reviewed on master), 2026-12-05

    ('observer', 'kernel/src/app_resources.rs', '07c6edd1631581aa75f28cefe923087a9078a1a74b28e6b690d4f6d4bc0fb04c'),  # one program loader shared by programs, records and replaced services (no observer change; #1137, reviewed on master), 2026-12-05

    ('observer', 'crates/sex-pdx/src/crash_log.rs', '817d25f30b2fd9be85644a4da0dcef1618a4d916c59a0e228b82bc492089302c'),  # LOG_TAIL_BYTES 64 KiB -> 1 MiB (no observer change; #1134, reviewed on master), 2026-12-05

    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:040dfefd9ff3163af5a35fbc10384f844f220b78b354636c1ff80c869ab91cd6'),  # pixel pages commit on first touch beside service stacks, merged with K1e part 1 (no wait change), 2026-12-03

    ('timed', 'servers/sexnet/src/main.rs', '3ac29a9aab2ba98dfa43170eb3e278842abcfc6df2dc7f6816d617bff9d334f7'),  # keychain grant words from Files (NET_OP) handled in the receive loop; two-tick envelope unchanged (PR 1087), 2026-12-04

    ('timed', 'kernel/src/init.rs', 'fn-v1:7edd12e30dfa0994a59f4857c2ba2f620d0638226eefb8961d03b2a3fb30be02'),  # Files gets the Leeloo keychain NET_SLOT capability to sexnet in init() (no wait change; PR 1087), 2026-12-04

    ('timed', 'kernel/src/program_workers.rs', 'fn-v1:caee19c8fe550e0069e4dd0ab87f9263f730edc13c31b467011edd7c3ed9c2be'),  # thread pointer set also updates the per-core FS base cache (no wait change; Gemini #699), 2026-11-26
    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:ed226ed78e3660e073a3dfd8862b6d71bd407826d686cbd19d4f1fb7c268fe62'),  # syscall entry reads PKRU once; GP report reads the per-core IRET snapshot (no wait change; Gemini #699), 2026-11-26
    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:41a967417d003a89c8baca507f6898e52b1a7e9d17752c1930f613003d174578'),  # fault kill purges handoff slots + IPC v2 teardown after exit (no wait change; Gemini #819), 2026-11-25

    ('timed', 'kernel/src/program_workers.rs', 'fn-v1:d10bc5f46ea06738125daf3234fe9fbfb3c636834c52b9979e43cfa9567dd9ff'),  # worker end purges handoff before unpark (no wait change; Gemini #819), 2026-11-25

    ('timed', 'servers/sexnet/src/main.rs', '7aeeff9d3187ccef1bdc28a380b9e52541e8433e3d999c5da5563b813eaed0c6'),  # virtio-net link beside the PCI NIC; receive loop and two-tick envelope unchanged (Gemini #819), 2026-11-25

    ('timed', 'servers/sexnet/src/main.rs', 'd0e0605f6f7c5afae22e9615ead0fc89f36ebc90c62a58dd931a82cf009e2d52'),  # 16-slot web_replies queue for multi-flow concurrency (receive loop & two-tick envelope unchanged; Gemini #827), 2026-11-26

    ('timed', 'servers/sexnet/src/main.rs', 'bb01fc073f1faf0939a889d9fee79017578f1798a4d00c447a9d411520dec1c6'),  # Wi-Fi: burst of frames into the stack per turn, all TX out each turn, receive pacing counters (receive loop waits and two-tick envelope unchanged; #970), 2026-11-30

    ('timed', 'servers/sexnet/src/main.rs', 'f6b21ecfbf51aad901523fac63b1bc0bb6425480cdd46ebdcd322c50d9a6f279'),  # backlog batch: Wi-Fi turn/sleep counters (#1085) beside the Leeloo keychain grant words (#1087); receive loop and two-tick envelope unchanged, 2026-12-05
    ('timed', 'servers/sexnet/src/main.rs', '548118e9055f1a358dfcbb0f303a48b54b03aa959dadf058a4333f5e819e639e'),  # Wi-Fi: burst of frames into the stack per turn, all TX out each turn (receive loop waits and two-tick envelope unchanged; #970), 2026-11-30

    ('timed', 'crates/sex-pdx/src/lib.rs', 'wait-v1:1d542707990dbc6e22a06b6637ebe2f7e85716630fa91796e33dfadb97c1251b'),  # OP_BELL_PCM constant added (wait wrappers unchanged; Gemini #827), 2026-11-26
    ('timed', 'crates/sex-pdx/src/lib.rs', 'wait-v1:5c359e10a71ca2cf039bd2a03a2c146009287893452f0595860b57eb227923cd'),  # BLOCK_READ_DEVICE constant (direct reads; no wait change), 2026-11-30

    ('timed', 'servers/sexusb/src/main.rs', '02894ade100c69b36260c70e9d4b0bac12da2136466b429d6cfb60cca1335bc0'),  # declares deadline class (syscall 104) at start; quiet predicate unchanged (Gemini #819), 2026-11-25

    ('timed', 'servers/sexusb/src/main.rs', '106109a782232ae003f34f8554c995c5426e21f70afa76837d2edb1c4eafe0ec'),  # USB UVC ring wiring (quiet predicate unchanged; Gemini #827), 2026-11-26

    ('timed', 'kernel/src/init.rs', 'fn-v1:334ae5d6a21f68aff6c37043a500c1384550b132c65c0782bc42918a194b0432'),
    ('timed', 'kernel/src/init.rs', 'fn-v1:46a358e1f1281b874df47bae06890c938ac5aa89cdecbb227a8c4a057bf55d49'),  # Spindle power::RESTART_ONLY for `restart` after a tethered update (no wait change), 2026-11-27  # unconditional Files slot 6, sexuvc spawn, Spindle power::PROFILE, hotswap captures (no wait change; Gemini #827), 2026-11-26
    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:8779db0221aab125b06bff4e13ce43265f334898ef1f5c1800e12dc129f40c4c'),  # service stacks grow on touch before the fault is parked (no wait change), 2026-11-23
    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:230bcac20c18ce4eddb3b3a8232622d432edeff676b47f448b791bd48abf9615'),  # #466 (cld on entry, PKU gates) merged with #456's hot-plug tick (x17 PR sweep; union of two reviewed versions), 2026-11-21



    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:179c3a01c3681837811f309e17e3e498760f93924e2c1cef2c2a3c0246a0272b'),  # PKU gate: keep live PKRU in reschedule (no wait change), 2026-11-19

    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:d661ae96f285ec4d7f14e15ee321c5e3996ac66873d396425d81c85c38974d97'),  # merge of PKU gate live-PKRU and SMAP audit (no wait change), 2026-11-20

    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:b548617e6d588bd25e62716751ce33650f03f5e6eeda83cede7720b2a9f3a7ad'),  # merge of PKU gates with #424's kernel fault report (no wait change), 2026-11-20

    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:adad1c0cc3de320796ce9f5fc9ccc9fc58e999f2bc42d64a06abfe3239805b0d'),  # kernel fault report prints 32 stack words and the core's last switches (no wait change), 2026-11-20
    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:f6ef904984a5335ae8a8db7df93b5dc6da52805e9adc60d812aa3a76080d0e0b'),  # #456 hot-plug tick merged with master (x17 PR sweep; union of two reviewed versions), 2026-11-21

    ('timed', 'kernel/src/scheduler.rs', 'a23ecc7d73a7775b9d5b455435c99b58f3311e78ce2992788dc20604a91fccb2'),  # #468 cross-core handoff + pair affinity at 047e13f5 (admit takes the home core's slot, should_preempt honours it, idle has_queued sees it; wait functions unchanged), reviewed by WS4, 2026-11-20

    ('timed', 'kernel/src/scheduler.rs', '59a7fe67bfa8a5a0d230296bd391d5261c6fbaeba42c3c0c05bcd7db6f19265e'),  # #424 (kernel fault report, rearm purge) merged with master, 2026-11-20

    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:395d7827fe51750aaa43f1cba2da266fc407f19ab9ac6dcad4e5f40e416121fe'),  # #424 (kernel fault report, rearm purge) merged with master, 2026-11-20

    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:2b52c1f01b3c0987f571d39433d87d3dfb7fde6689853aa748d5af2fb227e02d'),  # kernel fault report: task, custody, pending_outgoing (WS2 soak fault), 2026-11-20

    ('timed', 'kernel/src/scheduler.rs', 'fn-v1:eacc16fd01fce7c181e70f2178153c355c3793337e24f7acd9c58afb90415611'),  # rearm purges stale handoff slots + resets IPC v2 state (WS2 soak fault), 2026-11-19

    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:96213afb9ba13c65c30b8892bda0d19b66aaf74aeedfcfeede56e4187b00f438'),  # kernel page fault prints the words around RSP (WS2 soak fault), 2026-11-19

    ('timed', 'kernel/src/program_records.rs', 'fn-v1:50abfa8222c49ebe84edeabc79324366bf1e5519a09c19d63542f664c6215981'),  # wait functions only (fn-v1), master 41dd66f3, 2026-11-18

    ('timed', 'kernel/src/program_records.rs', '37561f94116d2c3c44b1bf88b8f22927ebd57eeec7630cd6e40a8d38150fb2a8'),

    ('timed', 'kernel/src/program_records.rs', 'e4f79ad810b5bba8aab649b5472154ebece0d4ae1c7b96ccf0cacf3b076de769'),  # record table allocated zeroed via CapabilityTable::new_boxed (no wait change), 2026-11-17

    ('timed', 'kernel/src/program_records.rs', 'd8dab16031564c8540b35ce5e45c28d1cbf297071e3ffc6d21e5aff7322f625b'),  # record code scanned for key instructions (stream 2), 2026-11-18

    ('timed', 'kernel/src/program_records.rs', '46adbb04a4ef0f0e057f3282c9c19fc1f8044a8a9f4d4e77b0a4c679dee03215'),  # stream 2 scan merged with the v2 capability table, 2026-11-18

    ('timed', 'kernel/src/program_records.rs', 'fb6aaf0bc13ba27eaf82ce9e9dfb3498125830ee711899aff368c0fdc25bb96f'),  # protection views merged with the stream 2 scan, 2026-11-19

    ('timed', 'kernel/src/pd/create.rs', 'fn-v1:69758987a8d686a5f4b046db74d530379e4eff061dbe018b3019886371056906'),  # wait functions only (fn-v1), master 41dd66f3, 2026-11-18

    ('timed', 'kernel/src/pd/create.rs', '3fff0e0483f767e2e8509515874d0b320496cea0671c85b21c4aa368bbdf9b1e'),

    ('timed', 'kernel/src/init.rs', 'fn-v1:fb2da8b1ece8812feee1502fa72b73deb6248639042d5ddd6e42422db14ed884'),  # wait functions only (fn-v1), master 41dd66f3, 2026-11-18

    ('timed', 'kernel/src/init.rs', 'fn-v1:5424d8c0a824856443014bb081b57f3177c07d452e9f2558827a645a3fd1299e'),  # optional sexgpu-nv spawn (domain 53) + NVIDIA keep/lease arguments in init(), no wait change, 2026-11-19

    ('timed', 'kernel/src/init.rs', '784b18c238608b124ed2f2e2cd8d1d0eeaf6933b7bf9291fbc07b230688f0f64'),

    ('timed', 'kernel/src/init.rs', 'a977d60363a05adb60083b90bc6d898913c4efcd81a80209d0b9a4946340e334'),

    ('timed', 'kernel/src/init.rs', '04012df3ba205083c64b904130b8cef0a43814099ad9109008c1d9957acd8550'),

    ('timed', 'kernel/src/init.rs', '26a66c2f676742ab23625962ad5d8d380be6a670e56d0a659d1c614305bbdd8e'),

    ('timed', 'kernel/src/init.rs', '905080c14b576c29a9f8dc0c90400bbd93d0b46723d4397fb851af5d317bd0e8'),

    ('timed', 'kernel/src/init.rs', '3ed435db8f36db8c12c6fbc2b39a041926891e0135920b0c7426cf2e7375dc0d'),

    ('timed', 'kernel/src/scheduler.rs', 'fn-v1:9cba8bed549187d4c2cfbc41d27a800f32aec67ba241ee5623534c60ebdc17e2'),  # IPC v2 wait spins in poll_for_partner (#426), 2026-11-19
    ('timed', 'kernel/src/scheduler.rs', 'fn-v1:d1ae84d320565569056b4890ee32b11af3b66bc34eba297a890387e8851f71ab'),

    ('timed', 'kernel/src/scheduler.rs', '1b10ca8d1b0d1eb3a092f0a61ed1ca7fe6a4b43c448bc24d560ead211940f8d9'),  # #429 merged with master (28ffcb59), reviewed by WS4, 2026-11-19

    ('timed', 'kernel/src/scheduler.rs', 'fn-v1:dea888ff27ad54e217839dc46b9a74e521d07b2be1c36256452fd7df937802f2'),  # master 586140ad: kernel stack guard page + boxed FPU area (no wait change), 2026-11-19

    ('timed', 'kernel/src/scheduler.rs', 'fn-v1:4670ed1968ba7f46d7097721884c9cf2c95de4bd69220374b07321f2f5eec750'),  # cross-core IPC polling + lean first look + bounded re-check (#429 / 80b89713), reviewed by WS4, 2026-11-18

    ('timed', 'kernel/src/scheduler.rs', 'fn-v1:8b328859b9fda2ff8e024287e6d020c11182c169ad993a0e786ad86033420fe6'),  # XSAVE/AVX heap save area + kernel stack canary (#427 / ed888ad5), reviewed by WS4, 2026-11-18

    ('timed', 'kernel/src/scheduler.rs', 'fn-v1:c92ee26a67f14c438179f32834b8b0a62f82d1dee42271d43863d4cc96f95a8f'),  # wait functions only (fn-v1), master 41dd66f3, 2026-11-18

    ('timed', 'kernel/src/scheduler.rs', '53aec880d2ea82474231d37aaae0862dcb8747185626ab6f4d79175a422ce8a8'),  # PKU gates: TSC_AUX on switch (P6.2a), 2026-11-19

    ('timed', 'kernel/src/scheduler.rs', 'fn-v1:458daaa0e25c5b534627e9cef612d5e71ba9f781e05b48689bee025a1fd4c70b'),  # master 53aec880: PKU gates TSC_AUX on switch (no wait change), 2026-11-19

    ('timed', 'kernel/src/scheduler.rs', 'fn-v1:3af49f2ffe4d2b73c67ec09f190aa8e46cf43a3a7b233f7d8a24532828203567'),  # #429 merged with master at 950c36ac (raw af1bffe7), wait change as reviewed at 28ffcb59, 2026-11-19

    ('timed', 'kernel/src/scheduler.rs', '586140ad4e39c4a7c9741196c75f0622d1742af04583ade9cadb1adde472b2ae'),  # kernel stack guard page + boxed FPU area (no wait change), 2026-11-18

    ('timed', 'kernel/src/scheduler.rs', '13063202325fb2dc39a4feb3d2aff8d24f2e842bbbc187ffe2cdfe6602ae02c1'),  # IPC v2 syscalls 105/106, 2026-11-18

    ('timed', 'kernel/src/scheduler.rs', '8956a2cebc2a3acd3be1b4f8fbab9bb967fcfd7304d66220854be44f61e64654'),  # IPC fast path (WS4), 2026-11-17

    ('timed', 'kernel/src/scheduler.rs', '0b75bce2639de6891a9ed4b7e3e0f871f9a5110bc23b9002b2912316e4ef7f64'),

    ('timed', 'kernel/src/scheduler.rs', '25c0bc835f30039f947f28bc79ed567e1c742e17ea3c9a8e0663b5f502c9d642'),  # per-task self-wait sampling (task_count), 2026-11-17

    ('timed', 'crates/sex-kernel-rules/src/self_wait.rs', '0e7b60adbce245427e67bf1bb0ba20ddb929c304efbad13ce078fa79e43e4eaf'),
    ('timed', 'crates/sex-kernel-rules/src/self_wait.rs', '68160593c00b39ab7df45ad3d4623c090c1dd16357e7723b1167b8cb3869e8ed'),  # BOOT_MAIN_CAPACITY 64 -> 128 for 61 catalog rows (no wait change), 2026-12-05

    ('timed', 'crates/sex-kernel-rules/src/task_ownership.rs', '57e00d7269315b5810adb7d43bcc75e92a140b6fa02b1c2dd8c15533757564f6'),

    ('timed', 'kernel/src/smp.rs', '6f70b8da98e5fe7fb49bdb660bb44fb9df784b5245ed2ae71cf4517024afcbc4'),  # spare-core placement of USB, Bell, ACPI, Cufflinks over master's preferred-core order (table only, no wait change), 2026-11-21
    ('timed', 'kernel/src/smp.rs', '73db1b08514c89695981493296c4c94fbaeca8ea4022228aeb38b7c76dca833b'),  # USB, Bell, ACPI and Cufflinks start on spare cores (placement table only, no wait change), 2026-11-19

    ('timed', 'kernel/src/smp.rs', '261699be11866980d2a30b72cbb8d35ddccdc00aa1ee1cbceefadc716edc7d75'),  # protection views (tlb hook, rows spread), 2026-11-17

    ('timed', 'kernel/src/smp.rs', 'bd523573ed7c9576665af35b7f0d598ddccb5b9a44f21d5d85fb21a15d961325'),

    ('timed', 'kernel/src/smp.rs', 'b70ef0379662d01aa7559855d91b63c82d45146d10302f05e101717aa33aeac2'),  # preferred-core order (PROGRAM_ORDER, rank_program_cores), no wait change, 2026-11-20

    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:235c80ce88b369d9d1da26b934e188c056b5e24330b1c242801deaf2e3854c86'),  # wait functions only (fn-v1), master 41dd66f3, 2026-11-18

    ('timed', 'kernel/src/interrupts.rs', 'c686d2ff054854086e2f27e872b1c0d0eafd3c9aa88636b716775b33288afd0d'),

    ('timed', 'kernel/src/interrupts.rs', 'dac8806ada26bbf32518d7a835d009c96bfd4787aa724a9fd29eefccc6fac62d'),

    ('timed', 'kernel/src/interrupts.rs', 'e79027cac805659384a0ab1ce0e651bed04727d37081c0e1a3e54d905910c43e'),  # entry hardening: NMI IST, NT/IOPL mask, cli + canonical RCX before SYSRET, swapgs lfence (2026-11-18)
    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:9be7e0f042763f122e4881e3f91ce32256e08711eb9531cb73fac73865384dc4'),  # SMAP audit: a kernel fault on a user page is recorded and retried with AC; kernel faults keep PKRU (no wait change), 2026-11-20

    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:c7ac0959a5dec36e2f31c4d10d81cca01f8a0903800114720f7a56a72237b250'),  # PCIe hot-plug slot look on the core-0 tick, 2026-11-19

    ('timed', 'kernel/src/syscalls/mod.rs', 'fn-v1:676eae4ad2ce1171bafcdd21eb7b0d61e5e387ff84e401eb926eecf173191fbb'),  # wait functions only (fn-v1), master 41dd66f3, 2026-11-18

    ('timed', 'kernel/src/syscalls/mod.rs', '5db4172f862dae745c2a5566327d5f0e0d66b7a7814beea7e49ad76651b3e577'),  # IPC v2 syscalls 105/106, 2026-11-18

    ('timed', 'kernel/src/syscalls/mod.rs', '055312eb92a25b451b946caef4f00d1999391840bb782a1697db72e1903b1c41'),

    ('timed', 'kernel/src/syscalls/mod.rs', '318f8602a3e053470c4f6f984fa818f928cae16253dcf9a9946edf1b114995ba'),  # IPC fast path (WS4), 2026-11-17

    ('timed', 'kernel/src/syscalls/mod.rs', 'aa6169383696167b349be8f37819f61fb896239b3ff7aa489f4ffac1a4e11524'),

    ('timed', 'kernel/src/syscalls/mod.rs', '425d2dc341b9dd2b5d03200a38a1ef85f0ed96de103e0524a5d51ba947500fa0'),

    ('timed', 'kernel/src/syscalls/mod.rs', 'd5b9e12bf9f40d9170ee7557343187559a2fe73909d90a251c3982c04a3f078f'),

    ('timed', 'kernel/src/program_workers.rs', 'fn-v1:83a85118b86748220c90c74a4050ea004db73bb95957bcbf1d7e447a3b0c2d24'),  # wait functions only (fn-v1), master 41dd66f3, 2026-11-18

    ('timed', 'kernel/src/program_workers.rs', 'c8ddc4a8002159a6814b651d32ef6fa7cb5f8b131b28e2ced837698bcc1c289b'),  # S9 row task cap (no wait change), 2026-11-19

    ('timed', 'kernel/src/program_workers.rs', '6180ef3fb5702e6bd63e1649b07df8ce39390c8fe69a6a9c93b2e199686dbe8e'),

    ('timed', 'kernel/src/program_workers.rs', '82050a7bd043822bd1593d798dbdf14381d5efba4122a71a63a0948287251f6a'),
    ('timed', 'kernel/src/program_workers.rs', 'fn-v1:2970f89125d00c2b9373f95433b8d983e6cb203d0edb3f643c4fa19eb6a30800'),  # SMAP: WAIT reads and EXIT writes the futex word through smap::user (no wait change), 2026-11-20

    ('timed', 'crates/sex-pdx/src/lib.rs', '8477d3326af90b744f72d300aa26af3b4b8ae7075527ca1b3aa622ea9ec5ccde'),

    ('timed', 'crates/sex-pdx/src/lib.rs', '9eb262eb2108d51f57ae9dc821e6e40a12a9e1003fbfac711422b246ec17fd44'),

    ('timed', 'crates/sex-pdx/src/lib.rs', 'f76238b37b9a35de5bdf5e7e62c95e6788e30e86411ef4ec77d8638b4b82ef05'),

    ('timed', 'crates/sex-pdx/src/lib.rs', 'f9dd629e5cdda6ba58fb130e988d33f0d3a88948278d2f414bf612dca02fc166'),

    ('timed', 'crates/sex-pdx/src/lib.rs', 'c2895d4991c2d48d099daee3e6090063b3288f77c0ad5e9a75201c903f95c984'),

    ('timed', 'crates/sex-pdx/src/lib.rs', 'ef6e695c7535ac077e8c4adef7ded6d79425210a1fd77005940be7f823cab40a'),

    ('timed', 'crates/sex-pdx/src/lib.rs', 'cee8e1525fa104c2c14f398b4eee80f4f63cd0f3f06602310cdf421dc15009c1'),

    ('timed', 'crates/sex-pdx/src/lib.rs', '1b7fe3f1752da8d10ea2f2ea6df5c387ff9ec9969a4287be64fb6e878f4a4d75'),

    ('timed', 'crates/sex-pdx/src/lib.rs', '562ccc2f5cf8cf755e68925f0a65a699fd9e968ac78a44bfe4c7dc84f464e7ab'),

    ('timed', 'crates/sex-pdx/src/lib.rs', 'f00f44669af45f707a4a24ec15f70321ed9ed04565007c9e1b093b42fdd39e96'),

    ('timed', 'crates/sex-pdx/src/lib.rs', '3766c55f455e02199154d9cdbe28c5fc93a454f91a2459fe04e2eafaf8abd24b'),

    ('timed', 'crates/sex-pdx/src/lib.rs', '74a5f4ccbd9aeeb574ff5c9d8f7008b486d89e214ef405ef589711dfda71904b'),

    ('timed', 'crates/sex-pdx/src/lib.rs', 'wait-v1:0f64f51bb2e99d980f283c55f402b56e3f5da5a1d22b814ac98b4b1867b8a3d2'),  # wait fingerprint (wait_fingerprint), 2026-11-16

    ('timed', 'crates/sex-pdx/src/lib.rs', 'wait-v1:aa1083137f9cf350f5a1fe54038943fa82596df2b4c8737d6e4f4fe2e4598946'),  # BLOCK_MAX_RUN 512 KiB + BLOCK_CMD_RUN (no wait change), 2026-11-17

    ('timed', 'crates/sex-pdx/src/lib.rs', 'wait-v1:7c68a173d8b97e90ba5fff4bb165d5785ad4208f7c8f8fa8caf9f6040757b266'),  # BLOCK_MAX_RUN 512 KiB -> 4 MiB (no wait change), 2026-11-19

    ('timed', 'servers/sexnet/src/main.rs', '00da2ed6f93bb473e3944a8a4bc7e38f887676083cfe8cf9195c821cba4fc725'),  # Reviewed restricted-provider intake/polling; the exact Net2 envelope and deadline owners are unchanged. See RESTRICTED_TIMER_SOURCE_REVIEW_2026_11_15.

    ('timed', 'servers/sexnet/src/main.rs', 'd7526adf2002e45afd5ad986808e65e7eee3d5f793f718e62f8893fef51ae10d'),

    ('timed', 'servers/sexnet/src/main.rs', 'fcf8299b6ce8b8acdd0bc005507036087d5569664c08d63da001dc9e694c7253'),

    ('timed', 'servers/sexnet/src/main.rs', '10fd38acaa45e76df8e7bd579e382b66365f46b944d2fc958104b8631476cb5b'),  # first 32 timed returns logged, 2026-11-17

    ('timed', 'servers/sexnet/src/main.rs', '361ad412d188a65e0e6ceebe7e71f518449aea32d466d276356ef10153261b12'),  # master merge of #460 with the NIC interrupt change (same line as PR #482), 2026-11-20

    ('timed', 'servers/sexnet/src/main.rs', 'd994aeb0af740e6157d92744656943261954b99c6828795723c9070d4625ff34'),  # wired NIC interrupt: 10-tick quiet sleep while armed, no stall after a full burst (two-tick envelope unchanged), 2026-11-19

    ('timed', 'servers/sexnet/src/main.rs', '361ad412d188a65e0e6ceebe7e71f518449aea32d466d276356ef10153261b12'),  # #460 device sleep notice is logged and skipped before request handling (no wait change), 2026-11-20

    ('timed', 'servers/sexusb/src/main.rs', '3fb9341fda71262a023114c8115407949ce700c604c7c3327464e79a68af3a81'),

    ('timed', 'servers/sexusb/src/main.rs', 'adc83a02655343df1b83d99dedd252a7e9ee06164055a54420b5e9207b3dba06'),

    ('timed', 'servers/sexusb/src/main.rs', '129171cc0512a8097fe5535c36f8e76a1c358355432f9105f556fe2c454335ec'),
    ('timed', 'servers/sexnet/src/main.rs', 'fcc4ffc50a6302756285ae01c86fcd838852bfbdf4ac4a4b2198550bf2afe400'),  # OP_DEVICE_SLEEP from the kernel logged and skipped after the listen (no wait change), 2026-11-19
    ('timed', 'servers/sexnet/src/main.rs', '361ad412d188a65e0e6ceebe7e71f518449aea32d466d276356ef10153261b12'),  # #451 NIC interrupt sleep + #460 OP_DEVICE_SLEEP notice merged together (both reviewed, two-tick envelope unchanged), 2026-11-20
    ('timed', 'servers/sexnet/src/main.rs', '361ad412d188a65e0e6ceebe7e71f518449aea32d466d276356ef10153261b12'),  # master merge of the OP_DEVICE_SLEEP handler (#460) with the wired NIC interrupt wait (irq_wait, reviewed in its own PR); nothing new, 2026-11-20
    ('timed', 'servers/sexusb/src/main.rs', '2c15ba53f84180a5feb262de17783e3821be45c5f4941d9660835d9c9bb541a6'),  # sleep notice suspends idle ports (bounded link waits); quiet predicate unchanged, 2026-11-19

    ('timed', 'servers/sexusb/src/main.rs', '96d3ea5a52156559eaf7106a145ffe1b08445eb88798fe64645bf92da8abeaae'),  # USB audio class streaming (Qupid #392), 2026-11-19

    ('timed', 'servers/sexnet/src/main.rs', '361ad412d188a65e0e6ceebe7e71f518449aea32d466d276356ef10153261b12'),  # master's Net as of 2026-11-20 (unpinned on master), pinned by Qupid #392

    ('timed', 'servers/sexusb/src/main.rs', '09b8a45c44bf3af5b7941823186b2ad09655ddf6fa57ba60bfbf215cabc3c667'),  # USB audio streaming merged with sleep suspend (Qupid #392), 2026-11-20
    ('timed', 'servers/sexusb/src/main.rs', 'e78d6073dc41fe5b46b75e962e0ac3b5b9e7ab347bb9b95e5e21fed12a3f4e87'),  # Thunderbolt manager polled each pass, waits unchanged, 2026-11-19

    ('timed', 'servers/sexusb/src/main.rs', '09a173d46a7f99edd8c810029e767552230e343f4b9ece7d69e161fe18d7ba5a'),  # Thunderbolt unload/GO2SX on the sleep notice, waits unchanged, 2026-11-20

    ('timed', 'servers/sexusb/src/main.rs', '29fbd1f1d8d3cef6b20bb8920959aa1984650f57483afe0f20e787314c26576b'),  # USB audio merged with Thunderbolt (Qupid #392), 2026-11-20

    ('timed', 'servers/sexusb/src/main.rs', '7f57f601ddae3841b94e199c312e44adcaf64eb6c4ee3cff1ec13595f9ba6f1f'),  # every leased xHCI driven (x17 chipset + Type-C), one quiet wait over all, 2026-11-23
    ('timed', 'servers/sexusb/src/main.rs', '3baa507b1fa1433a8a88696c067e1e77172ae364737a2fe0b3d4f834a01b3358'),  # controllers started outside _start (64 KiB task stack), waits unchanged, 2026-11-23
    ('timed', 'servers/sexnet/src/main.rs', '1010045b80b56ff4264494bc889894bd94b0b99ef0cf95cfa77384cc8d58f8a3'),  # _start moved to big_stack.rs (512 KiB own stack, x17 Wi-Fi overflow); waits unchanged, 2026-11-23

    ('tree', '', '8ec4ce1789d6ddf9623378e848505d1b78ed2a01dcf61cd9cc3e30bb37e260c5'),  # master after #407 + #408 + #422 combined, 2026-11-18

    ('tree', '', 'dd0b57a2633e5dcf5bbfe653d883f3172ff44976bbb5d670af8b114a8d2c6fb2'),  # XSAVE + AVX (stream 5), 2026-11-18

    ('tree', '', '417835283472c60cfd1455bccc223876d2936126736b182b47c1e75f6ed56260'),  # Phase 1a dead kernel modules removed, 2026-11-18

    ('tree', '', '620ffd8bab9d6528e4842df3930d060d4ceacc071b7587db37604bd3ddaf7c6d'),  # IPC v2 objects (#406) + #410 merged on master, 2026-11-18

    ('tree', '', 'ad54b57094dec16de9007a317b15506afc52747967aa9d4fedd100a32b1d95dd'),  # IPC fast path (WS4), 2026-11-17

    ('tree', '', '91e41656109be5dd659d70a70718e0640f68372f35762c34d95a28260b807e92'),

    ('tree', '', 'dd69100da62b94d190510e266327094b2990443442b2a59326b4e60afd2792dc'),

    ('tree', '', '1e5f9a4228d4f0342d7d54c4cbc2cba37b9c59ba1923e0d82b1afa50a687dbcb'),

    ('tree', '', '42f85248058717dfcb4983c4209337b544347a2167abfe769fe30a86330c94b4'),

    ('tree', '', 'b84ac4b152e0920d553a0a5121b31ea516522801e09aac03a499a45637d83707'),

    ('tree', '', 'd39d8695743904116ed5e7bc98b47524ffd018d2b28c17ca16d5a1eddc56307c'),

    ('tree', '', 'fa1efe78d28850a66b795eb44f7ff544f85ac9033673335a02e8ae5fc54056eb'),

    ('tree', '', 'e93d67e07151c4c0f5eed240e0f3a27f9abb58074e26f52934eb8c36963278f7'),

    ('tree', '', 'a897c8b8c617cfef1ec3a7fad038f32f8530b232cf698f9ea896a89950d5a0ec'),  # per-task self-wait sampling, 2026-11-17

    ('tree', '', '95ef2223d462a85888843a0700105ff4538f044360df25138dde638253e06fb5'),  # WS2 kernel heap counters (SYS_STATS OP_KERNEL), unused slab.rs removed, 2026-11-17

    ('tree', '', '24a9360f565da793ccaa3f9dda02c0540af671c7d7f997ea81d9286a28ce9865'),  # entry hardening + security audit (stream 2), 2026-11-18

    ('tree', '', 'bdaa310d6ed632686c4284e34dcee8f2264ef16010014a6caac0013b998cf5bb'),  # BOOT loader refuses key instructions and W+X code (stream 2), 2026-11-18

    ('tree', '', '98e232964db1dbed07859aac5a285b9f80dbfdc87a7fe74adb0d23e7a0ca43ad'),  # stream 2 on top of the IPC fast path (#402), 2026-11-18

    ('tree', '', 'ddd84cbbe668235c1afc410fcaa0373b5388a992f71c1cdf89d39bb1c7173345'),  # W^X for every user mapping + record code scan (stream 2), 2026-11-18

    ('tree', '', '471f85c4ed8912eed8ae8b6ace5e1b6ccef5fc92af580498e3bdc0454c0b582f'),  # stream 2 merged with master (core_local page removed upstream), 2026-11-18

    ('tree', '', 'c620598cd6151890bb134924fcbb76dbe7ab8396503971b66f7e52b1c8251cbd'),  # Kernel plan phase 2: kernel/src/ipc_v2 (endpoint, reply, notification), not wired yet, 2026-11-17

    ('tree', '', '6653e237101288231f1336156721a6401df232d53786312b2ec222f5db2438b3'),  # stream 2 merged with ipc_v2 (stream 4), 2026-11-18

    ('tree', '', '55803e9cff54b5b46b50be5a697c71617e5461f48a37cc9f99168f1046ed2cfd'),  # stream 2 merged with the shared-image CI (#399), 2026-11-18

    ('tree', '', '6371383dfa90b1b27da40ad384b65ebd757ae90284fe6f0f1a083453fb6b1933'),  # authority v2 capability table (inline slots, generations), cheri.rs removed, 2026-11-17

    ('tree', '', 'ace8232c43ac9354d1997d8aed554d48ad8a39bf26507479a00cab0affaea3ae'),  # stream 2 merged with authority v2 and XSAVE (#407, #408), 2026-11-18

    ('tree', '', '22a70bcd8ad7b76d717a4484845ef6920d18fca47b892b0ae4f993a4953a0909'),  # IPC v2 syscalls 105/106 wired (kernel plan phase 2), 2026-11-18

    ('tree', '', 'c74db80e5ed8fa929a2a5253c80949ec3beffe467cfef29ac192dae43234902c'),  # stream 2 merged with IPC v2 syscalls (#418/#421/#422), 2026-11-18

    ('tree', '', 'c90aad02c6aa7df0113ccb215474c805633b552229da4af87ee9c5949ff1b73b'),  # protection views with PCID (plan Phase 5b), 2026-11-17


    ('timed', 'kernel/src/syscalls/mod.rs', 'fn-v1:dcfd9075428ef7e5f81f7f1b7bf46be288047256915f7d60347ddded728251d6'),  # driver restart: inbox watch + hang probe in syscall entry, 2026-11-19

    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:3c77320462a436bde81705e61c9d8087000f124f05d2bd26e3a465c9fd6362cb'),  # device interrupts reach a domain through its inbox (post, then the same unpark); no wait change (K1e part 1), 2026-11-30

    ('timed', 'kernel/src/syscalls/mod.rs', 'fn-v1:896ca2b606569dc76f51e9b72cf640ea3c21910a2a8b347d1a45d3678d01fdeb'),  # syscalls 0/28/29/53/100/101 read and post through the domain's inbox; the wait predicate is inbox.waiting(), same arm/park order (K1e part 1), 2026-11-30

    ('timed', 'kernel/src/init.rs', 'fn-v1:17fb2a31d0ff957c25dc90c2b53f193ffec0add85eb104e7f398d072ffee7d95'),  # fixed service routes moved to the sex_pdx::boot_routes table; the Shell's SLOT_NET grant is a table row, sexnet_id feeds the ids array (no wait change), 2026-12-04
    ('timed', 'crates/sex-pdx/src/lib.rs', 'wait-v1:b7f592c9b2afb7124ead9f7f0b856d79bd17f0ce95ccbf88c93e59f4739a15d4'),  # dead memory-lend wrappers 50/51 removed (wait wrappers unchanged), 2026-12-04
    ('timed', 'crates/sex-pdx/src/lib.rs', 'wait-v1:e3305e01ef309bd8957176f4264cc01f3bcb15be25b582546c35436b2e381630'),  # 50/51 wrappers removed, merged with master (wait wrappers unchanged), 2026-12-05
    ('timed', 'kernel/src/init.rs', 'fn-v1:c862b3b3ee47fc1abe012db4ebecb41c7952164767db0580a2d7764ab5da23f0'),  # route table merged with master's init changes (no wait change), 2026-12-05

    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:aefb24b15d2e2e6f42690238d02a6fbdd6ef1410b988c003744be5a6b936790a'),  # the trap line of a page Denim holds is logged sparsely (no wait change), 2026-12-03
    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:a31c89b600a7497bff6aa2f84153b81e33aab589c919903e866d6d17e5182883'),  # backlog image: lazy pixel pages (#943) + sparse Denim trap log (#1027) together; no wait change, 2026-12-04
    ('timed', 'kernel/src/interrupts.rs', 'fn-v1:e40aa09785910d81c490735277b78a1a9c5e379016b2ecf5e89ba93432659417'),  # hot-plug slot looks left the timer tick for the ACPI service (tick does less; wait path unchanged), 2026-12-05

    ('acpi', '822bebd1f4048d35105a0c7fae00b3112b4c11a6013501cf8de528dc5e42dbf6', 'b13e5f3e739b0000837a81c9ae7212f0356c5d507d04d0f100a421f2ea05ddd6'),  # reviewed cohort (wait loop unchanged), before 2026-11-19

    ('acpi', '24446427547d1f80eeb557e928b5854c27edc8b0caa45d5aebd7a5e6b460e531', '227ca3f652dd675bca14b52f9f287c70139dd1b999d1db3ffe462f0183682616'),  # reviewed cohort (wait loop unchanged), before 2026-11-19

    ('acpi', '269576f3cc365e9987edf36ab958dce3f4d42d3c79ba6fa697cbace95e96a584', '227ca3f652dd675bca14b52f9f287c70139dd1b999d1db3ffe462f0183682616'),  # Alienware WMI fans/profiles and Dell hotkeys (wait unchanged), 2026-11-19

    ('acpi', '42b7fc5891ed364bf6b3a805dc481065cbed05be7fad84f4fa0c205cdf26326f', '1e6111a0f1ba1be3f21be3cf8ff6425a5c63bdf653ae5318801e985520942669'),  # SMBIOS table + Dell battery charge modes, CTL_CHARGE (wait unchanged), 2026-11-19

    ('acpi', '5ae985960d2de531913dd283257fa48a08c285694971ae15601672a8d78a6266', '1e6111a0f1ba1be3f21be3cf8ff6425a5c63bdf653ae5318801e985520942669'),  # bounded() reentrant for nested WMI calls (wait unchanged), 2026-11-19

    ('acpi', '2456130585cec58be8f2fe41e758175ce79e83faefa3c09bf6acf73b3fc917af', '227ca3f652dd675bca14b52f9f287c70139dd1b999d1db3ffe462f0183682616'),  # FADT PM1 blocks outside IO space refused before FixedRegisters::new; wait loop unchanged.

    ('acpi', 'd3e47eb0e96b763b478280e49ea90b80905846d50e4462e21e33c51ac9c07520', '1e6111a0f1ba1be3f21be3cf8ff6425a5c63bdf653ae5318801e985520942669'),  # x17 WMI/charge work merged with the FADT PM1 check (wait unchanged), 2026-11-19

    ('acpi', '8e6bb20e7be6ff97c756986704690f9a5ad3791d77106b69de16bfcc5618590a', '231583a434ade78732de80b01c85ec47612099338adcc832e0c52e6b0c4e9142'),  # power.rs gains OP_DEVICE_SLEEP; sexacpi reports every MWAIT _CST state (wait loop unchanged), 2026-11-20

    ('acpi', 'bebe39ef539901e45a8b979c2c9e2f17bbe30d4cff62abfb98e0283f61f67721', '1f593d9e2de0d324237d4be805ebd9e916b48bfa426f4a9b9c7f2626ee1a0f79'),  # x17 WMI/charge (CTL_CHARGE) merged with OP_DEVICE_SLEEP and MWAIT _CST reporting (wait unchanged), 2026-11-20

    ('acpi', '2dd1de9e1bb4de69e2e1cca06d56bc130d04173dc47a50caa4d57039257d34de', '1f593d9e2de0d324237d4be805ebd9e916b48bfa426f4a9b9c7f2626ee1a0f79'),  # x17 trackpad: ACPI _HID/_CID match ignores case (wait loop unchanged), 2026-11-26

    ('acpi', 'e502d577a5ac820e615725ba63c52ff498256aec12ae9a27e3606a31714e60f1', '58d75780cd168c6538c0388da110fbc966e13b7cd169b20a012070ee75821884'),  # x17 trackpad + battery/lid ref unwrap, _BIF fallback, 16th SSDT & _CST diagnostics + power::PROFILE (wait loop unchanged), 2026-11-26

    ('acpi', '6ef80a67392cc86b28d57c7e2ed53c3484f5e53cc88599e522e55023d98b7b23', '19c24cbf7758b2a07386c8d4f4756c585cf2ba7e365e5aed65f64f5e3ec21363'),  # x17 WMI hotkeys (Brightness, GModeToggle, MicMute counter in Sensors; wait loop unchanged), 2026-11-27

    ('acpi', 'e502d577a5ac820e615725ba63c52ff498256aec12ae9a27e3606a31714e60f1', '1e34e043d5df4cda6048d2214d4c874784e00be0f2d143eb979b24f97b6701f0'),  # power::RESTART_ONLY for Spindle's `restart` (wait loop unchanged), 2026-11-27

    ('acpi', 'e502d577a5ac820e615725ba63c52ff498256aec12ae9a27e3606a31714e60f1', '9b49816283817e6dd3a9b108b574842df892074ee82b10766046019268e00f23'),  # power::OP_DISPLAY_BACKLIGHT for native Intel eDP brightness (wait loop unchanged), 2026-11-28

    ('acpi', '6ef80a67392cc86b28d57c7e2ed53c3484f5e53cc88599e522e55023d98b7b23', 'c9ad1784233989efcdcb7d5a84cc174d155850fda2659f1c4bd0bb35acbe2ec5'),  # noir x17 WMI hotkeys merged with power::RESTART_ONLY (wait loop unchanged), 2026-11-28

    ('acpi', '6ef80a67392cc86b28d57c7e2ed53c3484f5e53cc88599e522e55023d98b7b23', '68f34530a768c3fc96a274d06bac35e0ee1cb7cd89c383920c385249a0bac231'),  # noir x17 WMI hotkeys merged with power::OP_DISPLAY_BACKLIGHT (wait loop unchanged), 2026-11-28

    ('acpi', '67a8de668922f5fbed17255d2ac13c1b1a5b24367722615c81a7a2b9f912ea40', '68f34530a768c3fc96a274d06bac35e0ee1cb7cd89c383920c385249a0bac231'),  # x17 brightness hotkeys from Dell WMI / ACPI video forwarded to Input (touchpad::OP_HOTKEY; wait loop unchanged), 2026-11-29

    ('acpi', '1e93602e19e904b623e9a3b6e3592341a1184e116403d6244432ccbe08a26e81', '5fa9bedff98465e6733f25993635fce644b3d257ea05415ca414237facbf1604'),  # RTX 3070 run-time wake/park, power::CTL_DGPU (wait loop unchanged), 2026-11-29

    ('acpi', '63b9dd6add48fc444e85e1b4ad088d5e942e580594a11d0e1c81b044db7f699d', '53cfae9941a964d34dcded191f63869afbc79defba257ab4b7d2a1736cbb96f4'),  # backlog image: x17 brightness hotkeys (#853) merged with RTX 3070 wake/park power::CTL_DGPU (#930) (wait loop unchanged), 2026-12-04

    ('acpi', 'a7764fe1890407a2f51c26cd8957e961c74486a7753576562d00041e72d8650a', '68f34530a768c3fc96a274d06bac35e0ee1cb7cd89c383920c385249a0bac231'),  # sexacpi: mod lines for standalone fan_curve/power_profile/sleep_state/power_governor helpers (wait loop unchanged), 2026-12-04

    ('acpi', '2c953b69e07a14a9cd70cbb4dca20ad06ccea17807bffd5a9a65c09007c0b790', '53cfae9941a964d34dcded191f63869afbc79defba257ab4b7d2a1736cbb96f4'),  # master: x17 hotkeys + RTX wake/park cohort with megawave sexacpi helper mod lines (#1069) (wait loop unchanged), 2026-12-05

    ('acpi', '1f3075ce80d961df883ad356392134131982b46aef4f4afa5bda716dd383f701', '53cfae9941a964d34dcded191f63869afbc79defba257ab4b7d2a1736cbb96f4'),  # A14 batch: ASUS WMI controls merged with x17 hotkeys + RTX 3070 wake/park (wait loop unchanged), 2026-12-05

    ('acpi', 'cab9ae75fa4d241e872cc65fff63450ad616f813b4d8fd62167a2cc6b4289d66', '53cfae9941a964d34dcded191f63869afbc79defba257ab4b7d2a1736cbb96f4'),  # #1092 on master: A14 ASUS WMI + megawave sexacpi helper mod lines (#1069) + x17 hotkeys/RTX wake (wait loop unchanged), 2026-12-05

    ('acpi', 'fe8b04b29a140c484d591a797ea83c732b327a8d982b238fc9777042a2c8dd59', '6b42bc196926dd3d97bd2319d3673b0aebf899b145877b38b349289a28fd28fd'),  # PCIe hot-plug looks run from the service loop, FW_HOTPLUG added to power.rs (64-tick wait unchanged), 2026-12-05

    ('acpi', 'eada3168fcf014c15a6f49579489afd19588e72dbe016fc694408b383dc4966d', 'b7ff58990308f9e5acf17191429ad4c683101632058244034d9ceac0351a62c2'),  # RTX 3070 hybrid graphics broker (sex_laptop::dgpu_policy driven each pass), _ON whatever _STA says, power::CTL_DGPU_USE (64-tick wait unchanged), 2026-12-05

    ('acpi', 'bcc77f2bfae18a86fe82939b226457a18ac78d42056b1ff8e83108034e8336d0', 'c015bdcf4c2c007a3f232c30d344f1d750cb94299dcb8c05b0cabcbe43f07d24'),  # hybrid graphics broker (#1095) and hot-plug looks together (64-tick wait unchanged), 2026-12-05

    ('observer', 'servers/silk-shell/src/wait_observer.rs', '99900d657e10aa0aca89e34bdd2b632207aebe2e1655eeb5bc0a16a03b73c5fc'),  # reviewed passive observer cohort

    ('observer', 'servers/silk-shell/src/main.rs', 'wait-v2:0e6f27a786a0f5b098573068bfc77345fb22f6dadace57ace1c93ef7f53642c9'),  # idle wait wakes every 100 ms only while boot still owes Spindle (quiet boot #1075; no observer change), 2026-12-05

    ('observer', 'crates/sex-pdx/src/system_stats.rs', '80a340a08a8ca1a73ec9e8ca0a719b0614e7b555870424f3cf3656c5f014f7e6'),  # reviewed passive observer cohort

    ('observer', 'crates/sex-pdx/src/crash_log.rs', '4d69a414fb8d0132b788372a724b3e29b029b6f99ebd9eff2219f803775b2e6e'),  # OP_HOTSWAP_PART + hotswap_part (no observer change), 2026-11-27

    ('observer', 'crates/sex-pdx/src/web.rs', '2fe778508a77875661857ebdc16ac9e038c76e532f3db75a5a6d0264dee1d071'),  # READY kind 24 for async readiness (no observer change; L06), 2026-12-06  # TLS_ALPN_NONE_FLAG for mail TLS (no observer change; PR 1155), 2026-12-05

    ('observer', 'kernel/src/cpu_account.rs', 'bb3ecda737e713e83d364896a51d106bdee7324471278c5eb7632e5b6aecd8e2'),  # core_view: Relaxed reads only (reviewed by the microkernel thread, 2026-11-20); #396 Denim counter merged (x17 PR sweep, 2026-11-21).

    ('observer', 'kernel/src/core_local.rs', '9f13b0943fc45d50ee0425d070124ea4f5b51d127ea3ba9b372f8831d0c15a31'),  # events and answers go through the domain's inbox (no observer change; K1e part 1), 2026-11-30

    ('observer', 'kernel/src/app_resources.rs', 'a8fdc7c153a9acdc64de30d5f3e4f3e2f21f662b121a89beceae057dd6b045ad'),  # exit watch and lent pages (no observer change), 2026-12-04  # retire returns lazy pixel pages (no observer change), 2026-12-03  # a holder given up on is not waited for (no observer change), 2026-11-30  # program memory grants logged per 64 MiB (no observer change; Zebra #963), 2026-11-30  # exit notice and release-wait log lines say what a row waits for (no observer change), 2026-11-30  # events and answers go through the domain's inbox (no observer change; K1e part 1), 2026-11-30

    ('observer', 'kernel/src/service_restart.rs', '69c35dfa3100fad1ac8a27fd5909b99462a539a08041b8e538f0db421dab21ab'),  # MAX_PAGES 2048 -> 4096, a whole 16 MiB slot (no observer change), 2026-12-05  # starts_again and gone accessors (no observer change), 2026-11-30  # events and answers go through the domain's inbox (no observer change; K1e part 1), 2026-11-30

    ('observer', 'kernel/src/crash_log.rs', 'b3993601fc9b62fcd055f08843a88614bd349b021eea21852a34058033a006f5'),  # events and answers go through the domain's inbox (no observer change; K1e part 1), 2026-11-30

    ('observer', 'crates/sex-pdx/src/app_catalog.rs', 'f513161fbd83ce19525cfe3d8bc94992ee96a6b48f7f8dafefe999c8fae60b92'),  # program rows 9-16 (no observer change), 2026-11-28
)
