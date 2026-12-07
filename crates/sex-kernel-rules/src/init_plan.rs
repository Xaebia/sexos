// SPDX-License-Identifier: GPL-3.0-only
//! Pure, hardware-free boot initialization tables, validation, and planning rules.
//!
//! Nothing here touches hardware, takes a kernel lock, or names a kernel type.
//! `kernel/src/init.rs` supplies live IDs, module paths, and capability-table
//! probes; this module holds the deterministic spawn tables, optional driver
//! metadata, framebuffer geometry/extent planning, recorder profile checks,
//! successor spawn/route tables, browser-source preflight and metadata checks,
//! genesis capability grant plans, power-grant specs, restart-capture order,
//! and quiet-desktop dormancy rules.

/// Canonical genesis capability slot numbers (compile-time verified against `sex_pdx` in kernel).
pub const SLOT_STORAGE: u64 = 1;
pub const SLOT_SEXT: u64 = 2;
pub const SLOT_DISPLAY: u64 = 5;
pub const SLOT_SHELL: u64 = 6;
pub const SLOT_BELL: u64 = 12;
pub const SLOT_LINEN: u64 = 13;
pub const SLOT_NET: u64 = 18;
pub const TOUCHPAD_ROUTE_SLOT: u64 = 61;
pub const POWER_SLOT: u64 = 62;
pub const CLOCK_SOURCE_SLOT: u64 = 61;
pub const SHELL_ROUTE_SLOT: u64 = 256;
pub const VM_SLOT: u64 = 261;
pub const WEB_SHELL_SLOT: u64 = 262;
pub const KEYCHAIN_NET_SLOT: u64 = 1020;
pub const SELF_CATALOG_SLOT: u64 = 48;
pub const CLOSE_SLOTS: [u64; 3] = [41, 42, 43];

/// Canonical optional driver PD IDs and PKU keys.
pub const ACPI_SERVICE_PD: u32 = 50;
pub const ACPI_SERVICE_KEY: u8 = 4;
pub const DENIM_PD: u32 = 51;
pub const DENIM_KEY: u8 = 14;
pub const CUFFLINKS_PD: u32 = 52;
pub const CUFFLINKS_KEY: u8 = 4;
pub const GPU_PD: u32 = 53;
pub const GPU_KEY: u8 = 1;
pub const SADDLE_PD: u32 = 54;
pub const SADDLE_KEY: u8 = 4;
pub const SEXUVC_PD: u32 = 55;
pub const SEXUVC_KEY: u8 = 4;

/// Canonical power authority bitmasks (matching `sex_pdx::power`).
pub const POWER_REQUEST: u8 = 1;
pub const POWER_FLUSH: u8 = 2;
pub const POWER_SENSE: u8 = 4;
pub const POWER_FIRMWARE: u8 = 8;
pub const POWER_PROFILE: u8 = 16;
pub const POWER_RESTART_ONLY: u8 = 32;

/// Power rights granted to Spindle incarnations.
pub const SPINDLE_POWER_RIGHTS: u8 = POWER_SENSE | POWER_PROFILE | POWER_RESTART_ONLY;

/// Maximum allowed size of `CapabilityData` in bytes for history-recovery budget.
pub const MAX_CAPABILITY_DATA_BYTES: usize = 128;

/// Compile-time mirror check: verifies every canonical constant in this module
/// matches the `sex_pdx` / kernel values passed in from `kernel/src/init.rs`.
#[allow(clippy::too_many_arguments)]
pub const fn verify_protocol_constants(
    pds: [u32; 7],
    keys: [u8; 6],
    slots: [u64; 17],
    power_bits: [u8; 6],
) -> bool {
    pds[0] == ACPI_SERVICE_PD
        && pds[1] == DENIM_PD
        && pds[2] == CUFFLINKS_PD
        && pds[3] == GPU_PD
        && pds[4] == SADDLE_PD
        && pds[5] == SEXUVC_PD
        && pds[6] == SADDLE_PD
        && keys[0] == ACPI_SERVICE_KEY
        && keys[1] == DENIM_KEY
        && keys[2] == CUFFLINKS_KEY
        && keys[3] == GPU_KEY
        && keys[4] == SADDLE_KEY
        && keys[5] == SEXUVC_KEY
        && slots[0] == SLOT_STORAGE
        && slots[1] == SLOT_SEXT
        && slots[2] == SLOT_DISPLAY
        && slots[3] == SLOT_SHELL
        && slots[4] == SLOT_BELL
        && slots[5] == SLOT_LINEN
        && slots[6] == SLOT_NET
        && slots[7] == TOUCHPAD_ROUTE_SLOT
        && slots[8] == POWER_SLOT
        && slots[9] == SHELL_ROUTE_SLOT
        && slots[10] == VM_SLOT
        && slots[11] == WEB_SHELL_SLOT
        && slots[12] == KEYCHAIN_NET_SLOT
        && slots[13] == SELF_CATALOG_SLOT
        && slots[14] == CLOSE_SLOTS[0]
        && slots[15] == CLOSE_SLOTS[1]
        && slots[16] == CLOSE_SLOTS[2]
        && power_bits[0] == POWER_REQUEST
        && power_bits[1] == POWER_FLUSH
        && power_bits[2] == POWER_SENSE
        && power_bits[3] == POWER_FIRMWARE
        && power_bits[4] == POWER_PROFILE
        && power_bits[5] == POWER_RESTART_ONLY
}

/// How a core service spawn is logged after creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpawnLogKind {
    None,
    Store,
    WithPath,
    WithDomainId,
}

/// Deterministic core service boot entry (domain IDs 1..=15).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreServiceSpec {
    pub domain_id: u8,
    pub name: &'static str,
    pub log_kind: SpawnLogKind,
}

/// Fixed spawn order (deterministic domain IDs 1..=15).
pub const CORE_SERVICES: [CoreServiceSpec; 15] = [
    CoreServiceSpec { domain_id: 1, name: "sexdisplay", log_kind: SpawnLogKind::None },
    CoreServiceSpec { domain_id: 2, name: "sexdrive", log_kind: SpawnLogKind::None },
    CoreServiceSpec { domain_id: 3, name: "silk-shell", log_kind: SpawnLogKind::None },
    CoreServiceSpec { domain_id: 4, name: "sexinput", log_kind: SpawnLogKind::None },
    CoreServiceSpec { domain_id: 5, name: "sexusb", log_kind: SpawnLogKind::None },
    CoreServiceSpec { domain_id: 6, name: "silkbar", log_kind: SpawnLogKind::None },
    CoreServiceSpec { domain_id: 7, name: "linen", log_kind: SpawnLogKind::None },
    CoreServiceSpec { domain_id: 8, name: "sexstore", log_kind: SpawnLogKind::Store },
    CoreServiceSpec { domain_id: 9, name: "quil", log_kind: SpawnLogKind::WithPath },
    CoreServiceSpec { domain_id: 10, name: "sexbell", log_kind: SpawnLogKind::WithPath },
    CoreServiceSpec { domain_id: 11, name: "sexfiles", log_kind: SpawnLogKind::WithPath },
    CoreServiceSpec { domain_id: 12, name: "spindle", log_kind: SpawnLogKind::WithPath },
    CoreServiceSpec { domain_id: 13, name: "sexnet", log_kind: SpawnLogKind::WithPath },
    CoreServiceSpec { domain_id: 14, name: "sext", log_kind: SpawnLogKind::WithDomainId },
    CoreServiceSpec { domain_id: 15, name: "kaleidoscope", log_kind: SpawnLogKind::WithDomainId },
];

/// Boot domain names indexed by domain ID `0..16`.
pub const BOOT_NAMES: [&str; 16] = [
    "unknown",
    "sexdisplay",
    "sexdrive",
    "silk-shell",
    "sexinput",
    "sexusb",
    "silkbar",
    "linen",
    "sexstore",
    "quil",
    "sexbell",
    "sexfiles",
    "spindle",
    "sexnet",
    "sext",
    "kaleidoscope",
];

/// Optional Ring-3 driver/service names indexed by `pd_id - 50` for `50..56`.
pub const DRIVER_NAMES: [&str; 6] =
    ["sexacpi", "denim", "cufflinks", "sexgpu-nv", "saddle", "sexuvc"];

/// Resolve a boot or driver PD ID to its static diagnostic name.
pub fn boot_domain_name(pd_id: u32) -> &'static str {
    match pd_id as usize {
        n @ 0..16 => BOOT_NAMES[n],
        n @ 50..56 => DRIVER_NAMES[n - 50],
        _ => "unknown",
    }
}

/// Recorded protection-domain IDs for the 15 deterministic core services (slot 0 unused).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BootServiceIds {
    pub ids: [u32; 16],
}

impl BootServiceIds {
    pub const fn new() -> Self {
        Self { ids: [0; 16] }
    }

    pub fn record(&mut self, domain_id: u8, id: u32) {
        let idx = domain_id as usize;
        if idx > 0 && idx < self.ids.len() {
            self.ids[idx] = id;
        }
    }

    pub const fn get(&self, domain_id: u8) -> u32 {
        let idx = domain_id as usize;
        if idx < self.ids.len() {
            self.ids[idx]
        } else {
            0
        }
    }

    pub const fn as_route_ids(&self) -> &[u32; 16] {
        &self.ids
    }

    pub const fn display(&self) -> u32 { self.ids[1] }
    pub const fn drive(&self) -> u32 { self.ids[2] }
    pub const fn shell(&self) -> u32 { self.ids[3] }
    pub const fn input(&self) -> u32 { self.ids[4] }
    pub const fn usb(&self) -> u32 { self.ids[5] }
    pub const fn bar(&self) -> u32 { self.ids[6] }
    pub const fn linen(&self) -> u32 { self.ids[7] }
    pub const fn store(&self) -> u32 { self.ids[8] }
    pub const fn quil(&self) -> u32 { self.ids[9] }
    pub const fn bell(&self) -> u32 { self.ids[10] }
    pub const fn files(&self) -> u32 { self.ids[11] }
    pub const fn spindle(&self) -> u32 { self.ids[12] }
    pub const fn net(&self) -> u32 { self.ids[13] }
    pub const fn sext(&self) -> u32 { self.ids[14] }
    pub const fn kaleido(&self) -> u32 { self.ids[15] }

    /// Legacy BOOT text apps stay dormant on the quiet physical desktop.
    pub fn is_quiet_desktop_dormant(&self, pd_id: u32, quiet: bool) -> bool {
        quiet && [self.kaleido(), self.linen(), self.quil()].contains(&pd_id)
    }
}

/// How an optional service module path is matched against boot modules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathMatch {
    Contains,
    EndsWith,
}

/// Slot in `OptionalServiceIds` for an optional Ring-3 service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptionalServiceSlot {
    Acpi,
    Denim,
    Cufflinks,
    Uvc,
    Saddle,
    Gpu,
}

/// Static metadata for an optional Ring-3 driver or system service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptionalServiceSpec {
    pub slot: OptionalServiceSlot,
    pub needle: &'static str,
    pub path_match: PathMatch,
    pub pd_id: u32,
    pub pku_key: u8,
    pub name: &'static str,
    pub organ: &'static str,
    pub identity_err: &'static str,
}

impl OptionalServiceSpec {
    pub fn matches_path(&self, path: &str) -> bool {
        match self.path_match {
            PathMatch::Contains => path.contains(self.needle),
            PathMatch::EndsWith => path.ends_with(self.needle),
        }
    }
}

/// Deterministic spawn table for all 6 optional Ring-3 drivers/services.
pub const OPTIONAL_SERVICES: [OptionalServiceSpec; 6] = [
    OptionalServiceSpec {
        slot: OptionalServiceSlot::Acpi,
        needle: "sexacpi",
        path_match: PathMatch::Contains,
        pd_id: ACPI_SERVICE_PD,
        pku_key: ACPI_SERVICE_KEY,
        name: "sexacpi",
        organ: "senses",
        identity_err: "BOOT_ACPI_IDENTITY",
    },
    OptionalServiceSpec {
        slot: OptionalServiceSlot::Denim,
        needle: "/denim",
        path_match: PathMatch::EndsWith,
        pd_id: DENIM_PD,
        pku_key: DENIM_KEY,
        name: "denim",
        organ: "memory",
        identity_err: "BOOT_OPT_IDENTITY",
    },
    OptionalServiceSpec {
        slot: OptionalServiceSlot::Cufflinks,
        needle: "/cufflinks",
        path_match: PathMatch::EndsWith,
        pd_id: CUFFLINKS_PD,
        pku_key: CUFFLINKS_KEY,
        name: "cufflinks",
        organ: "senses",
        identity_err: "BOOT_OPT_IDENTITY",
    },
    OptionalServiceSpec {
        slot: OptionalServiceSlot::Uvc,
        needle: "/sexuvc",
        path_match: PathMatch::EndsWith,
        pd_id: SEXUVC_PD,
        pku_key: SEXUVC_KEY,
        name: "sexuvc",
        organ: "senses",
        identity_err: "BOOT_OPT_IDENTITY",
    },
    OptionalServiceSpec {
        slot: OptionalServiceSlot::Saddle,
        needle: "/saddle",
        path_match: PathMatch::EndsWith,
        pd_id: SADDLE_PD,
        pku_key: SADDLE_KEY,
        name: "saddle",
        organ: "senses",
        identity_err: "BOOT_OPT_IDENTITY",
    },
    OptionalServiceSpec {
        slot: OptionalServiceSlot::Gpu,
        needle: "/sexgpu-nv",
        path_match: PathMatch::EndsWith,
        pd_id: GPU_PD,
        pku_key: GPU_KEY,
        name: "sexgpu-nv",
        organ: "core",
        identity_err: "BOOT_OPT_IDENTITY",
    },
];

/// Recorded PD IDs for optional Ring-3 services.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptionalServiceIds {
    pub acpi: u32,
    pub denim: u32,
    pub cufflinks: u32,
    pub uvc: u32,
    pub saddle: u32,
    pub gpu: u32,
}

impl OptionalServiceIds {
    pub const fn new() -> Self {
        Self { acpi: 0, denim: 0, cufflinks: 0, uvc: 0, saddle: 0, gpu: 0 }
    }

    pub fn record(&mut self, slot: OptionalServiceSlot, id: u32) {
        match slot {
            OptionalServiceSlot::Acpi => self.acpi = id,
            OptionalServiceSlot::Denim => self.denim = id,
            OptionalServiceSlot::Cufflinks => self.cufflinks = id,
            OptionalServiceSlot::Uvc => self.uvc = id,
            OptionalServiceSlot::Saddle => self.saddle = id,
            OptionalServiceSlot::Gpu => self.gpu = id,
        }
    }
}

/// Validate genesis display/shell/input domain IDs against protocol constants.
pub fn validate_genesis_identities(
    core: &BootServiceIds,
    expected_display: u32,
    expected_shell: u32,
    expected_input: u32,
) -> Result<(), &'static str> {
    if core.display() != 0 && core.display() != expected_display {
        return Err("DISPLAY_READY_GENESIS_ID_MISMATCH");
    }
    if core.shell() != 0 && core.input() != 0 {
        if core.shell() != expected_shell {
            return Err("SHELL_READY_GENESIS_ID_MISMATCH");
        }
        if core.input() != expected_input {
            return Err("SHELL_READY_INPUT_ID_MISMATCH");
        }
    }
    Ok(())
}

/// Validate that core boot app targets match the app catalog's genesis spawn order.
pub fn validate_catalog_spawn_order(
    core: &BootServiceIds,
    expected_quil: u32,
    expected_spindle: u32,
    expected_browser: u32,
) -> Result<(), &'static str> {
    if (core.quil(), core.spindle(), core.kaleido())
        == (expected_quil, expected_spindle, expected_browser)
    {
        Ok(())
    } else {
        Err("BOOT_CATALOG_SPAWN_ORDER")
    }
}

/// Validate UIIR shell/display domain IDs against protocol constants.
pub fn validate_uiir_domains(
    core: &BootServiceIds,
    expected_shell: u32,
    expected_display: u32,
) -> Result<(), &'static str> {
    if (core.shell(), core.display()) == (expected_shell, expected_display) {
        Ok(())
    } else {
        Err("BOOT_UIIR_DOMAINS")
    }
}

/// Validate boot phase and holder domain ID before browser-source preflight.
pub fn validate_source_genesis(
    boot_phase: u8,
    expected_phase: u8,
    net_id: u32,
) -> Result<(), &'static str> {
    if boot_phase != expected_phase {
        return Err("BOOT_SOURCE_GENESIS_PHASE");
    }
    if net_id != 13 {
        return Err("BOOT_SOURCE_HOLDER");
    }
    Ok(())
}

/// Validate that the three demand-paging genesis domains are present.
pub fn validate_paging_domains(core: &BootServiceIds) -> Result<(), &'static str> {
    if core.sext() != 0 && core.kaleido() != 0 && core.bell() != 0 {
        Ok(())
    } else {
        Err("BOOT_PAGING_DOMAINS_MISSING")
    }
}

/// Validate post-seal kernel heap accounting invariants.
pub fn validate_heap_budget(bytes: usize, used: usize, free: usize) -> Result<(), &'static str> {
    if bytes > 0 && used.checked_add(free) == Some(bytes) {
        Ok(())
    } else {
        Err("BOOT_HEAP_BUDGET")
    }
}

/// Validate the immutable TLS boot profile invariants.
pub fn validate_tls_boot_profile(
    host_name: &[u8],
    expected_name: &[u8],
    has_tls_endpoint: bool,
) -> Result<(), &'static str> {
    if host_name != expected_name {
        return Err("BOOT_TLS_EXPECTED_NAME");
    }
    if !has_tls_endpoint {
        return Err("BOOT_TLS_ENDPOINT_PROFILE");
    }
    Ok(())
}

/// Validate capability-data size budget for history recovery.
pub fn validate_capability_budget(cap_data_bytes: usize) -> Result<(), &'static str> {
    if cap_data_bytes <= MAX_CAPABILITY_DATA_BYTES {
        Ok(())
    } else {
        Err("BOOT_HISTORY_CAPABILITY_BUDGET")
    }
}

/// Validate phase and subject preconditions for a browser successor route grant.
pub fn validate_browser_route_preconditions(
    boot_phase: u8,
    expected_phase: u8,
    is_browser_successor: bool,
) -> Result<(), &'static str> {
    if boot_phase != expected_phase {
        return Err("BOOT_BROWSER_ROUTE_PHASE");
    }
    if !is_browser_successor {
        return Err("BOOT_BROWSER_ROUTE_SUBJECT");
    }
    Ok(())
}

/// Validated framebuffer handoff parameters and page-aligned remap span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FramebufferPlan {
    pub packed_pitch: u64,
    pub fb_size: u64,
    pub remap_start: u64,
    pub remap_end: u64,
    pub inbox_msg: [u64; 6],
}

/// Validate firmware framebuffer geometry and compute the user-accessible page range
/// and display handoff message.
pub fn plan_framebuffer_handoff(
    address: u64,
    width: u64,
    height: u64,
    pitch: u64,
    bpp: u16,
) -> Result<FramebufferPlan, &'static str> {
    let packed_pitch = width.checked_mul(4).ok_or("BOOT_DISPLAY_FRAME_PITCH")?;
    if pitch < packed_pitch || pitch % 4 != 0 {
        return Err("BOOT_DISPLAY_FRAME_PITCH");
    }
    if bpp != 32 {
        return Err("BOOT_DISPLAY_FRAME_FORMAT");
    }
    let fb_size = pitch.checked_mul(height).ok_or("BOOT_DISPLAY_FRAMEBUFFER_EXTENT")?;
    let remap_start = address & !0xFFF;
    let remap_end = address
        .checked_add(fb_size)
        .and_then(|end| end.checked_add(4095))
        .map(|end| end & !0xFFF)
        .ok_or("BOOT_DISPLAY_FRAMEBUFFER_EXTENT")?;
    let inbox_msg = [0x11, 1, address, width | (height << 32), pitch / 4, 0];
    Ok(FramebufferPlan { packed_pitch, fb_size, remap_start, remap_end, inbox_msg })
}

/// Pick the largest 32-bpp firmware video mode by pixel area, or fall back to `(width, height)`.
pub fn select_largest_32bpp_mode<I>(modes: I, fallback: (u64, u64)) -> (u64, u64)
where
    I: IntoIterator<Item = (u64, u64, u16)>,
{
    modes
        .into_iter()
        .filter(|&(_, _, bpp)| bpp == 32)
        .map(|(w, h, _)| (w, h))
        .max_by_key(|&(w, h)| w.saturating_mul(h))
        .unwrap_or(fallback)
}

/// Pure catalog row summary for recorder profile validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecorderCandidate {
    pub is_program: bool,
    pub ordinal: u8,
    pub target: u32,
    pub key: u8,
}

impl RecorderCandidate {
    pub const fn new(is_program: bool, ordinal: u8, target: u32, key: u8) -> Self {
        Self { is_program, ordinal, target, key }
    }
}

/// Validate that the desktop recorder target is a private reusable key-5 program
/// successor anchored at row 41 with no other successor sharing key 5.
pub fn validate_recorder_profile(
    row: RecorderCandidate,
    anchor: Option<RecorderCandidate>,
    all_incarnations: &[RecorderCandidate],
) -> Result<(), &'static str> {
    if !(row.is_program && row.ordinal != 0 && row.key == 5) {
        return Err("BOOT_RECORD_PRIVATE_ROW");
    }
    let anchor = anchor.ok_or("BOOT_RECORD_ANCHOR")?;
    if !(anchor.ordinal == 0 && anchor.target == 41) {
        return Err("BOOT_RECORD_ANCHOR_IDENTITY");
    }
    if all_incarnations.iter().any(|other| {
        other.is_program
            && other.ordinal != 0
            && other.target != row.target
            && other.key == row.key
    }) {
        return Err("BOOT_RECORD_SHARED_KEY");
    }
    Ok(())
}

/// Select the unique element matching `pred`, distinguishing missing vs ambiguous matches.
pub fn select_unique_by<'a, T>(
    items: &'a [T],
    mut pred: impl FnMut(&T) -> bool,
    missing_err: &'static str,
    ambiguous_err: &'static str,
) -> Result<&'a T, &'static str> {
    let mut iter = items.iter().filter(|item| pred(item));
    let first = iter.next().ok_or(missing_err)?;
    if iter.next().is_some() {
        return Err(ambiguous_err);
    }
    Ok(first)
}

/// App family for BOOT-reserved successor incarnations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SuccessorAppKind {
    Quil,
    Spindle,
    Browser,
    Program,
}

/// Planned spawn parameters for a BOOT-reserved successor incarnation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuccessorSpawnPlan {
    pub module_needle: &'static str,
    pub layout: u8,
    pub pkey: u8,
}

/// Map a successor catalog row to its module needle, layout ID, and hardware key.
pub fn plan_successor_spawn(
    app: SuccessorAppKind,
    target: u32,
    key: u32,
) -> Result<SuccessorSpawnPlan, &'static str> {
    let module_needle = match app {
        SuccessorAppKind::Quil => "quil",
        SuccessorAppKind::Spindle => "spindle",
        SuccessorAppKind::Browser => "kaleidoscope",
        SuccessorAppKind::Program => "hello",
    };
    let layout = u8::try_from(target).map_err(|_| "BOOT_SUCCESSOR_LAYOUT")?;
    let pkey = u8::try_from(key).map_err(|_| "BOOT_SUCCESSOR_KEY")?;
    Ok(SuccessorSpawnPlan { module_needle, layout, pkey })
}

/// Ordered `(pd_id, domain_slot)` list for service restart snapshot capture.
pub fn restart_capture_plan(core: &BootServiceIds, opt: &OptionalServiceIds) -> [(u32, u8); 13] {
    [
        (core.net(), 13),
        (core.files(), 11),
        (core.input(), 4),
        (core.bell(), 10),
        (core.display(), 1),
        (core.shell(), 3),
        (opt.denim, DENIM_PD as u8),
        (opt.saddle, SADDLE_PD as u8),
        (core.drive(), 2),
        (core.usb(), 5),
        (opt.acpi, ACPI_SERVICE_PD as u8),
        (opt.cufflinks, CUFFLINKS_PD as u8),
        (opt.gpu, GPU_PD as u8),
    ]
}

/// Capability payload kind for a planned genesis grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenesisCapKind {
    Domain(u32),
    Power { rights: u8, sets_flusher: bool, sets_firmware: bool, role: &'static str },
    Machine,
    SelfCatalog,
    Observer { target_pd: u32, task_id: u32 },
    BarClock,
}

/// Diagnostic log format for a genesis capability grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenesisGrantLog {
    None,
    BootGraphCap(&'static str),
    AppRoute,
    AppCloseRoute,
    Power,
    Touchpad,
    Observer,
}

/// Pure `Display` formatter for a genesis grant's boot telemetry line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GenesisGrantLogLine(pub GenesisGrant);

impl core::fmt::Display for GenesisGrantLogLine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let spec = self.0;
        match (spec.log, spec.kind) {
            (GenesisGrantLog::BootGraphCap(slot_name), GenesisCapKind::Domain(target)) => write!(
                f,
                "[bootgraph.cap.grant from=kernel to={} slot={} target={} ok=1]",
                spec.holder, slot_name, target
            ),
            (GenesisGrantLog::AppRoute, GenesisCapKind::Domain(target)) => write!(
                f,
                "[boot.app.route] target={} slot={} service={} runtime_mint=0",
                spec.holder, spec.slot, target
            ),
            (GenesisGrantLog::AppCloseRoute, GenesisCapKind::Domain(target)) => write!(
                f,
                "[boot.app.close.route] holder={} target={} slot={} runtime_mint=0",
                spec.holder, target, spec.slot
            ),
            (GenesisGrantLog::Power, GenesisCapKind::Power { rights, role, .. }) => write!(
                f,
                "[boot.power.grant] holder={} role={} slot={} rights={:#x} runtime_mint=0",
                spec.holder, role, spec.slot, rights
            ),
            (GenesisGrantLog::Touchpad, GenesisCapKind::Domain(target)) => write!(
                f,
                "[boot.touchpad.route] from={} to={} slot={}",
                spec.holder, target, spec.slot
            ),
            (GenesisGrantLog::Observer, GenesisCapKind::Observer { target_pd, task_id }) => write!(
                f,
                "[boot.app.observer] holder={} target={} task={} slot={} query=1 ack=0 retire=0",
                spec.holder, target_pd, task_id, spec.slot
            ),
            _ => Ok(()),
        }
    }
}

/// Pure `Display` formatter for a core service's post-spawn diagnostic line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreSpawnLogLine<'a> {
    pub spec: CoreServiceSpec,
    pub id: u32,
    pub path: &'a str,
}

impl core::fmt::Display for CoreSpawnLogLine<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.spec.log_kind {
            SpawnLogKind::None => Ok(()),
            SpawnLogKind::Store => write!(f, "[kernel.sexstore.spawn] id={}", self.id),
            SpawnLogKind::WithPath => {
                write!(f, "[kernel.spawn.{}] id={} path={}", self.spec.name, self.id, self.path)
            }
            SpawnLogKind::WithDomainId => write!(
                f,
                "[kernel.spawn.{}] id={} domain_id={}",
                self.spec.name, self.id, self.spec.domain_id
            ),
        }
    }
}

/// Planned static genesis capability grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GenesisGrant {
    pub holder: u32,
    pub slot: u64,
    pub kind: GenesisCapKind,
    pub require_empty: bool,
    pub skip_if_absent: bool,
    pub missing_err: &'static str,
    pub collision_err: &'static str,
    pub log: GenesisGrantLog,
}

impl GenesisGrant {
    pub const fn domain(
        holder: u32,
        slot: u64,
        target: u32,
        require_empty: bool,
        missing_err: &'static str,
        collision_err: &'static str,
        log: GenesisGrantLog,
    ) -> Self {
        Self {
            holder,
            slot,
            kind: GenesisCapKind::Domain(target),
            require_empty,
            skip_if_absent: false,
            missing_err,
            collision_err,
            log,
        }
    }

    pub const fn has_log(&self) -> bool {
        !matches!(self.log, GenesisGrantLog::None)
    }
}

/// Read-only lifecycle observer grant for Linen watching a Spindle incarnation.
pub fn linen_observer_grant(
    linen_pd: u32,
    target_pd: u32,
    task_id: u32,
    lifecycle_slot: u64,
) -> GenesisGrant {
    GenesisGrant {
        holder: linen_pd,
        slot: lifecycle_slot,
        kind: GenesisCapKind::Observer { target_pd, task_id },
        require_empty: true,
        skip_if_absent: false,
        missing_err: "BOOT_LINEN_MISSING",
        collision_err: "BOOT_HISTORY_OBSERVER_COLLISION",
        log: GenesisGrantLog::Observer,
    }
}

/// Planned grants for a Spindle incarnation (Net domain + Power rights).
pub fn spindle_row_grants(target: u32, core: &BootServiceIds) -> [GenesisGrant; 2] {
    [
        GenesisGrant::domain(
            target,
            SLOT_NET,
            core.net(),
            true,
            "BOOT_SPINDLE_NETWORK_SUBJECT",
            "BOOT_SPINDLE_SLOT_COLLISION",
            GenesisGrantLog::None,
        ),
        GenesisGrant {
            holder: target,
            slot: POWER_SLOT,
            kind: GenesisCapKind::Power {
                rights: SPINDLE_POWER_RIGHTS,
                sets_flusher: false,
                sets_firmware: false,
                role: "",
            },
            require_empty: true,
            skip_if_absent: false,
            missing_err: "BOOT_SPINDLE_NETWORK_SUBJECT",
            collision_err: "BOOT_SPINDLE_SLOT_COLLISION",
            log: GenesisGrantLog::None,
        },
    ]
}

/// Build the 9 paging, native app, and Shell close genesis domain grants in exact order.
pub fn paging_and_app_genesis_grants(core: &BootServiceIds) -> [GenesisGrant; 9] {
    [
        GenesisGrant::domain(core.kaleido(), SLOT_SEXT, core.sext(), false, "BOOT_PAGING_CLIENT_MISSING", "", GenesisGrantLog::BootGraphCap("SLOT_SEXT")),
        GenesisGrant::domain(core.bell(), SLOT_SEXT, core.sext(), false, "BOOT_PAGING_CLIENT_MISSING", "", GenesisGrantLog::BootGraphCap("SLOT_SEXT")),
        GenesisGrant::domain(core.kaleido(), SLOT_BELL, core.bell(), false, "BOOT_PAGING_CLIENT_MISSING", "", GenesisGrantLog::BootGraphCap("SLOT_BELL")),
        GenesisGrant::domain(core.kaleido(), SLOT_DISPLAY, core.display(), false, "BOOT_APP_MISSING", "", GenesisGrantLog::AppRoute),
        GenesisGrant::domain(core.kaleido(), SLOT_SHELL, core.shell(), false, "BOOT_APP_MISSING", "", GenesisGrantLog::AppRoute),
        GenesisGrant::domain(core.kaleido(), SLOT_STORAGE, core.files(), false, "BOOT_APP_MISSING", "", GenesisGrantLog::AppRoute),
        GenesisGrant::domain(core.shell(), CLOSE_SLOTS[0], core.quil(), true, "BOOT_SHELL_MISSING", "BOOT_CLOSE_SLOT_OCCUPIED", GenesisGrantLog::AppCloseRoute),
        GenesisGrant::domain(core.shell(), CLOSE_SLOTS[1], core.spindle(), true, "BOOT_SHELL_MISSING", "BOOT_CLOSE_SLOT_OCCUPIED", GenesisGrantLog::AppCloseRoute),
        GenesisGrant::domain(core.shell(), CLOSE_SLOTS[2], core.kaleido(), true, "BOOT_SHELL_MISSING", "BOOT_CLOSE_SLOT_OCCUPIED", GenesisGrantLog::AppCloseRoute),
    ]
}

/// Shell program-store route grant.
pub fn shell_program_store_grant(core: &BootServiceIds) -> GenesisGrant {
    GenesisGrant::domain(
        core.shell(),
        SHELL_ROUTE_SLOT,
        core.files(),
        true,
        "BOOT_SHELL_MISSING",
        "BOOT_PROGRAM_ROUTE_SLOT",
        GenesisGrantLog::None,
    )
}

/// Planned base service routes and Shell close/route edges for a successor incarnation.
pub fn successor_grants(
    app: SuccessorAppKind,
    target: u32,
    close_slot: u64,
    route_slot: u64,
    core: &BootServiceIds,
) -> ([GenesisGrant; 7], usize) {
    let empty = GenesisGrant::domain(0, 0, 0, true, "", "", GenesisGrantLog::None);
    let mut out = [empty; 7];
    let base = [
        (SLOT_DISPLAY, core.display()),
        (SLOT_STORAGE, core.files()),
        (SLOT_SHELL, core.shell()),
        (SLOT_LINEN, core.linen()),
        (SLOT_BELL, core.bell()),
    ];
    let n = if app == SuccessorAppKind::Spindle { 5 } else { 3 };
    let mut i = 0;
    while i < n {
        out[i] = GenesisGrant::domain(
            target,
            base[i].0,
            base[i].1,
            true,
            "BOOT_SUCCESSOR_MISSING",
            "BOOT_SUCCESSOR_ROUTE_COLLISION",
            GenesisGrantLog::None,
        );
        i += 1;
    }
    out[n] = GenesisGrant::domain(
        core.shell(),
        close_slot,
        target,
        true,
        "BOOT_SHELL_MISSING",
        "BOOT_SUCCESSOR_SHELL_COLLISION",
        GenesisGrantLog::None,
    );
    out[n + 1] = GenesisGrant::domain(
        core.shell(),
        route_slot,
        target,
        true,
        "BOOT_SHELL_MISSING",
        "BOOT_SUCCESSOR_SHELL_COLLISION",
        GenesisGrantLog::None,
    );
    (out, n + 2)
}

/// Self-catalog lifecycle grant for a boot or successor app target.
pub fn self_catalog_grant(target: u32) -> GenesisGrant {
    GenesisGrant {
        holder: target,
        slot: SELF_CATALOG_SLOT,
        kind: GenesisCapKind::SelfCatalog,
        require_empty: true,
        skip_if_absent: false,
        missing_err: "BOOT_SELF_CATALOG_MISSING",
        collision_err: "BOOT_SELF_CATALOG_COLLISION",
        log: GenesisGrantLog::None,
    }
}

/// Build the 5 BOOT power-authority grants in deterministic order.
pub fn power_grant_plan(core: &BootServiceIds, acpi_id: u32) -> [GenesisGrant; 5] {
    let mk = |holder, rights, sets_flusher, sets_firmware, role| GenesisGrant {
        holder,
        slot: POWER_SLOT,
        kind: GenesisCapKind::Power { rights, sets_flusher, sets_firmware, role },
        require_empty: true,
        skip_if_absent: true,
        missing_err: "",
        collision_err: "BOOT_POWER_SLOT_COLLISION",
        log: GenesisGrantLog::Power,
    };
    [
        mk(core.shell(), POWER_REQUEST | POWER_SENSE, false, false, "shell"),
        mk(core.files(), POWER_FLUSH, true, false, "files"),
        mk(core.bar(), POWER_SENSE, false, false, "bar"),
        mk(core.display(), POWER_SENSE, false, false, "panel"),
        mk(acpi_id, POWER_FIRMWARE, false, true, "acpi"),
    ]
}

/// Status-bar independent CMOS UTC clock source grant.
pub fn bar_clock_grant(core: &BootServiceIds) -> GenesisGrant {
    GenesisGrant {
        holder: core.bar(),
        slot: CLOCK_SOURCE_SLOT,
        kind: GenesisCapKind::BarClock,
        require_empty: true,
        skip_if_absent: false,
        missing_err: "BOOT_BAR_CLOCK_HOLDER",
        collision_err: "BOOT_BAR_CLOCK_SLOT_COLLISION",
        log: GenesisGrantLog::None,
    }
}

/// Optional ACPI → Input touchpad route grant.
pub fn touchpad_route_grant(core: &BootServiceIds, acpi_id: u32) -> Option<GenesisGrant> {
    if core.input() == 0 || acpi_id == 0 {
        return None;
    }
    Some(GenesisGrant {
        holder: acpi_id,
        slot: TOUCHPAD_ROUTE_SLOT,
        kind: GenesisCapKind::Domain(core.input()),
        require_empty: true,
        skip_if_absent: true,
        missing_err: "",
        collision_err: "BOOT_TOUCHPAD_ROUTE_COLLISION",
        log: GenesisGrantLog::Touchpad,
    })
}

/// Planned grants for a Program incarnation (Net, VM Machine, and optional Bell).
pub fn program_row_grants(target: u32, core: &BootServiceIds) -> ([GenesisGrant; 3], usize) {
    let net = GenesisGrant::domain(
        target,
        SLOT_NET,
        core.net(),
        true,
        "BOOT_PROGRAM_NETWORK_SUBJECT",
        "BOOT_PROGRAM_NETWORK_COLLISION",
        GenesisGrantLog::None,
    );
    let vm = GenesisGrant {
        holder: target,
        slot: VM_SLOT,
        kind: GenesisCapKind::Machine,
        require_empty: true,
        skip_if_absent: false,
        missing_err: "BOOT_PROGRAM_NETWORK_SUBJECT",
        collision_err: "BOOT_PROGRAM_VM_COLLISION",
        log: GenesisGrantLog::None,
    };
    let bell = GenesisGrant::domain(
        target,
        SLOT_BELL,
        core.bell(),
        true,
        "BOOT_PROGRAM_NETWORK_SUBJECT",
        "BOOT_PROGRAM_BELL_COLLISION",
        GenesisGrantLog::None,
    );
    let count = if core.bell() != 0 { 3 } else { 2 };
    ([net, vm, bell], count)
}

/// Static Shell/Files network and keychain grants after program rows are wired.
pub fn post_program_static_grants(core: &BootServiceIds) -> [GenesisGrant; 3] {
    [
        GenesisGrant::domain(
            core.shell(),
            WEB_SHELL_SLOT,
            core.net(),
            true,
            "BOOT_SHELL_NETWORK",
            "BOOT_SHELL_NETWORK_COLLISION",
            GenesisGrantLog::None,
        ),
        GenesisGrant::domain(
            core.files(),
            SLOT_SHELL,
            core.shell(),
            true,
            "BOOT_RECORD_FILES",
            "BOOT_RECORD_FILES_SHELL_COLLISION",
            GenesisGrantLog::None,
        ),
        GenesisGrant::domain(
            core.files(),
            KEYCHAIN_NET_SLOT,
            core.net(),
            true,
            "BOOT_RECORD_FILES",
            "BOOT_FILES_KEYCHAIN_COLLISION",
            GenesisGrantLog::None,
        ),
    ]
}

/// Pure view of a browser source plan row for collision and coverage preflight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BrowserSourcePlanRow {
    pub target: u32,
    pub surface: u64,
    pub entropy_slot: u64,
    pub clock_slot: u64,
    pub trust_slot: u64,
}

impl BrowserSourcePlanRow {
    pub const fn new(
        target: u32,
        surface: u64,
        entropy_slot: u64,
        clock_slot: u64,
        trust_slot: u64,
    ) -> Self {
        Self { target, surface, entropy_slot, clock_slot, trust_slot }
    }

    pub const fn slots(self) -> [u64; 3] {
        [self.entropy_slot, self.clock_slot, self.trust_slot]
    }
}

/// Preflight all browser source plans before writing any capability:
/// verifies exact catalog coverage, unique target/surface, valid slot width,
/// intra-plan and cross-plan slot disjointness, and empty holder slots.
pub fn preflight_browser_source_plans(
    plans: &[BrowserSourcePlanRow],
    expected_browser_count: usize,
    decode_slot: impl Fn(u64) -> Option<u32>,
    mut is_slot_occupied: impl FnMut(u32) -> bool,
) -> Result<(), &'static str> {
    if plans.len() != expected_browser_count {
        return Err("BOOT_SOURCE_PLAN_COVERAGE");
    }
    for (index, plan) in plans.iter().copied().enumerate() {
        if plans[..index]
            .iter()
            .any(|p| p.target == plan.target || p.surface == plan.surface)
        {
            return Err("BOOT_SOURCE_PLAN_DUPLICATE");
        }
        let slots = plan.slots();
        for (at, slot) in slots.into_iter().enumerate() {
            let decoded = decode_slot(slot).ok_or("BOOT_SOURCE_SLOT_WIDTH")?;
            if slots[..at].contains(&slot) {
                return Err("BOOT_SOURCE_SLOT_DUPLICATE");
            }
            if plans[..index].iter().any(|p| p.slots().contains(&slot)) {
                return Err("BOOT_SOURCE_PLAN_SLOT_COLLISION");
            }
            if is_slot_occupied(decoded) {
                return Err("BOOT_SOURCE_SLOT_OCCUPIED");
            }
        }
    }
    Ok(())
}

/// Validate the held app-lifecycle status vector for a browser source consumer.
pub fn validate_browser_source_status(
    status: [u64; 5],
    target: u32,
    consumer_task: u32,
    surface: u64,
) -> Result<(), &'static str> {
    if status == [0, target as u64, consumer_task as u64, surface, 3] {
        Ok(())
    } else {
        Err("BOOT_SOURCE_HELD_CATALOG")
    }
}

/// Decoded browser-source INFO metadata checked against expected genesis identity/profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BrowserSourceInfoCheck {
    pub expected_consumer: (u32, u32),
    pub entropy_consumer: (u32, u32),
    pub entropy_available: bool,
    pub expected_available: bool,
    pub clock_consumer: (u32, u32),
    pub clock_source: u32,
    pub expected_clock_source: u32,
    pub trust_consumer: (u32, u32),
    pub trust_profile: u32,
    pub expected_trust_profile: u32,
    pub trust_root_bytes: usize,
    pub expected_trust_root_bytes: usize,
    pub trust_version: u32,
    pub expected_trust_version: u32,
}

/// Verify decoded entropy, clock, and trust INFO metadata against expected genesis state.
pub fn validate_browser_source_info(check: BrowserSourceInfoCheck) -> Result<(), &'static str> {
    if check.entropy_consumer != check.expected_consumer
        || check.entropy_available != check.expected_available
    {
        return Err("BOOT_SOURCE_ENTROPY_METADATA");
    }
    if check.clock_consumer != check.expected_consumer
        || check.clock_source != check.expected_clock_source
    {
        return Err("BOOT_SOURCE_CLOCK_METADATA");
    }
    if check.trust_consumer != check.expected_consumer
        || check.trust_profile != check.expected_trust_profile
        || check.trust_root_bytes != check.expected_trust_root_bytes
        || check.trust_version != check.expected_trust_version
    {
        return Err("BOOT_SOURCE_TRUST_METADATA");
    }
    Ok(())
}

/// Compact positional wrapper around [`validate_browser_source_info`].
#[allow(clippy::too_many_arguments)]
pub fn check_browser_source_info(
    expected_consumer: (u32, u32),
    entropy: ((u32, u32), bool, bool),
    clock: ((u32, u32), u32, u32),
    trust: ((u32, u32), (u32, usize, u32), (u32, usize, u32)),
) -> Result<(), &'static str> {
    validate_browser_source_info(BrowserSourceInfoCheck {
        expected_consumer,
        entropy_consumer: entropy.0,
        entropy_available: entropy.1,
        expected_available: entropy.2,
        clock_consumer: clock.0,
        clock_source: clock.1,
        expected_clock_source: clock.2,
        trust_consumer: trust.0,
        trust_profile: trust.1 .0,
        expected_trust_profile: trust.2 .0,
        trust_root_bytes: trust.1 .1,
        expected_trust_root_bytes: trust.2 .1,
        trust_version: trust.1 .2,
        expected_trust_version: trust.2 .2,
    })
}

/// Pure `Display` formatter for boot browser-source & history-recovery telemetry lines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootTelemetryLine {
    EntropySource {
        holder: u32,
        task: u32,
        slot: u64,
        consumer: u32,
        consumer_task: u32,
        attempts: usize,
    },
    ClockSource {
        holder: u32,
        task: u32,
        slot: u64,
        consumer: u32,
        consumer_task: u32,
    },
    SilkbarClockSource {
        pd: u32,
        task: u32,
        slot: u64,
    },
    TrustPolicy {
        holder: u32,
        task: u32,
        slot: u64,
        consumer: u32,
        consumer_task: u32,
        profile: u32,
        root_bytes: usize,
    },
    NetworkTls {
        holder: u32,
        task: u32,
        consumer: u32,
        consumer_task: u32,
    },
    BrowserSourcesReadback {
        holder: u32,
        target: u32,
        entropy: u64,
        clock: u64,
        trust: u64,
        profile: u32,
        root_bytes: usize,
        version: u32,
    },
    HistoryLayout {
        grant_bytes: usize,
        cap_data_bytes: usize,
        cap_bytes: usize,
        participants: usize,
    },
    HistoryRecovery {
        holder: u32,
        slot: usize,
        logical: u32,
        participants: usize,
        version: u64,
        base: u64,
        sectors: u64,
    },
    HistoryParticipant {
        index: usize,
        target: u32,
        task: u32,
        holder: u32,
    },
}

impl BootTelemetryLine {
    pub const fn entropy(
        holder: u32,
        task: u32,
        slot: u64,
        consumer: u32,
        consumer_task: u32,
        attempts: usize,
    ) -> Self {
        Self::EntropySource { holder, task, slot, consumer, consumer_task, attempts }
    }

    pub const fn clock(
        holder: u32,
        task: u32,
        slot: u64,
        consumer: u32,
        consumer_task: u32,
    ) -> Self {
        Self::ClockSource { holder, task, slot, consumer, consumer_task }
    }

    pub const fn silkbar_clock(pd: u32, task: u32, slot: u64) -> Self {
        Self::SilkbarClockSource { pd, task, slot }
    }

    pub const fn trust_policy(
        holder: u32,
        task: u32,
        slot: u64,
        consumer: u32,
        consumer_task: u32,
        profile: u32,
        root_bytes: usize,
    ) -> Self {
        Self::TrustPolicy { holder, task, slot, consumer, consumer_task, profile, root_bytes }
    }

    pub const fn network_tls(
        holder: u32,
        task: u32,
        consumer: u32,
        consumer_task: u32,
    ) -> Self {
        Self::NetworkTls { holder, task, consumer, consumer_task }
    }

    #[allow(clippy::too_many_arguments)]
    pub const fn readback(
        holder: u32,
        target: u32,
        entropy: u64,
        clock: u64,
        trust: u64,
        profile: u32,
        root_bytes: usize,
        version: u32,
    ) -> Self {
        Self::BrowserSourcesReadback {
            holder,
            target,
            entropy,
            clock,
            trust,
            profile,
            root_bytes,
            version,
        }
    }

    pub const fn history_layout(
        grant_bytes: usize,
        cap_data_bytes: usize,
        cap_bytes: usize,
        participants: usize,
    ) -> Self {
        Self::HistoryLayout { grant_bytes, cap_data_bytes, cap_bytes, participants }
    }

    pub const fn history_recovery(
        holder: u32,
        slot: usize,
        logical: u32,
        participants: usize,
        version: u64,
        base: u64,
        sectors: u64,
    ) -> Self {
        Self::HistoryRecovery { holder, slot, logical, participants, version, base, sectors }
    }

    pub const fn history_participant(index: usize, target: u32, task: u32, holder: u32) -> Self {
        Self::HistoryParticipant { index, target, task, holder }
    }
}

impl core::fmt::Display for BootTelemetryLine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::EntropySource { holder, task, slot, consumer, consumer_task, attempts } => write!(
                f,
                "[boot.entropy.source] holder={holder} task={task} slot={slot} consumer={consumer} consumer_task={consumer_task} source=rdseed attempts={attempts} runtime_mint=0"
            ),
            Self::ClockSource { holder, task, slot, consumer, consumer_task } => write!(
                f,
                "[boot.clock.source] holder={holder} task={task} slot={slot} consumer={consumer} consumer_task={consumer_task} source=q35_cmos_utc attempts=4 precision=1 runtime_mint=0"
            ),
            Self::SilkbarClockSource { pd, task, slot } => write!(
                f,
                "[boot.silkbar.clock.source] holder={pd} task={task} slot={slot} consumer={pd} consumer_task={task} source=q35_cmos_utc attempts=4 precision=1 runtime_mint=0"
            ),
            Self::TrustPolicy { holder, task, slot, consumer, consumer_task, profile, root_bytes } => {
                write!(
                    f,
                    "[boot.trust.policy] holder={holder} task={task} slot={slot} consumer={consumer} consumer_task={consumer_task} profile={profile} root_bytes={root_bytes} runtime_mint=0"
                )
            }
            Self::NetworkTls { holder, task, consumer, consumer_task } => write!(
                f,
                "[boot.network.tls] holder={holder} task={task} consumer={consumer} consumer_task={consumer_task} profile=1 peer_port=46080 origin=immutable_boot_profile runtime_mint=0"
            ),
            Self::BrowserSourcesReadback {
                holder,
                target,
                entropy,
                clock,
                trust,
                profile,
                root_bytes,
                version,
            } => write!(
                f,
                "[boot.browser.sources.readback] holder={holder} target={target} entropy={entropy} clock={clock} trust={trust} late_before_seal=1 typed_info=1 runtime_context=0 trust_profile={profile} trust_root_bytes={root_bytes} trust_version={version}"
            ),
            Self::HistoryLayout { grant_bytes, cap_data_bytes, cap_bytes, participants } => write!(
                f,
                "[boot.history.layout] grant_bytes={grant_bytes} capability_data_bytes={cap_data_bytes} capability_bytes={cap_bytes} participants={participants} bounded=1"
            ),
            Self::HistoryRecovery { holder, slot, logical, participants, version, base, sectors } => {
                write!(
                    f,
                    "[boot.history.recovery] holder={holder} slot={slot} logical={logical} participants={participants} version={version} base={base} sectors={sectors} held_query_verified=1 runtime_mint=0"
                )
            }
            Self::HistoryParticipant { index, target, task, holder } => write!(
                f,
                "[boot.history.participant] index={index} target={target} task={task} holder={holder} immutable=1 runtime_mint=0"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_decode_slot(raw: u64) -> Option<u32> {
        if raw > 0 && raw <= 1024 {
            Some(raw as u32)
        } else {
            None
        }
    }

    fn full_core_ids() -> BootServiceIds {
        let mut ids = BootServiceIds::new();
        for d in 1u8..=15 {
            ids.record(d, d as u32);
        }
        ids
    }

    #[test]
    fn protocol_constants_verify_matches_canonical_values() {
        assert!(verify_protocol_constants(
            [50, 51, 52, 53, 54, 55, 54],
            [4, 14, 4, 1, 4, 4],
            [1, 2, 5, 6, 12, 13, 18, 61, 62, 256, 261, 262, 1020, 48, 41, 42, 43],
            [1, 2, 4, 8, 16, 32],
        ));
        assert!(!verify_protocol_constants(
            [99, 51, 52, 53, 54, 55, 54],
            [4, 14, 4, 1, 4, 4],
            [1, 2, 5, 6, 12, 13, 18, 61, 62, 256, 261, 262, 1020, 48, 41, 42, 43],
            [1, 2, 4, 8, 16, 32],
        ));
    }

    #[test]
    fn core_services_table_has_deterministic_domain_ids_and_names() {
        assert_eq!(CORE_SERVICES.len(), 15);
        for (idx, spec) in CORE_SERVICES.iter().enumerate() {
            assert_eq!(spec.domain_id as usize, idx + 1);
            assert_eq!(BOOT_NAMES[idx + 1], spec.name);
        }
        assert_eq!(CORE_SERVICES[7].log_kind, SpawnLogKind::Store);
        assert_eq!(CORE_SERVICES[8].log_kind, SpawnLogKind::WithPath);
        assert_eq!(CORE_SERVICES[13].log_kind, SpawnLogKind::WithDomainId);
        assert_eq!(CORE_SERVICES[14].log_kind, SpawnLogKind::WithDomainId);
    }

    #[test]
    fn boot_service_ids_record_and_route_array_match() {
        let mut ids = full_core_ids();
        ids.record(0, 99);
        ids.record(16, 99);
        assert_eq!(ids.ids[0], 0);
        assert_eq!(ids.display(), 1);
        assert_eq!(ids.drive(), 2);
        assert_eq!(ids.shell(), 3);
        assert_eq!(ids.input(), 4);
        assert_eq!(ids.usb(), 5);
        assert_eq!(ids.bar(), 6);
        assert_eq!(ids.linen(), 7);
        assert_eq!(ids.store(), 8);
        assert_eq!(ids.quil(), 9);
        assert_eq!(ids.bell(), 10);
        assert_eq!(ids.files(), 11);
        assert_eq!(ids.spindle(), 12);
        assert_eq!(ids.net(), 13);
        assert_eq!(ids.sext(), 14);
        assert_eq!(ids.kaleido(), 15);
        assert_eq!(ids.as_route_ids()[13], 13);
    }

    #[test]
    fn boot_domain_name_maps_core_drivers_and_unknown() {
        assert_eq!(boot_domain_name(0), "unknown");
        assert_eq!(boot_domain_name(1), "sexdisplay");
        assert_eq!(boot_domain_name(15), "kaleidoscope");
        assert_eq!(boot_domain_name(50), "sexacpi");
        assert_eq!(boot_domain_name(55), "sexuvc");
        assert_eq!(boot_domain_name(49), "unknown");
        assert_eq!(boot_domain_name(56), "unknown");
    }

    #[test]
    fn quiet_desktop_dormancy_gates_only_legacy_text_apps() {
        let ids = full_core_ids();
        assert!(ids.is_quiet_desktop_dormant(ids.kaleido(), true));
        assert!(ids.is_quiet_desktop_dormant(ids.linen(), true));
        assert!(ids.is_quiet_desktop_dormant(ids.quil(), true));
        assert!(!ids.is_quiet_desktop_dormant(ids.shell(), true));
        assert!(!ids.is_quiet_desktop_dormant(ids.kaleido(), false));
    }

    #[test]
    fn optional_services_table_matches_paths_and_records_slots() {
        assert_eq!(OPTIONAL_SERVICES.len(), 6);
        assert!(OPTIONAL_SERVICES[0].matches_path("/boot/sexacpi.elf"));
        assert!(!OPTIONAL_SERVICES[1].matches_path("/boot/denim.elf"));
        assert!(OPTIONAL_SERVICES[1].matches_path("/boot/servers/denim"));
        assert!(OPTIONAL_SERVICES[5].matches_path("/boot/sexgpu-nv"));

        let mut opt = OptionalServiceIds::new();
        for spec in OPTIONAL_SERVICES {
            opt.record(spec.slot, spec.pd_id);
        }
        assert_eq!(opt.acpi, 50);
        assert_eq!(opt.denim, 51);
        assert_eq!(opt.cufflinks, 52);
        assert_eq!(opt.gpu, 53);
        assert_eq!(opt.saddle, 54);
        assert_eq!(opt.uvc, 55);
    }

    #[test]
    fn framebuffer_handoff_validates_geometry_and_computes_page_extent() {
        let plan = plan_framebuffer_handoff(0xffff_8000_0000_0100, 1280, 720, 5120, 32)
            .expect("valid framebuffer");
        assert_eq!(plan.packed_pitch, 5120);
        assert_eq!(plan.fb_size, 5120 * 720);
        assert_eq!(plan.remap_start, 0xffff_8000_0000_0000);
        assert_eq!(plan.remap_end, 0xffff_8000_0038_5000);
        assert_eq!(plan.inbox_msg, [0x11, 1, 0xffff_8000_0000_0100, 1280 | (720 << 32), 1280, 0]);
    }

    #[test]
    fn framebuffer_handoff_rejects_bad_pitch_bpp_and_overflow() {
        assert_eq!(
            plan_framebuffer_handoff(0x1000, 1280, 720, 1000, 32),
            Err("BOOT_DISPLAY_FRAME_PITCH")
        );
        assert_eq!(
            plan_framebuffer_handoff(0x1000, 1280, 720, 5122, 32),
            Err("BOOT_DISPLAY_FRAME_PITCH")
        );
        assert_eq!(
            plan_framebuffer_handoff(0x1000, 1280, 720, 5120, 24),
            Err("BOOT_DISPLAY_FRAME_FORMAT")
        );
        assert_eq!(
            plan_framebuffer_handoff(u64::MAX - 16, 1280, 720, 5120, 32),
            Err("BOOT_DISPLAY_FRAMEBUFFER_EXTENT")
        );
    }

    #[test]
    fn largest_32bpp_mode_picks_max_area_and_ignores_non_32bpp() {
        let modes = [(1024, 768, 32), (3840, 2160, 24), (2560, 1440, 32), (1920, 1080, 32)];
        assert_eq!(select_largest_32bpp_mode(modes, (800, 600)), (2560, 1440));
        assert_eq!(select_largest_32bpp_mode([(1920, 1080, 16)], (800, 600)), (800, 600));
    }

    #[test]
    fn recorder_profile_validation_enforces_anchor_and_unique_private_key() {
        let anchor = RecorderCandidate { is_program: true, ordinal: 0, target: 41, key: 5 };
        let row = RecorderCandidate { is_program: true, ordinal: 1, target: 42, key: 5 };
        let other = RecorderCandidate { is_program: true, ordinal: 2, target: 43, key: 6 };
        assert_eq!(validate_recorder_profile(row, Some(anchor), &[anchor, row, other]), Ok(()));

        let bad_key = RecorderCandidate { key: 6, ..row };
        assert_eq!(
            validate_recorder_profile(bad_key, Some(anchor), &[anchor, bad_key]),
            Err("BOOT_RECORD_PRIVATE_ROW")
        );
        let bad_anchor = RecorderCandidate { target: 40, ..anchor };
        assert_eq!(
            validate_recorder_profile(row, Some(bad_anchor), &[bad_anchor, row]),
            Err("BOOT_RECORD_ANCHOR_IDENTITY")
        );
        let shared = RecorderCandidate { is_program: true, ordinal: 3, target: 44, key: 5 };
        assert_eq!(
            validate_recorder_profile(row, Some(anchor), &[anchor, row, shared]),
            Err("BOOT_RECORD_SHARED_KEY")
        );
    }

    #[test]
    fn select_unique_by_requires_exact_single_match() {
        let mods = ["/boot/a", "/boot/programs/record"];
        assert_eq!(
            select_unique_by(
                &mods,
                |p| p.ends_with("/programs/record"),
                "BOOT_RECORD_IMAGE_REQUIRED",
                "BOOT_RECORD_IMAGE_AMBIGUOUS",
            ),
            Ok(&"/boot/programs/record")
        );
        assert_eq!(
            select_unique_by(
                &mods,
                |p| p.ends_with("/programs/missing"),
                "BOOT_RECORD_IMAGE_REQUIRED",
                "BOOT_RECORD_IMAGE_AMBIGUOUS",
            ),
            Err("BOOT_RECORD_IMAGE_REQUIRED")
        );
        let dup = ["/boot/programs/record", "/alt/programs/record"];
        assert_eq!(
            select_unique_by(
                &dup,
                |p| p.ends_with("/programs/record"),
                "BOOT_RECORD_IMAGE_REQUIRED",
                "BOOT_RECORD_IMAGE_AMBIGUOUS",
            ),
            Err("BOOT_RECORD_IMAGE_AMBIGUOUS")
        );
    }

    #[test]
    fn successor_spawn_and_grants_cover_all_app_kinds() {
        let plan = plan_successor_spawn(SuccessorAppKind::Browser, 20, 15).unwrap();
        assert_eq!(plan.module_needle, "kaleidoscope");
        assert_eq!(plan.layout, 20);
        assert_eq!(plan.pkey, 15);
        assert_eq!(
            plan_successor_spawn(SuccessorAppKind::Program, 300, 5),
            Err("BOOT_SUCCESSOR_LAYOUT")
        );

        let core = full_core_ids();
        let (spindle_grants, spindle_n) =
            successor_grants(SuccessorAppKind::Spindle, 22, 100, 101, &core);
        assert_eq!(spindle_n, 7);
        assert_eq!(spindle_grants[3].slot, SLOT_LINEN);
        assert_eq!(spindle_grants[4].slot, SLOT_BELL);
        assert_eq!(spindle_grants[5].holder, core.shell());
        assert_eq!(spindle_grants[6].slot, 101);

        let (_, quil_n) = successor_grants(SuccessorAppKind::Quil, 21, 90, 91, &core);
        assert_eq!(quil_n, 5);
    }

    #[test]
    fn browser_source_preflight_rejects_duplicates_collisions_and_occupied_slots() {
        let p1 = BrowserSourcePlanRow {
            target: 15,
            surface: 1,
            entropy_slot: 100,
            clock_slot: 101,
            trust_slot: 102,
        };
        let p2 = BrowserSourcePlanRow {
            target: 20,
            surface: 2,
            entropy_slot: 103,
            clock_slot: 104,
            trust_slot: 105,
        };
        assert_eq!(preflight_browser_source_plans(&[p1, p2], 2, test_decode_slot, |_| false), Ok(()));
        assert_eq!(
            preflight_browser_source_plans(&[p1], 2, test_decode_slot, |_| false),
            Err("BOOT_SOURCE_PLAN_COVERAGE")
        );
        let dup_surface = BrowserSourcePlanRow { surface: 1, ..p2 };
        assert_eq!(
            preflight_browser_source_plans(&[p1, dup_surface], 2, test_decode_slot, |_| false),
            Err("BOOT_SOURCE_PLAN_DUPLICATE")
        );
        let intra_dup = BrowserSourcePlanRow { clock_slot: 100, ..p1 };
        assert_eq!(
            preflight_browser_source_plans(&[intra_dup], 1, test_decode_slot, |_| false),
            Err("BOOT_SOURCE_SLOT_DUPLICATE")
        );
        let cross_dup = BrowserSourcePlanRow { trust_slot: 101, ..p2 };
        assert_eq!(
            preflight_browser_source_plans(&[p1, cross_dup], 2, test_decode_slot, |_| false),
            Err("BOOT_SOURCE_PLAN_SLOT_COLLISION")
        );
        assert_eq!(
            preflight_browser_source_plans(&[p1], 1, test_decode_slot, |slot| slot == 102),
            Err("BOOT_SOURCE_SLOT_OCCUPIED")
        );
        let bad_width = BrowserSourcePlanRow { entropy_slot: 0, ..p1 };
        assert_eq!(
            preflight_browser_source_plans(&[bad_width], 1, test_decode_slot, |_| false),
            Err("BOOT_SOURCE_SLOT_WIDTH")
        );
        assert_eq!(validate_browser_source_status([0, 15, 42, 7, 3], 15, 42, 7), Ok(()));
        assert_eq!(
            validate_browser_source_status([0, 15, 42, 7, 2], 15, 42, 7),
            Err("BOOT_SOURCE_HELD_CATALOG")
        );
        assert_eq!(validate_browser_route_preconditions(1, 1, true), Ok(()));
        assert_eq!(validate_browser_route_preconditions(2, 1, true), Err("BOOT_BROWSER_ROUTE_PHASE"));
        assert_eq!(validate_browser_route_preconditions(1, 1, false), Err("BOOT_BROWSER_ROUTE_SUBJECT"));
    }

    #[test]
    fn genesis_grant_plans_preserve_slots_order_and_log_tags() {
        let core = full_core_ids();
        let store = shell_program_store_grant(&core);
        assert_eq!((store.holder, store.slot, store.kind), (3, SHELL_ROUTE_SLOT, GenesisCapKind::Domain(11)));
        assert!(store.require_empty);

        let grants = paging_and_app_genesis_grants(&core);
        assert_eq!(grants[0].log, GenesisGrantLog::BootGraphCap("SLOT_SEXT"));
        assert_eq!(grants[2].log, GenesisGrantLog::BootGraphCap("SLOT_BELL"));
        assert_eq!(grants[3].log, GenesisGrantLog::AppRoute);
        assert_eq!(grants[6].log, GenesisGrantLog::AppCloseRoute);
        assert_eq!((grants[6].slot, grants[7].slot, grants[8].slot), (41, 42, 43));

        let (prog_grants, prog_n) = program_row_grants(41, &core);
        assert_eq!(prog_n, 3);
        assert_eq!(prog_grants[1].kind, GenesisCapKind::Machine);

        let mut no_bell = core;
        no_bell.record(10, 0);
        let (_, prog_n2) = program_row_grants(41, &no_bell);
        assert_eq!(prog_n2, 2);

        let post = post_program_static_grants(&core);
        assert_eq!(post[0].slot, WEB_SHELL_SLOT);
        assert_eq!(post[1].slot, SLOT_SHELL);
        assert_eq!(post[2].slot, KEYCHAIN_NET_SLOT);

        assert!(touchpad_route_grant(&core, 50).is_some());
        assert!(touchpad_route_grant(&core, 0).is_none());
        assert_eq!(self_catalog_grant(15).slot, SELF_CATALOG_SLOT);
    }

    #[test]
    fn restart_capture_and_power_grant_plans_preserve_order_and_rights() {
        let core = full_core_ids();
        let opt = OptionalServiceIds { acpi: 50, denim: 51, cufflinks: 52, uvc: 55, saddle: 54, gpu: 53 };
        let captures = restart_capture_plan(&core, &opt);
        assert_eq!(captures[0], (13, 13));
        assert_eq!(captures[6], (51, 51));
        assert_eq!(captures[12], (53, 53));

        let grants = power_grant_plan(&core, opt.acpi);
        assert_eq!(
            grants[0].kind,
            GenesisCapKind::Power {
                rights: POWER_REQUEST | POWER_SENSE,
                sets_flusher: false,
                sets_firmware: false,
                role: "shell",
            }
        );
        assert!(matches!(grants[1].kind, GenesisCapKind::Power { sets_flusher: true, .. }));
        assert!(matches!(grants[4].kind, GenesisCapKind::Power { sets_firmware: true, .. }));
        assert_eq!(SPINDLE_POWER_RIGHTS, POWER_SENSE | POWER_PROFILE | POWER_RESTART_ONLY);
    }

    #[test]
    fn genesis_identities_tls_capability_and_heap_budget_validation() {
        let mut core = full_core_ids();
        assert_eq!(validate_genesis_identities(&core, 1, 3, 4), Ok(()));
        assert_eq!(
            validate_genesis_identities(&core, 99, 3, 4),
            Err("DISPLAY_READY_GENESIS_ID_MISMATCH")
        );
        assert_eq!(validate_paging_domains(&core), Ok(()));
        core.record(14, 0);
        assert_eq!(validate_paging_domains(&core), Err("BOOT_PAGING_DOMAINS_MISSING"));

        assert_eq!(validate_heap_budget(1024, 400, 624), Ok(()));
        assert_eq!(validate_heap_budget(0, 0, 0), Err("BOOT_HEAP_BUDGET"));
        assert_eq!(validate_heap_budget(1024, 400, 600), Err("BOOT_HEAP_BUDGET"));

        assert_eq!(validate_tls_boot_profile(b"sex.local", b"sex.local", true), Ok(()));
        assert_eq!(
            validate_tls_boot_profile(b"a", b"b", true),
            Err("BOOT_TLS_EXPECTED_NAME")
        );
        assert_eq!(
            validate_tls_boot_profile(b"a", b"a", false),
            Err("BOOT_TLS_ENDPOINT_PROFILE")
        );
        assert_eq!(validate_capability_budget(128), Ok(()));
        assert_eq!(validate_capability_budget(129), Err("BOOT_HISTORY_CAPABILITY_BUDGET"));

        assert_eq!(validate_catalog_spawn_order(&core, 9, 12, 15), Ok(()));
        assert_eq!(validate_catalog_spawn_order(&core, 9, 12, 99), Err("BOOT_CATALOG_SPAWN_ORDER"));
        assert_eq!(validate_uiir_domains(&core, 3, 1), Ok(()));
        assert_eq!(validate_uiir_domains(&core, 3, 2), Err("BOOT_UIIR_DOMAINS"));
        assert_eq!(validate_source_genesis(1, 1, 13), Ok(()));
        assert_eq!(validate_source_genesis(2, 1, 13), Err("BOOT_SOURCE_GENESIS_PHASE"));
        assert_eq!(validate_source_genesis(1, 1, 12), Err("BOOT_SOURCE_HOLDER"));
        let bar = bar_clock_grant(&core);
        assert_eq!((bar.holder, bar.slot, bar.kind), (6, CLOCK_SOURCE_SLOT, GenesisCapKind::BarClock));
    }

    #[test]
    fn browser_source_info_and_telemetry_formatting_match_exact_wire_format() {
        let ok = BrowserSourceInfoCheck {
            expected_consumer: (15, 22),
            entropy_consumer: (15, 22),
            entropy_available: true,
            expected_available: true,
            clock_consumer: (15, 22),
            clock_source: 1,
            expected_clock_source: 1,
            trust_consumer: (15, 22),
            trust_profile: 2,
            expected_trust_profile: 2,
            trust_root_bytes: 512,
            expected_trust_root_bytes: 512,
            trust_version: 3,
            expected_trust_version: 3,
        };
        assert_eq!(validate_browser_source_info(ok), Ok(()));
        assert_eq!(
            validate_browser_source_info(BrowserSourceInfoCheck { entropy_available: false, ..ok }),
            Err("BOOT_SOURCE_ENTROPY_METADATA")
        );
        assert_eq!(
            validate_browser_source_info(BrowserSourceInfoCheck { clock_source: 9, ..ok }),
            Err("BOOT_SOURCE_CLOCK_METADATA")
        );
        assert_eq!(
            validate_browser_source_info(BrowserSourceInfoCheck { trust_version: 9, ..ok }),
            Err("BOOT_SOURCE_TRUST_METADATA")
        );

        let core = full_core_ids();
        let grants = paging_and_app_genesis_grants(&core);
        assert_eq!(
            std::format!("{}", GenesisGrantLogLine(grants[0])),
            "[bootgraph.cap.grant from=kernel to=15 slot=SLOT_SEXT target=14 ok=1]"
        );
        assert_eq!(
            std::format!("{}", GenesisGrantLogLine(grants[6])),
            "[boot.app.close.route] holder=3 target=9 slot=41 runtime_mint=0"
        );
        let obs = linen_observer_grant(7, 12, 33, 50);
        assert_eq!(
            std::format!("{}", GenesisGrantLogLine(obs)),
            "[boot.app.observer] holder=7 target=12 task=33 slot=50 query=1 ack=0 retire=0"
        );
        assert_eq!(
            std::format!(
                "{}",
                CoreSpawnLogLine { spec: CORE_SERVICES[7], id: 8, path: "/sexstore" }
            ),
            "[kernel.sexstore.spawn] id=8"
        );
        assert_eq!(
            std::format!(
                "{}",
                BootTelemetryLine::HistoryParticipant { index: 0, target: 12, task: 33, holder: 11 }
            ),
            "[boot.history.participant] index=0 target=12 task=33 holder=11 immutable=1 runtime_mint=0"
        );
        let spindle = spindle_row_grants(12, &core);
        assert_eq!(spindle[0].slot, SLOT_NET);
        assert_eq!(spindle[1].slot, POWER_SLOT);
    }
}
