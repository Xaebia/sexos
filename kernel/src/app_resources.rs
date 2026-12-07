// SPDX-License-Identifier: GPL-3.0-only
//! Boot-private app payload ownership. Kernel identities remain permanent.
//! Sext owns the retired bytes of BOOT apps. Program rows are the exception: a run's
//! image and heap live in the row's arena, on frames `program_frames` lends per run.
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use crate::app_quotas::{
    self, ActivationAction, AppRow, GrowCodes, Lent, PageOps, StackFault, STACK_COMMIT,
};
use crate::app_resource_state::*;
use crate::capability::{CapabilityData, ProtectionDomain};
use crate::scheduler::task_ownership::Phase;
use spin::Mutex;
use x86_64::VirtAddr;

struct PageAdapter;
impl PageOps<PrivatePage> for PageAdapter {
    fn from_parts(va: u64, leaf: u64, expected: u64) -> PrivatePage { PrivatePage { va, leaf, expected } }
    fn va(p: &PrivatePage) -> u64 { p.va }
    fn leaf(p: &PrivatePage) -> u64 { p.leaf }
    fn expected(p: &PrivatePage) -> u64 { p.expected }
    fn set_expected(p: &mut PrivatePage, value: u64) { p.expected = value; }
}
struct App(AppRow<PrivatePage, Incarnation, PageAdapter>);
impl App { const fn new() -> Self { Self(AppRow::new_with(PrivatePage::EMPTY, Incarnation::EMPTY)) } }
impl Deref for App {
    type Target = AppRow<PrivatePage, Incarnation, PageAdapter>;
    fn deref(&self) -> &Self::Target { &self.0 }
}
impl DerefMut for App { fn deref_mut(&mut self) -> &mut Self::Target { &mut self.0 } }

const RUN_TASK_END: u32 = 0x8000_0000; // Above this are BOOT trampolines and program records.
static NEXT_RUN_TASK: AtomicU32 = AtomicU32::new(0x4000_0000);
/// Pages lent to runs right now, over all rows (`lend`, `end_loans`).
static LENT: AtomicU32 = AtomicU32::new(0);
// Reserve an id once; exhaustion remains permanent and never wraps to a boot id.
fn next_run_task() -> Result<u32, u64> {
    NEXT_RUN_TASK.fetch_update(Ordering::Relaxed,Ordering::Relaxed,|id|id.checked_add(1).filter(|next|id>=0x4000_0000&&*next<=RUN_TASK_END)).map_err(|_|DENIED)
}
static APPS: Mutex<[App; MAX_APPS]> = Mutex::new([const { App::new() }; MAX_APPS]);
/// Syscalls run with interrupts off, so a holder on another core finishes soon.
/// The timer path keeps its plain try_lock: it can wait for the next tick.
macro_rules! apps_lock {
    () => {{
        let mut held = None;
        // Its holder may be waiting for this core to answer a shootdown.
        for _ in 0..(1u32 << 24) {
            held = APPS.try_lock();
            if held.is_some() { break; }
            crate::smp::tlb::service();
            core::hint::spin_loop();
        }
        held
    }};
}
static TARGETS: [AtomicU32; MAX_APPS] = [const { AtomicU32::new(0) }; MAX_APPS];
static DORMANT: [AtomicBool; MAX_APPS] = [const { AtomicBool::new(false) }; MAX_APPS];
static TERMINAL: [AtomicBool; MAX_APPS] = [const { AtomicBool::new(false) }; MAX_APPS];
/// The live run of an app row and the pages its manifest holds, for the system monitor.
pub fn held_pages(target: u32) -> Option<(u32, u64)> {
    let i = TARGETS.iter().position(|t| t.load(Ordering::Acquire) == target)?;
    let apps = apps_lock!()?;
    Some((apps[i].task, apps[i].held_page_count()))
}
fn boot() {
    assert_eq!(crate::ipc::BOOT_PHASE.load(Ordering::Acquire), crate::ipc::BootPhase::RegistryBuild as u8, "APP_GENESIS_AFTER_SEAL");
}
pub fn plan_boot_apps(targets: &[u32]) {
    boot();
    let mut apps = APPS.lock();
    let existing: [u32; MAX_APPS] = core::array::from_fn(|i| apps[i].target);
    app_quotas::validate_boot_plan(targets, &existing);
    for (index, &target) in targets.iter().enumerate() {
        apps[index].target = target;
        apps[index].identity = Incarnation::original(target);
        TARGETS[index].store(target, Ordering::Release);
    }
}
/// Called only after loader final permissions/relocations and stack creation.
pub fn capture_boot_image(target: u32, pkey: u8, elf: &[u8], base: u64, stack_top: u64) -> Result<(), &'static str> {
    boot();
    let mut apps = APPS.lock();
    let Some(app) = apps.iter_mut().find(|a| a.target == target) else { return Ok(()); };
    if app.captured { return Err("APP_IMAGE_CAPTURE_REPEATED"); }
    app.pkey = pkey;
    if elf.len() < core::mem::size_of::<crate::elf::ElfHeader>() { return Err("APP_ELF_HEADER"); }
    let header = unsafe { core::ptr::read_unaligned(elf.as_ptr() as *const crate::elf::ElfHeader) };
    let phsize = header.phentsize as usize;
    let phstart = usize::try_from(header.phoff).map_err(|_| "APP_ELF_PH_OFFSET")?;
    app.capture_elf_image(
        elf.len(), header.phoff, header.phentsize, core::mem::size_of::<crate::elf::ProgramHeader>(),
        header.phnum, base, stack_top, MAX_PAGES,
        |i| {
            let p = unsafe { core::ptr::read_unaligned(elf.as_ptr().add(phstart + i * phsize) as *const crate::elf::ProgramHeader) };
            (p.p_type == crate::elf::PT_LOAD, p.p_vaddr, p.p_memsz)
        },
        |va| {
            let leaf = crate::boot_memory::existing_leaf_address(va)?;
            Some((leaf, unsafe { core::ptr::read_volatile(leaf as *const u64) }))
        },
    )
}
/// At BOOT: whether `target` is planned as a program slot (its stack is its arena's).
pub fn is_program_slot(target: u32) -> bool {
    boot();
    target != 0 && APPS.lock().iter().any(|a| a.target == target)
}
pub fn init(pager: u32, coordinator: u32, catalog: &[(u32, u64)], services: [u32; 5]) {
    boot();
    assert!(catalog.len() <= MAX_APPS);
    let pager_pd = crate::ipc::DOMAIN_REGISTRY.get(pager).expect("APP_PAGER_MISSING");
    let mut apps = APPS.lock();
    for (slot_index, &(target, surface)) in catalog.iter().enumerate() {
        let index = apps.iter().position(|a| a.target == target).expect("APP_NOT_PLANNED");
        let app = &mut apps[index];
        assert!(app.captured && !app.ready && app.count != 0, "APP_IMAGE_NOT_READY");
        let pd = crate::ipc::DOMAIN_REGISTRY.get(target).expect("APP_TARGET_MISSING");
        let main = pd.main_task.load(Ordering::Acquire);
        assert!(!main.is_null(), "APP_NO_MAIN");
        let bytes = app.count * 4096;
        let alias = crate::memory::va_allocator::allocate_va(bytes).expect("APP_NO_ALIAS_VA");
        {
            let mut vas = crate::memory::manager::GLOBAL_VAS.lock();
            let vas = vas.as_mut().expect("APP_NO_GLOBAL_VAS");
            use x86_64::structures::paging::PageTableFlags as F;
            for (i, page) in app.pages[..app.count].iter().enumerate() {
                vas.map_physical_range(VirtAddr::new(alias + i as u64 * 4096), page.expected & PHYSICAL_MASK, 4096, F::PRESENT | F::USER_ACCESSIBLE | F::WRITABLE | F::NO_EXECUTE, pager_pd.pku_key).expect("APP_ALIAS_MAP_FAILED");
            }
        }
        app.init_metadata(main as usize, unsafe { (*main).id }, pd.trampoline_task.load(Ordering::Acquire) as usize, surface, pager, coordinator, services, alias);
        let slot = sex_pdx::app_lifecycle::SLOTS[slot_index] as u64;
        app_quotas::validate_service_identities(target, &services);
        for (role, &holder) in services.iter().enumerate() {
            let pd = crate::ipc::DOMAIN_REGISTRY.get(holder).expect("APP_SERVICE_MISSING");
            assert!(pd.find_capability(slot as u32).is_none(), "APP_GRANT_SLOT_OCCUPIED");
            pd.grant_capability(slot, CapabilityData::AppLifecycle(LifecycleGrant { target_pd: target, task_id: app.task, holder_pd: holder, rights: QUERY | ACK, ack_bit: 1 << role }));
        }
        assert!(pager_pd.find_capability(slot as u32).is_none(), "APP_PAGER_SLOT_OCCUPIED");
        pager_pd.grant_capability(slot, CapabilityData::AppLifecycle(LifecycleGrant { target_pd: target, task_id: app.task, holder_pd: pager, rights: QUERY | RETIRE, ack_bit: 0 }));
        app.ready = true;
        crate::serial_println!("[boot.app.resources] target={} task={} surface={} slot={} private_pages={} private_bytes={} required={} pager={} coordinator={} metadata=retained", target, app.task, surface, slot, app.count, bytes, REQUIRED, pager, coordinator);
    }
    // Every captured physical frame belongs to exactly one private app pool.
    app_quotas::verify_no_cross_image_alias(&apps[..]);
}
/// Genesis reserves a fresh image and permanently binds the one activation
/// grant. Clear successor leaves before any predecessor user execution.
pub fn reserve_successor(predecessor: u32, successor: u32, holder: u32, slot: usize) {
    reserve_successor_from(predecessor, successor, holder, slot, None);
}
/// BOOT may narrow an activation to one retained immutable image source.
pub fn reserve_successor_from(predecessor: u32, successor: u32, holder: u32, slot: usize, image_source: Option<ImageSource>) {
    boot();
    let mut apps = APPS.lock();
    let old = apps.iter().find(|a| a.ready && a.target == predecessor).expect("SUCCESSOR_NO_PREDECESSOR");
    let old_task = old.task;
    let old_key = old.pkey;
    let next = old.identity.next().expect("SUCCESSOR_INCARNATION_EXHAUSTED");
    let index = apps.iter().position(|a| a.ready && a.target == successor).expect("SUCCESSOR_NO_IMAGE");
    let app = &mut apps[index];
    // Program rows run side by side, each on its own key; others replace their predecessor.
    let program = sex_pdx::app_catalog::app_of(successor) == Some(sex_pdx::app_catalog::App::Program);
    let task = unsafe { &*(app.main as *const crate::scheduler::Task) };
    app.bind_successor(predecessor, successor, old_key, program, task.state.snapshot().phase == Phase::Constructed, next);
    DORMANT[index].store(true, Ordering::Release);
    if program {
        // Keep the loaded image, so a later run starts exactly as this one would.
        let pristine = crate::boot_memory::backing(app.count as u64 * 4096);
        for (i, page) in app.pages[..app.count].iter().enumerate() {
            crate::boot_memory::copy_frame(page.expected & PHYSICAL_MASK, pristine + i as u64 * 4096);
        }
        app.snapshot_boot_manifest(pristine, task.context.rip, task.context.rsp);
        crate::program_tenancy::boot_pages(app.target, &app.pages[..app.count]);
    }
    retire_private_pages(
        &app.pages[..app.count],
        |leaf| unsafe { core::ptr::read_volatile(leaf as *const u64) },
        |leaf| unsafe { core::ptr::write_volatile(leaf as *mut u64, 0) },
        |va| crate::smp::tlb::flush(va),
    ).expect("SUCCESSOR_RESERVE_LEAVES");
    if app.reusable {
        let (arena, pages) = crate::boot_memory::reserve_arena(app.pkey);
        app.set_arena(arena, pages);
        crate::program_tenancy::arena(app.target, arena, (pages * 4096) as u64);
    }
    let coordinator = crate::ipc::DOMAIN_REGISTRY.get(holder).expect("SUCCESSOR_NO_HOLDER");
    assert!(coordinator.find_capability(slot as u32).is_none());
    coordinator.grant_capability(slot as u64, CapabilityData::AppActivation(ActivationGrant {
        image_source, holder, logical_app: next.logical_app, incarnation: next.number,
        predecessor, predecessor_task: old_task, successor, successor_task: app.task,
    }));
    crate::serial_println!("[boot.app.successor] logical={} incarnation={} predecessor={} successor={} task={} surface={} key={} dormant=1 leaves={} runtime_mint=0 source_pinned={}", next.logical_app, next.number, predecessor, successor, app.task, app.surface, app.pkey, app.count, image_source.is_some() as u8);
}
/// Scheduler first-admission fences both BOOT sweeps. Ordinary wakes cannot
/// activate Constructed tasks; the activation commit drops this fence last.
pub fn activation_permitted(target: u32) -> bool {
    !TARGETS.iter().enumerate().any(|(i, t)| t.load(Ordering::Acquire) == target && DORMANT[i].load(Ordering::Acquire))
}
/// Compare descriptive catalog data with actual BOOT-owned subjects and held
/// grants before sealing or scheduling. Catalog lookup never grants authority.
pub fn audit_boot_catalog(coordinator:u32){
    boot();
    let rows=&sex_pdx::app_catalog::INCARNATIONS;
    crate::app_catalog_state::validate_layout(rows).expect("BOOT_CATALOG_LAYOUT");
    let apps=APPS.lock();
    assert_eq!(apps.iter().filter(|a|a.ready).count(),rows.len(),"BOOT_CATALOG_COUNT");
    let shell=crate::ipc::DOMAIN_REGISTRY.get(coordinator).expect("BOOT_CATALOG_COORDINATOR");
    let slot=|value:u64|u32::try_from(value).expect("BOOT_CATALOG_SLOT_RANGE");
    for row in rows{
        let index=apps.iter().position(|a|a.ready&&a.target==row.target).expect("BOOT_CATALOG_SUBJECT");
        let app=&apps[index];
        let pd=crate::ipc::DOMAIN_REGISTRY.get(row.target).expect("BOOT_CATALOG_DOMAIN");
        let main=pd.main_task.load(Ordering::Acquire);
        assert!(!main.is_null()&&main as usize==app.main,"BOOT_CATALOG_MAIN");
        let task=unsafe{&*main};
        assert_eq!(app.task,task.id,"BOOT_CATALOG_CAPTURED_TASK");
        let lifecycle=match shell.find_capability(slot(row.lifecycle_slot as u64)).map(|c|c.data){
            Some(CapabilityData::AppLifecycle(g))=>g,_=>panic!("BOOT_CATALOG_LIFECYCLE")};
        let self_catalog=match pd.find_capability(slot(sex_pdx::app_lifecycle::SELF_CATALOG_SLOT as u64)).map(|c|c.data){
            Some(CapabilityData::AppLifecycle(g))=>g,_=>panic!("BOOT_CATALOG_SELF")};
        let domain=|at:u64|match shell.find_capability(slot(at)).map(|c|c.data){
            Some(CapabilityData::Domain(target))=>target,_=>panic!("BOOT_CATALOG_DOMAIN_ROUTE")};
        let activation=row.activation_slot.map(|at|match shell.find_capability(slot(at as u64)).map(|c|c.data){
            Some(CapabilityData::AppActivation(g))=>g,_=>panic!("BOOT_CATALOG_ACTIVATION")});
        // Capture predecessor task independently from the activation grant and
        // from its PD number. Task identity is a separate registered namespace.
        let predecessor_registered_task=if app.predecessor==0 {0} else {
            let predecessor=crate::ipc::DOMAIN_REGISTRY.get(app.predecessor).expect("BOOT_CATALOG_PREDECESSOR_DOMAIN");
            let predecessor_main=predecessor.main_task.load(Ordering::Acquire);
            let predecessor_app=apps.iter().find(|a|a.ready&&a.target==app.predecessor).expect("BOOT_CATALOG_PREDECESSOR_APP");
            assert!(!predecessor_main.is_null()&&predecessor_main as usize==predecessor_app.main,"BOOT_CATALOG_PREDECESSOR_MAIN");
            let predecessor_task=unsafe{&*predecessor_main};
            assert_eq!(predecessor_task.context.pd_id,u64::from(app.predecessor),"BOOT_CATALOG_PREDECESSOR_TASK_DOMAIN");
            assert!(core::ptr::eq(predecessor_task.context.pd_ptr,predecessor as *const _),"BOOT_CATALOG_PREDECESSOR_TASK_CONTEXT");
            assert_eq!(predecessor_app.task,predecessor_task.id,"BOOT_CATALOG_PREDECESSOR_CAPTURED_TASK");
            assert!(predecessor_task.id!=0,"BOOT_CATALOG_PREDECESSOR_TASK_ZERO");
            predecessor_task.id
        };
        let actual=crate::app_catalog_state::Observed{
            target:pd.id,task:task.id,
            task_domain:u32::try_from(task.context.pd_id).expect("BOOT_CATALOG_TASK_DOMAIN_RANGE"),
            task_domain_pointer_matches:core::ptr::eq(task.context.pd_ptr,pd as *const _),
            content_surface:app.surface,
            logical_app:app.identity.logical_app,incarnation:app.identity.number,
            predecessor:app.predecessor,predecessor_registered_task,coordinator:app.coordinator,
            dormant:DORMANT[index].load(Ordering::Acquire),
            dead:app.retired||TERMINAL[index].load(Ordering::Acquire)||task.state.snapshot().exited,
            shell_lifecycle:lifecycle,self_catalog,close_target:domain(row.close_slot),
            route_target:domain(row.route_slot),activation,
        };
        crate::app_catalog_state::validate(row,&actual,coordinator).expect("BOOT_CATALOG_ACTUAL_GRANTS");
        crate::serial_println!("[boot.app.catalog] target={} task={} surface={} logical={} incarnation={} predecessor={} lifecycle={} close={} route={} dormant={} grants_verified=1 data_only=1",
            row.target,task.id,app.surface,app.identity.logical_app,app.identity.number,app.predecessor,
            row.lifecycle_slot,row.close_slot,row.route_slot,actual.dormant as u8);
    }
    crate::serial_println!("[boot.app.catalog.complete] rows={} actual_grants=1 runtime_mint=0",rows.len());
}
fn grant(pd: &ProtectionDomain, slot: u64) -> Result<LifecycleGrant, u64> {
    let slot = crate::capability_slot::decode_capability_slot(slot).ok_or(INVALID)?;
    match pd.find_capability(slot).map(|c| c.data) {
        Some(CapabilityData::AppLifecycle(g)) => Ok(g),
        _ => Err(INVALID),
    }
}
fn dead(app: &App) -> Result<(), u64> {
    let pd = crate::ipc::DOMAIN_REGISTRY.get(app.target).ok_or(DENIED)?;
    let main = pd.main_task.load(Ordering::Acquire);
    let main_matches = !main.is_null() && main as usize == app.main;
    let (main_id, main_exited, main_dead, main_unowned) = if main_matches {
        let s = unsafe { (*main).state.snapshot() };
        (unsafe { (*main).id }, s.exited, s.phase == Phase::Dead, s.owner_core.is_none())
    } else { (0, false, false, false) };
    let tramp = pd.trampoline_task.load(Ordering::Acquire);
    let tramp_idle = tramp.is_null() || {
        let s = unsafe { (*tramp).state.snapshot() };
        matches!(s.phase, Phase::Constructed | Phase::Dead) && s.owner_core.is_none()
    };
    // A worker still on a core could touch the run's memory after it is reused.
    let workers_dead = crate::program_workers::all_dead(app.target);
    if !workers_dead { crate::program_workers::end(app.target); }
    app.check_dead_state(main_matches, main_id, main_exited, main_dead, main_unowned, tramp as usize == app.trampoline, tramp_idle, workers_dead)
}
pub fn accepts_ipc(target: u32) -> bool {
    !TARGETS.iter().enumerate().any(|(i, t)| t.load(Ordering::Acquire) == target && (TERMINAL[i].load(Ordering::Acquire) || DORMANT[i].load(Ordering::Acquire)))
}
pub fn status(pd: &ProtectionDomain, slot: u64, kind: u64) -> [u64; 5] {
    let result = (|| {
        let g = grant(pd, slot)?;
        let apps = apps_lock!().ok_or(RETRY)?;
        let app = apps.iter().find(|a| a.ready && a.target == g.target_pd).ok_or(DENIED)?;
        g.authorize(pd.id, app.target, app.boot_task, QUERY)?;
        app.status_reply(kind, || dead(app))
    })();
    result.unwrap_or_else(|e| [e, 0, 0, 0, 0])
}
/// BSP serialized snapshot/preflight/commit. No runtime frame selection,
/// ELF loading, capability minting, or predecessor identity mutation.
pub fn activation(pd: &ProtectionDomain, slot: u64, kind: u64, len: u64) -> [u64; 5] {
    let result = (|| {
        if kind > 3 { return Err(INVALID); }
        let slot = crate::capability_slot::decode_capability_slot(slot).ok_or(INVALID)?;
        let g = match pd.find_capability(slot).map(|c| c.data) {
            Some(CapabilityData::AppActivation(g)) => g,
            _ => return Err(INVALID),
        };
        let mut apps = apps_lock!().ok_or(RETRY)?;
        let (oi, ni) = app_quotas::find_ready_pair(&apps[..], g.predecessor, g.successor)?;
        let (old, new) = (&apps[oi], &apps[ni]);
        g.authorize(pd.id, old.target, old.boot_task, new.target, new.boot_task, old.identity, new.identity)?;
        let pinned = if g.image_source.is_some() { sex_pdx::app_lifecycle::ACTIVATION_SOURCE_PINNED } else { 0 };
        match app_quotas::decide_activation(old, new, kind, len, TERMINAL[ni].load(Ordering::Acquire), || dead(old))? {
            ActivationAction::Reply(state) => return Ok(new.activation_reply(state, pinned)),
            ActivationAction::LoadFirst(len) => {
                // A program from disk, on a row that has not started or has fully ended.
                let task = apps[ni].boot_task;
                let copy = checked_program_image(len,g.image_source)?;
                load_program(&mut apps[ni],&copy,task)?;
                return Ok(apps[ni].activation_reply(1, pinned));
            }
            ActivationAction::Rebirth(image) => {
                let state = rebirth(&mut apps, ni, image, g.image_source)?;
                return Ok(apps[ni].activation_reply(state, pinned));
            }
            ActivationAction::CommitFirst => {}
        }
        // TLB retirement is valid only when it reaches every core ever started.
        // Fail closed if a core is present that shootdowns do not cover.
        if !crate::smp::shootdown_covers_all() || crate::core_local::CoreLocal::get().core_id != 0 { return Err(DENIED); }
        let target = crate::ipc::DOMAIN_REGISTRY.get(new.target).ok_or(DENIED)?;
        let main = target.main_task.load(Ordering::Acquire);
        let tramp = target.trampoline_task.load(Ordering::Acquire);
        let main_matches = !main.is_null() && main as usize == new.main;
        let (task_id, pd_id, pd_ptr_ok, rip, main_c, main_u, main_e) = if main_matches {
            let t = unsafe { &*main };
            let s = t.state.snapshot();
            (t.id, t.context.pd_id, t.context.pd_ptr == target as *const _, t.context.rip, s.phase == Phase::Constructed, s.owner_core.is_none(), s.exited)
        } else { (0, 0, false, 0, false, false, true) };
        let tramp_ok = tramp.is_null() || {
            let s = unsafe { (*tramp).state.snapshot() };
            s.phase == Phase::Constructed && s.owner_core.is_none() && !s.exited
        };
        new.validate_commit_first_task(main_matches, tramp as usize == new.trampoline, task_id, pd_id, pd_ptr_ok, rip, main_c, main_u, main_e, tramp_ok)?;
        let id = new.target;
        let count = restore_reserved_pages(
            &new.pages[..new.count],
            |leaf| unsafe { core::ptr::read_volatile(leaf as *const u64) },
            |leaf, value| unsafe { core::ptr::write_volatile(leaf as *mut u64, crate::program_tenancy::restored(id, leaf, value)) },
            |_| {},
        )?;
        crate::smp::tlb::flush_pages(count, new.pages[..new.count].iter().map(|p| p.va));
        crate::program_tenancy::adopt(id, &new.pages[..new.count]);
        // All fallible validation is above. IF is masked by the syscall
        // entry. Publish authority and receipt before scheduler publication.
        let new = &mut apps[ni];
        new.activated = true;
        DORMANT[ni].store(false, Ordering::Release);
        assert!(crate::scheduler::SCHEDULERS[0].activate_task(main), "SUCCESSOR_EXCLUSIVE_COMMIT");
        crate::serial_println!("[app.activation.committed] logical={} incarnation={} predecessor={} successor={} task={} surface={} pages={} runtime_alloc=0 runtime_mint=0 bsp=1", g.logical_app, g.incarnation, g.predecessor, g.successor, g.successor_task, new.surface, count);
        Ok(new.activation_reply(2, pinned))
    })();
    result.unwrap_or_else(|e| [e, 0, 0, 0, 0])
}
/// A new run of a reusable row, in two steps so no service sees it live early.
/// First: fresh task id, zeroed-then-restored image, every service told. Then,
/// once all five have forgotten the old run: map the image and admit the task.
/// Check a program file, lay it out in the row's window, and point the row's task
/// at it. All checks precede the first write. The leaves stay clear until commit.
pub(crate) fn checked_program_image(len: usize, source: Option<ImageSource>) -> Result<crate::boot_memory::ImageCopy, u64> {
    let copy = crate::boot_memory::program_image(len).ok_or(INVALID)?;
    if source.is_some_and(|approved|!approved.matches(&copy)){return Err(DENIED)}
    Ok(copy)
}
fn load_program(app: &mut App, elf: &[u8], task: u32) -> Result<(), u64> {
    use crate::program_image as image;
    if app.arena == 0 { return Err(DENIED); }
    let (len, target_id, arena, pkey) = (elf.len(), app.target, app.arena, app.pkey);
    let parsed = image::parse(elf, (app.arena_pages * 4096) as u64).map_err(|reason| {
        crate::serial_println!("[app.program.rejected] target={} bytes={} reason={:?}", target_id, len, reason);
        DENIED
    })?;
    let segs: alloc::vec::Vec<_> = parsed.segments[..parsed.count].iter().map(|s| (s.window, s.memory, s.file, s.writable, s.executable)).collect();
    let alloc = |va, full| {
        let frame = if full { crate::program_frames::take_unzeroed() } else { crate::program_frames::take() };
        match (crate::boot_memory::arena_leaf(va, pkey), frame) {
            (Some(leaf), Some(f)) => Some((leaf, f)),
            (_, f) => { if let Some(f) = f { crate::program_frames::give(f); } None }
        }
    };
    let hhdm = crate::HHDM_REQUEST.response().ok_or(DENIED)?.offset;
    // The retired run's leaves are clear and its frames returned, so nothing reads the
    // manifest meanwhile. Frames come zeroed, so nothing of another run survives.
    // A program's own code may not hold an instruction that rewrites its protection
    // keys, or it could reach every other program's memory. Checked on the final
    // bytes, after relocations, across every run of executable pages in address order,
    // so neither a relocation nor a page boundary can assemble one. Code the program
    // makes later is checked the same way when sealed (`code`).
    // The stack: at the arena's top, sized by the file (`-z stack-size`) or 1 MiB, with
    // an unmapped guard page below it, so an overflow faults instead of reaching the heap.
    // Only its top `STACK_COMMIT` is there at the start; the rest comes page by page as
    // the run first touches it (`stack_fault`), so a big stack costs only what is used.
    let (count, stack_pages, rsp) = app.load_program_transaction(
        &segs, parsed.stack, alloc, |va| alloc(va, false), crate::program_frames::give,
        |frames| {
            let f = |page: u64| frames.get(page as usize).copied().filter(|&f| f != 0);
            image::fill(elf, &parsed, arena, |page, inside, bytes| f(page).map(|fr| crate::boot_memory::write_frames(fr + inside as u64, bytes)).is_some())
                .map_err(|step| if step == image::Fill::Segment { "segment" } else { "relocation" })
        },
        |frames, image_pages| {
            let code = |page: u64| frames.get(page as usize).copied().filter(|&f| f != 0 && parsed.executable(page)).map(|f| unsafe { core::slice::from_raw_parts((f + hhdm) as *const u8, 4096) });
            if let Some((index, at)) = sex_pdx::program_code::scan_pages(image_pages as u64, code) {
                crate::serial_println!("[app.program.rejected] target={} bytes={} reason=key_instruction page={} offset={:#x}", target_id, len, index, at);
                return Err("key_instruction");
            }
            Ok(())
        },
    ).map_err(|why| {
        crate::serial_println!("[app.program.rejected] target={} bytes={} reason={}", target_id, len, why);
        DENIED
    })?;
    let entry = arena + parsed.entry;
    let target = crate::ipc::DOMAIN_REGISTRY.get(target_id).ok_or(DENIED)?;
    unsafe { (*target.main_task.load(Ordering::Acquire)).rearm(task, entry, rsp, target); }
    crate::serial_println!("[app.program.loaded] target={} task={} bytes={} pages={} entry={:#x} stack_pages={} stack_committed={}", target_id, task, len, count, entry, stack_pages, stack_pages.min(STACK_COMMIT));
    Ok(())
}
/// More memory for the calling program's current run: the arena's next pages after its
/// image, on its own key, on zeroed frames lent for this run. Self-only: the caller's
/// domain is the row, and only a live current run may grow. All checks precede the
/// first write, and the pages join the run's manifest, so Close, a forced end and
/// retire take them as well.
pub fn grow(pd: &ProtectionDomain, want: u64) -> [u64; 3] {
    use sex_pdx::program_memory as m;
    let result = (|| {
        if want > m::MAX_PAGES_PER_CALL { return Err(m::INVALID); }
        let mut apps = apps_lock!().ok_or(m::RETRY)?;
        let app = apps.iter_mut().find(|a| a.ready && a.target == pd.id).ok_or(m::DENIED)?;
        live(app, pd).map_err(|_| m::DENIED)?;
        let codes = GrowCodes { invalid: m::INVALID, denied: m::DENIED, full: m::FULL };
        // The guard page and the stack above it stay out of reach.
        let plan = app.validate_grow(want, m::MAX_PAGES_PER_CALL, codes)?;
        if plan.want == 0 { return Ok([0, plan.base, app.grown as u64]); }
        let (target, pkey) = (app.target, app.pkey);
        // All or none: the frames are taken before any page is mapped.
        let log_milestone = app.allocate_and_commit_grow::<{ m::MAX_PAGES_PER_CALL as usize }>(
            plan, codes,
            |va| crate::boot_memory::arena_leaf(va, pkey).map(|leaf| (leaf, unsafe { core::ptr::read_volatile(leaf as *const u64) })),
            crate::program_frames::take, crate::program_frames::give,
            |page| {
                // The leaf was clear, so no core holds a translation for it: a local flush is enough.
                crate::program_tenancy::grant(target, page);
                x86_64::instructions::tlb::flush(VirtAddr::new(page.va));
            },
        )?;
        // Logged per 64 MiB held (a model's gigabytes drowned the record), and every grant near the end of memory or the window.
        if log_milestone || crate::program_frames::available() < 1 << 15 {
            crate::serial_println!("[app.program.memory] target={} task={} granted={} held={} base={:#x} window_pages={} free_pages={} kernel_heap_used={}", app.target, app.task, plan.want, app.grown, plan.base, app.arena_pages, crate::program_frames::available(), crate::ALLOCATOR.lock().used());
        }
        Ok([0, plan.base, app.grown as u64])
    })();
    result.unwrap_or_else(|e| [e, 0, 0])
}
/// The caller's row's current run, if it is live: the run's task id. Checks the same
/// identity as `grow`, and mutates nothing.
fn live(app: &App, pd: &ProtectionDomain) -> Result<u32, u64> {
    if !app.is_live_flags() { return Err(DENIED); }
    let main = pd.main_task.load(Ordering::Acquire);
    if main.is_null() || main as usize != app.main { return Err(DENIED); }
    let task = unsafe { &*main };
    if task.id != app.task || task.state.snapshot().exited { return Err(DENIED); }
    Ok(app.task)
}
/// Frames of the caller's live run's own heap pages `[va, va+pages*4096)`, for a VM loan
/// (`vmx`). Only pages `grow` gave this run, still mapped as given; writable ones when
/// the guest may write. Never the image, the stack, BOOT pages or anything shared, and
/// never a page Denim holds: `RECALL`, and the caller asks Denim for the run's pages.
///
/// `then` runs with the program table still held, so no page can go out to Denim or
/// end with its run before the loan is recorded: `denim_out` and `retire` take the table
/// first too, and then the VM lock (`vmx::lent`, `vmx::revoke`). Lock order: table, VMs.
pub fn heap_frames<R>(pd: &ProtectionDomain, va: u64, pages: usize, writable: bool, out: &mut alloc::vec::Vec<u64>, then: impl FnOnce(&[u64]) -> Result<R, u64>) -> Result<R, u64> {
    use sex_pdx::vm as v;
    let apps = apps_lock!().ok_or(v::BUSY)?;
    let app = apps.iter().find(|a| a.ready && a.target == pd.id).ok_or(v::DENIED)?;
    live(app, pd).map_err(|_| v::DENIED)?;
    app.collect_heap_loan_frames(va, pages, v::DENIED, out, |p| {
        match loan(p, unsafe { core::ptr::read_volatile(p.leaf as *const u64) }, writable) {
            Loan::Frame(f) => Ok(f),
            Loan::Out => Err(RECALL),
            Loan::Refused => Err(v::DENIED),
        }
    })?;
    then(out)
}
/// A touch of the calling run's stack below what is committed: a zeroed page there, as
/// `grow` gives the heap (Some(true)). The guard page under the stack stays unmapped: a
/// touch there is an overflow (Some(false)), and the run ends as for any bad fault.
/// None: not a stack page of a live run, or no memory for one.
pub fn stack_fault(pd: &ProtectionDomain, va: u64) -> Option<bool> {
    let mut apps = apps_lock!()?;
    let app = apps.iter_mut().find(|a| a.ready && a.target == pd.id)?;
    live(app, pd).ok()?;
    let va = match app.classify_stack_fault(va) {
        StackFault::GuardOverflow => return Some(false),
        StackFault::OutOfRange => return None,
        StackFault::Commit(va) => va,
    };
    let leaf = crate::boot_memory::arena_leaf(va, app.pkey)?;
    if unsafe { core::ptr::read_volatile(leaf as *const u64) } != 0 || app.stack.try_reserve(1).is_err() { return None; }
    let frame = crate::program_frames::take()?;
    let page = app.push_stack_page(va, leaf, frame);
    // The leaf was clear, so no core holds a translation for it.
    crate::program_tenancy::grant(app.target, page);
    x86_64::instructions::tlb::flush(VirtAddr::new(va));
    Some(true)
}
pub fn live_run(pd: &ProtectionDomain) -> Result<u32, u64> {
    let apps = apps_lock!().ok_or(RETRY)?;
    let app = apps.iter().find(|a| a.ready && a.target == pd.id).ok_or(DENIED)?;
    live(app, pd)
}
/// Starts a worker for the caller's live run. The program table stays held, so the
/// run cannot end between the check and the worker's start.
pub fn spawn_worker(pd: &ProtectionDomain, entry: u64, stack: u64, arg: u64) -> Result<u64, u64> {
    let apps = apps_lock!().ok_or(RETRY)?;
    let app = apps.iter().find(|a| a.ready && a.target == pd.id).ok_or(DENIED)?;
    let run = live(app, pd)?;
    let id = next_run_task()?;
    crate::program_workers::spawn(pd, run, id, entry, stack, arg)
}
/// Turns heap pages of the caller's current run into code (SEAL) or back into data
/// (OPEN). A page is never writable and executable at once, and sealed bytes may not
/// hold an instruction that rewrites the protection-key register (see
/// `sex_pdx::program_code`). Like `grow`, this mints nothing: the pages are the run's
/// own, on the row's key, and code the run writes can do only what the run already may.
pub fn code(pd: &ProtectionDomain, op: u64, va: u64, want: u64) -> [u64; 3] {
    use sex_pdx::program_code as c;
    let result = (|| {
        let mut apps = apps_lock!().ok_or((c::RETRY, 0))?;
        let app = apps.iter_mut().find(|a| a.ready && a.target == pd.id).ok_or((c::DENIED, 0))?;
        live(app, pd).map_err(|_| (c::DENIED, 0))?;
        // Only the heap: pages `grow` gave this run, which are the manifest's last
        // `grown` entries, in address order from just past the image.
        let seal = op == c::SEAL;
        let at = app.execute_code_op(
            op, c::SEAL, c::OPEN, c::MAX_PAGES_PER_CALL, va, want, c::INVALID, c::DENIED, RECALL,
            // A page a VM may write never becomes this program's code.
            |frame| crate::vmx::lent(pd.id, frame),
            |below, pages, above| {
                let hhdm = crate::HHDM_REQUEST.response().ok_or((c::DENIED, 0))?.offset;
                let bytes = |p: &PrivatePage| unsafe { core::slice::from_raw_parts(((p.expected & PHYSICAL_MASK) + hhdm) as *const u8, 4096) };
                // A code neighbour on either side, by address, joins the check, so an
                // instruction that starts in other code and ends in this range (or the other
                // way) is still found. Below the heap's first page is the image's last page;
                // above its last is nothing mapped. Other neighbours are heap pages.
                let primed = below.is_some();
                let mut scan = match below { Some(p) => { let b = bytes(&p); c::Scan::primed([b[4094], b[4095]]) } None => c::Scan::new() };
                for p in pages { if let Some(o) = scan.feed(bytes(p), primed) { return Err((c::BLOCKED, o as u64)); } }
                if let Some(p) = above { if let Some(o) = scan.feed(&bytes(&p)[..2], primed) { return Err((c::BLOCKED, o as u64)); } }
                Ok(())
            },
            |page, seal| {
                // Keep the present bit as it is: a shared row's page may be waiting its turn.
                let _ = leaf_of(page).fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| (v != 0).then_some(app_quotas::code_flags_update(v, seal)));
            },
        )?;
        // Another core may still hold the writable translation; none may once this returns.
        crate::smp::tlb::flush_pages(want as usize, app.pages[at..at + want as usize].iter().map(|p| p.va));
        crate::serial_println!("[app.program.code] target={} task={} op={} va={:#x} pages={}", app.target, app.task, if seal { "seal" } else { "open" }, va, want);
        Ok([0, 0, want])
    })();
    result.unwrap_or_else(|(e, o)| [e, o, 0])
}
fn rebirth(apps: &mut [App; MAX_APPS], index: usize, image: Option<usize>, source: Option<ImageSource>) -> Result<u64, u64> {
    let app = &mut apps[index];
    if !app.rebirthing {
        let generation = app.validate_rebirth_begin(dead(app), crate::smp::shootdown_covers_all() && crate::core_local::CoreLocal::get().core_id == 0)?;
        let copy=image.map(|len|checked_program_image(len,source)).transpose()?;
        // Distinct from every boot task and every earlier run of any row, for good.
        let task=next_run_task()?;
        app.generation=generation;
        if let Some(copy) = copy {
            load_program(app, &copy, task)?;
        } else {
            let count = app.restore_boot_manifest();
            for (i, page) in app.boot_pages[..count].iter().enumerate() {
                crate::boot_memory::copy_frame(app.pristine + i as u64 * 4096, page.expected & PHYSICAL_MASK);
            }
            let target = crate::ipc::DOMAIN_REGISTRY.get(app.target).ok_or(DENIED)?;
            let main = target.main_task.load(Ordering::Acquire);
            unsafe { (*main).rearm(task, app.entry, app.stack_top, target); }
        }
        app.begin_rebirth_state(task, generation);
        DORMANT[index].store(true, Ordering::Release);
        TERMINAL[index].store(false, Ordering::Release);
        crate::serial_println!("[app.rebirth.begin] target={} task={} generation={}", app.target, task, app.generation);
        // Hints for the new run go out on the next tick, not the 64-tick safety scan.
        crate::scheduler::task_ownership::EXITS.fetch_add(1, Ordering::AcqRel);
        return Ok(5);
    }
    if app.acked != REQUIRED { return Ok(5); }
    let target = crate::ipc::DOMAIN_REGISTRY.get(app.target).ok_or(DENIED)?;
    let main = target.main_task.load(Ordering::Acquire);
    let id = app.target;
    let count = restore_reserved_pages(
        &app.pages[..app.count],
        |leaf| unsafe { core::ptr::read_volatile(leaf as *const u64) },
        |leaf, value| unsafe { core::ptr::write_volatile(leaf as *mut u64, crate::program_tenancy::restored(id, leaf, value)) },
        |_| {},
    )?;
    crate::smp::tlb::flush_pages(count, app.pages[..app.count].iter().map(|p| p.va));
    crate::program_tenancy::adopt(id, &app.pages[..app.count]);
    app.finish_rebirth_state();
    DORMANT[index].store(false, Ordering::Release);
    assert!(crate::scheduler::SCHEDULERS[0].activate_task(main), "REBIRTH_EXCLUSIVE_COMMIT");
    crate::serial_println!("[app.rebirth.committed] target={} task={} generation={} pages={}", app.target, app.task, app.generation, count);
    Ok(2)
}
/// Shell ends a program run that ignores Close: its pages go, so it faults the next
/// time it runs and is ended there, and its cleanup then runs as for any exit. Only the
/// coordinator holding the row's lifecycle grant may, and only for program rows.
pub fn force_end(pd: &ProtectionDomain, slot: u64) -> u64 {
    let result = (|| {
        let g = grant(pd, slot)?;
        let mut apps = apps_lock!().ok_or(RETRY)?;
        let app = apps.iter_mut().find(|a| a.ready && a.target == g.target_pd).ok_or(DENIED)?;
        g.authorize(pd.id, app.target, app.boot_task, QUERY)?;
        if app.validate_force_end(pd.id)? { end_forced(app); }
        Ok(())
    })();
    result.map_or_else(|e| e, |()| 0)
}
fn end_forced(app: &mut App) {
    let id = app.target;
    crate::program_tenancy::release(id);
    for page in app.pages[..app.count].iter().chain(&app.stack) {
        unsafe { core::ptr::write_volatile(page.leaf as *mut u64, 0) };
    }
    crate::smp::tlb::flush_pages(app.count + app.stack.len(), app.pages[..app.count].iter().chain(&app.stack).map(|p| p.va));
    app.forced = true;
    crate::program_workers::end(id);
    crate::serial_println!("[app.program.forced] target={} task={} pages={}", app.target, app.task, app.count);
}
/// Denim started again, so the pages it held are gone: every run with pages out ends
/// as a forced run does (a task parked on such a page with it), the Shell is told
/// which (`OP_LOST`), and each gets a crash record. Returns how many ended.
pub fn denim_lost() -> u64 {
    let Some(mut apps) = apps_lock!() else { return 0; };
    let mut ended = 0;
    for app in apps.iter_mut().filter(|a| a.is_denim_lost_candidate()) {
        end_forced(app);
        let main = app.main as *mut crate::scheduler::Task;
        if unsafe { (*main).state.exit() } { crate::scheduler::unpark_thread(main); }
        crate::crash_log::fault(app.target, 14, 0, 0, 0, "compressed memory lost: Denim restarted");
        if let Some(shell) = crate::ipc::DOMAIN_REGISTRY.get(app.coordinator) {
            crate::ipc::notify(shell, sex_pdx::denim::OP_LOST, [app.target as u64, app.task as u64, app.out as u64]);
        }
        crate::serial_println!("[denim.lost.run] target={} task={} pages_out={}", app.target, app.task, app.out);
        ended += 1;
    }
    ended
}
pub fn ack(pd: &ProtectionDomain, slot: u64, task: u64) -> u64 {
    let result = (|| {
        let g = grant(pd, slot)?;
        let mut apps = apps_lock!().ok_or(RETRY)?;
        let app = apps.iter_mut().find(|a| a.ready && a.target == g.target_pd).ok_or(DENIED)?;
        g.authorize(pd.id, app.target, app.boot_task, ACK)?;
        let is_dead = dead(app);
        if app.validate_and_record_ack(task, || is_dead, g.ack_bit)? {
            crate::serial_println!("[app.service.ack] target={} task={} holder={} role={} acked={} required={}", app.target, app.task, pd.id, g.ack_bit, app.acked, REQUIRED);
        }
        Ok(())
    })();
    result.map_or_else(|e| e, |()| 0)
}
/// Whether run `task` of this row is over: a later run took the row, or it is dead.
fn ended(app: &App, task: u32) -> bool { task != app.task || dead(app).is_ok() }
/// A service asks to hear when the run of the program it is answering ends. Only the
/// callee of a call in flight may ask (its inbox owes `caller` an answer), so no number
/// a program sends can point a watch at a third party. Returns the run's task: no
/// other run ever has it. A row holds two watchers; a watcher still owing its answer
/// for an earlier run of the row waits (`RETRY`) until it has given it.
pub fn watch(pd: &ProtectionDomain, caller: u64) -> [u64; 2] {
    let result = (|| {
        let mut apps = apps_lock!().ok_or(RETRY)?;
        if apps.iter().any(|a| a.target == pd.id) || !pd.inbox.owes(caller as u32) { return Err(DENIED); }
        let app = apps.iter_mut().find(|a| a.ready && a.target as u64 == caller).ok_or(DENIED)?;
        let main = app.main as *const crate::scheduler::Task;
        let (main_id, main_exited) = if main.is_null() { (0, true) } else { let t = unsafe { &*main }; (t.id, t.state.snapshot().exited) };
        app.validate_and_register_watch(pd.id, !main.is_null(), main_id, main_exited)
    })();
    result.map_or_else(|e| [e, 0], |task| [0, task as u64])
}
/// The watcher has dealt with the end of run `task`: its watch goes. It frees nothing
/// of the run, which never waited for it. Asking twice, or for no watch, changes nothing.
pub fn unwatch(pd: &ProtectionDomain, caller: u64, task: u64) -> u64 {
    let Some(mut apps) = apps_lock!() else { return RETRY; };
    let Some(app) = apps.iter_mut().find(|a| a.ready && a.target as u64 == caller) else { return DENIED; };
    let is_ended = ended(app, task as u32);
    app.remove_watch(pd.id, task, is_ended)
}
/// A watcher lends the run it watches one page of its own service memory, to read or
/// also write. Returns where the run sees it. The run must be alive, and watched by the
/// lender, so the lender hears of its end; the kernel takes the page out of the run's
/// sight then by itself (`end_loans`), before the row can run anything else.
pub fn lend(pd: &ProtectionDomain, caller: u64, page: u64, write: bool) -> [u64; 2] {
    let result = (|| {
        let mut apps = apps_lock!().ok_or(RETRY)?;
        let app = apps.iter_mut().find(|a| a.ready && a.target as u64 == caller).ok_or(DENIED)?;
        let main = app.main as *const crate::scheduler::Task;
        if !app.can_lend(pd.id) || main.is_null() { return Err(DENIED); }
        if unsafe { (*main).id } != app.task || unsafe { (*main).state.snapshot().exited } { return Err(DENIED); }
        // Counted before the lender's page is read (`service_memory::hole` clears its
        // leaf, then looks at the count): a page cannot be given back and lent at once.
        LENT.fetch_add(1, Ordering::SeqCst);
        let done = (|| {
            let frame = crate::service_memory::frame(pd.id, page).ok_or(INVALID)?;
            let pkey = app.pkey;
            // Present, user, never executable, the run's key. The leaf was clear and every
            // core dropped it when it was last cleared, so none holds a translation.
            app.lend_page(
                pd.id, crate::service_restart::restarts_of(pd.id), frame, write,
                |va| crate::boot_memory::arena_leaf(va, pkey).map(|leaf| (leaf, unsafe { core::ptr::read_volatile(leaf as *const u64) })),
                |leaf, pte| unsafe { core::ptr::write_volatile(leaf as *mut u64, pte); },
            )
        })();
        if done.is_err() { LENT.fetch_sub(1, Ordering::SeqCst); }
        done
    })();
    result.map_or_else(|e| [e, 0], |va| [0, va])
}
/// The lender takes back the page the run sees at `va`. When this returns no core can
/// reach it through the run. Taking back what is not lent changes nothing.
pub fn take_back(pd: &ProtectionDomain, caller: u64, va: u64) -> u64 {
    let Some(mut apps) = apps_lock!() else { return RETRY; };
    let Some(app) = apps.iter_mut().find(|a| a.ready && a.target as u64 == caller) else { return DENIED; };
    match app.validate_take_back(pd.id, va) {
        Err(e) => e,
        Ok(None) => 0,
        Ok(Some(at)) => { end_loans(app, |l, i| i == at && l.lender != 0); 0 }
    }
}
/// Whether `pd` has lent out the page of its service memory whose frame is `frame`.
pub fn lent(pd: u32, frame: u64) -> Option<bool> {
    // Nothing is lent on most machines most of the time: a service giving a page back
    // then takes no lock here. A loan cannot begin meanwhile, only its lender makes one.
    if LENT.load(Ordering::SeqCst) == 0 { return Some(false); }
    let apps = apps_lock!()?;
    Some(apps.iter().any(|a| a.has_lent_frame(pd, frame, |va| crate::boot_memory::existing_leaf_address(va).map(|leaf| unsafe { core::ptr::read_volatile(leaf as *const u64) }))))
}
/// A lender is going down: every page it lent leaves its runs' sight now, on every
/// core, before its next run can reuse those frames for anyone else (the watch scan
/// would end them only later). `None` while the table is busy: try again.
pub fn end_loans_of(lender: u32) -> Option<()> {
    if LENT.load(Ordering::SeqCst) == 0 { return Some(()); }
    let mut apps = APPS.try_lock()?;
    for app in apps.iter_mut().filter(|a| a.ready) { end_loans(app, |l, _| l.lender == lender); }
    Some(())
}
/// Takes the chosen loans out of the run's sight, on every core, before returning.
fn end_loans(app: &mut AppRow<PrivatePage, Incarnation, PageAdapter>, which: impl FnMut(&Lent, usize) -> bool) {
    app.revoke_loans(
        which,
        |va| {
            if let Some(leaf) = crate::boot_memory::existing_leaf_address(va) {
                unsafe { core::ptr::write_volatile(leaf as *mut u64, 0); }
            }
            LENT.fetch_sub(1, Ordering::SeqCst);
        },
        |vas| crate::smp::tlb::flush_pages(vas.len(), vas.iter().copied()),
    );
}
pub fn retire(pd: &ProtectionDomain, slot: u64) -> [u64; 4] {
    let result = (|| {
        let g = grant(pd, slot)?;
        let mut apps = apps_lock!().ok_or(RETRY)?;
        let index = app_quotas::find_ready_index(&apps[..], g.target_pd).ok_or(DENIED)?;
        let app = &mut apps[index];
        g.authorize(pd.id, app.target, app.boot_task, RETIRE)?;
        if app.retired { return Ok(app.retire_reply(false)); }
        // What the release waits for, said once each: 1 a holder's ack, 2 the pager's own
        // cleanup, 3 a task of the run still on a core (or the run alive).
        let dead_res = dead(app);
        let target_id = app.target;
        if let Some((why, status, changed)) = app.retire_wait_state(dead_res, || crate::paging::target_cleanup_complete(target_id))? {
            if changed {
                crate::serial_println!("[app.retire.waits] target={} task={} why={} status={} acked={} required={}", app.target, app.task, why, status, app.acked, REQUIRED);
            }
            return Err(status);
        }
        TERMINAL[index].store(true, Ordering::Release);
        // Nothing lent to the run outlives it in its row.
        end_loans(app, |_, _| true);
        let id = app.target;
        crate::program_tenancy::release(id);
        // The run's VMs end before any of its frames can go to another run.
        crate::vmx::revoke(id);
        // A forced run's leaves are already clear.
        let count = if app.forced { app.count } else {
            retire_private_pages(&app.pages[..app.count], |leaf| crate::program_tenancy::read(id, leaf), |leaf| unsafe { core::ptr::write_volatile(leaf as *mut u64, 0) }, |_| {})?
        };
        if !app.forced && !app.stack.is_empty() {
            retire_private_pages(&app.stack, |leaf| crate::program_tenancy::read(id, leaf), |leaf| unsafe { core::ptr::write_volatile(leaf as *mut u64, 0) }, |_| {})?;
        }
        // One shootdown for the whole run, before any frame is reused.
        if !app.forced {
            crate::smp::tlb::flush_pages(app.count + app.stack.len(), app.pages[..app.count].iter().chain(&app.stack).map(|p| p.va));
        }
        if app.reusable {
            crate::pixel_pages::release(app.target);
            // The row keeps its authority and its BOOT frames for the next run; frames
            // lent to this run's arena go back for any program to use.
            app.reclaim_reusable_manifest(sex_pdx::denim::is_out, crate::program_frames::give, crate::boot_memory::zero_frame);
            let target = crate::ipc::DOMAIN_REGISTRY.get(app.target).expect("APP_REGISTRY_CHANGED");
            crate::scheduler::purge_handoff_for_pd(app.target);
            crate::ipc_v2::syscall::teardown_pd(app.target, sex_pdx::endpoint::E_CLOSED);
            target.inbox.clear();
            app.retired=true;
            crate::serial_println!("[app.private.retired] target={} task={} pages={} reusable=1", app.target, app.task, count);
            return Ok(app.retire_reply(true));
        }
        // No pointer-owning control object is freed. Late refs remain valid but
        // routing is fenced, and all private-payload consumers acknowledged.
        let target = crate::ipc::DOMAIN_REGISTRY.get(app.target).expect("APP_REGISTRY_CHANGED");
        crate::scheduler::purge_handoff_for_pd(app.target);
        let (messages, _) = target.inbox.clear();
        // The terminal incarnation's held authority is revoked, then checked
        // empty against the actual table; a sealed table refills only by a
        // runtime grant from a live holder. Its objects and owed replies die.
        let revoked = unsafe { (*target.cap_table).revoke_all() };
        crate::ipc_v2::syscall::teardown_pd(app.target, sex_pdx::endpoint::E_CLOSED);
        assert!(unsafe { (*target.cap_table).holds_none(|_|true) }, "APP_CAPS_RETAINED");
        crate::serial_println!("[app.caps.revoked] target={} task={} revoked={} remaining=0", app.target, app.task, revoked);
        app.retired=true;
        crate::serial_println!("[app.private.retired] target={} task={} pages={} bytes={} acked={} required={} all_flushed=1 pool_reusable=1 messages={} signals={} metadata=retained runtime_alloc=0", app.target, app.task, count, count * 4096, app.acked, REQUIRED, messages, 0);
        Ok(app.retire_reply(false))
    })();
    result.unwrap_or_else(|e| [e, 0, 0, 0])
}
/// Retry each unacknowledged recipient with a gap that doubles from 16 to 128 ticks. Accepted
/// hints can be lost by nested userland waits, so acceptance never substitutes
/// for the service's capability-authenticated ACK.
/// Returns whether any row still has lifecycle work in flight (or the table was busy).
pub fn poll_exit_notifications() -> bool {
    let Some(mut apps) = APPS.try_lock() else { return true; };
    let mut busy = false;
    let now = crate::interrupts::TICKS.load(Ordering::Relaxed);
    let log_gone = |target, task, holder, bit, acked| {
        crate::serial_println!("[app.service.ack] target={} task={} holder={} role={} acked={} required={} gone=1", target, task, holder, bit, acked, REQUIRED);
    };
    for (index, app) in apps.iter_mut().enumerate() {
        let is_exited = app.ready && !app.retired && !app.rebirthing && unsafe { (*(app.main as *mut crate::scheduler::Task)).state.snapshot().exited };
        let is_dead = app.ready && dead(app).is_ok();
        // A lender that started again knows nothing of what its last run lent.
        // Everyone has forgotten the old run: wake the coordinator to commit.
        busy |= app.poll_lifecycle_step(
            now, is_exited, is_dead, crate::service_restart::gone, log_gone,
            |row| end_loans(row, |l, _| l.restarts != crate::service_restart::restarts_of(l.lender)),
            |row, holder| end_loans(row, |l, _| l.lender == holder),
            |row| end_loans(row, |_, _| true),
            |holder, target, task| {
                let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(holder) else { return false; };
                crate::ipc::notify(pd, sex_pdx::app_lifecycle::OP_APP_EXIT, [target as u64, task as u64, sex_pdx::app_lifecycle::EXIT_WATCHED]);
                true
            },
            |coord, target, task| crate::ipc::DOMAIN_REGISTRY.get(coord).is_some_and(|pd| crate::ipc::notify(pd, sex_pdx::app_lifecycle::OP_APP_REBORN, [target as u64, task as u64, 0])),
            |holder, target, task| {
                let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(holder) else { return false; };
                crate::ipc::notify(pd, sex_pdx::app_lifecycle::OP_APP_REBORN, [target as u64, task as u64, 0]);
                true
            },
            crate::program_workers::end,
            |services, pager| for holder in services.into_iter().chain(core::iter::once(pager)) {
                if let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(holder) { crate::scheduler::unpark_thread(pd.main_task.load(Ordering::Acquire)); }
            },
            || TERMINAL[index].store(true, Ordering::Release),
            |holder, target, task, n, acked| {
                let Some(pd) = crate::ipc::DOMAIN_REGISTRY.get(holder) else { return false; };
                // Back off full queues too; every unsuccessful attempt remains pending.
                let sent = crate::ipc::notify(pd, sex_pdx::app_lifecycle::OP_APP_EXIT, [target as u64, task as u64, 0]);
                // The first sends, then each doubling: a row that stays in use says which holder
                // it waits for (and whether that holder's inbox is full) without filling the log.
                if app_quotas::should_log_exit_notice(n) {
                    crate::serial_println!("[app.exit.notice] target={} task={} holder={} detached=1 accepted={} tries={} acked={} required={} queued={}", target, task, holder, sent as u8, n, acked, REQUIRED, pd.inbox.queued());
                }
                true
            },
        );
    }
    busy
}
/// Pages Denim holds for `target`'s run, or (`target` 0) for every run and the pages
/// Denim's store takes (`system_stats::packed`).
pub fn packed(target: u32) -> (u64, u64) {
    let Some(apps) = apps_lock!() else { return (0, 0); };
    let out = app_quotas::packed_pages_for(&apps[..], target);
    (out, if target == 0 { crate::service_memory::present(sex_pdx::denim::DENIM_PD) } else { 0 })
}
/// Denim's view of a live run (`sex_pdx::denim`). The run must be the
/// row's current one, as for `grow`; its domain is found by target, not by caller.
fn denim_run(apps: &mut [App; MAX_APPS], target: u32) -> Result<&mut App, u64> {
    let app = apps.iter_mut().find(|a| a.ready && a.target == target).ok_or(DENIED)?;
    let pd = crate::ipc::DOMAIN_REGISTRY.get(target).ok_or(DENIED)?;
    live(app, pd)?;
    if app.grown == 0 { return Err(DENIED); }
    Ok(app)
}
fn leaf_of(page: &PrivatePage) -> &'static core::sync::atomic::AtomicU64 {
    unsafe { &*(page.leaf as *const core::sync::atomic::AtomicU64) }
}
/// SCAN: accessed bits of up to 64 heap pages from `first`, cleared as they are read.
/// A stale translation may keep a page looking cold for a while; that only costs a
/// fault later, never data.
pub fn denim_scan(target: u32, first: u64) -> [u64; 5] {
    let result = (|| {
        let mut apps = apps_lock!().ok_or(RETRY)?;
        let app = denim_run(&mut apps, target)?;
        app.denim_scan_window(first, |page| leaf_of(page).fetch_and(!0x20, Ordering::AcqRel), sex_pdx::denim::is_out, sex_pdx::denim::heap_data)
    })();
    result.unwrap_or_else(|e| [e, 0, 0, 0, 0])
}
/// OUT: the page at `va` goes out. Its bytes land in `window` (a frame of Denim's own
/// memory) once no core can write the page any more, and its frame goes back.
pub fn denim_out(target: u32, va: u64, window: u64) -> [u64; 2] {
    let result = (|| {
        let mut apps = apps_lock!().ok_or(RETRY)?;
        let app = denim_run(&mut apps, target)?;
        let at = app.heap_index(va)?;
        // A VM maps this frame (Drag): the guest's touches never mark the page used,
        // and its frame must outlive the loan. Lent pages stay.
        if crate::vmx::lent(target, app.pages[at].expected & PHYSICAL_MASK) { return Err(DENIED); }
        let (pkey, leaf) = (app.pkey, leaf_of(&app.pages[at]));
        let frame = take_out(&mut app.pages[at], target, pkey, leaf.load(Ordering::Acquire), |old, new| leaf.compare_exchange(old, new, Ordering::AcqRel, Ordering::Acquire).is_ok())?;
        // After this no core holds the page: the copy is the page's last contents.
        crate::smp::tlb::flush(va);
        crate::boot_memory::copy_frame(frame, window);
        crate::program_frames::give(frame);
        app.out += 1;
        Ok([0, app.out as u64])
    })();
    result.unwrap_or_else(|e| [e, 0])
}
/// IN: the page at `va` comes back with `window`'s bytes, where the run's marker still
/// is. The caller resumes the faulting task, if any.
pub fn denim_in(target: u32, va: u64, window: u64) -> [u64; 2] {
    let result = (|| {
        let mut apps = apps_lock!().ok_or(RETRY)?;
        let app = denim_run(&mut apps, target)?;
        let (at, leaf) = app.validate_denim_in(va, sex_pdx::denim::out_marker(target), |p| leaf_of(p).load(Ordering::Acquire))?;
        let pkey = app.pkey;
        let frame = crate::program_frames::take().ok_or(sex_pdx::denim::FULL)?;
        crate::boot_memory::copy_frame(window, frame);
        if let Err(e) = bring_in(&mut app.pages[at], target, pkey, leaf, frame) {
            crate::program_frames::give(frame);
            return Err(e);
        }
        // The leaf was not present, so no core holds a translation for it.
        crate::program_tenancy::grant(target, app.pages[at]);
        x86_64::instructions::tlb::flush(VirtAddr::new(va));
        app.out -= 1;
        Ok([0, app.out as u64])
    })();
    result.unwrap_or_else(|e| [e, 0])
}
