// SPDX-License-Identifier: GPL-3.0-only
//! Boot-private app payload ownership. Kernel identities remain permanent.
//! Sext owns the retired bytes of BOOT apps. Program rows are the exception: a run's
//! image and heap live in the row's arena, on frames `program_frames` lends per run.
use core::sync::atomic::{AtomicBool,AtomicU32,AtomicU64,Ordering};
use crate::capability::{CapabilityData,ProtectionDomain};
use crate::app_resource_state::*;
use crate::scheduler::task_ownership::Phase;
use spin::Mutex;
use x86_64::VirtAddr;
struct App {
    target:u32,task:u32,main:usize,trampoline:usize,pkey:u8,surface:u64,
    pages:alloc::vec::Vec<PrivatePage>,count:usize,captured:bool,ready:bool,
    pool:u64,coordinator:u32,pager:u32,services:[u32;5],acked:u8,
    identity:Incarnation,predecessor:u32,activated:bool,retired:bool,last_hint:[u64;6],hinted:u8,kicked:bool,waits:u8,
    /// Hints re-sent to each recipient this run: the gap doubles (16..128 ticks), so a
    /// holder busy cleaning up is not flooded (the exit-notice storms).
    tries:[u8;6],
    /// Program rows run again. The grants name boot_task; `task` is the current run.
    reusable:bool,boot_task:u32,generation:u32,rebirthing:bool,pristine:u64,entry:u64,stack_top:u64,
    /// Shell took this run's pages because it ignored Close; retire need not find them.
    forced:bool,
    /// `OPEN` took this row for the Shell and no program has been loaded since (`pool`).
    open:bool,
    /// The BOOT image's manifest, and the arena a disk program and every run's heap use:
    /// a span of address space only this row maps, with page tables made at BOOT and
    /// frames lent per run.
    boot_pages:[PrivatePage;64],boot_count:usize,arena:u64,arena_pages:usize,
    /// Arena pages the run's image spans (none for the BOOT image, which lives in its
    /// own slot), and pages it was given past them since it started.
    image_pages:usize,grown:usize,stack_pages:usize,
    /// Pages under the stack's guard page that the run reserved (`reserve`): each gets a
    /// zeroed frame on first touch, kept in `stack`, and may give it back (`decommit`).
    lazy:usize,
    /// Heap pages Denim holds compressed (their leaves are its marker).
    out:usize,
    /// Stack pages committed on the run's first touch, below the `STACK_COMMIT` it
    /// starts with (`stack_fault`). Kept apart so heap pages stay the manifest's last.
    stack:alloc::vec::Vec<PrivatePage>,
    /// Services that asked to hear when a run of this row ends (`watch`).
    watch:[Watch;2],
    /// Pages services lend this run (`lend`): slot `i` is page `arena_pages+i` of the
    /// arena's address space, past the stack, in spans only this row's view opens.
    loans:[Lent;LOANS],
}
const LOANS:usize=16;
/// A lender's own page a run may use until the lender takes it back or the run ends.
/// The frame stays the lender's: nothing here ever frees it.
#[derive(Clone,Copy)]
struct Lent{lender:u32,restarts:u32}
impl Lent{const NONE:Self=Self{lender:0,restarts:0};}
/// One service's watch on one run. The row's fixed holders gate the row's reuse; a
/// watcher never does: it is told, with the same backoff, until it answers or is gone.
#[derive(Clone,Copy)]
struct Watch{holder:u32,task:u32,last:u64,tries:u8,sent:bool}
impl Watch{const NONE:Self=Self{holder:0,task:0,last:0,tries:0,sent:false};}
impl App {
    const fn new()->Self{Self{target:0,task:0,main:0,trampoline:0,pkey:0,surface:0,
        pages:alloc::vec::Vec::new(),count:0,captured:false,ready:false,pool:0,
        coordinator:0,pager:0,services:[0;5],acked:0,identity:Incarnation::EMPTY,predecessor:0,activated:false,retired:false,reusable:false,lazy:0,boot_task:0,generation:0,rebirthing:false,pristine:0,entry:0,forced:false,open:false,stack_top:0,boot_pages:[PrivatePage::EMPTY;64],boot_count:0,arena:0,arena_pages:0,image_pages:0,grown:0,stack_pages:0,out:0,stack:alloc::vec::Vec::new(),last_hint:[0;6],hinted:0,kicked:false,waits:0,tries:[0;6],watch:[Watch::NONE;2],loans:[Lent::NONE;LOANS]}}
    /// Sets manifest entry `i`, growing the manifest by one when `i` is its end.
    fn put(&mut self,i:usize,page:PrivatePage){
        if i<self.pages.len(){self.pages[i]=page}else{assert_eq!(i,self.pages.len(),"APP_MANIFEST_GAP");self.pages.push(page)}
    }
    fn push_page(&mut self,page:PrivatePage){let i=self.count;self.put(i,page);self.count+=1;}
    fn arena_va(&self,page:usize)->u64{self.arena+(page*4096) as u64}
    fn heap_base(&self)->u64{self.arena_va(self.image_pages)}
    fn in_arena(&self,va:u64)->bool{self.arena!=0&&va>=self.arena&&va<self.arena_va(self.arena_pages)}
    fn running(&self)->bool{
        let main=self.main as *const crate::scheduler::Task;
        !self.retired&&!self.rebirthing&&!self.forced&&!main.is_null()
            &&unsafe{(*main).id==self.task&&!(*main).state.snapshot().exited}
    }
    fn heap_range(&self,va:u64,pages:usize)->Result<usize,u64>{
        if va&0xFFF!=0{return Err(DENIED)}
        let first=(va.checked_sub(self.heap_base()).ok_or(DENIED)?/4096) as usize;
        if first.checked_add(pages).is_none_or(|end|end>self.grown){return Err(DENIED)}
        Ok(self.count-self.grown+first)
    }
}
const RUN_TASK_END:u32=0x8000_0000; // Above this are BOOT trampolines and program records.
static NEXT_RUN_TASK:AtomicU32=AtomicU32::new(0x4000_0000);
/// Pages lent to runs right now, over all rows (`lend`, `end_loans`).
static LENT:AtomicU32=AtomicU32::new(0);
// Reserve an id once; exhaustion remains permanent and never wraps to a boot id.
fn next_run_task()->Result<u32,u64>{
    NEXT_RUN_TASK.fetch_update(Ordering::Relaxed,Ordering::Relaxed,|id|id.checked_add(1).filter(|next|id>=0x4000_0000&&*next<=RUN_TASK_END)).map_err(|_|DENIED)
}
static APPS:Mutex<[App;MAX_APPS]>=Mutex::new([const{App::new()};MAX_APPS]);
/// Syscalls run with interrupts off, so a holder on another core finishes soon.
/// The timer path keeps its plain try_lock: it can wait for the next tick.
macro_rules! apps_lock{()=>{{
    let mut held=None;
    // Its holder may be waiting for this core to answer a shootdown.
    for _ in 0..(1u32<<24){held=APPS.try_lock();if held.is_some(){break}crate::smp::tlb::service();core::hint::spin_loop();}
    held
}}}
static TARGETS:[AtomicU32;MAX_APPS]=[const{AtomicU32::new(0)};MAX_APPS];
static DORMANT:[AtomicBool;MAX_APPS]=[const{AtomicBool::new(false)};MAX_APPS];
static TERMINAL:[AtomicBool;MAX_APPS]=[const{AtomicBool::new(false)};MAX_APPS];
fn target_slot(target:u32)->Option<usize>{TARGETS.iter().position(|t|t.load(Ordering::Acquire)==target)}
fn ready_pos(apps:&[App;MAX_APPS],target:u32)->Option<usize>{apps.iter().position(|a|a.ready&&a.target==target)}
fn ready_u64(apps:&mut [App;MAX_APPS],target:u64)->Result<&mut App,u64>{
    let i=u32::try_from(target).ok().and_then(|t|ready_pos(apps,t)).ok_or(DENIED)?;
    Ok(&mut apps[i])
}
fn frame_of(page:&PrivatePage)->u64{page.expected&PHYSICAL_MASK}
fn read_leaf(leaf:u64)->u64{unsafe{core::ptr::read_volatile(leaf as *const u64)}}
fn write_leaf(leaf:u64,val:u64){unsafe{core::ptr::write_volatile(leaf as *mut u64,val)}}
fn clear_leaf(leaf:u64){write_leaf(leaf,0)}
fn leaf_of(page:&PrivatePage)->&'static AtomicU64{unsafe{&*(page.leaf as *const AtomicU64)}}
fn pte_flags(frame:u64,pkey:u8,writable:bool,exec:bool)->u64{frame|5|((writable as u64)<<1)|((pkey as u64)<<59)|((!exec as u64)<<63)}
fn grant_and_flush(target:u32,page:PrivatePage){
    crate::program_tenancy::grant(target,page);x86_64::instructions::tlb::flush(VirtAddr::new(page.va));
}
fn flush_all(app:&App){crate::smp::tlb::flush_pages(app.count+app.stack.len(),app.pages[..app.count].iter().chain(&app.stack).map(|p|p.va));}
/// Puts a run's reserved image pages back in its leaves and gives them to its view.
fn map_image(app:&App)->Result<usize,u64>{
    let (id,pages)=(app.target,&app.pages[..app.count]);
    let count=restore_reserved_pages(pages,read_leaf,
        |leaf,value|write_leaf(leaf,crate::program_tenancy::restored(id,leaf,value)),|_|{})?;
    crate::smp::tlb::flush_pages(count,pages.iter().map(|p|p.va));
    crate::program_tenancy::adopt(id,pages);
    Ok(count)
}
fn bsp_ready()->Result<(),u64>{
    if !crate::smp::shootdown_covers_all()||crate::core_local::CoreLocal::get().core_id!=0{return Err(DENIED)}
    Ok(())
}
/// The live run of an app row and the pages its manifest holds, for the system monitor.
pub fn held_pages(target:u32)->Option<(u32,u64)>{
    let i=target_slot(target)?;let apps=apps_lock!()?;
    Some((apps[i].task,(apps[i].count+apps[i].stack.len()) as u64))
}
fn boot(){assert_eq!(crate::ipc::BOOT_PHASE.load(Ordering::Acquire),crate::ipc::BootPhase::RegistryBuild as u8,"APP_GENESIS_AFTER_SEAL");}
pub fn plan_boot_apps(targets:&[u32]){
    boot();assert!(targets.len()<=MAX_APPS);let mut apps=APPS.lock();
    for (index,&target) in targets.iter().enumerate(){
        assert!(target!=0 && !targets[..index].contains(&target) && apps[index].target==0,"APP_PLAN_IDENTITY");
        apps[index].target=target;apps[index].identity=Incarnation::original(target);TARGETS[index].store(target,Ordering::Release);
    }
}
fn capture_range(app:&mut App,start:u64,length:u64)->Result<(),&'static str>{
    if length==0{return Ok(())}
    let first=start&!4095;let end=start.checked_add(length-1).ok_or("APP_RANGE_OVERFLOW")?&!4095;
    let mut va=first;
    loop {
        if !app.pages[..app.count].iter().any(|p|p.va==va){
            if app.count==MAX_PAGES{return Err("APP_MANIFEST_CAPACITY")}
            let leaf=crate::boot_memory::existing_leaf_address(va).ok_or("APP_PRIVATE_LEAF_MISSING")?;
            let expected=read_leaf(leaf);
            if expected&5!=5 || (expected>>59)&15!=app.pkey as u64{return Err("APP_PRIVATE_PKEY_OR_ACCESS")}
            if app.pages[..app.count].iter().any(|p|frame_of(p)==expected&PHYSICAL_MASK){return Err("APP_PRIVATE_PHYSICAL_ALIAS")}
            app.push_page(PrivatePage{va,leaf,expected:expected&!0x60});
        }
        if va==end{break}va=va.checked_add(4096).ok_or("APP_RANGE_OVERFLOW")?;
    }
    Ok(())
}
/// Called only after loader final permissions/relocations and stack creation.
pub fn capture_boot_image(target:u32,pkey:u8,spans:impl Iterator<Item=(u64,u64)>,base:u64,stack_top:u64)->Result<(),&'static str>{
    boot();let mut apps=APPS.lock();let Some(app)=apps.iter_mut().find(|a|a.target==target)else{return Ok(())};
    if app.captured{return Err("APP_IMAGE_CAPTURE_REPEATED")}
    app.pkey=pkey;
    for (window,bytes) in spans{capture_range(app,base.checked_add(window).ok_or("APP_ELF_VA")?,bytes)?;}
    capture_range(app,stack_top.checked_sub(65536).ok_or("APP_STACK_RANGE")?,65536)?;
    app.captured=true;Ok(())
}
/// At BOOT: whether `target` is planned as a program slot (its stack is its arena's).
pub fn is_program_slot(target:u32)->bool{boot();target!=0&&APPS.lock().iter().any(|a|a.target==target)}
pub fn init(pager:u32,coordinator:u32,catalog:&[(u32,u64)],services:[u32;5]){
    boot();assert!(catalog.len()<=MAX_APPS);
    let pager_pd=crate::ipc::DOMAIN_REGISTRY.get(pager).expect("APP_PAGER_MISSING");
    let mut apps=APPS.lock();
    for (slot_index,&(target,surface)) in catalog.iter().enumerate(){
        let index=apps.iter().position(|a|a.target==target).expect("APP_NOT_PLANNED");
        let app=&mut apps[index];assert!(app.captured && !app.ready && app.count!=0,"APP_IMAGE_NOT_READY");
        let pd=crate::ipc::DOMAIN_REGISTRY.get(target).expect("APP_TARGET_MISSING");
        let main=pd.main_task.load(Ordering::Acquire);assert!(!main.is_null(),"APP_NO_MAIN");
        app.main=main as usize;app.task=unsafe{(*main).id};app.boot_task=app.task;app.trampoline=pd.trampoline_task.load(Ordering::Acquire) as usize;
        app.surface=surface;app.pager=pager;app.coordinator=coordinator;app.services=services;
        let bytes=app.count*4096;let alias=crate::memory::va_allocator::allocate_va(bytes).expect("APP_NO_ALIAS_VA");
        {let mut vas=crate::memory::manager::GLOBAL_VAS.lock();let vas=vas.as_mut().expect("APP_NO_GLOBAL_VAS");
            use x86_64::structures::paging::PageTableFlags as F;
            for (i,page) in app.pages[..app.count].iter().enumerate(){
                vas.map_physical_range(VirtAddr::new(alias+i as u64*4096),frame_of(page),4096,
                    F::PRESENT|F::USER_ACCESSIBLE|F::WRITABLE|F::NO_EXECUTE,pager_pd.pku_key).expect("APP_ALIAS_MAP_FAILED");
            }
        }
        app.pool=alias;
        let shell_slot=sex_pdx::app_lifecycle::SLOTS[slot_index] as u64;
        // A program row has its own slot in each holder (the pool's map); other rows use one number.
        use sex_pdx::program_pool::{self as pool,Holder as H};
        let at=|holder|pool::row_of(target).and_then(|row|pool::slot(holder,pool::Grant::Lifecycle,row)).map_or(shell_slot,|slot|slot as u64);
        let grant_lc=|pd:&ProtectionDomain,slot:u64,rights:u8,ack_bit:u8,tag:&str|{
            assert!(pd.find_capability(slot as u32).is_none(),"{tag}");
            pd.grant_capability(slot,CapabilityData::AppLifecycle(LifecycleGrant{target_pd:target,task_id:app.task,holder_pd:pd.id,rights,ack_bit}));
        };
        for (role,&holder) in services.iter().enumerate(){
            assert!(holder!=0 && holder!=target && !services[..role].contains(&holder),"APP_SERVICE_IDENTITY");
            let pd=crate::ipc::DOMAIN_REGISTRY.get(holder).expect("APP_SERVICE_MISSING");
            grant_lc(pd,at([H::Shell,H::Display,H::Files,H::Net,H::Bell][role]),QUERY|ACK,1<<role,"APP_GRANT_SLOT_OCCUPIED");
        }
        let slot=at(H::Pager);grant_lc(pager_pd,slot,QUERY|RETIRE,0,"APP_PAGER_SLOT_OCCUPIED");
        app.ready=true;
        crate::serial_println!("[boot.app.resources] target={} task={} surface={} slot={} private_pages={} private_bytes={} required={} pager={} coordinator={} metadata=retained",target,app.task,surface,slot,app.count,bytes,REQUIRED,pager,coordinator);
    }
    let shell=crate::ipc::DOMAIN_REGISTRY.get(coordinator).expect("APP_COORDINATOR_MISSING");
    let slot=sex_pdx::program_pool::POOL_SLOT;
    assert!(shell.find_capability(slot as u32).is_none(),"APP_POOL_SLOT_OCCUPIED");
    shell.grant_capability(slot as u64,CapabilityData::ProgramPool);
    // Every captured physical frame belongs to exactly one private app pool.
    for i in 0..MAX_APPS{for j in 0..i{for page in &apps[i].pages[..apps[i].count]{assert!(!apps[j].pages[..apps[j].count].iter().any(|p|frame_of(p)==frame_of(page)),"APP_CROSS_IMAGE_ALIAS");}}}
}
/// Genesis reserves a fresh image and permanently binds the one activation
/// grant. Clear successor leaves before any predecessor user execution.
pub fn reserve_successor(predecessor:u32,successor:u32,holder:u32,slot:usize){reserve_successor_from(predecessor,successor,holder,slot,None);}
/// BOOT may narrow an activation to one retained immutable image source.
pub fn reserve_successor_from(predecessor:u32,successor:u32,holder:u32,slot:usize,image_source:Option<ImageSource>){
    boot();let mut apps=APPS.lock();
    let old=&apps[ready_pos(&apps,predecessor).expect("SUCCESSOR_NO_PREDECESSOR")];
    let (old_task,old_key)=(old.task,old.pkey);
    let next=old.identity.next().expect("SUCCESSOR_INCARNATION_EXHAUSTED");
    let index=ready_pos(&apps,successor).expect("SUCCESSOR_NO_IMAGE");
    let app=&mut apps[index];assert!(app.predecessor==0 && successor!=predecessor,"SUCCESSOR_BIND");
    // Program rows run side by side, each on its own key; others replace their predecessor.
    let program=sex_pdx::app_catalog::app_of(successor)==Some(sex_pdx::app_catalog::App::Program);
    assert!(program || app.pkey==old_key,"SUCCESSOR_KEY");
    let task=unsafe{&*(app.main as *const crate::scheduler::Task)};
    assert!(task.state.snapshot().phase==Phase::Constructed,"SUCCESSOR_ALREADY_ACTIVE");
    app.predecessor=predecessor;app.identity=next;
    DORMANT[index].store(true,Ordering::Release);
    if program{
        // Keep the loaded image, so a later run starts exactly as this one would.
        let pristine=crate::boot_memory::backing(app.count as u64*4096);
        for (i,page) in app.pages[..app.count].iter().enumerate(){crate::boot_memory::copy_frame(frame_of(page),pristine+i as u64*4096);}
        app.pristine=pristine;app.reusable=true;app.entry=task.context.rip;app.stack_top=task.context.rsp;
        assert!(app.count<=app.boot_pages.len(),"PROGRAM_BOOT_MANIFEST");
        app.boot_pages[..app.count].copy_from_slice(&app.pages[..app.count]);app.boot_count=app.count;
        crate::program_tenancy::boot_pages(app.target,&app.pages[..app.count]);
        app.image_pages=0;app.grown=0;app.out=0;
    }
    retire_private_pages(&app.pages[..app.count],read_leaf,clear_leaf,crate::smp::tlb::flush).expect("SUCCESSOR_RESERVE_LEAVES");
    if app.reusable{
        let (arena,pages)=crate::boot_memory::reserve_arena(app.pkey);
        app.arena=arena;app.arena_pages=pages.saturating_sub(LOANS);crate::program_tenancy::arena(app.target,arena,(pages*4096) as u64);
    }
    let coordinator=crate::ipc::DOMAIN_REGISTRY.get(holder).expect("SUCCESSOR_NO_HOLDER");
    assert!(coordinator.find_capability(slot as u32).is_none());
    coordinator.grant_capability(slot as u64,CapabilityData::AppActivation(ActivationGrant{
        image_source,holder,logical_app:next.logical_app,incarnation:next.number,predecessor,predecessor_task:old_task,
        successor,successor_task:app.task}));
    crate::serial_println!("[boot.app.successor] logical={} incarnation={} predecessor={} successor={} task={} surface={} key={} dormant=1 leaves={} runtime_mint=0 source_pinned={}",next.logical_app,next.number,predecessor,successor,app.task,app.surface,app.pkey,app.count,image_source.is_some() as u8);
}
/// Scheduler first-admission fences both BOOT sweeps. Ordinary wakes cannot
/// activate Constructed tasks; the activation commit drops this fence last.
pub fn activation_permitted(target:u32)->bool{target_slot(target).is_none_or(|i|!DORMANT[i].load(Ordering::Acquire))}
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
    let lc=|cap:Option<CapabilityData>,tag:&str|match cap{Some(CapabilityData::AppLifecycle(g))=>g,_=>panic!("{tag}")};
    for row in rows{
        let index=ready_pos(&apps,row.target).expect("BOOT_CATALOG_SUBJECT");
        let app=&apps[index];
        let pd=crate::ipc::DOMAIN_REGISTRY.get(row.target).expect("BOOT_CATALOG_DOMAIN");
        let main=pd.main_task.load(Ordering::Acquire);
        assert!(!main.is_null()&&main as usize==app.main,"BOOT_CATALOG_MAIN");
        let task=unsafe{&*main};
        assert_eq!(app.task,task.id,"BOOT_CATALOG_CAPTURED_TASK");
        let lifecycle=lc(shell.find_capability(slot(row.lifecycle_slot as u64)).map(|c|c.data),"BOOT_CATALOG_LIFECYCLE");
        let self_catalog=lc(pd.find_capability(slot(sex_pdx::app_lifecycle::SELF_CATALOG_SLOT as u64)).map(|c|c.data),"BOOT_CATALOG_SELF");
        let domain=|at:u64|match shell.find_capability(slot(at)).map(|c|c.data){
            Some(CapabilityData::Domain(target))=>target,_=>panic!("BOOT_CATALOG_DOMAIN_ROUTE")};
        let activation=row.activation_slot.map(|at|match shell.find_capability(slot(at as u64)).map(|c|c.data){
            Some(CapabilityData::AppActivation(g))=>g,_=>panic!("BOOT_CATALOG_ACTIVATION")});
        // Capture predecessor task independently from the activation grant and
        // from its PD number. Task identity is a separate registered namespace.
        let predecessor_registered_task=if app.predecessor==0 {0} else {
            let predecessor=crate::ipc::DOMAIN_REGISTRY.get(app.predecessor).expect("BOOT_CATALOG_PREDECESSOR_DOMAIN");
            let predecessor_main=predecessor.main_task.load(Ordering::Acquire);
            let predecessor_app=&apps[ready_pos(&apps,app.predecessor).expect("BOOT_CATALOG_PREDECESSOR_APP")];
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
fn grant(pd:&ProtectionDomain,slot:u64)->Result<LifecycleGrant,u64>{
    let slot=crate::capability_slot::decode_capability_slot(slot).ok_or(INVALID)?;
    match pd.find_capability(slot).map(|c|c.data){Some(CapabilityData::AppLifecycle(g))=>Ok(g),_=>Err(INVALID)}
}
fn auth_app<'a>(apps:&'a mut [App;MAX_APPS],pd:&ProtectionDomain,g:LifecycleGrant,right:u8)->Result<(usize,&'a mut App),u64>{
    let i=ready_pos(apps,g.target_pd).ok_or(DENIED)?;
    g.authorize(pd.id,apps[i].target,apps[i].boot_task,right)?;
    Ok((i,&mut apps[i]))
}
fn with_grant<R>(pd:&ProtectionDomain,slot:u64,right:u8,f:impl FnOnce(&mut App,LifecycleGrant)->Result<R,u64>)->Result<R,u64>{
    let g=grant(pd,slot)?;let mut apps=apps_lock!().ok_or(RETRY)?;
    let (_,app)=auth_app(&mut apps,pd,g,right)?;f(app,g)
}
fn dead(app:&App)->Result<(),u64>{
    let pd=crate::ipc::DOMAIN_REGISTRY.get(app.target).ok_or(DENIED)?;
    let main=pd.main_task.load(Ordering::Acquire);
    if main as usize!=app.main || main.is_null() || unsafe{(*main).id}!=app.task{return Err(DENIED)}
    let s=unsafe{(*main).state.snapshot()};if !s.exited{return Err(LIVE)}
    if s.phase!=Phase::Dead || s.owner_core.is_some(){return Err(RETRY)}
    let tramp=pd.trampoline_task.load(Ordering::Acquire);
    if tramp as usize!=app.trampoline{return Err(DENIED)}
    if !tramp.is_null(){let s=unsafe{(*tramp).state.snapshot()};if !matches!(s.phase,Phase::Constructed|Phase::Dead)||s.owner_core.is_some(){return Err(RETRY)}}
    // A worker still on a core could touch the run's memory after it is reused.
    if !crate::program_workers::all_dead(app.target){crate::program_workers::end(app.target);return Err(RETRY)}
    Ok(())
}
pub fn accepts_ipc(target:u32)->bool{
    target_slot(target).is_none_or(|i|!TERMINAL[i].load(Ordering::Acquire)&&!DORMANT[i].load(Ordering::Acquire))
}
/// A row's first run may start once the row before it has started (a program row) or
/// has fully ended (any other row).
fn follows(old:&App)->bool{if old.reusable{old.activated}else{old.retired&&old.acked==REQUIRED&&dead(old).is_ok()}}
/// The Shell's pool call (`sex_pdx::program_pool`): take a free row, give one back, read
/// the rows. The rows are read from their records here; `serve` holds the rules.
fn pool(pd:&ProtectionDomain,slot:u64,op:u64,word:u64)->Result<[u64;5],u64>{
    use crate::program_pool_state::{serve,Facts,Seen};
    let slot=crate::capability_slot::decode_capability_slot(slot).ok_or(INVALID)?;
    if !matches!(pd.find_capability(slot).map(|c|c.data),Some(CapabilityData::ProgramPool)){return Err(INVALID)}
    let mut apps=apps_lock!().ok_or(RETRY)?;
    let at=|apps:&[App;MAX_APPS],row:usize|sex_pdx::program_pool::target_of(row).and_then(|t|ready_pos(apps,t)).filter(|&i|apps[i].reusable);
    let rows:[Option<Seen>;sex_pdx::program_pool::ROWS]=core::array::from_fn(|row|{
        let a=&apps[at(&apps,row)?];
        let facts=Facts{open:a.open,started:a.activated,preparing:a.rebirthing,released:a.retired,alive:dead(a)==Err(LIVE)};
        Some(Seen{facts,follows:ready_pos(&apps,a.predecessor).is_some_and(|i|follows(&apps[i])),target:a.target,task:a.task})
    });
    let (reply,change)=serve(op,word,&rows)?;
    if let Some((row,open))=change{let i=at(&apps,row).ok_or(INVALID)?;apps[i].open=open;}
    Ok(reply)
}
pub fn status(pd:&ProtectionDomain,slot:u64,kind:u64,word:u64)->[u64;5]{
    if kind>=sex_pdx::program_pool::OPEN{return pool(pd,slot,kind,word).unwrap_or_else(|e|[e,0,0,0,0])}
    let r=with_grant(pd,slot,QUERY,|app,_|{
        if kind==1{return Ok([0,app.target as u64,app.task as u64,app.surface,app.coordinator as u64])}
        if kind!=0{return Err(INVALID)}dead(app)?;
        Ok([0,app.target as u64,app.task as u64,REQUIRED as u64,app.acked as u64])
    });r.unwrap_or_else(|e|[e,0,0,0,0])
}
/// BSP serialized snapshot/preflight/commit. No runtime frame selection,
/// ELF loading, capability minting, or predecessor identity mutation.
pub fn activation(pd:&ProtectionDomain,slot:u64,kind:u64,len:u64)->[u64;5]{
    let result=(||{
        if kind>3{return Err(INVALID)}
        let slot=crate::capability_slot::decode_capability_slot(slot).ok_or(INVALID)?;
        let g=match pd.find_capability(slot).map(|c|c.data){Some(CapabilityData::AppActivation(g))=>g,_=>return Err(INVALID)};
        let mut apps=apps_lock!().ok_or(RETRY)?;
        let oi=ready_pos(&apps,g.predecessor).ok_or(DENIED)?;
        let ni=ready_pos(&apps,g.successor).ok_or(DENIED)?;
        let (old,new)=(&apps[oi],&apps[ni]);
        g.authorize(pd.id,old.target,old.boot_task,new.target,new.boot_task,old.identity,new.identity)?;
        if new.predecessor!=old.target{return Err(DENIED)}
        let pin=if g.image_source.is_some(){sex_pdx::app_lifecycle::ACTIVATION_SOURCE_PINNED}else{0};
        let reply_of=|a:&App,state:u64|[0,a.target as u64,a.task as u64,a.surface,state|pin];
        if kind==3{
            // A program from disk, on a row that has not started or has fully ended.
            if !new.reusable{return Err(DENIED)}
            if new.rebirthing{return Err(RETRY)}
            let len=usize::try_from(len).map_err(|_|INVALID)?;
            if !new.activated{
                if !follows(old){return Err(RETRY)}
                let task=apps[ni].boot_task;
                let copy=checked_program_image(len,g.image_source)?;
                load_program(&mut apps[ni],&copy,task)?;
                return Ok(reply_of(&apps[ni],1));
            }
            return rebirth(&mut apps,ni,Some(len),g.image_source).map(|state|reply_of(&apps[ni],state));
        }
        if new.reusable&&new.activated{
            if kind==2{return rebirth(&mut apps,ni,None,g.image_source).map(|state|reply_of(&apps[ni],state))}
            if new.rebirthing||new.retired{return Ok(reply_of(new,if new.rebirthing{5}else{4}))}
        }
        // Once consumed, replay never revalidates or restores retired leaves.
        if new.activated{return Ok(reply_of(new,if TERMINAL[ni].load(Ordering::Acquire){3}else{2}))}
        let is_ready=follows(old);
        if kind==0{return Ok(reply_of(new,is_ready as u64))}
        if kind==2{return Err(DENIED)}
        if !is_ready{return Err(RETRY)}
        // TLB retirement is valid only when it reaches every core ever started.
        // Fail closed if a core is present that shootdowns do not cover.
        bsp_ready()?;
        let target=crate::ipc::DOMAIN_REGISTRY.get(new.target).ok_or(DENIED)?;
        let main=target.main_task.load(Ordering::Acquire);
        let tramp=target.trampoline_task.load(Ordering::Acquire);
        if main as usize!=new.main || main.is_null() || tramp as usize!=new.trampoline{return Err(DENIED)}
        let fresh=|t:*const crate::scheduler::Task|{
            let s=unsafe{(*t).state.snapshot()};s.phase==Phase::Constructed&&s.owner_core.is_none()&&!s.exited
        };
        let task=unsafe{&*main};
        if task.id!=new.task || task.context.pd_id!=new.target as u64
            || task.context.pd_ptr!=target as *const _ || task.context.rip==0 || !fresh(main){return Err(DENIED)}
        if !tramp.is_null()&&!fresh(tramp){return Err(DENIED)}
        let count=map_image(new)?;
        // All fallible validation is above. IF is masked by the syscall
        // entry. Publish authority and receipt before scheduler publication.
        let new=&mut apps[ni];new.activated=true;new.open=false;
        DORMANT[ni].store(false,Ordering::Release);
        assert!(crate::scheduler::SCHEDULERS[0].activate_task(main),"SUCCESSOR_EXCLUSIVE_COMMIT");
        crate::serial_println!("[app.activation.committed] logical={} incarnation={} predecessor={} successor={} task={} surface={} pages={} runtime_alloc=0 runtime_mint=0 bsp=1",g.logical_app,g.incarnation,g.predecessor,g.successor,g.successor_task,new.surface,count);
        Ok(reply_of(new,2))
    })();result.unwrap_or_else(|e|[e,0,0,0,0])
}
/// A run's stack when its file names none, and the most one may ask for.
const STACK_DEFAULT:u64=1<<20;
const STACK_MAX:u64=256<<20;
/// Stack pages a run starts with (64 KiB); the rest of its stack is committed on touch.
const STACK_COMMIT:usize=16;
pub(crate) fn checked_program_image(len:usize,source:Option<ImageSource>)->Result<crate::boot_memory::ImageCopy,u64>{
    let copy=crate::boot_memory::program_image(len).ok_or(INVALID)?;
    if source.is_some_and(|approved|!approved.matches(&copy)){return Err(DENIED)}
    Ok(copy)
}
/// Check a program file, lay it out in the row's window, and point the row's task
/// at it. All checks precede the first write. The leaves stay clear until commit.
fn load_program(app:&mut App,elf:&[u8],task:u32)->Result<(),u64>{
    use crate::program_image as image;
    if app.arena==0{return Err(DENIED)}
    let len=elf.len();
    let parsed=image::parse(elf,(app.arena_pages*4096) as u64).map_err(|reason|{
        crate::serial_println!("[app.program.rejected] target={} bytes={} reason={:?}",app.target,len,reason);DENIED})?;
    let stack_low=app.stack_top.checked_sub(65536).ok_or(DENIED)?;
    let hhdm=crate::HHDM_REQUEST.response().ok_or(DENIED)?.offset;
    let target=crate::ipc::DOMAIN_REGISTRY.get(app.target).ok_or(DENIED)?;
    // The retired run's leaves are clear and its frames returned, so nothing reads the
    // manifest meanwhile. Frames come zeroed, so nothing of another run survives.
    let mut count=0;let mut image_pages=0;
    for i in 0..app.boot_count{let page=app.boot_pages[i];if (stack_low..app.stack_top).contains(&page.va){app.put(count,page);count+=1;}}
    let stack=count;
    let fail=|app:&mut App,count:usize,why:&str|{
        for page in &app.pages[stack..count]{crate::program_frames::give(frame_of(page));}
        app.count=0;
        crate::serial_println!("[app.program.rejected] target={} bytes={} reason={}",app.target,len,why);
    };
    let map_page=|app:&mut App,count:&mut usize,va:u64,unzeroed:bool,writable:bool,exec:bool|->Result<(),u64>{
        let leaf=crate::boot_memory::arena_leaf(va,app.pkey);
        let frame=leaf.and_then(|_|if unzeroed{crate::program_frames::take_unzeroed()}else{crate::program_frames::take()});
        let (Some(leaf),Some(frame))=(leaf,frame)else{fail(app,*count,"no_memory");return Err(DENIED)};
        app.put(*count,PrivatePage{va,leaf,expected:pte_flags(frame,app.pkey,writable,exec)});*count+=1;Ok(())
    };
    for segment in &parsed.segments[..parsed.count]{
        let first=segment.window/4096;let last=(segment.window+segment.memory-1)/4096;
        for index in first..=last{
            // A page the file fills completely is overwritten below: no need to zero it first.
            let full=index*4096>=segment.window&&(index+1)*4096<=segment.window+segment.file;
            map_page(app,&mut count,app.arena+index*4096,full,segment.writable,segment.executable)?;
        }
        image_pages=image_pages.max(last as usize+1);
    }
    // Arena page index -> frame, for writing the file's bytes and relocations.
    let mut frames=alloc::vec![0u64;image_pages];
    for page in &app.pages[stack..count]{frames[((page.va-app.arena)/4096) as usize]=frame_of(page);}
    let frame=|page:u64|frames.get(page as usize).copied().filter(|&f|f!=0);
    if let Err(step)=image::fill(elf,&parsed,app.arena,|page,inside,bytes|frame(page).map(|f|crate::boot_memory::write_frames(f+inside as u64,bytes)).is_some()){
        fail(app,count,if step==image::Fill::Segment{"segment"}else{"relocation"});return Err(DENIED)}
    // A program's own code may not hold an instruction that rewrites its protection
    // keys, or it could reach every other program's memory. Checked on the final
    // bytes, after relocations, across every run of executable pages in address order,
    // so neither a relocation nor a page boundary can assemble one. Code the program
    // makes later is checked the same way when sealed (`code`).
    let code=|page:u64|frame(page).filter(|_|parsed.executable(page)).map(|f|unsafe{core::slice::from_raw_parts((f+hhdm) as *const u8,4096)});
    if let Some((index,at))=sex_pdx::program_code::scan_pages(image_pages as u64,code){
        crate::serial_println!("[app.program.rejected] target={} bytes={} reason=key_instruction page={} offset={:#x}",app.target,len,index,at);
        fail(app,count,"key_instruction");return Err(DENIED);
    }
    // The stack: at the arena's top, sized by the file (`-z stack-size`) or 1 MiB, with
    // an unmapped guard page below it, so an overflow faults instead of reaching the heap.
    // Only its top `STACK_COMMIT` is there at the start; the rest comes page by page as
    // the run first touches it (`stack_fault`), so a big stack costs only what is used.
    let stack_pages=(if parsed.stack==0{STACK_DEFAULT}else{parsed.stack.min(STACK_MAX)}).div_ceil(4096) as usize;
    if image_pages+stack_pages+1>app.arena_pages{fail(app,count,"stack_room");return Err(DENIED)}
    app.stack=alloc::vec::Vec::new();
    for index in app.arena_pages-stack_pages.min(STACK_COMMIT)..app.arena_pages{map_page(app,&mut count,app.arena_va(index),false,true,false)?;}
    let rsp=app.arena_va(app.arena_pages)-16+(app.stack_top&15);
    app.count=count;app.image_pages=image_pages;app.grown=0;app.out=0;app.stack_pages=stack_pages;app.lazy=0;
    let entry=app.arena+parsed.entry;
    let main=target.main_task.load(Ordering::Acquire);
    unsafe{(*main).rearm(task,entry,rsp,target);}
    crate::serial_println!("[app.program.loaded] target={} task={} bytes={} pages={} entry={:#x} stack_pages={} stack_committed={}",app.target,task,len,count,entry,stack_pages,stack_pages.min(STACK_COMMIT));
    Ok(())
}
/// More memory for the calling program's current run: the arena's next pages after its
/// image, on its own key, on zeroed frames lent for this run. Self-only: the caller's
/// domain is the row, and only a live current run may grow. All checks precede the
/// first write, and the pages join the run's manifest, so Close, a forced end and
/// retire take them as well.
pub fn grow(pd:&ProtectionDomain,want:u64)->[u64;3]{
    use sex_pdx::program_memory as m;
    let result=(||{
        if want>m::MAX_PAGES_PER_CALL{return Err(m::INVALID)}
        let mut apps=apps_lock!().ok_or(m::RETRY)?;
        let app=live_app(&mut apps,pd).map_err(|_|m::DENIED)?;
        let (base,first,want)=(app.heap_base(),app.image_pages+app.grown,want as usize);
        if want==0{return Ok([0,base,app.grown as u64])}
        // The guard page and the stack above it stay out of reach.
        if first+want+1+app.stack_pages+app.lazy>app.arena_pages{return Err(m::FULL)}
        let mut leaves=[0u64;m::MAX_PAGES_PER_CALL as usize];
        for (i,index) in (first..first+want).enumerate(){
            let leaf=crate::boot_memory::arena_leaf(app.arena_va(index),app.pkey).ok_or(m::FULL)?;
            if read_leaf(leaf)!=0{return Err(m::DENIED)}
            leaves[i]=leaf;
        }
        // All or none: the frames are taken before any page is mapped.
        let mut frames=[0u64;m::MAX_PAGES_PER_CALL as usize];
        for i in 0..want{
            match crate::program_frames::take(){Some(f)=>frames[i]=f,None=>{
                for &f in &frames[..i]{crate::program_frames::give(f);}
                return Err(m::FULL)}}
        }
        app.pages.reserve(want);
        for (i,index) in (first..first+want).enumerate(){
            let page=PrivatePage{va:app.arena_va(index),leaf:leaves[i],expected:pte_flags(frames[i],app.pkey,true,false)};
            app.push_page(page);
            // The leaf was clear, so no core holds a translation for it: a local flush is enough.
            grant_and_flush(app.target,page);
        }
        app.grown+=want;
        // Logged per 64 MiB held (a model's gigabytes drowned the record), and every grant near the end of memory or the window.
        if (app.grown-want)>>14!=app.grown>>14||app.grown==want||crate::program_frames::available()<1<<15||first+want+app.stack_pages+4096>=app.arena_pages{crate::serial_println!("[app.program.memory] target={} task={} granted={} held={} base={:#x} window_pages={} free_pages={} kernel_heap_used={}",app.target,app.task,want,app.grown,base,app.arena_pages,crate::program_frames::available(),crate::ALLOCATOR.lock().used());}
        Ok([0,base,app.grown as u64])
    })();result.unwrap_or_else(|e|[e,0,0])
}
/// The caller's row's current run, if it is live: the run's task id. Checks the same
/// identity as `grow`, and mutates nothing.
fn live(app:&App,pd:&ProtectionDomain)->Result<u32,u64>{
    if !app.reusable||!app.activated||app.arena==0
        ||pd.main_task.load(Ordering::Acquire) as usize!=app.main||!app.running(){return Err(DENIED)}
    Ok(app.task)
}
fn live_app<'a>(apps:&'a mut [App;MAX_APPS],pd:&ProtectionDomain)->Result<&'a mut App,u64>{
    let i=ready_pos(apps,pd.id).ok_or(DENIED)?;live(&apps[i],pd)?;Ok(&mut apps[i])
}
/// Frames of the caller's live run's own heap pages `[va, va+pages*4096)`, for a VM loan
/// (`vmx`). Only pages `grow` gave this run, still mapped as given; writable ones when
/// the guest may write. Never the image, the stack, BOOT pages or anything shared, and
/// never a page Denim holds: `RECALL`, and the caller asks Denim for the run's pages.
///
/// `then` runs with the program table still held, so no page can go out to Denim or
/// end with its run before the loan is recorded: `denim_out` and `retire` take the table
/// first too, and then the VM lock (`vmx::lent`, `vmx::revoke`). Lock order: table, VMs.
pub fn heap_frames<R>(pd:&ProtectionDomain,shown:u32,va:u64,pages:usize,writable:bool,out:&mut alloc::vec::Vec<u64>,then:impl FnOnce(&[u64])->Result<R,u64>)->Result<R,u64>{
    use sex_pdx::vm as v;
    let mut apps=apps_lock!().ok_or(v::BUSY)?;
    let app=live_app(&mut apps,pd).map_err(|_|v::DENIED)?;
    // Or pages of the run's pixels, as the service that shows them (`shown`) maps them.
    if shown!=0{crate::pixel_pages::frames(pd.id,shown,va,pages,out).ok_or(v::DENIED)?;return then(out)}
    let at=app.heap_range(va,pages).map_err(|_|v::DENIED)?;
    for (i,p) in app.pages[at..at+pages].iter().enumerate(){
        if p.va!=va+(i*4096) as u64{return Err(v::DENIED)}
        match loan(p,read_leaf(p.leaf),writable){Loan::Frame(f)=>out.push(f),Loan::Out=>return Err(RECALL),Loan::Refused=>return Err(v::DENIED)}
    }
    then(out)
}
fn room(app:&App)->crate::lazy_state::Room{
    crate::lazy_state::Room::of(app.arena_va(app.arena_pages),app.arena_pages,app.image_pages+app.grown,app.stack_pages,app.lazy)
}
/// A touch of the calling run's stack below what is committed: a zeroed page there, as
/// `grow` gives the heap (Some(true)). The guard page under the stack stays unmapped: a
/// touch there is an overflow (Some(false)), and the run ends as for any bad fault.
/// None: not a stack page of a live run, or no memory for one.
pub fn stack_fault(pd:&ProtectionDomain,va:u64)->Option<bool>{
    let mut apps=apps_lock!()?;let app=live_app(&mut apps,pd).ok()?;
    let va=va&!0xFFF;if !room(app).touch(va)?{return Some(false)}
    let leaf=crate::boot_memory::arena_leaf(va,app.pkey)?;
    if read_leaf(leaf)!=0||app.stack.try_reserve(1).is_err(){return None}
    let page=PrivatePage{va,leaf,expected:pte_flags(crate::program_frames::take()?,app.pkey,true,false)};
    app.stack.push(page);
    // The leaf was clear, so no core holds a translation for it.
    grant_and_flush(app.target,page);Some(true)
}
/// `sex_pdx::program_memory` RESERVE and DECOMMIT for the caller's live run. RESERVE adds
/// `pages` of first-touch address space under what it has (no table, no frame yet).
/// DECOMMIT gives back the frames of touched pages in `[va, va+pages)`; they read as
/// zero when touched again. The range rules are `sex_program_rules::lazy`.
pub fn lazy(pd:&ProtectionDomain,op:u64,va:u64,pages:u64)->Result<u64,u64>{
    let mut apps=apps_lock!().ok_or(RETRY)?;let app=live_app(&mut apps,pd)?;
    let room=room(app);
    if op==crate::lazy_state::RESERVE{app.lazy=room.reserve(pages)?;return Ok(room.base(app.lazy))}
    // Any other call number is refused as an empty range.
    let span=room.span(va,if op==crate::lazy_state::DECOMMIT{pages}else{0})?;
    // One shootdown of everything before any frame is reused.
    let flush=||crate::smp::tlb::flush_pages(usize::MAX,core::iter::empty());
    crate::lazy_state::decommit(&mut app.stack,span,clear_leaf,flush,|e|crate::program_frames::give(e&PHYSICAL_MASK));
    Ok(span.0)
}
pub fn live_run(pd:&ProtectionDomain)->Result<u32,u64>{live_app(&mut *apps_lock!().ok_or(RETRY)?,pd).map(|a|a.task)}
/// Starts a worker for the caller's live run. The program table stays held, so the
/// run cannot end between the check and the worker's start.
pub fn spawn_worker(pd:&ProtectionDomain,entry:u64,stack:u64,arg:u64)->Result<u64,u64>{
    let mut apps=apps_lock!().ok_or(RETRY)?;let run=live_app(&mut apps,pd)?.task;
    crate::program_workers::spawn(pd,run,next_run_task()?,entry,stack,arg)
}
/// Turns heap pages of the caller's current run into code (SEAL) or back into data
/// (OPEN). A page is never writable and executable at once, and sealed bytes may not
/// hold an instruction that rewrites the protection-key register (see
/// `sex_pdx::program_code`). Like `grow`, this mints nothing: the pages are the run's
/// own, on the row's key, and code the run writes can do only what the run already may.
pub fn code(pd:&ProtectionDomain,op:u64,va:u64,want:u64)->[u64;3]{
    use sex_pdx::program_code as c;
    const WRITABLE:u64=1<<1;const NX:u64=1<<63;
    let result=(||{
        if (op!=c::SEAL&&op!=c::OPEN)||want==0||want>c::MAX_PAGES_PER_CALL||va&0xFFF!=0{return Err((c::INVALID,0))}
        let mut apps=apps_lock!().ok_or((c::RETRY,0))?;
        let app=live_app(&mut apps,pd).map_err(|_|(c::DENIED,0))?;
        // Only the heap: pages `grow` gave this run, which are the manifest's last
        // `grown` entries, in address order from just past the image.
        let want=want as usize;
        let at=app.heap_range(va,want).map_err(|_|(c::DENIED,0))?;
        let pages=&app.pages[at..at+want];
        if pages.iter().enumerate().any(|(i,p)|p.va!=va+(i*4096) as u64){return Err((c::DENIED,0))}
        if app.out>0{return Err((RECALL,0))}
        if op==c::SEAL{
            // A page a VM may write never becomes this program's code.
            if pages.iter().any(|p|crate::vmx::lent(pd.id,frame_of(p))){return Err((c::DENIED,0))}
            let hhdm=crate::HHDM_REQUEST.response().ok_or((c::DENIED,0))?.offset;
            let bytes=|p:&PrivatePage|unsafe{core::slice::from_raw_parts((frame_of(p)+hhdm) as *const u8,4096)};
            // A code neighbour on either side, by address, joins the check, so an
            // instruction that starts in other code and ends in this range (or the other
            // way) is still found. Below the heap's first page is the image's last page;
            // above its last is nothing mapped. Other neighbours are heap pages.
            let heap_from=app.count-app.grown;
            let is_code=|p:&PrivatePage|p.expected&NX==0;
            let below=if at==heap_from{app.pages[..heap_from].iter().find(|p|p.va==va-4096)}else{app.pages.get(at-1)}.filter(|p|is_code(p));
            let above=app.pages[..app.count].get(at+want).filter(|p|is_code(p)&&p.va==va+(want*4096) as u64);
            let primed=below.is_some();
            let mut scan=below.map_or_else(c::Scan::new,|p|{let b=bytes(p);c::Scan::primed([b[4094],b[4095]])});
            for chunk in pages.iter().map(bytes).chain(above.map(|p|&bytes(p)[..2])){
                if let Some(o)=scan.feed(chunk,primed){return Err((c::BLOCKED,o as u64))}
            }
        }
        let set=|v:u64|if op==c::SEAL{(v&!WRITABLE)&!NX}else{v|WRITABLE|NX};
        for page in &mut app.pages[at..at+want]{
            page.expected=set(page.expected);
            // Keep the present bit as it is: a shared row's page may be waiting its turn.
            let _=leaf_of(page).fetch_update(Ordering::AcqRel,Ordering::Acquire,|v|(v!=0).then_some(set(v)));
        }
        // Another core may still hold the writable translation; none may once this returns.
        crate::smp::tlb::flush_pages(want,app.pages[at..at+want].iter().map(|p|p.va));
        crate::serial_println!("[app.program.code] target={} task={} op={} va={:#x} pages={}",
            app.target,app.task,if op==c::SEAL{"seal"}else{"open"},va,want);
        Ok([0,0,want as u64])
    })();result.unwrap_or_else(|(e,o)|[e,o,0])
}
/// A new run of a reusable row, in two steps so no service sees it live early.
/// First: fresh task id, zeroed-then-restored image, every service told. Then,
/// once all five have forgotten the old run: map the image and admit the task.
fn rebirth(apps:&mut [App;MAX_APPS],index:usize,image:Option<usize>,source:Option<ImageSource>)->Result<u64,u64>{
    let app=&mut apps[index];
    if !app.rebirthing {
        if !app.retired || app.acked!=REQUIRED {return Err(RETRY)}
        dead(app)?;bsp_ready()?;
        let copy=image.map(|len|checked_program_image(len,source)).transpose()?;
        let generation=app.generation.checked_add(1).ok_or(DENIED)?;
        // Distinct from every boot task and every earlier run of any row, for good.
        let task=next_run_task()?;
        app.generation=generation;
        if let Some(copy)=copy{load_program(app,&copy,task)?;}
        else{
            let count=app.boot_count;app.pages.clear();app.pages.extend_from_slice(&app.boot_pages[..count]);app.count=count;
            app.image_pages=0;app.grown=0;app.out=0;
            for (i,page) in app.boot_pages[..count].iter().enumerate(){crate::boot_memory::copy_frame(app.pristine+i as u64*4096,frame_of(page));}
            let target=crate::ipc::DOMAIN_REGISTRY.get(app.target).ok_or(DENIED)?;
            let main=target.main_task.load(Ordering::Acquire);
            unsafe{(*main).rearm(task,app.entry,app.stack_top,target);}
        }
        app.task=task;app.acked=0;app.hinted=0;app.kicked=false;app.waits=0;app.retired=false;app.rebirthing=true;app.forced=false;app.open=false;
        DORMANT[index].store(true,Ordering::Release);TERMINAL[index].store(false,Ordering::Release);
        crate::serial_println!("[app.rebirth.begin] target={} task={} generation={}",app.target,task,app.generation);
        // Hints for the new run go out on the next tick, not the 64-tick safety scan.
        crate::scheduler::task_ownership::EXITS.fetch_add(1,Ordering::AcqRel);
        return Ok(5);
    }
    if app.acked!=REQUIRED {return Ok(5)}
    let target=crate::ipc::DOMAIN_REGISTRY.get(app.target).ok_or(DENIED)?;
    let main=target.main_task.load(Ordering::Acquire);
    let count=map_image(app)?;
    app.rebirthing=false;app.acked=0;
    DORMANT[index].store(false,Ordering::Release);
    assert!(crate::scheduler::SCHEDULERS[0].activate_task(main),"REBIRTH_EXCLUSIVE_COMMIT");
    crate::serial_println!("[app.rebirth.committed] target={} task={} generation={} pages={}",app.target,app.task,app.generation,count);
    Ok(2)
}
/// Shell ends a program run that ignores Close: its pages go, so it faults the next
/// time it runs and is ended there, and its cleanup then runs as for any exit. Only the
/// coordinator holding the row's lifecycle grant may, and only for program rows.
pub fn force_end(pd:&ProtectionDomain,slot:u64)->u64{
    let r=with_grant(pd,slot,QUERY,|app,_|{
        if pd.id!=app.coordinator||!app.reusable{return Err(DENIED)}
        if !app.forced&&!app.retired&&!app.rebirthing{end_forced(app)}
        Ok(0)
    });r.unwrap_or_else(|e|e)
}
fn end_forced(app:&mut App){
    let id=app.target;crate::program_tenancy::release(id);
    for page in app.pages[..app.count].iter().chain(&app.stack){clear_leaf(page.leaf);}
    flush_all(app);app.forced=true;crate::program_workers::end(id);
    crate::serial_println!("[app.program.forced] target={} task={} pages={}",app.target,app.task,app.count);
}
/// Denim started again, so the pages it held are gone: every run with pages out ends
/// as a forced run does (a task parked on such a page with it), the Shell is told
/// which (`OP_LOST`), and each gets a crash record. Returns how many ended.
pub fn denim_lost()->u64{
    let Some(mut apps)=apps_lock!() else{return 0};
    let mut ended=0;
    for app in apps.iter_mut().filter(|a|a.ready&&a.reusable&&a.out>0&&!a.forced&&!a.retired&&!a.rebirthing){
        end_forced(app);
        let main=app.main as *mut crate::scheduler::Task;
        if unsafe{(*main).state.exit()}{crate::scheduler::unpark_thread(main)}
        crate::crash_log::fault(app.target,14,0,0,0,"compressed memory lost: Denim restarted");
        if let Some(shell)=crate::ipc::DOMAIN_REGISTRY.get(app.coordinator){
            crate::ipc::notify(shell,sex_pdx::denim::OP_LOST,[app.target as u64,app.task as u64,app.out as u64]);
        }
        crate::serial_println!("[denim.lost.run] target={} task={} pages_out={}",app.target,app.task,app.out);
        ended+=1;
    }
    ended
}
pub fn ack(pd:&ProtectionDomain,slot:u64,task:u64)->u64{
    let r=with_grant(pd,slot,ACK,|app,g|{
        if task!=app.task as u64{return Err(DENIED)}
        if !app.rebirthing{dead(app)?;}
        let old=app.acked;app.acked|=g.ack_bit;
        if app.acked!=old{
            crate::serial_println!("[app.service.ack] target={} task={} holder={} role={} acked={} required={}",app.target,app.task,pd.id,g.ack_bit,app.acked,REQUIRED);
        }
        Ok(0)
    });r.unwrap_or_else(|e|e)
}
/// Whether run `task` of this row is over: a later run took the row, or it is dead.
fn ended(app:&App,task:u32)->bool{task!=app.task||dead(app).is_ok()}
/// A service asks to hear when the run of the program it is answering ends. Only the
/// callee of a call in flight may ask (its inbox owes `caller` an answer), so no number
/// a program sends can point a watch at a third party. Returns the run's task: no
/// other run ever has it. A row holds two watchers; a watcher still owing its answer
/// for an earlier run of the row waits (`RETRY`) until it has given it.
pub fn watch(pd:&ProtectionDomain,caller:u64)->[u64;2]{
    let result=(||{
        let mut apps=apps_lock!().ok_or(RETRY)?;
        if apps.iter().any(|a|a.target==pd.id)||!pd.inbox.owes(caller as u32){return Err(DENIED)}
        let app=ready_u64(&mut apps,caller)?;
        if !app.running(){return Err(DENIED)}
        if let Some(w)=app.watch.iter().find(|w|w.holder==pd.id){return if w.task==app.task{Ok(app.task)}else{Err(RETRY)}}
        *app.watch.iter_mut().find(|w|w.holder==0).ok_or(DENIED)?=Watch{holder:pd.id,task:app.task,..Watch::NONE};
        Ok(app.task)
    })();result.map_or_else(|e|[e,0],|task|[0,task as u64])
}
/// Whether service `holder` watches `client`'s current run. False while the table is busy.
pub fn watches(holder:u32,client:u32)->bool{
    apps_lock!().is_some_and(|apps|apps.iter().any(|a|a.ready&&a.target==client&&a.watch.iter().any(|w|w.holder==holder&&w.task==a.task)))
}
/// The watcher has dealt with the end of run `task`: its watch goes. It frees nothing
/// of the run, which never waited for it. Asking twice, or for no watch, changes nothing.
pub fn unwatch(pd:&ProtectionDomain,caller:u64,task:u64)->u64{
    let Some(mut apps)=apps_lock!()else{return RETRY};
    let Ok(app)=ready_u64(&mut apps,caller)else{return DENIED};
    let Some(at)=app.watch.iter().position(|w|w.holder==pd.id&&w.task as u64==task)else{return 0};
    if !ended(app,task as u32){return LIVE}
    app.watch[at]=Watch::NONE;0
}
fn loan_va(app:&App,at:usize)->u64{app.arena_va(app.arena_pages+at)}
/// A watcher lends the run it watches one page of its own service memory, to read or
/// also write. Returns where the run sees it. The run must be alive, and watched by the
/// lender, so the lender hears of its end; the kernel takes the page out of the run's
/// sight then by itself (`end_loans`), before the row can run anything else.
pub fn lend(pd:&ProtectionDomain,caller:u64,page:u64,write:bool)->[u64;2]{
    let result=(||{
        let mut apps=apps_lock!().ok_or(RETRY)?;
        let app=ready_u64(&mut apps,caller)?;
        if app.arena==0||!app.running()||!app.watch.iter().any(|w|w.holder==pd.id&&w.task==app.task){return Err(DENIED)}
        // Counted before the lender's page is read (`service_memory::hole` clears its
        // leaf, then looks at the count): a page cannot be given back and lent at once.
        LENT.fetch_add(1,Ordering::SeqCst);
        let done=(||{
            let frame=crate::service_memory::frame(pd.id,page).ok_or(INVALID)?;
            let at=app.loans.iter().position(|l|l.lender==0).ok_or(DENIED)?;
            let va=loan_va(app,at);
            let leaf=crate::boot_memory::arena_leaf(va,app.pkey).ok_or(DENIED)?;
            if read_leaf(leaf)!=0{return Err(DENIED)}
            // Present, user, never executable, the run's key. The leaf was clear and every
            // core dropped it when it was last cleared, so none holds a translation.
            write_leaf(leaf,pte_flags(frame,app.pkey,write,false));
            app.loans[at]=Lent{lender:pd.id,restarts:crate::service_restart::restarts_of(pd.id)};
            Ok(va)
        })();
        if done.is_err(){LENT.fetch_sub(1,Ordering::SeqCst);}
        done
    })();result.map_or_else(|e|[e,0],|va|[0,va])
}
/// The lender takes back the page the run sees at `va`. When this returns no core can
/// reach it through the run. Taking back what is not lent changes nothing.
pub fn take_back(pd:&ProtectionDomain,caller:u64,va:u64)->u64{
    let Some(mut apps)=apps_lock!()else{return RETRY};
    let Ok(app)=ready_u64(&mut apps,caller)else{return DENIED};
    let base=loan_va(app,0);let at=(va.wrapping_sub(base)/4096) as usize;
    if app.arena==0||va&0xFFF!=0||va<base||at>=LOANS{return INVALID}
    if app.loans[at].lender==0{return 0}
    if app.loans[at].lender!=pd.id{return DENIED}
    end_loans(app,|l,i|i==at&&l.lender!=0);0
}
/// Whether `pd` has lent out the page of its service memory whose frame is `frame`.
pub fn lent(pd:u32,frame:u64)->Option<bool>{
    // Nothing is lent on most machines most of the time: a service giving a page back
    // then takes no lock here. A loan cannot begin meanwhile, only its lender makes one.
    if LENT.load(Ordering::SeqCst)==0{return Some(false)}
    let apps=apps_lock!()?;
    Some(apps.iter().any(|a|a.arena!=0&&(0..LOANS).any(|i|a.loans[i].lender==pd
        &&crate::boot_memory::existing_leaf_address(loan_va(a,i)).is_some_and(|l|read_leaf(l)&PHYSICAL_MASK==frame))))
}
/// A lender is going down: every page it lent leaves its runs' sight now, on every
/// core, before its next run can reuse those frames for anyone else (the watch scan
/// would end them only later). `None` while the table is busy: try again.
pub fn end_loans_of(lender:u32)->Option<()>{
    if LENT.load(Ordering::SeqCst)==0{return Some(())}
    let mut apps=APPS.try_lock()?;
    for app in apps.iter_mut().filter(|a|a.ready){end_loans(app,|l,_|l.lender==lender);}
    Some(())
}
/// Takes the chosen loans out of the run's sight, on every core, before returning.
fn end_loans(app:&mut App,which:impl Fn(&Lent,usize)->bool){
    let mut ended=[0u64;LOANS];let mut count=0;
    for at in 0..LOANS{
        if app.loans[at].lender==0||!which(&app.loans[at],at){continue}
        let va=loan_va(app,at);
        if let Some(leaf)=crate::boot_memory::existing_leaf_address(va){clear_leaf(leaf);}
        app.loans[at]=Lent::NONE;LENT.fetch_sub(1,Ordering::SeqCst);ended[count]=va;count+=1;
    }
    if count!=0{crate::smp::tlb::flush_pages(count,ended[..count].iter().copied());}
}
/// Tells each watcher of an ended run, again after a doubling gap until it answers.
/// Returns whether a watcher was told for the first few times (keep scanning soon).
fn tell_watchers(app:&mut App,now:u64)->bool{
    let mut busy=false;
    // A lender that started again knows nothing of what its last run lent.
    end_loans(app,|l,_|l.restarts!=crate::service_restart::restarts_of(l.lender));
    for at in 0..app.watch.len(){
        let w=app.watch[at];
        if w.holder==0{continue}
        if crate::service_restart::gone(w.holder){app.watch[at]=Watch::NONE;end_loans(app,|l,_|l.lender==w.holder);continue}
        if !ended(app,w.task){continue}
        busy|=w.tries<4;
        let Some(tries)=due(w.sent,w.last,w.tries,now)else{continue};
        let Some(pd)=crate::ipc::DOMAIN_REGISTRY.get(w.holder)else{continue};
        app.watch[at]=Watch{last:now,sent:true,tries,..w};
        crate::ipc::notify(pd,sex_pdx::app_lifecycle::OP_APP_EXIT,[app.target as u64,w.task as u64,sex_pdx::app_lifecycle::EXIT_WATCHED]);
    }
    busy
}
pub fn retire(pd:&ProtectionDomain,slot:u64)->[u64;4]{
    let result=(||{
        let g=grant(pd,slot)?;let mut apps=apps_lock!().ok_or(RETRY)?;
        let (index,app)=auth_app(&mut apps,pd,g,RETIRE)?;
        if app.retired{return Ok([0,app.pool,app.count as u64*4096,app.task as u64])}
        // What the release waits for, said once each: 1 a holder's ack, 2 the pager's own
        // cleanup, 3 a task of the run still on a core (or the run alive), 4 a watcher.
        // 4: a watcher still clearing the run (the GPU service unbinding its pins, so no
        // device reads a retired page); given up after its fourth notice (about 0.25 s; the scan runs that long anyway).
        let waits=match dead(app){Err(e)=>Some((3,e)),Ok(())=>if app.acked!=REQUIRED{Some((1,RETRY))}
            else if !crate::paging::target_cleanup_complete(app.target)?{Some((2,RETRY))}
            else if app.watch.iter().any(|w|w.holder!=0&&w.tries<4&&ended(app,w.task)){Some((4,RETRY))}else{None}};
        if let Some((why,status))=waits{
            if app.waits!=why{app.waits=why;crate::serial_println!("[app.retire.waits] target={} task={} why={} status={} acked={} required={}",app.target,app.task,why,status,app.acked,REQUIRED);}
            return Err(status);
        }
        TERMINAL[index].store(true,Ordering::Release);
        // Nothing lent to the run outlives it in its row.
        end_loans(app,|_,_|true);
        let id=app.target;crate::program_tenancy::release(id);
        // The run's VMs end before any of its frames can go to another run.
        crate::vmx::revoke(id);
        // A forced run's leaves are already clear.
        let count=if app.forced{app.count}else{
            let read=|leaf|crate::program_tenancy::read(id,leaf);
            let n=retire_private_pages(&app.pages[..app.count],read,clear_leaf,|_|{})?;
            if !app.stack.is_empty(){retire_private_pages(&app.stack,read,clear_leaf,|_|{})?;}
            // One shootdown for the whole run, before any frame is reused.
            flush_all(app);n
        };
        // No pointer-owning control object is freed. Late refs remain valid but
        // routing is fenced, and all private-payload consumers acknowledged.
        let target=crate::ipc::DOMAIN_REGISTRY.get(id).expect("APP_REGISTRY_CHANGED");
        crate::scheduler::purge_handoff_for_pd(id);
        if app.reusable{
            crate::pixel_pages::release(id);
            // The row keeps its authority and its BOOT frames for the next run; frames
            // lent to this run's arena go back for any program to use.
            for page in &app.pages[..app.count]{
                // A page Denim held has no frame here: it went back when the page went out.
                if sex_pdx::denim::is_out(page.expected){continue}
                let frame=frame_of(page);
                if app.in_arena(page.va){crate::program_frames::give(frame)}else{crate::boot_memory::zero_frame(frame)}
            }
            for page in core::mem::take(&mut app.stack){crate::program_frames::give(frame_of(&page))}
            // Release the manifest's capacity too: a large run must not pin its heap after it ends.
            app.count=0;app.out=0;app.pages=alloc::vec::Vec::new();
            crate::ipc_v2::syscall::teardown_pd(id,sex_pdx::endpoint::E_CLOSED);
            target.inbox.clear();app.retired=true;
            crate::serial_println!("[app.private.retired] target={} task={} pages={} reusable=1",id,app.task,count);
            return Ok([0,app.pool,0,app.task as u64]);
        }
        let (messages,_)=target.inbox.clear();
        // The terminal incarnation's held authority is revoked, then checked
        // empty against the actual table; a sealed table refills only by a
        // runtime grant from a live holder. Its objects and owed replies die.
        let revoked=unsafe{(*target.cap_table).revoke_all()};
        crate::ipc_v2::syscall::teardown_pd(id,sex_pdx::endpoint::E_CLOSED);
        assert!(unsafe{(*target.cap_table).holds_none(|_|true)},"APP_CAPS_RETAINED");
        crate::serial_println!("[app.caps.revoked] target={} task={} revoked={} remaining=0",id,app.task,revoked);
        app.retired=true;
        crate::serial_println!("[app.private.retired] target={} task={} pages={} bytes={} acked={} required={} all_flushed=1 pool_reusable=1 messages={} signals={} metadata=retained runtime_alloc=0",id,app.task,count,count*4096,app.acked,REQUIRED,messages,0);
        Ok([0,app.pool,app.count as u64*4096,app.task as u64])
    })();result.unwrap_or_else(|e|[e,0,0,0])
}
/// Retry each unacknowledged recipient with a gap that doubles from 16 to 128 ticks. Accepted
/// hints can be lost by nested userland waits, so acceptance never substitutes
/// for the service's capability-authenticated ACK.
/// Next try count when a notice is due (gap doubles 16..128 ticks).
fn due(sent:bool,last:u64,tries:u8,now:u64)->Option<u8>{
    if sent&&now.wrapping_sub(last)<(16<<tries.min(3)){return None}
    Some(if sent{tries.saturating_add(1)}else{0})
}
/// A holder the kernel has given up on runs no more and starts from nothing if it is
/// ever swapped back in: it holds nothing of this run, so its ack is not waited for.
fn gone(app:&mut App,recipient:usize){
    if !crate::service_restart::gone(app.services[recipient]){return}
    app.acked|=1<<recipient;
    crate::serial_println!("[app.service.ack] target={} task={} holder={} role={} acked={} required={} gone=1",app.target,app.task,app.services[recipient],1u8<<recipient,app.acked,REQUIRED);
}
fn notify_holder(app:&mut App,recipient:usize,now:u64,op:u64,log:bool){
    let bit=1u8<<recipient;
    if recipient<5{if app.acked&bit==0{gone(app,recipient);}if app.acked&bit!=0{return}}
    let Some(tries)=due(app.hinted&bit!=0,app.last_hint[recipient],app.tries[recipient],now)else{return};
    let holder=if recipient==5{app.pager}else{app.services[recipient]};
    let Some(pd)=crate::ipc::DOMAIN_REGISTRY.get(holder)else{return};
    // Back off full queues too; every unsuccessful attempt remains pending.
    app.tries[recipient]=tries;app.hinted|=bit;app.last_hint[recipient]=now;
    let sent=crate::ipc::notify(pd,op,[app.target as u64,app.task as u64,0]);
    // The first sends, then each doubling: a row that stays in use says which holder
    // it waits for (and whether that holder's inbox is full) without filling the log.
    if log&&(tries<3||tries.is_power_of_two()){
        crate::serial_println!("[app.exit.notice] target={} task={} holder={} detached=1 accepted={} tries={} acked={} required={} queued={}",app.target,app.task,holder,sent as u8,tries,app.acked,REQUIRED,pd.inbox.queued());
    }
}
/// Returns whether any row still has lifecycle work in flight (or the table was busy).
pub fn poll_exit_notifications()->bool{
    let Some(mut apps)=APPS.try_lock()else{return true};
    let mut busy=false;let now=crate::interrupts::TICKS.load(Ordering::Relaxed);
    for (index,app) in apps.iter_mut().enumerate(){
        if !app.ready{continue}
        busy|=tell_watchers(app,now);
        if app.rebirthing{
            busy=true;
            // Everyone has forgotten the old run: wake the coordinator to commit.
            if app.acked==REQUIRED && app.hinted&32==0{
                if let Some(pd)=crate::ipc::DOMAIN_REGISTRY.get(app.coordinator){
                    if crate::ipc::notify(pd,sex_pdx::app_lifecycle::OP_APP_REBORN,[app.target as u64,app.task as u64,0]){app.hinted|=32;}
                }
                continue;
            }
            for r in 0..5{notify_holder(app,r,now,sex_pdx::app_lifecycle::OP_APP_REBORN,false);}
            continue;
        }
        if app.retired{continue}
        let main=app.main as *mut crate::scheduler::Task;
        if !unsafe{(*main).state.snapshot().exited}{continue}
        busy=true;
        if app.reusable{crate::program_workers::end(app.target);}
        if !app.kicked{
            for holder in app.services.into_iter().chain(core::iter::once(app.pager)){
                if let Some(pd)=crate::ipc::DOMAIN_REGISTRY.get(holder){crate::scheduler::unpark_thread(pd.main_task.load(Ordering::Acquire));}
            }
            app.kicked=true;
        }
        if dead(app).is_err(){continue}
        TERMINAL[index].store(true,Ordering::Release);end_loans(app,|_,_|true);
        for r in 0..6{notify_holder(app,r,now,sex_pdx::app_lifecycle::OP_APP_EXIT,true);}
    }
    busy
}
/// Pages Denim holds for `target`'s run, or (`target` 0) for every run and the pages
/// Denim's store takes (`system_stats::packed`).
pub fn packed(target:u32)->(u64,u64){
    let Some(apps)=apps_lock!() else{return (0,0)};
    let out=apps.iter().filter(|a|a.ready&&(target==0||a.target==target)&&!a.retired).map(|a|a.out as u64).sum();
    (out,if target==0{crate::service_memory::present(sex_pdx::denim::DENIM_PD)}else{0})
}
/// Denim's view of a live run (`sex_pdx::denim`). The run must be the
/// row's current one, as for `grow`; its domain is found by target, not by caller.
fn denim_run(apps:&mut [App;MAX_APPS],target:u32)->Result<&mut App,u64>{
    let i=ready_pos(apps,target).ok_or(DENIED)?;
    let pd=crate::ipc::DOMAIN_REGISTRY.get(target).ok_or(DENIED)?;
    live(&apps[i],pd)?;if apps[i].grown==0{return Err(DENIED)}Ok(&mut apps[i])
}
/// SCAN: accessed bits of up to 64 heap pages from `first`, cleared as they are read.
/// A stale translation may keep a page looking cold for a while; that only costs a
/// fault later, never data.
pub fn denim_scan(target:u32,first:u64)->[u64;5]{
    let result=(||{
        let mut apps=apps_lock!().ok_or(RETRY)?;let app=denim_run(&mut apps,target)?;
        let first=usize::try_from(first).map_err(|_|INVALID)?;
        if first>=app.grown{return Err(INVALID)}
        let from=app.count-app.grown+first;
        let (mut seen,mut held)=(0u64,0u64);
        for (bit,page) in app.pages[from..app.count].iter().take(64).enumerate(){
            let v=leaf_of(page).fetch_and(!0x20,Ordering::AcqRel);
            if sex_pdx::denim::is_out(v){continue}
            if sex_pdx::denim::heap_data(v,app.pkey){held|=1<<bit}
            if v&0x20!=0{seen|=1<<bit}
        }
        Ok([0,seen,held,app.grown as u64|(app.task as u64)<<32,app.heap_base()])
    })();result.unwrap_or_else(|e|[e,0,0,0,0])
}
/// OUT: the page at `va` goes out. Its bytes land in `window` (a frame of Denim's own
/// memory) once no core can write the page any more, and its frame goes back.
pub fn denim_out(target:u32,va:u64,window:u64)->[u64;2]{
    let result=(||{
        let mut apps=apps_lock!().ok_or(RETRY)?;let app=denim_run(&mut apps,target)?;
        let at=app.heap_range(va,1)?;
        // A VM maps this frame (Drag): the guest's touches never mark the page used,
        // and its frame must outlive the loan. Lent pages stay.
        if crate::vmx::lent(target,frame_of(&app.pages[at])){return Err(DENIED)}
        let leaf=leaf_of(&app.pages[at]);
        let frame=take_out(&mut app.pages[at],target,app.pkey,leaf.load(Ordering::Acquire),
            |old,new|leaf.compare_exchange(old,new,Ordering::AcqRel,Ordering::Acquire).is_ok())?;
        // After this no core holds the page: the copy is the page's last contents.
        crate::smp::tlb::flush(va);
        crate::boot_memory::copy_frame(frame,window);
        crate::program_frames::give(frame);
        app.out+=1;Ok([0,app.out as u64])
    })();result.unwrap_or_else(|e|[e,0])
}
/// IN: the page at `va` comes back with `window`'s bytes, where the run's marker still
/// is. The caller resumes the faulting task, if any.
pub fn denim_in(target:u32,va:u64,window:u64)->[u64;2]{
    let result=(||{
        let mut apps=apps_lock!().ok_or(RETRY)?;let app=denim_run(&mut apps,target)?;
        let at=app.heap_range(va,1)?;
        let leaf=leaf_of(&app.pages[at]).load(Ordering::Acquire);
        if leaf!=sex_pdx::denim::out_marker(target)||app.pages[at].expected!=leaf{return Err(DENIED)}
        let frame=crate::program_frames::take().ok_or(sex_pdx::denim::FULL)?;
        crate::boot_memory::copy_frame(window,frame);
        if let Err(e)=bring_in(&mut app.pages[at],target,app.pkey,leaf,frame){crate::program_frames::give(frame);return Err(e)}
        // The leaf was not present, so no core holds a translation for it.
        grant_and_flush(target,app.pages[at]);
        app.out-=1;Ok([0,app.out as u64])
    })();result.unwrap_or_else(|e|[e,0])
}
