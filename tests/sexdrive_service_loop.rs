//! Production dispatch and initial fill; model only IPC transport and device effects.
#![allow(dead_code,unused_variables,static_mut_refs)]
extern crate self as sex_pdx;
use std::sync::{Mutex,mpsc};
#[macro_export]macro_rules! serial_record{($($t:tt)*)=>{}}
macro_rules! serial_println{($($t:tt)*)=>{}}
include!(env!("SEXDRIVE_SERVICE_ABI_SOURCE"));
pub mod power{pub const OP_DEVICE_SLEEP:u64=0x50F3;pub fn device_sleep_caller_allowed(caller_pd:u32)->bool{caller_pd==0}}
pub mod fs{pub const BLOCK_READ_DEVICE_RUNS:u64=10;pub const BLOCK_SECOND:u64=16;pub const BLOCK_SECOND_READ:u64=17;pub const BLOCK_SECOND_READ_RUNS:u64=18;}
const SLOT_NVME_HOST:u64=0;const NVME_LBA_BYTES:u64=BLOCK_SECTOR_SIZE;const WRITE_PROOF_LBA:u64=2047;
#[derive(Clone,Copy)]struct RegionView{virtual_address:u64}
const READ:u8=1;const WRITE:u8=2;
#[derive(Clone,Copy)]struct Message{type_id:u64,caller_pd:u32,arg0:u64,arg1:u64,arg2:u64}
struct NvmeState{ready:bool,next_cid:u16,sq_tail:u32,cq_head:u32,cq_phase:u32,sleeping:bool}
static mut NVME_IO_STATE:NvmeState=NvmeState{ready:true,next_cid:1,sq_tail:0,cq_head:0,cq_phase:1,sleeping:false};
#[derive(Default)]struct Effects{replies:Vec<(u32,u64)>,device:Vec<(u64,u64,u64)>,admin_cmds:Vec<(u32,u32,u32)>,fail_next_read:bool}
static EFFECTS:Mutex<Effects>=Mutex::new(Effects{replies:Vec::new(),device:Vec::new(),admin_cmds:Vec::new(),fail_next_read:false});
static INBOX:Mutex<Option<mpsc::Receiver<Message>>>=Mutex::new(None);
static TEST_LOCK:Mutex<()>=Mutex::new(());
fn hot_log()->bool{false}
fn pdx_listen_raw(slot:u64)->Message{assert_eq!(slot,0);INBOX.lock().unwrap().as_ref().unwrap().recv().unwrap()}
fn pdx_reply(caller:u32,value:u64){EFFECTS.lock().unwrap().replies.push((caller,value));}
// Reply-and-receive (syscall 103) double: the reply lands, nothing waits, so the next turn listens.
type PdxMessage=Message;
mod raid{
 use super::{fs,EFFECTS};
 pub fn second_drive(bring_up:bool)->u64{if bring_up{4096}else{1}}
 pub fn second_drive_read_runs(_:usize,_:&dyn Fn(usize)->(u64,u64),_:u64,_:u64)->u64{0}
 pub fn second_drive_read(offset:u64,size:u64,va:u64)->u64{assert_eq!(va,core::ptr::addr_of!(super::HOST_BLOCK_BUF) as u64);EFFECTS.lock().unwrap().device.push((fs::BLOCK_SECOND_READ,offset,size));0}
 pub fn second_asleep(){}
}
mod ipc_recv{pub(crate) fn pdx_reply_recv(caller:u32,value:u64)->Result<Option<super::Message>,()>{super::pdx_reply(caller,value);Ok(None)}}
pub struct MemoryRegionInfo{pub peer_pd:Option<u32>}
pub fn memory_region_info(slot:u64)->Result<MemoryRegionInfo,u64>{
 if slot==SLOT_BLOCK_BUFFER{Ok(MemoryRegionInfo{peer_pd:Some(27)})}else{Err(1)}
}
static mut HOST_BLOCK_BUF:[u8;4096]=[0;4096];
fn block_buffer_view(caller:u32,slot:u64,size:u64,_rights:u8)->Option<RegionView>{
 if caller==27&&slot==17&&size>0&&size<=BLOCK_MAX_RUN{Some(RegionView{virtual_address:core::ptr::addr_of_mut!(HOST_BLOCK_BUF) as u64})}else{None}
}
mod sdhci{
 pub use super::sdhci_prod::{sd_block_caller_allowed,SdhciError};
 pub fn status_word()->u64{super::EFFECTS.lock().unwrap().device.push((super::BLOCK_SD_STATUS,0,0));1}
 pub fn read(offset:u64,buf:&mut [u8])->Result<(),SdhciError>{super::EFFECTS.lock().unwrap().device.push((super::BLOCK_SD_READ,offset,buf.len() as u64));Ok(())}
 pub fn write(offset:u64,buf:&mut [u8])->Result<(),SdhciError>{super::EFFECTS.lock().unwrap().device.push((super::BLOCK_SD_WRITE,offset,buf.len() as u64));Ok(())}
 pub fn sync()->Result<(),SdhciError>{super::EFFECTS.lock().unwrap().device.push((super::BLOCK_SD_SYNC,0,0));Ok(())}
 pub fn eject()->Result<(),SdhciError>{super::EFFECTS.lock().unwrap().device.push((super::BLOCK_SD_EJECT,0,0));Ok(())}
}
fn typed_read_handoff(offset:u64,size:u64,_slot:u64,_view:Option<RegionView>)->u64{
 if !unsafe{NVME_IO_STATE.ready}{return BLOCK_ERR_NO_DEVICE}
 let mut e=EFFECTS.lock().unwrap();e.device.push((BLOCK_READ,offset,size));
 if e.fail_next_read{e.fail_next_read=false;unsafe{NVME_IO_STATE.ready=false;}return BLOCK_ERR_NO_DEVICE}0
}
const PAGE_SIZE:u64=4096;
// Files' direct read: the drive writes to a device address Files lent it.
fn device_read(offset:u64,size:u64,address:u64)->u64{EFFECTS.lock().unwrap().device.push((BLOCK_READ_DEVICE,offset,size));0}
// A direct read of a file in pieces: the run count and total bytes; the list is in the block buffer.
fn device_read_runs(caller:u32,runs:u64,size:u64,address:u64)->u64{EFFECTS.lock().unwrap().device.push((fs::BLOCK_READ_DEVICE_RUNS,runs,size));0}
fn with_runs(_:u32,_:u64,_:u64,_:u64,_:impl FnOnce(usize,&dyn Fn(usize)->(u64,u64))->u64)->u64{panic!("no run lists in these tests")}
fn write_guard_allows(offset:u64,size:u64,slot:u64)->bool{slot==17&&size==512&&offset==400*512}
fn nvme_write_one_block(offset:u64,size:u64,_src:u64)->u64{EFFECTS.lock().unwrap().device.push((BLOCK_WRITE,offset,size));0}
fn nvme_write_readback_proof(_:u64,_:u64,_:u64)->u64{panic!("not a proof request")}
fn nvme_flush()->u64{EFFECTS.lock().unwrap().device.push((BLOCK_SYNC,0,0));0}
fn device_sectors()->u64{2048}
fn layout_word()->u64{
    let kind:u8=match unsafe{LENS}{Lens::Locked{..}=>4,Lens::Store{..}=>2,Lens::Whole=>1,Lens::Foreign(_)=>3,Lens::Unknown=>0};
    gate_meta::pack_layout(kind,2048)
}
#[path="../apps/sexdrive/src/gate_meta.rs"]mod gate_meta;
fn publish_block_meta(){gate_meta::publish(device_sectors(),layout_word(),powered_down());}
fn serving_ahci()->bool{false}
fn serving_virtio()->bool{false}
fn disk_sectors()->u64{2048}
static POWERED_DOWN:std::sync::atomic::AtomicBool=std::sync::atomic::AtomicBool::new(false);
fn powered_down()->bool{POWERED_DOWN.load(std::sync::atomic::Ordering::SeqCst)}
fn block_shutdown()->u64{EFFECTS.lock().unwrap().device.push((BLOCK_SHUTDOWN,0,0));POWERED_DOWN.store(true,std::sync::atomic::Ordering::SeqCst);publish_block_meta();0}
// Device sleep (S3/s2idle): the real controller_ready rules; device effects are no-ops, no NVMe
// sleep context is captured, so a wake without one acks failure.
use std::sync::atomic::Ordering;
#[path="../apps/sexdrive/src/controller_ready.rs"]mod controller_ready;
mod apst{pub const FID_APST:u32=0x0C;pub const FID_NUM_QUEUES:u32=0x07;}
mod ahci{pub fn is_sleeping()->bool{false}pub fn sleep(_:bool)->bool{true}}
pub mod device{pub const D0:u64=0;pub const D3HOT:u64=3;
 pub fn sleep_ack(_:bool,_:u64)->Result<(),u64>{Ok(())}pub fn set_power(_:u64,_:u64)->Result<u64,u64>{Ok(0)}
 pub fn irq_mask(_:u64,_:u64)->Result<(),u64>{Ok(())}pub fn irq_unmask(_:u64,_:u64)->Result<(),u64>{Ok(())}}
pub mod pci_command{pub const NIC_BITS:u16=0x6;}
pub fn device_command(_:u64,_:u64,_:u64)->u64{0}
pub fn get_ticks()->u64{0}
pub fn sys_yield(){}
static NVME_IRQ:std::sync::atomic::AtomicBool=std::sync::atomic::AtomicBool::new(false);
static NVME_RTD3E_US:std::sync::atomic::AtomicU32=std::sync::atomic::AtomicU32::new(0);
#[derive(Clone,Copy)]struct NvmeSleepCtx{map_va:u64,asq_phys:u64,acq_phys:u64,asq_va:u64,acq_va:u64,io_sq_phys:u64,io_cq_phys:u64,io_sq_va:u64,io_cq_va:u64,q_entries:u32,io_entries:u32,cq0hdbl:u64,cq_ien:u32,cap_to:u32,apst_phys:u64,sleep_ps:Option<u8>,admin_sq_tail:u32,admin_cq_head:u32,admin_cq_phase:u32}
static mut NVME_SLEEP_CTX:Option<NvmeSleepCtx>=None;
fn nvme_sleep_submit_admin(_:&NvmeSleepCtx,sq:&mut u32,cq:&mut u32,ph:&mut u32,_:u16,opc:u32,_:u64,cdw10:u32,cdw11:u32)->bool{
 *sq+=1;*cq+=1;*ph^=1;EFFECTS.lock().unwrap().admin_cmds.push((opc,cdw10,cdw11));true
}
include!(env!("SEXDRIVE_SERVICE_SOURCE"));
fn setup()->mpsc::Sender<Message>{
 *EFFECTS.lock().unwrap()=Effects::default();unsafe{NVME_IO_STATE.ready=true;NVME_IO_STATE.sleeping=false;NVME_SLEEP_CTX=None;}POWERED_DOWN.store(false,std::sync::atomic::Ordering::SeqCst);
 let (tx,rx)=mpsc::channel();*INBOX.lock().unwrap()=Some(rx);tx
}
fn msg(op:u64)->Message{Message{type_id:op,caller_pd:27,arg0:400*512,arg1:512,arg2:17}}
#[test]fn idle_service_waits_then_handles_a_real_queued_request(){
 let _guard=TEST_LOCK.lock().unwrap();let tx=setup();let(start_tx,start_rx)=mpsc::channel();
 let worker=std::thread::spawn(move||{start_tx.send(()).unwrap();service_next_request(&mut None);});start_rx.recv().unwrap();
 assert!(EFFECTS.lock().unwrap().device.is_empty());assert!(EFFECTS.lock().unwrap().replies.is_empty());
 tx.send(msg(BLOCK_READ)).unwrap();worker.join().unwrap();
 assert_eq!(EFFECTS.lock().unwrap().replies,[(27,0)]);
}
#[test]fn queued_read_write_flush_and_unknown_request_complete_without_demo_work(){
 let _guard=TEST_LOCK.lock().unwrap();let tx=setup();
 for op in [BLOCK_READ,BLOCK_WRITE,BLOCK_SYNC,99]{tx.send(msg(op)).unwrap();}
 for _ in 0..4{service_next_request(&mut None);}
 let e=EFFECTS.lock().unwrap();assert_eq!(e.device,[(BLOCK_READ,400*512,512),(BLOCK_WRITE,400*512,512),(BLOCK_SYNC,0,0)]);
 assert_eq!(e.replies,[(27,0),(27,0),(27,0),(27,BLOCK_ERR_BAD_CMD)]);
}
#[test]fn the_second_drive_is_found_then_read_and_only_by_the_buffers_peer(){
 let _guard=TEST_LOCK.lock().unwrap();let tx=setup();
 for m in [Message{arg0:0,..msg(fs::BLOCK_SECOND)},Message{arg0:1,..msg(fs::BLOCK_SECOND)},msg(fs::BLOCK_SECOND_READ),Message{caller_pd:9,..msg(fs::BLOCK_SECOND_READ)},Message{arg0:1,..msg(fs::BLOCK_SECOND_READ)}]{tx.send(m).unwrap();service_next_request(&mut None);}
 let e=EFFECTS.lock().unwrap();assert_eq!(e.device,[(fs::BLOCK_SECOND_READ,400*512,512)]);
 assert_eq!(e.replies,[(27,1),(27,4096),(27,0),(9,BLOCK_ERR_NO_DEVICE),(27,BLOCK_ERR_BAD_LEN)]);
}
#[test]fn a_run_list_read_reaches_the_driver_whole(){
 let _guard=TEST_LOCK.lock().unwrap();let tx=setup();
 tx.send(Message{type_id:fs::BLOCK_READ_DEVICE_RUNS,caller_pd:27,arg0:3,arg1:12*4096,arg2:0x4000_0000}).unwrap();
 service_next_request(&mut None);
 let e=EFFECTS.lock().unwrap();assert_eq!(e.device,[(fs::BLOCK_READ_DEVICE_RUNS,3,12*4096)]);assert_eq!(e.replies,[(27,0)]);
}
#[test]fn real_read_opcode_is_not_mistaken_for_a_scalar_receipt_kind(){
 let _guard=TEST_LOCK.lock().unwrap();let tx=setup();assert_eq!(BLOCK_READ,1);
 tx.send(Message{caller_pd:3,arg1:0,arg2:0,..msg(1)}).unwrap();tx.send(msg(BLOCK_READ)).unwrap();
 service_next_request(&mut None);service_next_request(&mut None);assert_eq!(EFFECTS.lock().unwrap().replies,[(3,BLOCK_ERR_BAD_LEN),(27,0)]);
}
#[test]fn failed_read_keeps_service_alive_and_next_request_sees_stopped_device(){
 let _guard=TEST_LOCK.lock().unwrap();let tx=setup();EFFECTS.lock().unwrap().fail_next_read=true;
 tx.send(msg(BLOCK_READ)).unwrap();tx.send(msg(BLOCK_READ)).unwrap();service_next_request(&mut None);service_next_request(&mut None);
 let e=EFFECTS.lock().unwrap();assert_eq!(e.device.len(),1);assert_eq!(e.replies,[(27,BLOCK_ERR_NO_DEVICE),(27,BLOCK_ERR_NO_DEVICE)]);
}
#[test]fn peer_slot_and_length_rejections_never_reach_device(){
 let _guard=TEST_LOCK.lock().unwrap();let tx=setup();
 for m in [Message{caller_pd:9,..msg(BLOCK_READ)},Message{arg2:99,..msg(BLOCK_WRITE)},Message{arg1:BLOCK_MAX_RUN+512,..msg(BLOCK_READ)},Message{arg0:1,..msg(BLOCK_READ)}]{tx.send(m).unwrap();service_next_request(&mut None);}
 let e=EFFECTS.lock().unwrap();assert!(e.device.is_empty());assert_eq!(e.replies,[(9,BLOCK_ERR_NO_DEVICE),(27,BLOCK_ERR_NO_DEVICE),(27,BLOCK_ERR_BAD_LEN),(27,BLOCK_ERR_BAD_LEN)]);
}
#[test]fn initial_frame_fills_only_the_boot_buffer_before_publication(){
 let _guard=TEST_LOCK.lock().unwrap();let n=1024*768;let mut storage=vec![0xdeadbeefu32;n+2];fill_initial_frame(unsafe{storage.as_mut_ptr().add(1)}as u64);
 assert_eq!(storage[0],0xdeadbeef);assert_eq!(storage[n+1],0xdeadbeef);assert_eq!(storage[1],1);assert_eq!(storage[n],(1023^767)+1);
 assert!(!storage[1..=n].contains(&0xdeadbeef));
}
#[test]fn shutdown_powers_the_disk_down_and_later_io_is_refused(){
 let _guard=TEST_LOCK.lock().unwrap();let tx=setup();
 for op in [BLOCK_SHUTDOWN,BLOCK_WRITE,BLOCK_SYNC,BLOCK_CAPACITY,BLOCK_SHUTDOWN]{let m=if op==BLOCK_WRITE{msg(op)}else{Message{arg0:0,arg1:0,arg2:0,..msg(op)}};tx.send(m).unwrap();service_next_request(&mut None);}
 let e=EFFECTS.lock().unwrap();assert_eq!(e.device,[(BLOCK_SHUTDOWN,0,0)]);
 assert_eq!(e.replies,[(27,0),(27,BLOCK_ERR_NO_DEVICE),(27,BLOCK_ERR_NO_DEVICE),(27,2048),(27,BLOCK_ERR_NO_DEVICE)]);
}
#[test]fn kernel_sleep_notice_flushes_without_a_reply(){
 let _guard=TEST_LOCK.lock().unwrap();let tx=setup();
 tx.send(Message{type_id:power::OP_DEVICE_SLEEP,caller_pd:0,arg0:1,arg1:0,arg2:0}).unwrap();service_next_request(&mut None);
 assert_eq!(EFFECTS.lock().unwrap().device,[(BLOCK_SYNC,0,0)]);assert!(EFFECTS.lock().unwrap().replies.is_empty());
 tx.send(Message{type_id:power::OP_DEVICE_SLEEP,caller_pd:0,arg0:0,arg1:0,arg2:0}).unwrap();service_next_request(&mut None);
 assert_eq!(EFFECTS.lock().unwrap().device.len(),1);assert!(EFFECTS.lock().unwrap().replies.is_empty());
}
#[test]fn nvme_sleep_submits_set_features_power_state_before_shutdown(){
 let _guard=TEST_LOCK.lock().unwrap();let tx=setup();
 let mut mmio=[0u32;16];mmio[0x14/4]=1;mmio[0x1C/4]=controller_ready::SHST_COMPLETE;
 unsafe{NVME_SLEEP_CTX=Some(NvmeSleepCtx{map_va:mmio.as_mut_ptr() as u64,asq_phys:0,acq_phys:0,asq_va:0,acq_va:0,io_sq_phys:0,io_cq_phys:0,io_sq_va:0,io_cq_va:0,q_entries:16,io_entries:16,cq0hdbl:0x1004,cq_ien:0,cap_to:1,apst_phys:0,sleep_ps:Some(3),admin_sq_tail:2,admin_cq_head:2,admin_cq_phase:1});}
 tx.send(Message{type_id:power::OP_DEVICE_SLEEP,caller_pd:0,arg0:1,arg1:0,arg2:0}).unwrap();service_next_request(&mut None);
 let e=EFFECTS.lock().unwrap();
 assert_eq!(e.admin_cmds,[(0x09,0x02,3)]);
 assert_eq!((mmio[0x14/4]>>14)&3,1);
 drop(e);
 unsafe{NVME_SLEEP_CTX=None;NVME_IO_STATE.sleeping=false;NVME_IO_STATE.ready=true;}
}
#[test]fn sd_block_ops_enforce_sexfiles_peer_only_and_dispatch(){
 let _guard=TEST_LOCK.lock().unwrap();let tx=setup();
 for op in [BLOCK_SD_STATUS,BLOCK_SD_READ,BLOCK_SD_WRITE,BLOCK_SD_SYNC,BLOCK_SD_EJECT]{
  tx.send(Message{caller_pd:9,..msg(op)}).unwrap();
  service_next_request(&mut None);
 }
 {
  let e=EFFECTS.lock().unwrap();
  assert!(e.device.is_empty());
  assert_eq!(e.replies,[(9,BLOCK_ERR_NO_DEVICE);5]);
 }
 *EFFECTS.lock().unwrap()=Effects::default();
 for op in [BLOCK_SD_STATUS,BLOCK_SD_READ,BLOCK_SD_WRITE,BLOCK_SD_SYNC,BLOCK_SD_EJECT]{
  tx.send(msg(op)).unwrap();
  service_next_request(&mut None);
 }
 let e=EFFECTS.lock().unwrap();
 assert_eq!(e.device,[
  (BLOCK_SD_STATUS,0,0),
  (BLOCK_SD_READ,400*512,512),
  (BLOCK_SD_WRITE,400*512,512),
  (BLOCK_SD_SYNC,0,0),
  (BLOCK_SD_EJECT,0,0),
 ]);
 assert_eq!(e.replies,[(27,1),(27,BLOCK_OK),(27,BLOCK_OK),(27,BLOCK_OK),(27,BLOCK_OK)]);
}
#[test]fn nvme_path_is_byte_identical_across_sd_ops_and_eject(){
 let _guard=TEST_LOCK.lock().unwrap();
 unsafe{
  for(idx,b) in HOST_BLOCK_BUF.iter_mut().enumerate(){*b=(idx as u8).wrapping_mul(17)^0x3C;}
 }
 // Baseline NVMe path (capacity, read, write, sync) before any SDHCI ops.
 let tx=setup();
 for m in [
  Message{arg0:0,arg1:0,arg2:0,..msg(BLOCK_CAPACITY)},
  msg(BLOCK_READ),
  msg(BLOCK_WRITE),
  Message{arg0:0,arg1:0,arg2:0,..msg(BLOCK_SYNC)},
 ]{
  tx.send(m).unwrap();
  service_next_request(&mut None);
 }
 let baseline_replies;
 let baseline_device;
 let baseline_buf=unsafe{HOST_BLOCK_BUF};
 {
  let e=EFFECTS.lock().unwrap();
  baseline_replies=e.replies.clone();
  baseline_device=e.device.clone();
 }
 assert_eq!(baseline_replies,[(27,2048),(27,0),(27,0),(27,0)]);
 assert_eq!(baseline_device,[(BLOCK_READ,400*512,512),(BLOCK_WRITE,400*512,512),(BLOCK_SYNC,0,0)]);

 // Exercise SDHCI reads/writes/sync/eject and rejected unauthorized callers in between.
 let tx=setup();
 for m in [
  Message{caller_pd:9,..msg(BLOCK_SD_WRITE)},
  msg(BLOCK_SD_STATUS),
  msg(BLOCK_SD_READ),
  msg(BLOCK_SD_WRITE),
  msg(BLOCK_SD_SYNC),
  msg(BLOCK_SD_EJECT),
 ]{
  tx.send(m).unwrap();
  service_next_request(&mut None);
 }

 // Re-run the exact same NVMe sequence and verify byte-identical replies, device ops, and buffer bytes.
 let tx=setup();
 for m in [
  Message{arg0:0,arg1:0,arg2:0,..msg(BLOCK_CAPACITY)},
  msg(BLOCK_READ),
  msg(BLOCK_WRITE),
  Message{arg0:0,arg1:0,arg2:0,..msg(BLOCK_SYNC)},
 ]{
  tx.send(m).unwrap();
  service_next_request(&mut None);
 }
 let e=EFFECTS.lock().unwrap();
 assert_eq!(e.replies,baseline_replies);
 assert_eq!(e.device,baseline_device);
 assert_eq!(unsafe{HOST_BLOCK_BUF},baseline_buf);
}
#[test]fn gate_meta_tracks_raw_write_lock_and_shutdown(){
 let _guard=TEST_LOCK.lock().unwrap();let tx=setup();
 unsafe{LENS=Lens::Store{base:64,sectors:1024};}
 publish_block_meta();
 assert_eq!(gate_meta::block_meta_entry(BLOCK_CAPACITY,0,0,0),2048);
 assert_eq!(gate_meta::block_meta_entry(BLOCK_LAYOUT,0,0,0),gate_meta::pack_layout(2,2048));
 // BLOCK_RAW_WRITE over partition table (LBA 0) locks LENS and republishes gate_meta before reply.
 tx.send(Message{arg0:0,arg1:512,arg2:17,..msg(BLOCK_RAW_WRITE)}).unwrap();
 service_next_request(&mut None);
 assert_eq!(gate_meta::block_meta_entry(BLOCK_LAYOUT,0,0,0),gate_meta::pack_layout(4,2048));
 assert_eq!(gate_meta::block_meta_entry(BLOCK_CAPACITY,0,0,0),2048);
 // BLOCK_SHUTDOWN sets powered_down=true: BLOCK_LAYOUT returns BLOCK_ERR_NO_DEVICE while BLOCK_CAPACITY stays valid.
 tx.send(Message{arg0:0,arg1:0,arg2:0,..msg(BLOCK_SHUTDOWN)}).unwrap();
 service_next_request(&mut None);
 assert_eq!(gate_meta::block_meta_entry(BLOCK_LAYOUT,0,0,0),BLOCK_ERR_NO_DEVICE);
 assert_eq!(gate_meta::block_meta_entry(BLOCK_CAPACITY,0,0,0),2048);
}
