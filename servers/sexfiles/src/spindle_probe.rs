//! Exact live BOOT subjects; service-owned diagnostic sessions are not caps.
use sex_pdx::{app_catalog::{SPINDLE_COUNT,SPINDLE_TARGETS},reply_fence::{poll_subjects,SubjectFence},spindle_probe as w};
pub trait Backend{
 fn invoke(&mut self,caller:u32,r:w::Request)->Result<u32,u32>;
 fn generation(&mut self,caller:u32)->Result<u32,u32>{self.invoke(caller,w::Request{seq:1,kind:w::GENERATION,object:0,offset:0,a:0,b:0})}
}
#[derive(Clone,Copy)]struct Session{fence:SubjectFence<w::Request>,lease:Option<(u8,u32)>}
impl Session{const EMPTY:Self=Self{fence:SubjectFence::new(),lease:None};}
pub struct Service{sessions:[Session;SPINDLE_COUNT],cursor:usize}
impl Service{
 pub const fn new()->Self{Self{sessions:[Session::EMPTY;SPINDLE_COUNT],cursor:0}}
 fn index(caller:u32)->Option<usize>{SPINDLE_TARGETS.iter().position(|target|*target==caller)}
 pub fn retire(&mut self,caller:u32){if let Some(i)=Self::index(caller){let s=&mut self.sessions[i];s.fence.retire();s.lease=None;sex_pdx::serial_record!("[files.probe.retire] target={} lease=0 pending=0 terminal=1",caller);}}
 pub fn pending(&self)->bool{self.sessions.iter().any(|s|s.fence.pending.is_some())}
 /// Two bounded reply attempts; Full retains the exact per-subject receipt.
 pub fn poll(&mut self,send:impl FnMut(u32,u64)->u64){
  poll_subjects(&mut self.cursor,&mut self.sessions,&SPINDLE_TARGETS,2,|s|&mut s.fence.pending,send);
 }
 fn execute(s:&mut Session,caller:u32,r:w::Request,b:&mut impl Backend)->Result<u32,u32>{
  if r.kind==w::ABORT{if r.object!=0||r.offset!=0||r.a!=0||r.b!=0{return Err(w::INVALID)}s.lease=None;return Ok(0)}
  if r.kind==w::END{if r.offset!=0||r.a!=0||r.b!=0||s.lease.map(|v|v.0)!=Some(r.object){return Err(w::DENIED)}s.lease=None;return Ok(0)}
  if matches!(r.kind,w::READ|w::WRITE|w::TRUNCATE|w::SYNC){
   let Some((id,generation))=s.lease else{return Err(w::DENIED)};
   if r.object!=id||b.generation(caller)?!=generation{return Err(w::STALE)}
   let result=b.invoke(caller,r)?;s.lease=Some((id,b.generation(caller)?));return Ok(result)
  }
  if s.lease.is_some(){return Err(w::BUSY)}
  let result=b.invoke(caller,r)?;
  if matches!(r.kind,w::BEGIN|w::CREATE|w::DELETE|w::RENAME){
   let id=if r.kind==w::CREATE{u8::try_from(result).map_err(|_|w::INVALID)?}else{r.object};
   s.lease=Some((id,b.generation(caller)?));
   if r.kind==w::BEGIN{sex_pdx::serial_record!("[files.probe.bound] target={} object={} generation={}",caller,id,s.lease.unwrap().1);}
  }Ok(result)
 }
 pub fn handle(&mut self,caller:u32,live:bool,r:w::Request,b:&mut impl Backend)->Option<u64>{
  let Some(i)=Self::index(caller)else{return Some(w::reply(r.seq,Err(w::DENIED)))};
  let s=&mut self.sessions[i];if s.fence.dead||!live{return Some(w::reply(r.seq,Err(w::DENIED)))}
  let fresh_abort=r.kind==w::ABORT&&r.object==0&&r.offset==0&&r.a==0&&r.b==0;
  if !s.fence.check_pending(r.seq,fresh_abort,|q|q.seq){return None}
  let result=if let Some(old)=s.fence.last{if r==old{s.fence.receipt}else if r.seq<=old.seq{w::reply(r.seq,Err(w::STALE))}else{w::reply(r.seq,Self::execute(s,caller,r,b))}}else{w::reply(r.seq,Self::execute(s,caller,r,b))};
  s.fence.record(r,r.seq,result,|q|q.seq);None
 }
}
