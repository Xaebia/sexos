// SPDX-License-Identifier: GPL-3.0-only
//! Six fair retained immutable-policy query fences. The caller must attest live
//! exact incarnation before entry and before delivery. No transport is granted.
use sex_pdx::reply_fence::{Admit, ReplayOutbox};
use sex_pdx::trust_policy::{self as a,Request};
use sex_pdx::trust_source::{self as source,Identity,Info};
const OWNERS:usize=6;
pub struct Machine {outbox:ReplayOutbox<Identity,Request,OWNERS>}
impl Machine {
    pub const fn new()->Self {Self {outbox:ReplayOutbox::new()}}
    pub fn pending_reply(&self)->Option<(Identity,u64)>{self.outbox.pending_reply()}
    pub fn reply_accepted(&mut self){self.outbox.reply_accepted()}
    pub fn reply_deferred(&mut self){self.outbox.reply_deferred()}
    fn respond(&mut self,i:usize,owner:Identity,r:Request,result:Result<u32,u32>)->bool {
        let word=match result {Ok(v)=>a::reply(r.seq,v),Err(e)=>a::error(r.seq,e)};
        self.outbox.respond(i,owner,r,r.seq,word,|q|q.seq);
        true
    }
    /// Reserve retained capacity before querying the held source. Duplicates
    /// coalesce; older sequences never query; a full service never evicts fences.
    pub fn handle(&mut self,owner:Identity,r:Request,provider:impl FnOnce()->Result<Info,u64>)->bool {
        if !owner.valid()||!r.valid(){return false;}
        let i=match self.outbox.admit(owner,&r,r.seq,|q|q.seq){
            Admit::Full=>return false,
            Admit::PendingDup(_)=>return true,
            Admit::CachedDup(i)=>{self.outbox.replay_cached(i);return true;}
            Admit::Stale(i)=>return self.respond(i,owner,r,Err(a::STALE)),
            Admit::Fresh(i)=>i,
        };
        let result=match provider(){
            Ok(info) if !info.valid()=>Err(a::INVALID),
            Ok(info) if info.consumer!=owner=>Err(a::DENIED),
            Ok(info)=>Ok(info.profile),
            Err(source::DENIED)=>Err(a::DENIED),Err(source::UNAVAILABLE)=>Err(a::OFFLINE),Err(_)=>Err(a::INVALID),
        };
        self.respond(i,owner,r,result)
    }
    /// Remove only this exact incarnation, before the service cleanup ACK.
    pub fn retire(&mut self,owner:Identity)->bool {self.outbox.retire(owner)}
}
