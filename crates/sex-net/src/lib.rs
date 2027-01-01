// SPDX-License-Identifier: GPL-3.0-only
//! Private bounded protocol state. No authority, host I/O, mappings or Unix ABI.
#![no_std]
extern crate alloc;

#[cfg(test)] extern crate std;

use smoltcp::{iface::{Config as InterfaceConfig,Interface,SocketHandle,SocketSet},
    phy::{self,Device,DeviceCapabilities,Medium},socket::{dhcpv4,tcp,udp},
    time::{Duration,Instant},wire::{EthernetAddress,HardwareAddress,IpAddress,IpCidr,IpListenEndpoint,Ipv4Address,Ipv6Address}};
pub use smoltcp::socket::tcp::State;
pub use smoltcp::iface::SocketStorage as Storage;
pub use smoltcp::socket::udp::PacketMetadata as DnsMetadata;
pub mod dns_wire;
pub mod v6config;
pub mod dns_secure;
pub mod firewall;
pub mod tcp_options;
pub mod congestion;
pub mod datapath;
pub const MAX_FRAME:usize=1514;
pub const ADAPTER_MAX_BURST:usize=64;
pub const ADAPTER_OPEN_BURST:usize=16;
pub const FLOW_BYTES:usize=4096;
pub const TURN_BYTES:usize=256;
pub const NEIGHBOR_CAPACITY:usize=8;
pub const ROUTE_CAPACITY:usize=2;
const _:()=assert!(smoltcp::config::IFACE_NEIGHBOR_CACHE_COUNT==NEIGHBOR_CAPACITY);
const _:()=assert!(smoltcp::config::IFACE_MAX_ROUTE_COUNT==ROUTE_CAPACITY);
// Historical fixture aliases only. Runtime engines/classifiers use their
// validated copied BOOT configuration, never these baseline constants.
pub const LOCAL:[u8;4]=sex_net_config::Config::CONTROLLED.local;
pub const PORT:u16=sex_net_config::Config::CONTROLLED.listen_port;
pub const CLIENT_BASE:u16=sex_net_config::Config::CONTROLLED.source_base;
pub const CLIENT_REMOTE_PORT:u16=sex_net_config::Config::CONTROLLED.http_port;
pub const DNS_BYTES:usize=512;
pub const DNS_REMOTE_PORT:u16=sex_net_config::Config::CONTROLLED.dns_port;
const BASIS:u64=0xcbf29ce484222325;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]pub enum Error{Config,Mac,Clock,Busy,Length,Stopped,Protocol}
#[derive(Clone,Copy)]
pub struct Frame{pub length:usize,pub bytes:[u8;MAX_FRAME]}
impl Frame{
 fn empty()->Self{Self{length:0,bytes:[0;MAX_FRAME]}}
 /// Trusted stack output classification, not caller-supplied authority. Unique
 /// finite source ports retain old job identity even after socket cancellation.
 pub fn client_ticket(&self,config:&sex_net_config::Config)->Option<u32>{
  if !config.valid(){return None;}
  let b=self.bytes.get(..self.length)?;
  if b.len()<54||b[12..14]!=[8,0]||b[14]>>4!=4||b[23]!=6||b[26..30]!=config.local{return None;}
  let header=(b[14]&15)as usize*4;
  if header<20||b.len()<14+header+20{return None;}
  let port=u16::from_be_bytes([b[14+header],b[15+header]]);
  if port>config.source_base{Some((port-config.source_base)as u32)}else{None}
 }
 /// UDP and TCP port namespaces are distinct. This trusted stack-output tag
 /// retains the old DNS job ticket after the UDP socket is aborted or rebound.
 pub fn dns_ticket(&self,config:&sex_net_config::Config)->Option<u32>{
  if !config.valid(){return None;}
  let b=self.bytes.get(..self.length)?;
  if b.len()<42||b[12..14]!=[8,0]||b[14]>>4!=4||b[23]!=17||b[26..30]!=config.local{return None;}
  let header=(b[14]&15)as usize*4;
  if header<20||b.len()<14+header+8{return None;}
  let port=u16::from_be_bytes([b[14+header],b[15+header]]);
  if port>config.source_base{Some((port-config.source_base)as u32)}else{None}
 }
}
struct FrameQueue{
    /// Pre-allocated reusable frame slots; never zero-reinitialized per packet.
    slots:alloc::vec::Vec<Frame>,
    /// FIFO queue of active slot indices into `slots`.
    live:alloc::collections::VecDeque<u16>,
    /// Pool of available slot indices into `slots`.
    free:alloc::vec::Vec<u16>,
}
impl FrameQueue{
    fn with_capacity(cap:usize)->Self{
        let mut slots=alloc::vec::Vec::with_capacity(cap);
        let mut free=alloc::vec::Vec::with_capacity(cap);
        for i in 0..cap{slots.push(Frame::empty());free.push(i as u16);}
        Self{slots,live:alloc::collections::VecDeque::with_capacity(cap),free}
    }
    fn ensure_capacity(&mut self,cap:usize){
        let cur=self.slots.len();
        if cap>cur{
            self.slots.reserve(cap-cur);
            self.free.reserve(cap-cur);
            for i in cur..cap{self.slots.push(Frame::empty());self.free.push(i as u16);}
        }
        if self.live.capacity()<cap{self.live.reserve(cap-self.live.len());}
    }
    #[inline]fn len(&self)->usize{self.live.len()}
    #[inline]fn is_empty(&self)->bool{self.live.is_empty()}
    #[inline]fn push_slot_mut(&mut self)->Option<&mut Frame>{
        let idx=self.free.pop()?;
        self.live.push_back(idx);
        Some(&mut self.slots[idx as usize])
    }
    #[inline]fn pop_index(&mut self)->Option<usize>{
        let idx=self.live.pop_front()?;
        self.free.push(idx);
        Some(idx as usize)
    }
    #[inline]fn peek_at(&self,pos:usize)->Option<&Frame>{
        self.live.get(pos).map(|&idx|&self.slots[idx as usize])
    }
    fn clear(&mut self){
        while let Some(idx)=self.live.pop_front(){self.free.push(idx);}
    }
}
struct Adapter{rx:FrameQueue,tx:FrameQueue,capacity:usize,
    /// Times the stack could not take a received frame because the TX queue was full (diagnostics).
    rx_held:u64,
    /// Diagnostics for `[net.engine]`: frames into and out of the stack, and the deepest
    /// each queue got since the last report.
    rx_in:u64,tx_out:u64,rx_peak:usize,tx_peak:usize}
impl Adapter{
    fn new(capacity:usize)->Self{
        let cap=capacity.clamp(1,ADAPTER_MAX_BURST);
        Self{rx:FrameQueue::with_capacity(cap),tx:FrameQueue::with_capacity(cap*2),capacity:cap,rx_held:0,rx_in:0,tx_out:0,rx_peak:0,tx_peak:0}
    }
    fn capacity(&self)->usize{self.capacity}
    fn set_capacity(&mut self,capacity:usize){
        let cap=capacity.clamp(1,ADAPTER_MAX_BURST);
        self.capacity=cap;
        self.rx.ensure_capacity(cap);
        self.tx.ensure_capacity(cap*2);
    }
    fn rx_len(&self)->usize{self.rx.len()}
    fn tx_len(&self)->usize{self.tx.len()}
    fn rx_is_full(&self)->bool{self.rx.len()>=self.capacity}
    fn tx_is_full(&self)->bool{self.tx.len()>=self.capacity}
    fn push_rx_bytes(&mut self,bytes:&[u8])->Result<(),Error>{
        if self.rx_is_full(){return Err(Error::Busy);}
        let slot=self.rx.push_slot_mut().ok_or(Error::Busy)?;
        slot.length=bytes.len();
        slot.bytes[..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
    fn pop_tx(&mut self)->Option<Frame>{
        let idx=self.tx.pop_index()?;
        self.tx_out+=1;
        Some(self.tx.slots[idx])
    }
    fn has_tx(&self)->bool{!self.tx.is_empty()}
    fn retain_tx<F:FnMut(&Frame)->bool>(&mut self,mut f:F){
        let slots=&self.tx.slots;
        let free=&mut self.tx.free;
        self.tx.live.retain(|&idx|{
            if f(&slots[idx as usize]){true}else{free.push(idx);false}
        });
    }
    fn clear(&mut self){self.rx.clear();self.tx.clear();}
}
struct Receive<'a>(&'a [u8]);
struct Transmit<'a>(&'a mut FrameQueue,usize);
impl phy::RxToken for Receive<'_>{
    fn consume<R,F>(self,f:F)->R where F:FnOnce(&[u8])->R{f(self.0)}
}
impl phy::TxToken for Transmit<'_>{
    fn consume<R,F>(self,length:usize,f:F)->R where F:FnOnce(&mut[u8])->R{
        // Device MTU constrains trusted stack output, before any DMA exposure.
        assert!(length<=MAX_FRAME&&self.0.len()<self.1,"TRANSPORT_TX_CAPACITY");
        let slot=self.0.push_slot_mut().expect("TRANSPORT_TX_CAPACITY");
        slot.length=length;
        f(&mut slot.bytes[..length])
    }
}
impl Device for Adapter{
    type RxToken<'a>=Receive<'a> where Self:'a;
    type TxToken<'a>=Transmit<'a> where Self:'a;
    fn receive(&mut self,_:Instant)->Option<(Receive<'_>,Transmit<'_>)>{
        // A received frame may still be taken while the TX queue is full, up to twice
        // its capacity: its reply is at most an ACK, and refusing it would also hold back
        // the ACKs that free the send window while the link's TX ring is busy.
        self.tx_peak=self.tx_peak.max(self.tx.len());self.rx_peak=self.rx_peak.max(self.rx.len());
        if self.tx.len()>=self.capacity*2{if !self.rx.is_empty(){self.rx_held+=1;}return None;}
        let idx=self.rx.pop_index()?;self.rx_in+=1;
        let slot=&self.rx.slots[idx];
        Some((Receive(&slot.bytes[..slot.length]),Transmit(&mut self.tx,self.capacity*2)))
    }
    fn transmit(&mut self,_:Instant)->Option<Transmit<'_>>{
        if self.tx.len()>=self.capacity{None}else{Some(Transmit(&mut self.tx,self.capacity))}
    }
    fn capabilities(&self)->DeviceCapabilities{let mut caps=DeviceCapabilities::default();caps.medium=Medium::Ethernet;caps.max_transmission_unit=MAX_FRAME;caps.max_burst_size=Some(self.capacity);caps}
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]pub struct Statistics{
    /// Bytes consumed into private echo custody, not delivered/committed receipts.
    pub received:u64,pub queued:u64,pub receive_hash:u64,pub queue_hash:u64,
    pub flow_received:u64,pub flow_queued:u64,pub flow_receive_hash:u64,pub flow_queue_hash:u64,
    pub flow:u64,pub packets:u64,
}
impl Statistics{fn new()->Self{Self{received:0,queued:0,receive_hash:BASIS,queue_hash:BASIS,flow_received:0,flow_queued:0,flow_receive_hash:BASIS,flow_queue_hash:BASIS,flow:0,packets:0}}}
fn hash(mut value:u64,bytes:&[u8])->u64{for b in bytes{value=(value^*b as u64).wrapping_mul(0x100000001b3);}value}
/// One private listener, one outbound TCP flow and one fixed DNS UDP socket. The stack's
/// handle is internal data, never an app-visible capability or file descriptor.
pub struct Engine<'a>{network:sex_net_config::Config,seed:u64,iface:Interface,flows:SocketSet<'a>,handle:SocketHandle,client_handle:SocketHandle,dns_handle:SocketHandle,adapter:Adapter,last:u64,
    stopped:bool,failed:Option<Error>,pending:[u8;TURN_BYTES],pending_length:usize,pending_offset:usize,
    active_flow:bool,stats:Statistics,open:Option<Open>,
    /// Self-addressed frames looped back: (ARP answered, IPv4 looped, IPv4 left on the NIC because RX was full, other frames to the NIC).
    looped:[u64;4],
    /// Flows owing a reset, and since when (see `forget_unsent_resets`).
    owed:alloc::vec::Vec<(SocketHandle,u64)>}
/// How long a reset may wait for its peer's link address before it is dropped.
const RESET_GRACE_MS:u64=2_000;
/// Lets a TCP flow go. A flow that never heard from its peer (SYN-SENT) owes it no
/// reset (RFC 9293 3.10.5), so it is forgotten outright; smoltcp's own abort would queue
/// one, which waits on a neighbor that may never answer.
fn let_go(s:&mut tcp::Socket){
    let unanswered=s.state()==State::SynSent;s.abort();
    if unanswered{let _=s.listen(IpListenEndpoint{addr:None,port:1});s.abort();}
}
/// The open-internet side: its own TCP flow, DNS socket and DHCP client, attached the
/// first time something asks for them, so nothing else ever sees their traffic.
struct Open{tcp:alloc::vec::Vec<SocketHandle>,udp:alloc::vec::Vec<SocketHandle>,dns:SocketHandle,dhcp:SocketHandle,lease:Option<Lease>,
    dns_servers:[Option<[u8;4]>;4],next_port:u16,next_udp_port:u16,
    queries:alloc::vec::Vec<Question>,active_query:Option<u16>,cached_answer:Option<Result<Answers,Error>>,next_dns_id:u16,
    /// Each TCP flow's listening group (port and the group's own number), so several flows
    /// can wait on one port as its backlog.
    groups:alloc::vec::Vec<Option<(u16,usize)>>,six:Six,cache:alloc::vec::Vec<Cached>,
    cache_buckets:alloc::vec::Vec<u16>,cache_next:alloc::vec::Vec<u16>,cache_min_until:u64,
    dns_mode:dns_secure::Mode,cache_hits:u64,cache_misses:u64,
    /// Non-zero when an ICMPv6 Router Advertisement is queued or just ingested and
    /// SLAAC may need the IPv4 default route stepped aside during `poll_maintenance`.
    slaac_ra_seq:u64,
    /// Currently installed IPv4 default gateway, avoiding redundant route table churn.
    applied_gateway:Option<Ipv4Address>}
/// Maximum concurrent in-flight plain DNS questions tracked by `Engine`.
pub const MAX_DNS_QUERIES:usize=16;
const DNS_MAX_RESOLVERS:usize=8;
const DNS_RETRY_BASE_MS:u64=250;
const DNS_MAX_RETRIES:u8=4;
const DNS_TCP_TIMEOUT_MS:u64=3_000;
/// Cache hit/miss counters and current entry count for the open-side DNS cache.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]pub struct DnsCacheStats{pub hits:u64,pub misses:u64,pub entries:usize}
/// What the IPv6 network said about resolvers: RDNSS entries from router advertisements
/// with when each runs out, and stateless DHCPv6's answer.
struct Six{rdnss:[Option<([u8;16],u64)>;v6config::MAX_RESOLVERS],dhcp6:SocketHandle,ask:bool,xid:u32,started:u64,next_at:u64,timeout:u64,
    dhcp_resolvers:[Option<[u8;16]>;v6config::MAX_RESOLVERS],refresh_at:Option<u64>}
/// Active TCP DNS fallback state triggered by `TC=1` on a UDP DNS reply.
struct TcpDnsQuery{handle:SocketHandle,req:[u8;2+DNS_BYTES],req_len:usize,sent:usize,rx:alloc::vec::Vec<u8>,started_at:u64}
/// A name being looked up: its A question (`id`) and, when IPv6 can be used, its AAAA
/// question (`id+1`), and what came back for each.
struct Question{id:u16,name:[u8;255],len:usize,resolvers:[Address;DNS_MAX_RESOLVERS],resolver_count:usize,resolver_idx:usize,
    six:bool,v4:Option<[u8;4]>,v6:Option<[u8;16]>,done4:bool,done6:bool,sent4:bool,sent6:bool,first_at:u64,
    next_retry_at:u64,retry_delay:u64,retries:u8,tcp4:Option<TcpDnsQuery>,tcp6:Option<TcpDnsQuery>,
    /// The shortest TTL among the answers, and whether the full answer is in the cache yet.
    ttl:u32,kept:bool,kept_partial:bool}
/// One remembered lookup: its name as DNS labels, what each family gave, when it runs
/// out, and whether AAAA was asked (an IPv4-only answer can't stand for both).
struct Cached{name:[u8;255],len:usize,name_hash:u64,six:bool,v4:Option<[u8;4]>,v6:Option<[u8;16]>,done4:bool,done6:bool,until:u64}
/// Names remembered at once; the one running out soonest makes room.
pub const CACHE_ENTRIES:usize=512;
const DNS_CACHE_BUCKETS:usize=1024;
const CACHE_NONE:u16=u16::MAX;
/// TTLs are kept between these, in seconds; a name with no address is kept the
/// negative time (RFC 2308 suggests the SOA minimum; most resolvers cap it near this).
pub const CACHE_MIN_TTL:u32=5;
pub const CACHE_MAX_TTL:u32=86400;
pub const CACHE_NEGATIVE_TTL:u32=30;
fn cache_clear(open:&mut Open){
    open.cache.clear();
    open.cache_next.clear();
    open.cache_buckets.fill(CACHE_NONE);
    open.cache_min_until=u64::MAX;
}
fn cache_rebuild_index(cache:&[Cached],buckets:&mut alloc::vec::Vec<u16>,next:&mut alloc::vec::Vec<u16>)->u64{
    if buckets.len()!=DNS_CACHE_BUCKETS{
        buckets.clear();
        if buckets.try_reserve_exact(DNS_CACHE_BUCKETS).is_ok(){buckets.resize(DNS_CACHE_BUCKETS,CACHE_NONE);}
    }else{
        buckets.fill(CACHE_NONE);
    }
    next.clear();
    if next.try_reserve(cache.len()).is_ok(){next.resize(cache.len(),CACHE_NONE);}
    let mut min_until=u64::MAX;
    let indexed=buckets.len()==DNS_CACHE_BUCKETS&&next.len()==cache.len();
    for (idx,c) in cache.iter().enumerate(){
        min_until=min_until.min(c.until);
        if indexed{
            let b=(c.name_hash as usize)&(DNS_CACHE_BUCKETS-1);
            next[idx]=buckets[b];
            buckets[b]=idx as u16;
        }
    }
    min_until
}
fn cache_purge_expired(open:&mut Open,now:u64){
    if open.cache.is_empty()||now<open.cache_min_until{return;}
    open.cache.retain(|c|c.until>now);
    open.cache_min_until=cache_rebuild_index(&open.cache,&mut open.cache_buckets,&mut open.cache_next);
}
fn insert_cache_entry(open:&mut Open,name:[u8;255],len:usize,six:bool,v4:Option<[u8;4]>,v6:Option<[u8;16]>,done4:bool,done6:bool,ttl:u32,now:u64){
    let seconds=if v4.is_none()&&v6.is_none(){CACHE_NEGATIVE_TTL}else{ttl.clamp(CACHE_MIN_TTL,CACHE_MAX_TTL)};
    let until=now.saturating_add(seconds as u64*1000);
    let name_hash=hash(BASIS,&name[..len]);
    if open.cache_buckets.len()!=DNS_CACHE_BUCKETS{
        open.cache_min_until=cache_rebuild_index(&open.cache,&mut open.cache_buckets,&mut open.cache_next);
    }
    if open.cache_buckets.len()==DNS_CACHE_BUCKETS&&open.cache_next.len()==open.cache.len(){
        let b=(name_hash as usize)&(DNS_CACHE_BUCKETS-1);
        let mut idx=open.cache_buckets[b];
        while idx!=CACHE_NONE{
            let i=idx as usize;
            let c=&mut open.cache[i];
            if c.name_hash==name_hash&&c.len==len&&c.name[..len]==name[..len]{
                let old_until=c.until;
                c.six=six;c.v4=v4;c.v6=v6;c.done4=done4;c.done6=done6;c.until=until;
                if until<open.cache_min_until{
                    open.cache_min_until=until;
                }else if old_until==open.cache_min_until&&until>old_until{
                    open.cache_min_until=open.cache.iter().map(|e|e.until).min().unwrap_or(u64::MAX);
                }
                return;
            }
            idx=open.cache_next[i];
        }
    }else{
        open.cache.retain(|c|!(c.len==len&&c.name[..c.len]==name[..len]));
    }
    let entry=Cached{name,len,name_hash,six,v4,v6,done4,done6,until};
    if open.cache.len()>=CACHE_ENTRIES{
        if let Some(i)=open.cache.iter().enumerate().min_by_key(|(_,c)|c.until).map(|(i,_)|i){
            open.cache.swap_remove(i);
        }
        if open.cache.try_reserve(1).is_ok(){open.cache.push(entry);}
        open.cache_min_until=cache_rebuild_index(&open.cache,&mut open.cache_buckets,&mut open.cache_next);
        return;
    }
    if open.cache.try_reserve(1).is_ok(){
        let idx=open.cache.len();
        open.cache.push(entry);
        if open.cache_buckets.len()==DNS_CACHE_BUCKETS&&open.cache_next.len()==idx&&open.cache_next.try_reserve(1).is_ok(){
            let b=(name_hash as usize)&(DNS_CACHE_BUCKETS-1);
            open.cache_next.push(open.cache_buckets[b]);
            open.cache_buckets[b]=idx as u16;
            open.cache_min_until=open.cache_min_until.min(until);
        }else{
            open.cache_min_until=cache_rebuild_index(&open.cache,&mut open.cache_buckets,&mut open.cache_next);
        }
    }
}
impl Six{
    fn start(&mut self,now:u64,seed:u64){
        self.ask=true;self.started=now;self.next_at=now;self.timeout=0;
        self.xid=((seed as u32)^(now as u32).wrapping_mul(0x9e37_79b9)^self.xid.wrapping_add(1))&0xff_ffff;
    }
    fn advert(&mut self,advert:v6config::Advert,now:u64){
        for (address,life) in advert.resolvers.iter().flatten(){
            let until=if *life==u32::MAX{u64::MAX}else{now.saturating_add(*life as u64*1000)};
            let entry=self.rdnss.iter().position(|e|e.is_some_and(|(a,_)|a==*address))
                .or_else(|| self.rdnss.iter().position(|e|e.is_none_or(|(_,u)|u<=now)));
            if let Some(i)=entry{self.rdnss[i]=if *life==0{None}else{Some((*address,until))};}
        }
        // M or O: ask DHCPv6 for the other configuration, once per answer.
        if (advert.other||advert.managed)&&!self.ask&&self.refresh_at.is_none(){self.start(now,0);}
    }
}
/// An address of either family. Data, never authority.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]pub enum Address{V4([u8;4]),V6([u8;16])}
impl Address{
    fn ip(self)->IpAddress{match self{Address::V4(a)=>IpAddress::v4(a[0],a[1],a[2],a[3]),Address::V6(a)=>IpAddress::Ipv6(Ipv6Address::from(a))}}
    fn of(ip:IpAddress)->Self{match ip{IpAddress::Ipv4(a)=>Address::V4(a.octets()),IpAddress::Ipv6(a)=>Address::V6(a.octets())}}
}
/// What a lookup in both families found.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]pub struct Answers{pub v6:Option<[u8;16]>,pub v4:Option<[u8;4]>}
impl Answers {
    fn ordered(self, source6: Option<[u8; 16]>, routed4: bool) -> [Option<Address>; 2] {
        let v4 = self.v4.map(Address::V4);
        let v6 = self.v6.map(Address::V6);
        // A site-local SLAAC prefix alone does not give a host a global IPv6
        // source. Keep the AAAA answer as a fallback for translated networks.
        let site_local = |a: [u8; 16]| a[0] == 0xfe && a[1] & 0xc0 == 0xc0;
        let global_destination = self.v6.is_some_and(|a| a[0] & 0xe0 == 0x20);
        if routed4 && source6.is_some_and(site_local) && global_destination {
            [v4, v6]
        } else {
            [v6, v4]
        }
    }
}
/// After the first family's answer, how long to wait for the other's (RFC 8305's
/// resolution delay).
pub const RESOLUTION_DELAY_MS:u64=50;
fn link_local(mac:[u8;6])->[u8;16]{[0xfe,0x80,0,0,0,0,0,0,mac[0]^2,mac[1],mac[2],0xff,0xfe,mac[3],mac[4],mac[5]]}
fn is_link_local(a:&[u8;16])->bool{a[0]==0xfe&&a[1]&0xc0==0x80}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]pub struct Lease{pub address:[u8;4],pub prefix:u8,pub gateway:Option<[u8;4]>,pub dns:Option<[u8;4]>}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]pub enum OpenState{Opening,Open,PeerClosed,Closed}
pub const OPEN_PORT_BASE:u16=40000;
/// Ports a program may bind or listen on: 1 to this, except 68 (the DHCP client's).
/// The ports above are the service's own: its resolver, its outbound flows and jobs.
pub const PROGRAM_PORT_MAX:u16=OPEN_PORT_BASE-2;
/// Ports a UDP socket bound to "any" gets, after the outbound TCP flows' and below the
/// job tickets'.
pub const UDP_PORT_BASE:u16=OPEN_PORT_BASE+7001;
pub const UDP_PORT_LAST:u16=OPEN_PORT_BASE+7999;
/// Each program UDP socket's queues: datagrams and bytes each way.
pub const UDP_PACKETS:usize=64;
pub const UDP_BYTES:usize=64*1024;
/// The largest datagram payload sent, so it fits one Ethernet frame unfragmented.
pub const UDP_PAYLOAD_V4:usize=1472;
pub const UDP_PAYLOAD_V6:usize=1452;
pub fn program_port(port:u16)->bool{(1..=PROGRAM_PORT_MAX).contains(&port)&&port!=68}
/// Each open-internet flow's receive window and send queue. Flows are made as they are
/// asked for (`open_add_flow`), so their number is bounded by memory, not a table.
/// 256 KiB of window (scaled, shift 3) covers a few hundred Mbit/s at Wi-Fi round
/// trips of 5-10 ms; 64 KiB held one stream to about 50-100 Mbit/s at best.
pub const OPEN_RX_BYTES:usize=256*1024;
pub const OPEN_TX_BYTES:usize=128*1024;
pub struct OpenBuffers<'a>{pub dns_rx_meta:&'a mut[udp::PacketMetadata],pub dns_rx:&'a mut[u8],pub dns_tx_meta:&'a mut[udp::PacketMetadata],pub dns_tx:&'a mut[u8]}
impl<'a> Engine<'a>{
    /// `seed` is explicit input. A predictable development seed does not provide
    /// hostile-peer sequence protection, entropy or TLS security. The immutable
    /// checked BOOT gateway supplies exactly one private default route. No app
    /// can change the route table or obtain authority by naming a destination.
    pub fn new(network:sex_net_config::Config,mac:[u8;6],now:u64,seed:u64,rx:&'a mut[u8;FLOW_BYTES],tx:&'a mut[u8;FLOW_BYTES],client_rx:&'a mut[u8;FLOW_BYTES],client_tx:&'a mut[u8;FLOW_BYTES],dns_rxmeta:&'a mut[DnsMetadata;1],dns_rx:&'a mut[u8;DNS_BYTES],dns_txmeta:&'a mut[DnsMetadata;1],dns_tx:&'a mut[u8;DNS_BYTES])->Result<Self,Error>{
        // Configuration is copied data, not an authority source. Reject before
        // touching borrowed storage or constructing any interface/socket state.
        if !network.valid(){return Err(Error::Config);}
        if mac==[0;6]||mac[0]&1!=0{return Err(Error::Mac);}
        let time=Instant::from_millis(i64::try_from(now).map_err(|_|Error::Clock)?);
        rx.fill(0);tx.fill(0);client_rx.fill(0);client_tx.fill(0);dns_rx.fill(0);dns_tx.fill(0);
        let mut adapter=Adapter::new(1);let mut config=InterfaceConfig::new(EthernetAddress(mac).into());config.random_seed=seed;
        let mut iface=Interface::new(config,&mut adapter,time);
        iface.update_ip_addrs(|ips|{ips.push(IpCidr::new(IpAddress::v4(network.local[0],network.local[1],network.local[2],network.local[3]),network.prefix)).expect("ONE_STATIC_ADDRESS");});
        iface.routes_mut().add_default_ipv4_route(Ipv4Address::new(network.gateway[0],network.gateway[1],network.gateway[2],network.gateway[3])).map_err(|_|Error::Config)?;
        let mut connection=tcp::Socket::new(tcp::SocketBuffer::new(&mut rx[..]),tcp::SocketBuffer::new(&mut tx[..]));
        connection.set_timeout(Some(Duration::from_secs(5)));connection.set_ack_delay(None);connection.set_nagle_enabled(false);
        connection.listen((IpAddress::v4(network.local[0],network.local[1],network.local[2],network.local[3]),network.listen_port)).map_err(|_|Error::Protocol)?;
        let mut flows=SocketSet::new(alloc::vec::Vec::new());let handle=flows.add(connection);
        let mut client=tcp::Socket::new(tcp::SocketBuffer::new(&mut client_rx[..]),tcp::SocketBuffer::new(&mut client_tx[..]));
        client.set_timeout(Some(Duration::from_secs(5)));client.set_ack_delay(None);client.set_nagle_enabled(false);
        let client_handle=flows.add(client);
        let dns=udp::Socket::new(udp::PacketBuffer::new(&mut dns_rxmeta[..],&mut dns_rx[..]),
            udp::PacketBuffer::new(&mut dns_txmeta[..],&mut dns_tx[..]));
        let dns_handle=flows.add(dns);
        Ok(Self{network,seed,iface,flows,handle,client_handle,dns_handle,open:None,adapter,last:now,stopped:false,failed:None,pending:[0;TURN_BYTES],pending_length:0,pending_offset:0,active_flow:false,stats:Statistics::new(),looped:[0;4],owed:alloc::vec::Vec::new()})
    }
    pub fn state(&self)->State{self.flows.get::<tcp::Socket>(self.handle).state()}
    /// Start the open-internet side. Asks for an address on the local network.
    pub fn open_attach(&mut self,b:OpenBuffers<'a>)->Result<(),Error>{
        if self.open.is_some(){return Ok(());}
        let OpenBuffers{dns_rx_meta,dns_rx,dns_tx_meta,dns_tx}=b;
        let tcp=alloc::vec::Vec::new();
        let dns=udp::Socket::new(udp::PacketBuffer::new(dns_rx_meta,dns_rx),udp::PacketBuffer::new(dns_tx_meta,dns_tx));
        let dns=self.flows.add(dns);let dhcp=self.flows.add(dhcpv4::Socket::new());
        let meta=||alloc::vec![udp::PacketMetadata::EMPTY;2];
        let mut dhcp6=udp::Socket::new(udp::PacketBuffer::new(meta(),alloc::vec![0u8;1024]),udp::PacketBuffer::new(meta(),alloc::vec![0u8;256]));
        dhcp6.bind(IpListenEndpoint{addr:None,port:v6config::CLIENT_PORT}).map_err(|_|Error::Protocol)?;
        let dhcp6=self.flows.add(dhcp6);
        // IPv6 starts with the open side, so nothing else ever sees its traffic: the
        // interface is made again with a link-local address from the MAC and SLAAC on,
        // which asks the routers for a prefix and a default route.
        #[allow(irrefutable_let_patterns)]
        let HardwareAddress::Ethernet(mac)=self.iface.hardware_addr() else{return Err(Error::Mac)};
        let mut config=InterfaceConfig::new(mac.into());config.random_seed=self.seed;config.slaac=true;
        let addresses:alloc::vec::Vec<IpCidr>=self.iface.ip_addrs().to_vec();
        self.adapter.set_capacity(self.adapter.capacity().max(ADAPTER_OPEN_BURST));
        let mut iface=Interface::new(config,&mut self.adapter,Instant::from_millis(self.last as i64));
        iface.update_ip_addrs(|ips|{for a in addresses{let _=ips.push(a);}let _=ips.push(IpCidr::new(IpAddress::Ipv6(Ipv6Address::from(link_local(mac.0))),64));});
        let g=self.network.gateway;let gw=Ipv4Address::new(g[0],g[1],g[2],g[3]);iface.routes_mut().add_default_ipv4_route(gw).map_err(|_|Error::Config)?;
        let _=iface.join_multicast_group(IpAddress::v4(224,0,0,251));
        let _=iface.join_multicast_group(IpAddress::Ipv6(Ipv6Address::new(0xff02,0,0,0,0,0,0,0xfb)));
        self.iface=iface;
        let six=Six{rdnss:[None;v6config::MAX_RESOLVERS],dhcp6,ask:false,xid:0,started:0,next_at:0,timeout:0,dhcp_resolvers:[None;v6config::MAX_RESOLVERS],refresh_at:None};
        self.open=Some(Open{tcp,udp:alloc::vec::Vec::new(),dns,dhcp,lease:None,dns_servers:[None;4],
            // Outbound ports start at a different place each boot: a host that still holds
            // the last boot's connection to it answers the same port's SYN with that old
            // flow's ACK, and the tether took several tries after every restart.
            next_port:OPEN_PORT_BASE+((self.seed^self.seed.rotate_left(29)^self.last)%7000)as u16,next_udp_port:UDP_PORT_BASE,
            queries:alloc::vec::Vec::new(),active_query:None,cached_answer:None,next_dns_id:1,
            groups:alloc::vec::Vec::new(),six,cache:alloc::vec::Vec::new(),
            cache_buckets:alloc::vec::Vec::new(),cache_next:alloc::vec::Vec::new(),cache_min_until:u64::MAX,
            dns_mode:dns_secure::Mode::Plain,cache_hits:0,cache_misses:0,
            slaac_ra_seq:0,applied_gateway:Some(gw)});
        Ok(())
    }
    /// The global IPv6 address SLAAC gave, if any.
    pub fn open_global6(&self)->Option<[u8;16]>{
        self.open.as_ref()?;
        self.iface.ip_addrs().iter().find_map(|c|match c{IpCidr::Ipv6(c)=>Some(c.address().octets()).filter(|a|!is_link_local(a)&&a[0]!=0xff&&*a!=[0;16]),_=>None})
    }
    /// The IPv6 default router, if one advertised itself.
    pub fn open_router6(&self)->Option<[u8;16]>{
        self.open.as_ref()?;
        match self.iface.routes().get_default_ipv6_route()?.via_router{IpAddress::Ipv6(v)=>Some(v.octets()),_=>None}
    }
    /// The open side can reach the internet: it has a DHCP lease or a global IPv6 address.
    pub fn open_ready(&self)->bool{self.open_lease().is_some()||self.open_global6().is_some()}
    /// The machine's addresses on the open side, with their prefix lengths: the leased
    /// IPv4 address and every IPv6 address.
    pub fn open_addresses(&self)->alloc::vec::Vec<(Address,u8)>{
        let leased=self.open_lease().is_some();
        self.iface.ip_addrs().iter().filter(|c|leased||matches!(c,IpCidr::Ipv6(_))).map(|c|(Address::of(c.address()),c.prefix_len())).collect()
    }
    pub fn open_answer_order(&self, answers: Answers) -> impl Iterator<Item = Address> {
        let routed4 = self.open_lease().and_then(|lease| lease.gateway).is_some();
        answers.ordered(self.open_global6(), routed4).into_iter().flatten()
    }
    pub fn open_lease(&self)->Option<Lease>{self.open.as_ref()?.lease}
    /// Open-internet flows made so far.
    pub fn open_flows(&self)->usize{self.open.as_ref().map_or(0,|o|o.tcp.len())}
    /// Makes one more open-internet flow, with its own window, and gives its number.
    pub fn open_add_flow(&mut self)->Result<usize,Error>{
        let open=self.open.as_mut().ok_or(Error::Config)?;
        // Out of memory is an answer (the caller waits for a flow), never a fall.
        let zeroed=|n:usize|->Result<alloc::vec::Vec<u8>,Error>{let mut v=alloc::vec::Vec::new();v.try_reserve_exact(n).map_err(|_|Error::Length)?;v.resize(n,0);Ok(v)};
        let (rx,tx)=(zeroed(OPEN_RX_BYTES)?,zeroed(OPEN_TX_BYTES)?);
        open.tcp.try_reserve(1).map_err(|_|Error::Length)?;open.groups.try_reserve(1).map_err(|_|Error::Length)?;
        let mut flow=tcp::Socket::new(tcp::SocketBuffer::new(rx),tcp::SocketBuffer::new(tx));
        flow.set_timeout(Some(Duration::from_secs(30)));flow.set_nagle_enabled(false);
        // Let consecutive download segments share a cumulative ACK. Keep the
        // deadline short for short responses and senders waiting on a lone segment.
        flow.set_ack_delay(Some(Duration::from_millis(4)));
        open.tcp.push(self.flows.add(flow));open.groups.push(None);
        Ok(open.tcp.len()-1)
    }
    fn apply_ipv4_gateway(&mut self,router:Ipv4Address){
        let Some(open)=self.open.as_mut() else{return};
        if open.applied_gateway!=Some(router){
            open.applied_gateway=if self.iface.routes_mut().add_default_ipv4_route(router).is_ok(){Some(router)}else{None};
        }
    }
    fn on_dhcp_deconfigured(&mut self){
        let Some(open)=self.open.as_mut() else{return};
        open.lease=None;open.dns_servers=[None;4];cache_clear(open);open.applied_gateway=None;
    }
    fn open_poll_dhcp(&mut self){
        let Some(dhcp)=self.open.as_ref().map(|o|o.dhcp) else{return};
        let event=self.flows.get_mut::<dhcpv4::Socket>(dhcp).poll();
        match event{
            Some(dhcpv4::Event::Configured(config))=>{
                let address=config.address.address().octets();
                let lease=Lease{address,prefix:config.address.prefix_len(),gateway:config.router.map(|r|r.octets()),dns:config.dns_servers.first().map(|d|d.octets())};
                let mut dns_servers=[None;4];
                for (dst,src) in dns_servers.iter_mut().zip(config.dns_servers.iter()){*dst=Some(src.octets());}
                // The lease replaces the IPv4 address; the IPv6 ones stay.
                self.iface.update_ip_addrs(|ips|{ips.retain(|c|!matches!(c,IpCidr::Ipv4(_)));let _=ips.push(IpCidr::Ipv4(config.address));});
                if let Some(router)=config.router{self.apply_ipv4_gateway(router);}
                self.network.local=address;
                // Another network may answer names differently.
                if let Some(open)=self.open.as_mut(){
                    if open.lease.is_some_and(|l|l!=lease){cache_clear(open);}
                    open.dns_servers=dns_servers;
                    open.lease=Some(lease);
                }
            }
            Some(dhcpv4::Event::Deconfigured)=>{self.on_dhcp_deconfigured();}
            None=>{}
        }
    }
    /// Ask the leased resolver about `host`, IPv4 only. `open_resolved` gives the answer.
    pub fn open_resolve(&mut self,host:&[u8])->Result<(),Error>{self.open_ask(host,false)}
    /// Ask about `host` in both families: AAAA too when the machine has a global IPv6
    /// address to use one from. `open_resolved_all` gives the answers.
    pub fn open_resolve_all(&mut self,host:&[u8])->Result<(),Error>{let six=self.open_global6().is_some();self.open_ask(host,six)}
    /// The resolver lookups go to: the leased IPv4 one, else the first IPv6 one the
    /// router advertised (RDNSS) or DHCPv6 gave.
    pub fn open_resolver(&self)->Option<Address>{
        let open=self.open.as_ref()?;
        if let Some(d)=open.lease.and_then(|l|l.dns){return Some(Address::V4(d));}
        self.open_resolvers6().into_iter().flatten().next().map(Address::V6)
    }
    /// The IPv6 resolvers known now: RDNSS entries still in their lifetime, then DHCPv6's.
    pub fn open_resolvers6(&self)->[Option<[u8;16]>;v6config::MAX_RESOLVERS]{
        let mut out=[None;v6config::MAX_RESOLVERS];
        let Some(open)=self.open.as_ref() else{return out};
        let now=self.last;
        let found=open.six.rdnss.iter().flatten().filter(|(_,until)|*until>now).map(|(a,_)|*a).chain(open.six.dhcp_resolvers.iter().flatten().copied());
        let mut n=0;
        for a in found{if n<out.len()&&!out[..n].contains(&Some(a)){out[n]=Some(a);n+=1;}}
        out
    }
    /// Names in the cache now.
    pub fn open_cache_len(&self)->usize{self.open.as_ref().map_or(0,|o|o.cache.len())}
    /// Cache hit/miss counters and current entry count.
    pub fn open_cache_stats(&self)->DnsCacheStats{
        match self.open.as_ref(){
            Some(o)=>DnsCacheStats{hits:o.cache_hits,misses:o.cache_misses,entries:o.cache.len()},
            None=>DnsCacheStats{hits:0,misses:0,entries:0},
        }
    }
    /// Current open-side DNS resolution mode (plain by default, or DoT/DoH).
    pub fn open_dns_mode(&self)->dns_secure::Mode{self.open.as_ref().map_or(dns_secure::Mode::Plain,|o|o.dns_mode)}
    /// Sets the open-side DNS resolution mode. Cached entries remain shared across modes.
    pub fn set_open_dns_mode(&mut self,mode:dns_secure::Mode){if let Some(o)=self.open.as_mut(){o.dns_mode=mode;}}
    /// Forgets every remembered lookup (the network changed).
    pub fn open_cache_flush(&mut self){if let Some(o)=self.open.as_mut(){cache_clear(o);}}
    /// All configured DNS resolvers (primary/secondary DHCPv4 DNS, then IPv6 RDNSS/DHCPv6).
    pub fn open_resolvers(&self)->([Option<Address>;DNS_MAX_RESOLVERS],usize){
        let mut out=[None;DNS_MAX_RESOLVERS];
        let mut n=0usize;
        let Some(open)=self.open.as_ref() else{return (out,0)};
        let mut push=|addr:Address|{
            if n<DNS_MAX_RESOLVERS&&!out[..n].contains(&Some(addr)){out[n]=Some(addr);n+=1;}
        };
        if let Some(d)=open.lease.and_then(|l|l.dns){push(Address::V4(d));}
        for d in open.dns_servers.iter().flatten(){push(Address::V4(*d));}
        for d6 in self.open_resolvers6().into_iter().flatten(){push(Address::V6(d6));}
        (out,n)
    }
    /// Checks the DNS cache for `host` (with `six` requiring an AAAA-capable entry).
    /// Serves both plain and secure (DoT/DoH) lookups and tracks hit/miss counters.
    pub fn open_cache_lookup(&mut self,host:&[u8],six:bool)->Result<Option<Answers>,Error>{
        let now=self.last;
        let mut name=[0u8;255];
        let len=dns_wire::encode_name(host,&mut name).ok_or(Error::Length)?;
        let open=self.open.as_mut().ok_or(Error::Config)?;
        cache_purge_expired(open,now);
        let found=if open.cache_buckets.len()==DNS_CACHE_BUCKETS&&open.cache_next.len()==open.cache.len(){
            let h=hash(BASIS,&name[..len]);
            let mut idx=open.cache_buckets[(h as usize)&(DNS_CACHE_BUCKETS-1)];
            let mut hit=None;
            while idx!=CACHE_NONE{
                let i=idx as usize;
                let c=&open.cache[i];
                if c.name_hash==h&&c.len==len&&c.name[..len]==name[..len]{
                    let usable=if six{
                        c.six&&((c.done4&&c.done6)||c.v4.is_some()||c.v6.is_some())
                    }else{
                        c.done4||c.v4.is_some()
                    };
                    if usable{hit=Some(Answers{v4:c.v4,v6:if six{c.v6}else{None}});}
                    break;
                }
                idx=open.cache_next[i];
            }
            hit
        }else{
            open.cache.iter().find(|c|{
                c.len==len&&c.name[..len]==name[..len]&&if six{
                    c.six&&((c.done4&&c.done6)||c.v4.is_some()||c.v6.is_some())
                }else{
                    c.done4||c.v4.is_some()
                }
            }).map(|c|Answers{v4:c.v4,v6:if six{c.v6}else{None}})
        };
        if let Some(ans)=found{
            open.cache_hits=open.cache_hits.saturating_add(1);
            return Ok(Some(ans));
        }
        open.cache_misses=open.cache_misses.saturating_add(1);
        Ok(None)
    }
    /// Populates the shared DNS cache with `answers` and `ttl` (seconds, clamped to
    /// `[CACHE_MIN_TTL, CACHE_MAX_TTL]`, or `CACHE_NEGATIVE_TTL` when both are `None`).
    pub fn open_cache_store(&mut self,host:&[u8],six:bool,answers:Answers,ttl:u32)->Result<(),Error>{
        let now=self.last;
        let mut name=[0u8;255];
        let len=dns_wire::encode_name(host,&mut name).ok_or(Error::Length)?;
        let open=self.open.as_mut().ok_or(Error::Config)?;
        insert_cache_entry(open,name,len,six,answers.v4,answers.v6,true,six,ttl,now);
        Ok(())
    }
    /// Populates the shared DNS cache directly from a completed `dns_secure::Lookup`
    /// using its minimum answer TTL (`lookup.ttl()`).
    pub fn open_cache_store_secure(&mut self,host:&[u8],lookup:&dns_secure::Lookup,answers:Answers)->Result<(),Error>{
        self.open_cache_store(host,lookup.six(),answers,lookup.ttl())
    }
    fn abort_tcp_dns(&mut self,tcp:TcpDnsQuery){
        let s=self.flows.get_mut::<tcp::Socket>(tcp.handle);
        let_go(s);
        self.flows.remove(tcp.handle);
    }
    fn open_ask(&mut self,host:&[u8],six:bool)->Result<(),Error>{
        if let Some(old)=self.open.as_mut().and_then(|o|o.active_query.take()){
            self.open_release_slot(old);
        }
        if let Some(open)=self.open.as_mut(){open.cached_answer=None;}
        if let Some(c)=self.open_cache_lookup(host,six)?{
            let open=self.open.as_mut().ok_or(Error::Config)?;
            let ans=Answers{v4:c.v4,v6:if six{c.v6}else{None}};
            let res=if ans.v4.is_some()||ans.v6.is_some(){Ok(ans)}else{Err(Error::Protocol)};
            open.cached_answer=Some(res);
            return Ok(());
        }
        let id=self.open_resolve_slot(host,six)?;
        if let Some(open)=self.open.as_mut(){open.active_query=Some(id);}
        Ok(())
    }
    /// Starts or deduplicates a concurrent open-side DNS resolution slot (up to
    /// [`MAX_DNS_QUERIES`]). Returns the query token for `open_resolved_slot`/`open_release_slot`.
    pub fn open_resolve_slot(&mut self,host:&[u8],six:bool)->Result<u16,Error>{
        let now=self.last;
        let mut name=[0u8;255];
        let len=dns_wire::encode_name(host,&mut name).ok_or(Error::Length)?;
        let (list,resolver_count)=self.open_resolvers();
        if resolver_count==0{return Err(Error::Config);}
        let mut resolvers=[Address::V4([0;4]);DNS_MAX_RESOLVERS];
        for (i,a) in list[..resolver_count].iter().enumerate(){resolvers[i]=a.unwrap();}
        let open=self.open.as_mut().ok_or(Error::Config)?;
        if let Some(existing)=open.queries.iter().find(|q|q.len==len&&q.name[..len]==name[..len]&&(q.six||!six)){
            return Ok(existing.id);
        }
        if open.queries.len()>=MAX_DNS_QUERIES{return Err(Error::Busy);}
        let id=match open.next_dns_id{n if n>=0xFFFE||n==0=>1,n=>n|1};
        open.next_dns_id=match id.wrapping_add(2){n if n>=0xFFFE=>1,n=>n|1};
        let port=OPEN_PORT_BASE-1;
        let socket=self.flows.get_mut::<udp::Socket>(open.dns);
        if !socket.is_open(){
            socket.bind(IpListenEndpoint{addr:None,port}).map_err(|_|Error::Protocol)?;
        }
        let to=(resolvers[0].ip(),53);
        let (mut sent4,mut sent6)=(false,!six);
        for (qid,kind) in [(id,dns_wire::A),(id+1,dns_wire::AAAA)]{
            if kind==dns_wire::AAAA&&!six{continue;}
            let mut query=[0u8;DNS_BYTES];
            let length=dns_wire::query_type(qid,&name[..len],kind,&mut query).map_err(|_|Error::Protocol)?;
            match socket.send_slice(&query[..length],to){
                Ok(())=>if kind==dns_wire::A{sent4=true;}else{sent6=true;},
                Err(udp::SendError::BufferFull)=>{}
                Err(_)=>return Err(Error::Protocol),
            }
        }
        open.queries.push(Question{
            id,name,len,resolvers,resolver_count,resolver_idx:0,six,v4:None,v6:None,
            done4:false,done6:!six,sent4,sent6,first_at:0,next_retry_at:now.saturating_add(DNS_RETRY_BASE_MS),
            retry_delay:DNS_RETRY_BASE_MS*2,retries:0,tcp4:None,tcp6:None,ttl:u32::MAX,
            kept:false,kept_partial:false,
        });
        Ok(id)
    }
    /// Releases an in-flight query token allocated by `open_resolve_slot`.
    pub fn open_release_slot(&mut self,id:u16){
        let Some(open)=self.open.as_mut() else{return};
        if open.active_query==Some(id){open.active_query=None;}
        let Some(idx)=open.queries.iter().position(|q|q.id==id) else{return};
        let mut q=open.queries.swap_remove(idx);
        let t4=q.tcp4.take();
        let t6=q.tcp6.take();
        if let Some(t)=t4{self.abort_tcp_dns(t);}
        if let Some(t)=t6{self.abort_tcp_dns(t);}
    }
    fn start_tcp_dns(&mut self,q_idx:usize,kind:u16,resolver:IpAddress){
        let now=self.last;
        let Some(open)=self.open.as_mut() else{return};
        let Some(q)=open.queries.get(q_idx) else{return};
        let already=if kind==dns_wire::A{q.tcp4.is_some()}else{q.tcp6.is_some()};
        if already{return;}
        let qid=if kind==dns_wire::A{q.id}else{q.id+1};
        let mut wire=[0u8;DNS_BYTES];
        let Ok(n)=dns_wire::query_type(qid,&q.name[..q.len],kind,&mut wire) else{return};
        let mut req=[0u8;2+DNS_BYTES];
        req[..2].copy_from_slice(&(n as u16).to_be_bytes());
        req[2..2+n].copy_from_slice(&wire[..n]);
        let mut rx_buf=alloc::vec::Vec::new();
        let mut tx_buf=alloc::vec::Vec::new();
        if rx_buf.try_reserve_exact(dns_wire::TCP_MAX_BYTES+64).is_err()||tx_buf.try_reserve_exact(512).is_err(){return;}
        rx_buf.resize(dns_wire::TCP_MAX_BYTES+64,0);
        tx_buf.resize(512,0);
        let mut sock=tcp::Socket::new(tcp::SocketBuffer::new(rx_buf),tcp::SocketBuffer::new(tx_buf));
        sock.set_timeout(Some(Duration::from_millis(DNS_TCP_TIMEOUT_MS)));
        sock.set_nagle_enabled(false);
        open.next_port=if open.next_port>=OPEN_PORT_BASE+7000{OPEN_PORT_BASE}else{open.next_port+1};
        let port=open.next_port;
        let local_addr=match resolver{IpAddress::Ipv4(_)=>Some(IpAddress::v4(self.network.local[0],self.network.local[1],self.network.local[2],self.network.local[3])),IpAddress::Ipv6(_)=>None};
        if sock.connect(self.iface.context(),(resolver,53),IpListenEndpoint{addr:local_addr,port}).is_err(){return;}
        let handle=self.flows.add(sock);
        let tcp_q=TcpDnsQuery{handle,req,req_len:2+n,sent:0,rx:alloc::vec::Vec::new(),started_at:now};
        if let Some(q)=self.open.as_mut().and_then(|o|o.queries.get_mut(q_idx)){
            if kind==dns_wire::A{q.tcp4=Some(tcp_q);}else{q.tcp6=Some(tcp_q);}
        }
    }
    fn open_pump_tcp(&mut self){
        let now=self.last;
        let q_len=self.open.as_ref().map_or(0,|o|o.queries.len());
        for q_idx in 0..q_len{
            for is_v6 in [false,true]{
                let kind=if is_v6{dns_wire::AAAA}else{dns_wire::A};
                let (qid,name,name_len,mut tcp_opt)=match self.open.as_mut().and_then(|o|o.queries.get_mut(q_idx)){
                    Some(q)=>{
                        let t=if is_v6{q.tcp6.take()}else{q.tcp4.take()};
                        (if is_v6{q.id+1}else{q.id},q.name,q.len,t)
                    }
                    None=>continue,
                };
                let Some(mut tcp_q)=tcp_opt.take() else{continue};
                let mut finished:Option<Option<dns_wire::Found>>=None;
                {
                    let sock=self.flows.get_mut::<tcp::Socket>(tcp_q.handle);
                    if sock.state()==State::Established&&tcp_q.sent<tcp_q.req_len{
                        if let Ok(n)=sock.send_slice(&tcp_q.req[tcp_q.sent..]){tcp_q.sent+=n;}
                    }
                    let mut tmp=[0u8;1024];
                    while sock.can_recv(){
                        match sock.recv_slice(&mut tmp){
                            Ok(n) if n>0=>{
                                let room=(2+dns_wire::TCP_MAX_BYTES).saturating_sub(tcp_q.rx.len());
                                let take=n.min(room);
                                tcp_q.rx.extend_from_slice(&tmp[..take]);
                                if take<n{finished=Some(None);break;}
                            }
                            _=>break,
                        }
                    }
                    if finished.is_none()&&tcp_q.rx.len()>=2{
                        let msg_len=u16::from_be_bytes([tcp_q.rx[0],tcp_q.rx[1]]) as usize;
                        if msg_len==0||msg_len>dns_wire::TCP_MAX_BYTES{
                            finished=Some(None);
                        }else if tcp_q.rx.len()>=2+msg_len{
                            let parsed=match dns_wire::parse_type_tcp(qid,&name[..name_len],kind,&tcp_q.rx[2..2+msg_len]){
                                Ok(Some(f))=>Some(f),
                                _=>None,
                            };
                            finished=Some(parsed);
                        }
                    }
                    if finished.is_none()&&(matches!(sock.state(),State::Closed|State::CloseWait|State::TimeWait)||now.saturating_sub(tcp_q.started_at)>=DNS_TCP_TIMEOUT_MS){
                        finished=Some(None);
                    }
                }
                if let Some(res)=finished{
                    self.abort_tcp_dns(tcp_q);
                    if let Some(open)=self.open.as_mut(){
                        if let Some(q)=open.queries.get_mut(q_idx){
                            if is_v6{
                                q.done6=true;
                                if let Some(f)=res{q.ttl=q.ttl.min(f.ttl);q.v6=Some(f.address);if q.first_at==0{q.first_at=now.max(1);}}
                            }else{
                                q.done4=true;
                                if let Some(f)=res{q.ttl=q.ttl.min(f.ttl);q.v4=Some([f.address[0],f.address[1],f.address[2],f.address[3]]);if q.first_at==0{q.first_at=now.max(1);}}
                            }
                            let to_cache=if q.done4&&q.done6&&!q.kept{
                                q.kept=true;
                                Some((q.name,q.len,q.six,q.v4,q.v6,q.done4,q.done6,q.ttl))
                            }else{None};
                            if let Some((n,l,s,v4,v6,d4,d6,ttl))=to_cache{
                                insert_cache_entry(open,n,l,s,v4,v6,d4,d6,ttl,now);
                            }
                        }
                    }
                }else if let Some(q)=self.open.as_mut().and_then(|o|o.queries.get_mut(q_idx)){
                    if is_v6{q.tcp6=Some(tcp_q);}else{q.tcp4=Some(tcp_q);}
                }else{
                    self.abort_tcp_dns(tcp_q);
                }
            }
        }
    }
    fn open_retransmit(&mut self,now:u64){
        let Some(open)=self.open.as_mut() else{return};
        let socket=self.flows.get_mut::<udp::Socket>(open.dns);
        let mut cache_updates:[Option<([u8;255],usize,bool,Option<[u8;4]>,Option<[u8;16]>,bool,bool,u32)>;MAX_DNS_QUERIES]=[None;MAX_DNS_QUERIES];
        let mut cache_update_n=0usize;
        for q in &mut open.queries{
            let need4=!q.done4&&q.tcp4.is_none();
            let need6=q.six&&!q.done6&&q.tcp6.is_none();
            if !need4&&!need6{continue;}
            if (!q.sent4&&need4)||(!q.sent6&&need6){
                let to=(q.resolvers[q.resolver_idx].ip(),53);
                for (qid,kind,unsent) in [(q.id,dns_wire::A,need4&&!q.sent4),(q.id+1,dns_wire::AAAA,need6&&!q.sent6)]{
                    if !unsent{continue;}
                    let mut query=[0u8;DNS_BYTES];
                    if let Ok(length)=dns_wire::query_type(qid,&q.name[..q.len],kind,&mut query){
                        if socket.send_slice(&query[..length],to).is_ok(){
                            if kind==dns_wire::A{q.sent4=true;}else{q.sent6=true;}
                        }
                    }
                }
            }
            if now<q.next_retry_at{continue;}
            if q.retries>=DNS_MAX_RETRIES{
                if need4{q.done4=true;}
                if need6{q.done6=true;}
                if q.done4&&q.done6&&!q.kept{
                    q.kept=true;
                    if cache_update_n<MAX_DNS_QUERIES{
                        cache_updates[cache_update_n]=Some((q.name,q.len,q.six,q.v4,q.v6,q.done4,q.done6,q.ttl));
                        cache_update_n+=1;
                    }
                }
                continue;
            }
            q.retries+=1;
            if q.resolver_count>0{q.resolver_idx=(q.resolver_idx+1)%q.resolver_count;}
            let to=(q.resolvers[q.resolver_idx].ip(),53);
            for (qid,kind,needed) in [(q.id,dns_wire::A,need4),(q.id+1,dns_wire::AAAA,need6)]{
                if !needed{continue;}
                let mut query=[0u8;DNS_BYTES];
                if let Ok(length)=dns_wire::query_type(qid,&q.name[..q.len],kind,&mut query){
                    let _=socket.send_slice(&query[..length],to);
                }
            }
            q.next_retry_at=now.saturating_add(q.retry_delay);
            q.retry_delay=q.retry_delay.saturating_mul(2);
        }
        for item in &cache_updates[..cache_update_n]{
            if let Some((n,l,s,v4,v6,d4,d6,ttl))=*item{
                insert_cache_entry(open,n,l,s,v4,v6,d4,d6,ttl,now);
            }
        }
    }
    /// Takes the replies that came for all active questions.
    fn open_collect(&mut self){
        let now=self.last;
        let mut tc_fallbacks:[Option<(usize,u16,IpAddress)>;MAX_DNS_QUERIES*2]=[None;MAX_DNS_QUERIES*2];
        let mut tc_count=0usize;
        if let Some(open)=self.open.as_mut(){
            let socket=self.flows.get_mut::<udp::Socket>(open.dns);
            while let Ok((bytes,meta))=socket.recv(){
                if meta.endpoint.port!=53||bytes.len()<2{continue;}
                let id=u16::from_be_bytes([bytes[0],bytes[1]]);
                let Some((q_idx,kind))=open.queries.iter().enumerate().find_map(|(idx,q)|{
                    let from_known=q.resolvers[..q.resolver_count].iter().any(|r|r.ip()==meta.endpoint.addr);
                    if !from_known{return None;}
                    if id==q.id&&!q.done4{Some((idx,dns_wire::A))}
                    else if id==q.id+1&&q.six&&!q.done6{Some((idx,dns_wire::AAAA))}
                    else{None}
                }) else{continue};
                let to_cache={
                    let q=&mut open.queries[q_idx];
                    let found=match dns_wire::parse_type(id,&q.name[..q.len],kind,bytes){
                        Ok(None)=>continue,
                        Ok(Some(f))=>{q.ttl=q.ttl.min(f.ttl);Some(f.address)},
                        Err(dns_wire::Error::Truncated) if dns_wire::has_tc_flag(bytes)=>{
                            if tc_count<tc_fallbacks.len(){
                                tc_fallbacks[tc_count]=Some((q_idx,kind,meta.endpoint.addr));
                                tc_count+=1;
                            }
                            continue;
                        }
                        // A family with no usable answer is done with none; the other may still have one.
                        Err(_)=>None,
                    };
                    if kind==dns_wire::A{q.done4=true;q.v4=found.map(|a|[a[0],a[1],a[2],a[3]]);}else{q.done6=true;q.v6=found;}
                    if found.is_some()&&q.first_at==0{q.first_at=now.max(1);}
                    if q.done4&&q.done6&&!q.kept{
                        q.kept=true;
                        Some((q.name,q.len,q.six,q.v4,q.v6,q.done4,q.done6,q.ttl))
                    }else{None}
                };
                if let Some((n,l,s,v4,v6,d4,d6,ttl))=to_cache{
                    insert_cache_entry(open,n,l,s,v4,v6,d4,d6,ttl,now);
                }
            }
        }
        for item in &tc_fallbacks[..tc_count]{
            if let Some((q_idx,kind,addr))=*item{
                self.start_tcp_dns(q_idx,kind,addr);
            }
        }
        self.open_pump_tcp();
    }
    /// Answers for an in-flight query token allocated by `open_resolve_slot`.
    pub fn open_resolved_slot(&mut self,id:u16)->Result<Option<Answers>,Error>{
        self.open_collect();
        let now=self.last;
        let open=self.open.as_mut().ok_or(Error::Config)?;
        let q_idx=open.queries.iter().position(|q|q.id==id).ok_or(Error::Protocol)?;
        let (answers,any,done,first_at,cache_partial)={
            let q=&mut open.queries[q_idx];
            let answers=Answers{v6:q.v6,v4:q.v4};
            let any=q.v4.is_some()||q.v6.is_some();
            let done=q.done4&&q.done6;
            let first_at=q.first_at;
            let cp=if !done&&any&&now.saturating_sub(first_at)>=RESOLUTION_DELAY_MS&&!q.kept&&!q.kept_partial{
                q.kept_partial=true;
                Some((q.name,q.len,q.six,q.v4,q.v6,q.done4,q.done6,q.ttl))
            }else{None};
            (answers,any,done,first_at,cp)
        };
        if done{return if any{Ok(Some(answers))}else{Err(Error::Protocol)};}
        if any&&now.saturating_sub(first_at)>=RESOLUTION_DELAY_MS{
            if let Some((n,l,s,v4,v6,d4,d6,ttl))=cache_partial{
                insert_cache_entry(open,n,l,s,v4,v6,d4,d6,ttl,now);
            }
            return Ok(Some(answers));
        }
        Ok(None)
    }
    /// The IPv4 answer to the current question, if it arrived. Err for a final failure.
    pub fn open_resolved(&mut self)->Result<Option<[u8;4]>,Error>{
        self.open_collect();
        let open=self.open.as_ref().ok_or(Error::Config)?;
        if let Some(cached)=open.cached_answer{return cached.and_then(|a|a.v4.ok_or(Error::Protocol)).map(Some);}
        let id=open.active_query.ok_or(Error::Protocol)?;
        let q=open.queries.iter().find(|q|q.id==id).ok_or(Error::Protocol)?;
        match (q.v4,q.done4){(Some(a),_)=>Ok(Some(a)),(None,true)=>Err(Error::Protocol),_=>Ok(None)}
    }
    /// The answers to the current question in both families, once both came or one
    /// came and the other has had `RESOLUTION_DELAY_MS` more. Err when neither has any.
    pub fn open_resolved_all(&mut self)->Result<Option<Answers>,Error>{
        self.open_collect();
        let open=self.open.as_ref().ok_or(Error::Config)?;
        if let Some(cached)=open.cached_answer{return cached.map(Some);}
        let id=open.active_query.ok_or(Error::Protocol)?;
        self.open_resolved_slot(id)
    }
    fn tcp_handle(&self,flow:usize)->Result<SocketHandle,Error>{self.open.as_ref().ok_or(Error::Config)?.tcp.get(flow).copied().ok_or(Error::Length)}
    /// Connects flow `flow` to `address`. IPv4 needs the lease (except `127.0.0.0/8`
    /// loopback, which routes to the local stack); IPv6 takes its source address by
    /// RFC 6724 from the ones SLAAC gave.
    pub fn open_connect(&mut self,flow:usize,address:Address,remote:u16)->Result<(),Error>{
        let local=self.network.local;
        let six=self.open_global6().is_some();
        let loopback=matches!(address,Address::V4(a) if a[0]==127);
        let target=if loopback{Address::V4(local)}else{address};
        let own=loopback||target==Address::V4(local);
        let open=self.open.as_mut().ok_or(Error::Config)?;
        match target{
            Address::V4(_) if !loopback&&open.lease.is_none()=>return Err(Error::Config),
            Address::V6(a) if !six&&!is_link_local(&a)=>return Err(Error::Config),
            _=>{}
        }
        open.next_port=if open.next_port>=OPEN_PORT_BASE+7000{OPEN_PORT_BASE}else{open.next_port+1};
        let port=open.next_port;
        let handle=*open.tcp.get(flow).ok_or(Error::Length)?;
        open.groups[flow]=None;
        let flow=self.flows.get_mut::<tcp::Socket>(handle);
        let_go(flow);
        let local=match target{Address::V4(_)=>IpListenEndpoint{addr:Some(IpAddress::v4(local[0],local[1],local[2],local[3])),port},Address::V6(_)=>IpListenEndpoint{addr:None,port}};
        // A reused flow starts without the last owner's keep-alives. A flow to this
        // machine gets its own: both ends are this stack, which does not count the
        // other end's keep-alives as heard from it, so a client waiting on a local
        // server (Vegavis on Zebra) needs to send its own.
        flow.set_keep_alive(own.then(||Duration::from_secs(10)));
        flow.connect(self.iface.context(),(target.ip(),remote),local).map_err(|_|Error::Protocol)
    }
    /// Makes flow `flow` listen on `port`, for either family. Another flow listening there
    /// already, or a port that is not a program's, is `Error::Busy`.
    pub fn open_listen(&mut self,flow:usize,port:u16)->Result<(),Error>{self.open_listen_in(flow,port,None)}
    /// Makes flow `flow` one more listener in group `group` on `port`: a backlog. Every
    /// flow of a group waits on the port at once, so that many peers can connect before
    /// the program accepts any. A listener on the port in another group is `Error::Busy`.
    pub fn open_listen_group(&mut self,flow:usize,port:u16,group:usize)->Result<(),Error>{self.open_listen_in(flow,port,Some(group))}
    fn open_listen_in(&mut self,flow:usize,port:u16,group:Option<usize>)->Result<(),Error>{
        if !program_port(port){return Err(Error::Busy);}
        let handle=self.tcp_handle(flow)?;
        let open=self.open.as_mut().ok_or(Error::Config)?;
        let flows=&self.flows;
        let other=open.tcp.iter().zip(&open.groups).any(|(h,g)|*h!=handle&&{let s=flows.get::<tcp::Socket>(*h);s.state()==State::Listen&&s.listen_endpoint().port==port}
            &&(group.is_none()||*g!=group.map(|n|(port,n))));
        if other{return Err(Error::Busy);}
        open.groups[flow]=group.map(|n|(port,n));
        let flow=self.flows.get_mut::<tcp::Socket>(handle);
        let_go(flow);
        // A reused flow starts without the last owner's keep-alives.
        flow.set_keep_alive(None);
        flow.listen(IpListenEndpoint{addr:None,port}).map_err(|_|Error::Protocol)
    }
    /// A flow of `group` a peer has connected to, waiting to be accepted. The caller takes
    /// it with `open_take`, and may put a fresh flow in the backlog in its place.
    pub fn open_accepted(&self,group:usize)->Option<usize>{
        let open=self.open.as_ref()?;
        open.groups.iter().enumerate().find(|(i,g)|g.is_some_and(|(_,n)|n==group)&&self.open_connected(*i)).map(|(i,_)|i)
    }
    /// The flows still listening in `group`.
    pub fn open_backlog(&self,group:usize)->usize{
        let Some(open)=self.open.as_ref() else{return 0};
        open.groups.iter().zip(&open.tcp).filter(|(g,h)|g.is_some_and(|(_,n)|n==group)&&matches!(self.flows.get::<tcp::Socket>(**h).state(),State::Listen|State::SynReceived)).count()
    }
    /// Takes flow `flow` out of its listening group, as an accepted connection.
    pub fn open_take(&mut self,flow:usize){if let Some(g)=self.open.as_mut().and_then(|o|o.groups.get_mut(flow)){*g=None;}}
    /// A listening flow a peer has connected to.
    pub fn open_connected(&self,flow:usize)->bool{
        self.tcp_handle(flow).is_ok_and(|h|!matches!(self.flows.get::<tcp::Socket>(h).state(),State::Listen|State::SynReceived|State::SynSent|State::Closed))
    }
    /// The far end of flow `flow`.
    pub fn open_peer(&self,flow:usize)->Option<(Address,u16)>{
        let e=self.flows.get::<tcp::Socket>(self.tcp_handle(flow).ok()?).remote_endpoint()?;
        Some((Address::of(e.addr),e.port))
    }
    /// A flow nothing is using in the stack, so a new caller can take it without cutting
    /// off a connection still finishing.
    pub fn open_idle(&self,flow:usize)->bool{self.tcp_handle(flow).is_ok_and(|h|self.flows.get::<tcp::Socket>(h).state()==State::Closed)}
    pub fn open_state(&self,flow:usize)->OpenState{
        let Ok(handle)=self.tcp_handle(flow) else{return OpenState::Closed};
        let flow=self.flows.get::<tcp::Socket>(handle);
        match flow.state(){
            State::SynSent|State::SynReceived|State::Listen=>OpenState::Opening,
            // After our own FIN the peer may still send.
            State::Established|State::FinWait1|State::FinWait2=>OpenState::Open,
            _ if flow.can_recv()=>OpenState::PeerClosed,
            State::CloseWait|State::Closing|State::LastAck|State::TimeWait=>OpenState::PeerClosed,
            _=>OpenState::Closed,
        }
    }
    /// Why flow `flow` is no longer open, for the record: "reset" (the peer's RST),
    /// "timeout" (closed with its peer still set: 30 s with nothing from the peer, or a
    /// local abort), "fin" (the peer closed its side), or None while open; then its
    /// unsent and unread bytes, the TX frame queue and its capacity, and how often a
    /// received frame waited because that queue was full.
    pub fn open_close_detail(&self,flow:usize)->Option<(&'static str,usize,usize,usize,usize,u64)>{
        let h=self.tcp_handle(flow).ok()?;
        let f=self.flows.get::<tcp::Socket>(h);
        let why=match f.state(){
            State::Closed if f.remote_endpoint().is_none()=>"reset",
            State::Closed=>"timeout",
            State::CloseWait|State::LastAck|State::Closing|State::TimeWait=>"fin",
            _=>return None,
        };
        Some((why,f.send_queue(),f.recv_queue(),self.adapter.tx_len(),self.adapter.capacity(),self.adapter.rx_held))
    }
    pub fn open_send(&mut self,flow:usize,bytes:&[u8])->Result<usize,Error>{
        let flow=self.flows.get_mut::<tcp::Socket>(self.tcp_handle(flow)?);
        // A flow the peer or we closed takes nothing more: say so, rather than 0 forever.
        if !flow.may_send(){return Err(Error::Protocol);}
        if !flow.can_send(){return Ok(0);}
        flow.send_slice(bytes).map_err(|_|Error::Protocol)
    }
    /// Whether flow `flow` has bytes to read and room to send, without touching either.
    pub fn open_flow_ready(&self,flow:usize)->(bool,bool){
        let Ok(h)=self.tcp_handle(flow) else{return (false,false)};
        let f=self.flows.get::<tcp::Socket>(h);
        (f.can_recv(),f.may_send()&&f.can_send())
    }
    /// Whether open-internet flow `flow` has active work (handshake, teardown,
    /// unread received bytes, or queued/in-flight transmit data). Idle
    /// listeners, closed slots, and quiet established flows return `false`.
    pub fn open_flow_active(&self,flow:usize)->bool{
        let Ok(h)=self.tcp_handle(flow) else{return false};
        let f=self.flows.get::<tcp::Socket>(h);
        matches!(f.state(),State::SynSent|State::SynReceived|State::FinWait1|State::FinWait2|State::Closing|State::LastAck)
            ||f.can_recv()||f.send_queue()>0
    }
    /// Whether the stack has a protocol timer (delayed ACK, retransmit, or
    /// handshake retry) due strictly sooner than `limit_ms` milliseconds.
    pub fn poll_within_ms(&mut self,now:u64,limit_ms:u64)->bool{
        if self.stopped||now>i64::MAX as u64{return false;}
        self.iface.poll_delay(Instant::from_millis(now as i64),&self.flows)
            .is_some_and(|d|d<Duration::from_millis(limit_ms))
    }
    pub fn open_receive(&mut self,flow:usize,out:&mut[u8])->Result<usize,Error>{
        let flow=self.flows.get_mut::<tcp::Socket>(self.tcp_handle(flow)?);
        if !flow.can_recv(){return Ok(0);}
        flow.recv_slice(out).map_err(|_|Error::Protocol)
    }
    /// Keep-alives every 10 s on a connected flow, for a long-lived one that may sit
    /// idle (Spindle's tether waiting for a command, a server such as Zebra working on a
    /// reply): each draws an ACK, so the flow stays under the 30 s timeout and only a
    /// peer that has really gone is dropped; they also keep routers' and NATs' state. Off by default for
    /// flows a program connects: short flows (Qupid's add-on downloads) never exited once
    /// every flow sent them. sexnet turns them on for Spindle's flows and accepted ones.
    pub fn open_keep_alive(&mut self,flow:usize,on:bool){
        if let Ok(h)=self.tcp_handle(flow){self.flows.get_mut::<tcp::Socket>(h).set_keep_alive(on.then(||Duration::from_secs(10)));}
    }
    /// The 30 s timeout covers only a flow with something outstanding: connecting,
    /// closing, data not yet acknowledged, or a keep-alive (which the peer answers).
    /// An open flow with nothing to send and no keep-alives may be silent for as long
    /// as both ends like (a client waiting while a server thinks), as on other systems;
    /// smoltcp would otherwise count that silence against it. Turning the timeout back
    /// on as data is queued counts from the first send.
    fn open_quiet_timeouts(&mut self){
        let Some(open)=self.open.as_ref() else{return};
        for &h in &open.tcp{
            let s=self.flows.get_mut::<tcp::Socket>(h);
            let quiet=matches!(s.state(),State::Established|State::CloseWait)&&s.send_queue()==0&&s.keep_alive().is_none();
            s.set_timeout(if quiet{None}else{Some(Duration::from_secs(30))});
        }
    }
    /// Sends the flow's FIN after what is queued.
    pub fn open_shutdown(&mut self,flow:usize){
        // No keep-alives once ours is sent: a peer that never sends its FIN would
        // answer them and hold FinWait2 forever; the 30 s timeout ends it instead.
        if let Ok(h)=self.tcp_handle(flow){let s=self.flows.get_mut::<tcp::Socket>(h);s.set_keep_alive(None);s.close();}
    }
    /// Lets the flow go: reset, unless it was shut down and is finishing on its own.
    pub fn open_close(&mut self,flow:usize){
        self.open_take(flow);
        if let Ok(h)=self.tcp_handle(flow){
            let s=self.flows.get_mut::<tcp::Socket>(h);
            s.set_keep_alive(None);
            if !matches!(s.state(),State::FinWait1|State::FinWait2|State::Closing|State::TimeWait|State::LastAck){let_go(s);}
        }
    }
    /// Makes one more program UDP socket and gives its number.
    pub fn open_add_udp(&mut self)->Result<usize,Error>{
        let open=self.open.as_mut().ok_or(Error::Config)?;
        let zeroed=|n:usize|->Result<alloc::vec::Vec<u8>,Error>{let mut v=alloc::vec::Vec::new();v.try_reserve_exact(n).map_err(|_|Error::Length)?;v.resize(n,0);Ok(v)};
        let meta=||->Result<alloc::vec::Vec<udp::PacketMetadata>,Error>{let mut v=alloc::vec::Vec::new();v.try_reserve_exact(UDP_PACKETS).map_err(|_|Error::Length)?;v.resize(UDP_PACKETS,udp::PacketMetadata::EMPTY);Ok(v)};
        let socket=udp::Socket::new(udp::PacketBuffer::new(meta()?,zeroed(UDP_BYTES)?),udp::PacketBuffer::new(meta()?,zeroed(UDP_BYTES)?));
        open.udp.try_reserve(1).map_err(|_|Error::Length)?;
        open.udp.push(self.flows.add(socket));
        Ok(open.udp.len()-1)
    }
    fn udp_handle(&self,i:usize)->Result<SocketHandle,Error>{self.open.as_ref().ok_or(Error::Config)?.udp.get(i).copied().ok_or(Error::Length)}
    /// Binds UDP socket `i` to `port`, or to a free one of the service's when 0, for
    /// either family. Gives the port. A port in use or not a program's is `Error::Busy`.
    pub fn open_udp_bind(&mut self,i:usize,port:u16)->Result<u16,Error>{
        let handle=self.udp_handle(i)?;
        let open=self.open.as_mut().ok_or(Error::Config)?;
        let flows=&self.flows;
        let udp=&open.udp;
        let taken=|p:u16|udp.iter().any(|h|*h!=handle&&{let s=flows.get::<udp::Socket>(*h);s.is_open()&&s.endpoint().port==p});
        let port=if port==0{
            let mut found=None;
            for _ in UDP_PORT_BASE..=UDP_PORT_LAST{
                let p=open.next_udp_port;open.next_udp_port=if p>=UDP_PORT_LAST{UDP_PORT_BASE}else{p+1};
                if !taken(p){found=Some(p);break;}
            }
            found.ok_or(Error::Busy)?
        }else if !program_port(port)||taken(port){return Err(Error::Busy)}else{port};
        let s=self.flows.get_mut::<udp::Socket>(handle);
        s.close();
        s.bind(IpListenEndpoint{addr:None,port}).map_err(|_|Error::Protocol)?;
        Ok(port)
    }
    /// Queues one datagram. False when the queue has no room for it yet.
    pub fn open_udp_send(&mut self,i:usize,to:Address,port:u16,payload:&[u8])->Result<bool,Error>{
        let most=match to{Address::V4(_)=>UDP_PAYLOAD_V4,Address::V6(_)=>UDP_PAYLOAD_V6};
        if payload.len()>most||port==0{return Err(Error::Length);}
        let s=self.flows.get_mut::<udp::Socket>(self.udp_handle(i)?);
        if !s.is_open(){return Err(Error::Config);}
        match s.send_slice(payload,(to.ip(),port)){
            Ok(())=>Ok(true),
            Err(udp::SendError::BufferFull)=>Ok(false),
            Err(_)=>Err(Error::Protocol),
        }
    }
    /// Takes one datagram that came, if any: its sender, port and length copied (cut at
    /// `out.len()`).
    pub fn open_udp_receive(&mut self,i:usize,out:&mut[u8])->Result<Option<(Address,u16,usize)>,Error>{
        let s=self.flows.get_mut::<udp::Socket>(self.udp_handle(i)?);
        let Ok((bytes,meta))=s.recv() else{return Ok(None)};
        let n=bytes.len().min(out.len());out[..n].copy_from_slice(&bytes[..n]);
        Ok(Some((Address::of(meta.endpoint.addr),meta.endpoint.port,n)))
    }
    /// Whether UDP socket `i` holds a datagram, and has room for one more to send.
    pub fn open_udp_ready(&self,i:usize)->(bool,bool){
        let Ok(h)=self.udp_handle(i) else{return (false,false)};
        let s=self.flows.get::<udp::Socket>(h);
        (s.can_recv(),s.can_send())
    }
    pub fn open_udp_close(&mut self,i:usize){if let Ok(h)=self.udp_handle(i){self.flows.get_mut::<udp::Socket>(h).close();}}
    pub fn statistics(&self)->Statistics{self.stats}
    /// See `looped`: diagnostics for program traffic to the machine's own address.
    pub fn loopback_counts(&self)->[u64;4]{self.looped}
    pub fn failure(&self)->Option<Error>{self.failed}
    pub fn can_receive(&self)->bool{!self.stopped&&!self.adapter.rx_is_full()}
    pub fn burst_capacity(&self)->usize{self.adapter.capacity()}
    pub fn set_burst_capacity(&mut self,capacity:usize){self.adapter.set_capacity(capacity);}
    pub fn rx_queued(&self)->usize{self.adapter.rx_len()}
    pub fn tx_queued(&self)->usize{self.adapter.tx_len()}
    /// For `[net.engine]`: (frames into the stack, frames out of it, received frames
    /// held for TX room, deepest RX queue, deepest TX queue, capacity). The peaks
    /// restart after each call.
    pub fn engine_report(&mut self)->(u64,u64,u64,usize,usize,usize){
        let a=&mut self.adapter;let r=(a.rx_in,a.tx_out,a.rx_held,a.rx_peak,a.tx_peak,a.capacity);a.rx_peak=0;a.tx_peak=0;r
    }
    pub fn submit_frame(&mut self,bytes:&[u8])->Result<(),Error>{
        if self.stopped{return Err(Error::Stopped);}if self.adapter.rx_is_full(){return Err(Error::Busy);}
        if !(14..=MAX_FRAME).contains(&bytes.len()){return Err(Error::Length);}
        let is_v6_ra=self.open.is_some()&&bytes.len()>=70&&bytes[12..14]==[0x86,0xdd]&&bytes[14]>>4==6&&bytes[20]==58&&bytes[54]==134;
        if is_v6_ra{
            if let Some(open)=self.open.as_mut(){
                if let Some(advert)=v6config::router_advert(bytes){open.six.advert(advert,self.last);}
            }
        }
        self.adapter.push_rx_bytes(bytes)?;
        if is_v6_ra{
            if let Some(open)=self.open.as_mut(){open.slaac_ra_seq=self.adapter.rx_in+self.adapter.rx_len() as u64;}
        }
        Ok(())
    }
    /// Submit a burst of up to `frames.len()` Ethernet frames into the bounded RX ring.
    /// Stops on full ring without dropping earlier queued frames and returns the count accepted.
    pub fn submit_frames(&mut self,frames:&[&[u8]])->Result<usize,Error>{
        if self.stopped{return Err(Error::Stopped);}
        let mut accepted=0usize;
        for bytes in frames{
            if self.adapter.rx_is_full(){break;}
            self.submit_frame(bytes)?;
            accepted+=1;
        }
        Ok(accepted)
    }
    pub fn take_frame(&mut self)->Option<Frame>{self.adapter.pop_tx()}
    /// Borrows the queued TX frame at FIFO offset `index` without copying 1,520 bytes.
    pub fn peek_tx_frame(&self,index:usize)->Option<&Frame>{self.adapter.tx.peek_at(index)}
    /// Drops up to `count` oldest queued TX frames after a zero-copy consumer
    /// (such as batched Wi-Fi TX) has transmitted or rejected them.
    pub fn consume_tx_frames(&mut self,count:usize)->usize{
        let mut consumed=0usize;
        while consumed<count{
            if self.adapter.tx.pop_index().is_some(){
                self.adapter.tx_out+=1;
                consumed+=1;
            }else{break;}
        }
        consumed
    }
    /// Drain up to `max` queued TX frames into `out` in FIFO order.
    pub fn take_frames(&mut self,out:&mut alloc::vec::Vec<Frame>,max:usize)->usize{
        let mut taken=0usize;
        while taken<max{
            let Some(frame)=self.adapter.pop_tx() else{break};
            out.push(frame);
            taken+=1;
        }
        taken
    }
    pub fn has_frame(&self)->bool{self.adapter.has_tx()}
    pub fn stop(&mut self,reason:Error){
        self.stopped=true;self.failed=Some(reason);self.flows.get_mut::<tcp::Socket>(self.handle).abort();let_go(self.flows.get_mut::<tcp::Socket>(self.client_handle));
        self.flows.get_mut::<udp::Socket>(self.dns_handle).close();
        self.adapter.clear();self.pending.fill(0);self.pending_length=0;self.pending_offset=0;
    }
    /// One fixed BOOT endpoint, reached directly on-link or through the checked
    /// gateway. Ticket is private service data; no address/capability input.
    pub fn begin_client(&mut self,ticket:u32)->Result<(),Error>{
        self.begin_protocol_client(ticket,false)
    }
    /// Only the parent's exact live-owner duplex admission selects this
    /// immutable BOOT profile. This accepts no numeric endpoint selector.
    pub fn begin_client_tls(&mut self,ticket:u32)->Result<(),Error>{
        self.begin_protocol_client(ticket,true)
    }
    fn begin_protocol_client(&mut self,ticket:u32,tls:bool)->Result<(),Error>{
        if self.stopped{return Err(Error::Stopped);}
        let (address,remote_port)=if tls {self.network.tls_endpoint().ok_or(Error::Config)?}
            else {(self.network.http,self.network.http_port)};
        let port=u16::try_from(ticket).ok().and_then(|n|self.network.source_base.checked_add(n)).filter(|_|ticket!=0).ok_or(Error::Length)?;
        self.client_abort();
        self.flows.get_mut::<tcp::Socket>(self.client_handle).connect(self.iface.context(),
            (IpAddress::v4(address[0],address[1],address[2],address[3]),remote_port),
            (IpAddress::v4(self.network.local[0],self.network.local[1],self.network.local[2],self.network.local[3]),port)).map_err(|_|Error::Protocol)
    }
    pub fn client_state(&self)->State{self.flows.get::<tcp::Socket>(self.client_handle).state()}
    pub fn client_queued(&self)->usize{self.flows.get::<tcp::Socket>(self.client_handle).send_queue()}
    pub fn client_send(&mut self,bytes:&[u8])->Result<usize,Error>{
        if self.stopped{return Err(Error::Stopped);}if bytes.len()>TURN_BYTES{return Err(Error::Length);}
        let flow=self.flows.get_mut::<tcp::Socket>(self.client_handle);if !flow.can_send(){return Ok(0);}
        flow.send_slice(bytes).map_err(|_|Error::Protocol)
    }
    pub fn client_receive(&mut self,out:&mut[u8])->Result<usize,Error>{
        if self.stopped{return Err(Error::Stopped);}if out.len()>TURN_BYTES{return Err(Error::Length);}
        let flow=self.flows.get_mut::<tcp::Socket>(self.client_handle);if !flow.can_recv(){return Ok(0);}
        flow.recv_slice(out).map_err(|_|Error::Protocol)
    }
    pub fn client_finish(&mut self){self.flows.get_mut::<tcp::Socket>(self.client_handle).close();}
    /// The stack may subsequently collect a RST carrying the old source port.
    /// The caller must retain the per-frame live-ticket fence before DMA; abort
    /// never relabels an old frame as shared listener/gateway traffic.
    pub fn client_abort(&mut self){
        let_go(self.flows.get_mut::<tcp::Socket>(self.client_handle));
        let net=self.network;
        self.adapter.retain_tx(|f|f.client_ticket(&net).is_none());
    }

    /// Emit one fixed-name DNS query, with no transport-level retry. The finite
    /// ticket selects both the DNS transaction ID and a never-wrapping UDP port;
    /// job admission/replay fencing remains the caller's private responsibility.
    pub fn begin_dns(&mut self,ticket:u32)->Result<(),Error>{
        if self.stopped{return Err(Error::Stopped);}
        if ticket==0||ticket>sex_net_config::MAX_TICKET{return Err(Error::Length);}
        let id=ticket as u16;
        let port=self.network.source_base.checked_add(id).ok_or(Error::Length)?;
        let mut query=[0u8;DNS_BYTES];
        let length=dns_wire::query(id,&mut query).map_err(|_|Error::Protocol)?;
        self.dns_abort();
        let socket=self.flows.get_mut::<udp::Socket>(self.dns_handle);
        socket.bind((IpAddress::v4(self.network.local[0],self.network.local[1],self.network.local[2],self.network.local[3]),port)).map_err(|_|Error::Protocol)?;
        if socket.send_slice(&query[..length],(IpAddress::v4(self.network.dns[0],self.network.dns[1],self.network.dns[2],self.network.dns[3]),self.network.dns_port)).is_err(){
            socket.close();return Err(Error::Protocol);
        }
        Ok(())
    }
    /// Consume at most one datagram (at most512 bytes). Source/local tuple
    /// mismatch is discarded without copying bytes into the caller's buffer.
    pub fn dns_receive(&mut self,out:&mut[u8;DNS_BYTES])->Result<Option<usize>,Error>{
        if self.stopped{return Err(Error::Stopped);}
        let socket=self.flows.get_mut::<udp::Socket>(self.dns_handle);
        if !socket.can_recv(){return Ok(None);}
        let(bytes,meta)=socket.recv().map_err(|_|Error::Protocol)?;
        if meta.endpoint.addr!=IpAddress::v4(self.network.dns[0],self.network.dns[1],self.network.dns[2],self.network.dns[3])||meta.endpoint.port!=self.network.dns_port
            ||meta.local_address!=Some(IpAddress::v4(self.network.local[0],self.network.local[1],self.network.local[2],self.network.local[3])){return Ok(None);}
        if bytes.len()>out.len(){return Err(Error::Length);}
        out[..bytes.len()].copy_from_slice(bytes);Ok(Some(bytes.len()))
    }
    /// Close resets socket packet metadata; borrowed stack backing stays private
    /// service storage. This does not claim that close scrubs the backing bytes.
    pub fn dns_abort(&mut self){
        self.flows.get_mut::<udp::Socket>(self.dns_handle).close();
        let net=self.network;
        self.adapter.retain_tx(|f|f.dns_ticket(&net).is_none());
    }

    /// Processes up to `burst_capacity()` queued RX frames and one 256-byte echo transfer per turn.
    /// Private single-frame backpressure (`burst_capacity() == 1`) bounds stack egress independently
    /// of retransmission timers; open-internet and burst modes drain up to `burst_capacity()` frames.
    /// No DMA submission occurs in this library.
    pub fn advance(&mut self,now:u64){
        if self.stopped{return;}if now<self.last||now>i64::MAX as u64{self.stop(Error::Clock);return;}self.last=now;
        let time=Instant::from_millis(now as i64);
        let ra_seq=self.open.as_ref().map_or(0,|o|o.slaac_ra_seq);
        if ra_seq!=0{
            // smoltcp 0.14's SLAAC adds its IPv6 default route only to a table holding no
            // route of another family: step the IPv4 route aside only while an RA syncs.
            let ingested=self.adapter.rx_in>=ra_seq;
            let v4=self.iface.routes_mut().remove_default_ipv4_route();
            self.iface.poll_maintenance(time);
            match v4.map(|r|r.via_router){
                Some(IpAddress::Ipv4(g))=>{
                    if self.iface.routes_mut().add_default_ipv4_route(g).is_err(){
                        if let Some(o)=self.open.as_mut(){o.applied_gateway=None;}
                    }
                }
                _=>{if let Some(o)=self.open.as_mut(){o.applied_gateway=None;}}
            }
            if ingested{if let Some(o)=self.open.as_mut(){o.slaac_ra_seq=0;}}
        }else{self.iface.poll_maintenance(time);}
        let burst_limit=self.adapter.capacity();
        for _ in 0..burst_limit{
            let before=self.adapter.rx_len();
            if before==0||self.adapter.tx_is_full(){break;}
            self.iface.poll_ingress_single(time,&mut self.adapter,&mut self.flows);
            if self.adapter.rx_len()<before{self.stats.packets=self.stats.packets.saturating_add(1);}else{break;}
        }
        let connection=self.flows.get_mut::<tcp::Socket>(self.handle);
        if !self.active_flow&&matches!(connection.state(),State::Established|State::CloseWait){
            let Some(flow)=self.stats.flow.checked_add(1)else{self.stop(Error::Protocol);return;};
            self.stats.flow=flow;self.stats.flow_received=0;self.stats.flow_queued=0;self.stats.flow_receive_hash=BASIS;self.stats.flow_queue_hash=BASIS;self.active_flow=true;
        }
        if self.pending_length>self.pending_offset&&connection.can_send(){
            match connection.send_slice(&self.pending[self.pending_offset..self.pending_length]){
                Ok(n)=>{let bytes=&self.pending[self.pending_offset..self.pending_offset+n];self.stats.queued=self.stats.queued.saturating_add(n as u64);self.stats.flow_queued=self.stats.flow_queued.saturating_add(n as u64);self.stats.queue_hash=hash(self.stats.queue_hash,bytes);self.stats.flow_queue_hash=hash(self.stats.flow_queue_hash,bytes);self.pending_offset+=n;
                    if self.pending_offset==self.pending_length{self.pending.fill(0);self.pending_length=0;self.pending_offset=0;}},
                Err(_)=>{self.stop(Error::Protocol);return;},
            }
        }else if self.pending_length==0&&connection.can_recv(){
            match connection.recv_slice(&mut self.pending){
                Ok(n)=>{self.pending_length=n;self.stats.received=self.stats.received.saturating_add(n as u64);self.stats.flow_received=self.stats.flow_received.saturating_add(n as u64);self.stats.receive_hash=hash(self.stats.receive_hash,&self.pending[..n]);self.stats.flow_receive_hash=hash(self.stats.flow_receive_hash,&self.pending[..n]);},
                Err(_)=>{self.stop(Error::Protocol);return;},
            }
        }
        if connection.state()==State::CloseWait&&!connection.can_recv()&&self.pending_length==0&&connection.send_queue()==0{connection.close();}
        if connection.state()==State::Closed{
            self.pending.fill(0);self.pending_length=0;self.pending_offset=0;self.active_flow=false;
            if connection.listen((IpAddress::v4(self.network.local[0],self.network.local[1],self.network.local[2],self.network.local[3]),self.network.listen_port)).is_err(){self.stop(Error::Protocol);return;}
        }
        self.open_quiet_timeouts();
        for _ in 0..burst_limit{
            if self.adapter.tx_is_full(){break;}
            if self.iface.poll_egress(time,&mut self.adapter,&mut self.flows)==smoltcp::iface::PollResult::None{break;}
        }
        if self.open.is_some(){self.loopback_tx();}
        self.forget_unsent_resets(now);
        self.open_poll_dhcp();
        self.open_poll_dhcp6();
        // Replies are taken each turn, and timed-out UDP DNS queries retry across configured nameservers.
        self.open_collect();
        self.open_retransmit(now);
    }
    /// Loops open-side TX frames targeting `self.network.local` (or `127.0.0.0/8`)
    /// directly back into `adapter.rx` instead of sending them out the NIC, and
    /// answers self-ARP requests locally so loopback TCP connects without a NIC.
    fn loopback_tx(&mut self){
        if self.adapter.tx.is_empty(){return;}
        #[allow(irrefutable_let_patterns)]
        let HardwareAddress::Ethernet(mac)=self.iface.hardware_addr() else{return};
        let local=self.network.local;
        let mut v6_addrs=[[0u8;16];3];
        let mut v6_count=0usize;
        for c in self.iface.ip_addrs(){
            if let IpCidr::Ipv6(v6)=c{
                if v6_count<v6_addrs.len(){
                    v6_addrs[v6_count]=v6.address().octets();
                    v6_count+=1;
                }
            }
        }
        let v6_slice=&v6_addrs[..v6_count];
        let lo6=Ipv6Address::LOCALHOST.octets();
        let own6=|a:&[u8]|->bool{
            a==lo6||v6_slice.iter().any(|own|own.as_slice()==a)
        };
        let total=self.adapter.tx.live.len();
        let mut keep_n=0usize;
        for read_i in 0..total{
            let slot_idx=self.adapter.tx.live[read_i];
            let (is_self_arp,is_self,is_self_v6,v6_dst_own)={
                let frame=&self.adapter.tx.slots[slot_idx as usize];
                let b=&frame.bytes[..frame.length];
                if b.len()<14{
                    (false,false,false,false)
                }else{
                    match [b[12],b[13]]{
                        [0x86,0xdd]=>{
                            let is_v6=b.len()>=54&&b[14]>>4==6;
                            if is_v6{
                                let dst_own=own6(&b[38..54]);
                                let is_self_v6=dst_own||(b[20]==58&&b.len()>=78&&b[54]==135&&own6(&b[62..78]));
                                (false,is_self_v6,is_self_v6,dst_own)
                            }else{
                                (false,false,false,false)
                            }
                        }
                        [8,0]=>{
                            let is_self_v4=b.len()>=34&&b[14]>>4==4&&(b[30..34]==local||b[30]==127);
                            (false,is_self_v4,false,false)
                        }
                        [8,6]=>{
                            let is_self_arp=b.len()>=42&&b[20..22]==[0,1]&&(b[38..42]==local||b[38]==127);
                            (is_self_arp,is_self_arp,false,false)
                        }
                        _=>(false,false,false,false),
                    }
                }
            };
            if !is_self{
                self.looped[3]+=1;
                if keep_n!=read_i{self.adapter.tx.live[keep_n]=slot_idx;}
                keep_n+=1;
                continue;
            }
            if self.adapter.rx_is_full(){
                self.looped[2]+=1;
                if keep_n!=read_i{self.adapter.tx.live[keep_n]=slot_idx;}
                keep_n+=1;
                continue;
            }
            self.looped[if is_self_arp{0}else{1}]+=1;
            let removed=slot_idx as usize;
            let src_len=self.adapter.tx.slots[removed].length;
            let rx_slot=self.adapter.rx.push_slot_mut().expect("RX_NOT_FULL");
            rx_slot.length=src_len;
            rx_slot.bytes[..src_len].copy_from_slice(&self.adapter.tx.slots[removed].bytes[..src_len]);
            if is_self_arp{
                let target_ip:[u8;4]=[rx_slot.bytes[38],rx_slot.bytes[39],rx_slot.bytes[40],rx_slot.bytes[41]];
                rx_slot.bytes[0..6].copy_from_slice(&mac.0);
                rx_slot.bytes[6..12].copy_from_slice(&mac.0);
                rx_slot.bytes[20..22].copy_from_slice(&[0,2]);
                rx_slot.bytes[22..28].copy_from_slice(&mac.0);
                rx_slot.bytes[28..32].copy_from_slice(&target_ip);
                rx_slot.bytes[32..38].copy_from_slice(&mac.0);
                rx_slot.bytes[38..42].copy_from_slice(&local);
            }else if !is_self_v6||v6_dst_own{
                rx_slot.bytes[0..6].copy_from_slice(&mac.0);
            }
            self.adapter.tx.free.push(slot_idx);
        }
        if keep_n<total{
            self.adapter.tx.live.truncate(keep_n);
        }
    }
    /// A flow that ended (aborted, or timed out) owes its peer a reset, and smoltcp
    /// retries it until it goes out. When the peer's link address never answers, that
    /// retry asks for it every second forever, and the interface asks for one neighbor
    /// at a time: every other flow waiting on a neighbor (an IPv6 connect after SLAAC,
    /// say) would wait behind it for good. A reset still unsent after a short grace is
    /// dropped, as a peer that can't be reached can't take it anyway.
    fn forget_unsent_resets(&mut self,now:u64){
        let owed=&mut self.owed;
        for(handle,socket) in self.flows.iter_mut(){
            let smoltcp::socket::Socket::Tcp(s)=socket else{continue};
            if s.state()!=State::Closed||s.remote_endpoint().is_none(){
                if !owed.is_empty(){
                    if let Some(i)=owed.iter().position(|(h,_)|*h==handle){owed.swap_remove(i);}
                }
                continue;
            }
            match owed.iter().position(|(h,_)|*h==handle){
                None=>owed.push((handle,now)),
                Some(i) if now.saturating_sub(owed[i].1)>=RESET_GRACE_MS=>{owed.swap_remove(i);let _=s.listen(IpListenEndpoint{addr:None,port:1});s.abort();},
                Some(_)=>{},
            }
        }
    }
    /// Stateless DHCPv6: once a router says other configuration comes from DHCPv6, ask
    /// for the resolvers with an Information-Request, retrying with backoff, and again
    /// when the answer's refresh time runs out.
    fn open_poll_dhcp6(&mut self){
        let now=self.last;
        #[allow(irrefutable_let_patterns)]
        let HardwareAddress::Ethernet(mac)=self.iface.hardware_addr() else{return};
        let Some(open)=self.open.as_mut() else{return};
        let six=&mut open.six;
        let socket=self.flows.get_mut::<udp::Socket>(six.dhcp6);
        while let Ok((bytes,_))=socket.recv(){
            if !six.ask{continue;}
            if let Some(info)=v6config::reply(six.xid,mac.0,bytes){
                six.dhcp_resolvers=info.resolvers;six.ask=false;
                six.refresh_at=Some(now.saturating_add(info.refresh_s as u64*1000));
            }
        }
        if !six.ask&&six.refresh_at.is_some_and(|at|now>=at){six.refresh_at=None;six.start(now,self.seed);}
        if six.ask&&now>=six.next_at{
            let message=v6config::information_request(six.xid,mac.0,now-six.started);
            let to=(IpAddress::Ipv6(Ipv6Address::from(v6config::ALL_SERVERS)),v6config::SERVER_PORT);
            if socket.send_slice(&message,to).is_ok(){
                let jitter=((self.seed^six.xid as u64^now)%201)as i64-100;
                six.timeout=v6config::next_timeout(six.timeout,jitter);six.next_at=now.saturating_add(six.timeout);
            }
        }
    }
}

#[cfg(test)] mod tests;

#[cfg(test)]
mod applied_gateway_tests {
    use super::*;
    use alloc::boxed::Box;
    use smoltcp::iface::Route;
    use smoltcp::wire::Ipv6Cidr;

    fn open_engine() -> Engine<'static> {
        let mut e = Engine::new(
            sex_net_config::Config::CONTROLLED,
            [0x52, 0x54, 0, 0x12, 0x34, 0x56],
            0,
            0x7365786f735f3736,
            Box::leak(Box::new([0; FLOW_BYTES])),
            Box::leak(Box::new([0; FLOW_BYTES])),
            Box::leak(Box::new([0; FLOW_BYTES])),
            Box::leak(Box::new([0; FLOW_BYTES])),
            Box::leak(Box::new([DnsMetadata::EMPTY])),
            Box::leak(Box::new([0; DNS_BYTES])),
            Box::leak(Box::new([DnsMetadata::EMPTY])),
            Box::leak(Box::new([0; DNS_BYTES])),
        )
        .unwrap();
        e.open_attach(OpenBuffers {
            dns_rx_meta: Box::leak(Box::new([DnsMetadata::EMPTY; 2])),
            dns_rx: Box::leak(Box::new([0; 1024])),
            dns_tx_meta: Box::leak(Box::new([DnsMetadata::EMPTY; 2])),
            dns_tx: Box::leak(Box::new([0; 1024])),
        })
        .unwrap();
        e
    }

    #[test]
    fn applied_gateway_clears_on_route_table_full_and_recovers() {
        let mut e = open_engine();
        let gw1 = Ipv4Address::new(10, 0, 2, 2);
        let gw2 = Ipv4Address::new(192, 168, 1, 1);
        assert_eq!(e.open.as_ref().unwrap().applied_gateway, Some(gw1));

        // Fill route table to ROUTE_CAPACITY (2) with IPv6 routes so IPv4 add fails.
        e.iface.routes_mut().update(|routes| {
            routes.clear();
            let _ = routes.push(Route::new_ipv6_gateway(Ipv6Address::new(0xfe80, 0, 0, 0, 0, 0, 0, 1)));
            let _ = routes.push(Route {
                cidr: IpCidr::Ipv6(Ipv6Cidr::new(Ipv6Address::new(0x2001, 0xdb8, 0, 0, 0, 0, 0, 0), 32)),
                via_router: IpAddress::Ipv6(Ipv6Address::new(0xfe80, 0, 0, 0, 0, 0, 0, 2)),
                preferred_until: None,
                expires_at: None,
            });
        });

        // RouteTableFull during DHCP gateway install must clear applied_gateway (not cache stale gw2).
        e.apply_ipv4_gateway(gw2);
        assert_eq!(e.open.as_ref().unwrap().applied_gateway, None);
        assert!(e.iface.routes().get_default_ipv4_route().is_none());

        // Once room opens, retrying the same gw2 installs it cleanly.
        e.iface.routes_mut().update(|routes| { routes.pop(); });
        e.apply_ipv4_gateway(gw2);
        assert_eq!(e.open.as_ref().unwrap().applied_gateway, Some(gw2));
        assert_eq!(e.iface.routes().get_default_ipv4_route().unwrap().via_router, IpAddress::Ipv4(gw2));

        // If advance() fails to restore IPv4 default route during RA step-aside (e.g. route table full),
        // applied_gateway must also clear so subsequent DHCP renewals recover.
        e.iface.routes_mut().update(|routes| {
            let _ = routes.push(Route::new_ipv6_gateway(Ipv6Address::new(0xfe80, 0, 0, 0, 0, 0, 0, 1)));
        });
        // Simulate step-aside where v4 route is removed and table becomes full (no v4 left):
        e.iface.routes_mut().remove_default_ipv4_route();
        e.open.as_mut().unwrap().slaac_ra_seq = 1;
        e.advance(1);
        assert_eq!(e.open.as_ref().unwrap().applied_gateway, None);
    }

    #[test]
    fn applied_gateway_clears_on_dhcp_deconfigured_and_allows_reinstall() {
        let mut e = open_engine();
        let gw = Ipv4Address::new(10, 0, 2, 2);
        assert_eq!(e.open.as_ref().unwrap().applied_gateway, Some(gw));

        // Simulate DHCP deconfiguration + external route removal.
        e.on_dhcp_deconfigured();
        assert_eq!(e.open.as_ref().unwrap().applied_gateway, None);
        e.iface.routes_mut().remove_default_ipv4_route();
        assert!(e.iface.routes().get_default_ipv4_route().is_none());

        // Re-acquiring the exact same gateway must re-add the route rather than skipping it.
        e.apply_ipv4_gateway(gw);
        assert_eq!(e.open.as_ref().unwrap().applied_gateway, Some(gw));
        assert_eq!(e.iface.routes().get_default_ipv4_route().unwrap().via_router, IpAddress::Ipv4(gw));
    }
}
