// SPDX-License-Identifier: GPL-3.0-only
//! X9 file operations for an xsh stream and same-host zero-copy SASOS rings,
//! held to the key's caps.
//!
//! Over `xsh` streams, SXP frames carry a 4-byte big-endian length prefix and
//! dispatch through reusable [`X9SlabPool`] buffers without per-stream or
//! per-request `vec![0u8; MAX_RESPONSE]` heap allocations.
//!
//! On the same-host SASOS fast path, [`X9RingServer`] validates and dispatches
//! `SXP9` frames directly out of [`PkuArena`] shared memory via lock-free
//! [`Sxp9Ring`] descriptor rings with zero payload copies.
//!
//! Uploads are staged (`StageOpen`/`StageChunk`/`CommitPath`): bytes go to
//! `/.x9-stage/<checksum>-<size>`, and the file is moved to its name in one step once
//! it is whole and its BLAKE3 matches.
use crate::caps::{clean_cow, CapSet, Ops};
use crate::files::{Files, FsErr, Meta};
pub use crate::x9ring::{
    compute_pkru_for_domain, default_slab_pool, validate_frame_for_pku, AlignedBuf, PkuArena,
    PkuArenaErr, PkuArenaGrant, RingErr, ShmSlotDesc, SlabLease, Sxp9Ring, X9SlabPool,
    ZeroCopyArenaHandle, MAX_BATCH, PKU_AD_BIT, PKU_WD_BIT, RING_SLOTS,
};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use sxp_cap::{CapToken, NodeId, Rights};
use sxp_ns::{DirListing, Namespace, NsError, Session};
use sxp_wire::payload::node_kind;
use sxp_wire::{flags, node_mode, FrameView, MimeType, NodeStat, Opcode};

pub type SharedFiles = Rc<RefCell<Box<dyn Files>>>;
pub type Clock = Rc<dyn Fn() -> u64>;

const MOUNT: &str = "/share";
pub(crate) const STAGE_DIR: &str = ".x9-stage";
const STAGE_PREFIX: &str = "/.x9-stage";
const STAGE_SUBPREFIX: &str = "/.x9-stage/";
/// The longest request, and the longest response.
pub const MAX_REQUEST: usize = 512 << 10;
pub const MAX_RESPONSE: usize = 1 << 20;
const MAX_READ: usize = 256 << 10;
/// Uploads one stream may have staged at once (SFTP allows 64 handles).
const MAX_STAGES: usize = 64;

fn fs(e: FsErr) -> NsError {
    match e {
        FsErr::NotFound => NsError::NotFound,
        FsErr::Exists => NsError::Exists,
        FsErr::Denied => NsError::PermissionDenied,
        FsErr::NotEmpty => NsError::NotEmpty,
        FsErr::Failed => NsError::ReadOnly,
    }
}

/// The shared folder as an X9 namespace, for one key.
pub struct CapFiles {
    files: SharedFiles,
    caps: Rc<CapSet>,
    clock: Clock,
    /// Uploads under way: stage key -> (upload id, bytes so far).
    stages: HashMap<String, (u64, u64)>,
}

impl CapFiles {
    pub fn new(files: SharedFiles, caps: Rc<CapSet>, clock: Clock) -> Self {
        Self {
            files,
            caps,
            clock,
            stages: HashMap::new(),
        }
    }

    /// The path in the shared folder for an X9 path. The stage folder is not a place.
    fn at(path: &str) -> Result<Cow<'_, str>, NsError> {
        match clean_cow(path).ok_or(NsError::PermissionDenied)? {
            Cow::Borrowed(p) => {
                let rest = if p == MOUNT {
                    "/"
                } else {
                    p.strip_prefix(MOUNT)
                        .filter(|r| r.starts_with('/'))
                        .ok_or(NsError::NotFound)?
                };
                if rest == STAGE_PREFIX || rest.starts_with(STAGE_SUBPREFIX) {
                    return Err(NsError::NotFound);
                }
                Ok(Cow::Borrowed(rest))
            }
            Cow::Owned(mut p) => {
                if p == MOUNT {
                    return Ok(Cow::Borrowed("/"));
                }
                if !p.starts_with(MOUNT) || p.as_bytes().get(MOUNT.len()) != Some(&b'/') {
                    return Err(NsError::NotFound);
                }
                let rest = &p[MOUNT.len()..];
                if rest == STAGE_PREFIX || rest.starts_with(STAGE_SUBPREFIX) {
                    return Err(NsError::NotFound);
                }
                p.replace_range(..MOUNT.len(), "");
                Ok(Cow::Owned(p))
            }
        }
    }
    fn can(&self, path: &str, need: Ops) -> bool {
        self.caps.allows(path, need, (self.clock)())
    }
    fn need(&self, path: &str, need: Ops) -> Result<(), NsError> {
        if self.can(path, need) {
            Ok(())
        } else {
            Err(NsError::PermissionDenied)
        }
    }
    /// May the key see that `path` is there: it may read it, or it leads to a folder it may use.
    fn visible(&self, path: &str) -> bool {
        self.can(path, Ops::R) || self.caps.leads_to_grant(path, (self.clock)())
    }
    #[inline]
    fn validate_stage_key(key: &str) -> Result<(), NsError> {
        if key.is_empty()
            || key.len() > 80
            || !key.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-')
        {
            return Err(NsError::InvalidBody);
        }
        Ok(())
    }
    fn stage_file(key: &str) -> Result<String, NsError> {
        Self::validate_stage_key(key)?;
        let mut s = String::with_capacity(STAGE_SUBPREFIX.len() + key.len());
        s.push_str(STAGE_SUBPREFIX);
        s.push_str(key);
        Ok(s)
    }
    fn entry(name: String, m: &Meta) -> DirListing {
        DirListing {
            name,
            kind: if m.dir {
                node_kind::DIR
            } else {
                node_kind::FILE
            },
            size: if m.dir { 0 } else { m.size },
            mtime: m.mtime,
        }
    }
}

impl Drop for CapFiles {
    fn drop(&mut self) {
        let mut files = self.files.borrow_mut();
        for (_, (id, _)) in std::mem::take(&mut self.stages) {
            files.upload_abort(id);
        }
    }
}

impl Namespace for CapFiles {
    fn read(&self, path: &str, offset: usize, max_len: usize) -> Result<Vec<u8>, NsError> {
        let p = Self::at(path)?;
        self.need(&p, Ops::R)?;
        let files = self.files.borrow();
        if files.stat(&p).map_err(fs)?.dir {
            return Err(NsError::NotFound);
        }
        files
            .read(&p, offset as u64, max_len.min(MAX_READ))
            .map_err(fs)
    }
    fn write(&mut self, _: &str, _: &[u8]) -> Result<usize, NsError> {
        Err(NsError::Unsupported)
    }
    fn exists(&self, path: &str) -> bool {
        Self::at(path).is_ok_and(|p| self.visible(&p) && self.files.borrow().stat(&p).is_ok())
    }
    fn list(&self, prefix: &str) -> Vec<String> {
        let base = prefix.trim_end_matches('/');
        self.list_dir(prefix)
            .map(|v| v.into_iter().map(|e| format!("{base}/{}", e.name)).collect())
            .unwrap_or_default()
    }
    fn stat(&self, path: &str) -> Result<NodeStat, NsError> {
        let p = Self::at(path)?;
        if !self.visible(&p) {
            return Err(NsError::PermissionDenied);
        }
        let m = self.files.borrow().stat(&p).map_err(fs)?;
        Ok(NodeStat {
            size: if m.dir { 0 } else { m.size },
            mtime: m.mtime,
            etag: [0; 32],
            mime: MimeType::OctetStream as u16,
            mode: node_mode::READABLE | node_mode::WRITABLE,
            reserved: [0; 12],
        })
    }
    fn create(&mut self, path: &str, dir: bool) -> Result<(), NsError> {
        let p = Self::at(path)?;
        self.need(&p, Ops::C)?;
        let mut files = self.files.borrow_mut();
        if dir {
            return files.mkdir(&p).map_err(fs);
        }
        let id = files.upload_begin(&p).map_err(fs)?;
        files.upload_commit(id, false).map_err(fs)
    }
    fn unlink(&mut self, path: &str) -> Result<(), NsError> {
        let p = Self::at(path)?;
        self.need(&p, Ops::D)?;
        let mut files = self.files.borrow_mut();
        if files.stat(&p).map_err(fs)?.dir {
            files.remove_dir(&p).map_err(fs)
        } else {
            files.remove_file(&p).map_err(fs)
        }
    }
    fn rename(&mut self, from: &str, to: &str, replace: bool) -> Result<(), NsError> {
        let (from, to) = (Self::at(from)?, Self::at(to)?);
        self.need(&from, Ops::D)?;
        self.need(&to, Ops::C)?;
        let mut files = self.files.borrow_mut();
        if files.stat(&to).is_ok() {
            if !replace {
                return Err(NsError::Exists);
            }
            if !self.caps.allows(&to, Ops::D, (self.clock)()) {
                return Err(NsError::PermissionDenied);
            }
        }
        files.rename(&from, &to, replace).map_err(fs)
    }
    fn list_dir(&self, path: &str) -> Result<Vec<DirListing>, NsError> {
        let p = Self::at(path)?;
        let now = (self.clock)();
        let full = self.caps.allows(&p, Ops::R, now);
        if !full && !self.caps.leads_to_grant(&p, now) {
            return Err(NsError::PermissionDenied);
        }
        let entries = self.files.borrow().list(&p).map_err(fs)?;
        let mut out = Vec::with_capacity(if full { entries.len() } else { 0 });
        for (name, m) in entries {
            if p == "/" && name == STAGE_DIR {
                continue;
            }
            // Above a granted folder only the way down shows.
            if full
                || self.caps.leads_to_grant_child(&p, &name, now)
                || self.caps.allows_child(&p, &name, Ops::R, now)
            {
                out.push(Self::entry(name, &m));
            }
        }
        if !out.windows(2).all(|w| w[0].name <= w[1].name) {
            out.sort_by(|a, b| a.name.cmp(&b.name));
        }
        Ok(out)
    }
    fn stage_len(&self, key: &str) -> Result<u64, NsError> {
        Self::validate_stage_key(key)?;
        Ok(self.stages.get(key).map_or(0, |s| s.1))
    }
    fn stage_append(&mut self, key: &str, data: &[u8]) -> Result<u64, NsError> {
        Self::validate_stage_key(key)?;
        // Only a key that may write somewhere may stage bytes at all.
        let now = (self.clock)();
        if !self
            .caps
            .files
            .iter()
            .any(|c| c.ops.contains(Ops::W) && c.expires.is_none_or(|e| now <= e))
        {
            return Err(NsError::PermissionDenied);
        }
        let mut files = self.files.borrow_mut();
        if let Some(entry) = self.stages.get_mut(key) {
            let (id, have) = *entry;
            if let Err(e) = files.upload_append(id, data) {
                files.upload_abort(id);
                self.stages.remove(key);
                return Err(fs(e));
            }
            let Some(new_have) = have.checked_add(data.len() as u64) else {
                files.upload_abort(id);
                self.stages.remove(key);
                return Err(NsError::InvalidBody);
            };
            entry.1 = new_have;
            return Ok(new_have);
        }
        // Each stage holds an open upload: a stream gets a bounded number.
        if self.stages.len() >= MAX_STAGES {
            return Err(NsError::ReadOnly);
        }
        let file = Self::stage_file(key)?;
        match files.mkdir(STAGE_PREFIX) {
            Ok(()) | Err(FsErr::Exists) => {}
            Err(e) => return Err(fs(e)),
        }
        let id = files.upload_begin(&file).map_err(fs)?;
        if let Err(e) = files.upload_append(id, data) {
            files.upload_abort(id);
            return Err(fs(e));
        }
        let have = data.len() as u64;
        self.stages.insert(key.to_string(), (id, have));
        Ok(have)
    }
    fn stage_read(&self, _: &str, _: u64, _: usize) -> Result<Vec<u8>, NsError> {
        Err(NsError::Unsupported)
    }
    fn stage_commit(&mut self, key: &str, path: &str, replace: bool) -> Result<(), NsError> {
        let file = Self::stage_file(key)?;
        let p = Self::at(path)?;
        self.need(&p, Ops::W.union(Ops::C))?;
        let mut files = self.files.borrow_mut();
        if files.stat(&p).is_ok() {
            if !replace {
                return Err(NsError::Exists);
            }
            if !self.caps.allows(&p, Ops::D, (self.clock)()) {
                return Err(NsError::PermissionDenied);
            }
        }
        let id = match self.stages.remove(key) {
            Some((id, _)) => id,
            // An empty file: nothing was appended.
            None => {
                match files.mkdir(STAGE_PREFIX) {
                    Ok(()) | Err(FsErr::Exists) => {}
                    Err(e) => return Err(fs(e)),
                }
                files.upload_begin(&file).map_err(fs)?
            }
        };
        files.upload_commit(id, true).map_err(fs)?;
        files.rename(&file, &p, replace).map_err(|e| {
            let _ = files.remove_file(&file);
            fs(e)
        })
    }
    fn stage_abort(&mut self, key: &str) -> Result<(), NsError> {
        if let Some((id, _)) = self.stages.remove(key) {
            self.files.borrow_mut().upload_abort(id);
        }
        Ok(())
    }
}

/// Only file operations are served: a client cannot swap the stream's rights for a
/// token of its own (`Attach`) or mint tokens (`CapGrant`).
fn offered(op: Opcode) -> bool {
    use Opcode::*;
    matches!(
        op,
        Walk | Read | Stat | Clunk | Create | Unlink | Rename | StageOpen | StageChunk | CommitPath | List
    )
}

fn dispatch_session_frame(
    session: &mut Session<CapFiles>,
    now_secs: u64,
    req_frame: &[u8],
    resp_buf: &mut [u8],
) -> Result<usize, &'static str> {
    if req_frame.len() > MAX_REQUEST {
        return Err("that request is too long");
    }
    let view =
        FrameView::parse_and_validate(req_frame).map_err(|_| "that is not an X9 request")?;
    if !view
        .ops()
        .all(|op| op.header.opcode_enum().is_ok_and(offered))
    {
        return Err("this stream serves file operations only");
    }
    session
        .dispatch(req_frame, resp_buf, now_secs)
        .map_err(|_| "that request asks for too much at once")
}

/// One xsh stream of X9 file operations backed by a reusable [`X9SlabPool`].
pub struct X9Stream {
    session: Session<CapFiles>,
    have: Vec<u8>,
    have_head: usize,
    slab_pool: Rc<RefCell<X9SlabPool>>,
    clock: Clock,
}

impl X9Stream {
    /// Create a stream sharing the thread-local reusable [`X9SlabPool`].
    /// Allocates 0 `MAX_RESPONSE` buffers per stream.
    pub fn new(files: SharedFiles, caps: Rc<CapSet>, clock: Clock) -> Self {
        Self::new_with_slab_pool(files, caps, clock, default_slab_pool())
    }

    /// Create a stream backed by an explicit shared [`X9SlabPool`].
    pub fn new_with_slab_pool(
        files: SharedFiles,
        caps: Rc<CapSet>,
        clock: Clock,
        slab_pool: Rc<RefCell<X9SlabPool>>,
    ) -> Self {
        // The session's own token is wide: the caps are checked by `CapFiles`, call by call.
        let rights = Rights(Rights::READ.0 | Rights::WRITE.0 | Rights::CREATE.0 | Rights::DELETE.0);
        let token = CapToken::mint(NodeId::ANY, NodeId::ANY, rights, 0, 0, MOUNT)
            .expect("the mount is a good prefix");
        Self {
            session: Session::new(token, CapFiles::new(files, caps, clock.clone())),
            have: Vec::new(),
            have_head: 0,
            slab_pool,
            clock,
        }
    }

    /// Borrow the underlying [`X9SlabPool`].
    #[inline]
    pub fn slab_pool(&self) -> &Rc<RefCell<X9SlabPool>> {
        &self.slab_pool
    }

    /// Validate and dispatch a single raw `SXP9` frame in-place directly into
    /// `resp_buf` without allocating or copying into a temporary slab.
    pub fn dispatch_frame_in_place(
        &mut self,
        req_frame: &[u8],
        resp_buf: &mut [u8],
    ) -> Result<usize, &'static str> {
        dispatch_session_frame(&mut self.session, (self.clock)(), req_frame, resp_buf)
    }

    /// Takes bytes from the stream and appends length-prefixed responses into
    /// caller-owned `out` using the reusable slab pool (zero per-stream/per-request
    /// `MAX_RESPONSE` allocations).
    pub fn receive_into_vec(
        &mut self,
        bytes: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), &'static str> {
        self.receive_with(bytes, |chunk| {
            out.extend_from_slice(chunk);
            Ok(())
        })
    }

    /// Takes bytes from the stream and writes length-prefixed responses directly
    /// into caller-provided `out`, returning total bytes written with zero heap
    /// allocation for response framing.
    pub fn receive_into_slice(
        &mut self,
        bytes: &[u8],
        out: &mut [u8],
    ) -> Result<usize, &'static str> {
        let mut written = 0usize;
        self.receive_with(bytes, |chunk| {
            let end = written
                .checked_add(chunk.len())
                .ok_or("response buffer too small")?;
            if end > out.len() {
                return Err("response buffer too small");
            }
            out[written..end].copy_from_slice(chunk);
            written = end;
            Ok(())
        })?;
        Ok(written)
    }

    /// Takes bytes from the stream; returns the bytes to send back. `Err` ends the stream.
    pub fn receive(&mut self, bytes: &[u8]) -> Result<Vec<u8>, &'static str> {
        let mut out = Vec::new();
        self.receive_into_vec(bytes, &mut out)?;
        Ok(out)
    }

    fn receive_with<F>(&mut self, mut bytes: &[u8], mut emit: F) -> Result<(), &'static str>
    where
        F: FnMut(&[u8]) -> Result<(), &'static str>,
    {
        let mut slab: Option<SlabLease> = None;

        // Buffered path: complete the pending partial frame header-first so a
        // split-header oversized frame is rejected before copying payload bytes.
        if self.have_head < self.have.len() {
            if self.have_head > 0 {
                let unread = self.have.len() - self.have_head;
                self.have.copy_within(self.have_head.., 0);
                self.have.truncate(unread);
                self.have_head = 0;
            }
            if self.have.len() < 4 {
                let take = (4 - self.have.len()).min(bytes.len());
                self.have.extend_from_slice(&bytes[..take]);
                bytes = &bytes[take..];
                if self.have.len() < 4 {
                    return Ok(());
                }
            }
            let len = u32::from_be_bytes([
                self.have[0],
                self.have[1],
                self.have[2],
                self.have[3],
            ]) as usize;
            if len > MAX_REQUEST {
                self.have.clear();
                self.have_head = 0;
                return Err("that request is too long");
            }
            let total = 4usize.checked_add(len).ok_or_else(|| {
                self.have.clear();
                self.have_head = 0;
                "that request is too long"
            })?;
            let need = total.saturating_sub(self.have.len());
            if bytes.len() < need {
                self.have.extend_from_slice(bytes);
                return Ok(());
            }
            self.have.extend_from_slice(&bytes[..need]);
            bytes = &bytes[need..];
            let resp = slab.get_or_insert_with(|| X9SlabPool::lease(&self.slab_pool));
            let res = dispatch_session_frame(
                &mut self.session,
                (self.clock)(),
                &self.have[4..total],
                resp,
            );
            self.have_head = 0;
            self.have.clear();
            let n = res?;
            emit(&(n as u32).to_be_bytes())?;
            emit(&resp[..n])?;
        } else {
            self.have_head = 0;
            self.have.clear();
        }

        // Fast path: validate & dispatch complete frames directly from `bytes`
        // without copying into `self.have`.
        while bytes.len() >= 4 {
            let len = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
            if len > MAX_REQUEST {
                return Err("that request is too long");
            }
            let total = 4usize.checked_add(len).ok_or("that request is too long")?;
            if bytes.len() < total {
                break;
            }
            let request = &bytes[4..total];
            let resp = slab.get_or_insert_with(|| X9SlabPool::lease(&self.slab_pool));
            let n = self.dispatch_frame_in_place(request, resp)?;
            emit(&(n as u32).to_be_bytes())?;
            emit(&resp[..n])?;
            bytes = &bytes[total..];
        }
        if !bytes.is_empty() {
            self.have.extend_from_slice(bytes);
        }
        Ok(())
    }
}

/// Same-host zero-copy `Sxp9Ring` / `PkuArena` server for local SexOS consumers
/// (`kaleidoscope`, `sex-ops`, `sexfiles`), serving `CapFiles` with 0 payload copies.
pub struct X9RingServer {
    session: Session<CapFiles>,
    files: SharedFiles,
    caps: Rc<CapSet>,
    pku_domain: u32,
    clock: Clock,
}

impl X9RingServer {
    /// Construct a zero-copy ring server bound to `pku_domain` (`1..=15`).
    pub fn new(
        files: SharedFiles,
        caps: Rc<CapSet>,
        clock: Clock,
        pku_domain: u32,
    ) -> Result<Self, PkuArenaErr> {
        let key = if pku_domain == 0 {
            return Err(PkuArenaErr::ReservedKeyZero);
        } else {
            u8::try_from(pku_domain).map_err(|_| PkuArenaErr::KeyOutOfRange)?
        };
        let _ = compute_pkru_for_domain(key, 0b1)?;

        let rights = Rights(Rights::READ.0 | Rights::WRITE.0 | Rights::CREATE.0 | Rights::DELETE.0);
        let token = CapToken::mint(NodeId::ANY, NodeId::ANY, rights, pku_domain, 0, MOUNT)
            .expect("the mount is a good prefix");
        let ns = CapFiles::new(files.clone(), caps.clone(), clock.clone());
        Ok(Self {
            session: Session::new(token, ns),
            files,
            caps,
            pku_domain,
            clock,
        })
    }

    #[inline]
    pub fn pku_domain(&self) -> u32 {
        self.pku_domain
    }

    /// Validate an 8-byte-aligned `SXP9` request frame in-place, enforce PKU domain
    /// and allowed file opcodes, and write the response directly into `resp_buf`.
    pub fn dispatch_zero_copy(
        &mut self,
        req_buf: &[u8],
        resp_buf: &mut [u8],
    ) -> Result<usize, PkuArenaErr> {
        if req_buf.len() > MAX_REQUEST {
            return Err(PkuArenaErr::OversizedFrame {
                len: req_buf.len(),
                max: MAX_REQUEST,
            });
        }
        let (view, _grant) = validate_frame_for_pku(req_buf, 0, self.pku_domain)?;
        if !view
            .ops()
            .all(|op| op.header.opcode_enum().is_ok_and(offered))
        {
            return Err(PkuArenaErr::UnsupportedOpcode);
        }
        self.session
            .dispatch(req_buf, resp_buf, (self.clock)())
            .map_err(|_| PkuArenaErr::DispatchFailed)
    }

    /// Pop up to `min(MAX_BATCH, tx_ring.free_slots())` request descriptors from
    /// `rx_ring`, validate/dispatch each in-place from `req_arena` into
    /// non-overlapping `[slot_idx * resp_stride .. (slot_idx + 1) * resp_stride]`
    /// slices of `resp_arena`, and push completion descriptors to `tx_ring`.
    pub fn dispatch_ring_batch(
        &mut self,
        req_arena: &PkuArena,
        resp_arena: &mut PkuArena,
        resp_stride: usize,
        rx_ring: &Sxp9Ring,
        tx_ring: &Sxp9Ring,
    ) -> Result<usize, PkuArenaErr> {
        if resp_arena.is_sealed() {
            return Err(PkuArenaErr::ReadOnlyArena);
        }
        if resp_stride < 64 || !resp_stride.is_multiple_of(8) {
            return Err(PkuArenaErr::InvalidStride);
        }
        let required_arena = RING_SLOTS
            .checked_mul(resp_stride)
            .ok_or(PkuArenaErr::InvalidStride)?;
        if required_arena > resp_arena.capacity() {
            return Err(PkuArenaErr::OutOfBounds);
        }
        if req_arena.pku_domain() != self.pku_domain {
            return Err(PkuArenaErr::PkuMismatch {
                expected: self.pku_domain,
                got: req_arena.pku_domain(),
            });
        }
        if resp_arena.pku_domain() != self.pku_domain {
            return Err(PkuArenaErr::PkuMismatch {
                expected: self.pku_domain,
                got: resp_arena.pku_domain(),
            });
        }

        // Pre-pop backpressure: never pop rx_ring if tx_ring has no room.
        let pop_cap = MAX_BATCH.min(tx_ring.free_slots());
        if pop_cap == 0 || rx_ring.is_empty() {
            return Ok(0);
        }

        let zero = ShmSlotDesc {
            seq: 0,
            epoch: 0,
            offset: 0,
            len: 0,
            pku_domain: 0,
            flags: 0,
        };
        let mut rx_batch = [zero; MAX_BATCH];
        let popped = rx_ring.pop_batch(&mut rx_batch[..pop_cap]);
        if popped == 0 {
            return Ok(0);
        }

        let mut tx_batch = [zero; MAX_BATCH];
        let mut dispatched = 0usize;

        for (i, desc) in rx_batch[..popped].iter().enumerate() {
            let start = desc.offset as usize;
            if !start.is_multiple_of(8) {
                if dispatched > 0 {
                    let _ = tx_ring.push_batch(&tx_batch[..dispatched]);
                }
                return Err(PkuArenaErr::UnalignedFrame);
            }
            let len = desc.len as usize;
            if len > MAX_REQUEST {
                if dispatched > 0 {
                    let _ = tx_ring.push_batch(&tx_batch[..dispatched]);
                }
                return Err(PkuArenaErr::OversizedFrame {
                    len,
                    max: MAX_REQUEST,
                });
            }
            let end = match start.checked_add(len) {
                Some(e) if e <= req_arena.capacity() => e,
                _ => {
                    if dispatched > 0 {
                        let _ = tx_ring.push_batch(&tx_batch[..dispatched]);
                    }
                    return Err(PkuArenaErr::OutOfBounds);
                }
            };
            if desc.pku_domain != self.pku_domain {
                if dispatched > 0 {
                    let _ = tx_ring.push_batch(&tx_batch[..dispatched]);
                }
                return Err(PkuArenaErr::PkuMismatch {
                    expected: self.pku_domain,
                    got: desc.pku_domain,
                });
            }

            let slot_idx = (desc.seq as usize) % RING_SLOTS;
            let resp_offset = slot_idx * resp_stride;
            let req_slice = &req_arena.as_slice()[start..end];
            let resp_slice =
                &mut resp_arena.as_mut_slice()?[resp_offset..resp_offset + resp_stride];

            let resp_len = match self.dispatch_zero_copy(req_slice, resp_slice) {
                Ok(n) => n,
                Err(e) => {
                    if dispatched > 0 {
                        let _ = tx_ring.push_batch(&tx_batch[..dispatched]);
                    }
                    return Err(e);
                }
            };

            let resp_offset_u32 =
                u32::try_from(resp_offset).map_err(|_| PkuArenaErr::OutOfBounds)?;
            let resp_len_u32 = u32::try_from(resp_len).map_err(|_| PkuArenaErr::OutOfBounds)?;

            tx_batch[i] = ShmSlotDesc {
                seq: desc.seq,
                epoch: desc.epoch,
                offset: resp_offset_u32,
                len: resp_len_u32,
                pku_domain: self.pku_domain,
                flags: u32::from(flags::RESPONSE | flags::PKU_HANDOFF),
            };
            dispatched += 1;
        }

        let pushed = tx_ring.push_batch(&tx_batch[..dispatched])?;
        Ok(pushed)
    }

    /// Materialize a cap-checked file slice once into `arena` at `arena_offset`,
    /// returning a [`ZeroCopyArenaHandle`] that local SexOS consumers can resolve
    /// via [`PkuArena::resolve_slice`] with 0 payload copies.
    pub fn stage_file_into_arena(
        &self,
        path: &str,
        file_offset: u64,
        max_len: usize,
        arena: &mut PkuArena,
        arena_offset: usize,
    ) -> Result<ZeroCopyArenaHandle, PkuArenaErr> {
        if arena.pku_domain() != self.pku_domain {
            return Err(PkuArenaErr::PkuMismatch {
                expected: self.pku_domain,
                got: arena.pku_domain(),
            });
        }
        let rel = CapFiles::at(path).map_err(|e| match e {
            NsError::NotFound => PkuArenaErr::FsNotFound,
            _ => PkuArenaErr::FsPermissionDenied,
        })?;
        if !self.caps.allows(&rel, Ops::R, (self.clock)()) {
            return Err(PkuArenaErr::FsPermissionDenied);
        }
        let files = self.files.borrow();
        let meta = files.stat(&rel).map_err(|e| match e {
            FsErr::NotFound => PkuArenaErr::FsNotFound,
            FsErr::Denied => PkuArenaErr::FsPermissionDenied,
            _ => PkuArenaErr::FsFailed,
        })?;
        if meta.dir {
            return Err(PkuArenaErr::FsNotFound);
        }
        if arena.is_sealed() {
            return Err(PkuArenaErr::ReadOnlyArena);
        }
        if arena_offset > arena.capacity() {
            return Err(PkuArenaErr::OutOfBounds);
        }
        let to_read = max_len.min(MAX_READ);
        let avail = arena.capacity() - arena_offset;
        if to_read <= avail {
            let dst = &mut arena.as_mut_slice()?[arena_offset..arena_offset + to_read];
            let n = files
                .read_into_slice(&rel, file_offset, dst)
                .map_err(|e| match e {
                    FsErr::NotFound => PkuArenaErr::FsNotFound,
                    FsErr::Denied => PkuArenaErr::FsPermissionDenied,
                    _ => PkuArenaErr::FsFailed,
                })?;
            arena.handle_for_region(arena_offset, n)
        } else {
            let data = files
                .read(&rel, file_offset, to_read)
                .map_err(|e| match e {
                    FsErr::NotFound => PkuArenaErr::FsNotFound,
                    FsErr::Denied => PkuArenaErr::FsPermissionDenied,
                    _ => PkuArenaErr::FsFailed,
                })?;
            arena.publish_at(arena_offset, &data)
        }
    }
}

#[cfg(test)]
mod zero_copy_tests {
    use super::*;
    use crate::files::StdFiles;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    use std::path::PathBuf;
    use sxp_wire::payload::ReadReq;
    use sxp_wire::{FrameWriter, Status};

    struct ThreadCountingAlloc;

    thread_local! {
        static COUNT_ACTIVE: Cell<bool> = const { Cell::new(false) };
        static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    unsafe impl GlobalAlloc for ThreadCountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let _ = COUNT_ACTIVE.try_with(|active| {
                if active.get() {
                    let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                }
            });
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let _ = COUNT_ACTIVE.try_with(|active| {
                if active.get() {
                    let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                }
            });
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let _ = COUNT_ACTIVE.try_with(|active| {
                if active.get() {
                    let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                }
            });
            unsafe { System.realloc(ptr, layout, new_size) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static GLOBAL_ALLOC: ThreadCountingAlloc = ThreadCountingAlloc;

    fn count_allocs<F: FnOnce()>(f: F) -> usize {
        ALLOC_COUNT.with(|c| c.set(0));
        COUNT_ACTIVE.with(|a| a.set(true));
        f();
        COUNT_ACTIVE.with(|a| a.set(false));
        ALLOC_COUNT.with(|c| c.get())
    }

    fn tmp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("sexgate-x9zc-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("assets")).unwrap();
        std::fs::write(d.join("assets/mesh.glb"), b"GLB_ZERO_COPY_PAYLOAD_123456").unwrap();
        std::fs::create_dir_all(d.join("secret")).unwrap();
        std::fs::write(d.join("secret/hidden"), b"TOP_SECRET").unwrap();
        d
    }

    fn make_caps() -> Rc<CapSet> {
        let caps = CapSet::parse(&["cap://sexfiles/assets?ops=rwcd".to_string()]).unwrap();
        Rc::new(caps)
    }

    fn build_walk_frame(buf: &mut [u8], session_id: u64, seq: u64, pku: u32, new_fid: u32, path: &str) -> usize {
        let mut body = [0u8; 260];
        body[..4].copy_from_slice(&new_fid.to_le_bytes());
        body[4..4 + path.len()].copy_from_slice(path.as_bytes());
        let mut w = FrameWriter::new(buf, session_id, seq, pku, flags::PKU_HANDOFF).unwrap();
        w.push_op(Opcode::Walk, 0, Status::Ok, &body[..4 + path.len()])
            .unwrap();
        w.finish().unwrap()
    }

    fn build_read_frame(buf: &mut [u8], session_id: u64, seq: u64, pku: u32, fid: u32, offset: u32, max_len: u32) -> usize {
        let mut req_body = [0u8; ReadReq::ENCODED_LEN];
        ReadReq { offset, max_len }.encode(&mut req_body).unwrap();
        let mut w = FrameWriter::new(buf, session_id, seq, pku, flags::PKU_HANDOFF).unwrap();
        w.push_op(Opcode::Read, fid, Status::Ok, &req_body).unwrap();
        w.finish().unwrap()
    }

    fn build_stat_frame(buf: &mut [u8], session_id: u64, seq: u64, pku: u32, fid: u32) -> usize {
        let mut w = FrameWriter::new(buf, session_id, seq, pku, flags::PKU_HANDOFF).unwrap();
        w.push_op(Opcode::Stat, fid, Status::Ok, &[]).unwrap();
        w.finish().unwrap()
    }

    fn framed_into(frame: &[u8], out: &mut Vec<u8>) {
        out.clear();
        out.extend_from_slice(&(frame.len() as u32).to_be_bytes());
        out.extend_from_slice(frame);
    }

    #[test]
    fn slab_pool_eliminates_per_stream_and_repeated_request_allocations() {
        let root = tmp_dir("slab");
        let files: SharedFiles = Rc::new(RefCell::new(Box::new(StdFiles::new(&root).unwrap())));
        let caps = make_caps();
        let clock: Clock = Rc::new(|| 1_000);
        let pool = Rc::new(RefCell::new(X9SlabPool::new(MAX_RESPONSE, 4)));

        // Creating 32 streams performs 0 MAX_RESPONSE slab allocations.
        let mut streams = Vec::new();
        let init_allocs = count_allocs(|| {
            for _ in 0..32 {
                streams.push(X9Stream::new_with_slab_pool(
                    files.clone(),
                    caps.clone(),
                    clock.clone(),
                    pool.clone(),
                ));
            }
        });
        assert_eq!(pool.borrow().allocations(), 0);
        assert_eq!(pool.borrow().free_slabs(), 0);
        assert!(init_allocs > 0); // only the Vec/CapFiles structs, zero 1 MiB slabs

        let mut req_raw = [0u8; 256];
        let mut framed = Vec::with_capacity(512);
        let mut out_buf = vec![0u8; 4096];

        // Walk once on stream 0 to bind fid 1.
        let wn = build_walk_frame(&mut req_raw, 1, 1, 0, 1, "share/assets/mesh.glb");
        framed_into(&req_raw[..wn], &mut framed);
        let n = streams[0].receive_into_slice(&framed, &mut out_buf).unwrap();
        assert!(n > 4);
        assert_eq!(pool.borrow().allocations(), 1);
        assert_eq!(pool.borrow().reuses(), 0);
        assert_eq!(pool.borrow().active_slabs(), 0);
        assert_eq!(pool.borrow().free_slabs(), 1);

        // Repeat 100 requests across streams: slab allocations stay at 1!
        let rn = build_read_frame(&mut req_raw, 1, 2, 0, 1, 0, 64);
        framed_into(&req_raw[..rn], &mut framed);
        for i in 0..100 {
            let s_idx = i % streams.len();
            if i < streams.len() && s_idx != 0 {
                let mut w_framed = Vec::new();
                let wn = build_walk_frame(&mut req_raw, 1, 1, 0, 1, "share/assets/mesh.glb");
                framed_into(&req_raw[..wn], &mut w_framed);
                streams[s_idx].receive_into_slice(&w_framed, &mut out_buf).unwrap();
            }
            let written = streams[s_idx].receive_into_slice(&framed, &mut out_buf).unwrap();
            let resp_len = u32::from_be_bytes([out_buf[0], out_buf[1], out_buf[2], out_buf[3]]) as usize;
            assert_eq!(written, 4 + resp_len);
            let view = FrameView::parse_and_validate(&out_buf[4..4 + resp_len]).unwrap();
            let op = view.ops().next().unwrap();
            assert_eq!(Status::from_u16(op.header.status), Status::Ok);
            assert_eq!(op.body, b"GLB_ZERO_COPY_PAYLOAD_123456");
        }

        assert_eq!(pool.borrow().allocations(), 1, "only 1 slab ever allocated across 32 streams & >100 requests");
        assert!(pool.borrow().reuses() >= 100);
        assert_eq!(pool.borrow().active_slabs(), 0);

        // Partial chunk delivery reuses the buffered path without extra slab allocations.
        let (part_a, part_b) = framed.split_at(framed.len() / 2);
        assert_eq!(streams[0].receive_into_slice(part_a, &mut out_buf).unwrap(), 0);
        let written = streams[0].receive_into_slice(part_b, &mut out_buf).unwrap();
        assert!(written > 4);
        assert_eq!(pool.borrow().allocations(), 1);

        // Zero-allocation proof for hot zero-copy primitives (slab lease, ring push/pop, frame validate, arena resolve).
        let mut arena = PkuArena::new(4096, 3).unwrap();
        let handle = arena.publish_at(0, b"ZERO_ALLOC_ASSET").unwrap();
        arena.seal_read_only();
        let ring = Sxp9Ring::new(4096);
        let sn = build_stat_frame(&mut req_raw, 7, 1, 3, 0);
        let mut aligned_req = AlignedBuf::new(256);
        aligned_req.as_mut_slice()[..sn].copy_from_slice(&req_raw[..sn]);

        let hot_allocs = count_allocs(|| {
            for seq in 1..=200u64 {
                let lease = X9SlabPool::lease(&pool);
                assert_eq!(lease.len(), MAX_RESPONSE);
                drop(lease);

                ring.push(ShmSlotDesc {
                    seq,
                    epoch: 1,
                    offset: 0,
                    len: sn as u32,
                    pku_domain: 3,
                    flags: 0,
                })
                .unwrap();
                let popped = ring.pop().unwrap();
                let (view, grant) =
                    validate_frame_for_pku(&aligned_req.as_slice()[..popped.len as usize], 0, 3)
                        .unwrap();
                assert_eq!(view.header.seq, 1);
                assert_eq!(grant.target_domain, 3);
                let resolved = arena.resolve_slice(&handle, 3).unwrap();
                assert_eq!(resolved, b"ZERO_ALLOC_ASSET");
            }
        });
        assert_eq!(hot_allocs, 0, "hot zero-copy path must perform 0 heap allocations");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_oversized_and_invalid_frames_without_allocating_slab() {
        let root = tmp_dir("oversized");
        let files: SharedFiles = Rc::new(RefCell::new(Box::new(StdFiles::new(&root).unwrap())));
        let caps = make_caps();
        let clock: Clock = Rc::new(|| 1_000);
        let pool = Rc::new(RefCell::new(X9SlabPool::new(MAX_RESPONSE, 2)));
        let mut stream = X9Stream::new_with_slab_pool(files.clone(), caps.clone(), clock.clone(), pool.clone());

        // 1. Oversized TCP/xsh length prefix rejected immediately with 0 slab allocations.
        let too_big_len = ((MAX_REQUEST + 1) as u32).to_be_bytes();
        assert_eq!(stream.receive(&too_big_len), Err("that request is too long"));
        assert_eq!(pool.borrow().allocations(), 0);

        // 2. Zero-length or truncated/corrupt SXP9 frame rejected cleanly.
        assert_eq!(stream.receive(&0u32.to_be_bytes()), Err("that is not an X9 request"));
        let bad_bytes = vec![0xFFu8; 64];
        let mut bad_framed = Vec::new();
        framed_into(&bad_bytes, &mut bad_framed);
        assert_eq!(stream.receive(&bad_framed), Err("that is not an X9 request"));

        // 3. Oversized raw slice on dispatch_frame_in_place rejected.
        let huge = vec![0u8; MAX_REQUEST + 8];
        let mut resp = [0u8; 256];
        assert_eq!(
            stream.dispatch_frame_in_place(&huge, &mut resp),
            Err("that request is too long")
        );

        // 4. Oversized frame & unaligned/wrong-PKU rejected on X9RingServer.
        let mut srv = X9RingServer::new(files, caps, clock, 4).unwrap();
        assert_eq!(
            srv.dispatch_zero_copy(&huge, &mut resp),
            Err(PkuArenaErr::OversizedFrame {
                len: MAX_REQUEST + 8,
                max: MAX_REQUEST,
            })
        );

        // Oversized descriptor on ring batch rejected.
        let req_arena = PkuArena::new(4096, 4).unwrap();
        let mut resp_arena = PkuArena::new(RING_SLOTS * 256, 4).unwrap();
        let rx = Sxp9Ring::new(4096);
        let tx = Sxp9Ring::new(resp_arena.capacity());
        // Descriptor claims length > MAX_REQUEST while fitting or failing bounds -> use oversized arena.
        let big_req_arena = PkuArena::new(MAX_REQUEST + 1024, 4).unwrap();
        let big_rx = Sxp9Ring::new(big_req_arena.capacity());
        big_rx
            .push(ShmSlotDesc {
                seq: 1,
                epoch: 1,
                offset: 0,
                len: (MAX_REQUEST + 1) as u32,
                pku_domain: 4,
                flags: 0,
            })
            .unwrap();
        assert_eq!(
            srv.dispatch_ring_batch(&big_req_arena, &mut resp_arena, 256, &big_rx, &tx),
            Err(PkuArenaErr::OversizedFrame {
                len: MAX_REQUEST + 1,
                max: MAX_REQUEST,
            })
        );
        assert!(tx.is_empty());

        // Unaligned offset rejected.
        rx.push(ShmSlotDesc {
            seq: 1,
            epoch: 1,
            offset: 4,
            len: 64,
            pku_domain: 4,
            flags: 0,
        })
        .unwrap();
        assert_eq!(
            srv.dispatch_ring_batch(&req_arena, &mut resp_arena, 256, &rx, &tx),
            Err(PkuArenaErr::UnalignedFrame)
        );

        // Reserved key 0 and out-of-range key > 15 rejected.
        assert_eq!(
            PkuArena::new(4096, 0).err(),
            Some(PkuArenaErr::ReservedKeyZero)
        );
        assert_eq!(
            PkuArena::new(4096, 16).err(),
            Some(PkuArenaErr::KeyOutOfRange)
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn ring_buffer_roundtrip_and_zero_copy_pku_arena_handoff() {
        let root = tmp_dir("ring");
        let files: SharedFiles = Rc::new(RefCell::new(Box::new(StdFiles::new(&root).unwrap())));
        let caps = make_caps();
        let clock: Clock = Rc::new(|| 1_000);

        const PKU: u32 = 5;
        const STRIDE: usize = 512;
        let mut srv = X9RingServer::new(files, caps, clock, PKU).unwrap();

        let mut req_arena = PkuArena::new(RING_SLOTS * 256, PKU).unwrap();
        let mut resp_arena = PkuArena::new(RING_SLOTS * STRIDE, PKU).unwrap();
        let rx_ring = Sxp9Ring::new(req_arena.capacity());
        let tx_ring = Sxp9Ring::new(resp_arena.capacity());

        // 1. Producer writes Walk + Read + Stat frames directly into req_arena across wraparound cycles.
        let mut seq = 1u64;
        for cycle in 0..2 {
            // Walk at offset 0 -> fid 1
            let w_off = 0usize;
            let w_len = build_walk_frame(
                &mut req_arena.as_mut_slice().unwrap()[w_off..w_off + 256],
                42,
                seq,
                PKU,
                1,
                "share/assets/mesh.glb",
            );
            rx_ring
                .push(ShmSlotDesc {
                    seq,
                    epoch: (cycle + 1) as u64,
                    offset: w_off as u32,
                    len: w_len as u32,
                    pku_domain: PKU,
                    flags: 0,
                })
                .unwrap();
            seq += 1;

            // 16 pipelined Read frames into non-overlapping req_arena slots.
            for k in 1..=16usize {
                let r_off = k * 256;
                let r_len = build_read_frame(
                    &mut req_arena.as_mut_slice().unwrap()[r_off..r_off + 256],
                    42,
                    seq,
                    PKU,
                    1,
                    0,
                    64,
                );
                rx_ring
                    .push(ShmSlotDesc {
                        seq,
                        epoch: (cycle + 1) as u64,
                        offset: r_off as u32,
                        len: r_len as u32,
                        pku_domain: PKU,
                        flags: 0,
                    })
                    .unwrap();
                seq += 1;
            }

            let processed = srv
                .dispatch_ring_batch(&req_arena, &mut resp_arena, STRIDE, &rx_ring, &tx_ring)
                .unwrap();
            assert_eq!(processed, 17);
            assert!(rx_ring.is_empty());

            // Consumer pops completion descriptors and validates directly in resp_arena (0 payload copies).
            let resp_base = resp_arena.as_slice().as_ptr() as usize;
            let walk_desc = tx_ring.pop().unwrap();
            let walk_handle = resp_arena
                .handle_for_region(walk_desc.offset as usize, walk_desc.len as usize)
                .unwrap();
            let walk_slice = resp_arena.resolve_slice(&walk_handle, PKU).unwrap();
            assert_eq!(walk_slice.as_ptr() as usize, resp_base + walk_desc.offset as usize);
            let walk_view = FrameView::parse_and_validate(walk_slice).unwrap();
            assert_eq!(
                Status::from_u16(walk_view.ops().next().unwrap().header.status),
                Status::Ok
            );

            for _ in 0..16 {
                let read_desc = tx_ring.pop().unwrap();
                assert_eq!(
                    read_desc.flags,
                    u32::from(flags::RESPONSE | flags::PKU_HANDOFF)
                );
                let handle = resp_arena
                    .handle_for_region(read_desc.offset as usize, read_desc.len as usize)
                    .unwrap();
                let resp_slice = resp_arena.resolve_slice(&handle, PKU).unwrap();
                assert_eq!(
                    resp_slice.as_ptr() as usize,
                    resp_base + read_desc.offset as usize
                );
                let view = FrameView::parse_and_validate(resp_slice).unwrap();
                let op = view.ops().next().unwrap();
                assert_eq!(Status::from_u16(op.header.status), Status::Ok);
                assert_eq!(op.body, b"GLB_ZERO_COPY_PAYLOAD_123456");
            }
            assert!(tx_ring.is_empty());
        }

        // 2. Stage a file directly into a PkuArena, seal RO, verify zero-copy provenance & O(1) revocation.
        let mut asset_arena = PkuArena::new(4096, PKU).unwrap();
        let asset_handle = srv
            .stage_file_into_arena("/share/assets/mesh.glb", 0, 256, &mut asset_arena, 64)
            .unwrap();
        asset_arena.seal_read_only();
        assert_eq!(
            asset_arena.publish_at(0, b"mutate"),
            Err(PkuArenaErr::ReadOnlyArena)
        );
        let slice = asset_arena.resolve_slice(&asset_handle, PKU).unwrap();
        assert_eq!(slice, b"GLB_ZERO_COPY_PAYLOAD_123456");
        assert_eq!(
            slice.as_ptr() as usize,
            asset_arena.as_slice().as_ptr() as usize + 64
        );
        assert_eq!(
            asset_arena.resolve_slice(&asset_handle, PKU + 1),
            Err(PkuArenaErr::PkuMismatch {
                expected: PKU,
                got: PKU + 1
            })
        );

        // Capability confinement still blocks unauthorized paths.
        asset_arena.revoke_generation();
        assert_eq!(
            asset_arena.resolve_slice(&asset_handle, PKU),
            Err(PkuArenaErr::GenerationRevoked)
        );
        assert_eq!(
            srv.stage_file_into_arena("/share/secret/hidden", 0, 256, &mut asset_arena, 0),
            Err(PkuArenaErr::FsPermissionDenied)
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn ring_enforces_backpressure_and_wraparound() {
        let root = tmp_dir("backpressure");
        let files: SharedFiles = Rc::new(RefCell::new(Box::new(StdFiles::new(&root).unwrap())));
        let caps = make_caps();
        let clock: Clock = Rc::new(|| 1_000);
        let mut srv = X9RingServer::new(files, caps, clock, 6).unwrap();

        let mut req_arena = PkuArena::new(4096, 6).unwrap();
        let mut resp_arena = PkuArena::new(RING_SLOTS * 128, 6).unwrap();
        let rx = Sxp9Ring::new(req_arena.capacity());
        let tx = Sxp9Ring::new(resp_arena.capacity());

        // Fill tx ring completely so free_slots == 0.
        for s in 1..=RING_SLOTS as u64 {
            tx.push(ShmSlotDesc {
                seq: s,
                epoch: 1,
                offset: 0,
                len: 64,
                pku_domain: 6,
                flags: 0,
            })
            .unwrap();
        }
        assert_eq!(tx.free_slots(), 0);

        let sn = build_stat_frame(req_arena.as_mut_slice().unwrap(), 1, 257, 6, 0);
        rx.push(ShmSlotDesc {
            seq: 257,
            epoch: 1,
            offset: 0,
            len: sn as u32,
            pku_domain: 6,
            flags: 0,
        })
        .unwrap();

        // Pre-pop backpressure leaves rx untouched when tx is full.
        let n = srv
            .dispatch_ring_batch(&req_arena, &mut resp_arena, 128, &rx, &tx)
            .unwrap();
        assert_eq!(n, 0);
        assert_eq!(rx.len(), 1);

        // Drain 1 slot from tx; dispatch now pops and completes the queued request.
        let _ = tx.pop().unwrap();
        let n = srv
            .dispatch_ring_batch(&req_arena, &mut resp_arena, 128, &rx, &tx)
            .unwrap();
        assert_eq!(n, 1);
        assert!(rx.is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }
}
