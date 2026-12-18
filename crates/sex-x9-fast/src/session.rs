// SPDX-License-Identifier: GPL-3.0-only
//! Generation-cached, capability-confined, zero-copy `SXP9` session dispatcher
//! integrating `sxp_ns::Session`, `PkuArenaRegistry`, and `Sxp9Ring`.

use sxp_cap::{path_within_prefix, CapError, CapToken, Rights, MAX_PREFIX_LEN};
use sxp_ns::{Namespace, Session};
use sxp_wire::payload::WalkReq;
use sxp_wire::{flags, FrameHeader, FrameView, Opcode, Status, WireError};

use crate::pku_handoff::{HandoffErr, PkuArenaRegistry, ZeroCopyAssetHandle};
use crate::ring::{ShmSlotDesc, Sxp9Ring, MAX_BATCH, RING_SLOTS};

/// Capacity of the direct-mapped per-core capability cache inside [`X9FastSession`].
pub const MAX_CAP_CACHE: usize = 64;

const MAX_TRACKED_FIDS: usize = 64;
const MAX_TRACKED_PATH_LEN: usize = 256;
const MAX_PENDING_FIDS: usize = 32;

/// Generation-tagged capability cache entry confining session `Walk` paths
/// without re-checking the full token state on every frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapCacheEntry {
    pub session_id: u64,
    pub generation: u64,
    pub pku_domain: u32,
    pub rights: Rights,
    pub expires_at: u64,
    pub prefix_len: u8,
    pub path_prefix: [u8; MAX_PREFIX_LEN],
}

impl CapCacheEntry {
    const EMPTY: Self = Self {
        session_id: 0,
        generation: 0,
        pku_domain: 0,
        rights: Rights::NONE,
        expires_at: 0,
        prefix_len: 0,
        path_prefix: [0u8; MAX_PREFIX_LEN],
    };

    /// Return the cached path prefix slice.
    pub fn prefix_str(&self) -> &str {
        let len = (self.prefix_len as usize).min(MAX_PREFIX_LEN);
        core::str::from_utf8(&self.path_prefix[..len]).unwrap_or("/")
    }
}

#[derive(Clone, Copy)]
struct FidPathEntry {
    in_use: bool,
    fid: u32,
    len: u16,
    path: [u8; MAX_TRACKED_PATH_LEN],
}

impl FidPathEntry {
    const EMPTY: Self = Self {
        in_use: false,
        fid: 0,
        len: 0,
        path: [0u8; MAX_TRACKED_PATH_LEN],
    };

    fn as_str(&self) -> &str {
        let len = (self.len as usize).min(MAX_TRACKED_PATH_LEN);
        core::str::from_utf8(&self.path[..len]).unwrap_or("/")
    }
}

/// High-speed non-POSIX `SXP9` session wrapper combining [`sxp_ns::Session`],
/// generation-tagged capability caching, PKU arena zero-copy handoff, and
/// batched [`Sxp9Ring`] dispatch.
pub struct X9FastSession<N: Namespace> {
    session: Session<N>,
    cap_cache: [CapCacheEntry; MAX_CAP_CACHE],
    cap_epoch: u64,
    arena_registry: PkuArenaRegistry,
    fid_paths: [FidPathEntry; MAX_TRACKED_FIDS],
}

impl<N: Namespace> X9FastSession<N> {
    /// Create a session from a local/BOOT-minted [`CapToken`] without requiring
    /// an Ed25519 signature.
    pub fn new(cap: CapToken, namespace: N) -> Self {
        Self {
            session: Session::new(cap, namespace),
            cap_cache: [CapCacheEntry::EMPTY; MAX_CAP_CACHE],
            cap_epoch: 1,
            arena_registry: PkuArenaRegistry::new(),
            fid_paths: [FidPathEntry::EMPTY; MAX_TRACKED_FIDS],
        }
    }

    /// Create a session after strictly verifying the Ed25519 signature on `cap`.
    pub fn new_verified(cap: CapToken, namespace: N) -> Result<Self, HandoffErr> {
        cap.verify_signature()?;
        Ok(Self::new(cap, namespace))
    }

    /// Return the currently active [`CapToken`].
    #[inline]
    pub fn cap(&self) -> &CapToken {
        &self.session.cap
    }

    /// Borrow the underlying [`PkuArenaRegistry`].
    #[inline]
    pub fn arena_registry(&self) -> &PkuArenaRegistry {
        &self.arena_registry
    }

    /// Mutably borrow the underlying [`PkuArenaRegistry`].
    #[inline]
    pub fn arena_registry_mut(&mut self) -> &mut PkuArenaRegistry {
        &mut self.arena_registry
    }

    /// Borrow the inner [`sxp_ns::Session`].
    #[inline]
    pub fn inner(&self) -> &Session<N> {
        &self.session
    }

    /// Mutably borrow the inner [`sxp_ns::Session`].
    #[inline]
    pub fn inner_mut(&mut self) -> &mut Session<N> {
        &mut self.session
    }

    /// Return the active cached [`CapCacheEntry`] for `session_id` if present
    /// and matching the current capability generation.
    pub fn cached_cap(&self, session_id: u64) -> Option<&CapCacheEntry> {
        let slot = (session_id as usize) % MAX_CAP_CACHE;
        let entry = &self.cap_cache[slot];
        if entry.generation == self.cap_epoch && entry.session_id == session_id {
            Some(entry)
        } else {
            None
        }
    }

    #[inline]
    fn invalidate_cap_cache(&mut self) {
        self.cap_epoch = self.cap_epoch.saturating_add(1);
        for entry in &mut self.cap_cache {
            *entry = CapCacheEntry::EMPTY;
        }
    }

    fn reset_fid_paths(&mut self) {
        for entry in &mut self.fid_paths {
            entry.in_use = false;
        }
    }

    fn lookup_fid_path(&self, fid: u32) -> Option<&str> {
        if fid == 0 {
            return Some("/");
        }
        self.fid_paths
            .iter()
            .find(|e| e.in_use && e.fid == fid)
            .map(FidPathEntry::as_str)
    }

    fn set_fid_path(&mut self, fid: u32, path: &str) {
        if fid == 0 {
            return;
        }
        let bytes = path.as_bytes();
        if bytes.len() > MAX_TRACKED_PATH_LEN {
            return;
        }
        if let Some(slot) = self.fid_paths.iter_mut().find(|e| e.in_use && e.fid == fid) {
            slot.len = bytes.len() as u16;
            slot.path[..bytes.len()].copy_from_slice(bytes);
            return;
        }
        if let Some(slot) = self.fid_paths.iter_mut().find(|e| !e.in_use) {
            slot.in_use = true;
            slot.fid = fid;
            slot.len = bytes.len() as u16;
            slot.path[..bytes.len()].copy_from_slice(bytes);
        }
    }

    fn remove_fid_path(&mut self, fid: u32) {
        if fid == 0 {
            return;
        }
        for slot in &mut self.fid_paths {
            if slot.in_use && slot.fid == fid {
                slot.in_use = false;
            }
        }
    }

    /// Dispatch one 8-byte-aligned `SXP9` request frame in-place with zero ring
    /// or frame allocations, enforcing PKU domain, capability expiry, `Walk`
    /// path-prefix confinement, and `Opcode::Attach` cache invalidation.
    pub fn dispatch_zero_copy(
        &mut self,
        req_buf: &[u8],
        resp_buf: &mut [u8],
        target_pku: u32,
        now_secs: u64,
    ) -> Result<usize, HandoffErr> {
        let align = core::mem::align_of::<FrameHeader>();
        if (req_buf.as_ptr() as usize) % align != 0 {
            return Err(HandoffErr::UnalignedFrame);
        }

        let view = FrameView::parse_and_validate(req_buf)?;
        if view.header.pku_domain != target_pku {
            return Err(HandoffErr::PkuMismatch {
                expected: target_pku,
                got: view.header.pku_domain,
            });
        }

        let mut has_attach = false;
        for op in view.ops() {
            if matches!(op.header.opcode_enum()?, Opcode::Attach) {
                has_attach = true;
                break;
            }
        }

        if has_attach {
            // Immediate cache invalidation before Attach alters session capability state.
            self.invalidate_cap_cache();
        } else {
            let slot = (view.header.session_id as usize) % MAX_CAP_CACHE;
            let cache_hit = self.cap_cache[slot].generation == self.cap_epoch
                && self.cap_cache[slot].session_id == view.header.session_id;

            let entry = if cache_hit {
                self.cap_cache[slot]
            } else {
                // Validate token expiry and PKU domain on miss, then cache.
                if self.session.cap.expires_at != 0 && now_secs > self.session.cap.expires_at {
                    return Err(HandoffErr::Cap(CapError::Expired));
                }
                if self.session.cap.pku_domain != 0 && self.session.cap.pku_domain != target_pku {
                    return Err(HandoffErr::Cap(CapError::PkuMismatch));
                }
                let populated = CapCacheEntry {
                    session_id: view.header.session_id,
                    generation: self.cap_epoch,
                    pku_domain: self.session.cap.pku_domain,
                    rights: self.session.cap.rights,
                    expires_at: self.session.cap.expires_at,
                    prefix_len: self.session.cap.prefix_len,
                    path_prefix: self.session.cap.path_prefix,
                };
                self.cap_cache[slot] = populated;
                populated
            };

            if entry.expires_at != 0 && now_secs > entry.expires_at {
                return Err(HandoffErr::Cap(CapError::Expired));
            }
            if entry.pku_domain != 0 && entry.pku_domain != target_pku {
                return Err(HandoffErr::Cap(CapError::PkuMismatch));
            }

            // Confine every Walk op in the frame against the cached capability prefix.
            let mut pending = [FidPathEntry::EMPTY; MAX_PENDING_FIDS];
            let mut pending_len = 0usize;
            let mut scratch = [0u8; MAX_TRACKED_PATH_LEN];

            for op in view.ops() {
                let opcode = op.header.opcode_enum()?;
                match opcode {
                    Opcode::Walk => {
                        let Ok(req) = WalkReq::decode(op.body) else {
                            continue;
                        };
                        if req.path.split('/').any(|seg| seg == "..") {
                            return Err(HandoffErr::Cap(CapError::PathEscape));
                        }
                        if !entry.rights.contains(Rights::READ) {
                            return Err(HandoffErr::Cap(CapError::PermissionDenied));
                        }
                        let base_opt = if req.path.starts_with('/') {
                            Some("/")
                        } else {
                            pending[..pending_len]
                                .iter()
                                .rev()
                                .find(|p| p.in_use && p.fid == op.header.fid)
                                .map(FidPathEntry::as_str)
                                .or_else(|| self.lookup_fid_path(op.header.fid))
                        };

                        let Some(base) = base_opt else {
                            // Unknown source fid; let sxp_ns::Session emit Status::InvalidFid.
                            continue;
                        };

                        let target = join_path_buf(base, req.path, &mut scratch)?;
                        if !path_within_prefix(target, entry.prefix_str()) {
                            return Err(HandoffErr::Cap(CapError::PathEscape));
                        }

                        if pending_len < MAX_PENDING_FIDS {
                            let bytes = target.as_bytes();
                            let p = &mut pending[pending_len];
                            p.in_use = true;
                            p.fid = req.new_fid;
                            p.len = bytes.len() as u16;
                            p.path[..bytes.len()].copy_from_slice(bytes);
                            pending_len += 1;
                        }
                    }
                    Opcode::Clunk => {
                        for p in &mut pending[..pending_len] {
                            if p.in_use && p.fid == op.header.fid {
                                p.in_use = false;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let resp_len = self.session.dispatch(req_buf, resp_buf, now_secs)?;

        // Synchronize inline fid-path mirror from committed response ops (zero allocations).
        if let Ok(resp_view) = FrameView::parse_and_validate(&resp_buf[..resp_len]) {
            let mut scratch = [0u8; MAX_TRACKED_PATH_LEN];
            for (req_op, resp_op) in view.ops().zip(resp_view.ops()) {
                let Ok(opcode) = req_op.header.opcode_enum() else {
                    continue;
                };
                let status = Status::from_u16(resp_op.header.status);
                match opcode {
                    Opcode::Attach if status == Status::Ok => {
                        self.reset_fid_paths();
                    }
                    Opcode::Walk if status == Status::Ok => {
                        if let Ok(req) = WalkReq::decode(req_op.body) {
                            let base = if req.path.starts_with('/') {
                                Some("/")
                            } else {
                                self.lookup_fid_path(req_op.header.fid)
                            };
                            if let Some(base) = base {
                                // Copy base into a temporary slice if needed since self is borrowed.
                                let mut base_buf = [0u8; MAX_TRACKED_PATH_LEN];
                                let base_len = base.len().min(MAX_TRACKED_PATH_LEN);
                                base_buf[..base_len].copy_from_slice(&base.as_bytes()[..base_len]);
                                let base_copy =
                                    core::str::from_utf8(&base_buf[..base_len]).unwrap_or("/");
                                if let Ok(target) = join_path_buf(base_copy, req.path, &mut scratch)
                                {
                                    self.set_fid_path(req.new_fid, target);
                                }
                            }
                        }
                    }
                    Opcode::Clunk if status == Status::Ok => {
                        self.remove_fid_path(req_op.header.fid);
                    }
                    _ => {}
                }
            }
        }

        Ok(resp_len)
    }

    /// Pop up to `min(MAX_BATCH, tx_ring.free_slots())` requests from `rx_ring`,
    /// validate alignment/bounds/PKU, dispatch each into non-overlapping
    /// `[slot_idx * resp_stride .. (slot_idx + 1) * resp_stride]` slices of
    /// `resp_arena`, and push response descriptors onto `tx_ring`.
    pub fn dispatch_ring_batch(
        &mut self,
        req_arena: &[u8],
        resp_arena: &mut [u8],
        resp_stride: usize,
        rx_ring: &Sxp9Ring,
        tx_ring: &Sxp9Ring,
        target_pku: u32,
        now_secs: u64,
    ) -> Result<usize, HandoffErr> {
        if resp_stride < 64 {
            return Err(HandoffErr::InvalidStride);
        }
        let required_arena = RING_SLOTS
            .checked_mul(resp_stride)
            .ok_or(HandoffErr::InvalidStride)?;
        if required_arena > resp_arena.len() {
            return Err(HandoffErr::OutOfBounds);
        }

        // Pre-pop backpressure: never pop rx_ring if tx_ring has no room.
        let tx_free = tx_ring.free_slots();
        let pop_cap = MAX_BATCH.min(tx_free);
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
            if start % 8 != 0 {
                if dispatched > 0 {
                    let _ = tx_ring.push_batch(&tx_batch[..dispatched]);
                }
                return Err(HandoffErr::UnalignedFrame);
            }

            let len = desc.len as usize;
            let end = match start.checked_add(len) {
                Some(e) if e <= req_arena.len() => e,
                _ => {
                    if dispatched > 0 {
                        let _ = tx_ring.push_batch(&tx_batch[..dispatched]);
                    }
                    return Err(HandoffErr::OutOfBounds);
                }
            };

            if desc.pku_domain != target_pku {
                if dispatched > 0 {
                    let _ = tx_ring.push_batch(&tx_batch[..dispatched]);
                }
                return Err(HandoffErr::PkuMismatch {
                    expected: target_pku,
                    got: desc.pku_domain,
                });
            }

            let slot_idx = (desc.seq as usize) % RING_SLOTS;
            let resp_offset = slot_idx * resp_stride;
            let resp_slot = &mut resp_arena[resp_offset..resp_offset + resp_stride];

            let resp_len = match self.dispatch_zero_copy(
                &req_arena[start..end],
                resp_slot,
                target_pku,
                now_secs,
            ) {
                Ok(n) => n,
                Err(e) => {
                    if dispatched > 0 {
                        let _ = tx_ring.push_batch(&tx_batch[..dispatched]);
                    }
                    return Err(e);
                }
            };

            let resp_offset_u32 =
                u32::try_from(resp_offset).map_err(|_| HandoffErr::OutOfBounds)?;
            let resp_len_u32 = u32::try_from(resp_len).map_err(|_| HandoffErr::OutOfBounds)?;

            tx_batch[i] = ShmSlotDesc {
                seq: desc.seq,
                epoch: desc.epoch,
                offset: resp_offset_u32,
                len: resp_len_u32,
                pku_domain: target_pku,
                flags: u32::from(flags::RESPONSE | flags::PKU_HANDOFF),
            };
            dispatched += 1;
        }

        let pushed = tx_ring.push_batch(&tx_batch[..dispatched])?;
        Ok(pushed)
    }

    /// Resolve a zero-copy borrowed slice from [`PkuArenaRegistry`] with zero
    /// heap allocation and zero payload copying.
    #[inline]
    pub fn handoff_asset(
        &self,
        handle: &ZeroCopyAssetHandle,
        caller_pku: u32,
    ) -> Result<&[u8], HandoffErr> {
        self.arena_registry.resolve_slice(handle, caller_pku)
    }

    /// Perform an O(1) epoch revocation: bumps capability epoch (clearing all
    /// cached [`CapCacheEntry`] slots) and bumps the arena generation epoch.
    pub fn revoke_epoch(&mut self) {
        self.invalidate_cap_cache();
        self.arena_registry.revoke_epoch();
    }
}

fn join_path_buf<'a>(
    base: &str,
    rel: &str,
    out: &'a mut [u8; MAX_TRACKED_PATH_LEN],
) -> Result<&'a str, HandoffErr> {
    if rel.starts_with('/') {
        return normalize_path_buf(rel, out);
    }
    let clean_base = base.trim_end_matches('/');
    let clean_rel = rel.trim_start_matches('/');
    if clean_base.is_empty() {
        return normalize_path_buf(clean_rel, out);
    }

    let mut tmp = [0u8; MAX_TRACKED_PATH_LEN];
    let cb = clean_base.as_bytes();
    let cr = clean_rel.as_bytes();
    let needed = cb
        .len()
        .checked_add(1)
        .and_then(|n| n.checked_add(cr.len()))
        .ok_or(HandoffErr::OutOfBounds)?;
    if needed > MAX_TRACKED_PATH_LEN {
        return Err(HandoffErr::OutOfBounds);
    }
    tmp[..cb.len()].copy_from_slice(cb);
    tmp[cb.len()] = b'/';
    tmp[cb.len() + 1..needed].copy_from_slice(cr);
    let joined = core::str::from_utf8(&tmp[..needed]).map_err(|_| WireError::InvalidUtf8)?;
    normalize_path_buf(joined, out)
}

fn normalize_path_buf<'a>(
    path: &str,
    out: &'a mut [u8; MAX_TRACKED_PATH_LEN],
) -> Result<&'a str, HandoffErr> {
    let trimmed = path.trim_matches('/');
    if trimmed.is_empty() {
        out[0] = b'/';
        return Ok(core::str::from_utf8(&out[..1]).unwrap_or("/"));
    }
    let tb = trimmed.as_bytes();
    let total = tb.len().checked_add(1).ok_or(HandoffErr::OutOfBounds)?;
    if total > MAX_TRACKED_PATH_LEN {
        return Err(HandoffErr::OutOfBounds);
    }
    out[0] = b'/';
    out[1..total].copy_from_slice(tb);
    Ok(core::str::from_utf8(&out[..total]).map_err(|_| WireError::InvalidUtf8)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    use ed25519_dalek::SigningKey;
    use sxp_cap::{NodeId, CAP_TOKEN_LEN};
    use sxp_ns::MemNamespace;
    use sxp_wire::payload::{AttachReq, ReadReq};
    use sxp_wire::FrameWriter;

    #[repr(align(8))]
    struct AlignedBuf<const N: usize>([u8; N]);

    fn encode_walk(new_fid: u32, path: &str) -> Vec<u8> {
        let mut out = vec![0u8; 4 + path.len()];
        WalkReq { new_fid, path }.encode(&mut out).unwrap();
        out
    }

    fn encode_read(offset: u32, max_len: u32) -> [u8; ReadReq::ENCODED_LEN] {
        let mut out = [0u8; ReadReq::ENCODED_LEN];
        ReadReq { offset, max_len }.encode(&mut out).unwrap();
        out
    }

    fn setup_ns() -> MemNamespace {
        let mut ns = MemNamespace::new();
        ns.create("/gpu0/metrics", true).unwrap();
        ns.insert("/gpu0/temp", b"63C".to_vec());
        ns.insert("/gpu0/metrics/power", b"310W".to_vec());
        ns.insert("/ui/index", b"SXUI_DASH".to_vec());
        ns.insert("/wallet/keys", b"SECRET_KEY".to_vec());
        ns
    }

    #[test]
    fn new_verified_rejects_unsigned_and_accepts_signed_cap() {
        let sk = SigningKey::from_bytes(&[0x11u8; 32]);
        let issuer = NodeId::from_verifying_key(&sk.verifying_key());
        let mut cap = CapToken::mint(
            issuer,
            NodeId([0x22u8; 32]),
            Rights::READ,
            5,
            10_000,
            "/gpu0",
        )
        .unwrap();

        assert!(matches!(
            X9FastSession::new_verified(cap, setup_ns()),
            Err(HandoffErr::Cap(CapError::InvalidSignature))
        ));

        cap.sign(&sk);
        let session = X9FastSession::new_verified(cap, setup_ns()).unwrap();
        assert_eq!(session.cap().prefix_str(), "/gpu0");
    }

    #[test]
    fn cache_enforces_prefix_confinement_attach_invalidation_and_epoch_revocation() {
        let sk = SigningKey::from_bytes(&[0x33u8; 32]);
        let issuer = NodeId::from_verifying_key(&sk.verifying_key());
        let mut cap_gpu = CapToken::mint(
            issuer,
            NodeId([0x44u8; 32]),
            Rights::READ,
            5,
            2_000,
            "/gpu0",
        )
        .unwrap();
        cap_gpu.sign(&sk);

        let mut session = X9FastSession::new_verified(cap_gpu, setup_ns()).unwrap();
        let asset_handle = session
            .arena_registry_mut()
            .register_asset(vec![7u8; 4096], 5)
            .unwrap();
        assert_eq!(session.handoff_asset(&asset_handle, 5).unwrap().len(), 4096);

        let sid = 0xAA01u64;
        let mut req = AlignedBuf([0u8; 512]);
        let mut resp = [0u8; 512];

        // 1. Valid compound Walk + Read + Clunk under /gpu0 populates CapCacheEntry.
        let mut w = FrameWriter::new(&mut req.0, sid, 1, 5, flags::PKU_HANDOFF).unwrap();
        w.push_op(Opcode::Walk, 0, Status::Ok, &encode_walk(1, "/gpu0/temp"))
            .unwrap()
            .push_op(Opcode::Read, 1, Status::Ok, &encode_read(0, 64))
            .unwrap()
            .push_op(Opcode::Clunk, 1, Status::Ok, &[])
            .unwrap();
        let len = w.finish().unwrap();

        let resp_len = session
            .dispatch_zero_copy(&req.0[..len], &mut resp, 5, 1_000)
            .unwrap();
        let resp_view = FrameView::parse_and_validate(&resp[..resp_len]).unwrap();
        let ops: Vec<_> = resp_view.ops().collect();
        assert_eq!(ops.len(), 3);
        assert_eq!(ops[1].body, b"63C");
        assert!(session.cached_cap(sid).is_some());

        // 2. Cached hit still enforces Walk path-prefix confinement (rejects /wallet/keys and ..).
        let mut w_esc = FrameWriter::new(&mut req.0, sid, 2, 5, flags::PKU_HANDOFF).unwrap();
        w_esc
            .push_op(Opcode::Walk, 0, Status::Ok, &encode_walk(2, "/wallet/keys"))
            .unwrap();
        let len_esc = w_esc.finish().unwrap();
        assert_eq!(
            session
                .dispatch_zero_copy(&req.0[..len_esc], &mut resp, 5, 1_000)
                .unwrap_err(),
            HandoffErr::Cap(CapError::PathEscape)
        );

        let mut w_dotdot = FrameWriter::new(&mut req.0, sid, 3, 5, flags::PKU_HANDOFF).unwrap();
        w_dotdot
            .push_op(
                Opcode::Walk,
                0,
                Status::Ok,
                &encode_walk(3, "/gpu0/../wallet/keys"),
            )
            .unwrap();
        let len_dotdot = w_dotdot.finish().unwrap();
        assert_eq!(
            session
                .dispatch_zero_copy(&req.0[..len_dotdot], &mut resp, 5, 1_000)
                .unwrap_err(),
            HandoffErr::Cap(CapError::PathEscape)
        );

        // 3. Multi-hop relative Walk confines against tracked parent fid path.
        let mut w_rel = FrameWriter::new(&mut req.0, sid, 4, 5, flags::PKU_HANDOFF).unwrap();
        w_rel
            .push_op(
                Opcode::Walk,
                0,
                Status::Ok,
                &encode_walk(10, "/gpu0/metrics"),
            )
            .unwrap()
            .push_op(Opcode::Walk, 10, Status::Ok, &encode_walk(11, "power"))
            .unwrap()
            .push_op(Opcode::Read, 11, Status::Ok, &encode_read(0, 16))
            .unwrap();
        let len_rel = w_rel.finish().unwrap();
        let rlen = session
            .dispatch_zero_copy(&req.0[..len_rel], &mut resp, 5, 1_000)
            .unwrap();
        let rview = FrameView::parse_and_validate(&resp[..rlen]).unwrap();
        assert_eq!(rview.ops().nth(2).unwrap().body, b"310W");

        // 4. Opcode::Attach invalidates cache immediately and updates session capability to /ui.
        let mut cap_ui =
            CapToken::mint(issuer, NodeId([0x44u8; 32]), Rights::READ, 5, 2_000, "/ui").unwrap();
        cap_ui.sign(&sk);
        let attach_bytes = cap_ui.to_bytes();
        let mut attach_body = [0u8; CAP_TOKEN_LEN];
        AttachReq {
            token_bytes: &attach_bytes,
        }
        .encode(&mut attach_body)
        .unwrap();

        let mut w_attach = FrameWriter::new(&mut req.0, sid, 5, 5, flags::PKU_HANDOFF).unwrap();
        w_attach
            .push_op(Opcode::Attach, 0, Status::Ok, &attach_body)
            .unwrap();
        let len_attach = w_attach.finish().unwrap();
        session
            .dispatch_zero_copy(&req.0[..len_attach], &mut resp, 5, 1_000)
            .unwrap();
        assert!(session.cached_cap(sid).is_none());
        assert_eq!(session.cap().prefix_str(), "/ui");

        // Old /gpu0 path is now rejected after Attach.
        let mut w_old = FrameWriter::new(&mut req.0, sid, 6, 5, flags::PKU_HANDOFF).unwrap();
        w_old
            .push_op(Opcode::Walk, 0, Status::Ok, &encode_walk(20, "/gpu0/temp"))
            .unwrap();
        let len_old = w_old.finish().unwrap();
        assert_eq!(
            session
                .dispatch_zero_copy(&req.0[..len_old], &mut resp, 5, 1_000)
                .unwrap_err(),
            HandoffErr::Cap(CapError::PathEscape)
        );

        // New /ui/index path succeeds and re-populates cache.
        let mut w_ui = FrameWriter::new(&mut req.0, sid, 7, 5, flags::PKU_HANDOFF).unwrap();
        w_ui.push_op(Opcode::Walk, 0, Status::Ok, &encode_walk(21, "/ui/index"))
            .unwrap()
            .push_op(Opcode::Read, 21, Status::Ok, &encode_read(0, 32))
            .unwrap();
        let len_ui = w_ui.finish().unwrap();
        let rlen_ui = session
            .dispatch_zero_copy(&req.0[..len_ui], &mut resp, 5, 1_000)
            .unwrap();
        let rview_ui = FrameView::parse_and_validate(&resp[..rlen_ui]).unwrap();
        assert_eq!(rview_ui.ops().nth(1).unwrap().body, b"SXUI_DASH");
        assert!(session.cached_cap(sid).is_some());

        // 5. revoke_epoch() clears cached CapCacheEntry AND invalidates arena asset handles.
        session.revoke_epoch();
        assert!(session.cached_cap(sid).is_none());
        assert_eq!(
            session.handoff_asset(&asset_handle, 5).unwrap_err(),
            HandoffErr::GenerationRevoked
        );
    }

    #[test]
    fn dispatch_zero_copy_rejects_unaligned_pku_mismatch_and_expired() {
        let cap = CapToken::mint(
            NodeId([1; 32]),
            NodeId([2; 32]),
            Rights::READ,
            5,
            1_000,
            "/gpu0",
        )
        .unwrap();
        let mut session = X9FastSession::new(cap, setup_ns());

        let mut req = AlignedBuf([0u8; 256]);
        let mut w = FrameWriter::new(&mut req.0, 1, 1, 5, flags::PKU_HANDOFF).unwrap();
        w.push_op(Opcode::Walk, 0, Status::Ok, &encode_walk(1, "/gpu0/temp"))
            .unwrap();
        let len = w.finish().unwrap();
        let mut resp = [0u8; 256];

        // Unaligned request buffer.
        let mut unaligned = AlignedBuf([0u8; 264]);
        unaligned.0[1..1 + len].copy_from_slice(&req.0[..len]);
        assert_eq!(
            session
                .dispatch_zero_copy(&unaligned.0[1..1 + len], &mut resp, 5, 500)
                .unwrap_err(),
            HandoffErr::UnalignedFrame
        );

        // PKU mismatch.
        assert_eq!(
            session
                .dispatch_zero_copy(&req.0[..len], &mut resp, 9, 500)
                .unwrap_err(),
            HandoffErr::PkuMismatch {
                expected: 9,
                got: 5
            }
        );

        // Expired token.
        assert_eq!(
            session
                .dispatch_zero_copy(&req.0[..len], &mut resp, 5, 1_001)
                .unwrap_err(),
            HandoffErr::Cap(CapError::Expired)
        );
    }

    #[test]
    fn dispatch_ring_batch_partitions_slots_and_enforces_backpressure() {
        const STRIDE: usize = 256;
        let cap = CapToken::mint(
            NodeId([1; 32]),
            NodeId([2; 32]),
            Rights::READ,
            3,
            0,
            "/gpu0",
        )
        .unwrap();
        let mut session = X9FastSession::new(cap, setup_ns());

        let mut req_arena = AlignedBuf([0u8; RING_SLOTS * STRIDE]);
        let mut resp_arena = AlignedBuf([0u8; RING_SLOTS * STRIDE]);
        let rx_ring = Sxp9Ring::new(req_arena.0.len());
        let tx_ring = Sxp9Ring::new(resp_arena.0.len());

        // Stride validation.
        assert_eq!(
            session
                .dispatch_ring_batch(
                    &req_arena.0,
                    &mut resp_arena.0,
                    32,
                    &rx_ring,
                    &tx_ring,
                    3,
                    0
                )
                .unwrap_err(),
            HandoffErr::InvalidStride
        );

        // Fill tx_ring with 254 dummy descriptors so only 2 free slots remain.
        for seq in 0..254u64 {
            let slot_off = ((seq as usize) % RING_SLOTS) * STRIDE;
            tx_ring
                .push(ShmSlotDesc {
                    seq,
                    epoch: 1,
                    offset: slot_off as u32,
                    len: 64,
                    pku_domain: 3,
                    flags: 0,
                })
                .unwrap();
        }
        // Write sentinel bytes into slot 0 of resp_arena to prove unread TX slots are never overwritten.
        resp_arena.0[0..8].copy_from_slice(b"SENTINEL");
        assert_eq!(tx_ring.free_slots(), 2);

        // Enqueue 5 requests into rx_ring with seq 254..259 (slots 254, 255, 0, 1, 2).
        for idx in 0..5u64 {
            let seq = 254 + idx;
            let off = ((seq as usize) % RING_SLOTS) * STRIDE;
            let mut w = FrameWriter::new(
                &mut req_arena.0[off..off + STRIDE],
                77,
                seq,
                3,
                flags::PKU_HANDOFF,
            )
            .unwrap();
            w.push_op(Opcode::Walk, 0, Status::Ok, &encode_walk(1, "/gpu0/temp"))
                .unwrap()
                .push_op(Opcode::Read, 1, Status::Ok, &encode_read(0, 16))
                .unwrap()
                .push_op(Opcode::Clunk, 1, Status::Ok, &[])
                .unwrap();
            let flen = w.finish().unwrap();
            rx_ring
                .push(ShmSlotDesc {
                    seq,
                    epoch: 1,
                    offset: off as u32,
                    len: flen as u32,
                    pku_domain: 3,
                    flags: 0,
                })
                .unwrap();
        }

        // First batch must pop ONLY 2 requests (254, 255) due to tx_ring backpressure!
        let dispatched_1 = session
            .dispatch_ring_batch(
                &req_arena.0,
                &mut resp_arena.0,
                STRIDE,
                &rx_ring,
                &tx_ring,
                3,
                0,
            )
            .unwrap();
        assert_eq!(dispatched_1, 2);
        assert_eq!(rx_ring.len(), 3);
        assert_eq!(tx_ring.free_slots(), 0);
        // Unread slot 0 sentinel is untouched.
        assert_eq!(&resp_arena.0[0..8], b"SENTINEL");

        // When tx_ring is full, dispatch_ring_batch returns Ok(0) without popping rx_ring.
        let dispatched_full = session
            .dispatch_ring_batch(
                &req_arena.0,
                &mut resp_arena.0,
                STRIDE,
                &rx_ring,
                &tx_ring,
                3,
                0,
            )
            .unwrap();
        assert_eq!(dispatched_full, 0);
        assert_eq!(rx_ring.len(), 3);

        // Drain tx_ring (254 dummy + 2 real responses) and verify real responses at slots 254 & 255.
        let mut drained = [ShmSlotDesc {
            seq: 0,
            epoch: 0,
            offset: 0,
            len: 0,
            pku_domain: 0,
            flags: 0,
        }; MAX_BATCH];
        let mut real_resps = Vec::new();
        loop {
            let n = tx_ring.pop_batch(&mut drained);
            if n == 0 {
                break;
            }
            for d in &drained[..n] {
                if d.seq >= 254 {
                    real_resps.push(*d);
                }
            }
        }
        assert_eq!(real_resps.len(), 2);
        for d in &real_resps {
            let expected_off = ((d.seq as usize) % RING_SLOTS) * STRIDE;
            assert_eq!(d.offset as usize, expected_off);
            let view = FrameView::parse_and_validate(
                &resp_arena.0[expected_off..expected_off + d.len as usize],
            )
            .unwrap();
            assert_eq!(view.ops().nth(1).unwrap().body, b"63C");
        }

        // Now dispatch the remaining 3 requests (seq 256, 257, 258 -> slots 0, 1, 2).
        let dispatched_2 = session
            .dispatch_ring_batch(
                &req_arena.0,
                &mut resp_arena.0,
                STRIDE,
                &rx_ring,
                &tx_ring,
                3,
                0,
            )
            .unwrap();
        assert_eq!(dispatched_2, 3);
        assert!(rx_ring.is_empty());
        assert_eq!(tx_ring.len(), 3);
        for expected_seq in 256..259u64 {
            let d = tx_ring.pop().unwrap();
            assert_eq!(d.seq, expected_seq);
            let off = ((expected_seq as usize) % RING_SLOTS) * STRIDE;
            assert_eq!(d.offset as usize, off);
            let view =
                FrameView::parse_and_validate(&resp_arena.0[off..off + d.len as usize]).unwrap();
            assert_eq!(view.ops().nth(1).unwrap().body, b"63C");
        }
    }
}
