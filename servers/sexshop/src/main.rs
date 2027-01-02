// SPDX-License-Identifier: GPL-3.0-only
//! Sexshop package-store PDX server (`0x31C..=0x31E`).
#![cfg_attr(all(target_arch = "x86_64", target_os = "none"), no_std)]
#![cfg_attr(all(target_arch = "x86_64", target_os = "none"), no_main)]

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
mod guest {
    extern crate alloc;
    extern crate sex_rt;

    use alloc::collections::VecDeque;
    use alloc::format;
    use core::panic::PanicInfo;
    use sex_pdx::fs as w;
    use sex_pdx::ipc_recv::pdx_call_recv;
    use sex_pdx::memory_region::{QUERY_VIEW, READ, WRITE};
    use sex_pdx::{
        memory_region_info, memory_region_view, pdx_listen, pdx_reply, pdx_try_listen_raw,
        sys_set_state, sys_yield, PdxMessage, SLOT_STORAGE, SVC_STATE_LISTENING,
    };
    use sex_pkg::journal::BackendError;
    use sexshop::pdx::{
        CallerAuthority, PdxServer, BOOT_SPINDLE_PD, OP_APP_EXIT, SHELL_PD, SPINDLE_PDS,
    };
    use sexshop::storage::{DurableBacking, DurableStore};
    use sexshop::transactions::SexshopService;
    use sexshop::{OP_SEXSHOP_GRAFT, OP_SEXSHOP_QUERY};
    use spin::Mutex;

    // Compile-time ABI assertions verifying sexshop's PD constants stay locked to sex-pdx.
    const _: () = {
        assert!(SHELL_PD == sex_pdx::boot_routes::Svc::Shell as u32);
        assert!(BOOT_SPINDLE_PD == sex_pdx::app_catalog::SPINDLE_TARGETS[0]);
        assert!(SPINDLE_PDS.len() == sex_pdx::app_catalog::SPINDLE_TARGETS.len());
        let mut i = 0;
        while i < SPINDLE_PDS.len() {
            assert!(SPINDLE_PDS[i] == sex_pdx::app_catalog::SPINDLE_TARGETS[i]);
            i += 1;
        }
        assert!(OP_APP_EXIT == sex_pdx::app_lifecycle::OP_APP_EXIT);
    };

    const FILES_PD: u32 = sex_pdx::boot_routes::Svc::Files as u32;
    const SEXFILES_STORE_DIR: &[u8] = b"/system/sexshop";
    const SEXFILES_STORE_IMAGE: &[u8] = b"/system/sexshop/store.img";
    const SEXFILES_CAPACITY_BYTES: usize = 512 * 1024;
    const STATIC_CAPACITY_BYTES: usize = 256 * 1024;
    const GUEST_CACHE_BYTES: usize = 256 * 1024;
    const GUEST_CACHE_ENTRIES: usize = 64;
    const MAX_DEFERRED_MSGS: usize = 64;
    const MAX_FS_POLL_ITERS: usize = 4096;

    #[repr(C, align(4096))]
    struct StaticDurableBuffer([u8; STATIC_CAPACITY_BYTES]);

    static STATIC_REGION: Mutex<StaticDurableBuffer> =
        Mutex::new(StaticDurableBuffer([0u8; STATIC_CAPACITY_BYTES]));

    /// Fallback checksummed dual-slot backing in the service's ELF-owned static buffer
    /// when BOOT did not attach a `SLOT_STORAGE` file region.
    struct StaticRegionBacking;

    impl DurableBacking for StaticRegionBacking {
        fn capacity_bytes(&self) -> usize {
            STATIC_CAPACITY_BYTES
        }

        fn read_at(&self, offset: usize, buf: &mut [u8]) -> Result<(), BackendError> {
            let end = offset
                .checked_add(buf.len())
                .ok_or_else(|| BackendError::Io("static read offset overflow".into()))?;
            if end > STATIC_CAPACITY_BYTES {
                return Err(BackendError::Io("static read out of bounds".into()));
            }
            let guard = STATIC_REGION.lock();
            buf.copy_from_slice(&guard.0[offset..end]);
            Ok(())
        }

        fn write_at(&mut self, offset: usize, data: &[u8]) -> Result<(), BackendError> {
            let end = offset
                .checked_add(data.len())
                .ok_or_else(|| BackendError::Io("static write offset overflow".into()))?;
            if end > STATIC_CAPACITY_BYTES {
                return Err(BackendError::Io("static write out of bounds".into()));
            }
            let mut guard = STATIC_REGION.lock();
            guard.0[offset..end].copy_from_slice(data);
            Ok(())
        }

        fn sync(&mut self) -> Result<(), BackendError> {
            Ok(())
        }
    }

    /// Persistent `sexfiles`-backed store over `SLOT_STORAGE` + `sex_pdx::fs::CLIENT_SLOT`,
    /// persisting the dual-slot BLAKE3 store image to `/system/sexshop/store.img`.
    struct SexFilesBacking {
        region_va: usize,
        seq: u32,
        deferred: VecDeque<PdxMessage>,
    }

    impl SexFilesBacking {
        fn try_attach() -> Option<Self> {
            let rights = QUERY_VIEW | READ | WRITE;
            let info = memory_region_info(w::CLIENT_SLOT).ok()?;
            if info.length < w::REGION_BYTES as u64 || (info.rights & rights) != rights {
                return None;
            }
            let view =
                memory_region_view(w::CLIENT_SLOT, 0, w::REGION_BYTES as u64, rights).ok()?;
            if view.virtual_address == 0 || view.length < w::REGION_BYTES as u64 {
                return None;
            }
            let mut backing = Self {
                region_va: view.virtual_address as usize,
                seq: 0,
                deferred: VecDeque::new(),
            };
            // Verify SLOT_STORAGE is actually granted and live before committing to it.
            if backing.fs_call(w::PING, b"", 0, 0, None).is_err() {
                return None;
            }
            match backing.fs_call(w::MKDIR, SEXFILES_STORE_DIR, 0, 0, None) {
                Ok(_) | Err(w::EXISTS) => {}
                Err(_) => return None,
            }
            match backing.fs_call(w::CREATE, SEXFILES_STORE_IMAGE, 0, 0, None) {
                Ok(_) | Err(w::EXISTS) => {}
                Err(_) => return None,
            }
            Some(backing)
        }

        fn region_mut(&mut self) -> &mut [u8] {
            // SAFETY: `region_va` was validated via `memory_region_view` for `REGION_BYTES`.
            unsafe { core::slice::from_raw_parts_mut(self.region_va as *mut u8, w::REGION_BYTES) }
        }

        fn region(&self) -> &[u8] {
            // SAFETY: `region_va` was validated via `memory_region_view` for `REGION_BYTES`.
            unsafe { core::slice::from_raw_parts(self.region_va as *const u8, w::REGION_BYTES) }
        }

        fn fs_call(
            &mut self,
            kind: u8,
            path: &[u8],
            offset: u64,
            length: u64,
            write_data: Option<&[u8]>,
        ) -> Result<u32, u8> {
            if path.len() > w::PATH_BYTES {
                return Err(w::NAME);
            }
            {
                let reg = self.region_mut();
                reg[..path.len()].copy_from_slice(path);
                if let Some(data) = write_data {
                    if data.len() > w::IO_MAX {
                        return Err(w::INVALID);
                    }
                    reg[w::PATH_BYTES..w::PATH_BYTES + data.len()].copy_from_slice(data);
                }
            }
            self.seq = self.seq.wrapping_add(1) & 0xFF_FFFF;
            if self.seq == 0 {
                self.seq = 1;
            }
            let seq = self.seq;
            let req = w::Request {
                seq,
                kind,
                path_len: path.len() as u16,
                offset,
                length,
            };
            let [a0, a1, a2] = req.args();
            let mut first = match pdx_call_recv(SLOT_STORAGE, w::OP, a0, a1, a2) {
                Ok(m) => m,
                Err(_) => return Err(w::UNAVAILABLE),
            };
            for _ in 0..MAX_FS_POLL_ITERS {
                let msg = match first.take().or_else(|| pdx_try_listen_raw(0)) {
                    Some(m) => m,
                    None => {
                        sys_yield();
                        continue;
                    }
                };
                if msg.type_id == 1 && msg.caller_pd == FILES_PD {
                    if let Some((rseq, status, value)) = w::decode_reply(msg.arg0) {
                        if rseq == seq {
                            return if status == w::OK {
                                Ok(value)
                            } else {
                                Err(status)
                            };
                        }
                    }
                } else if msg.type_id != 0 && self.deferred.len() < MAX_DEFERRED_MSGS {
                    self.deferred.push_back(msg);
                }
            }
            Err(w::UNAVAILABLE)
        }

        fn pop_deferred(&mut self) -> Option<PdxMessage> {
            self.deferred.pop_front()
        }

        fn read_bytes(&mut self, offset: usize, buf: &mut [u8]) -> Result<(), BackendError> {
            let end = offset
                .checked_add(buf.len())
                .ok_or_else(|| BackendError::Io("sexfiles read offset overflow".into()))?;
            if end > SEXFILES_CAPACITY_BYTES {
                return Err(BackendError::Io("sexfiles read out of bounds".into()));
            }
            let mut done = 0usize;
            while done < buf.len() {
                let chunk = (buf.len() - done).min(w::IO_MAX);
                match self.fs_call(
                    w::READ,
                    SEXFILES_STORE_IMAGE,
                    (offset + done) as u64,
                    chunk as u64,
                    None,
                ) {
                    Ok(0) => {
                        // Unwritten tail of a freshly created image reads as zeroes.
                        buf[done..].fill(0);
                        break;
                    }
                    Ok(n) => {
                        let n = (n as usize).min(chunk);
                        let data = &self.region()[w::PATH_BYTES..w::PATH_BYTES + n];
                        buf[done..done + n].copy_from_slice(data);
                        done += n;
                    }
                    Err(w::NOT_FOUND) => {
                        buf[done..].fill(0);
                        break;
                    }
                    Err(st) => {
                        return Err(BackendError::Io(format!("sexfiles read status={st}")));
                    }
                }
            }
            Ok(())
        }

        fn write_bytes(&mut self, offset: usize, data: &[u8]) -> Result<(), BackendError> {
            let end = offset
                .checked_add(data.len())
                .ok_or_else(|| BackendError::Io("sexfiles write offset overflow".into()))?;
            if end > SEXFILES_CAPACITY_BYTES {
                return Err(BackendError::Io("sexfiles write out of bounds".into()));
            }
            let mut done = 0usize;
            while done < data.len() {
                let chunk = (data.len() - done).min(w::IO_MAX);
                let written = self
                    .fs_call(
                        w::WRITE,
                        SEXFILES_STORE_IMAGE,
                        (offset + done) as u64,
                        chunk as u64,
                        Some(&data[done..done + chunk]),
                    )
                    .map_err(|st| BackendError::Io(format!("sexfiles write status={st}")))?
                    as usize;
                if written == 0 || written > chunk {
                    return Err(BackendError::Io("sexfiles invalid write length".into()));
                }
                done += written;
            }
            Ok(())
        }

        fn sync_fs(&mut self) -> Result<(), BackendError> {
            self.fs_call(w::SYNC, b"", 0, 0, None)
                .map(|_| ())
                .map_err(|st| BackendError::Io(format!("sexfiles sync status={st}")))
        }
    }

    /// Unified guest durable backing: `sexfiles` persistent image when BOOT granted
    /// `SLOT_STORAGE` + `CLIENT_SLOT`, else checksummed dual-slot static region.
    enum GuestBacking {
        SexFiles(Mutex<SexFilesBacking>),
        Static(StaticRegionBacking),
    }

    impl GuestBacking {
        fn open_best() -> Self {
            if let Some(fs_backing) = SexFilesBacking::try_attach() {
                Self::SexFiles(Mutex::new(fs_backing))
            } else {
                Self::Static(StaticRegionBacking)
            }
        }

        fn label(&self) -> &'static str {
            match self {
                Self::SexFiles(_) => "sexfiles",
                Self::Static(_) => "static_ab",
            }
        }

        fn pop_deferred(&mut self) -> Option<PdxMessage> {
            match self {
                Self::SexFiles(fs) => fs.lock().pop_deferred(),
                Self::Static(_) => None,
            }
        }
    }

    impl DurableBacking for GuestBacking {
        fn capacity_bytes(&self) -> usize {
            match self {
                Self::SexFiles(_) => SEXFILES_CAPACITY_BYTES,
                Self::Static(s) => s.capacity_bytes(),
            }
        }

        fn read_at(&self, offset: usize, buf: &mut [u8]) -> Result<(), BackendError> {
            match self {
                Self::Static(s) => s.read_at(offset, buf),
                Self::SexFiles(fs_lock) => fs_lock.lock().read_bytes(offset, buf),
            }
        }

        fn write_at(&mut self, offset: usize, data: &[u8]) -> Result<(), BackendError> {
            match self {
                Self::Static(s) => s.write_at(offset, data),
                Self::SexFiles(fs_lock) => fs_lock.lock().write_bytes(offset, data),
            }
        }

        fn sync(&mut self) -> Result<(), BackendError> {
            match self {
                Self::Static(s) => s.sync(),
                Self::SexFiles(fs_lock) => fs_lock.lock().sync_fs(),
            }
        }
    }

    #[panic_handler]
    fn panic(_info: &PanicInfo) -> ! {
        sex_pdx::task_finish(1);
    }

    #[no_mangle]
    pub extern "C" fn _start() -> ! {
        sex_rt::heap_init();

        let backing = GuestBacking::open_best();
        let backing_label = backing.label();
        let store = match DurableStore::open(backing) {
            Ok(s) => s,
            Err(_) => {
                // Corrupt primary medium: fail safely to a clean static durable region rather
                // than panicking in a boot loop.
                sex_pdx::serial_record!("[sexshop.storage.corrupt] fallback=static_ab");
                DurableStore::open(GuestBacking::Static(StaticRegionBacking))
                    .unwrap_or_else(|_| sex_pdx::task_finish(1))
            }
        };
        let generation = store.generation();
        let mut service =
            SexshopService::with_cache_limits(store, GUEST_CACHE_BYTES, GUEST_CACHE_ENTRIES);
        let recovered = service
            .recover_pending()
            .map(|r| r.recovered)
            .unwrap_or(0);

        let authority = CallerAuthority::new_sexos_defaults();
        let spindle_count = authority.spindle_pds().len();
        let mut server = PdxServer::new(service, authority);

        unsafe {
            let _ = sys_set_state(SVC_STATE_LISTENING);
        }
        sex_pdx::serial_record!(
            "[sexshop.ready] ops={:#x}..={:#x} backing={} gen={} recovered={} spindle_pds={}",
            OP_SEXSHOP_GRAFT,
            OP_SEXSHOP_QUERY,
            backing_label,
            generation,
            recovered,
            spindle_count
        );

        loop {
            let msg = match server
                .service_mut()
                .engine_mut()
                .backend_mut()
                .backing_mut()
                .pop_deferred()
            {
                Some(queued) => queued,
                None => pdx_listen(),
            };
            if msg.type_id == 0 {
                sys_yield();
                continue;
            }
            if let Some(reply) = server.handle_message(
                msg.caller_pd,
                msg.type_id,
                msg.arg0,
                msg.arg1,
                msg.arg2,
            ) {
                let _ = pdx_reply(msg.caller_pd, reply);
            }
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
fn main() {
    println!(
        "sexshop-server: opcodes=0x{:x}..=0x{:x} (graft/prune/query)",
        sexshop::OP_SEXSHOP_GRAFT,
        sexshop::OP_SEXSHOP_QUERY
    );
}
