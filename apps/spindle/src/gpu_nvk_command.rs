//! `gpu nvk add-one`: the first client-driven RTX 3070 shader. Spindle asks the
//! GPU service (PD 53, route slot SWEEP_SLOT) to create its one compute context,
//! dispatch the pinned Mesa add-one fixture and report completion. Only builds of
//! sexgpu-nv with `nvk-submit-service` accept it; others answer unavailable.
use crate::Scrollback;
use sex_pdx::nvidia_gpu::{submit as s, GPU_PD, SWEEP_SLOT};

const TIMEOUT_MS: u64 = 3000;

struct Text { buf: [u8; 160], len: usize }
impl core::fmt::Write for Text {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let take = s.len().min(self.buf.len() - self.len);
        self.buf[self.len..self.len + take].copy_from_slice(&s.as_bytes()[..take]);
        self.len += take;
        Ok(())
    }
}
macro_rules! say { ($sb:expr, $($arg:tt)*) => {{
    let mut t = Text { buf: [0; 160], len: 0 };
    let _ = core::fmt::Write::write_fmt(&mut t, format_args!($($arg)*));
    $sb.push(&t.buf[..t.len.min(110)]);
}}}

fn name(word: u64) -> &'static str {
    match word {
        s::INVALID => "invalid",
        s::UNAVAILABLE => "unavailable",
        s::BUSY => "busy",
        s::LOST => "lost",
        _ => "ok",
    }
}

/// One request and the GPU service's one-word reply, other inbox traffic skipped.
fn call(op: u64, a0: u64, a1: u64) -> Result<u64, &'static str> {
    call_on(s::OP, op, a0, a1)
}

fn call_on(opcode: u64, op: u64, a0: u64, a1: u64) -> Result<u64, &'static str> {
    let deadline = sex_pdx::get_ticks().saturating_add(TIMEOUT_MS);
    let mut cur = sex_pdx::ipc_recv::pdx_call_recv(SWEEP_SLOT, opcode, op, a0, a1).map_err(|_| "no_route")?;
    loop {
        if let Some(m) = cur {
            if m.type_id == 1 && m.caller_pd == GPU_PD { return Ok(m.arg0); }
        }
        if sex_pdx::get_ticks() > deadline { return Err("timeout"); }
        cur = sex_pdx::pdx_try_listen_raw(0);
        if cur.is_none() { sex_pdx::sys_yield(); }
    }
}

pub fn command(args: &[u8], sb: &mut Scrollback) {
    if args == b"v3" {
        return v3_ring(sb);
    }
    if args != b"add-one" {
        sb.push(b"Usage: gpu nvk add-one | v3   (needs the NVIDIA boot with the NVK submit service)");
        return;
    }
    let started = sex_pdx::get_ticks();
    let handle = match call(s::CREATE, s::VERSION, 0) {
        Ok(h) if name(h) == "ok" && h != 0 => h,
        Ok(h) => { say!(sb, "gpu nvk: create refused ({})", name(h)); return; }
        Err(e) => { say!(sb, "gpu nvk: create failed ({})", e); return; }
    };
    let point = match call(s::DISPATCH, handle, s::MESA_ADD_ONE) {
        Ok(p) if p == s::POINT => p,
        Ok(p) => { say!(sb, "gpu nvk: dispatch refused ({} {:#x})", name(p), p); return; }
        Err(e) => { say!(sb, "gpu nvk: dispatch failed ({})", e); return; }
    };
    let deadline = sex_pdx::get_ticks().saturating_add(TIMEOUT_MS);
    loop {
        match call(s::POLL, handle, point) {
            Ok(1) => {
                let ms = sex_pdx::get_ticks().saturating_sub(started);
                sex_pdx::serial_record!("[spindle.gpu.nvk] add_one=complete handle={:#x} point={} ms={}", handle, point, ms);
                say!(sb, "RTX 3070 ran the add-one shader for Spindle: complete in {} ms.", ms);
                return;
            }
            Ok(0) if sex_pdx::get_ticks() < deadline => sex_pdx::sys_yield(),
            Ok(w) => {
                sex_pdx::serial_record!("[spindle.gpu.nvk] add_one=stopped reply={:#x}", w);
                say!(sb, "gpu nvk: not complete ({} {:#x}); `hw mesa_add_one` has the service's receipts.", name(w), w);
                return;
            }
            Err(e) => { say!(sb, "gpu nvk: poll failed ({})", e); return; }
        }
    }
}

/// `gpu nvk v3`: the agreed NVK v3 request ring, run after `gpu nvk add-one`.
/// Two sealed batches the service must complete through its own GPU release
/// (points 1 and 2), then one EXEC outside the allowed range that it must
/// refuse by losing the context.
fn v3_ring(sb: &mut Scrollback) {
    use sex_pdx::nvidia_gpu::{ring_v3 as ring, v3};
    let v3call = |call: v3::Call| {
        let w = call.wire();
        call_on(w.opcode, w.args[0], w.args[1], w.args[2])
    };
    let ok = |r: Result<u64, &'static str>| match r {
        Ok(w) if !v3::is_error(w) => Ok(w),
        Ok(w) => Err(match w { v3::BUSY => "busy", v3::STALE => "stale", v3::LOST => "lost",
            v3::DENIED => "denied", v3::UNSUPPORTED => "unsupported", _ => "invalid" }),
        Err(e) => Err(e),
    };
    let started = sex_pdx::get_ticks();
    let steps = (|| -> Result<(u64, u64, u64), (&'static str, &'static str)> {
        let epoch = ok(v3call(v3::Call::Open)).map_err(|e| ("open", e))?;
        let token = ok(v3call(v3::Call::CtxCreate { epoch, engines: v3::ENGINE_COMPUTE }))
            .map_err(|e| ("ctx_create", e))?;
        let ring_va = ok(v3call(v3::Call::CtxPage { context: token, which: v3::PAGE_RING }))
            .map_err(|e| ("ring_page", e))?;
        let status_va = ok(v3call(v3::Call::CtxPage { context: token, which: v3::PAGE_STATUS }))
            .map_err(|e| ("status_page", e))?;
        Ok((token, ring_va, status_va))
    })();
    let (token, ring_va, status_va) = match steps {
        Ok(t) => t,
        Err((step, why)) => {
            sex_pdx::serial_record!("[spindle.gpu.nvk.v3] stopped step={} reason={}", step, why);
            say!(sb, "gpu nvk v3: {} refused ({})", step, why);
            return;
        }
    };
    let ring = ring_va as *mut ring::Ring;
    let status = status_va as *const ring::Status;
    // SAFETY: the service lent these pages to this run: ring read/write, status read-only.
    let (magic, release_va) = unsafe {
        (core::ptr::addr_of!((*status).magic).read_volatile(), core::ptr::addr_of!((*status).release_va).read_volatile())
    };
    sex_pdx::serial_record!("[spindle.gpu.nvk.v3] context token={:#x} ring={:#x} status={:#x} magic={:#x} release_va={:#x}",
        token, ring_va, status_va, magic, release_va);
    if magic != ring::MAGIC {
        say!(sb, "gpu nvk v3: status page magic {:#x} is wrong", magic);
        return;
    }
    let mut tail = 0u32;
    let mut push = |records: &[ring::Record]| {
        for r in records {
            // SAFETY: as above; one writer (this run).
            unsafe { core::ptr::addr_of_mut!((*ring).records[tail as usize % ring::RECORDS]).write_volatile(*r) };
            tail = tail.wrapping_add(1);
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
        unsafe { core::ptr::addr_of_mut!((*ring).tail).write_volatile(tail) };
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        let awake = unsafe { core::ptr::addr_of!((*status).awake).read_volatile() };
        if awake == 0 { ok(v3call(v3::Call::Kick { context: token })) } else { Ok(0) }
    };
    let seal = |point: u64| ring::Record { op: ring::OP_SEAL, flags: 0, w: [point, 0, 0, 0, 0, 0, 0] };
    for point in 1..=2u64 {
        let t0 = sex_pdx::get_ticks();
        if let Err(e) = push(&[seal(point)]) {
            sex_pdx::serial_record!("[spindle.gpu.nvk.v3] stopped step=kick point={} reason={}", point, e);
            say!(sb, "gpu nvk v3: kick for point {} refused ({})", point, e);
            return;
        }
        let mut answer = Err("timeout");
        for _ in 0..10 {
            answer = ok(v3call(v3::Call::WaitPoint { context: token, point }));
            if answer != Ok(v3::WAIT_AGAIN) { break; }
        }
        let completed = unsafe { core::ptr::addr_of!((*status).completed).read_volatile() };
        let head = unsafe { core::ptr::addr_of!((*status).head).read_volatile() };
        sex_pdx::serial_record!("[spindle.gpu.nvk.v3] point={} wait={:?} completed={} head={} ms={}",
            point, answer, completed, head, sex_pdx::get_ticks().saturating_sub(t0));
        if answer != Ok(v3::WAIT_DONE) || completed < point {
            say!(sb, "gpu nvk v3: point {} not completed ({:?}, completed {})", point, answer, completed);
            return;
        }
    }
    // The service must refuse an EXEC outside its allowed range.
    let bad = ring::Record { op: ring::OP_EXEC, flags: 0, w: [0x1000, 64, 0, 0, 0, 0, 0] };
    let refused = push(&[bad, seal(3)]);
    let lost = unsafe { core::ptr::addr_of!((*status).lost).read_volatile() };
    let ms = sex_pdx::get_ticks().saturating_sub(started);
    sex_pdx::serial_record!("[spindle.gpu.nvk.v3] refusal kick={:?} lost={} total_ms={}", refused, lost, ms);
    if lost == ring::LOST_RECORD {
        sex_pdx::serial_record!("[spindle.gpu.nvk.v3] complete points=2 refusal=ok ms={}", ms);
        say!(sb, "RTX 3070 v3 ring: 2 batches completed by GPU release, bad record refused, {} ms.", ms);
    } else {
        say!(sb, "gpu nvk v3: bad record was not refused (lost={})", lost);
    }
}
