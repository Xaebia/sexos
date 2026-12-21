// SPDX-License-Identifier: GPL-3.0-only
//! `run nvkpin`: a program-row NVK v3 client for the kernel GPU memory loan
//! (step B). It opens a session on the GPU service, makes a compute and a bind
//! context (their ring/status pages are lent into this run's arena), writes a
//! one-release pushbuffer into a fresh heap page, offers that page to the GPU
//! service, pins and binds it, EXECs it, and checks the GPU wrote the word
//! back. Then it ends with the loan still out: the service must give it back.
//! On a program channel (all NVK queue objects) it also EXECs a 3D push:
//! SET_OBJECT C797 on subchannel 0 and a one-word report-semaphore release
//! from the 3D engine (the push proven by the GR control on the x17).
//! No window; receipts are `[nvkpin] ...` lines.
#![no_std]
#![no_main]

use sex_pdx::nvidia_gpu::{ring_v3 as ring, v3, GPU_PD, SWEEP_SLOT};

/// Fixture bind window of the GPU service (nvk_v3_fixture.rs BIND_VA).
const BIND_VA: u64 = 0x0070_0000;
const TARGET: u64 = 0x800;
const WORD: u32 = 0x5ec0_0001;
const PUSH_3D: u64 = 0x100;
const TARGET_3D: u64 = 0x840;
const WORD_3D: u32 = 0x3d00_0001;
/// Mesa's queue mask for a graphics + compute + copy queue.
const QUEUE_3D: u64 = v3::ENGINE_COPY | v3::ENGINE_3D | v3::ENGINE_COMPUTE;
const TIMEOUT_MS: u64 = 3000;
/// W1a baseline workload: WaitPoint completions per boot (`nvk-wait-sweep`).
#[cfg(feature = "nvk-wait-sweep")]
const SWEEP_ROUNDS: u32 = 1000;
/// W1a-v3: EXEC records per sweep round (each re-EXECs the same push).
/// v575 (1 EXEC, tiny compute push): every completion landed in the
/// 4096-iteration pre-sleep spin (steps == 0), so no wait_step was reached.
/// v576 (32 EXEC) failed inside Kick: V3FixtureChannel::stage_entry allows
/// only V3_SLOTS - 1 = 31 outstanding GPFIFO entries per publish
/// (V3_SLOTS = 32 = PAGE / 2 / 64), and N EXEC + the SEAL's release service
/// entry must fit: 32 + 1 = 33 > 31 -> LOST_FAULT. Safe max is 30 EXEC + 1.
/// v3/v4 used 4 EXECs of the 3D push (three_d). v577 was still inside the
/// spin; v578 (spin 0 via nvk-v3-wait-stats) reached wait_step but 681/704/402
/// completions were the early return of wait_step at a coalesced pending wake
/// (the request message's own wake, consumed by the next park -> WakeConsumed)
/// and the 4x3D work was already done by the next check. d_irq was 0.
/// v5: 16 EXECs (~4x the v4 work, ~26k cycles) so completion is still pending
/// after that coalesced wake is consumed; the following wait_step then must
/// really sleep (timer or GPU MSI). 16 + 1 = 17 staged entries <= 31 (safe).
#[cfg(feature = "nvk-wait-sweep")]
const SWEEP_BATCH: usize = 16;

#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    sex_pdx::serial_record!("[nvkpin.fatal] {}", info);
    sex_pdx::task_finish(1);
}

/// One request and the GPU service's one-word reply, other inbox traffic skipped.
fn call(c: v3::Call) -> Result<u64, &'static str> {
    let w = c.wire();
    let deadline = sex_pdx::get_ticks().saturating_add(TIMEOUT_MS);
    let mut cur = sex_pdx::ipc_recv::pdx_call_recv(SWEEP_SLOT, w.opcode, w.args[0], w.args[1], w.args[2])
        .map_err(|_| "no_route")?;
    loop {
        if let Some(m) = cur {
            if m.type_id == 1 && m.caller_pd == GPU_PD {
                return match m.arg0 {
                    v if !v3::is_error(v) => Ok(v),
                    v3::BUSY => Err("busy"), v3::STALE => Err("stale"), v3::LOST => Err("lost"),
                    v3::DENIED => Err("denied"), v3::UNSUPPORTED => Err("unsupported"), _ => Err("invalid"),
                };
            }
        }
        if sex_pdx::get_ticks() > deadline { return Err("timeout"); }
        cur = sex_pdx::pdx_try_listen_raw(0);
        if cur.is_none() { sex_pdx::sys_yield(); }
    }
}

fn stop(step: &str, why: &str) -> ! {
    sex_pdx::serial_record!("[nvkpin] stopped step={} reason={}", step, why);
    sex_pdx::task_finish(2);
}

#[no_mangle]
pub extern "C" fn _start() -> ! {
    let started = sex_pdx::get_ticks();
    let me = sex_pdx::app_lifecycle::catalog(sex_pdx::app_lifecycle::SELF_CATALOG_SLOT).map(|i| i.target_pd).unwrap_or(0);
    let epoch = call(v3::Call::Open).unwrap_or_else(|e| stop("open", e));
    let mut contexts = [(0u64, 0u64, 0u64); 3];
    let mut three_d = false;
    for (k, engines) in [QUEUE_3D, v3::ENGINE_BIND].into_iter().enumerate() {
        // The fixture channel offers compute only; a program channel all engines.
        let token = match call(v3::Call::CtxCreate { epoch, engines }) {
            Ok(token) => { three_d |= engines == QUEUE_3D; token }
            Err("unsupported") if engines == QUEUE_3D =>
                call(v3::Call::CtxCreate { epoch, engines: v3::ENGINE_COMPUTE }).unwrap_or_else(|e| stop("ctx_create", e)),
            Err(e) => stop("ctx_create", e),
        };
        let ring_va = call(v3::Call::CtxPage { context: token, which: v3::PAGE_RING }).unwrap_or_else(|e| stop("ring_page", e));
        let status_va = call(v3::Call::CtxPage { context: token, which: v3::PAGE_STATUS }).unwrap_or_else(|e| stop("status_page", e));
        contexts[k] = (token, ring_va, status_va);
    }
    // W1a: a second GPU queue context (slot 2) so the sweep below waits on two
    // contexts. Create it before the `run` closure borrows `contexts`.
    #[cfg(feature = "nvk-wait-sweep")]
    {
        let engines = if three_d { QUEUE_3D } else { v3::ENGINE_COMPUTE };
        let token = call(v3::Call::CtxCreate { epoch, engines }).unwrap_or_else(|e| stop("ctx_create_sweep", e));
        let ring_va = call(v3::Call::CtxPage { context: token, which: v3::PAGE_RING }).unwrap_or_else(|e| stop("ring_page_sweep", e));
        let status_va = call(v3::Call::CtxPage { context: token, which: v3::PAGE_STATUS }).unwrap_or_else(|e| stop("status_page_sweep", e));
        contexts[2] = (token, ring_va, status_va);
    }
    // This program has no allocator, so a raw grow cannot be handed out twice.
    let page = match sex_pdx::program_memory::grow(1) {
        Ok(m) if m.pages != 0 => m.end() - 4096,
        _ => stop("grow", "refused"),
    };
    let words = page as *mut u32;
    // open-gpu-doc clc56f.h, as Nouveau gv100_fence: SEM_ADDR_LO/HI, PAYLOAD_LO,
    // then SEM_EXECUTE = RELEASE | RELEASE_WFI.
    let target = BIND_VA + TARGET;
    let inc = |method: u32, count: u32| 1u32 << 29 | count << 16 | method >> 2;
    let push = [inc(0x5c, 3), target as u32, (target >> 32) as u32, WORD, inc(0x6c, 1), 1 | 1 << 20];
    // graphics_probe.rs GraphicsFencePacket (x17-proven): SET_OBJECT 0xc797,
    // NO_OPERATION, then SET_REPORT_SEMAPHORE payload lo/hi, address lo/hi,
    // execute = RELEASE, one word (bit 13), flushes on.
    let target_3d = BIND_VA + TARGET_3D;
    let push_3d = [inc(0x0000, 1), 0xc797, inc(0x0100, 1), 0, inc(0x0158, 5),
        WORD_3D, 0, target_3d as u32, (target_3d >> 32) as u32, 1 << 13];
    // SAFETY: this run's own fresh heap page.
    unsafe {
        core::ptr::write_bytes(page as *mut u8, 0, 4096);
        for (i, w) in push.iter().enumerate() { words.add(i).write_volatile(*w); }
        for (i, w) in push_3d.iter().enumerate() { words.add(PUSH_3D as usize / 4 + i).write_volatile(*w); }
    }
    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    let access = sex_pdx::dma_lend::DEVICE_READ | sex_pdx::dma_lend::DEVICE_WRITE;
    if let Err(status) = sex_pdx::dma_lend::offer_to(GPU_PD, page, 4096, access) {
        sex_pdx::serial_record!("[nvkpin] offer status={:#x}", status);
        stop("offer", "kernel");
    }
    let object = call(v3::Call::MemPin { epoch, address: page, pages: 1 }).unwrap_or_else(|e| stop("mem_pin", e));
    sex_pdx::serial_record!("[nvkpin] pin target={} object={} page={:#x} compute={:#x} bind={:#x} three_d={}",
        me, object, page, contexts[0].0, contexts[1].0, three_d as u8);
    let run = |k: usize, records: &[ring::Record], point: u64| -> Result<u64, &'static str> {
        let (token, ring_va, status_va) = contexts[k];
        let ring = ring_va as *mut ring::Ring;
        let status = status_va as *const ring::Status;
        // SAFETY: the service lent these pages to this run: ring read/write, status read-only.
        unsafe {
            let tail = core::ptr::addr_of!((*ring).tail).read_volatile();
            for (i, r) in records.iter().enumerate() {
                core::ptr::addr_of_mut!((*ring).records[(tail as usize + i) % ring::RECORDS]).write_volatile(*r);
            }
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            core::ptr::addr_of_mut!((*ring).tail).write_volatile(tail + records.len() as u32);
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        call(v3::Call::Kick { context: token })?;
        let mut answer = Err("timeout");
        for _ in 0..10 {
            answer = call(v3::Call::WaitPoint { context: token, point });
            if answer != Ok(v3::WAIT_AGAIN) { break; }
        }
        let completed = unsafe { core::ptr::addr_of!((*status).completed).read_volatile() };
        let lost = unsafe { core::ptr::addr_of!((*status).lost).read_volatile() };
        sex_pdx::serial_record!("[nvkpin] context={} wait={:?} completed={} lost={}", k, answer, completed, lost);
        if answer != Ok(v3::WAIT_DONE) { return Err(if lost != 0 { "lost" } else { "not_completed" }); }
        Ok(completed)
    };
    let seal = |point: u64| ring::Record { op: ring::OP_SEAL, flags: 0, w: [point, 0, 0, 0, 0, 0, 0] };
    let bind = ring::Record { op: ring::OP_BIND, flags: 0, w: [BIND_VA, object, 0, 4096, 0, 0, 0] };
    if let Err(e) = run(1, &[bind, seal(1)], 1) { stop("bind", e); }
    let exec = ring::Record { op: ring::OP_EXEC, flags: 0, w: [BIND_VA, (push.len() * 4) as u64, 0, 0, 0, 0, 0] };
    if let Err(e) = run(0, &[exec, seal(1)], 1) { stop("exec", e); }
    if three_d {
        let exec_3d = ring::Record { op: ring::OP_EXEC, flags: 0,
            w: [BIND_VA + PUSH_3D, (push_3d.len() * 4) as u64, 0, 0, 0, 0, 0] };
        if let Err(e) = run(0, &[exec_3d, seal(2)], 2) { stop("exec_3d", e); }
        // SAFETY: as below; the 3D engine wrote it before the service's release.
        let word = unsafe { words.add(TARGET_3D as usize / 4).read_volatile() };
        sex_pdx::serial_record!("[nvkpin] word_3d={:#010x} expected={:#010x} engine=c797", word, WORD_3D);
        if word != WORD_3D { stop("word_3d", "3d_engine_did_not_write"); }
    }
    // W1a baseline workload (`nvk-wait-sweep`): SWEEP_ROUNDS WaitPoint
    // completions spread evenly over two GPU queue contexts (slot 0, slot 2).
    // Every round re-EXECs the push above SWEEP_BATCH times and SEALs the
    // next point of that context; the service's feature-gated `w1a` counters
    // classify the wake that completed it. v3: SWEEP_BATCH = 4 copies of the
    // (slower) 3D push when three_d (x17 program channel), else the compute
    // push. 4 EXEC + 1 SEAL = 5 entries <= the 31-outstanding V3_SLOTS limit.
    #[cfg(feature = "nvk-wait-sweep")]
    {
        let exec_w1a = if three_d {
            ring::Record { op: ring::OP_EXEC, flags: 0,
                w: [BIND_VA + PUSH_3D, (push_3d.len() * 4) as u64, 0, 0, 0, 0, 0] }
        } else {
            ring::Record { op: ring::OP_EXEC, flags: 0, w: [BIND_VA, (push.len() * 4) as u64, 0, 0, 0, 0, 0] }
        };
        let mut batch = [exec_w1a; SWEEP_BATCH + 1];
        // ctx 0 sealed: 2 after the 3D push, else 1 after the base exec.
        let mut next = [if three_d { 3u64 } else { 2u64 }, 1u64];
        for round in 0..SWEEP_ROUNDS {
            let which = (round & 1) as usize;
            let k = if which == 0 { 0 } else { 2 };
            let point = next[which];
            next[which] += 1;
            let seal_point = ring::Record { op: ring::OP_SEAL, flags: 0, w: [point, 0, 0, 0, 0, 0, 0] };
            batch[SWEEP_BATCH] = seal_point;
            if let Err(e) = run(k, &batch[..SWEEP_BATCH + 1], point) { stop("wait_sweep", e); }
            if round % 100 == 0 {
                sex_pdx::serial_record!("[nvkpin] wait_sweep round={} context={} point={}", round, k, point);
            }
        }
        sex_pdx::serial_record!("[nvkpin] wait_sweep complete rounds={} contexts=2 batch={}", SWEEP_ROUNDS, SWEEP_BATCH);
    }
    // SAFETY: this run's page; the GPU wrote it before the service's release.
    let word = unsafe { words.add(TARGET as usize / 4).read_volatile() };
    let ms = sex_pdx::get_ticks().saturating_sub(started);
    sex_pdx::serial_record!("[nvkpin] word={:#010x} expected={:#010x} ms={}", word, WORD, ms);
    if word == WORD {
        sex_pdx::serial_record!("[nvkpin] complete page={:#x} loan=out ms={} (ending now: the service must give the loan back)", page, ms);
        sex_pdx::task_finish(0);
    }
    stop("word", "gpu_did_not_write");
}
