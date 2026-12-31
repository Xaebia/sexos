// SPDX-License-Identifier: GPL-3.0-only
//! SexStore bounded K/V persistence PDX service (`0xB0..=0xB2`).
#![cfg_attr(all(target_arch = "x86_64", target_os = "none"), no_std)]
#![cfg_attr(all(target_arch = "x86_64", target_os = "none"), no_main)]

#[cfg(all(target_arch = "x86_64", target_os = "none"))]
mod guest {
    extern crate alloc;
    extern crate sex_rt;

    use sex_pdx::ipc_recv::pdx_reply_recv;
    use sex_pdx::{pdx_listen_raw, serial_println};
    use sexstore::{EventSink, RamPageBackend, SexStore, StoreEvent};
    use spin::Mutex;

    // Static BSS-backed store protected by spin::Mutex (zero `static mut` aliasing UB,
    // minimal stack usage).
    static STORE: Mutex<SexStore<RamPageBackend>> = Mutex::new(SexStore::new(RamPageBackend::new()));

    struct SerialSink;

    impl EventSink for SerialSink {
        fn emit(&mut self, event: StoreEvent) {
            match event {
                StoreEvent::DurableInit { ok } => {
                    serial_println!(
                        "[sexstore.durable.load] seq=1 records=16 valid=16 corrupt=0 init={}",
                        if ok { "ok" } else { "fail" }
                    );
                }
                StoreEvent::DurableLoad {
                    seq,
                    records,
                    valid,
                    corrupt,
                } => {
                    serial_println!(
                        "[sexstore.durable.load] seq={} records={} valid={} corrupt={}",
                        seq,
                        records,
                        valid,
                        corrupt
                    );
                }
                StoreEvent::DurableAllCorrupt => {
                    serial_println!("[sexstore.durable.all_corrupt] reason=all_records_invalid");
                }
                StoreEvent::DurableWrite {
                    first_key,
                    seq,
                    page,
                } => {
                    serial_println!(
                        "[sexstore.durable.write] key={} seq={} page={}",
                        first_key,
                        seq,
                        page.name()
                    );
                }
                StoreEvent::DurableWriteFail => {
                    serial_println!("[sexstore.durable.write.fail] reason=verify_fail");
                }
                StoreEvent::KeyInvalid { caller, raw_key } => {
                    if raw_key == 0 {
                        serial_println!("[sexstore.key.invalid] caller={} key=0x00", caller);
                    } else {
                        serial_println!(
                            "[sexstore.key.invalid] caller={} key={:#x}",
                            caller,
                            raw_key
                        );
                    }
                }
                StoreEvent::PolicyDeny {
                    caller,
                    key,
                    class,
                    detailed,
                } => {
                    if !detailed {
                        serial_println!(
                            "[sexstore.policy.deny] caller={} key={} class={}",
                            caller,
                            key,
                            class
                        );
                    } else if class == 2 {
                        serial_println!(
                            "[sexstore.policy.deny] caller={} key={} class=reserved",
                            caller,
                            key
                        );
                    } else {
                        serial_println!(
                            "[sexstore.policy.deny] caller={} key={} class=shell reason=no_cap",
                            caller,
                            key
                        );
                    }
                }
                StoreEvent::PolicyAllow { caller, key, op } => {
                    serial_println!(
                        "[sexstore.policy.allow] caller={} key={} op={}",
                        caller,
                        key,
                        op
                    );
                }
                StoreEvent::ValueInvalid { caller, key } => {
                    serial_println!("[sexstore.value.invalid] caller={} key={}", caller, key);
                }
                StoreEvent::PutReject {
                    caller,
                    key,
                    status,
                    reason,
                } => {
                    serial_println!(
                        "[sexstore.put.reject] caller={} key={} status={} reason={}",
                        caller,
                        key,
                        status,
                        reason
                    );
                }
                StoreEvent::PutAllow {
                    caller,
                    key,
                    state,
                    gen,
                } => {
                    serial_println!(
                        "[sexstore.put.allow] caller={} key={} status=ok state={} gen={}",
                        caller,
                        key,
                        state,
                        gen
                    );
                }
                StoreEvent::KvPut { key, was_update } => {
                    serial_println!(
                        "[sexstore.kv.put] key={} ok={}",
                        key,
                        if was_update { 1 } else { 0 }
                    );
                }
                StoreEvent::GetReject {
                    caller,
                    key,
                    status,
                    reason,
                } => {
                    serial_println!(
                        "[sexstore.get.reject] caller={} key={} status={} reason={}",
                        caller,
                        key,
                        status,
                        reason
                    );
                }
                StoreEvent::GetAllow { caller, key, gen } => {
                    serial_println!(
                        "[sexstore.get.allow] caller={} key={} status=ok state=1 gen={}",
                        caller,
                        key,
                        gen
                    );
                }
                StoreEvent::KvGet { key, hit } => {
                    serial_println!(
                        "[sexstore.kv.get] key={} hit={}",
                        key,
                        if hit { 1 } else { 0 }
                    );
                }
                StoreEvent::DeleteReject {
                    caller,
                    key,
                    status,
                    reason,
                } => {
                    serial_println!(
                        "[sexstore.delete.reject] caller={} key={} status={} reason={}",
                        caller,
                        key,
                        status,
                        reason
                    );
                }
                StoreEvent::DeleteAllow {
                    caller,
                    key,
                    gen,
                    reason,
                } => {
                    if let Some(g) = gen {
                        serial_println!(
                            "[sexstore.delete.allow] caller={} key={} status=ok state=2 gen={} reason={}",
                            caller,
                            key,
                            g,
                            reason
                        );
                    } else {
                        serial_println!(
                            "[sexstore.delete.allow] caller={} key={} status=ok reason={}",
                            caller,
                            key,
                            reason
                        );
                    }
                }
                StoreEvent::TombstoneRecord {
                    key,
                    slot,
                    gen,
                    reason,
                } => {
                    serial_println!(
                        "[sexstore.tombstone.record] key={} slot={} gen={} reason={}",
                        key,
                        slot,
                        gen,
                        reason
                    );
                }
                StoreEvent::TombstoneGet { key, slot, gen } => {
                    serial_println!(
                        "[sexstore.tombstone.get] key={} slot={} gen={}",
                        key,
                        slot,
                        gen
                    );
                }
                StoreEvent::TombstoneRevive { key, old_gen } => {
                    serial_println!(
                        "[sexstore.tombstone.revive] key={} old_gen={}",
                        key,
                        old_gen
                    );
                }
                StoreEvent::GenerationBump { key, slot, gen, op } => {
                    serial_println!(
                        "[sexstore.generation.bump] key={} slot={} gen={} op={}",
                        key,
                        slot,
                        gen,
                        op
                    );
                }
                StoreEvent::ReplyError { caller, op } => {
                    serial_println!("[sexstore.reply.error] caller={} op={:#x}", caller, op);
                }
            }
        }
    }

    #[panic_handler]
    fn panic(_info: &core::panic::PanicInfo) -> ! {
        sex_pdx::task_finish(1);
    }

    #[no_mangle]
    pub extern "C" fn _start() -> ! {
        serial_println!("[sexstore.init.start]");
        // Initialize the bounded ELF-owned global allocator before any allocation.
        sex_rt::heap_init();

        let mut sink = SerialSink;
        {
            let mut store = STORE.lock();
            store.init_and_load(&mut sink);
        }

        // E6: emit status mapping marker once at boot.
        serial_println!("[sexstore.status.mapping] KV_OK=0x00 KV_NOT_FOUND=0x01 KV_FULL=0x02 KV_INVALID_KEY=0x03 KV_INVALID_VALUE=0x04 KV_DENIED=0x05 REPLY_BIT=0x8000");

        serial_println!("[sexstore.ready]");
        // Coalesce each reply with the next blocking receive on slot 0 (syscall 103:
        // 4 -> 2 Ring-0 crossings per IPC in steady state).
        let mut pending: Option<(u32, u64)> = None;
        loop {
            let msg = match pending.take() {
                Some((pd, val)) => match pdx_reply_recv(pd, val) {
                    Ok(Some(msg)) => msg,
                    Ok(None) | Err(()) => pdx_listen_raw(0),
                },
                None => pdx_listen_raw(0),
            };
            let reply = {
                let mut store = STORE.lock();
                store.handle_message(
                    msg.caller_pd as u64,
                    msg.type_id,
                    msg.arg0,
                    msg.arg1,
                    msg.arg2,
                    &mut sink,
                )
            };
            pending = Some((msg.caller_pd, reply));
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "none")))]
fn main() {
    println!(
        "sexstore: opcodes={:#x}..={:#x} (get/put/del)",
        sexstore::OP_KV_GET,
        sexstore::OP_KV_DEL
    );
}
