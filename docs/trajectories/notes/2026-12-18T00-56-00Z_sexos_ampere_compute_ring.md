# 2026-12-18T00-56-00Z_sexos_ampere_compute_ring

- **Timestamp:** `2026-12-18T00:56:00Z`
- **Teacher:** `google/antigravity` (`cot_access=summary`, `effort=high`)
- **Domain:** `sexos-gpu-compute`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/sexos-sub1 cargo test -p sex-gpu-nv && cargo check -p sex-pdx --target x86_64-unknown-none && cargo check -p sexgpu-nv --target x86_64-sex.json -Z build-std=core,compiler_builtins,alloc -Z build-std-features=compiler-builtins-mem && rm -rf /tmp/sexos-sub1` (repaired=True)

## Task
Implement persistent Ampere compute+DMA submission ring (ComputeSubmitRing) in crates/sex-gpu-nv/src/compute_ring.rs, zero-copy PDX wire opcodes/structs in crates/sex-pdx/src/nvidia_gpu.rs, and wire live ring + PDX dispatch into servers/sexgpu-nv/src/main.rs.

## Context
Repo: /Users/xmacbookm5/Projects/Sex (arm64 macOS host; x86_64-sex SexOS target). Crates: sex-gpu-nv (#![no_std], zero alloc), sex-pdx (#![no_std]), servers/sexgpu-nv.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect Ampere QMD_V03_00, PushBuf/GPFIFO/USERD/0xC7B5 layouts, GMMU v2 page tables, existing PDX opcodes, and Stage N4d smoke setup before designing ring state and wire contracts.
**Action:**
```
read_file(crates/sex-gpu-nv/src/qmd.rs, pushbuf.rs, gmmu.rs, compute_rm.rs; crates/sex-pdx/src/nvidia_gpu.rs, lib.rs; servers/sexgpu-nv/src/main.rs)
```
**Observation:**
```
PushBuf::dma_copy_linear takes (subc, dst_va, src_va, len) using verified 0xC7B5 offsets (0x0400..0x0418, 0x0300); QmdV03_00 exposes DEPENDENT_QMD0 and RELEASE0/RELEASE1 (<1 TiB 40-bit VA); sexgpu-nv boots Stage N4d with GPFIFO slot 0 and sleeps in pdx_try_listen_raw/sys_wait_self.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Implement #![no_std] zero-alloc ComputeSubmitRing with atomic preflighting, circular GPFIFO/pushbuffer/QMD-slot wrap-around, multi-domain batching with single BAR0 doorbell kick, RELEASE0/RELEASE1 fallback, and 64-bit Acquire fence polling.
**Action:**
```
write_file(crates/sex-gpu-nv/src/compute_ring.rs) && CARGO_TARGET_DIR=/tmp/sexos-sub1 cargo test -p sex-gpu-nv
```
**Observation:**
```
Initial test compilation hit borrow-checker E0499/E0502 because tests borrowed userd/sem while ring owned &mut [u8] slices, plus 2 unused warnings.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Add read-only ring inspection accessors (userd_gp_put, gpfifo_entry_raw, pushbuf_dword_at, qmd_at_slot) and test-only simulate_gpu_completion helper, remove unused items, and add active-head pushbuffer wrap test.
**Action:**
```
edit_file(crates/sex-gpu-nv/src/compute_ring.rs) && CARGO_TARGET_DIR=/tmp/sexos-sub1 cargo test -p sex-gpu-nv
```
**Observation:**
```
6/6 compute_ring unit tests and all 60 sex-gpu-nv tests passed with zero warnings.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Add collision-free 0x4E56_4331..0x4E56_4334 PDX opcodes and #[repr(C)] Copy GpuComputeReq/GpuComputeOp/GpuFenceReply structs in nvidia_gpu.rs, then wire persistent ring init after Stage N4d and non-panicking PDX dispatch into sexgpu-nv without dereferencing untrusted caller pointers.
**Action:**
```
edit_file(crates/sex-pdx/src/nvidia_gpu.rs, servers/sexgpu-nv/src/main.rs) && verify sex-gpu-nv tests, x86_64-unknown-none sex-pdx check, x86_64-sex release build + key_bytes.py, and rustc --test on nvidia_gpu wire contract.
```
**Observation:**
```
All 60 sex-gpu-nv tests pass; sex-pdx checks cleanly on x86_64-unknown-none and --test direct_read on x86_64-unknown-linux-musl; sexgpu-nv builds cleanly for x86_64-sex.json and passes scripts/key_bytes.py; 2/2 nvidia_gpu wire tests pass.
```

## Verifier Notes
Host cargo test -p sex-pdx fails in pre-existing unrelated files on arm64 Darwin (sched.rs x86_64 asm, bt_bonds.rs std Vec); nvidia_gpu wire tests verified via rustc --test (2/2 pass) and x86_64 target checks. /tmp/sexos-sub1 removed.
