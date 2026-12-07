# Ring-0 TCB Extraction Phase K-Ext 1: `dgpu.rs` Policy -> Ring-3 `crates/sex-dgpu-policy`

- **Branch:** `mw2/w1-l2-ring0-dgpu-extraction` (off `origin/master` `71f20a827`)
- **Status:** Phase K-Ext 1 crate landed (`crates/sex-dgpu-policy`); `kernel/src/` kept 100% untouched and build-clean pending coordinated x17 R1 cut-over train.
- **Guardrails:** `docs/DESIGN_GUARDRAILS.md` (Section 1: mechanism in ring 0, policy in ring 3) & `scripts/tests/test_kernel_design_guardrails.py`.

---

## 1. Ring-0 Audit Findings

### 1.1 `kernel/src/hal/dgpu.rs` (267 lines)
Every helper in `kernel/src/hal/dgpu.rs` is live and tightly coupled to `kernel/src/init.rs:239`, `kernel/src/lease_handover.rs:33`, `kernel/src/hal/acpi.rs:872` (`FW_DGPU`), and `servers/sexacpi/src/main.rs`. There is **zero dead code** to delete unilaterally without breaking boot-log gates or `sexacpi` IPC.

Breakdown of **mechanism (stays in ring 0)** vs **policy / duplication (extracts to ring 3 or `sex-pcipm`)**:

| Lines | Symbol(s) | Classification | Extraction Seam |
|---|---|---|---|
| `33-40` | `Bdf`, `rd`, `wr`, `exists` | Mechanism | Stays (or reuses `sex_pcipm::Bdf` / `pci_power::Hw`). |
| `43-62` | `pm_cap`, `set_pm_state`, `pm_state` | Duplicated mechanism | Already implemented in `sex_pcipm::pm` (used by `kernel/src/pci_power.rs`). Can delegate to `sex_pcipm::pm` in the cut-over train (~20 formatted lines saved). |
| `64-82` | `is_bridge`, `secondary_bus`, `functions`, `bridge_forwards` | Mechanism (PCI topology & FB window check) | Stays for boot-framebuffer safety until `sexacpi` receives PCI topology directly. |
| `86-105` | `nvidia_chip(gpu, hhdm)` | **Ring-3 Policy** | Hardcoded 20-entry NVIDIA `PMC_BOOT_0` (`TU102`..`GB207`) table + direct HHDM MMIO read of `BAR0 + 0` purely for `[gpu.found] ... chip=` boot log. Replaced by `sex_dgpu_policy::decode_nvidia_pmc_boot0()` in `sexgpu-nv` / `sexacpi`. |
| `108-132` | `Off`, `OFF`, `save`, `restore` | Mechanism | Stays in ring 0 (BAR & config header restore requires ring-0 PCI config write privilege). |
| `149-186` | `init(nvidia_driven)` | Mixed (boot scan + keep/park policy) | Keep-vs-park decision (`integrated`, `safe_start`, `boot_framebuffer`, `nvidia_driven`) now modeled in `sex_dgpu_policy::boot_power_disposition()`. Ring 0 keeps only the minimal D3hot park + `OFF` table population. |
| `189-219` | `prepare`, `power_on` | Mechanism | Stays in ring 0 (header save/restore, 10 ms D-state settle, 1 s link-retrain poll). |
| `223-267` | `group`, `firmware_op` (`FW_DGPU`) | Mechanism (`DGPU_INFO`, `DGPU_PORT_D3`, `DGPU_DONE`, `DGPU_RESTORE`, `DGPU_PREPARE`) | Stays in ring 0; enforces `lease_handover::power_cut` admission before `prepare()`. |

### 1.2 `kernel/src/graphics/gpu_lease.rs` (49 lines)
- `select_primary_gpu()` (lines 9-42) encodes hardcoded vendor arbitration (`0x8086` Intel > `0x1002` AMD > `0x1AF4` VirtIO > fallback) inside ring 0, called by `kernel/src/init.rs:70`.
- Pure ring-3 replacement is now in `sex_dgpu_policy::select_primary_gpu()`, which also prioritizes `holds_boot_framebuffer` and distinguishes integrated vs discrete topology.

### 1.3 `kernel/src/pci_power.rs` (154 lines)
- Already cleanly factored: `pci_power.rs` is pure ECAM/config mechanism delegating ASPM/LTR/D-state rules to `crates/sex-pcipm`. It serves as the reference pattern for the `dgpu.rs` cut-over.

### 1.4 `servers/sexacpi/src/main.rs` & `crates/sex-laptop/src/dgpu_policy.rs`
- `servers/sexacpi` already drives the ACPI AML half (`_PS3`, `_OFF`, `_ON`) via `FW_DGPU` and runs `sex_laptop::dgpu_policy::Policy` for basic 5-use wake/park.
- However, `sex_laptop::dgpu_policy` lacks:
  - NVIDIA `PMC_BOOT_0` chip & RTD3 capability classification,
  - Minimum active dwell anti-thrash hysteresis (`MIN_DWELL_*_MS`) alongside profile-aware idle timeouts (`Performance` / `Balanced` / `BatterySaver`),
  - Explicit **FBHUB flush** gating and full `D3ColdSafetyInput` invariant checking before `ParkD3Cold`,
  - Exclusive owner identity tracking (`Owner::NvidiaDriver` vs `Owner::GuestVm(domain_id)`) with mandatory D3cold boundary and reset-generation increment on handover,
  - Thermal hysteresis (`90 C` throttle / `95 C` critical trip / `80 C` recovery) and consecutive wake-fault / PCIe link-loss fallback routing to Intel iGPU.

---

## 2. New Ring-3 Policy Crate: `crates/sex-dgpu-policy`

- `#![no_std]`, `#![forbid(unsafe_code)]`, zero external dependencies, pure integer math (`u64` ms, `i32` C).
- **NEVER linked by `kernel/`.** Intended consumers: `servers/sexacpi` and `servers/sexgpu-nv`.
- Exports:
  - **Classification:** `GpuVendor`, `GpuTopology`, `GpuRole`, `NvidiaArch`, `NvidiaChip`, `decode_nvidia_pmc_boot0()`, `GpuDescriptor`, `boot_power_disposition()`, `select_primary_gpu()`.
  - **Optimus Demand & Profiles:** `PowerMode` (`Auto`, `ForceOn`, `ForceOff`), `PowerProfile` (`Performance`, `Balanced`, `BatterySaver`), `DemandKind` (`HdmiDisplay`, `VulkanCompute`, `ExplicitLaunch`, `HdmiAudio`, `GuestPassthrough`), `DemandVector`.
  - **D3cold Safety Preconditions:** `D3ColdSafetyInput`, `D3ColdBlocker`, `D3ColdSafetyVerdict`, `check_d3cold_safety()` (enforces boot-framebuffer protection, lease release, **FBHUB flush**, DMA idle, BME disabled, IRQ parked, and `port_alone` root-port gating).
  - **Thermal & Fault Fallback:** `ThermalStatus`, `FallbackReason`, `RenderTarget` (`DiscreteGpu` vs `IntelIgpu(FallbackReason)`).
  - **Lifecycle State Machine:** `Owner`, `PowerState`, `PolicyAction`, `DgpuPolicy` with 18 host unit tests.

---

## 3. Coordinated x17 R1 Cut-Over Train (Next PR)

Execute in one coordinated train tested on Alienware x17 R1 (Intel iGPU + RTX 3070 Laptop GA104):

1. **Wire `crates/sex-dgpu-policy` into workspace & servers:**
   - Add `"crates/sex-dgpu-policy"` to root `Cargo.toml` workspace members.
   - Link `sex-dgpu-policy` in `servers/sexacpi/Cargo.toml` and `servers/sexgpu-nv/Cargo.toml`.
   - Replace `sex_laptop::dgpu_policy::Policy` in `servers/sexacpi/src/main.rs` with `sex_dgpu_policy::DgpuPolicy`, wiring `PolicyAction::FlushFbhub` to `sexgpu-nv` over PDX before calling `FW_DGPU::DGPU_PREPARE`.
   - Feed `sexgpu-nv` GSP temperature telemetry into `DgpuPolicy::report_temperature()` and wire `PolicyAction::RouteToIgpu` to `silk-shell` / `sexdisplay`.
2. **Trim ring-0 policy from `kernel/src/hal/dgpu.rs` (~55 formatted code lines removed):**
   - Remove `nvidia_chip()` (lines 86-105) from `kernel/src/hal/dgpu.rs`; log `chip` from `sexgpu-nv` using `sex_dgpu_policy::decode_nvidia_pmc_boot0()`.
   - Replace `pm_cap`/`set_pm_state`/`pm_state` in `kernel/src/hal/dgpu.rs` with `sex_pcipm::pm` calls (sharing the existing `pci_power.rs` path).
   - Lower `spec/kernel_budget/` with a new `-55` entry in the same PR.
3. **Verify on x17 R1 bare-metal & QEMU gates:**
   - Confirm `[gpu.power]`, `[gpu.power.cycle]`, `[sexacpi.gpu.gate]` logs remain green.
   - Confirm `FW_DGPU::DGPU_PREPARE` still returns `BUSY` while a lease is held, and `sexgpu-nv` completes FBHUB flush before D3cold rail cut.
