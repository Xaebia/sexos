# Row 1 Plan: Consolidating Legacy `sexfiles` Storage onto `crates/sexfs`

> **Status:** **Approved with conditions** (Dec 7, 2026) — commit this plan doc in the Slice 1 PR.  
> **Audited on:** `origin/master` (`71f20a827`), Dec 7, 2026.  
> **Approval conditions:**
> 1. **Slice 1:** Start after `#1307`/`#1309` merge; label `x17-train` (Files is on every boot); commit this plan doc in the Slice 1 PR.
> 2. **Slice 2:** Start after `#1305` merges; keep every proof path reachable by `master_runtime_gate.sh` or any CI gate (`SEXOS_SEXFILES_REAL_BLOCK_PROOF`, `SEXOS_SEXFILES_BOOT_PROOF`, `SEXOS_PERSISTENCE_REBOOT_PROOF`, `sexfiles_quil_persistence_proof`) and list them explicitly as kept in the PR.
> 3. **Pre-Slice-3 hardware & gate check:** Before cutting Slice 3, have the tethered agent verify on the x17 which volumes mount and with which engine (all `[files.*]` mount/volume lines, plus `/data`, home, Spindle history, and any second partition or USB stick). If anything still mounts DiskFS v1–v4, Slice 3 requires a one-time migration to `sexfs` or a read-only importer first. Also coordinate the `scripts/disk_persistence_gate.sh` repoint with the **"Remove the old boot apps"** thread before cutting.
> **Key finding:** Production x17 storage in `servers/sexfiles/src/fs_service.rs` **already runs on `crates/sexfs` (format 2)**. The ~10,600 `rustfmt` lines in `diskfs.rs`, `vfs.rs`, and `proof.rs` are a *separate legacy pre-`sexfs` stack* (`DiskFS` v1–v4) kept alive almost entirely by (a) ~150 lines of shared PDX block-device transport that `fs_service.rs` borrows, and (b) `scripts/disk_persistence_gate.sh` (which tests boot Linen + boot Quil).

---

## 1. File-by-File Audit: Second Copy of `sexfs` vs Files-Specific

| File | `rustfmt` Code Lines (excl. comments & tests) | Classification | What It Actually Does | Action |
|---|---:|---|---|---|
| `servers/sexfiles/src/backends/diskfs.rs` | **4,872** | **Split:** ~150L Files-specific block IPC + **~4,720L legacy DiskFS v1–v4** | ~150L (`diskfs_block_call`, `diskfs_block_read`, `diskfs_block_write`, `diskfs_block_sync`, `diskfs_block_shutdown`) is the live PDX block transport to `apps/sexdrive` used by `fs_service.rs`, `volumes.rs`, `installer.rs`, `updater.rs`, `program_store.rs`, `fs_disks.rs`, `facts.rs`, `history_disk.rs`. The remaining ~4,720L is legacy DiskFS v1/v2/v3/v4 superblock/manifest/checkpoint/LBA-2022..2045 storage. | Extract ~150L into `servers/sexfiles/src/block_io.rs` (Slice 1), then retire the ~4,720L legacy DiskFS v1–v4 engine (Slice 3). |
| `servers/sexfiles/src/vfs.rs` | **2,499** | **Split:** ~180L Files-specific bridge/retirement + **~2,320L legacy VFS** | ~180L (`diskfs_bridge_get_buf_va`, `diskfs_bridge_buf_peek`, `diskfs_bridge_buf_len`, `retire_app_subject`, `RAMFS` static) is used by `fs_service.rs`, `volumes.rs`, `installer.rs`, `program_store.rs`, `history_disk.rs`, `trampoline.rs`. The rest is legacy `/disk/*`, `/ram/*`, `/tmp/*`, `SexObject`, and DiskFS v3/v4 slot allocation/recovery. | Extract bounce-buffer bridge into `block_io.rs` (Slice 1), then retire legacy VFS/DiskFS-v4 dispatch once `disk_persistence_gate.sh` no longer needs it (Slice 3). |
| `servers/sexfiles/src/proof.rs` | **3,247** *(~2,710 raw after `#1305`)* | **Legacy boot/phase proof harnesses** | Self-contained boot-time DiskFS/VFS proof routines. Batch 1f (`#1305`) already removes the 10 zero-reference proof switches (`-970` fmt lines); remaining routines are only reachable from legacy `trampoline.rs` / `vfs.rs` proof opcodes or standalone non-CI scripts. | Slice 2: audit & delete every remaining `proof.rs` function not reached by any active CI gate after `#1305` merges. |
| `servers/sexstore/src/main.rs` | **1,006** | **NOT a copy of `sexfs`** (separate KV server) | `SLOT_SEXSTORE` 4-byte-key / 8-byte-value KV + WAL server (`scripts/store_gate.py`, SilkBar/Spotlight glue). `#1298` (Batch 1b) already trims its dead proof switches. | **Keep out of Row 1.** |
| `servers/sexshop/src/main.rs` | **47** | **NOT a copy of `sexfs`** (tiny name-registry stub) | 47-line `REGISTRY: [([u8; 32], u32); 16]` stub. | **Keep out of Row 1** (<300 lines). |
| `servers/sexfiles/src/backends/ramfs.rs` & `tmpfs.rs` | **447** + **36** | **Files-specific** (in-memory BOOT staging) | Used by `spindle_history.rs` (`&vfs::RAMFS` owned private snapshots) and `document.rs` / `trampoline.rs`. | **Keep** (small, non-duplicative, required by `spindle_history`). |
| `servers/sexfiles/src/document_journal.rs`, `history_journal.rs`, `history_disk.rs` | **476** + **189** + **72** | **Files-specific** (raw-LBA A/B journals) | Crash-atomic raw-LBA A/B journals for Spindle command history (`SPINDLE_HISTORY_BASE_LBA`) and BOOT document persistence; heavily tested by `tests/history_journal.rs` and `tests/spindle_history.rs`. | **Keep** (distinct raw-LBA isolation contract; do not fold into `sexfs`). |

---

## 2. CI Gates & `proof.rs` / `diskfs.rs` Parts That Must Be Kept (or Migrated First)

Checked `.github/workflows/ci.yml` and `scripts/`:

### Active in `.github/workflows/ci.yml` today
1. **Modern `crates/sexfs` gates (unaffected, must stay green):**
   - `cargo test --locked --release -p sexfs --features repair --lib` (`ci.yml:313`)
   - `cargo test --locked --release -p sexfs --test keep_versions` (`ci.yml:313`)
   - `cargo test --locked -p sex-pdx --test versions` (`ci.yml:313`)
   - `bash scripts/sexfs_host_gate.sh` (`ci.yml:315` — model check, scale, power-cut, legacy layout mount, 5 negative-control mutants)
   - `python3 scripts/usb_storage_gate.py` (`ci.yml:803`)
   - `python3 scripts/sexfs_repair_gate.py` (`ci.yml:829`)
   - `python3 scripts/recording_guest_gate.py` (`ci.yml:1699`)
2. **Legacy DiskFS gate STILL run in CI (`ci.yml:851`):**
   - `bash scripts/disk_persistence_gate.sh` — boots **boot Linen + boot Quil + Spindle `disk`** across 2 QEMU boots on one NVMe image, verifying `[quil.persist.save.ok]` and `[quil.persist.load.ok]` via legacy `DiskFS` v4 + `vfs.rs`!
   - **Blocker for Slice 3:** We **cannot** delete the live DiskFS v4 path in `diskfs.rs` / `vfs.rs` until either:
     - the **"Remove the old boot apps"** thread finishes removing boot Linen (`#1132`) and boot Quil (Stage 2) and retires/repoints `disk_persistence_gate.sh` to `sexfs` + real `apps/quil`, **OR**
     - `disk_persistence_gate.sh` is replaced in lockstep by a `sexfs` persistence gate in CI.

### Standalone host/script gates NOT in `ci.yml` (check before deleting)
- `scripts/diskfs_recovery_host_gate.sh` — extracts DiskFS v4 allocator/recovery functions verbatim from `servers/sexfiles/src/vfs.rs` via regex. Must be retired in lockstep with Slice 3.
- `scripts/diskfs_v4_{crash_injection,growth,manifest_validation,metadata_crash,read_signbit_regression}_gate.sh` — standalone DiskFS v4 proof gates; retire or archive in lockstep with Slice 3.
- `scripts/check_architectural_truth.py`, `scripts/ipc_fastpath_ci_gate.sh`, `scripts/service_custody_host_gate.sh` — verify zero regressions in Slice 2 & Slice 3.

---

## 3. On-Disk Format & x17 Mount-Compatibility Risks

**Good news:** Because `servers/sexfiles/src/fs_service.rs` **already** mounts and serves `crates/sexfs` (format 2) on the x17, retiring legacy `DiskFS` v1–v4 does **not** change the `sexfs` on-disk format at all. However, four concrete disk-layout invariants must be protected:

1. **Zero changes to `crates/sexfs` on-disk layout or checksums:**
   - Do **not** alter `crates/sexfs` superblock magic, format 1/format 2 mount compatibility, saved free-space map, shared-block refcounts, version history (`#1133`/`#1167`), or `sexfs::checksum`. Existing x17 volumes (both format 1 and format 2) must mount identically.
2. **Preserve `block_io.rs` byte-offset / LBA / DMA bounce-buffer semantics:**
   - `fs_service.rs`, `volumes.rs`, `installer.rs`, `updater.rs`, `program_store.rs`, `fs_disks.rs`, and `facts.rs` all depend on `DiskFs::diskfs_block_*` and `vfs::diskfs_bridge_*` (`SLOT_BUF_LEND`, `BLOCK_READ_DEVICE_RUNS`, `BLOCK_RAW_READ/WRITE`, `BLOCK_LAYOUT`, `BLOCK_CAPACITY`, `BLOCK_SYNC`, `BLOCK_SHUTDOWN`). Extracting these into `block_io.rs` (Slice 1) must be a **100% mechanical move** with zero behavior change.
3. **Preserve raw-LBA reservations outside `sexfs` partitions:**
   - `SPINDLE_HISTORY_BASE_LBA` (`history_disk.rs` / `history_journal.rs`) and the boot-slot program store (`program_store.rs`, `#1307`/`#1309`) read/write fixed LBAs through `block_io.rs`. Keep their LBA ranges and `sex_pdx` constants intact.
4. **No silent fallback to formatting an existing x17 disk:**
   - Removing `diskfs.rs` must never alter `fs_service.rs` mount/probe logic or cause an existing `sexfs` partition on x17 to be treated as blank.

---

## 4. Open PRs & Active Thread Overlaps

| Thread / PR | Status | Files Touched | Overlap with Row 1 |
|---|---|---|---|
| **#1305** (Batch 1f: sexfiles proof switches) | Open (`x17-train`) | `servers/sexfiles/{build.rs, src/{gate_ping,proof,trampoline}.rs}` | **Direct overlap with Slice 2 (`proof.rs`, `trampoline.rs`).** Wait for `#1305` to merge before Slice 2. |
| **#1307 / #1309** (boot slot program store wins over `/bin`) | Open (`x17-train`) | `servers/sexfiles/src/{fs_service,program_store,updater}.rs` | **Direct overlap with Slice 1** (import path `diskfs::DiskFs` → `block_io`). Wait for `#1307` to merge before Slice 1. |
| **#1298** (Batch 1b: `sexstore` proof switches) | Open (`x17-train`) | `servers/sexstore/src/main.rs` | None (`sexstore` excluded from Row 1). |
| **Boot-apps removal thread** (`#1132` boot Linen + Stage 2 boot Quil) | `#1132` auto-merge ON; Stage 2 Quil next | `servers/linen`, `servers/quil`, `scripts/disk_persistence_gate.sh` | **Direct dependency for Slice 3:** `disk_persistence_gate.sh` tests boot Linen + boot Quil on DiskFS v4. Slice 3 waits until boot Quil retires or `disk_persistence_gate.sh` moves to `sexfs`. |
| **Recent `sexfs` format 2 / versions / direct-read thread** (`#1148`, `#1133`, `#1167`, `#1140`, `#1121`) | All **already merged** on `master` | `crates/sexfs/*`, `servers/sexfiles/src/{fs_service,versions,page_cache}.rs` | **No open PRs** in flight on `crates/sexfs` right now; Row 1 does not modify `crates/sexfs` on-disk format. |

---

## 5. Slice Order & Honest Net `rustfmt` Lines

| Slice | Scope | Prerequisite | Honest Net `rustfmt` Lines | Risk / Target |
|---:|---|---|---:|---|
| **1** | **Extract `servers/sexfiles/src/block_io.rs`** — move the ~150L `diskfs_block_*` PDX transport + ~80L `diskfs_bridge_*` bounce-buffer bridge out of `diskfs.rs` and `vfs.rs`, and re-point `fs_service.rs`, `volumes.rs`, `installer.rs`, `updater.rs`, `program_store.rs`, `fs_disks.rs`, `facts.rs`, `history_disk.rs`. Zero behavior change; breaks every production dependency on `diskfs.rs`/`vfs.rs`. | `#1307` merged | **~0** *(enabler refactor)* | Low · CI + **x17** |
| **2** | **Retire dead `servers/sexfiles/src/proof.rs` harnesses** — delete all `proof.rs` functions not reachable from `disk_persistence_gate.sh` or any active CI gate (and remove their dead `trampoline.rs` dispatch arms). | `#1305` merged | **~-1,800 to -2,200** | Low–Med · CI + `disk_persistence_gate.sh` + **x17** |
| **3** | **Retire legacy DiskFS v1–v4 (`diskfs.rs`) + legacy `vfs.rs` DiskFS paths** — delete `servers/sexfiles/src/backends/diskfs.rs` (~4,720L) and DiskFS v3/v4 slot/manifest/recovery code in `vfs.rs` (~1,800–2,100L), plus retire `scripts/diskfs_recovery_host_gate.sh` and `scripts/diskfs_v4_*_gate.sh` in lockstep. Keep `ramfs.rs`, `history_disk.rs`, `history_journal.rs`, `document_journal.rs`, and `block_io.rs`. | Slice 1 + boot Quil retired / `disk_persistence_gate.sh` repointed to `sexfs` | **~-6,500 to -6,800** | High · CI + full storage/reboot/power-cut suite + **x17** |
| **Total** | **Row 1 (Slices 1–3)** | | **~-8,300 to -9,000 net `rustfmt` lines** | |

---

## 6. Test & Verification Plan (Required Before Merge of Any Slice)

1. **Host `sexfs` & power-cut suite (every slice):**
   - `cargo test --locked --offline --release -p sexfs --features repair --lib`
   - `cargo test --locked --offline --release -p sexfs --test keep_versions`
   - `cargo test --locked --offline -p sex-pdx --test versions`
   - `bash scripts/sexfs_host_gate.sh` (model verification, scale, power-cut replace/version atomicity, legacy layout mount, 5 negative-control mutants)
   - Standalone `sexfiles` host tests: `tests/history_journal.rs`, `tests/spindle_history.rs`, `tests/spindle_probe.rs`, `servers/sexfiles/src/file_locks.rs`
2. **CI QEMU reboot-persistence & repair gates:**
   - `scripts/sexfs_repair_gate.py`
   - `scripts/usb_storage_gate.py`
   - `scripts/recording_guest_gate.py`
   - `scripts/disk_persistence_gate.sh` (Slices 1–2; replaced/repointed in Slice 3)
   - `python3 scripts/check_architectural_truth.py` + `python3 scripts/self_wait_pin.py check`
3. **x17 hardware check (`scripts/x17/checks/pr-<N>.toml`, `x17-train`):**
   - Boot existing x17 `sexfs` volume without reformatting; verify existing user files & `/bin` programs mount and read cleanly.
   - Create/edit/save a file in Quil or Spindle, reboot the x17, and verify exact file contents + version history + Spindle command history survive reboot.
   - Verify `score` / OTA boot-slot program store (`/bin/override` + slot read) still works cleanly.
