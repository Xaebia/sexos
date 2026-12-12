# Lean SexOS: Architectural Consolidation Plan

> **Status:** Read-only audit re-run on `origin/master` (`71f20a827`, Dec 6, 2026) in a fresh detached worktree — awaiting approval before consolidation PRs start (except the standalone `crates/sex-pdx/src/ring.rs` UB fix PR).  
> **Measurement tool:** `rustfmt 1.9.0-nightly (0e29c21d93 2026-07-21)` across all 312 crates (279 unique workspace crates + 33 non-workspace crates; 0 `rustfmt` failures), with comments and `#[cfg(test)]`/`#[test]` blocks excluded.  
> **Note on root `Cargo.toml`:** `crates/burlesque-core` is listed twice in `[workspace].members` (lines 104 and 258; 280 entries = 279 unique crates).

---

## 1. Framing & Non-Negotiable Rules

This plan treats "half the code" as an **architectural consolidation challenge**, not line-count golf. Compressing statements onto single lines, stripping comments, or removing error handling is forbidden (and invisible to the `rustfmt` metric). Every reduction must come from **eliminating duplicate subsystems, unifying shared primitives into one zero-cost home, and deleting verified dead weight** while preserving every behavioral, security, ABI, and `no_std` invariant.

This report complements [Kernel half-size plan.md](../Kernel%20half-size%20plan.md) by auditing **whole-OS duplication and dead weight across all 279 workspace crates and 33 non-workspace crates**.

---

## 2. Honest `rustfmt` Baseline (`origin/master` `71f20a827`)

### Workspace Summary (279 unique crates)

| Metric | Lines | Notes |
| --- | ---: | --- |
| **`rustfmt`'d code lines (metric baseline)** | **1,461,533** | Comments & tests excluded; **half-code north star ≈ 730,767** |
| Raw code lines (as written) | 1,055,494 | ~38% compressed by single-line formatting |
| Excluded inline tests (`rustfmt`) | 177,710 | Free under this metric — always keep or add tests |
| Excluded comments (`rustfmt`) | 133,378 | Free under this metric — never delete comments |
| Non-workspace crates (33 crates) | 21,140 | Sitting outside `[workspace].members` (see §5.1) |

### Breakdown by Layer (Workspace)

| Layer | `rustfmt` Code Lines | Share | Largest Crates |
| --- | ---: | ---: | --- |
| `crates/` | 840,284 | 57.5% | `sex-3d` (127,077), `sex-wifi-rtw` (67,300), `sex-web` (39,041), `sex-pdx` (36,496), `sex-js` (28,554), `sex-html` (28,507), `burlesque-core` (24,646), `sex-gl` (23,276), `weft` (19,522), `sex-torrent` (19,270), `sex-hda-realtek` (15,069), `spindle-shell` (13,929), `sex-http` (12,683) |
| `apps/` | 390,660 | 26.7% | `polyamour` (82,857), `splicy` (24,729), `kaleidoscope` (23,810), `moan` (21,123), `spindle` (19,760), `settings` (17,312), `files` (15,405), `web` (14,026), `vegavis` (11,832) |
| `servers/` | 198,514 | 13.6% | `silk-shell` (57,412 across 109 files), `sexdisplay` (40,174), `sexfiles` (29,171), `sexnet` (21,047), `sexbell` (11,001), `sexusb` (9,056), `quil` (7,204) |
| `kernel/` | 28,655 | 2.0% | 96 files (see [Kernel half-size plan.md](../Kernel%20half-size%20plan.md)) |
| `tools/` | 1,920 | 0.1% | `tools/tether-bridge` |
| `kernel-arm64/` | 1,395 | 0.1% | AArch64 kernel crate |
| `purple-scanout/` | 105 | <0.1% | `src/main.rs` |

---

## 3. Rows Dropped (Already Fixed on `origin/master` `71f20a827`)

The previous draft ran on a stale local `master` (`9f8ff2117`, Nov 8). The following items are **already resolved on `71f20a827`** and have been dropped from the active table:
- **Shell monolith split:** `servers/silk-shell/src/main.rs` is now 4,641 `rustfmt` lines (3,221 raw), split into `servers/silk-shell/src/shell/` (109 files total). *(Note: legacy `YarnSession` still lives in `servers/silk-shell/src/shell/proofs_desktop.rs` [2,503 fmt] + `state.rs` [255 fmt], and orphan `servers/silk-shell/main.rs` still exists outside `src/`.)*
- **Kernel dead `desktop/`, `surface/`, `input/`, `xipc/` directories:** Already deleted on `71f20a827`.
- **Kernel `hal/pci.rs` bloat:** Already reduced from 5,002 `rustfmt` lines down to **418 `rustfmt` lines** on `71f20a827`.

---

## 4. Ranked Consolidation Table (All Rows Verified on `71f20a827`)

Every row below is verified against `origin/master` (`71f20a827`) and maps to **one PR** (or bounded sub-PRs for the top subsystem retirements). Savings are conservative net `rustfmt` code line reductions after adding/extending the shared home.

| Rank | Duplicate Family / Consolidation | Status | Copies Verified on `71f20a827` | Est. `rustfmt` Lines Saved | One Shared Home | Invariants Checklist (Must Survive the Cut) | Risk / Gates |
| ---: | --- | --- | --- | ---: | --- | --- | --- |
| **1** | **Five Storage/FS Engines → One CoW FS** (`DiskFS` v1–v4, `vfs.rs`, `proof.rs`, `ramfs`/`tmpfs`, raw A/B journals, `sexstore`, `sexshop`) | verified on `71f20a827` | `servers/sexfiles/src/{backends/diskfs.rs (4,872), vfs.rs (2,499), proof.rs (3,247), backends/ramfs.rs (447), backends/tmpfs.rs (36), document_journal.rs (476), history_journal.rs (189), history_disk.rs (72)}`, `servers/sexstore/src/main.rs (1,006)`, `servers/sexshop/src/* (261)` — **12,891 fmt** | **~10,500** | `crates/sexfs` (4,383 fmt; add `sexfs::journal` if raw-LBA isolation is required by boot proofs) | Atomic CoW commits & per-node checksums; `move_if_id` stable object IDs; BOOT per-program `confine()` preventing `..` escape; torn-write crash recovery on reboot; `disk_persistence_gate.sh` parity; **never** change `sexfs::checksum` algorithm. | High · CI + `disk_persistence_gate` + **x17** |
| **2** | **Two Web Engines → One Modular Browser Stack** (`kaleidoscope` hand-rolled JS/regex/fmath/HTML/browser vs `sex-{html,js,web}` + `apps/web`) | verified on `71f20a827` | `apps/kaleidoscope/src/{script.rs (6,549), regex.rs (572), fmath.rs (185), html_text.rs (1,078), web_page.rs (984)}` — **9,368 fmt** vs `crates/sex-{html (28,507), js (28,554), web (39,041)}` + `apps/web (14,026)` | **~8,200** | `crates/sex-html` (with plain-text/reader projection), `crates/sex-js`, `crates/sex-web` | Scripts stay confined in `sex-js` step-budgeted sandbox; cooperative turn-bounded execution; `SOURCE_BYTES = 512 KiB` & `MAX_LINKS = 128` caps; HTML entity parity (`&nbsp;` `\u{A0}` in DOM vs `' '` in reader/captions, Win-1252 remapping, invisible-char stripping in reader); keep `kaleidoscope` diagnostic probes intact. | High · CI + browser gates + **x17** |
| **3** | **Legacy Raw TCP/IP/DNS/HTTP Stack in `servers/sexnet/src/main.rs` → `sex-net` + `sex-http`** | verified on `71f20a827` | `servers/sexnet/src/main.rs` (**9,190 fmt**; 5,867 raw) + `apps/kaleidoscope/src/http_wire.rs` (3 fmt `#[path]` hack) vs `crates/sex-net` + `crates/sex-http` (12,683 fmt) + `crates/sex-net-config` | **~6,500** | `crates/sex-net` (`Engine`, `dns_wire`, `Frame`, `MAX_FRAME`), `crates/sex-http` (normal Cargo dep), `crates/sex-net-config` | Full RFC 1035 DNS validation (pointer-loop & CNAME hop bounds, min TTL) copying ≤512B from DMA buffer before parsing; `sex-http::codec` strict lab-root security profile unchanged; preserve required serial proof markers or retire gated legacy proofs in lockstep. | High · CI + network gates + **x17** |
| **4** | **Two Quil Editors (`servers/quil` vs `apps/quil` + `quil-core` + `quil-ui`)** | verified on `71f20a827` | `servers/quil` (**7,204 fmt**, 7 files) vs `apps/quil` (414 fmt) + `crates/quil-core` (4,722 fmt) + `crates/quil-ui` (3,844 fmt) + `crates/sex-textedit` (2,773 fmt) | **~5,500** | `crates/quil-core` + `crates/quil-ui` + `apps/quil` (shared text-edit core with `crates/sex-textedit`) | Preserve UTF-8 boundary-safe editing, undo/redo, selection byte-mapping, command palette navigation, and `quil_view` / diskfs save-reopen proof gates before retiring `servers/quil`. | High · CI + `quil_view` + **x17** |
| **5** | **Image Decode/Encode Overlap (`gaze-codecs` + `sex-image` + `sex-graphics/{png,png_encode,qoi}`)** *(excluding `sex-codecs`, which is active 4K video-decode/fuzzer work)* | verified on `71f20a827` | `crates/gaze-codecs` (1,345 fmt), `crates/sex-image` (864 fmt), `crates/sex-graphics/src/{png.rs (645), png_encode.rs (245), qoi.rs (240)}` | **~1,200** | `crates/sex-image` (single image decode/encode home: PNG/JPEG/QOI/WebP; `crates/sex-codecs` remains separate for 4K video decode) | Fallible pre-allocation `Limits`; unpremultiplied `0xAARRGGBB` output; preserve zero-alloc + volatile scrub profile for `kaleidoscope/asset_decode` (as an opt-in feature/module) and `sex-image::fit_within`. | Med · CI + media/browser gates |
| **6** | **Confirmed Dead Non-Workspace Stubs** *(requires Andreas's OK per batch before deletion)* | verified on `71f20a827` | 6× `apps/cosmic-*` (174 fmt), `servers/sexdrive` (43 fmt, 2 panic handlers, duplicates `apps/sexdrive`), orphan `servers/silk-shell/main.rs` outside `src/`, and unreferenced legacy stubs (`crates/{silknet,toys,gemini-client,egui-hello,sex-orbclient,sex-memmap2-0.2}`, `apps/sexsh`, `servers/{sexnode,sexc,sex-ld,sexgemini,tuxedo,sexstore-gui}`) — **~2,200 fmt** | **~2,200** *(non-ws)* | Delete confirmed dead stubs only after explicit per-batch OK from Andreas; never touch crates referenced by `fuzz/`, `scripts/`, image build, or driver bring-up memos | Verify zero `fuzz/`, `scripts/`, CI, image-build, or bring-up memo references per crate; keep `crates/silk-client` (465 fmt) until `silk_client_memory_gate.sh` migrates; keep `tools/*` and `sex-rt`. | Low · Andreas OK + CI + root allowlist |
| **7** | **17 Hand-Rolled JSON Parsers Across 10 Crates** | verified on `71f20a827` | `crates/sex-web/src/{mv3_extensions.rs, bookmarks.rs, pwa_manifest.rs, yt_compat.rs, selftest.rs}` (5 copies!), `apps/brootlite/src/{swarm.rs, addon_sandbox.rs, provider.rs}` (3), `apps/jot/src/{debug_adapter.rs, lsp_bridge.rs}` (2), `crates/sex-js/src/es_stdlib.rs`, `crates/moan-core/src/interchange.rs`, `crates/moan-gen/src/protocol.rs`, `crates/burlesque-core/src/ops.rs`, `crates/sex-gl/src/gltf_loader_web.rs`, `apps/polyamour/src/gltf_io.rs`, `crates/cabaret-proto/src/json.rs` | **~2,800** | One tiny `no_std` JSON parser crate (e.g. `crates/sex-json` or `crates/sex-config::json`, reusing `cabaret-proto/src/json.rs` as base) | `no_std` + bounded recursion depth (no stack overflow on untrusted web/extension/glTF input); exact RFC 8259 string unescaping (`\uXXXX` surrogate pairs); streaming or slice-borrowing API so `no_std` apps don't explode heap. | Med · CI + unit tests per consumer |
| **8** | **17 Hand-Rolled SHA-256 Implementations Across 14 Crates** | verified on `71f20a827` | `crates/sex-web/src/{webrtc_realtime.rs, collar_web_permissions.rs, oauth_auth_flow.rs, downloads.rs}` (4 copies!), `crates/sex-js/src/webcrypto_subtle.rs`, `crates/sex-http/src/tls13_trust_hsts.rs`, `crates/sex-pkg/src/registry_mirror.rs`, `apps/kaleidoscope/src/x9_tab_teleport.rs`, `apps/peek/src/main.rs`, `servers/patchwork/src/ota_delta_server.rs`, `crates/sex-hotswap/src/sxsx_capsule.rs`, `apps/splicy/src/smart_ingest.rs`, `apps/store/src/delta_patch.rs`, `servers/sexbell/src/hotswap_state.rs`, `apps/pdf/src/pdf_redact.rs`, `crates/climax-core/src/kernels.rs`, `crates/tether-proto/src/auth.rs` | **~2,000** | `crates/sex-crypt` (already in workspace!) or workspace `sha2` crate (`no_std`) | Exact FIPS 180-4 test vectors (empty, `"abc"`, 55/56/64-byte boundary blocks, >4 GiB bit-length counter); streaming `update()` + one-shot `digest()`; zero-alloc `no_std`; HMAC-SHA256 helper where needed (`oauth`, `tether-proto`, `webcrypto`). | Low · CI + NIST SHA-256 vectors + **x17** |
| **9** | **Legacy In-Shell Yarn/Spindle Terminal (`silk-shell/src/shell/proofs_desktop.rs`) & Duplicate `apps/term`** | verified on `71f20a827` | `servers/silk-shell/src/shell/{proofs_desktop.rs (2,503), state.rs (255)}` (`YarnSession`), `apps/term` (4,834 fmt, uses cross-crate `#[path]`) vs `apps/spindle` (19,760 fmt) + `crates/spindle-shell` (13,929 fmt) | **~1,800** | `apps/spindle` + `crates/spindle-shell` | Preserve `apps/spindle` vi mode, scrollback, history, and any runtime gate markers currently emitted by `proofs_desktop.rs` before retiring `YarnSession`. | Med · CI + runtime gate + **x17** |
| **10** | **16 Hand-Rolled Base64 Codecs + 14 CRC32 IEEE + 5 CRC32C Castagnoli + 89 FNV-1a 64-bit Copies** | verified on `71f20a827` | Base64 in 16 files / 14 crates (`sex-vt` ×3, `sex-js`, `sex-torrent`, `cabaret-proto`, `sex-web`, `leeloo-keychain`, `sex-fetch`, `polyamour`, `sex-ssh`, `sex-dav`, `loom-remote`, `sex-cobrowse`, `sex-ice`, `sex-mail`); CRC32 IEEE in 14 files / 13 crates; CRC32C in 5 crates; FNV-1a 64-bit in **89 files / 48 crates** | **~1,600** | `crates/sex-crypt` (Base64 standard + URL-safe, CRC32 IEEE, CRC32C) + `crates/sex-pdx::fnv` (or zero-dep leaf crate for FNV-1a 64-bit streaming/slice) | Standard vs URL-safe Base64 padding modes; strict invalid-char rejection; CRC32 IEEE (`0xedb88320`) kept distinct from CRC32C (`0x82f63b78`); **never merge** `sexfs::checksum` or `sexdisplay` u32-word FNV-1a-32; zero-alloc `no_std`. | Low · CI + RFC 4648 / CRC / FNV test vectors |
| **11** | **Multi-Owner Round-Robin Reply-Fence Outbox (9 Services)** | verified on `71f20a827` | `servers/sexnet/src/{trust_policy (109), certificate_time (163), entropy (370), dns_jobs (362), jobs (704), source_denial (150)}` + `servers/sexfiles/src/{spindle_probe (181), spindle_history (354), document (498)}` — **2,891 fmt** | **~1,200** | `crates/sex-pdx::reply_fence` (`ReplayOutbox<Owner, Req, const N: usize>`) | Fixed finite slots, zero-alloc `no_std`; reserve slot *before* side effects; never evict occupied fence; only exact-incarnation `retire(owner)` frees slot; volatile-scrub hook on `clear`/redact (`entropy.rs`); `supersede_pending` for fresh `ABORT`; `reply_deferred()` advances cursor without dropping. | Med · CI + host proofs + **x17** |
| **12** | **Open-Web HTTP/1.0 + TLS Client & URL/IPv4 Parsers (4–5 Copies)** | verified on `71f20a827` | `apps/spindle/src/fetch_command.rs (990)`, `apps/kaleidoscope/src/web_page.rs (984)`, `crates/sex-app/src/lib.rs::net`, `crates/sex-fetch/src/lib.rs (637)`, `crates/sex-html/src/url.rs (96)` | **~1,100** | `crates/sex-http` (`sex_http::url`, `sex_http::wire`, step-driven `sex_http::client`) + thin blocking wrapper in `crates/sex-app::net` / `crates/sex-fetch` | Step-driven non-blocking core for `spindle`/`kaleidoscope`, blocking wrapper stashing `Window::Event` for `sex-app`; HTTP/1.0 `Connection: close`, `FINISH_REQUEST` only when `tls == true`, final `RECEIVE` after peer close, 60–90s deadline, `POST`/`Range`; reject non-`http(s)`, port `0`/`>65535`, host `>253`, `"+1"` IPv4 octets; optional `keep_fragment`. | Med · CI + `http_*` host tests + **x17** |
| **13** | **Atomic Display Text-Batch `Outbox` (+ Cross-Crate `#[path]` Hacks) & Display Multipart Staging** | verified on `71f20a827` | `servers/silk-shell/src/linen_text_delivery.rs (544)` (`#[path]`-included by `spindle`, `kaleidoscope`, `term`), `servers/quil/src/display_delivery.rs (224)`, `apps/spindle/src/display_delivery.rs (165)`, `servers/sexdisplay/src/{text_transaction.rs (351), bitmap_transaction.rs (419)}` — **1,703 fmt** | **~850** | `crates/sex-pdx::text_batch` (shared `Outbox`, deleting cross-crate `#[path]` hacks) + `servers/sexdisplay/src/transaction_core.rs` | One immutable `active` + one replaceable `latest` batch; volatile erase of text/selection/staging on cancel/receive/reset/retire; `REPLY_RETRY = 4096`; `rebind()` for `quil`; partial transfers never mutate published state; completion reply custody decoupled from payload storage. | Med · CI + `browser_bitmap_delivery` / `quil_view` + **x17** |
| **14** | **2D Integer Rasterizer, Alpha Blenders, `Rect`/Damage, Color/Theme Palettes & Chrome Metrics** | verified on `71f20a827` | `crates/sex-graphics (1,466)`, `crates/sex-canvas (6,487)`, `crates/sex-color (3,869)`, `crates/sex-theme (2,669)`, `crates/silkbar-model (1,135)`, `servers/sexdisplay`, `servers/silk-shell` (Catppuccin Mocha `89B4FA` duplicated in 6 crates) | **~800** | `crates/sex-graphics` (zero-alloc `PixelBuf`, `blend_straight_over_opaque`, `blend_premul_over`, `IRect`, `DamageRect`); `crates/sex-theme` + `crates/silkbar-model` (single canonical Catppuccin Mocha palette + `ChromeMetrics`) | Preserve premultiplied (`sex-canvas`) vs straight-over-opaque (`sexdisplay`/`sex-web`/`view`) alpha semantics and rounding; `DamageRect` parameterized `min_y`; `rim_px=4`, `top_bar=28`, 3 lights identical between `silk-shell` hit-test and `sexdisplay` pixel render. | Med · CI + display gates + **x17** |
| **15** | **92 `#[panic_handler]`s Across 84 Crates, Freestanding `mem*` Builtins, `DummyAllocator`, Stack `fmt::Write` Buffers & Sync PDX RPC Loops** | verified on `71f20a827` | 92 `#[panic_handler]`s in 84 crates; 65 files in 22 crates repeating `ERR_SERVICE_NOT_READY` backpressure loops; 6× `mem*` builtins; 4× `DummyAllocator`; 7× stack `fmt::Write` buffers | **~750** | `crates/sex-pdx` (`panic_finish!`/`panic_halt!`/`panic_yield!`, `StackBuf<N>`, `sync_rpc::Admission`/`try_call`/`pdx_call_sync`, `DummyAllocator`) + `sex-rt` (workspace member for volatile `mem*` + `heap`) | `mem*` builtins MUST use volatile loops (no LLVM recursion); restartable apps/servers MUST call `task_finish(1)` on panic while boot-critical servers yield/spin; `serial_record_buffer::Record` stays fail-closed on overflow; `kaleidoscope` checks `close_requested` during enqueue & wait. | Low–Med · CI + `silk_client_memory_gate` + **x17** |
| **16** | **EDID Parsers (3 Copies Across KMS & AMD GPU)** | verified on `71f20a827` | `crates/sex-kms/src/edid_parser.rs (544)`, `crates/sex-kms/src/atomic_modeset.rs (612)`, `crates/sex-gpu-amd/src/edid.rs (217)` | **~500** | `crates/sex-kms::edid_parser` (reused by `atomic_modeset` and `sex-gpu-amd`) | Verify 8-byte header `00 FF FF FF FF FF FF 00`, 128-byte block checksum `% 256 == 0`, CEA-861 extension blocks, preferred detailed timing descriptor, zero-alloc `no_std`. | Low · CI + KMS/GPU unit tests + **x17** |
| **17** | **`sex-tls` Controlled vs Open-Web Duplication** | verified on `71f20a827` | `crates/sex-tls/src/open.rs (608)` duplicating `P256Sha256`, `SERVER_AUTH`, 130B `CertificateVerify` builder, `Verifier`, `Provider`, `Pipe`/`Wire` from `verifier.rs (188)` + `lib.rs (701)` | **~480** | `crates/sex-tls` (parameterize `Verifier<Policy>` + shared `Pipe`/`Wire` & crypto provider) | Controlled profile MUST stay pinned to `sex_trust_config::ROOT_DER` + `EXPECTED_NAME` + P-256-only + no ambient roots + monotonic `Stage` + mandatory `finished()` gate + volatile `erase()` on fail/drop; open-web keeps `webpki-roots`, dynamic hostname, RSA + P-256/P-384 cross-hash. | High (security) · CI + `sex-tls` tests + **x17** |
| **18** | **Fixed Circular FIFOs (10+), Overwrite Rings (5), Readiness Handshake (2), Viewport `Notice`/`Delivery` (2)** *(UB fix in `ring.rs` split into its own PR #0!)* | verified on `71f20a827` | `crates/sex-pdx/src/{display_ready.rs (119), shell_ready.rs (108), spindle_view.rs (206), document_view.rs (281)}`, `servers/silk-shell/src/app_input.rs`, `servers/sexinput`, `servers/sexusb`, `servers/sexbell/src/sound.rs`, `apps/spindle` | **~450** | `crates/sex-pdx` (`fifo::FixedFifo<T,N>`, `ring_log::OverwriteRing<T,N>`, `readiness::StartupInbox`, `viewport_notice`) | `const fn new()` for BSS statics; `pop_erase()` volatile-zeros slots; `KeyboardOutbox` **never expires on Full**; `StartupInbox` checks capacity *before* `pdx_try_listen_raw(0)`; **keep separate**: `SilkBarUpdateQueue` (`#[repr(C)]` ABI), `BellQueue` (priority eviction), `kernel::ipc_ring`, `kernel::scheduler_queue`. | Med · CI + `usb_wheel` / `app_input` + **x17** |
| **19** | **Single-RPC Query Clients (`clock_probe`/`trust_probe`), `#[path]` `network_probe` & Duplicate `paging_probe`** | verified on `71f20a827` | `apps/kaleidoscope/src/{clock_probe (177), trust_probe (167), network_probe (421), paging_probe (131)}`, `apps/spindle/src/network_probe (113)`, `servers/sexbell/src/paging_probe (155)` | **~380** | `crates/sex-pdx` (`query_client`, `paging_probe`) & `crates/sex-net` (`network_probe`) | No replay after `accepted == true`; timeout/cancel after admission → `View::Uncertain`; `clock_probe` keeps permanent `rollback` latch; `spindle::network_probe` withholds `View::Verified` until `RELEASE`. | Low · CI + `certificate_time_client` / `paging_recovery_runtime_gate` |
| **20** | **Tagged `(tag\|seq\|val)` Wire Codecs, `SubjectIdentity`, Region Mappers, Monotonic Deadlines & PS/2 Keymaps** | verified on `71f20a827` | 12 protocol modules in `sex-pdx`; 5× `Identity { pd, task }`; 6× `fs`/`web` region mappers; 10+ monotonic tick deadline + rollback guards; 4+ PS/2 Set-1 tables vs `crates/sex-keymap (1,616)` + `sex_pdx::app_key` | **~650** | `crates/sex-pdx` (`wire`, `SubjectIdentity`, `fs_region_client`, `web_region_client`, `deadline::MonotonicDeadline`, `app_key`) + `crates/sex-keymap` | Strict `1 <= seq <= MAX_SEQ`; exact tag & `caller_pd` validation; raw monotonic `get_ticks()` only, fail-closed on `now < last` (`ClockRollback`); `to_ascii()` returns `None` when `control == true`; `nav()` accepts both PS/2 Set-1 and normalized codes. | Low · CI + host wire/input tests |
| **21** | **Remaining Kernel Internal Duplicates (`loader/elf.rs`, `drivers/pci.rs`, `arch/x86_64/serial.rs`)** | verified on `71f20a827` | `kernel/src/loader/elf.rs (124)`, `kernel/src/drivers/pci.rs (52)`, `kernel/src/arch/x86_64/serial.rs (45)` | **~220** | `kernel/src/{elf.rs, hal/pci.rs, serial.rs}` | Preserve PIE `R_X86_64_RELATIVE`, PKU tagging, Global SAS isolation; `pci_bar_bounds` & `pci_command` capability metadata preserved on display devices; keep `kernel/src/serial.rs` interrupt-safe `Spinlock` + COM1 scratch probe. | Med · CI + **kernel ledger & budget files** + **x17** |
| **22** | **Dead `pub` Items (1,900 Completely Unused + 18,713 Internal-Only) & Unused Cargo Features (9)** | verified on `71f20a827` | Across 279 workspace crates (see §5.2 & §5.3); top unused `pub` counts in `sex-wifi-rtw` (234), `sex-gpu-amd-accel` (99), `sex-pdx` (89), `sex-web` (84), `sex-sof` (78), `weft` (51), `sex-js` (48), `cabaret-plugins` (48), `sexdisplay` (47) | **~8,000+** | Per-crate deletion / `pub(crate)` tightening (batched by subsystem) | Confirm zero FFI/linker-script/host-test callers; keep `#[no_mangle]` entry points & wire ABI constants; add kernel ledger & budget files if `kernel/src` changes. | Low · CI + **kernel ledger/budget** if `kernel/` touched |

### Honest Assessment of "Half the Code" on `71f20a827`

On `origin/master` (`71f20a827`), SexOS is **1,461,533 `rustfmt` lines** across 279 crates (up from 173,631 across 51 crates on Nov 8), because the repo now includes full application & driver suites (`sex-3d` 127k, `polyamour` 83k, `sex-wifi-rtw` 67k, `sex-web`/`sex-js`/`sex-html` 96k, `splicy` 25k, `burlesque-core` 25k, `moan` 21k, `weft` 20k, `sex-torrent` 19k, etc.).
- **Rows 1–22 (confirmed duplication & dead weight):** **~51,000–59,000 `rustfmt` lines** saved cleanly without removing any real feature or active bring-up work.
- **Not-wired-yet workspace crates (§5.1A, 94,315 fmt):** **NOT dead code** — these are active driver bring-up, fuzzer, and host-gated crates (`sex-wifi-rtw`, `sex-codecs`, `sex-gpu-amd-accel`, `sex-satin`, `sex-hotswap`, etc.) and **must not be deleted**.
- **Kernel half-size plan ([Kernel half-size plan.md](../Kernel%20half-size%20plan.md)):** ~12,000–14,000 `rustfmt` lines out of `kernel/`'s 28,655 baseline.

---

## 5. Dead Code vs. "Not Wired Yet" Inventory (Verified on `71f20a827`)

### 5.1 Zero-Cargo-Dependent Crates — Split Into "Not Wired Yet" vs. Confirmed Dead Stubs

> **Rule:** Anything referenced from `fuzz/`, `scripts/`, the image build, or a driver bring-up memo (Wi-Fi rtw/mt76, Radeon, NVK, codecs, hotswap, etc.) is **"not wired yet"** and **must not be deleted**. Only confirmed dead stubs (such as the 6× `apps/cosmic-*` apps and `servers/sexdrive`) count as dead, and deletions require **Andreas's explicit OK per batch**.

**A. Not Wired Yet — Active Bring-Up / Fuzzer / Host-Gated Crates (DO NOT DELETE, 94,315 `rustfmt` lines):**

| `rustfmt` Lines | Crate | Active Reference (`fuzz/`, `scripts/`, Bring-Up Memo) |
| ---: | --- | --- |
| 67,300 | `crates/sex-wifi-rtw` | Realtek Wi-Fi A14 driver (R8 merged in #1188); `fuzz/drivers/Cargo.toml`, `drv_wifi_rtw.rs` |
| 9,891 | `crates/sex-codecs` | 4K video-decode work; `fuzz/Cargo.toml`, `scripts/sex_codecs_host_gate.sh` |
| 3,865 | `crates/sex-arch-aarch64` | AArch64 bring-up; `fuzz/Cargo.toml`, `docs/handoff/ledger/2026-12-04-megawave-hotswap-aarch64-patchwork.md` |
| 3,525 | `crates/sex-gpu-amd-accel` | Radeon GFX11 bring-up; `scripts/gen_gfx11_clear_state.py`, `scripts/amd_accel_host_gate.sh` |
| 2,314 | `crates/shuttle` | `scripts/ci_paths.conf`, `scripts/shuttle_host_gate.sh`, `scripts/shuttle_gate.py` |
| 2,189 | `crates/sex-multipass` | `docs/handoff/ledger/2026-11-29-leeloo-wink.md` |
| 2,022 | `crates/sex-hotswap` | Live kernel hotswap Stage 6; `docs/handoff/ledger/2026-12-04-megawave-hotswap-aarch64-patchwork.md` |
| 997 | `servers/patchwork` | OTA delta server; `fuzz/Cargo.toml`, `fuzz_patchwork_ota_rollback.rs` |
| 855 | `crates/sex-wg` | WireGuard; `fuzz/Cargo.toml`, `fuzz/README.md` |
| 708 | `crates/sex-satin` | Satin GPU service; `scripts/satin_host_gate.sh`, `docs/SATIN_VULKAN_COMPUTE_PLAN_2026_11_29.md` |
| 635 | `crates/sex-lanes` | Per-core I/O lanes; `scripts/lanes_host_gate.sh`, `docs/handoff/PER_CORE_IO_LANES_2026_11_19.md` |
| 14 | `crates/sex-crt` | C/C++ sysroot runtime; `scripts/build_sysroot.sh`, `docs/handoff/ledger/2026-12-04-cpp-programs.md` |

**B. Confirmed Dead Non-Workspace Stubs (Requires Andreas's OK Per Batch Before Deletion, ~2,200 `rustfmt` lines):**
- `apps/cosmic-{applets,bg,edit,greeter,settings,term}` (6 × 29 = 174 fmt) — 6 identical 25-line stub binaries.
- `servers/sexdrive` (43 fmt) — dead stub duplicating `apps/sexdrive`, with two `#[panic_handler]`s.
- `servers/silk-shell/main.rs` (271 raw lines) — orphan prototype file outside `src/`.
- Legacy non-workspace stubs (pending per-batch check for zero script/image refs): `crates/{silknet (383), toys (327), gemini-client (21), egui-hello (14), sex-orbclient (6), sex-memmap2-0.2 (0)}`, `apps/sexsh (497)`, `servers/{sexnode (151), sexc (119), sex-ld (78), sexgemini (51), tuxedo (23), sexstore-gui (19)}`.
- **Active non-workspace crates (KEEP):** `tools/sexbuild` (11,514), `servers/collar` (4,430), `tools/sex-debug` (671), `crates/silk-client` (465, `silk_client_memory_gate.sh`), `tools/wink-mac` (360), `sex-rt` (219), `tools/sexfs-fsck` (143), `tools/sex-forge` (140), `tools/sexos-release` (139), `tools/sexpkg` (117).

### 5.2 Cargo Features Nobody Turns On (9 Features Verified on `71f20a827`)

| Crate | Workspace? | Unused Feature | Definition |
| --- | --- | --- | --- |
| `apps/web` | Yes | `jit-profile` | `["baseline-jit", "sex-js/jit-profile"]` |
| `crates/gaze-codecs` | Yes | `jxl` | `["std", "dep:jxl-oxide"]` |
| `crates/gaze-codecs` | Yes | `svg` | `["std", "dep:resvg"]` |
| `crates/sex-js` | Yes | `jit-profile` | `["baseline-jit"]` |
| `crates/sex-pdx` | Yes | `serde` | `["dep:serde"]` |
| `crates/sex-web` | Yes | `profile` | `["sex-js/jit-profile"]` |
| `crates/weft` | Yes | `fallback-fonts` | `["color-emoji"]` |
| `kernel-arm64` | Yes | `arm64-require-poe` | `[]` |
| `servers/collar` | No | `ring3` | `["dep:sex-pdx", "dep:linked_list_allocator"]` |

### 5.3 `pub` Items With Zero External Callers (Verified on `71f20a827`)

Static O(N) identifier scan of **45,697** distinctive `pub` items across all 279 workspace crates found **20,613** with zero external callers (**1,900 completely unused** even inside their own crate + **18,713 `pub`-but-internal-only**):
- Top crates by completely unused `pub` items: `crates/sex-wifi-rtw` (234), `crates/sex-gpu-amd-accel` (99), `crates/sex-pdx` (89), `crates/sex-web` (84), `crates/sex-sof` (78), `crates/weft` (51), `crates/sex-js` (48), `crates/cabaret-plugins` (48), `servers/sexdisplay` (47), `apps/moan` (41), `apps/splicy` (38), `crates/sex-torrent` (37), `crates/sex-gl` (36), `crates/sex-bt` (36), `apps/polyamour` (35).

### 5.4 Cross-Crate `#[path = "../.."]` Hacks (8 Files Verified on `71f20a827`)

1. `apps/spindle/src/main.rs` → `servers/silk-shell/src/linen_text_delivery.rs` (Row 13)
2. `apps/kaleidoscope/src/main.rs` → `servers/silk-shell/src/linen_text_delivery.rs` & `sex-rt/src/heap.rs` (Rows 13, 15)
3. `apps/term/src/main.rs` → cross-crate `#[path]` (Rows 9, 13)
4. `apps/spindle/src/network_probe.rs` → `apps/kaleidoscope/src/network_probe.rs` (Row 19)
5. `apps/kaleidoscope/src/http_wire.rs` → `crates/sex-http/src/codec.rs` (Row 3)
6. `apps/polyamour/src/lib.rs` → cross-crate `#[path]`
7. `crates/voyeur/src/tests.rs` → cross-crate `#[path]`
8. `kernel/src/scheduler_wake.rs` → cross-crate `#[path]`

---

## 6. Approved Execution Order (One Row Per PR)

1. **PR #0 (Opened — [#1282](https://github.com/Xaebia/sexos/pull/1282)):** Fix aliasing UB, `dequeue_ptr` race, and add `try_push_back` in `crates/sex-pdx/src/ring.rs` + ledger.
2. **PR #1:** Unify the 17 hand-rolled SHA-256 copies → locked `sha2` crate (byte-identical output verified with test vectors).
3. **PR #2:** Unify the 16 Base64 copies → one shared home (byte-identical output verified with test vectors).
4. **PR #3:** Unify the 14 CRC32 IEEE + 5 CRC32C copies → one shared home (byte-identical output verified with test vectors).
5. **PR #4:** Unify the 89 FNV-1a 64-bit copies → `sex-pdx::fnv` (byte-identical output verified with test vectors).
6. **PR #5+ (Bigger architectural rows, one at a time, each with an `x17` check):**
   - `servers/sexnet/src/main.rs` legacy raw TCP/IP/DNS/HTTP → `crates/sex-net` + `crates/sex-http` (Row 3)
   - `apps/kaleidoscope` second web engine → `crates/sex-{html,js,web}` (Row 2)
   - Two Quil editors (`servers/quil` vs `apps/quil` + `quil-core`/`quil-ui`) (Row 4)
   - Five storage/FS engines → `crates/sexfs` (Row 1)
   - Dead-stub deletions (Row 6) only in explicit batches with Andreas's OK per batch.

**PR Rules (Every PR):**
- Lock invariants with unit/vector tests before deleting copies.
- Delete duplicate copies and point callers at the single shared home.
- Lower total `rustfmt`'d code lines (comments & tests excluded).
- Never delete error handling, safety comments, or squeeze formatting to save lines.
- Add a ledger file (`docs/handoff/ledger/YYYY-MM-DD-<slug>.md`) plus updated budget files whenever `kernel/` size changes.
- Pass full CI (`.github/workflows/ci.yml`), plus an **x17** check if touching code that runs on x17.
