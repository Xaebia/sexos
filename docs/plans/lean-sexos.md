# Lean SexOS: Architectural Consolidation Plan

> **Status:** Read-only audit complete — awaiting approval before any PR starts.  
> **Measured on:** `master` (`9f8ff2117`), Dec 7, 2026  
> **Measurement tool:** `rustfmt 1.9.0-nightly (0e29c21d93 2026-07-21)` across all 86 crates (0 formatting failures), comments and `#[cfg(test)]`/`#[test]` blocks excluded.

---

## 1. Framing & Non-Negotiable Rules

This plan treats "half the code" as an **architectural consolidation challenge**, not line-count golf. Compressing statements onto single lines, stripping comments, or removing error handling is explicitly forbidden (and invisible to the `rustfmt` metric). Every reduction must come from **eliminating duplicate subsystems, unifying shared primitives into one zero-cost home, and deleting verified dead weight** while preserving every behavioral, security, ABI, and `no_std` invariant.

This report complements [Kernel half-size plan.md](../Kernel%20half-size%20plan.md) (which covers moving policy/discovery out of `kernel/`) by auditing **whole-OS duplication and dead weight across all 51 workspace crates and 35 non-workspace crates**.

---

## 2. Honest `rustfmt` Baseline

### Workspace Summary (51 crates in root `Cargo.toml`)

| Metric | Lines | Notes |
| --- | ---: | --- |
| **`rustfmt`'d code lines (metric baseline)** | **173,631** | Comments & tests excluded; **half-code target ≈ 86,800** |
| Raw code lines (as written) | 112,429 | ~54% artificially compressed by single-line squeezing |
| Excluded comments (`rustfmt`) | 16,084 | Free under this metric — never delete comments |
| Excluded inline tests (`rustfmt`) | 10,558 | Free under this metric — always keep or add tests |
| Non-workspace crates (35 crates) | 5,572 | Sitting outside `[workspace].members` (see §5.1) |

### Breakdown by Layer (Workspace)

| Layer | `rustfmt` Code Lines | Share | Largest Crates |
| --- | ---: | ---: | --- |
| `servers/` (14 crates) | 89,746 | 51.7% | `silk-shell` (32,365), `sexfiles` (14,281), `sexnet` (12,004), `sexdisplay` (8,357), `quil` (7,190), `sexusb` (5,719), `linen` (3,122) |
| `apps/` (14 crates) | 34,387 | 19.8% | `kaleidoscope` (19,982), `spindle` (8,542), `sexdrive` (3,694), `web` (710), `voice` (309) |
| `crates/` (21 crates) | 25,874 | 14.9% | `sex-pdx` (7,907), `sex-html` (5,419), `sex-net` (1,605), `sexfs` (1,537), `sex-tls` (1,441), `sex-graphics` (1,083), `silkbar-model` (1,021), `sex-app` (941) |
| `kernel/` (1 crate) | 23,519 | 13.5% | `hal/pci.rs` (5,002), `init.rs` (1,591), `app_resources.rs` (1,330), `boot_memory.rs` (1,293), `scheduler.rs` (1,175) |
| `purple-scanout/` (1 crate) | 105 | 0.1% | `src/main.rs` (105) |

> **Structural observation:** The top 10 crates account for **139,300+ `rustfmt` lines (~80% of the entire OS)**. Three single files — `servers/silk-shell/src/main.rs` (29,907), `servers/sexnet/src/main.rs` (8,809), and `apps/kaleidoscope/src/script.rs` (6,549) — account for **26% of the entire workspace**.

---

## 3. Ranked Consolidation Table (By Estimated `rustfmt` Lines Saved)

Each row maps to **one PR** (or a clearly bounded sequence of sub-PRs for the top 3 multi-thousand-line subsystem retirements). Totals below are conservative net savings after adding/extending the shared home.

| Rank | Duplicate Family / Consolidation | Copies Today | Est. `rustfmt` Lines Saved | One Shared Home | Key Invariants That Must Survive (see §4 for full checklist) | Risk / Gates |
| ---: | --- | --- | ---: | --- | --- | --- |
| **1** | **Five Storage/FS Engines → One CoW FS** (`DiskFS` v1–v4, `vfs.rs`, `proof.rs`, `ramfs`/`tmpfs`, raw A/B journals, `sexstore`, `sexshop`) | `servers/sexfiles/src/{backends/diskfs.rs, vfs.rs, proof.rs, backends/ramfs.rs, backends/tmpfs.rs, document_journal.rs, history_journal.rs, history_disk.rs}` (11,761), `servers/sexstore/src/main.rs` (1,006), `servers/sexshop/src/*` (261) | **~10,500** | `crates/sexfs` (+ optional `sexfs::journal` if raw-LBA isolation is required by boot proofs) | Crash-atomic CoW commits & per-node checksums; `move_if_id` stable object IDs; BOOT per-program `confine()` preventing `..` escape; torn-write recovery on reboot; `disk_persistence_gate.sh` parity; **do not** alter `sexfs::checksum` algorithm. | High · CI + `disk_persistence_gate` + **x17** |
| **2** | **Two Web Engines → One Modular Browser Stack** (`kaleidoscope` hand-rolled JS/regex/fmath/HTML/browser vs `sex-{html,js,web}` + `apps/web`) | `apps/kaleidoscope/src/{script.rs (6,549), regex.rs (572), fmath.rs (185), html_text.rs (1,078), web_page.rs (774)}` vs `crates/sex-{html,js,web}` + `apps/web` | **~8,200** | `crates/sex-html` (with plain-text/reader projection), `crates/sex-js` (QuickJS-on-wasmi), `crates/sex-web` | Scripts stay confined in `sex-js` step-budgeted sandbox; cooperative turn-bounded execution; `SOURCE_BYTES = 512 KiB` & `MAX_LINKS = 128` caps; HTML entity parity (`&nbsp;` `\u{A0}` in DOM vs `' '` in reader/captions, Win-1252 remapping, invisible-char stripping in reader); preserve `kaleidoscope` diagnostic probes (`http_probe`, `tls_exchange`, etc.). | High · CI + browser proof suite + **x17** |
| **3** | **Legacy Raw TCP/IP/DNS/HTTP Stack in `sexnet` → `sex-net` + `sex-http`** | `servers/sexnet/src/main.rs` (8,809 fmt; ~5,400 raw of hand-rolled Ethernet/ARP/IPv4/UDP/TCP/DNS/HTTP + hardcoded `10.0.2.15`/`10.0.2.3`) vs `crates/sex-net` (1,605) + `crates/sex-http` (746) + `crates/sex-net-config` + `servers/sexnet/src/ethernet.rs` (`Frame`/`MAX_FRAME`) | **~6,500** | `crates/sex-net` (`Engine`, `dns_wire`, `Frame`, `MAX_FRAME`), `crates/sex-http` (normal Cargo dep; delete `kaleidoscope/src/http_wire.rs` `#[path]` hack), `crates/sex-net-config` | Full RFC 1035 DNS validation (pointer-loop & CNAME hop bounds, min TTL) copying ≤512B from DMA buffer before parsing; `sex-http::codec` strict lab-root security profile unchanged; preserve required serial proof markers or retire gated legacy proofs in lockstep. | High · CI + network gates + **x17** |
| **4** | **Orphan Non-Workspace Crates & Dead Stubs** (35 crates outside `[workspace].members`) | `crates/{tatami,silkbar,silknet,toys,gemini-client,egui-hello,sex-orbclient,sex-pkg}`, `apps/{sexsh,sex-hub,qupid,sex-calc,sex-edit,sex-files,silkbar,cosmic-*}`, `servers/{sexdrive,sexnode,sexc,sex-ld,sexgemini,tuxedo,sexstore-gui}`, `sexc`, `sex-packages/*`, `tools/*` (5,572 total; ~3,500 confirmed dead stubs/duplicates) | **~3,500** *(non-ws)* | Delete dead stubs (e.g. `servers/sexdrive` 52L w/ 2 panic handlers, 6× `apps/cosmic-*`, `crates/silkbar` duplicate of `servers/silkbar`+`silkbar-model`); promote genuinely used crates (`sex-rt`, `tools/sex-debug`) into workspace or archive clearly | Verify zero CI/script/initrd references before deleting each crate; keep `sex-rt` (used by `kaleidoscope` via `#[path]`) and `crates/silk-client` only until `silk_client_memory_gate.sh` & remaining callers migrate to `sex-app`. | Low · CI + root allowlist check |
| **5** | **In-Shell Legacy Spindle/Yarn Terminal in `silk-shell` → `apps/spindle`** | `servers/silk-shell/src/main.rs` L13999–15170 (`SPINDLE_VI_*`, `SpiderwebMode`, `YarnSession`, `SpindleSessionState`, duplicate `sb_ring`) vs `apps/spindle/src/main.rs` | **~1,500** | `apps/spindle` (+ `crates/sex-pdx::spindle_view` for any shared shell protocol types) | `apps/spindle` remains the sole terminal owner (256B cmd buf, vi mode, scrollback ring, history); verify no live shell shortcut or runtime gate expects the legacy in-shell Yarn emulator before removal. | Med · CI + runtime gate + **x17** |
| **6** | **Multi-Owner Round-Robin Reply-Fence Outbox (9 Services)** | `servers/sexnet/src/{trust_policy,certificate_time,entropy,dns_jobs,jobs,source_denial}.rs` (6 copies) + `servers/sexfiles/src/{spindle_probe,spindle_history,document}.rs` (3 copies) — 2,888 fmt total | **~1,200** | `crates/sex-pdx::reply_fence` (`ReplayOutbox<Owner, Req, const N: usize>`) | Fixed finite slots, zero-alloc `no_std`; reserve slot *before* side effects; never evict an occupied fence; only exact-incarnation `retire(owner)` frees a slot; optional volatile-scrub hook on `clear`/redact (`entropy.rs` secrets); `supersede_pending` for fresh `ABORT` (`spindle_probe`/`spindle_history`); `reply_deferred()` advances round-robin cursor without dropping. | Med · CI + host proof regressions + **x17** |
| **7** | **Open-Web HTTP/1.0 + TLS Client & URL/IPv4 Parsers (3–4 Copies)** | `apps/spindle/src/fetch_command.rs` (575), `apps/kaleidoscope/src/web_page.rs` (774), `crates/sex-app/src/lib.rs::net` (~310), `crates/sex-html/src/url.rs` (96) | **~1,000** | `crates/sex-http` (`sex_http::url`, `sex_http::wire`, step-driven `sex_http::client`) + thin blocking wrapper in `crates/sex-app::net` | Step-driven non-blocking core for `spindle`/`kaleidoscope`, blocking wrapper stashing `Window::Event` for `sex-app`; HTTP/1.0 `Connection: close`, `FINISH_REQUEST` only when `tls == true`, extra final `RECEIVE` after peer close, 60–90s deadline, `POST`/`Range` support; reject non-`http(s)`, port `0`/`>65535`, host `>253`, reject `"+1"` in IPv4 octets; optional `keep_fragment` for `sex-html`. | Med · CI + `http_*` host tests + **x17** |
| **8** | **2D Integer Rasterizer, Alpha Blenders (6), `Rect`/Damage (7) & PNG/QOI Decoders (2)** | `crates/sex-graphics/src/{lib.rs,png.rs,qoi.rs}` (1,083), `crates/sex-canvas` (539), `crates/sex-image` (262), `crates/sex-web`, `servers/sexdisplay/src/{main.rs,damage.rs,fill_damage.rs,bitmap_transaction.rs}`, `servers/silk-shell/src/{lib.rs,main.rs}`, `apps/view`, `apps/kaleidoscope/src/x9_bridge.rs` | **~950** | `crates/sex-graphics` (zero-alloc `PixelBuf`, `blend_straight_over_opaque`, `blend_premul_over`, `lerp_rgb`, `corner_cover`, `IRect`, `DamageRect`); `crates/sex-image` (PNG/JPEG/QOI); `crates/sex-canvas` (`tiny-skia` vector ops only) | Preserve premultiplied (`sex-canvas`) vs straight-over-opaque (`sexdisplay`/`sex-web`/`view`) alpha semantics and exact rounding (`+127/255` vs truncating where pixel-proofs assert exact hashes); `DamageRect` parameterized `min_y` (51px top bar); `sex-graphics` stays zero-alloc integer-only; if `kaleidoscope/asset_decode` needs zero-alloc + volatile scrub PNG/QOI, keep it as a feature-gated profile inside `sex-image`. | Med · CI + display/bitmap gates + **x17** |
| **9** | **Atomic Display Text-Batch `Outbox` (+ 2 `#[path]` Hacks) & Display Multipart Staging** | `servers/silk-shell/src/linen_text_delivery.rs` (544, `#[path]`-included by `spindle` & `kaleidoscope`), `servers/quil/src/display_delivery.rs` (224), `servers/sexdisplay/src/{text_transaction.rs (351), bitmap_transaction.rs (419)}`, `apps/kaleidoscope/src/{network_probe,dns_probe}.rs` (`0xFB` `Status`) | **~750** | `crates/sex-pdx::text_batch` (shared `Outbox`, removing both `#[path]` hacks) + `servers/sexdisplay/src/transaction_core.rs` (shared chunk-coverage bitset & completion custody) | One immutable `active` + one replaceable `latest` batch (no chunk interleaving); volatile erase of text/selection/staging on cancel/receive/reset/retire; `REPLY_RETRY = 4096`; `rebind()` support for `quil`; partial transfers never mutate published state; completion reply custody decoupled from payload storage. | Med · CI + `browser_bitmap_delivery` / `quil_view` + **x17** |
| **10** | **UI Widgets: 8-Rect `0xEF` List Renderers (5), Command Palette (2), Catppuccin Palette (5) & Chrome Metrics (3)** | `servers/silk-shell/src/{desktop_content.rs, launcher.rs, main.rs (5× 0xEF list renderers + palette + chrome)}`, `servers/quil/src/{main.rs,view.rs}`, `servers/sexdisplay/src/main.rs`, `crates/silkbar-model`, `crates/tatami` | **~700** | `crates/silkbar-model` (canonical Catppuccin Mocha palette + `ChromeMetrics` rim/top-bar/light/tab geometry), `crates/sex-app` (`MenuList` model), `servers/silk-shell` (one shared `0xEF` 8-rect list renderer) | Exact 8-rect `0xEF` slot budget (slot 0 header, slot 1 bg, slot 2 highlight, slots 3..7 accent bars); 512B text cap; `rim_px = 4`, `top_bar_height_px = 28`, 3 lights (`10px`, `5px` gap) stay identical between `silk-shell` hit-test and `sexdisplay` pixel render. | Low–Med · CI + `desktop_content` / `launcher_workspace` + **x17** |
| **11** | **Sync PDX Call-and-Reply + Defer-Stash Loops (6) & `ERR_SERVICE_NOT_READY` Backpressure (81 Sites)** | `crates/sex-app/src/lib.rs`, `apps/fortune/src/main.rs`, `apps/kaleidoscope/src/service_call.rs`, `servers/quil/src/main.rs`, `servers/linen/src/main.rs`, `servers/sexfiles/src/{backends/diskfs.rs, pdx.rs, defer_queue.rs}` | **~600** | `crates/sex-pdx::sync_rpc` (`Admission::{Accepted,Full,Rejected}`, `try_call`, `call_bounded`, `pdx_call_sync` with caller-supplied non-reply closure) | Zero-alloc `no_std`; `caller_pd` + `type_id == 1` + `seq` authentication where required; `kaleidoscope` checks `app_lifecycle::close_requested` during enqueue & wait; `sexfiles::Deferred` keeps kernel `ExitNotice` priority lane & idempotent `ABORT` coalescing; `apps/fortune` switches to `sex_app::Window`. | Med · CI + host proofs + **x17** |
| **12** | **Text Wrapping, Line Metrics, Caret/Word Editing (5+4), Bitmap Fonts (3) & Geist Caching (2)** | `servers/sexdisplay/src/{main.rs,glyphs.rs}`, `servers/quil/src/{view.rs,main.rs}`, `apps/kaleidoscope/src/document_reader.rs`, `apps/spindle/src/{main.rs,viewport.rs}`, `apps/jot/src/main.rs`, `crates/sex-web/src/lib.rs`, `crates/sex-graphics/src/font.rs` | **~600** | `crates/sex-font` (shared `bitmap` 5×7/8×8 ROM tables, generic cached quarter-pixel Geist shaper over `&mut GlyphCache`, shared grid-wrap/line-metrics); `crates/sex-app` (`LineEditor`) | Delete `sexdisplay`'s redundant 10-digit `FONT` table (subset of `FONT_ASCII_5X7`); keep `sexdisplay` static zero-alloc cache while `sex-web` keeps heap-boxed cache; exact `wrap_cols` & `encoded_row_cost` 6144B `CAPACITY` parity across `sexdisplay`, `quil`, and `kaleidoscope`. | Low–Med · CI + `quil_view` / `browser_view` + **x17** |
| **13** | **Fixed Circular FIFOs (10+), Overwrite Rings (5), Readiness Handshake (2), Viewport `Notice`/`Delivery` (2) & UB Ring Fix** | `crates/sex-pdx/src/{display_ready.rs, shell_ready.rs, spindle_view.rs, document_view.rs, ring.rs}`, `servers/silk-shell/src/{app_input.rs, browser_input.rs}`, `servers/sexinput/src/main.rs`, `servers/sexusb/src/main.rs`, `servers/sexbell/src/sound.rs`, `apps/spindle/src/main.rs` | **~550** | `crates/sex-pdx` (`fifo::FixedFifo<T,N>`, `ring_log::OverwriteRing<T,N>`, `readiness::StartupInbox`, `viewport_notice`) | `const fn new()` for BSS statics (64 KiB PD stack limit); `pop_erase()` volatile-zeros slots (`app_input`/`Intake`); `KeyboardOutbox` **never expires on Full** (avoid stuck modifiers); `StartupInbox` checks capacity *before* `pdx_try_listen_raw(0)`; **keep separate**: `SilkBarUpdateQueue` (`#[repr(C)]` ABI), `BellQueue` (priority eviction), `kernel::ipc_ring` (volatile zeroing) & `kernel::scheduler_queue` (bounded-retry IRQ safety); **fix or delete UB in `sex-pdx/src/ring.rs`** (missing `UnsafeCell`, infinite spin, premature sequence advance). | Med · CI + `usb_wheel` / `app_input` + **x17** |
| **14** | **Kernel Internal Duplicates (`loader/elf`, `drivers/pci`, `arch/x86_64/serial`, Dead `desktop`/`surface`/`input`/`xipc`) + PCI Spin Helpers** | `kernel/src/{loader/elf.rs (128), drivers/pci.rs (110), arch/x86_64/serial.rs (45), input/* (44), surface/* (30), desktop/* (73), xipc/* (53)}`, 18+ spin loops in `kernel/src/hal/pci.rs` | **~500** | `kernel/src/{elf.rs, hal/pci.rs, serial.rs, ipc/}` + userspace servers (`silk-shell`, `sexinput`, `sexdisplay`) | Preserve PIE `R_X86_64_RELATIVE`, PKU tagging, Global SAS isolation; `pci_bar_bounds` & `pci_command` capability metadata preserved on display devices; verify no `kernel/tests/phase*.rs` imports dead kernel desktop/surface/input/xipc modules before deletion; keep `kernel/src/serial.rs` interrupt-safe `Spinlock` + COM1 scratch probe. | Med · CI + **kernel ledger & budget files** + **x17** |
| **15** | **`sex-tls` Controlled vs Open-Web Duplication** | `crates/sex-tls/src/open.rs` (512) duplicating `P256Sha256`, `SERVER_AUTH`, 130B `CertificateVerify` builder, `Verifier`, `Provider`, `Pipe`/`Wire` from `verifier.rs` (188) + `lib.rs` (701) | **~450** | `crates/sex-tls` (parameterize `Verifier<Policy>` + shared `Pipe`/`Wire` & crypto provider) | Controlled profile MUST remain pinned to `sex_trust_config::ROOT_DER` + `EXPECTED_NAME` + P-256-only + no ambient roots + monotonic `Stage` + mandatory `finished()` gate + volatile `erase()` on fail/drop; open-web keeps `webpki-roots`, dynamic hostname, RSA + P-256/P-384 cross-hash. | High (security) · CI + `sex-tls` tests + **x17** |
| **16** | **Freestanding Builtins (`mem*` ×6), `DummyAllocator` (×4), `#[panic_handler]` (58 Files), Stack `fmt::Write` Buffers (×7) & Heap Consolidations** | `sex-rt`, `crates/silk-client`, `crates/sex-app/src/heap.rs`, `apps/{spindle,sexdrive,kaleidoscope,fortune,...}`, `servers/{quil,linen,sexbell,...}`, 58 `#[panic_handler]`s | **~450** | `crates/sex-pdx` (`StackBuf<N>`, `panic_finish!`/`panic_halt!`/`panic_yield!` macros, `DummyAllocator`) + `sex-rt` (workspace member for `mem*` volatile builtins + `heap`, removing `kaleidoscope`'s `#[path]` hack) | `mem*` builtins MUST use volatile loops so LLVM cannot recurse; restartable apps/servers MUST call `task_finish(1)` on panic while boot-critical servers (`silk-shell`, `sexdisplay`, `sext`) yield/spin; `serial_record_buffer::Record` stays fail-closed on overflow. | Low–Med · CI + `silk_client_memory_gate` + **x17** |
| **17** | **Single-RPC Query Clients (`clock_probe`/`trust_probe`), `#[path]` `network_probe` & Duplicate `paging_probe`** | `apps/kaleidoscope/src/{clock_probe.rs (177), trust_probe.rs (167), network_probe.rs (421), paging_probe.rs (131)}`, `apps/spindle/src/network_probe.rs (113)`, `servers/sexbell/src/paging_probe.rs (141)` | **~380** | `crates/sex-pdx` (`query_client` + `paging_probe` helper) & `crates/sex-net` (`network_probe`, removing `spindle` → `kaleidoscope` `#[path]` hack) | No replay after `accepted == true`; timeout/cancel after admission -> `View::Uncertain`; `clock_probe` keeps permanent `rollback` latch; `spindle::network_probe` keeps withholding `View::Verified` until `RELEASE` completes. | Low · CI + `certificate_time_client` / `paging_recovery_runtime_gate` |
| **18** | **Tagged `(tag\|seq\|val)` Reply Codecs (12 Modules), `SubjectIdentity` (5), Region Mappers (6) & USB/HID Wire Packing (2)** | 10 protocol modules + `text_batch`/`bitmap_batch` `Applied` in `crates/sex-pdx/src/`; 5× `Identity { pd, task }`; 6× `fs`/`web` region mappers; `servers/sexusb` + `servers/sexinput` HID bit-packing | **~350** | `crates/sex-pdx` (`wire::TaggedReply`, `wire::DisplayApplied`, `SubjectIdentity`, `fs_region_client()`, `web_region_client()`, `hid_wire`) | Strict `1 <= seq <= MAX_SEQ` (24-bit); exact tag & `caller_pd` validation (`caller == 1` for Display `Applied`, `caller_pd == 5 && caller_task == 5` for `sexusb`); reject `buttons > 7`, reserved bits, negative abs coords; positive wheel = up. | Low · CI + host wire tests |
| **19** | **Monotonic Tick Deadline + Clock-Rollback Guards (10+ Modules)** | `apps/sexdrive/src/completion_wait.rs`, `servers/sexnet/src/{nic,ethernet,entropy,dns_jobs,jobs}.rs`, `apps/kaleidoscope/src/{clock_probe,trust_probe,entropy_probe,network_probe,web_page}.rs`, `apps/spindle/src/fetch_command.rs`, `crates/sex-app/src/lib.rs` | **~250** | `crates/sex-pdx::deadline` (`MonotonicDeadline`, `PollBudget`, `yield_ticks`) | Raw monotonic `get_ticks()` only (never civil clock); security-critical callers MUST fail closed on `now < last` (`Rollback`) and `checked_add` overflow; `dns_jobs` permanently revokes records on rollback. | Low · CI + host tests |
| **20** | **PS/2 Set-1 Scancode-to-ASCII & Navigation Tables (7 Copies)** | `crates/sex-app/src/lib.rs`, `apps/kaleidoscope/src/{web_page.rs, import_view.rs, main.rs}`, `apps/spindle/src/main.rs`, `apps/sexsh/src/main.rs`, `servers/quil/src/main.rs` | **~200** | `crates/sex-pdx::app_key` (`Key::to_ascii()`, `Nav`, `Key::nav()`, re-exported by `sex-app`) | `to_ascii()` returns `None` when `control == true`; `nav()` accepts both PS/2 Set-1 (`0x4B/4D/48/50/47/4F/53`) and normalized nav codes (`0x69/6A/67/6C/66/6B`); preserve `\t` in `spindle` and full symbol row `-=[]\` in `sex-app`/`kaleidoscope`. | Low · CI + `app_input` / `quil_view` |
| **21** | **FNV-1a 64-bit Hash (15+ Files / 8 Crates) & Hex Encoding (6 Files)** | 5 copies in `sex-pdx`, 5 in `kaleidoscope`, `sex-net`, `sexnet/ethernet`, `sexfiles/{diskfs,document_journal}`, `sexdisplay`, `quil`, `spindle`; hex loops in `kernel/arch/aarch64/serial`, `sexnet`, `quil`, `spindle`, `kaleidoscope` | **~200** | `crates/sex-pdx::{fnv, hex}` (or tiny zero-dep `no_std` leaf crate so `sex-net` & `arm64` kernel don't pull `x86_64`) | Streaming `Fnv1a64::update` + slice `fnv1a64` + `u32`-LE pixel helper + zeroed-range helper (`spindle_history` skips `16..24`); **DO NOT merge** `sexfs::checksum` (custom rotating hash for on-disk B-trees) or `sexdisplay`'s u32-word FNV-1a-32. | Low · CI + host tests |
| **22** | **Dead `pub` Items (143 Unused + 745 Internal-Only) & Unused Cargo Features (3)** | Across 24 workspace crates (see §5.2 & §5.3): `kernel` (73 unused), `sex-pdx` (27), `silk-shell` (12), `sexfiles` (6), `silkbar-model` (6), `sex-object-model` (5), `sex-graphics` (4), etc. | **~1,200** | Per-crate deletion / `pub(crate)` tightening | Confirm zero dynamic/FFI/linker-script/host-test callers; keep `#[no_mangle]` entry points & wire ABI constants; update kernel ledger & budget files if `kernel/src` shrinks. | Low · CI + **kernel ledger/budget** if `kernel/` touched |

### Path to Half the Code (~173.6k → ~86.8k)

| Source of Reduction | Est. `rustfmt` Lines Saved |
| --- | ---: |
| **Rows 1–22 above (workspace consolidation + dead code)** | **~36,500** *(plus ~3,500 non-workspace orphan crates)* |
| **Companion plan:** [Kernel half-size plan.md](../Kernel%20half-size%20plan.md) (Stages 1–5: data-driven `init`/`boot_memory`, devices & program lifecycle out of kernel) | **~12,000–16,000** *(on `master`'s 23,519 fmt kernel baseline)* |
| **Phase-proof harness separation (follow-on wave):** `servers/silk-shell/src/main.rs` contains **118 `*proof*` functions** alongside 15 in `linen` and 7 in `quil` (plus `sexfiles/src/proof.rs` already counted in Row 1). Moving non-production boot/phase proof harnesses out of live server binaries into feature-gated test binaries or `tests/` once CI gates support it | **~15,000–25,000** *(separate audit recommended after Rows 1–5)* |
| **Combined architectural reduction** | **~63,500–77,500** *(~37%–45% of workspace, bringing SexOS to ~96k–110k before feature-gating remaining proof harnesses)* |

---

## 4. Invariants & Safety Checklist

Every consolidation PR must map its changes against these concrete guarantees before deleting any duplicate copy:

1. **Zero-Alloc & 64 KiB Stack Discipline:** Boot-critical servers (`silk-shell`, `sexdisplay`, `sexinput`, `sexusb`, `sexnet`, `sexfiles`, `quil`, `linen`, `spindle`, `sexdrive`) run on tight PD stacks. Shared primitives (`FixedFifo`, `OverwriteRing`, `ReplayOutbox`, `PixelBuf`, `StackBuf`, `MonotonicDeadline`, `sex_http::wire`) must be `no_std`, zero-alloc, and `const fn new()`-constructible for BSS statics.
2. **Volatile Erasure of Secrets & Staging Buffers:** `kernel::ipc_ring`, `sex-tls` (`Verifier`/`Session`), `sexnet::entropy`, `silk-shell::app_input` (`Queue`/`Intake`), `linen_text_delivery::Outbox`, `quil::display_delivery::Outbox`, `sexdisplay::{text_transaction,bitmap_transaction}`, and `kaleidoscope::asset_decode` MUST retain `core::ptr::write_volatile` scrubbing on pop/cancel/reset/retire/drop.
3. **Fail-Closed Clock & Sequence Fences:** Monotonic tick deadlines (`MonotonicDeadline`) must reject `now < last` (`ClockRollback`) and arithmetic overflow; reply fences (`ReplayOutbox`) must reject `seq == 0`, `seq > MAX_SEQ`, and `req.seq <= old.seq` (`STALE`) without evicting occupied owner slots.
4. **Never Expire Modifier Key-Ups:** `sexinput::KeyboardOutbox` and `sexusb` keyboard delivery must retain on `ERR_SERVICE_NOT_READY` (unlike pointer outboxes which expire after `STALL_LIMIT = 4096`) so Control/Shift cannot stick.
5. **Preserve Distinct Hash & Checksum Algorithms:** Do **not** replace `crates/sexfs/src/lib.rs::checksum` (custom 8-byte rotating hash) or `servers/sexdisplay/src/main.rs`'s u32-word FNV-1a-32 with bytewise FNV-1a-64.
6. **Preserve `#[repr(C)]` IPC ABIs:** Keep `SilkBarUpdateQueue`, `sex_pdx::Rect`, `SexWindowCreateParams`, and `PdxMessage` wire layouts byte-identical unless both sides migrate together with contract tests.
7. **Target-Gate `x86_64` in `sex-pdx`:** `crates/sex-pdx/Cargo.toml` currently has an unconditional `x86_64 = "0.15.4"` dependency. Target-gating it (`[target.'cfg(target_arch = "x86_64")'.dependencies]`) unlocks `sex-pdx` primitives for `arm64` kernel builds and pure-Rust crates like `sex-net`.
8. **Immediate Safety Fix Flagged During Audit:** `crates/sex-pdx/src/ring.rs` (`AtomicRing`) has three bugs: (a) casts `MaybeUninit<T>` through `&self` without `UnsafeCell` (Rust aliasing UB), (b) spins infinitely in `push_back` when full, and (c) advances `sequence` in `dequeue_ptr` before returning `*const T` (use-after-overwrite race). Fix or delete it in Row 13.

---

## 5. Dead Code, Orphan Crates, Unused Features & `#[path]` Hacks

### 5.1 Crates Nothing Depends On

**35 non-workspace crates (5,572 `rustfmt` lines total):**
- **Confirmed dead stubs / duplicates (prime deletion candidates):**
  - `servers/sexdrive` (43 fmt) — dead stub duplicating `apps/sexdrive` (3,694 fmt) and containing **two** `#[panic_handler]` functions.
  - `apps/cosmic-{applets,bg,edit,greeter,settings,term}` (6 × 29 = 174 fmt) — 6 identical 25-line stub binaries.
  - `crates/silkbar` (408 fmt) & `apps/silkbar` (24 fmt) — legacy duplicates of workspace `servers/silkbar` (987) + `crates/silkbar-model` (1,021).
  - `crates/silknet` (383 fmt) — legacy window/memory IPC stub duplicating `sex-pdx` + `sex-app`.
  - `crates/toys` (327 fmt), `crates/gemini-client` (21 fmt), `crates/egui-hello` (14 fmt), `crates/sex-orbclient` (6 fmt), `crates/sex-pkg` (3 fmt) — zero Cargo dependents.
  - `crates/tatami` (612 fmt) — legacy standalone settings prototype using `PDX_SEX_WINDOW_CREATE` and custom `Bump` allocator.
  - `apps/{sexsh (497), sex-hub (156), qupid (127), sex-calc (99), sex-edit (79), sex-files (44)}` — legacy `silkclient` / `BumpAlloc` stub apps.
  - `servers/{sexnode (151), sexc (119), sex-ld (78), sexgemini (51), tuxedo (23), sexstore-gui (19)}` — legacy non-workspace servers (several have duplicate `#[panic_handler]`s).
  - `sexc` (228 fmt), `sex-packages/{sexbuild (541), ion-sexshell (267)}`.
- **Active / referenced non-workspace crates (bring into workspace or keep explicitly documented):**
  - `sex-rt` (141 fmt) — `sex-rt/src/heap.rs` is included via `#[path]` by `apps/kaleidoscope`; should become a workspace crate or merge into `crates/sex-app`.
  - `crates/silk-client` (126 fmt) — referenced by `scripts/silk_client_memory_gate.sh` (also has orphan `crates/silk-client/lib.rs` outside `src/`).
  - `tools/sex-debug` (671 fmt) & `tools/sex-forge` (140 fmt) — host developer CLI tools.
- **Orphan file outside `src/`:** `servers/silk-shell/main.rs` (271 raw lines) is not the Cargo bin entry (`src/main.rs`) and can be deleted immediately.

**Workspace library crates with only 1 dependent (candidates to fold if not independently reused):**
- `crates/sex-canvas` (539 fmt, only `apps/shapes`), `crates/sex-organize` (218 fmt, only `apps/spindle`), `crates/sex-voice` (361 fmt, only `apps/voice`), `crates/sex-web` (526 fmt, only `apps/web`), `crates/sex-wasm` (802 fmt, only `apps/wasm`).

### 5.2 Cargo Features Nobody Turns On

| Crate | Workspace? | Unused Feature | Definition |
| --- | --- | --- | --- |
| `crates/sex-pdx` | Yes | `serde` | `["dep:serde"]` — never enabled by any crate, script, or CI |
| `kernel` | Yes | `arm64-require-poe` | `[]` — never enabled in any build script or CI |
| `apps/qupid` | No | `symphonia-fallback` | `["dep:symphonia"]` — crate itself is orphaned |

### 5.3 `pub` Items With Zero External Callers

Static scan of 3,090 distinctive `pub` items across workspace library crates found **888 with zero external callers** (**143 completely unused** even inside their own crate, and **745 `pub`-but-internal-only**):

| Crate | Completely Unused `pub` | `pub` But Internal-Only | Examples of Unused `pub` Items |
| --- | ---: | ---: | --- |
| `kernel` | 73 | 308 | `fn get_phase`, `const LOCAL_NODE_ID`, `fn resolve_phys_pdx`, `fn dequeue_local`, `fn run_maturity_benchmarks`, `static GLOBAL_SUNNI`, `const MAP_MEMORY_SYSCALL_NUM` |
| `crates/sex-pdx` | 27 | 49 | `enum AuthLayer`, `const OP_WINDOW_VBLANK`, `const OP_WINDOW_MAP`, `const OP_WINDOW_WRITE`, `struct ShellEvent`, `struct FrameContext`, `struct PdxEvent`, `fn pdx_try_listen` |
| `servers/silk-shell` | 12 | 30 | `const SCREEN_WIDTH`, `const SCREEN_HEIGHT`, `const BG_COLOR`, `fn has_bell`, `fn has_sexfiles`, `struct CapsuleHandle`, `fn draw_panel` |
| `servers/sexfiles` | 6 | 147 | `const DISKFS_OBJECT_SIZE`, `fn proof_diskfs_read_payload_block`, `fn proof_manifest_{read,write}_sector`, `fn proof_object_{read,write}_sector` |
| `crates/silkbar-model` | 6 | 49 | `const PANEL_GLOW`, `const PANEL_RADIUS_STEP`, `const PANEL_MARGIN_TOP`, `const APPEARANCE_TOKEN_COUNT`, `fn apply_raw_update`, `fn validate_invariants` |
| `crates/sex-object-model` | 5 | 4 | `const FLAG_MIGRATING`, `const NULL`, `fn cap_ref`, `fn is_sealed`, `fn is_redacted` |
| `crates/sex-graphics` | 4 | 5 | `const CHAR_H`, `fn str_width`, `fn draw_pixel_safe`, `fn read_pixel_safe` |
| Remaining 17 lib crates | 10 | 153 | `sex-html::{link_at,page_css}`, `sex-canvas::{TRANSPARENT,pixels_mut}`, `sex-wasm::from_code`, `sexdisplay::scanout_tick`, `sex-tls::wire_waiting`, `sex-image::PHOTO`, `sexfs::has_changes`, `sex-app::list_page`, `sex-trust-config::SCOPE` |

### 5.4 Cross-Crate `#[path = "..."]` Hacks (5 Production Sites)

All five should be replaced with proper workspace crate dependencies in their respective PRs:
1. `apps/spindle/src/main.rs:98` → `#[path = "../../../servers/silk-shell/src/linen_text_delivery.rs"]` (Row 9)
2. `apps/kaleidoscope/src/main.rs:29` → `#[path = "../../../servers/silk-shell/src/linen_text_delivery.rs"]` (Row 9)
3. `apps/spindle/src/network_probe.rs` → `#[path = "../../kaleidoscope/src/network_probe.rs"]` (Row 17)
4. `apps/kaleidoscope/src/http_wire.rs` → `#[path = "../../../crates/sex-http/src/codec.rs"]` (Row 3)
5. `apps/kaleidoscope/src/main.rs:43` → `#[path = "../../../sex-rt/src/heap.rs"]` (Row 16)

---

## 6. Execution Contract (One Row Per PR)

No code changes begin until this plan is approved. Once approved, we execute **one row per PR** (starting with low-risk foundational primitives in Rows 18–22 and 13–14, or directly with the highest-leverage subsystem PRs in Rows 1–5 — your choice):

1. **Lock the contract first:** Keep existing tests and add unit/integration tests covering every invariant listed for that row before deleting any duplicate copy.
2. **Delete copies & re-point callers:** Move the single canonical implementation to its shared home, delete every duplicate, and remove any `#[path]` hack.
3. **Strict line-count hygiene:** Every PR must **lower total `rustfmt`'d code lines** (comments & tests excluded). Never delete error handling, safety comments, or squeeze formatting to save lines.
4. **Kernel size governance:** Any PR that changes `kernel/` size must add a ledger file plus updated budget files.
5. **Full CI green:** Every PR must pass `.github/workflows/ci.yml` (root allowlist, host proof regressions, `check_architectural_truth.py`, `master_runtime_gate.sh`, scheduler/PKRU/memory/paging/USB/persistence/cleanup/app-resource gates).
6. **Hardware verification:** Any PR touching code that runs on the **x17** must carry an **x17** verification check before merge.
