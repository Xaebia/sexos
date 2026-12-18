# Non-POSIX `x9` Architecture, Optimization Roadmap, Quantitative Budgets & Integration Plan

**Status:** Engineering Roadmap & Specification Baseline  
**Target Workspace:** `/Users/xmacbookm5/Projects/Sex` (`master` @ `71f20a827`)  
**Companion Reference:** `/Users/xmacbookm5/Projects/x9` (formerly `Projects/Lugosi`, `main` @ `a8e4389`)  
**Primary Focus:** Core `x9` (`SXP9`) non-POSIX protocol & SexOS SASOS OS integration (R1, R2, R4)  
**Secondary Focus:** Applied integration examples for Remote Tooling and Three.js / Rust Game Hosting (R3)

---

## Executive Summary

HTTP/1.1, HTTP/2, and HTTP/3 were designed around POSIX operating systems: isolated per-process page tables (`CR3` switches), kernel-mediated socket buffers (`sk_buff` copies), text or header-compressed REST framing, separate TLS/QUIC user-kernel boundary crossings, and process-level serialization. Even when `Lugosi`'s `x9` (`SXP9`) implementation is benchmarked on a standard POSIX OS over loopback UDP/Noise, those POSIX overheads (`1` Tokio `Mutex<Session>`, per-packet userspace AEAD, `8 KiB` UDP fragmentation, and socket `read`/`write` copies) obscure `x9`'s structural advantage on live requests and bulk transfers—even while `SXP9` already wins **12x–19x** on framing throughput, **18%–44%** on wire footprint, and **122x** on UI + applet footprint.

SexOS eliminates the POSIX tax at the OS foundation. Because SexOS is a **Single Address Space OS (SASOS)** (`ARCHITECTURE.md` D4) with a single `CR3` translation root (`GLOBAL_VAS`), unforgeable capability tables (`sex-pdx`), hardware x86_64 Memory Protection Keys (`PKU`/`WRPKRU`), IOMMU DMA lending (`SYS_DMA = 90`), and lock-free BOOT-paired shared-memory rings (`uiir`), `x9` can operate natively as a **zero-copy, zero-deserialization, zero-syscall-burst data plane** between SexOS domains and as a **NIC-to-PKU DMA, 0-RTT capability-authenticated wire plane** across machines.

To preserve strict engineering honesty, this roadmap separates two distinct performance regimes:

1. **Same-Host SASOS Integration (SexOS Client ↔ SexOS Server):** Exploits shared `GLOBAL_VAS`, CET-guarded Ring-3 PKU call-gates (`~28 ns`), batched `io_uring`-class shared-memory rings, and PKU/2 MiB huge-page arena descriptor handoffs (`0` payload copies, `0` deserialization, `0` `CR3`/TLB flushes) to achieve **100x–5,000x** gains over HTTP/1.1+JSON over POSIX loopback sockets.
2. **Cross-Machine Network Paths (`sexnet` ↔ Remote SexOS / `Lugosi` Clients):** Respects physical NIC bandwidth and wire RTT bounds, achieving **3x–10x** gains in framing throughput, wire compactness, TTFB, CPU/byte efficiency, and per-connection memory (plus **30x–400x** payload reduction via `SXUI`/`CRDT` delta sync and `#![no_std]` LZ4-style compression) through NIC-to-PKU DMA handoff, `0-RTT` `Noise_IK` + CNSA 2.0 hybrid capability sessions, compound `SXP9` pipelining, and `<= 15 ms` live server migration (`SXMG` v1).

---

## 1. Ground-Truth Repository Audit & Inventory Matrix

Every architectural claim, symbol, and baseline measurement in this roadmap is grounded directly in verified files, commits, branches, and worktrees in `/Users/xmacbookm5/Projects/Sex` and `/Users/xmacbookm5/Projects/x9`.

### 1.1 `/Users/xmacbookm5/Projects/Sex` (`master` @ `71f20a827`)

#### Existing `x9` Implementations & Pinned Crates on `master`

| Component / Path | Verified Symbols & Behavior | Current Bottleneck / Gap |
| :--- | :--- | :--- |
| `crates/sexweb-core/src/x9.rs`<br>`crates/sexweb-core/Cargo.toml`<br>`apps/sexweb/src/main.rs` | `PublicSiteNs`, `ReadOnlySite`, `serve_x9_stream` serving `/site` over TCP (`--x9-port 9080`) with 4-byte BE length framing (`MAX_X9_REQUEST = 256 KiB`, `MAX_X9_RESPONSE = 1 MiB`), restricted to `Walk`, `Read`, `Stat`, `Clunk`, `List`. | Allocates `vec![0u8; MAX_X9_RESPONSE]` and `vec![0u8; len]` per stream/request and copies through POSIX-style `TcpStream` rather than SexOS SHM rings / PKU handoffs. |
| `crates/sexgate-core/src/x9files.rs`<br>`crates/sexgate-core/Cargo.toml` | `CapFiles` (`MOUNT = "/share"`, `MAX_STAGES = 64`) + `X9Stream` serving `/share` over `xsh` (CNSA 2.0 `ML-KEM-1024 + X25519`, `Ed25519 + ML-DSA-87`, `AES-256-GCM`), supporting atomic BLAKE3 staged uploads (`StageOpen`/`StageChunk`/`CommitPath` via `/.x9-stage/<checksum>-<size>`). | Uses per-stream heap `Vec<u8>` (`have`, `response`) and 4-byte BE stream framing; lacks SHM ring/PKU descriptor handoff for local SexOS consumers. |
| `apps/kaleidoscope/src/x9_bridge.rs` | Pure `#![no_std]`, zero-allocation `SXP9` (`FrameHeader` 32 B, `OpHeader` 16 B, `SXP_MAGIC = 0x3950_5853`) + `SXUI` (`UiTreeHeader` 16 B, `UiNode` 32 B) in-place validator (`ValidatedFrame`, `OpIter`), `parse_x9_uri` (`x9://`, `xp://`, `live://`, `hash://blake3:`, `cap://`), and bounded stack layout (`MAX_LAYOUT_NODES = 64`, `MAX_DRAW_CMDS = 64`), enforcing *"Bytes are presentation data, never capability authority."* | Presentation/parser bridge only; not yet wired to `sexnet` NIC-to-PKU DMA rings or `Sxp9Ring` fast dispatch. |
| `apps/kaleidoscope/src/x9_tab_teleport.rs` | `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]`) `SXTP` v1 over `SXP9` (`TeleportPacket`, `TabTeleportCoordinator`, `RemoteGpuOffloadSession`, `WebGpuOffloadMode::RemoteGpuStream240Hz`) with Collar peer attestation, `sequence_no` anti-replay, encrypted `HttpOnly`/`Password` bundle gating, and `REMOTE_GPU_HEARTBEAT_TIMEOUT_MS = 500` local fallback. | Wire codec and coordinator exist; requires `sexnet` + `sexgpu-nv` DMA ring plumbing to stream 240 Hz WebGPU frames without intermediate CPU copies. |
| `Cargo.lock` (lines 9788–9815) | Pins `sxp-wire`, `sxp-cap`, `sxp-ns`, `sxp-ui` to `https://github.com/xirtus/x9?rev=a50f75ae7755ea3c459429c7b0dc789a4c6e0aae` alongside `blake3 = "1.8"` and `ed25519-dalek = "2.2.0"`. | External `xirtus/x9` pin must move in lockstep when adopting `wave-b/item3` `&hsig=` PQ hybrid tokens. |

#### SexOS Non-POSIX Primitives on `master`

| Primitive / File | Verified Mechanism & Parameters | Role in Non-POSIX `x9` |
| :--- | :--- | :--- |
| `ARCHITECTURE.md` (decision D4, 2026-11-18) | SASOS (`GLOBAL_VAS`, single `CR3`, `SMP_SECOND_TRANSLATION_ROOT`, zero `fork`, zero per-process page tables); capability tables sealed by `BOOT_DAG`; x86_64 PKU enforcement; Organs (`1` `sexdisplay`/`silkbar`, `2` `sexdrive`, `3` `silk-shell`, `4` senses, `11` `sexfiles`/`sexstore`, `13` `sexnet`, `14` `sext`/`Denim`, `15` `kaleidoscope`). | Eliminates `CR3`/KPTI switches, cross-address-space `memcpy`, and per-process page tables across local `x9` endpoints. |
| `scripts/key_bytes.py`<br>`scripts/check_architectural_truth.py`<br>`scripts/tests/test_architectural_truth.py` | Scans ring-3 ELF binaries to forbid unapproved `WRPKRU` (`0F 01 EF`) / `XRSTOR` byte sequences; pins `ARCHITECTURE.md` and `spec/*.sexspec` hashes (`spec/abi_inputs.sha256`). | Enforces PKU integrity in CI; validates kernel-minted CET/PKU trampoline pages as the sole ring-3 `WRPKRU` carrier. |
| `crates/sex-pdx/src/endpoint.rs` | IPC v2 `SYS_ENDPOINT = 105` & `SYS_NOTIFY = 106`; `MESSAGE_REGISTERS = 8` (`MessageInfo` + `PAYLOAD_REGISTERS = 7`); page-aligned `4096 B` IPC buffer zero-copy pointer validation (`validate_ipc_buffer`); 64-bit capability badges. | Tier 0 synchronous control plane for `SXP9` `Attach`/`Stat`/`Walk`/endpoint rendezvous and IRQ/ring doorbells. |
| `crates/sex-pdx/src/dma_lend.rs` | `SYS_DMA = 90` IOMMU page lending (`OP_INFO`, `OP_LEND`, `OP_RETURN`, `OP_LEND_CLIENT`, `OP_RETURN_CLIENT`, `OP_OFFER`; `MAX_LOANS = 64`, `WINDOW_BYTES = 128 MiB`). | Lets `sexnet`, `sexdrive`, and `sexgpu-nv` lend client/arena pages directly to NIC/NVMe/GPU hardware with IOMMU teardown on return. |
| `crates/sex-pdx/src/uiir.rs` | BOOT-paired SPSC shared-memory ring (`MAGIC = 0x5249_4975_5845_5300`, `RING_BYTES = 4096`, `CURSOR_BYTES = 4096`, `Record = 32 B`) with release/acquire `committed` + monotonic `epoch`. | Foundation for `Sxp9Ring` unidirectional producer/consumer memory separation (producer RW / consumer RO ring; consumer RW / producer RO cursor). |
| `crates/sex-pdx/src/ring.rs` | Lock-free `AtomicRing<T, N>` MPMC sequence-ring (`push_back`, `pop_front`, `dequeue_ptr`). | Multi-producer dispatch fallback where dedicated SPSC `Sxp9Ring` pairs are shared across helper workers. |
| `crates/sex-pdx/src/screen_share.rs` | `4 MiB` (`BYTES = 4 * 1024 * 1024`) double-buffered `Bank` (`MAX_W = 960`, `MAX_H = 540`, `INTERVAL_MS = 66`) with even/odd seqlock (`SEQ`) and `WRITER_SLOT = 1015` / `CLIENT_SLOT = 264`. | Zero-copy Display-to-app frame source for `SXRD` remote screen streaming and Tether/Lurk capture. |
| `crates/sex-rfb/src/lib.rs`<br>`apps/lurk/src/main.rs` | Native `#![no_std]` remote desktop client (`Client`, `Framebuffer`, `PixelFormat::RGB32`, `ZRLE`) over `sex_app::net::TcpStream` with VNC/DES auth. | Baseline remote desktop client to upgrade from legacy TCP/RFB/DES to `SXP9` + `SXRD`/`SXIN`/`XA` over Noise/WireGuard. |
| `crates/sex-gl/src/{lib.rs,threejs_scene_graph.rs,threejs_materials.rs,webgpu_compute.rs,canvas_gl_bridge.rs}`<br>`crates/sex-3d/src/`<br>`apps/sexport/src/main.rs`<br>`crates/sex-sdl/src/lib.rs`<br>`servers/sexgpu-nv/src/main.rs` | `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]`) Three.js `SceneGraph`/`InstancedMesh`/`PbrLightList`/`compute_csm_splits`, `WebGPU` compute/render bundles, `parse_glb` (`gltf_loader_web`), SDL2 backend (`sex-sdl`), native game launcher/store (`sexport`), and ring-3 NVIDIA RTX driver (`sexgpu-nv`). | Native WebGL2/WebGPU/Three.js and Rust/SDL game execution stack consuming `SXP9` content-addressed assets and zero-copy GPU/arena buffers. |
| `docs/MEGAWAVE_2_PLAN.md`<br>`docs/PERFORMANCE_REPORT_2026_11_14.md` | x17 R1 scoreboard (`image 379–380`): `5.2 s` OS boot, `76 ns` null syscall, `2.1 µs` IPC RTT, `1.1 ms` durable save, `~520 MiB/s` direct NVMe read, `4–5 ms` FS desktop frame p50 (`7 ms` windowed), `86.5%` idle cores; target ceilings (`< 1.5 s` boot, `200–400 ns` IPC RTT, `3–6 GiB/s` cold read). QEMU G-22 baseline (`null_syscall` `0.26 µs`, `ipc_roundtrip` `8.64 µs`, zero leaked pages across 15 apps). | Empirical OS baseline motivating ring-0 extraction (`<= 17k` formatted kernel lines) and non-POSIX `x9` data-plane fast paths. |

### 1.2 Unmerged Local Branches & `.worktrees/*` in `/Users/xmacbookm5/Projects/Sex`

All 16 branch families below were verified as `UNMERGED` relative to `HEAD` (`71f20a827`) and inspected directly:

| Branch / Worktree | Commit | Key Inspected Files & Symbols | Role in `x9` Non-POSIX Roadmap |
| :--- | :--- | :--- | :--- |
| `.worktrees/wave-b/item3-x9-cap-tokens`<br>(`wave-b/item3-x9-cap-tokens`) | `4f6d963ba` | `crates/sexgate-core/src/caps.rs`, `docs/handoff/ledger/2026-12-07-x9-hybrid-cap-tokens.md`: `sign_cap_token`, `CapSet::parse_verified`, domain `b"x9.cap.token.v2"`, `&hsig=<hex>` (`Ed25519 + ML-DSA-87`). | Upgrades `x9` `cap://` tokens to post-quantum hybrid signatures while preserving transition compatibility. |
| `.worktrees/wave-b/item4-cap-tokens-signed-only`<br>(`wave-b/item4-cap-tokens-signed-only`) | `e90b20e7c` | `crates/sexgate-core/src/caps.rs`, `xshd.rs`, `apps/sexgate/src/main.rs`, `docs/handoff/ledger/2026-12-07-cap-tokens-signed-only.md`: `CapPolicy { cap_tokens_signed_only, authority }`, `cap_authority.hpub`, `parse_authorized_with_policy`. | Enforces mandatory signed `cap://` tokens on network-facing `x9` listeners with audit logging during migration. |
| `.worktrees/wave-b/{b1-sex-crypt-hybrid,b4-multipass-hybrid-attestation,b5-sexssh-mlkem1024-sha384,item2-signed-updates}` | `bc39aa930`, `a85c9ce4c`, `c82c63b5c`, `20c66d0e1` | `sexos_build_spec.toml`, `crates/sex-multipass/Cargo.toml`, `crates/sex-ssh/src/hybrid.rs`: CNSA 2.0 `ML-KEM-1024 + X25519`, `mlkem1024nistp384-sha384`, `Ed25519 + ML-DSA-87`, `curve25519_dalek_backend="serial"`. | Soft-float-safe PQ crypto primitives and hybrid KEX for cross-machine `x9` session establishment. |
| `.worktrees/wave-c/{c1-sexdisplay-scanout-pacing,c2-sexacpi-governor-live,c3-spindle-score-frame-ipc}` | `1b176050e`, `17f7e29ad`, `59096d7c2` | `servers/sexdisplay/src/pacing.rs`, `servers/sexacpi/src/{main.rs,wmi.rs}`, `apps/spindle/src/score_command.rs`. | Microsecond scanout pacing (up to 360 Hz), live thermal profiles, and accurate timed-wait frame scoring for `x9` media/game streams. |
| `.worktrees/pr-1169-dma-lend`<br>`.worktrees/rtx-pdx-abi`<br>`.worktrees/feat-pdx-gpudirect-and-swapchain` (`feat/pdx-gpudirect-and-swapchain`) | `6501dd159`, `a713bc23d`, `609de3210` | `spec/abi_inputs.sha256`, `sex-pdx` `gpu_direct` & `VK_SEXOS_surface` swapchain contracts (`6cb0230de`), `nvidia_desktop_strip` (`a713bc23d`). | GPUDirect Storage + `VK_SEXOS_surface` swapchain ABI for zero-copy `SXP9` asset-to-VRAM streaming and 240 Hz remote WebGPU offload. |
| `mw2/w3-l1-sasos-direct-ipc-pku` | `a838cad28` | `crates/sex-sasos-fast/src/{lib.rs,pku_direct_ipc.rs,huge_page_flip.rs,boot_dag.rs}`: `PkuDirectSwitch`, `compute_domain_pkru`, `HugePagePkuFlipper` (`HUGE_PAGE_2M_BYTES = 2_097_152`, `DTLB_SAVINGS_FACTOR = 512`), `ParallelBootDagPlanner`. | Zero-`CR3`, zero-TLB-flush direct IPC model, 2 MiB huge-page ownership flip (`bytes_copied == 0`), and parallel `x9` server boot DAG. |
| `mw2/w4-l4-x9-cluster-mesh` | `995c2a9cd` | `crates/sex-x9-mesh/src/lib.rs`: `X9MS` v1 (`X9MS_HEADER_LEN = 36`, `X9MS_TAG_LEN = 32`), `X9MeshSession`, `RemoteCapProxy`, `RemoteServiceKind::{SexFilesDir, ZebraLlm, ...}`, `ReplayWindow`, O(1) revocation. | Cross-machine `x9` capability mesh proxy for grafting remote files, GPUs, and LLM endpoints across SexOS nodes. |
| `mw2/w5-l1-zero-deser-pku-arena` | `f291426e2` | `crates/sex-pku-arena/src/lib.rs`: `PkuArenaBuilder`, `SealedArenaHandle`, `SealedArenaView`, `DomNodeRecord`, `VulkanDrawCmdRecord`, `AudioPcmFrameRecord`, `LlmKvDescriptorRecord` (`PKRU` `WD=1, AD=0`). | Zero-deserialization shared-heap arenas: producer writes structured records once, seals RO via PKU, consumer reads in-place with `0` copies. |
| `mw2/w5-l5-x9-lan-compute-offload` | `d6ca75b53` | `crates/sex-x9-offload/src/lib.rs`: `CAP_RIGHT_X9_OFFLOAD`, `CAP_RIGHT_GPU_COMPUTE`, `CAP_RIGHT_LLM_INFER`, integer-only cost router with local fallback. | Transparent LAN offload scheduler for `zebra` 8B, `polyamour` path tracing, `splicy` encoding, and remote builds over `x9`. |
| `mw2/w7-l1-cet-pku-callgate-ipc` | `46091cf03` | `crates/sex-pku-callgate/src/lib.rs`: `TrampolinePageBuilder`, `PkuCallGateTable`, `verify_trampoline_safety`, `ENDBR64` (`F3 0F 1E FA`) + `WRPKRU` (`0F 01 EF`), `NORMAL_ROUNDTRIP_CYCLES = 84` (`~28 ns @ 3 GHz`), `pkru_key0_write_protected`. | **Tier 0 engine**: Zero-syscall Ring-3-to-Ring-3 call-gate for small synchronous `SXP9` `Stat`/`Walk`/`CondRead` calls without trapping to ring 0. |
| `next-wave/w13-l1-x9-remote-fabric` | `73910fb21` | `apps/tether/src/{remote_display.rs,remote_audio.rs,render_offload.rs}`: `SXRD` (`DISPLAY_MAGIC`, `TileSize::{Tile16,Tile32}`, delta-XOR+RLE), `SXIN` (`INPUT_MAGIC`, `24 B` header), `XA` IMA-ADPCM 4:1 + `JitterBuffer` + PLC, `SXRO` (`OffloadScheduler`). | Native `x9` remote display, low-latency input, audio, and distributed render-offload codecs replacing VNC/RFB and HTTP polling. |
| `next-wave/w16-l4-zcring-ipc-transport` | `56794a44e` | `crates/silk-client/src/{zc_transport.rs,batch_codec.rs}`: `ZcChannel` (`CACHE_LINE_SIZE = 64`), `ZcSlot`, 56 B `ZcDescriptor` (`MAX_SG_SEGMENTS = 4`), `MAX_BATCH_SIZE = 16` `push_batch`/`pop_batch`, watermark hysteresis. | Cache-line-isolated SPSC zero-copy ring transport pattern directly informing `Sxp9Ring`. |
| `next-wave/w21-l1-x9-fabric-session` | `932fc2042` | `apps/tether/src/{fabric_session.rs,x9_proto.rs}`: `X9FabricSession` (`Input > Audio > Display > RenderOffload`), `CompoundBatch` (`MAX_COMPOUND_OPS = 32`), `SXFC` handshake & seamless reconnect replay. | Unified 4-tier QoS multiplexer over a single `SXP9` session with adaptive congestion throttling. |
| `next-wave/w36-l4-tether-x9-wireguard-pipe` | `8de9ed723` | `apps/tether/src/x9_wireguard_tunnel.rs`: `TunnelChannel::{RemoteAudio, RemoteWebGpu240Hz, TabTeleportSxtp, ContinuitySxcn}`, `TUNNEL_MTU = 1280`, RFC 8439 ChaCha20 + HMAC-SHA256-128, 64-bit `AntiReplayWindow`. | Authenticated WireGuard-framed `SXP9` datagram pipe for WAN/LAN continuity and remote GPU streams. |
| `next-wave/w42-l1`, `w42-l2`, `w42-l4`, `w42-l5`, `w43-l8`, `w44-l6` | `317dbc19f`, `5734ca7a2`, `50ae4338d`, `ee7cd3ace`, `081b06cf4`, `e2b4118db` | `crates/sex-ipc-fast/src/{direct_switch_ipc.rs, io_uring_ipc_ring.rs, per_core_slab_cap.rs, adaptive_poll_dma.rs, capability_membrane.rs}`, `tests/formal_ipc_fast_invariants.rs`. | `seL4`-style direct-switch IPC, `SqRing`/`CqRing` (`1024`/`2048` entries, `IO_LINK`, `DRAIN`), `PerCoreSlabPool` generation-tagged `CapHandle` cache, `AdaptivePollController` (`BusyPoll`/`HybridCoalesce`/`IrqSleep`) + `ScatterGatherList`, and `MembraneRegistry` O(1) subtree revocation. |
| `next-wave/w43-l3-x9-server-migrate` | `539b0a87a` | `crates/sex-hotswap/src/x9_server_migrate.rs`: `SXMG` v1 (`SXMG_MAGIC`, `SXMG_HEADER_LEN = 48`), `MigrationSession`, `AttestationProof`, `submit_precopy_round`, `DEFAULT_MAX_CUTOVER_US = 15_000` (`<= 15 ms`), `X9ProxyHandle`, `AbortedSourceLive`. | Live cross-machine `X9 + SXSX` server migration with iterative pre-copy dirty deltas and endpoint proxy re-binding. |

### 1.3 `/Users/xmacbookm5/Projects/x9` (formerly `Projects/Lugosi`, `main` @ `a8e4389`)

`Projects/x9` provides the portable `#![no_std]` `SXP9` wire/capability/namespace/UI stack and cross-OS reference benchmarks:

- **14 Workspace Crates (`Cargo.toml`):** `sxp-wire`, `sxp-cap`, `sxp-ui`, `sxp-ns`, `sxp-blob`, `sxp-transport`, `sxp-crdt`, `sxp-wasm`, `sxp-drive`, `sxp-sexos`, `sxp-share`, `lugosid`, `sxp-cli`, `sxp-bench`.
- **`crates/sxp-sexos/src/lib.rs`:**
  - `pku::validate_nic_buffer_for_pku` (returns `(FrameView<'a>, PkuGrant)` after 8-byte alignment check, `FrameView::parse_and_validate`, `pku_domain` match, and `CapToken::authorize`).
  - `kaleidoscope::layout_sxui_for_kaleidoscope` (zero-DOM/zero-CSS flat `SXUI` layout emitting viewport-bounded `DrawCmd`s).
- **Verified Baseline Measurements (`docs/x9_vs_http_benchmarks.md`, `docs/x9_protocol_roadmap.md`, `docs/sxp_protocol_spec.md`, and Apple M5 `sxp-bench --release --offline` re-run):**
  - *Published `docs/x9_vs_http_benchmarks.md` (Apple M5):* Wire footprint `264 B` raw / `330 B` encrypted UDP vs `402 B` plaintext HTTP/1.1 (`-34.3%` raw / `-17.9%` enc); in-process framing `32.02M ops/s` (`31.2 ns/op`) vs `1.68M ops/s` (`593.7 ns/op`, **19.01x**); conditional hit `224 B` raw / `290 B` enc vs `397 B` HTTP (`-43.6%` raw / `-27.0%` enc); `#![no_std]` LZ4-style codec `4,920 B -> 462 B` (**10.65x** / `-90.6%`) at `2,073 MB/s` comp / `6,874 MB/s` decomp; `SXUI` + WASM applet `1,517 B` (`1,006 B` / `767 B` LZ + `511 B` WASM) vs `~180 KiB` gzipped SPA (**122x** smaller).
  - *Fresh Apple M5 `sxp-bench` re-run:* Wire footprint `264 B` raw / `330 B` enc vs `402 B` HTTP; in-process framing `34.93M ops/s` (`28.6 ns/op`) vs `2.90M ops/s` (`345.3 ns/op`, **12.06x**); conditional hit `224 B` raw / `290 B` enc vs `397 B`; LZ4-style codec `4,920 B -> 462 B` at `2,208 MB/s` comp / `7,268 MB/s` decomp; UI + WASM `1,517 B` (**122x** smaller).
  - *Measured POSIX Loopback Gap (`sxp-bench`):* On standard POSIX sockets, `sxp-bench` trailed plaintext HTTP/1.1 TCP on live sequential latency (`38.3 µs` vs `18.0 µs` p50), 16-client throughput (`93.8k` vs `146.7k req/s`), and 4 MiB verified blob goodput (`347.2 MB/s` vs `1,477.7 MB/s`) because POSIX forces per-packet userspace Noise AEAD, `8 KiB` UDP fragmentation (macOS `net.inet.udp.maxdgram = 9216`), Tokio `Mutex<Session>` lock contention, and kernel socket buffer copies. **SexOS non-POSIX integration directly eliminates every one of those POSIX bottlenecks.**

---

## 2. R1 — Core `x9` Non-POSIX Architecture & Phased Optimization Plan

### 2.1 Why HTTP on POSIX Servers Pays Structural Taxes That `x9` on SexOS Eliminates

| Layer | Debian / POSIX HTTP Server (`nginx` / `hyper` / `Axum`) | SexOS `x9` (`SXP9` + SASOS + PKU + DMA) |
| :--- | :--- | :--- |
| **Address Space & Isolation** | Per-process page tables (`CR3` switch + KPTI + TLB miss penalty on every IPC/proxy hop). | Single `GLOBAL_VAS` (`CR3` constant); isolation enforced by hardware PKU (`WRPKRU`) + `sex-pdx` capability tables. |
| **Same-Host Data Transfer** | `write()` → kernel `sk_buff` copy → loopback TCP/Unix socket → `read()` copy → JSON/HTTP parse. | Tier 0 PKU Call-Gate (`~28 ns`), Tier 1 lock-free `Sxp9Ring`, Tier 2 zero-copy `PkuArenaRegistry` / 2 MiB huge-page flip (`0` bytes copied). |
| **Serialization & Parsing** | Text HTTP headers + chunked/HPACK/QPACK + JSON/UTF-8 parsing with heap allocations. | Fixed `#[repr(C)]`, 8-byte aligned `FrameHeader` (`32 B`) + `OpHeader` (`16 B`) validated in-place (`FrameView::parse_and_validate`) and `SXUI`/`SealedArenaView` zero-deserialization records. |
| **Network RX/TX** | NIC DMA → kernel `sk_buff` → kernel TCP/TLS state machine → user `recv()` copy. | NIC DMA directly into IOMMU-lent (`SYS_DMA = 90`) aligned buffers; `sexnet` validates `SXP9` in-place (`sxp-sexos`) and flips ownership via `WRPKRU` with zero copies. |
| **Authorization & Revocation** | Per-request Bearer/JWT/session DB lookups + coarse mutexes. | Capability tokens (`CapToken` + `&hsig=` PQ hybrid) cached in per-core generation-tagged `PerCoreSlabPool` / `CapCacheEntry` with O(1) `MembraneRegistry` revocation. |
| **Round Trips & State Sync** | Separate DNS + TCP + TLS 1.3 + multiple REST requests + polling/WebSocket JSON blobs. | `0-RTT` `Noise_IK` + compound `SXP9` frames (`Attach+Walk+Stat+CondRead+Clunk`), unsolicited `STREAM_PUSH`, `Status::NotModified`, `#![no_std]` LZ4, `SXUI`/`CRDT` binary deltas. |

### 2.2 Same-Host SASOS Data-Plane Fast Paths (SexOS Client ↔ SexOS Server)

Same-host interactions (e.g., `kaleidoscope` ↔ `sexfiles`, `sexweb` ↔ `sexdisplay`/`sexgpu-nv`, `zebra` ↔ `sexfiles`, `tether` ↔ `sexdisplay`) run inside `GLOBAL_VAS` across three tiered fast paths:

```text
+-----------------------------------------------------------------------------------+
| Same-Host SexOS Client PD (PKU Key C)  <--->  SexOS x9 Server PD (PKU Key S)      |
+-----------------------------------------------------------------------------------+
| Tier 0: Small Sync Control (Stat / Walk / CondRead ETag check)                    |
|   sex-pku-callgate (ENDBR64 + WRPKRU, 84 cyc / ~28 ns, syscall_traps = 0)         |
|   + sex-pdx::endpoint (SYS_ENDPOINT=105 / SYS_NOTIFY=106, 8 regs, 4 KiB IPC buf)  |
+-----------------------------------------------------------------------------------+
| Tier 1: High-Throughput Async Pipelined RPC (Batched SXP9 Frames)                 |
|   Sxp9Ring (per-core SPSC, 64B cache-line isolated, 16..32 op batching)           |
|   <- sex-pdx::uiir + silk-client::zc_transport + sex-ipc-fast::io_uring_ipc_ring  |
|   <- adaptive poll-mode (BusyPoll / HybridCoalesce / IrqSleep) via SYS_NOTIFY     |
+-----------------------------------------------------------------------------------+
| Tier 2: Multi-MiB Assets, Framebuffers & LLM/Game Slabs                           |
|   PkuArenaRegistry / PkuArenaGrant + ZeroCopyAssetHandle (0 memcpy, 0 deser)      |
|   <- sex-pku-arena (PKRU WD=1 RO seal) + sex-sasos-fast::huge_page_flip (2 MiB)   |
+-----------------------------------------------------------------------------------+
```

1. **Tier 0 — Ring-3 PKU/CET Call-Gate + IPC v2 Registers:**
   - Combines `crates/sex-pku-callgate` (`mw2/w7-l1-cet-pku-callgate-ipc`) and `crates/sex-pdx/src/endpoint.rs`.
   - Kernel mints read-only executable trampoline pages (`TrampolinePageBuilder`, verified by `verify_trampoline_safety` and `scripts/key_bytes.py`) starting with Intel CET `ENDBR64` (`F3 0F 1E FA`) followed by `XOR ECX, ECX; XOR EDX, EDX; MOV EAX, imm32; WRPKRU` (`WD0 = 1` always enforced, keeping key 0 write-protected).
   - Synchronous small `SXP9` metadata calls (`Stat`, `Walk`, `CondReadReq` ETag check, `Clunk`) execute in **~84 cycles (~28 ns @ 3 GHz)** with `syscall_traps == 0`, `cr3_writes == 0`, `tlb_flushes == 0`, and `runqueue_touches == 0`.
   - When blocking rendezvous or cross-core wakeups are needed, `SYS_ENDPOINT` (`105`) and `SYS_NOTIFY` (`106`) carry `MessageInfo` + `7` payload words (`rdi..r13`) and a page-aligned `4 KiB` zero-copy IPC buffer (`validate_ipc_buffer`).

2. **Tier 1 — `io_uring`-Class Batched Shared-Memory Rings (`Sxp9Ring`):**
   - Synthesizes `sex-pdx::uiir` (release/acquire `committed` + monotonic `epoch`), `silk-client::zc_transport` (`ZcChannel`, 64-byte cache-line isolation, 56-byte `ZcDescriptor`, 16-op `push_batch`/`pop_batch`), `sex-ipc-fast::io_uring_ipc_ring` (`SqRing`/`CqRing`, `RegisteredBufTable`, `IO_LINK`/`DRAIN`), and `sex-ipc-fast::adaptive_poll_dma` (`AdaptivePollController`: `BusyPoll` ↔ `HybridCoalesce` ↔ `IrqSleep`).
   - Each worker core binds a dedicated SPSC `Sxp9Ring` pair (`rx_ring`, `tx_ring`, `RING_SLOTS = 256`, `ShmSlotDesc { seq, epoch, offset, len, pku_domain, flags }`) eliminating cross-core lock contention (removing the Tokio `Mutex<Session>` bottleneck observed in `sxp-bench`).
   - **Correctness invariants:** (a) *Pre-pop backpressure:* server queries `tx_ring.free_slots()` before popping `rx_ring` so requests are never dropped mid-batch; (b) *Non-overlapping response slot partitioning:* response `i` writes exclusively to `[slot_idx * resp_stride .. (slot_idx + 1) * resp_stride]` (`slot_idx = desc.seq % RING_SLOTS`) so unread completions are never clobbered; (c) *Zero-syscall bursts:* producer and consumer run in `BusyPoll` under load, transitioning to `IrqSleep` + `SYS_NOTIFY` doorbell wakeup when idle.

3. **Tier 2 — Zero-Copy PKU Page/Arena Flip (`PkuArenaRegistry` + 2 MiB Huge Pages):**
   - Synthesizes `sex-pku-arena` (`SealedArenaHandle`, `SealedArenaView`, `PKRU` `WD=1, AD=0`) and `sex-sasos-fast::huge_page_flip` (`HugePagePkuFlipper`, `HUGE_PAGE_2M_BYTES = 2_097_152`, `DTLB_SAVINGS_FACTOR = 512`).
   - Multi-MiB immutable assets (`.glb` meshes, `.ktx2` textures, WGSL shaders, video frames, LLM KV descriptors) are registered and BLAKE3-hashed once at seal time in `PkuArenaRegistry::register_asset`, returning a compact `ZeroCopyAssetHandle { arena_id, offset, len, blake3_etag, pku_domain, generation }`.
   - Consumers obtain a `PkuArenaGrant` and resolve `&[u8]` directly inside the sealed `GLOBAL_VAS` arena in **O(1)** (`resolve_slice`) with **0 bytes copied, 0 heap allocations, and 0 deserialization**, with instant O(1) invalidation via `revoke_generation`.

### 2.3 Cross-Machine Network-Plane Fast Paths (`sexnet` ↔ Remote SexOS / `Lugosi` Clients)

Over physical NICs and WAN/LAN links, physical serialization and speed-of-light RTT govern the floor. `x9` achieves **3x–10x** structural wins over Debian HTTP stacks via four mechanisms:

1. **NIC-to-PKU Direct DMA Ring (`sexnet`):**
   - `sexnet` allocates aligned RX/TX ring slabs registered with the IOMMU via `sex-pdx::dma_lend` (`SYS_DMA = 90`, `OP_LEND` / `OP_LEND_CLIENT` / `OP_OFFER`, `MAX_LOANS = 64`, `WINDOW_BYTES = 128 MiB`) and validated via `ScatterGatherList` (`sex-ipc-fast::adaptive_poll_dma`).
   - On packet arrival, `sexnet` decrypts/verifies in-place and runs `sxp-sexos::pku::validate_nic_buffer_for_pku` (`FrameView::parse_and_validate` + 8-byte alignment + `pku_domain` + `CapToken::authorize`).
   - Instead of copying from kernel `sk_buff` into a user socket buffer, `sexnet` transfers ownership of the DMA page directly to the target Organ (`sexfiles`, `sexweb`, `kaleidoscope`, `sexgpu-nv`) via `WRPKRU` (`PkuGrant`) and `Sxp9Ring` descriptor handoff.

2. **0-RTT `Noise_IK` + Hybrid CNSA 2.0 Capability Sessions & O(1) Revocation:**
   - Integrates `wave-b/item3-x9-cap-tokens` (`4f6d963ba`: dual `Ed25519 + ML-DSA-87` `&hsig=` on `b"x9.cap.token.v2"`) and `wave-b/item4-cap-tokens-signed-only` (`e90b20e7c`: `CapPolicy { cap_tokens_signed_only, authority }`) with `wave-b/b1`, `b4`, `b5` (`ML-KEM-1024 + X25519` / `mlkem1024nistp384-sha384`).
   - Known peers resume in **0-RTT** via `Noise_IK` static keys + pre-enrolled `CapToken` (`Attach` bundled inside the first encrypted datagram), eliminating TCP 3-way + TLS 1.3 multi-RTT setup.
   - Authorized session rights are cached in a per-core, generation-tagged lookup table (`sex-ipc-fast::per_core_slab_cap::PerCoreSlabPool` / `CapCacheEntry`), guarded by `MembraneRegistry` (`sex-ipc-fast::capability_membrane`) for **O(1)** subtree revocation across all derived tokens without walking active connections.

3. **Compound `SXP9` Pipelining, `#![no_std]` LZ4 Delta Sync & Multi-Stream Framing:**
   - Packs dependent workflows (`Attach + Walk + Stat + CondRead + Clunk`) into a single `SXP9` compound frame (`flags::COMPOUND`, `MAX_COMPOUND_OPS = 32`), turning 3–5 HTTP/9P round trips into **1 RTT**.
   - Enables `CondReadReq` (40 B with 32 B BLAKE3 ETag) returning `0 B` `Status::NotModified` on cache hit, `flags::COMPRESSED` (`#![no_std]` LZ4-style block codec yielding `>10x` reduction at `~2.2 GB/s` comp / `~7.2 GB/s` decomp), and `STREAM_PUSH` for `SXUI`/`sxp-crdt` binary state deltas (`~48–128 B/update`).
   - For bulk LAN/WAN (`10 GbE`+), SexOS `sexnet` replaces `sxp-bench`'s POSIX `8 KiB` single-datagram ceiling with batched RX/TX descriptor rings (`DmaQueuePair` coalesced doorbells) and `sxp-blob` parallel 64 KiB `HashFetch` pipelining, or QUIC stream transport for UDP-restricted WANs (`Projects/x9/docs/x9_protocol_roadmap.md`).

4. **Live Cross-Machine Server Migration (`SXMG` v1):**
   - Integrates `next-wave/w43-l3-x9-server-migrate` (`539b0a87a`, `crates/sex-hotswap/src/x9_server_migrate.rs`) with `mw2/w4-l4-x9-cluster-mesh` (`995c2a9cd`, `X9MS` v1 `RemoteCapProxy`) and `mw2/w5-l5-x9-lan-compute-offload` (`d6ca75b53`).
   - Stateful `x9` services migrate live across SexOS nodes using mutual Collar attestation (`AttestationProof`), iterative dirty-page pre-copy (`submit_precopy_round`), bounded stop-and-copy cutover (`DEFAULT_MAX_CUTOVER_US = 15_000`, `<= 15 ms`), and atomic `X9ProxyHandle` re-binding—with `AbortedSourceLive` fail-safe rollback on any timeout or attestation fault.

### 2.4 Phased Execution Roadmap (Phase 0..Phase 3)

| Phase | Target Scope & Deliverables | Branches / Crates Integrated | Exit Gate |
| :--- | :--- | :--- | :--- |
| **Phase 0: Baseline Lock & POC** | Land `crates/sex-x9-fast` (`Sxp9Ring`, `PkuArenaRegistry`, `X9FastSession`, `x9-bench`) + `X9_SEXOS_NON_POSIX_ROADMAP.md`; sync `sxp-wire`/`sxp-cap`/`sxp-ns` test vectors between `Projects/x9` and `kaleidoscope::x9_bridge`. | `master` (`71f20a827`), `Projects/x9` (`a8e4389`), new `crates/sex-x9-fast` | `cargo test -p sex-x9-fast --offline` & `x9-bench` pass; `sexweb-core` (5/5) & `sexgate-core` (8/8) green; `check_architectural_truth.py` clean. |
| **Phase 1: Same-Host SASOS Fast Plane** | Wire `Sxp9Ring` + `PkuArenaRegistry` + `sex-pku-callgate` + `sex-pdx::endpoint` (`SYS_ENDPOINT`/`SYS_NOTIFY`) into `sexfiles`, `sexweb`, `kaleidoscope`, and `sexdisplay`; add `WRPKRU` trampoline CI verification. | `mw2/w3-l1`, `mw2/w5-l1`, `mw2/w7-l1`, `next-wave/w16-l4`, `w42-l1/l2/l4/l5`, `w43-l8`, `w44-l6` | Same-host `SXP9` RPC `<= 120 ns` (Tier 0/1); `4 MiB` zero-copy arena handoff `<= 500 ns` (`0` payload copies); `WRPKRU` scanner green. |
| **Phase 2: Network Plane, PQ Auth & `sexnet` DMA** | Enable `sexnet` NIC-to-PKU DMA (`SYS_DMA = 90` + `sxp-sexos::pku`); merge PQ hybrid `cap://` tokens (`Ed25519 + ML-DSA-87`, `cap_tokens_signed_only`) + `Noise_IK` 0-RTT; upgrade `sexweb-core::x9` & `sexgate-core::x9files` to `Sxp9Ring` + batched NIC RX/TX + LZ4 compound framing. | `wave-b/{b1,b4,b5,item2,item3,item4}`, `wave-c/{c1,c2,c3}`, `feat/pdx-gpudirect-and-swapchain`, `pr-1169-dma-lend` | Cross-machine `SXP9` saturates 2.5–10 GbE with `3x–5x` lower CPU/byte than Debian `nginx`/TLS; `0` unsigned `cap://` tokens in strict mode. |
| **Phase 3: Distributed Fabric, Migration & Workloads** | Enable `X9MS` v1 cluster mesh, `SXMG` v1 `<= 15 ms` server migration, `X9FabricSession` (`SXRD`/`SXIN`/`XA`/`SXRO`), `SXTP` 240 Hz Remote WebGPU offload, and `sexport`/`sexgpu-nv` game streaming. | `mw2/w4-l4`, `mw2/w5-l5`, `next-wave/w13-l1`, `w21-l1`, `w36-l4`, `w43-l3` | `SXMG` cutover `<= 15 ms`; `lurk`/`tether` remote session and `sexweb`/Three.js/`sexport` workloads exceed Debian baselines on hardware x17/A14. |

---

## 3. R2 — Quantitative Target Budgets & Debian HTTP Comparison Methodology

### 3.1 Explicit Debian HTTP Reference Baseline & Comparison Rules

To prevent apples-to-oranges claims, every benchmark and budget row below specifies the exact **Debian Baseline** stack and **Path Scope**:

- **Debian Baseline Stack:** Debian 12 (Linux 6.x kernel) running production Rust/C HTTP servers (`nginx` or `hyper`/`axum`) over POSIX sockets + TCP (`TCP_NODELAY`) + TLS 1.3 (or HTTP/2 over TLS / HTTP/3 over QUIC) + JSON payloads (for RPC/state) or static file/blob responses (`GET` + `If-None-Match` + BLAKE3/SHA-256 verification). For controlled host micro-benchmarks (`x9-bench`), a fair keep-alive HTTP/1.1 TCP server on `127.0.0.1` (`TCP_NODELAY`) runs identical payload sizes and performs equivalent post-transfer verification.
- **Strict Scope Separation:**
  - **`wire_protocol` (Cross-Machine Network Paths):** Both systems traverse physical or loopback network links with cryptographic confidentiality/authenticity and wire framing. Gains are **3x–10x** (and **30x–400x** on semantic UI/state payload size).
  - **`same_host_sasos` (Same-Host SexOS Integration):** Compares SexOS client ↔ SexOS server over SASOS PKU/SHM rings against Debian client ↔ Debian server over POSIX loopback HTTP/1.1+TLS+JSON. Gains are **100x–5,000x** because SexOS eliminates kernel socket copies, TCP/IP stack traversal, `CR3` switches, and serialization.
- **Verification Parity Invariant:** Timed loops never skip validation. `x9` verifies `FrameView` + PKU domain + `CapToken` rights + generation/ETag inside the fast path, and `x9-bench` asserts full byte-for-byte payload equality on both `x9` and HTTP responses immediately after measurement.

### 3.2 Quantitative Target Budget Matrix (M1–M8)

| ID | Scope | Metric | Explicit Debian HTTP Baseline | `x9` / SexOS Target Budget | Improvement Factor | Concrete SexOS / `x9` Mechanism | Explicit Measurement Methodology |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **M1** | Cross-Machine / Wire (`wire_protocol`) | **Framing & Parse/Serialize Throughput** | `~1.5–2.9M ops/s` (`345–660 ns/op`): HTTP/1.1 request/response formatting + header parsing + JSON telemetry on Debian `hyper`/text parser. | **`>= 30M ops/s`** (`<= 33 ns/op`) | **10x–20x** | `#[repr(C)]`, 8-byte aligned `SXP9` `FrameHeader` (`32 B`) + `OpHeader` (`16 B`) validated in-place via `FrameView::parse_and_validate` with `0` heap allocs. | Measure 500k–1M fixed iterations of `Walk+Read+Clunk` encode+validate vs HTTP/1.1+JSON format+parse (`x9-bench` `framing_throughput`, matching `sxp-bench` 34.93M vs 2.90M ops/s). |
| **M2** | Cross-Machine / Wire (`wire_protocol`) | **Wire Footprint (Telemetry / State Read)** | `~400–650 B` (Debian HTTP/1.1+TLS record or HTTP/2 + JSON telemetry; `402 B` plaintext HTTP/1.1 baseline in `sxp-bench`). | **`112–264 B` raw / `~140–330 B` encrypted** (`40 B` `CondReadReq` + `0 B` `NotModified`) | **3x–5x** (and **10x+** with `#![no_std]` LZ4 on `4 KiB`+ frames) | Compact binary `SXP9` compound headers, binary telemetry structs, `CondReadReq` ETag short-circuit, and `flags::COMPRESSED` LZ4-style block codec (`4,920 B -> 462 B`). | Count exact L4/wire bytes sent + received across full `Walk+Read+Clunk` and conditional cache-hit exchanges (`x9-bench` `wire_footprint`). |
| **M3** | Cross-Machine / Network (`wire_protocol`) | **Session Setup + First Authenticated Request (TTFB)** | `2–4 RTT`: TCP 3-way handshake (`1 RTT`) + TLS 1.3 (`1–2 RTT`) + HTTP request (`1 RTT`, plus REST token/stat round-trips). | **`0-RTT / 1-RTT`** (`Noise_IK` + pre-enrolled `CapToken` compound `Attach+Walk+Read+Clunk`) | **3x–6x** faster TTFB on LAN/WAN | `Noise_IK` static-key 0-RTT resumption + `CapToken` (`&hsig=` hybrid) + compound `SXP9` batching (`MAX_COMPOUND_OPS = 32`) collapsing setup + path walk + read into 1 datagram. | Measure time from cold client connect to first authenticated, BLAKE3-verified response byte over emulated WAN (`tc netem` 20–80 ms RTT) and LAN. |
| **M4** | Cross-Machine / Wire (`wire_protocol`) | **Live UI / State Payload Size & Sync Bandwidth** | `~180 KiB` gzipped minimal SPA (`~540 KiB` raw); `~4–20 KiB` JSON state polls/WebSocket frames. | **`~1.5 KiB` `SXUI`+WASM** (`1,006 B` / `767 B` LZ + `511 B` WASM); **`~48–128 B`** `SXUI`/`CRDT` delta push | **100x–400x** smaller initial UI; **30x–150x** fewer bytes/update | Declarative binary `SXUI` (`16 B` header + `32 B` `UiNode`), `sxp-wasm` applets, `sxp-crdt` deltas, and unsolicited `STREAM_PUSH` (`0x08`). | Measure cold UI+applet wire transfer (`x9-bench` `sxui_delta_vs_json`) and steady-state bytes/sec for equivalent live dashboard updates vs Debian HTTPS+JSON/WS. |
| **M5** | Same-Host SASOS (`same_host_sasos`) | **Client↔Server Small RPC Latency (p50 / p99)** | `~18–60 µs` (Debian loopback HTTP/1.1 keep-alive; `~40–100 µs` HTTPS+JSON; `~54–180 µs` for 3 unbatched REST calls). | **`~30–120 ns`** (`~28 ns` Tier 0 PKU Call-Gate; `<= 120 ns` Tier 1 `Sxp9Ring` busy-poll) | **200x–1,500x** (up to **5,000x** vs 3-call HTTPS+JSON round-trips) | Ring-3 CET/PKU call-gate (`84 cycles`), `Sxp9Ring` SPSC zero-syscall busy-poll, `0` `CR3`/TLB flushes, `PerCoreSlabPool` O(1) cap lookup. | Measure 10,000+ sequential small `Walk+Read+Clunk` RPCs (`x9-bench` `same_host_rpc_latency` for ring path; x17 hardware TSC `rdtscp` for `WRPKRU` trampoline). |
| **M6** | Same-Host SASOS (`same_host_sasos`) | **Multi-MiB Payload / Frame / Asset Handoff (`4 MiB–32 MiB`)** | `~1.5–3.0 ms` for `4 MiB` (`1,446–1,868 MB/s` loopback TCP `read`+`write` + kernel socket copy + BLAKE3 verify). | **`~50–500 ns`** (`0` data bytes copied; `0` per-access re-hash) | **1,000x–5,000x** faster (and `0` copies vs `8–16 MiB` copied) | `PkuArenaRegistry` + `ZeroCopyAssetHandle` (`PKRU` `WD=1` seal, BLAKE3 ETag checked at seal time) + `HugePagePkuFlipper` (`2 MiB` PDE retag). | Measure `handoff_asset` descriptor validation + slice resolution (`x9-bench` `zero_copy_4m_handoff`, verifying full `4 MiB` slice byte-equality outside timed loop) vs HTTP/1.1 `4 MiB` loopback `GET` + BLAKE3. |
| **M7** | Cross-Machine / LAN (`wire_protocol`) | **10 GbE Multiplexed Streaming & CPU/Byte Efficiency** | `1x` (Debian `nginx`/hyper kernel TCP + `sk_buff` copy + TLS + user copy + HTTP/2 TCP HOL risk). | **3x–5x** lower CPU cycles/byte; full line-rate `2.5–10 GbE` saturation without HOL | **3x–5x** CPU efficiency | `sexnet` NIC-to-PKU DMA (`SYS_DMA = 90` + `validate_nic_buffer_for_pku`), `AdaptivePollController` (`BusyPoll`), coalesced doorbells, and per-frame `seq` multiplexing (`0` HOL). | Measure CPU cycles/GiB (`sex-perf` vs Linux `perf stat`), p99 tail lag under mixed 16-stream + bulk load (`x9-bench` `concurrent_16_workers` for multi-worker scaling). |
| **M8** | Same-Host & Cross-Machine (`same_host_sasos` / `wire_protocol`) | **Per-Connection / Per-Session Memory Footprint** | `~40–80 KiB` per active connection (Debian kernel TCP `sk_buff`/recv/send windows + OpenSSL/rustls TLS state + HTTP/2 stream table). | **`~256–512 B`** (`Sxp9Session` + `CapToken` `208 B` + `64-bit` `ReplayWindow` + `CapCacheEntry`) | **80x–300x** leaner | Fixed-size `#[repr(C)]` session metadata, shared `PkuArenaRegistry` / `MembraneRegistry`, zero per-connection heap `Vec` buffers. | Measure `size_of` + resident heap/slab delta across 1,000 concurrent idle/active sessions (`sex-perf` vs `/proc/<pid>/smaps` on Debian). |

---

## 4. R3 — Secondary Integration Examples (Subordinate to Core `x9`)

The mechanisms above are general-purpose OS and protocol primitives. Two domain workloads demonstrate how non-POSIX `x9` outperforms Debian servers in practice.

### 4.1 Example A — Remote Tooling (RustDesk-Class & SexOS `lurk` / `sex-rfb` / `tether`)

#### Current Baseline vs. Target `x9` Mapping
- **Current SexOS Baseline:** `crates/sex-rfb/` + `apps/lurk/src/main.rs` speak legacy VNC/RFB (RFC 6143) over `sex_app::net::TcpStream` with weak DES auth (`security::VNC_AUTH`) and CPU-heavy ZRLE framing.
- **Debian RustDesk / Remote Desktop Baseline:** Captures X11/Wayland compositor surfaces via PipeWire/XShm (`memcpy` out of compositor), encodes/transports audio via PulseAudio/PipeWire daemons, negotiates WebRTC/ICE/DTLS or multi-socket TCP streams, and uses separate SFTP/HTTP channels for clipboard and file transfer.
- **SexOS `x9` Unified Remote Fabric (`apps/tether` + `sexdisplay` + `sexgate-core`):**

| Remote Tooling Plane | Debian / RustDesk Baseline | SexOS `x9` Non-POSIX Integration | Grounded Repo Citations |
| :--- | :--- | :--- | :--- |
| **Screen Capture (Same-Host)** | X11/Wayland IPC + PipeWire buffer copies into encoder process. | `sexdisplay` writes double-buffered `960x540` `4 MiB` `Bank` (`INTERVAL_MS = 66`, seqlock `SEQ`) mapped RO (`CLIENT_SLOT = 264`); `tether` reads directly with `0` IPC pixel copies. | `crates/sex-pdx/src/screen_share.rs` |
| **Display Damage Wire Codec** | Generic video or VNC ZRLE over TCP (head-of-line blocking on packet loss). | `SXRD` (`DISPLAY_MAGIC`) `16x16`/`32x32` (`TileSize`) delta-XOR + RLE RGBA8888 frames wrapped in `SXP9` + `BandwidthGovernor` adaptive throttling. | `next-wave/w13-l1-x9-remote-fabric:apps/tether/src/remote_display.rs` |
| **Input & Control Plane** | TCP or WebRTC data channel competing with bulk frame/file traffic. | `SXIN` (`INPUT_MAGIC`, `24 B` header) scheduled at **QoS Tier 0 (`Input > Audio > Display > RenderOffload`)** inside `X9FabricSession`. | `next-wave/w21-l1-x9-fabric-session:apps/tether/src/fabric_session.rs` |
| **Audio Transport** | PipeWire daemon + Opus/RTP over separate UDP socket. | `XA` (`RTP_LITE_MAGIC`, `16 B` header) IMA-ADPCM 4:1 stereo with adaptive `JitterBuffer` + Packet-Loss Concealment (PLC) at QoS Tier 1. | `next-wave/w13-l1-x9-remote-fabric:apps/tether/src/remote_audio.rs` |
| **Encrypted Tunnel & Auth** | WebRTC DTLS/SRTP + relay auth tokens. | `SXP9`-over-WireGuard (`TUNNEL_MTU = 1280`, ChaCha20 + HMAC-SHA256-128, 64-bit `AntiReplayWindow`) + PQ hybrid `cap://` tokens (`Ed25519 + ML-DSA-87`). | `next-wave/w36-l4-tether-x9-wireguard-pipe`, `wave-b/item3-x9-cap-tokens` |
| **File Transfer & Clipboard** | Separate SFTP/WebRTC chunking + temp files. | `CapFiles` `/share` (`StageOpen`/`StageChunk`/`CommitPath` atomic BLAKE3 verify) + `SXCN` v1 continuity clipboard/DnD multiplexed on the same `SXP9` session. | `crates/sexgate-core/src/x9files.rs`, `apps/tether/src/x9_wireguard_tunnel.rs` |

**Expected Operational Win:** Zero compositor-to-daemon capture copies on SexOS hosts, single-socket 4-tier QoS eliminating input/audio jitter under display/file saturation, and unified `CapToken` path confinement instead of separate VNC/SFTP/WebRTC auth stacks.

### 4.2 Example B — Hosting Three.js & Rust Games on SexOS vs. Debian Servers

#### B.1 Three.js Games & `xmetaspace` (`sexweb-core::x9` + `sex-gl` + `Kaleidoscope` `SXTP`)
- **Debian Baseline:** Runs `nginx` + Node/Rust WebSocket room server behind TLS 1.3; transfers JSON scene/entity ticks over TCP WebSockets (subject to TCP head-of-line blocking), serves `.glb`/`.ktx2`/`.wgsl` via HTTP `ETag`/`304` with `~400–650 B` header overhead, and forces every asset/frame through kernel `sk_buff` copies and browser JS/JSON deserialization.
- **SexOS `x9` Architecture:**
  1. **Content-Addressed Asset Streaming:** `crates/sexweb-core/src/x9.rs` (`PublicSiteNs`) + `sxp-blob` serve `.glb`, `.ktx2`, and `.wgsl` assets via `hash://blake3:` URIs and `CondReadReq` (`Status::NotModified` on `0 B` hit). On same-host SexOS web/game pods (`sexweb` ↔ `kaleidoscope`), `PkuArenaRegistry::register_asset` seals immutable `.glb` buffers once so `kaleidoscope` + `crates/sex-gl/src/gltf_loader_web.rs` (`parse_glb`) parse meshes directly out of the PKU-sealed arena with `0` socket copies.
  2. **Binary `SXP9` Scene/Transform Deltas:** Replaces JSON WebSocket broadcasts (`apps/sexweb/src/main.rs` `RoomHub`) with compact binary `SXP9` `StreamData` (`STREAM_PUSH`) deltas mapped directly into `crates/sex-gl/src/threejs_scene_graph.rs` (`SceneGraph`, `Transform3D`, `InstancedMesh` 80-byte std140 buffers, `PbrLightList`, `compute_csm_splits`).
  3. **Live Tab Teleport & 240 Hz Remote WebGPU Offload (`SXTP` v1):** `apps/kaleidoscope/src/x9_tab_teleport.rs` (`TabTeleportCoordinator`, `RemoteGpuOffloadSession`) migrates active Three.js tabs between SexOS nodes without losing state and offloads heavy rendering to an RTX 3070 (`servers/sexgpu-nv`) node at up to **240 Hz** (`WebGpuOffloadMode::RemoteGpuStream240Hz`) backed by `sex-pdx::dma_lend` and `feat/pdx-gpudirect-and-swapchain` (`VK_SEXOS_surface`), falling back cleanly to `Local` if heartbeat exceeds `500 ms`.

#### B.2 Native Rust Games (`sexport` + `sex-sdl` + `sexgpu-nv`/NVK + `SXMG` v1)
- **Debian Baseline:** Dockerized Rust game server behind Linux bridge NAT/iptables + `epoll` TCP/UDP sockets, HTTP/CDN patch downloads, and stateful player disconnects during server maintenance or node drain.
- **SexOS `x9` Architecture:**
  1. **Immutable Patch & Save Distribution (`sxp-blob` + `sexport`):** `apps/sexport/src/main.rs` fetches immutable game builds and saves (`saves.rs`, `verify.rs`) by `hash://blake3:` chunks (`HashFetch`/`HashChunk`) instead of HTTP tarball polling, mapping verified chunks directly into `sex-sdl` (`crates/sex-sdl/src/lib.rs`) / `sexgpu-nv` buffers.
  2. **Deterministic `SXP9` Tick & Input Rings:** Multiplexes authoritative world state (`StreamData` + `flags::COMPRESSED` LZ4 deltas) and player input (`SXIN` / `Write`) over a single `Noise_IK` or WireGuard-framed `SXP9` connection with zero TCP head-of-line blocking, while `Sxp9Ring` + `AdaptivePollController` (`BusyPoll` during active tick windows) keeps server-side tick dispatch jitter in nanoseconds.
  3. **Zero-Drop `<= 15 ms` Live Game Server Migration (`SXMG` v1):** Using `next-wave/w43-l3-x9-server-migrate` (`crates/sex-hotswap/src/x9_server_migrate.rs`), an active SexOS game server instance migrates across cluster hosts via iterative dirty-page pre-copy (`submit_precopy_round`) and a **`<= 15 ms` (`DEFAULT_MAX_CUTOVER_US = 15_000`)** stop-and-copy cutover, re-binding client `X9ProxyHandle` capabilities mid-match—within a single 60 Hz frame budget (`16.67 ms`)—compared to full disconnect/reconnect cycles on Debian servers.

---

## 5. R4 — Reference Proof-of-Concept (`crates/sex-x9-fast`) & Verification Suite

To ground Sections 2 and 3 in executable, reproducible code on `/Users/xmacbookm5/Projects/Sex`, Deliverable 2 introduces **`crates/sex-x9-fast`** (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` library core + `std` benchmark binary `x9-bench`):

- **`crates/sex-x9-fast/src/ring.rs` (`Sxp9Ring`, `ShmSlotDesc`):** Lock-free SPSC cache-line-aligned (`#[repr(align(64))]`) shared-memory ring (`RING_SLOTS = 256`, `MAX_BATCH = 32`) with bounds-checked arena offsets, monotonic epoch/sequence enforcement, and `push_batch`/`pop_batch`.
- **`crates/sex-x9-fast/src/pku_handoff.rs` (`PkuArenaRegistry`, `validate_frame_for_pku`, `compute_pkru_for_domain`):** In-place 8-byte-aligned `FrameView::parse_and_validate`, `CapToken` domain authorization, strict `WD0 == 1` PKU invariant (rejecting reserved key `0` and keys `> 15`), and O(1) generation-revocable `ZeroCopyAssetHandle` slice resolution (`0` copies, `0` allocations).
- **`crates/sex-x9-fast/src/session.rs` (`X9FastSession`):** Wraps `sxp_ns::Session<N>` with a bounded 64-entry generation-tagged `CapCacheEntry` table (enforcing `path_prefix` confinement on every `Walk` and invalidating on `Attach` or `revoke_epoch`), zero-copy single-frame dispatch (`dispatch_zero_copy`), and backpressure-safe batched ring dispatch (`dispatch_ring_batch`) with non-overlapping per-slot response arena partitioning.
- **`crates/sex-x9-fast/src/http_baseline.rs` & `src/bin/x9_bench.rs` (`x9-bench`):** Fair HTTP/1.1 TCP keep-alive (`TCP_NODELAY`) baseline on `127.0.0.1` paired with `X9` benchmarks emitting both Markdown tables and `--json` records tagged with `"path_scope": "same_host_sasos" | "wire_protocol"` for all 6 workloads (`framing_throughput`, `wire_footprint`, `same_host_rpc_latency`, `zero_copy_4m_handoff`, `concurrent_16_workers`, `sxui_delta_vs_json`).

### 5.1 Canonical Build, Test & Benchmark Reproduction Commands

All commands execute from `/Users/xmacbookm5/Projects/Sex` without touching `Projects/x9`, `ARCHITECTURE.md`, `spec/*.sexspec`, or existing staged renames (host macOS builds pass `--target aarch64-apple-darwin --offline` to override `.cargo/config.toml`'s `x86_64-sex` target):

```bash
# 1. Core library unit tests (M2 gate)
cargo test --manifest-path /Users/xmacbookm5/Projects/Sex/Cargo.toml \
  --target aarch64-apple-darwin -p sex-x9-fast --lib --offline

# 2. Full POC + integration + adversarial tests (M3 gate)
cargo test --manifest-path /Users/xmacbookm5/Projects/Sex/Cargo.toml \
  --target aarch64-apple-darwin -p sex-x9-fast --offline

# 3. Existing Sex x9 crates regression check (must remain 100% green)
cargo test --manifest-path /Users/xmacbookm5/Projects/Sex/Cargo.toml \
  --target aarch64-apple-darwin -p sexweb-core -p sexgate-core --offline

# 4. Reproducible release-mode benchmark suite (Markdown + JSON)
cargo run --manifest-path /Users/xmacbookm5/Projects/Sex/Cargo.toml \
  --release --target aarch64-apple-darwin -p sex-x9-fast --bin x9-bench --offline
cargo run --manifest-path /Users/xmacbookm5/Projects/Sex/Cargo.toml \
  --release --target aarch64-apple-darwin -p sex-x9-fast --bin x9-bench --offline -- --json
```

### 5.2 Repo-Derived Verification Rubric (Acceptance Gates V1–V6)

| Gate | Scope | Pass Condition |
| :--- | :--- | :--- |
| **V1** | Roadmap & Grounding (R1) | Cites verified `Sex` (`master`, `.worktrees/wave-b/*`, `wave-c/*`, `mw2/*`, `next-wave/*`) and `Projects/x9` (`crates/sxp-*`, `docs/*`) paths, hashes, and symbols; Core `x9` primary. |
| **V2** | Quantitative Budgets (R2) | Every M1–M8 row specifies metric, explicit Debian HTTP baseline, target budget, mechanism, and methodology, separating `same_host_sasos` from `wire_protocol`. |
| **V3** | Secondary Examples (R3) | Covers RustDesk-class tooling (`sex-rfb`/`lurk`/`SXRD`/`SXIN`/`XA`/`screen_share::Bank`) and Three.js + Rust games (`sexweb-core`/`threejs_scene_graph`/`SXTP`/`sexport`/`sex-sdl`/`SXMG`) grounded in repo symbols. |
| **V4** | Zero-Copy & Security Invariants (R4) | `sex-x9-fast` tests verify `#![forbid(unsafe_code)]`, zero-copy pointer provenance, `WD0==1` PKU key rejection, unaligned/mismatched/expired/prefix-escaping `CapToken` rejection, `revoke_epoch` invalidation, ring wraparound, and pre-pop backpressure. |
| **V5** | Reproducible Benchmarks (R4) | Two consecutive `x9-bench --json` runs exit `0`, verify payload equality post-measurement, and report `>= 3x` wire/framing gains and `>= 100x`–`~5000x` same-host SASOS gains with `< 20%` variance. |
| **V6** | Non-Regression & Git Hygiene | Existing staged renames (`apps/polyamour -> apps/polymour`), `ARCHITECTURE.md`, `spec/*.sexspec`, and `/Users/xmacbookm5/Projects/x9` remain completely untouched; `sexweb-core` (5/5) and `sexgate-core` (8/8) pass. |
