# 2026-12-07 — Lean SexOS (`sexnet` Slice 3): Unify Hand-Rolled TCP/IPv4/Ethernet Framing onto `sex-net::frame` (`smoltcp::wire`)

## Summary
Third consolidation slice (≤ 500 raw lines touched in `servers/sexnet/src/main.rs`, stacked on `lean/sexnet-slice2` / draft PR #1290) for the `servers/sexnet` legacy network stack row in `docs/plans/lean-sexos.md`.

Replaced three of the four duplicated hand-rolled Ethernet + IPv4 + TCP + checksum frame builders in `servers/sexnet/src/main.rs` with a shared `sex_net::frame::build_ipv4_tcp_frame` helper backed directly by `smoltcp::wire::{EthernetFrame, Ipv4Packet, TcpPacket}`:

1. `crates/sex-net/src/frame.rs` (exported as `sex_net::frame`):
   - `Ipv4TcpFrame` + `build_ipv4_tcp_frame(spec, out) -> Option<(usize, u16)>` using `smoltcp::wire` header setters and `fill_checksum()` for both IPv4 and TCP (including pseudo-header + odd-length payloads), zero-padded to `MIN_ETHERNET_FRAME` (60 bytes).
   - 2 unit tests verifying `EthernetFrame::new_checked`, `Ipv4Packet::new_checked`, `TcpPacket::new_checked`, IPv4 + TCP checksum verification, 60-byte padding, odd-length PSH+ACK payloads, and capacity rejection.
2. `servers/sexnet/src/main.rs`:
   - Added `write_tcp_frame_volatile` delegating to `sex_net::frame::build_ipv4_tcp_frame` and writing the resulting bytes via `write_volatile` into TX DMA memory.
   - Replaced hand-rolled Ethernet + IPv4 + IPv4 checksum + TCP + TCP pseudo-header checksum + padding in:
     - Phase G TCP SYN TX (~144 raw lines removed),
     - Phase G TCP ACK TX (~130 raw lines removed),
     - Phase M multi-fetch PSH+ACK HTTP GET TX (~114 raw lines removed; also fixes a latent missing-`<< 8` bug in the old hand-rolled pseudo-header checksum).

## Invariants Preserved
- Exact Ethernet/IPv4/TCP wire layout, 60-byte minimum frame padding, and volatile DMA write semantics preserved.
- All `[sexnet.tcp.syn.*]`, `[sexnet.ipv4.tx.tcp_syn.build]`, and `[sexnet.tcp.ack.*]` serial proof markers preserved verbatim.
- Zero new crates or dependencies added (`sex-net` and `smoltcp` were already direct dependencies).
- Self-wait `timed` pin refreshed via `scripts/self_wait_pin.py` (`python3 scripts/self_wait_pin.py check` passes).

## Measurement (`rustfmt` code lines, comments & tests excluded)
- `servers/sexnet/src/main.rs`: `8,885` → `8,023` (**-862** `rustfmt` code lines)
- `crates/sex-net/src/lib.rs`: `1,929` → `1,930` (`+1`)
- `crates/sex-net/src/frame.rs`: `0` → `66` (`+66`, plus `72` unit test lines excluded)
- **Net total:** `10,814` → `10,019` (**-795 `rustfmt` code lines**; `-1,022` cumulative across slices 1–3).

## Verification
- `cargo test -p sex-net --lib`: **102 passed, 0 failed** (100 existing + 2 new `frame::tests::*`).
- `cargo check -p sexnet --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem` (both default and `SEXOS_SEXNET_PROOF_PROFILE=1`): **passed** (0 errors; warnings reduced 23 → 21).
- `python3 scripts/self_wait_pin.py check`: **passed** (`every self-wait pin matches the tree`).
- `x17` check added in `scripts/x17/checks/pr-1292.toml` covering DHCP (`net`), DNS + HTTPS fetch (`fetch https://example.com/`), and tether staying up (`shot` + `crashes`).
