# 2026-12-07 — Lean SexOS (`sexnet` Slice 1): Unify DNS Wire Encoding & Parsing onto `sex-net::dns_wire`

## Summary
First consolidation slice (≤ 500 lines) for the `servers/sexnet` legacy network stack row in `docs/plans/lean-sexos.md`.

Replaced the duplicate hand-rolled RFC 1035 DNS query builder and response parser in `servers/sexnet/src/main.rs` with calls to the shared, thoroughly tested `sex_net::dns_wire` module (already a direct dependency of `servers/sexnet`):

1. `build_dns_query_frame_source3` — now delegates DNS wire query encoding to `sex_net::dns_wire::query_name(SEXNET_DNS_TXID, SEXNET_DNS_EXAMPLE_WIRE, &mut dns_buf)` while keeping the exact Ethernet/IPv4/UDP header framing, checksums, and volatile DMA write semantics.
2. `dns_source3_try_parse_and_cache` — validates Ethernet/IPv4/UDP framing, copies the bounded ≤ 512-byte DNS datagram out of volatile DMA memory into a stack buffer, and delegates RFC 1035 response parsing, compression-pointer bounds/loop checks, CNAME chain resolution, and TTL validation to `sex_net::dns_wire::parse_name(SEXNET_DNS_TXID, SEXNET_DNS_EXAMPLE_WIRE, &dns[..dns_len])`.

## Invariants Preserved
- Exact wire query bytes for `SEXNET_DNS_TXID` (`0x1337`) and `example.com` (`SEXNET_DNS_EXAMPLE_WIRE`).
- All `[sexnet.dns.source3.*]` and `[sexnet.dns.malformed.reject]` serial proof markers and `DNS_A_CACHE_*` updates preserved.
- Zero new crates or dependencies added (`sex-net` was already a direct dependency of `servers/sexnet`).
- Zero comments deleted; error handling and bounds checks preserved (and hardened by `sex_net::dns_wire`'s whole-packet RFC 1035 validation).

## Measurement (`rustfmt` code lines, comments & tests excluded)
- `servers/sexnet/src/main.rs`: `9,190` → `8,999` (**-191 `rustfmt` code lines**; `-173` raw code lines; `58` insertions / `232` deletions; `285` comment lines unchanged).

## Verification
- `cargo test -p sex-net --lib`: **100 passed, 0 failed** (including all `dns_wire::tests::*` compression, truncation, CNAME, and malformed-packet tests).
- `cargo check -p sexnet --target x86_64-sex.json -Z build-std=core,alloc -Z build-std-features=compiler-builtins-mem`: **passed** (0 errors, 0 new warnings).
- `x17` check added in `scripts/x17/checks/pr-1288.toml` covering DHCP (`net`), DNS + HTTPS fetch (`fetch https://example.com/`), and tether staying up (`shot` + `crashes`).
