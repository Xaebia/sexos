# smoltcp 0.14.0: independent discovery clocks

Source: the official crates.io `smoltcp` 0.14.0 archive, exactly the version
already selected by SexOS's lockfile. Archive SHA-256:
`b6f8b28ad56c6e35524a37dd492af5d1a47e31e1a4d175cd12f89c075f01980f`.
The original 0BSD license is retained in `LICENSE-0BSD.txt`. No Cargo registry
files were modified. The workspace selects this copy with a local Cargo patch.

Upstream uses one neighbor-discovery silence timestamp for IPv4 and IPv6.
Socket egress uses insertion order. A fixed IPv4 socket waiting for an absent
gateway can send ARP at each one-second boundary before a newer IPv6 socket
gets to request its neighbor; the IPv6 connection then never sends its SYN.

The local patch changes only `src/iface/neighbor.rs` and its one production
caller in `src/iface/interface/mod.rs`. Two fixed timestamps retain the existing
one-second discovery limit independently for each IP family. Cached neighbors
still bypass discovery throttling. The additional timestamp uses eight bytes,
allocates nothing, changes no socket state or handles, and keeps unanswered
IPv4 work alive. At most one discovery per family per second is permitted.
This addresses cross-family progress, not arbitrary same-family scheduling.

The production Engine regression in `crates/sex-net/src/tests.rs` fails against
the unmodified locked crate and passes with this patch. Upstream neighbor-cache
tests additionally exercise the unchanged expiry/cache behavior and independent
family clocks. Actual guest validation uses the unchanged IPv6-only peer/gate.

## Unrolled 64-byte `u64` RFC 1071 checksum (`src/wire/ip.rs`)

Upstream `wire::ip::checksum::data` loops 4 bytes per iteration (`as_chunks::<4>()`
with two `u16::from_ne_bytes` loads into a `u32` accumulator). Because SexOS's
`servers/sexnet` targets `x86_64-sex.json` (`-mmx,-sse,-sse2,+soft-float`), LLVM
cannot auto-vectorize that loop, emitting 76 instructions per 64 bytes (~375 loop
iterations and 750 `u16` loads per 1,500-byte Ethernet frame), and the `u32`
accumulator overflows past 131,072 bytes of `0xff`.

The local patch updates `checksum::data` in `src/wire/ip.rs` with safe, `#![no_std]`
arithmetic (`0 unsafe`):

- On `x86_64-sex.json` and all non-NEON targets (`data_u64_unrolled`), 64-byte
  chunks (`as_chunks::<64>()`) are summed across two independent 4-word `u64`
  `carrying_add` chains with deferred carry counters (`13` scalar GPR instructions
  per 64 bytes, zero callee-saved spills, overflow-proof up to `isize::MAX`),
  followed by binary-halving straight-line tail loads (`32 -> 16 -> 8 -> 4 -> 2 -> 1`
  bytes) that also speed up 20-byte IPv4 headers.
- On NEON-enabled host targets (`data_neon_u16`), plain 2-byte chunks inside
  64 KiB overflow-guarded blocks avoid `ld2.8h` deinterleaving while sharing the
  same `< 64`-byte fast path.
- Both paths are endian-agnostic (native-endian folding + final `u16::to_be`)
  and verified bit-exact in `wire::ip::test::checksum_data_*` across lengths
  `0..=2050`, alignments `0..=63`, RFC 1071 vectors, all-`0x00`, all-`0xFF` up to
  200,000 bytes, carry-stress boundaries, single-bit flips, and random 64 KiB
  buffers.
