# NVK service contract v3

Draft from the Mesa NVK port for the GPU service owner to review and apply as the contract. Design and reasons: `ports/mesa/NVK_SERVICE_DESIGN.md` on the port branch. Code: `src/nvk_v3.rs` (calls), `src/nvk_ring.rs` (ring and status pages). C mirrors: `ports/mesa/winsys/sexos_nvk_wire.h` and `sexos_nvk_ring.h`, kept equal by `ports/mesa/check_wire.py`.

## Calls

Opcode `0x4e565303` to the caller's granted GPU endpoint. `arg0 = (3 << 32) | method`, two argument words, one reply word. A reply at or above `u64::MAX - 15` is an error with the v2 values (Invalid −1, Unsupported −2, Busy −3, Lost −4, Stale −5, Denied −6, counted from `u64::MAX`).

| Method | arg1 | arg2 | Reply |
| --- | --- | --- | --- |
| 1 Open | 0 | 0 | Session epoch, 1 to 2^48 − 1. One GPU address space per program. Busy: GPU asleep or held by another program. |
| 2 Close | epoch | 0 | 0. Ends every context and pin of the session. |
| 3 CtxCreate | epoch | engine mask | Context token (epoch-tagged, as v2). The ring and status pages are lent before the reply. |
| 4 CtxPage | token | 0 ring, 1 status | Address in the caller of that lent page. |
| 5 CtxDestroy | token | 0 | 0. The caller made the context idle first; the pages are taken back. |
| 6 Kick | token | 0 | 0. Sent only when the status page read `awake == 0` after the tail was published. |
| 7 WaitPoint | token | point | Held reply: 0 once `completed >= point`; 1 after the service's own bound (the caller re-checks its deadline and asks again); Lost. |
| 8 MemPin | epoch | (address >> 12) << 16 \| pages | Object handle, 1 to 2^62 − 1. Takes the caller's kernel offer at that address (offer names PD53 as lender, read and write), at most 4,096 pages. |
| 9 MemUnpin | epoch | handle | 0, or Busy while the GPU may still use the object. |
| 10 Timestamp | epoch | 0 | GPU time in nanoseconds. |

Engine mask bits are Mesa's: copy 1, 2D 2, 3D 4, M2MF 8, compute 16, bind 32. NVK asks for one context with copy, 3D and compute (0x15), one with copy only (uploads) and one bind context.

The ring page is lent read and write, the status page read-only, by `app_lifecycle::lend` from PD53 to the watched caller. A session therefore needs two loans per context plus none for memory (pins are the caller's own pages lent the other way through the IOMMU self-loan).

## Ring records

64 bytes: `op: u32, flags: u32, w: [u64; 7]`. The service copies a record once, checks its shape with `Record::request`, then checks ranges and ownership.

| Op | flags | Words |
| --- | --- | --- |
| 1 Exec | bit 0: no prefetch | w0 GPU address, w1 bytes (multiple of 4, below 2^23) |
| 2 Bind | PTE kind | w0 GPU address, w1 object handle, w2 offset in the object, w3 bytes |
| 3 Unbind | 0 | w0 GPU address, w3 bytes |
| 4 Sparse | bit 0: on | w0 GPU address, w3 bytes |
| 5 Wait | 0 | w0 context id (status page `context`), w1 point |
| 6 Seal | 0 | w0 this context's next point |

Bind, Unbind and Sparse addresses and sizes are multiples of 4,096. Rules agreed on 2026-12-05: one completion counter per context; batches end in Seal; the service appends its own semaphore release after the batch and raises `completed` only from that; Wait on a point the other context has not consumed yet makes the service drain that context's ring first and refuse only if the point is still unsealed; any refused record loses the context (`lost = 3`).

## Device facts

Through DEVICE_INFO_V2 at the session epoch. NVK also needs the GPU address ranges, proposed as new selectors in units of 4,096 bytes: 13 usable range start, 14 usable range end, 15 capture/replay range start, 16 capture/replay range end (today `0x1_2000_0000` to `1 << 38` and `1 << 38` to `1 << 39`). The device name is not on the wire: the port names the GPU from its PCI device id.
