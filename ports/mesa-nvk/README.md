# Native NVK discovery transport

Build from this directory with `make check` (Clang, llvm-ar and a host C
compiler). The static archive contains freestanding x86-64 SexOS objects.
The host test executes the message decoders and physical-device eligibility gate.

A native domain holding a route to PD53 calls
`sexos_nvk_request_identity(endpoint_slot)`. The return value is the kernel
enqueue status. Following successful enqueue, its normal inbox dispatcher
passes the reply message type, kernel-stamped sender PD and arg0 to
`sexos_nvk_read_identity`. Serialize PD53 requests on this inbox because
the reply ABI has one word and lacks a request ID. The boot policy currently
grants Spindle this route. A future direct-linked NVK harness needs an explicit
route grant. Do not pass the service's PCI or DMA lease to the harness.

Version one captures the PCI vendor, product, bus and devfn from the service
lease and the chipset from the accepted BOOT0 reading. It describes the
service's startup observations, even when later firmware initialization fails.
Zero means the service has no observation and all ones means refusal.
A service restart needs a fresh query.

The version-one capability query uses opcode `0x4e564902`, arguments
`(1, selector, 0)`, and one reply word. Selectors 0 through 6 return,
respectively, protocol version, service lifetime token, engine-class bits,
sync bits, accessible VRAM bytes, accessible host bytes, and VA width in bits.
Successful replies put `0x4b` in bits 63:56, selector in bits 55:48 and a
48-bit value. Zero is unavailable; all ones is refusal. Send one query at a
time, keep the request selector with its pending inbox state, and reject a
different selector or sender. Sample the token before and after the remaining
queries and discard the snapshot if it changes. The token is a service
lifetime marker from the monotonic tick counter, not a durable hardware ID.

Today PD53 reports version and token, with zero for engine, sync, heap and VA
capabilities. Its diagnostic allocations and channels do not yet constitute a
native NVK backend. `sexos_nvk_discovery_ready` therefore returns false for
the real service. The Mesa 25.0.3 instance discovery callback should call it
before constructing an `nvk_physical_device`; a false result contributes zero
physical devices. When backend operations exist, each advertised bit and limit
must be backed by allocation, submit and synchronization tests before PD53
publishes it. A true result is only a construction prerequisite; Mesa still
must initialize nvkmd, sync types, memory properties and headless WSI.

For Mesa 25.0.3, consume this archive from the native instance enumeration
path preceding nvkmd physical-device construction. An observed candidate
still requires engine classes, topology, accessible heaps, synchronization
and service generation before advertising a Vulkan physical device. The
archive exports no ICD entry points. A target integration test needs a domain
with a PD53 route: query identity, capability selectors 0..6 and token again
through its normal inbox; compare PCI/BOOT0 with service receipts, require
zero engine/sync/heap/VA today, and verify that the discovery gate refuses a
physical device. This target test has not been run. The host test uses
synthetic reply words and cannot establish target IPC or enumeration.

Source map: [Khronos loader/driver discovery and ICD negotiation](https://github.com/KhronosGroup/Vulkan-Loader/blob/main/docs/LoaderDriverInterface.md),
[Mesa 25.0.3 NVK instance discovery](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.0.3/src/nouveau/vulkan/nvk_instance.c),
and [Mesa NVK physical-device construction](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.0.3/src/nouveau/vulkan/nvk_physical_device.c).
