## 2026-12-18 Bobbin's first run on the RTX 3070 (`run bobbinrun`)

- New program `apps/bobbinrun` (iso_root/programs/bobbinrun). On the x17 it compiles
  Bobbin's `vector_add` SPIR-V sample in the program itself (no_std + talc over a 512 KiB
  static arena; the compile allocates about 128 KiB on the host), then runs it on the RTX
  through the NVK v3 service exactly as `nvkpin` does: Open, a compute queue and a
  bind context, one 16-page loan offered, pinned and bound at the service's bind
  window (0x700000), EXEC, SEAL, WaitPoint.
- Pass `cpu`: the CPU writes the machine code, Satin root table and QMD into the
  loan; the push is Satin's compute setup, SEND_PCAS and a report semaphore.
  Proves Bobbin's sm_86 code on hardware.
- Pass `satin`: Satin's full dispatch (code, root and QMD uploaded inline from the
  push, `dispatch::upload_program` + `dispatch::record`) into fresh slots and a
  second output buffer. Proves Satin's push path on hardware.
- Each pass checks all 1024 output words (1000 sums, 24 untouched) and its fence.
- Guesses named: no shader-local memory is set up beyond a mapped window with
  per-TPC size 0 (Bobbin never spills); MAX_SM_COUNT 40 (x17 facts: 20 TPCs).
- x17: PASSED on v466 and v469 (both passes 1000/1000, lost=0); check scripts/x17/checks/pr-1512.toml.
