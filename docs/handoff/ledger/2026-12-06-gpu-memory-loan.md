# A driver lends a program's memory to its own devices (GPU memory loan)

Date: 2026-12-06. Asked by the Mesa NVK port and the RTX driver thread
(`/mnt/project-files/gpu/nvk/KERNEL_ASK_GPU_PINS.md`); shape agreed with both.

ABI (`sex_pdx::dma_lend`, syscall 90, named changes):

- `OP_OFFER` takes two more arguments: r10 = the one service that may lend the range,
  r8 = what its devices may do (`DEVICE_READ|DEVICE_WRITE`). Both 0 is the old meaning
  (Files, one direct read, device-write, used up by one loan), so Files and programs
  built before this keep working. One offer stands per program and lender; 0 bytes
  withdraws it.
- New `OP_LEND_SELF = 6`: a service listed in `LARGE_PDS` (the GPU service) lends the
  front of a client's offer to its OWN IOMMU domain, at most `SELF_STEP` (16 MiB) per
  call, with no more access than offered. The rest of the offer stays until taken,
  withdrawn or the run ends. The caller must watch the client's run. `OP_RETURN` ends
  the loan.
- `LARGE_WINDOW_BYTES` (4 GiB), `LARGE_LOANS` (1,024), `CLIENT_BYTES` (2 GiB of one
  program per lender). Files keeps 128 MiB and 64 loans.

Kernel (`iommu.rs`): a flagged service's domain gets a second window, placed above
4 GiB, with its tables prepared at BOOT like every other IOMMU table (about 8 MiB, only
when that service has a device behind an IOMMU, so a boot without the GPU service pays
nothing). `lend_client` serves both ops. Consent rules live in
`crates/sex-iommu/src/offer.rs` with host tests.

Unchanged rules the GPU service relies on: only pages `grow` gave the live run qualify
(`app_resources::heap_frames`, which refuses pages Denim holds); a lent page is not
sealed as code or handed to Denim (`vmx::lent` / `iommu::client_lent`); when the run
ends (`retire` -> `vmx::revoke` -> `iommu::end_client`) the device addresses point at a
spare page, device-write only, until the lender returns the loan.

Bug fixed on the way: that spare page was taken on first use, but IOMMU table frames
can only be taken at BOOT, so it was never there: a run that ended with a direct read in
flight kept its frames mapped for the drive while `retire` freed them. The page is now
taken and zeroed at BOOT.

Known cost: `client_lent` scans a client's loan frames (up to 4,096 per loan); only
programs with loans pay it. Kernel 30,919 to 31,019; budget file +100.

Not yet proven: no machine run. Needs an x17 boot with the RTX driver (`boot once
nvidia`): `[iommu.domain.large]` line, one lend, exit of the client, give-back.
