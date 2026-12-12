# 2026-12-10: VT-d fault counts for a driver (dma_lend op 7)

- `sex_pdx::dma_lend::OP_VTD_FAULT_COUNTS` (7; 6 is OP_LEND_SELF from #1169): an active
  Intel VT-d domain's id, faults drained so far, how many were blocked reads of device
  address 0 (`sex_iommu::vtd::is_page_zero_read`), and the overflow epoch of the units
  translating the caller's devices. `VTD_DRAIN_AND_CHECK` drains first and refuses while
  a loan is out (`VTD_ACTIVE_LOANS`) or a record is still pending (`VTD_PENDING`).
- Users: sexgpu-nv's VT-d guard (release and diagnostics stop on any fault that is not
  a classified page-zero read). From the x17 driver branch; found the FBHUB flush reading
  address 0 in dgpu-release-run1, clean in dgpu-release-run2 (v372).
- Quiescent = no small-window loan out; large-window program loans (OP_LEND_SELF) do not
  count, on purpose: they live as long as a GPU context (agreed with the kernel thread).
