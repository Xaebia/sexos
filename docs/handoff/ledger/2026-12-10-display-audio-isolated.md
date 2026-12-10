# 2026-12-10: HDMI audio of a discrete GPU, isolated beside the GPU driver

- Kernel: display audio whose function 0 is held by another driver
  (`sex_pcipm::handover::audio_isolated`, the hand-over table says who) is leased to Bell
  with its own DMA pool (`pci_command::SLOT_DISPLAY_HDA_DMA` 31, region 0x4301, 256 KiB)
  and its own IOMMU domain that maps only that pool (`[iommu.domain.isolated]`, nothing
  can be lent into it). Bus mastering is checked against that pool. The function is
  enrolled in the GPU's power group like any lease behind it, so it parks and powers off
  with the card. Radeon display audio (A14) keeps the plain path, unchanged.
- Bell: GA104 HDMI route and follow-the-TV from the x17 tree (proven v343/v369: video +
  sound on the LG TV). New: on route close Bell releases the lease and reports
  `CTL_DGPU_USE` audio streams (kind 2) 1/0, so the broker never cuts the card
  mid-playback.
- ABI: new power right `sex_pdx::power::AUDIO_USE` (64): only `CTL_DGPU_USE` with kind 2
  (`power::audio_use`, host test). Bell gets it (not PROFILE) when the GPU service runs.
- Fail closed: `iommu::isolate` refuses (table full, or firmware reserved memory names
  the device, `sex_iommu::isolatable`) and the function is then not leased
  (`reason=isolate`); a requester whose pool or table is missing stays without a context
  entry (`blocked=1`), and `requester()` never re-attaches it to the service domain.
- Order: `owner_of` needs function 0 enrolled before function 1 is seen (display audio is
  leased last); with `gpu` absent or no GPU service it stays unleased as before.
- Before merge (kernel thread's conditions): x17 proof that HDMI audio plays, that the
  GPU driver restarts with audio open, and a live switch with audio open.
