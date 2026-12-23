# Crossdress: first Windows game on the RTX, and why it felt slow

x17 image v616, fork commit 079b7a53d: Woof with Freedoom (Direct3D 12, VKD3D-Proton)
ran for minutes on the RTX 3070 at 104 to 116 shown frames a second, average 9 ms,
worst 28 ms, none over 33 ms. Andreas, watching: "ran well but slow".

Found by reading, not yet measured on the x17:

- `apps/crossdress-vk` kept a list of every loan it ever gave the VM and searched it
  for every loan on every Vulkan call. A game that maps a buffer each frame makes the
  list grow without end, so the run got slower the longer it went. It now keeps one
  high-water mark.
- Memory mapped again got a new guest-physical address and a new kernel loan each
  time. `Cell::lend` now gives memory lent before the address it had (the guest's own
  mapping is still removed at unmap), so the VM needs nothing new.
- The driver's memory heap gave an empty 16 MiB slab back at once, so a program at the
  edge of a full slab pinned and unpinned 16 MiB per allocation. One empty slab is now
  kept as a spare (ports/mesa/winsys/sexos_nvk_mem.c).
- New line once a second, `[crossdress.vk.cost] calls= vk_us= top=name:count/total_us/max_us,...
  lends= lend_pages= lend_us=`, to see where the host's time goes.
