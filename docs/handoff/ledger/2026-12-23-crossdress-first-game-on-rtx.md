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

DevilutionX on the x17 (v617): draws and opens sound, at 1.5 frames a second, with a
new swap chain for every frame. The game asked for a 624x358 window while the host's
window (and so the Vulkan surface) was 850x511, and DXVK's Direct3D 9 rebuilds the
swap chain when it is not the size of the window. The cell's user32 now makes a
top-level window as large as the host's window, whatever the program asks for, and
asks the host for that size again at each such call. On the test host: 101 shown
frames in 120 s with 4 swap chains.

Seen and left for later: the x17 counted 58 million time slices in 44 s for that run,
so a thread of the host waits without sleeping somewhere.

x17 rerun (db5ef93f4): Woof no longer slows down (loans stay at 4), 98 to 131 frames a
second. The cost line shows one allocate and one free per frame taking 5.4 ms of a
7.5 ms frame: each is a bind or unbind call to the GPU service and waits for it. The
NVK back end now keeps up to eight freed system-memory objects (16 MiB each at most)
whole, with their GPU address still bound, and hands one back, zeroed, to the next
allocation of the same size and kind (ports/mesa/winsys/nvkmd_sexos.c).

Two more lines: `[crossdress.vk.spike]` for a frame over 20 ms (time inside Vulkan,
calls, longest call) and `[crossdress.vk.swapchain]` for each new swap chain (size
asked, window size, what the last acquire and present answered). DevilutionX still
built a swap chain per frame on the x17 after the window fix; the second line is to
find out why.
