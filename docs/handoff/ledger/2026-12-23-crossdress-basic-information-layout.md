# Crossdress: basic system information had its fields one place too far (2026-12-23)

vkQuake stopped 15 ms after its start on the x17 (and on the test host) with a write
through a null pointer: its allocator (mimalloc) failed its first allocation without
asking the system for memory.

Cause: `NtQuerySystemInformation(SystemBasicInformation)` wrote PageSize at offset 12
instead of 8 and the allocation granularity at 28 instead of 24. Programs read 15,625
as the page size. It showed only after the processor information class was answered
(added for DevilutionX): before that Wine's GetSystemInfo failed as a whole and
programs kept their defaults. mimalloc rounds sizes with the page size as a power of
two and got zero.

- `crates/sex-crossdress/src/nt.rs`: the layout Wine's ntdll expects (unknown,
  KeMaximumIncrement, PageSize, three page numbers, then pointer-sized
  AllocationGranularity at 24).
- Test host: vkQuake draws again (16 presents, 47,571 Vulkan calls in 120 s).

## vkQuake on the x17 after that: no frames

It started but only asked for the surface's capabilities, 200 times a second: it makes
no swap chain while the surface's size differs from the size it believes its window
has. The host window had its final size only after the game's window was made, and
the size change was noticed in `CreateWindowExW` of a second window, which stored the
new size without telling the first window. `user32.c`: window creation now goes
through `follow_display()` too, so existing top-level windows are resized and told.
Test host (`CROSSDRESS_TEST_DISPLAY_ASKS=6`, 624x358 then 850x511): 0 presents before,
9 in 120 s after.
