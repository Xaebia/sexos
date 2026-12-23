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
