# Crossdress: memory lent again keeps its guest address

Doom (Woof on VKD3D) stopped by itself after 77 s on the x17, twice at frame 27,6xx:
`vkd3d_memory_allocation_init: Failed to map memory, vr -5`, then 0xc0000005, with the
program's memory growing by about 44 KB a frame. Found by the RTX thread.

`Cell::lend` gave memory that was lent before its old guest-physical address but a
new guest address every time. A buffer of about 20 MiB mapped anew for every frame so
needed new page tables for every frame, until the cell's RAM was used up and the map
was refused.

A loan taken back now remembers its guest address too, and the same memory lent again
gets it back if the program was given nothing there in the meantime; its page tables
exist already. The address of a loan the list forgets (4,096 entries) goes to a later
loan of the same size.

Test: `lending_the_same_memory_over_and_over_uses_no_more_of_the_cells_ram`.
