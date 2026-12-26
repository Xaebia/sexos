# Display: full-screen programs drawn by one GPU copy (2026-12-23)

`paint_fullscreen` used to copy every pixel of the program's page into the frame on
the CPU (about 33 MB per 4K frame). With the Organza link proven (3 checked windowed
frames), `organza_out::fullscreen` instead sends one piece covering the frame: the
program's page, or its Vulkan swapchain image straight from GPU memory, stretched to
the screen when sizes differ. Any refusal falls back to the CPU copy.
`[display.organza]` gains `full=`. Unproven until the x17 run.
