# sex-crossdress-vk: Vulkan for Windows programs in a Crossdress cell

A Windows program (a game, DXVK, VKD3D) calls Vulkan through `vulkan-1.dll`. In a
Crossdress cell that DLL is ours (`guest/`): each function stores its arguments in
8-byte slots and makes one call to the host. The host side (`src/lib.rs`, `Bridge`)
copies the structures out of the cell, replaces every guest pointer with a host pointer
to a copy, calls the real driver (Mesa NVK through `libvulkan_nouveau.a` on SexOS) and
copies the results back.

Nothing is written by hand per command. `gen/make_vk_thunks.py` reads Khronos `vk.xml`
and writes:

- `src/tables.rs`: per structure its size, sType and pointers; per command what each
  argument is; the extensions the bridge can carry completely;
- `guest/vulkan_stubs.c` and `.def`: the guest functions and exports.

Regenerate after a Mesa update (the Mesa tree gives `vk.xml` and the headers):

    python3 gen/make_vk_thunks.py $MESA/src/vulkan/registry/vk.xml --report \
        --rust src/tables.rs --guest guest/vulkan_stubs.c
    bash gen/check.sh $MESA

`gen/check.sh` fails when the checked-in files are stale, and compiles about 2,000
static assertions that the sizes and offsets the generator computed are the C
compiler's, for Linux and for Windows x64.

## Tests

- `tests/lavapipe.rs`: the guest sources compiled for the test host; every pointer the
  test program gives Vulkan is offset to a wild address first, so a pointer the bridge
  does not translate crashes the test.
- `tests/cell.rs`: `guest/test/vk_triangle.c` built as a real Windows program
  (`guest/test/build.sh`, clang + lld-link), run in a Crossdress cell on the native
  test vCPU, drawing with the host's driver.

Both need a C compiler, Vulkan headers and a Vulkan driver (Mesa lavapipe:
`apt install libvulkan-dev mesa-vulkan-drivers`); without them they print SKIP.
`CROSSDRESS_VK_REQUIRE=1` (CI, `.github/workflows/mesa-nvk.yml`) makes a skip a failure.

## Not there yet

- The program that runs the cell on SexOS (`apps/crossdress`) does not hand
  `VULKAN_CALLBACK` to the bridge yet, and `vulkan-1.dll` is not built as a DLL yet
  (the test links the same objects into the program).
- One VM exit per Vulkan call. Recording `vkCmd*` calls in the guest and replaying a
  command buffer in one exit is the planned fix before frame-time proofs.
- One thread. A second guest thread calling Vulkan needs the cell's threads first.
- Unsupported, and therefore hidden from programs: allocation and debug callbacks,
  acceleration structure builds from host memory, descriptor buffers, host image copy
  (`--report` lists every command and structure with the reason).
