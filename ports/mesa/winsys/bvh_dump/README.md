# bvh_dump: acceleration-structure byte dumps for BVH format study

This program builds 12 BLAS and 5 TLAS for tiny known scenes:
- triangles: opaque, non-opaque and no-dup-any-hit variants; distinct
  coordinates; shifted +x; fast-build+compaction; an indexed quad; 8 in
  a line; 2 geometries;
- AABBs: one, one distinct non-opaque, 4 in a line;
- instances: identity; transform+custom index+mask+SBT offset; all 4
  instance flags; mixed tri+AABB; 17 instances (crosses a 16-instance
  page).

For each structure it writes:
- `<name>.raw`: the AS backing VkBuffer, copied with vkCmdCopyBuffer
  (zero-filled before the build);
- `<name>.ser`: vkCmdCopyAccelerationStructureToMemoryKHR (SERIALIZE)
  output;
- `manifest.json`: the device and driver identity, each scene's inputs,
  sizes, and the AS, buffer and input device addresses (for relocating
  pointers found in the dumps).

**The NVIDIA dumps are study only. Keep them private and never commit
them, and never put them in a GPL repo.**

    make && ./bvh_dump out_dir          # BVH_DUMP_DEVICE=<n> picks a GPU
    VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json ./bvh_dump /tmp/lvp  # smoke test

Exit codes: 0 ok, 10 no device, 11 no VK_KHR_acceleration_structure,
2 a Vulkan call failed, 3 an I/O error.

Lavapipe check (Mesa 25.2.8): all 17 structures were written. Each
`.ser` holds its `.raw` after a 56-byte header (+8 bytes per instance
handle), and the serialized/deserialized sizes match the query results.

On the target machine, run it under the proprietary driver, then tar the
output folder and copy it off privately.
