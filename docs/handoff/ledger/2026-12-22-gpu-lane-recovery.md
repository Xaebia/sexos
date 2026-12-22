# GPU lanes: replace a dead channel in place

- When GSP-RM reports Xid 13 on a program lane, sexgpu-nv resets and clears the channel, frees its RM
  tree, and opens a new channel on the same slot. This was a lab build; it is now the normal path.
  The retry after the reset is gone: on the x17 it never completed, only the rebuild worked.
- A lane reserves its VRAM and DMA once and reuses them, so rebuilds take no more memory. The old
  code ran out of DMA after 44 rebuilds on the x17.
- The dead lane's clients get their lent pages back, see `lost` in their status page, and must open
  again. Before, a rebuild dropped those loans while they were still active.
- A fault notice belongs to its lane. Other lanes do not see it; a global notice still stops all.
- `nvk-v3-multilane` (off) adds a second lane. New programs take the lane with the fewest clients,
  and one lane still serves several programs.
- Replaces drafts #1658, #1664, #1665, #1666 and #1667.
- Checked: `scripts/gpu_lane_host_gate.sh` (241 host tests, three builds compile). Not run on the x17:
  a crash followed by a good run, 64 rebuilds in a row, and two lanes at once.
