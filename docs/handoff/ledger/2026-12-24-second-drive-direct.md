# The second drive writes straight into a program's memory (2026-12-24)

Long reads of a file on the second NVMe drive (the x17's 4 TB Samsung, btrfs) no longer pass
through SexDrive's and Files' buffers. `sex-elope` gets its pinned slots filled by that drive the
same way, so its files reach video memory without the CPU copying them.

- `sex_volumes::Volume::extents`: where a file's bytes lie on the disk. btrfs only so far. It ends
  at a hole, a compressed or inline piece, or reserved space; those bytes, and every other
  filesystem, take the ordinary way.
- `BLOCK_SECOND_READ_RUNS` (13): SexDrive reads a run list from the second drive into memory Files
  lent it, 16 commands in flight. The controller still has no write command. Its PRP lists are its
  own page, so a drive that hangs costs the first drive nothing.
- `fs::DIRECT_PLAIN`: a program built from now on says it also takes bytes without block sums, and
  Files answers with the same word. Programs built before never get that answer.
- **Not checked:** btrfs keeps a crc32c per 4 KiB of data, and neither the ordinary nor the direct
  read compares it; only the drive's own error correction covers the bytes. `sex-elope` reports
  them as unsealed. Checking them on the GPU is the next step.
- `elopetest` takes a folder (it picks the largest file below it and never logs a name), and checks
  one long read against short ones before it opens the GPU.

QEMU (`-device intel-iommu`): 64 MiB in 72 ms, 820 ms in short pieces; no DMA fault; the image
unchanged. `scripts/second_drive_direct_gate.py` (CI): a file in 300 pieces that Linux wrote.
`tests/volumes_btrfs.rs` compares every extent with the bytes, compressed and holey files included.
