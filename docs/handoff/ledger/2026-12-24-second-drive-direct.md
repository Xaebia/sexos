# The second drive writes straight into a program's memory (2026-12-24)

Long reads of a file on the second NVMe drive (the x17's 4 TB Samsung, btrfs) no longer pass
through SexDrive's and Files' buffers. `sex-elope` gets its pinned slots filled by that drive the
same way, so its files reach video memory without the CPU copying them.

- `sex_volumes::Volume::extents`: where a file's bytes lie on the disk. btrfs only so far. It ends
  at a hole, a compressed or inline piece, or reserved space; those bytes, and every other
  filesystem, take the ordinary way.
- `BLOCK_SECOND_READ_RUNS` (13): SexDrive reads a run list from the second drive into memory Files
  lent it, 16 commands in flight. The controller still has no write command. Its PRP lists are its
  own page.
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

**x17, image v646:** 512 MiB from the Samsung into video memory at 3,160 MB/s, 1,233 MB/s the
ordinary way, same bytes. After about 2 GB the drive answered nothing more, with 16 commands in
flight, and stayed lost until a restart. Two changes:

- `read_runs` rang the submission doorbell after every completion, also with no new command. The
  same tail twice is an invalid doorbell write in the NVMe specification (Linux avoids it for that
  reason, "Revert nvme-pci: remove last_sq_tail"), and the first drive's path never does it. The
  likely cause, not proven: the next x17 run says.
- A command of the second drive that takes over 5 s (was 30 s; the first drive waits behind it)
  now stops the controller, brings it up again and sends the read once more. The log line has CSTS:
  all ones means the PCIe link is gone, which a controller reset can't fix. After three resets with
  no good read in between the drive is left alone, as before. A timed-out short read also no longer
  takes the first drive's queue down with it.

The gate makes the emulated drive stall in the middle of a direct read and checks the bytes.

**x17, v648, with both changes:** 9.5 GB of direct reads in four runs, no stall, 3,220 MiB/s. The
same bytes in short pieces took 450 ms instead of v646's 44: 0.9 ms a command, so each one slept
until the next clock tick. A polled wait yielded 256 times before it slept, which on the x17 is
about as long as one 128 KiB read. It now yields for up to two ticks. The x17 has not confirmed
this last change yet.
