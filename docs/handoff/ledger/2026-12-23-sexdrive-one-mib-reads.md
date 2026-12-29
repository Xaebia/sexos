# SexDrive: direct reads in 1 MiB commands (2026-12-23)

- A batch into lent memory (Files' direct reads, the lent block buffer) now sends commands
  of up to 1 MiB, or the drive's own limit if that is less. It sent 128 KiB, the bounce
  size, though the x17's drive takes 2 MiB (`loan_kib=2048`).
- Each command slot's PRP list grew from 256 to 2048 bytes: 64 KiB of the 512 KiB DMA pool
  for 32 slots, 8 KiB before. Bounced reads and all writes are unchanged.
- Host proof: `scripts/sexdrive_dma_host_gate.sh`. x17: compare `elopetest` read times with
  v621 (512 MiB in 413 ms, 1240 MiB/s).
- `sex-app`: a long answer shorter than asked is no longer taken for the end of the file; the
  next request says so. Found on the x17 (v631): that image's Files had a data area 4 KiB
  smaller than the one `elopetest` was built with, and every long read came back short.
