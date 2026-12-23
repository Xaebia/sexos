# Files into the RTX's memory without the CPU reading them (2026-12-23)

Design, measurements and the list of ideas: `docs/design/SSD_TO_VRAM.md`.

- `crates/sex-elope`: the drive writes a piece of a file into pinned memory, the GPU copies
  it into video memory and checks every block's sexfs checksum there, while the next piece
  is read. A bad block is read again, then through Files' checked path, then named.
- `sex-satin`: `Device::start` and `Device::finish` split `submit`, so several submits may
  be out at once. `Queue` gained `start` and `wait` with defaults; `sex-satin-v3` has both.
  It now also refuses to write over ring records the service has not taken.
- `sex-app`: `files::direct::read_raw` gives the blocks' checksums to a reader that checks
  them itself. `read_at` is unchanged.
- SexDrive: an error on a read straight into a program's memory fails that read and leaves
  the queue running, once all its commands are done. Before, one such error stopped the
  disk until a restart. Errors on ordinary reads and on writes still stop the queue.
- `run elopetest @/file`: today's way against `sex-elope`, on the x17. Reads only.

No kernel, service or ABI change.

Tested: the real shaders on Satin's simulated GA104 with a queue that runs work as late as
it may (flipped bits at both ends of a block, short reads, partial last block, a block that
is bad on the disk); SexDrive's queue against made-up completions.

x17: `elopetest` 8 of 8 on v621, 512 MiB in 413 ms against 702 and 807 ms. v625 ran with
the SexDrive change in its image. Not seen on hardware: a direct read that fails.
