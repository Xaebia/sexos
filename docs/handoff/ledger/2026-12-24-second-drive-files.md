# Files shows the machine's second drive, read only (2026-12-24)

- The volumes on a second NVMe drive that is no part of a RAID volume (the x17's 4 TB Samsung) are
  under `/media` like a USB disk's: `[files.media.device]`, `[files.media.mounted] ... read_only=1`.
  A drive with nothing SexOS can read logs what it holds (`[files.media.device.probe]`).
- Nothing can write to it: SexDrive's second controller has no write command, and Files mounts the
  volumes locked, so a journal Linux left is replayed in memory only.
- New block commands for Files: `BLOCK_SECOND` (is there one; bring it up) and `BLOCK_SECOND_READ`.
  Files asks once the desktop's settings are loaded, so the start doesn't wait for the drive. This
  replaces SexDrive's own look 20 s after start.
- A second drive that lets a command run out its time is left alone until the next start; it no
  longer ends the drive service. After sleep it is set up again by the next read. At power-off it is told.
- Its commands are waited for by yielding first: a 1 ms sleep per 128 KiB limited it to 120 MiB/s.
- The Windows RAID volume served as the only disk is now mounted locked as well.
- Test: `scripts/second_drive_gate.py` (ext4 with an unfinished journal on a GPT partition: read, five
  kinds of write refused, image byte for byte unchanged), run in CI after the RAID gate.
- Not yet: writing to it, and reads from it straight into video memory.

**Sleep:** the gate also puts the machine to sleep and wakes it. The drive's queues are set up again
by the first read after it, and a file not read before is read. On the x17 itself sleep with this
drive is not tested yet: the one lid test (2026-12-25) ended in a restart and its log is lost.
