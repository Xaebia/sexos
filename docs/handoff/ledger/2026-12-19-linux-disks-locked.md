# Files: Linux disks on USB are locked read only, and unknown disks say what they hold

ext2/3/4 (and, once it lands, btrfs) volumes on USB sticks, SD cards and USB disks now
mount *locked*: through `sex_volumes::Shadowed`, a disk view that sends every write to an
in-memory `Shadow` and never to the device. A journal Linux left unfinished is replayed
into the shadow, so reads match what Linux would show, but the card is not touched
(before this, mounting such a card wrote the replay to it). Files refuses every change
under a locked mount (`read_only`). Disk images and FAT/exFAT/NTFS sticks are unchanged.
ABI: none. Behaviour change: ext4 on USB is no longer writable from Files; Linux write
support returns later as its own step.

When a USB disk has nothing Files can mount, the log now says what is on it, read only:
`[files.media.usb.probe] disk=N table=gpt|mbr|none sectors=... whole=KIND`, then one
line per partition with start, length, MBR type byte or GPT type GUID (named for common
ones) and name, the filesystem its magic names (ext, btrfs, xfs, f2fs, luks, swap,
bitlocker, ntfs, exfat, fat...), ext feature words, and the mount result or error
(`sex_volumes::diagnose`). Host tests: tests/volumes_locked.rs.
