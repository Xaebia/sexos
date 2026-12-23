# Files: btrfs disks on USB are locked read only, and unknown disks say what they hold

btrfs volumes on USB sticks, SD cards and USB disks mount *locked*: through `sex_volumes::Shadowed`, a disk view that sends every write to an
in-memory `Shadow` and never to the device. Files refuses every change under a locked
mount (`read_only`). ext2/3/4 sticks stay writable as before (journal replay at mount
included); `usb_locked` in servers/sexfiles/src/volumes.rs can add "ext", and a locked ext
volume replays its journal into the shadow only (tests/volumes_locked.rs). ABI: none.

When a USB disk has nothing Files can mount, the log now says what is on it, read only:
`[files.media.usb.probe] disk=N table=gpt|mbr|none sectors=... whole=KIND`, then one
line per partition with start, length, MBR type byte or GPT type GUID (named for common
ones) and name, the filesystem its magic names (ext, btrfs, xfs, f2fs, luks, swap,
bitlocker, ntfs, exfat, fat...), ext feature words, and the mount result or error
(`sex_volumes::diagnose`). Host tests: tests/volumes_locked.rs.
