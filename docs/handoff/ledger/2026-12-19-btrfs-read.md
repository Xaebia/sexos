# Files: btrfs volumes, read only

New `sex_volumes::btrfs` (our own Rust, written from the btrfs on-disk format and Linux
fs/btrfs): superblock (crc32c checked) and bootstrap chunks, chunk tree (SINGLE, DUP,
RAID1/1C3/1C4, RAID0/RAID10 stripes on this device), root tree, the default subvolume as
the volume's root (as Linux mounts it), other subvolumes and snapshots as folders where a
ROOT_REF links them (unlinked ones in snapshots show empty, as on Linux), directory items
by name hash, directory index listings, inodes, and file extents: inline, regular,
preallocated, holes, each plain or compressed with zlib (miniz_oxide), LZO (own decoder,
src/lzo.rs) or zstd (ruzstd). Tree blocks are checked against their address, fsid and
crc32c. Not read: the log tree (last fsyncs before a crash), RAID5/6 data, stripes on other
devices, extent tree v2 / zoned / raid stripe tree (refused at mount). There is no write
path. On USB, btrfs mounts locked like ext (see 2026-12-19-linux-disks-locked.md).

Fixtures made by Linux's own btrfs: scripts/make_btrfs_fixture.sh (needs root and a btrfs
kernel) -> tests/volumes/btrfs.sparse, btrfs-default.sparse; tests/volumes_btrfs.rs. The
volumes host gate now builds sex-volumes with cargo (it has dependencies now).
