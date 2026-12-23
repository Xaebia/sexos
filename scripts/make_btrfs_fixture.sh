#!/usr/bin/env bash
# Rebuilds tests/volumes/btrfs*.sparse with Linux's own btrfs (needs root and a kernel
# with btrfs). The contents are recomputed by tests/volumes_btrfs.rs: keep the two in step.
#   btrfs.sparse          128 MiB, 16K nodes, DUP metadata, label GAMES, default subvol 5:
#                         inline, plain, holey, preallocated and fragmented files; zlib, lzo
#                         and zstd folders (big text files in many extents, compressed inline
#                         files, a mixed file); 600 names in one folder; a symlink; a FIFO;
#                         a unicode name; subvolume games with a nested subvolume and a
#                         read-only snapshot snap taken before games/new.txt was written.
#   btrfs-default.sparse  128 MiB, 4K nodes, SINGLE metadata, label LINUXROOT: subvolumes @ and
#                         @home, @ set as the default; 2000 names in @/many (a tree three
#                         levels deep); a file at the top level that the default hides.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'sudo umount "$WORK/m" 2>/dev/null || true; rm -rf "$WORK"' EXIT
mkdir "$WORK/m"
M="$WORK/m"
gen() { python3 -I "$ROOT_DIR/scripts/btrfs_fixture_data.py" "$@"; }

truncate -s 128M "$WORK/a.img"
mkfs.btrfs -q -f -L GAMES -n 16384 -m dup -d single "$WORK/a.img"
sudo mount -o loop "$WORK/a.img" "$M"
sudo chown "$(id -u):$(id -g)" "$M"
printf 'hello from btrfs\n' > "$M/hello.txt"
mkdir "$M/plain"
gen pattern 1 300000 > "$M/plain/big.bin"
gen pattern 2 5000 > "$M/plain/holey.bin"
gen pattern 3 7000 | dd of="$M/plain/holey.bin" bs=1 seek=300000 conv=notrunc status=none
truncate -s 600000 "$M/plain/holey.bin"
fallocate -l 65536 "$M/plain/prealloc.bin"
gen pattern 4 1000 | dd of="$M/plain/prealloc.bin" bs=1 seek=8192 conv=notrunc status=none
gen pattern 5 $((300 * 4096)) > "$WORK/frag"
: > "$M/plain/frag.bin"
for pass in 0 1; do
  for ((i = pass; i < 300; i += 2)); do
    dd if="$WORK/frag" of="$M/plain/frag.bin" bs=4096 skip=$i seek=$i count=1 conv=notrunc status=none
  done
  sync
done
for c in zlib lzo zstd; do
  mkdir "$M/$c"
  sudo btrfs property set "$M/$c" compression "$c"
  gen text "$c" 20000 > "$M/$c/text.txt"
  gen text "small-$c" 60 > "$M/$c/small.txt"
done
{ gen pattern 6 100000; gen text mix 5000; } > "$M/zstd/mixed.bin"
mkdir "$M/many"
for i in $(seq 0 599); do printf '%d\n' "$i" > "$M/many/$(printf 'entry-%04d.txt' "$i")"; done
ln -s plain/big.bin "$M/link"
mkfifo "$M/fifo"
printf 'unicode\n' > "$M/Grüße ünïcødé.txt"
sudo btrfs subvolume create "$M/games" >/dev/null
sudo chown "$(id -u):$(id -g)" "$M/games"
gen pattern 7 20000 > "$M/games/game.exe"
mkdir "$M/games/data"
gen text level 3000 > "$M/games/data/level1.pak"
sudo btrfs subvolume create "$M/games/nested" >/dev/null
sudo chown "$(id -u):$(id -g)" "$M/games/nested"
printf 'nested\n' > "$M/games/nested/n.txt"
sync
sudo btrfs subvolume snapshot -r "$M/games" "$M/snap" >/dev/null
gen pattern 8 20000 > "$M/games/new.txt"
sync
sudo umount "$M"
python3 -I "$ROOT_DIR/scripts/make_volume_fixture.py" "$WORK/a.img" "$ROOT_DIR/tests/volumes/btrfs.sparse"

truncate -s 128M "$WORK/b.img"
mkfs.btrfs -q -f -L LINUXROOT -n 4096 -m single -d single "$WORK/b.img"
sudo mount -o loop "$WORK/b.img" "$M"
sudo chown "$(id -u):$(id -g)" "$M"
printf 'top level\n' > "$M/top.txt"
sudo btrfs subvolume create "$M/@" >/dev/null
sudo btrfs subvolume create "$M/@home" >/dev/null
sudo chown "$(id -u):$(id -g)" "$M/@" "$M/@home"
mkdir "$M/@/etc" "$M/@/many"
printf 'NAME="SexOS test"\n' > "$M/@/etc/os-release"
printf 'home\n' > "$M/@home/readme"
for i in $(seq 0 1999); do printf 'v%d\n' "$i" > "$M/@/many/$(printf 'name-%05d-padding-to-make-items-longer' "$i")"; done
id=$(sudo btrfs subvolume show "$M/@" | awk '/Subvolume ID:/ {print $3}')
sudo btrfs subvolume set-default "$id" "$M"
sync
sudo umount "$M"
python3 -I "$ROOT_DIR/scripts/make_volume_fixture.py" "$WORK/b.img" "$ROOT_DIR/tests/volumes/btrfs-default.sparse"
ls -l "$ROOT_DIR"/tests/volumes/btrfs*.sparse
