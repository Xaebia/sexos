#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-only
# Ventoy injection (x17 scoreboard): runs in the live image's dracut initramfs just before
# it switches to the live system, and adds one runit service that runs the benchmark.
# The service itself lives on the Ventoy stick (/x17bench/autorun.sh), so this never changes.
[ -n "$NEWROOT" ] || NEWROOT=/sysroot
mkdir -p "$NEWROOT/etc/sv/x17bench"
cat > "$NEWROOT/etc/sv/x17bench/run" <<'RUN'
#!/bin/sh
exec 2>&1
[ -e /run/x17bench.started ] && exec sleep infinity
touch /run/x17bench.started
mkdir -p /mnt/x17stick
for i in $(seq 1 60); do
  mount -L Ventoy /mnt/x17stick 2>/dev/null && break
  dev=$(blkid -L Ventoy 2>/dev/null) && mount "$dev" /mnt/x17stick 2>/dev/null && break
  sleep 2
done
if [ -x /mnt/x17stick/x17bench/autorun.sh ] || [ -f /mnt/x17stick/x17bench/autorun.sh ]; then
  exec /bin/bash /mnt/x17stick/x17bench/autorun.sh /mnt/x17stick
fi
# No stick: give the machine back after a while rather than sit in Linux.
sleep 600; reboot -f
RUN
chmod +x "$NEWROOT/etc/sv/x17bench/run"
for d in "$NEWROOT/etc/runit/runsvdir/default" "$NEWROOT/etc/runit/runsvdir/current"; do
  [ -d "$d" ] && ln -sf /etc/sv/x17bench "$d/x17bench"
done
