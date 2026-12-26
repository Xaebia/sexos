# A failed PCIe link trains while BOOT does other work (2026-12-24)

The x17's Samsung 9100 PRO needs its link trained again at every start. PR 1810 did that in
one go just before the bus walk: 499,734,954 cycles (about 0.22 s) on image v643, of a
960,897,266 cycle kernel start.

- `sex_pcipm::revive::start` asks the port to train at 2.5 GT/s as the first thing in
  `init`, and doesn't wait. The services load meanwhile (about 45 ms on the x17).
- `finish`, before the bus walk, waits for what is left and tries 8 GT/s.
- The fixed 100 ms wait before the first question to the drive is gone. PCIe 6.6.1 asks for
  it after a reset, and this drive left reset at power-on, seconds before. The drive is
  asked every millisecond until it answers (up to 1 s), as Linux does after the same step
  (`pcie_failed_link_retrain` in drivers/pci/quirks.c, called while probing the port).

The `dgpu` bucket contains the `revive` bucket (the first bus walk happens inside it): on
v643 the GPU step itself was about 46M cycles, so there was no GPU wait to overlap with.

Checks: `cargo test -p sex-pcipm --test revive` (8 tests; `start` waits 0 us, a port that
misses the first request is asked again). x17: `revive_cycles` and `[pci.link.revived]`.

x17, `revive_cycles` (before: 499,734,954 on the RTX start, v643; 580,367,580 on the normal start, v644):

| Image | Start | Cycles | About |
|---|---|---|---|
| v646 | RTX | 66,422,236 | 0.03 s |
| v647 | RTX | 177,199,282 | 0.08 s |
| v647 | normal | 177,176,572 | 0.08 s |

The link came up at gen 3 x4 each time.
