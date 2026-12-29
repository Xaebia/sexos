# The x17's second drive: a PCIe link that failed at power-on (2026-12-24)

- The Samsung 9100 PRO (4 TB, 03:00.0) was missing: its link does not train at power-on, so
  firmware leaves port 00:06.0 looking empty and gives the drive no addresses. Linux finds it
  because it restarts such links at 2.5 GT/s ("broken device, retraining", then assigns BARs).
- BOOT now does the same before its one bus walk, for ports on bus 0 that have seen link training
  and have no link: `sex_pcipm::revive` restarts the link at 2.5 GT/s, then tries 8 GT/s
  and goes back when that fails (ours; Linux stays at 2.5), and gives the device's BARs a free
  1 MiB below the lowest bridge window, clear of the firmware's memory map.
  `[pci.link.revived] port= device= id= gen= width= failed_gen= window= placed=`.
- x17 (v642, RTX entry): `gen=3 width=4 failed_gen=4 window=0x6bf00000 placed=1`, the drive identified,
  its one partition listed, 32 MiB read, nothing written. It cost 1148 M cycles (about 0.5 s), much of it
  16 GT/s failing again, so that speed is no longer tried.
- A device that can't get addresses is let go again (its link is turned off). A port that is up,
  empty or without a bus number is only read. A link that
  stays dead costs up to 0.6 s of each start; `revive_cycles=` in `[boot.kernel.cost.more]` has the time.
- The address window is a guess: the host bridge's own range (`_CRS`) needs the ACPI service,
  which runs later. A wrong pick shows as `window=` in the line above.
- A revived drive never takes the first drive's slot, so SexDrive can't write to it even when it
  is the only one. SexDrive then has no first drive, as before this change. It also stays out of link power saving.
- SexDrive looks at a second, non-RAID NVMe drive once, 20 s after start (until then it sleeps in
  64 ms steps and answers without the combined answer-and-sleep call): identify, partition
  table, 32 MiB of reads (`[sexdrive.nvme2.*]`). That driver has no write command.
- Not yet: Files showing the drive's volumes; fast reads from it.
- The crate's tests moved from `src/tests.rs`, which counted as kernel code, to `tests/power.rs`.
- Tests: `crates/sex-pcipm/tests/revive.rs` (a made-up port and drive with the x17's registers).
