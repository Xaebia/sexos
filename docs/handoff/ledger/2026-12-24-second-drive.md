# The x17's second drive: a PCIe link that failed at power-on (2026-12-24)

- The Samsung 9100 PRO (4 TB, 03:00.0) was missing: its link does not train at power-on, so
  firmware leaves port 00:06.0 looking empty and gives the drive no addresses. Linux finds it
  because it restarts such links at 2.5 GT/s ("broken device, retraining", then assigns BARs).
- BOOT now does the same before its one bus walk, for ports on bus 0 that have seen link training
  and have no link: `sex_pcipm::revive` restarts the link at 2.5 GT/s, then tries 8 and 16 GT/s
  and goes back when one fails (ours; Linux stays at 2.5), and gives the device's BARs a free
  1 MiB below the lowest bridge window, clear of the firmware's memory map.
  `[pci.link.revived] port= device= id= gen= width= failed_gen= window= placed=`.
- A device that can't get addresses is let go again (its link is turned off). A port that is up,
  empty or without a bus number is only read. A link that
  stays dead costs up to 0.6 s of each start; `revive_cycles=` in `[boot.kernel.cost.more]` has the time.
- The address window is a guess: the host bridge's own range (`_CRS`) needs the ACPI service,
  which runs later. A wrong pick shows as `window=` in the line above.
- A revived drive never takes the first drive's slot, so SexDrive can't write to it even when it
  is the only one. SexDrive then has no first drive, as before this change. It also stays out of link power saving.
- SexDrive looks at a second, non-RAID NVMe drive once, 20 s after start: identify, partition
  table, 32 MiB of reads (`[sexdrive.nvme2.*]`). That driver has no write command.
- Not yet: Files showing the drive's volumes; fast reads from it.
- The crate's tests moved from `src/tests.rs`, which counted as kernel code, to `tests/power.rs`.
- Tests: `crates/sex-pcipm/tests/revive.rs` (a made-up port and drive with the x17's registers).
