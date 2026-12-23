# Secure Boot with SexOS's own keys

SexOS signs its boot loader with **its own keys**, not Microsoft's. You enrol our
certificate in the PC's firmware once; from then on the firmware starts only a Limine that
we signed, and that Limine starts only the menu, kernel and services it was signed with.
Anything else on the stick or disk is refused before a single line of it runs.

What is checked, in order:

| Step | Who checks | What it refuses |
|---|---|---|
| 1 | the firmware (UEFI Secure Boot) | a `BOOTX64.EFI` not signed by a key in `db` |
| 2 | Limine | a `limine.cfg` whose BLAKE2B differs from the one baked into the signed loader |
| 3 | Limine | a kernel, service or firmware pack whose BLAKE2B differs from the menu's |
| 4 | Limine | the boot-menu editor (it is turned off: no typing a new path at boot) |

`scripts/secureboot_gate.py` proves all four in QEMU on every full CI run: OVMF with Secure
Boot on and only our keys enrolled starts the signed system, and refuses an unsigned loader,
a loader signed by someone else's key, a changed menu and a changed kernel.

## Keys

```sh
sudo apt install efitools sbsigntool openssl      # macOS: brew install sbsigntool efitools openssl
python3 tools/sexos_secureboot.py keygen ~/sexos-secureboot-keys
```

This writes PK, KEK and db (`.key` private keys, `.crt` / `.cer` certificates, `.esl` and
`.auth` for firmware tools) and `noPK.auth`, which takes the firmware back to Setup Mode.
**The `.key` files never go on the machine you protect, or in git.** Keep them where the
release key lives (Andreas's Mac, `~/sexos-release-key/`), with a copy offline.

RSA 2048 is the default because every UEFI firmware verifies it. `--bits 3072` or `4096`
is allowed; whether the x17's Dell firmware takes them is not tried yet. This is the only
RSA in SexOS: the UEFI signature format is fixed by the firmware, not by us (our CNSA 2.0
rule covers the protocols we control).

## A signed USB stick

```sh
python3 tools/sexos_secureboot.py usb --root iso_root --out sexos-usb.img --keys ~/sexos-secureboot-keys
sudo dd if=sexos-usb.img of=/dev/rdiskN bs=4m          # or any USB imager
```

Without `--keys` the same command makes an ordinary (unsigned) USB stick: the live system
with its installer, for machines with Secure Boot off.

## Enrol our key on the Alienware x17 R1

The safe way **appends** our `db` certificate and keeps Microsoft's keys. Then Windows (if
it is still on the disk), the RTX 3070's firmware (its GOP driver is signed by Microsoft's
UEFI CA) and Dell's own tools keep working, and only our Limine is added to what may run.

1. Copy `db.cer` from the key folder to a FAT32 USB stick.
2. Reboot, press **F2** for setup. *Secure Boot > Secure Boot Mode*: leave **Deployed**.
3. *Secure Boot > Expert Key Management*: turn on **Enable Custom Mode**.
4. Pick **db**, then **Append from File**, and choose `db.cer` on the stick.
5. Apply, then *Secure Boot Enable*: **on**. Save and exit.
6. Boot the signed SexOS stick (F12 boot menu): SexOS starts.
7. Boot a stick signed with another key (`keygen` a throwaway set, `usb --keys` it): the
   firmware refuses it.

The Dell menu names above are from Dell's documentation for its 2021 laptops; the x17 R1's
setup screen has not been walked through yet, so a name may differ (a guess, to be checked
on the x17).

To take over the machine completely instead (only our keys, no Microsoft), put the firmware
in Setup Mode (*Expert Key Management > Delete All Keys*), then enrol `db.auth`, `KEK.auth`
and `PK.auth` in that order with KeyTool (`/usr/lib/efitools/x86_64-linux-gnu/KeyTool.efi`
on a stick). Do this only once the RTX's GOP firmware is known to load without Microsoft's
UEFI CA, or the external screen stays dark until the OS drives it.

To undo everything: *Expert Key Management > Restore Settings > Factory Settings*, or enrol
`noPK.auth` with KeyTool.

## Installed systems (next step)

The stick and the ISO are fixed images, so one signature covers them. An installed system
updates itself into slots A and B and rewrites its boot menu for each update, which a
signed, locked menu forbids. The plan for that is in
[design/SECURE_BOOT_AND_DISK_ENCRYPTION.md](design/SECURE_BOOT_AND_DISK_ENCRYPTION.md).
