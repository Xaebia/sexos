# Secure Boot and disk encryption (megawave 6 lane P15)

Goal (issue #1557, P15): our own Secure Boot keys with a guide to enrol them, TPM-measured
boot, and sexfs encryption bound to the passkey. x17 proof: Secure Boot on, a wrong key
refused, the disk unreadable from another OS.

## Rules

1. **SexOS never encrypts an existing disk, folder or file on its own.** Encryption is made
   only on a person's explicit request, for a new, empty volume (today: the encrypted home,
   `/.home.sexcrypt`, created empty by the Files app only when the person sets a home password there). Nothing in place is
   ever rewritten encrypted: no update, installer, boot step or background job turns it on.
   Moving files into an encrypted home is the person's own copy, which they can see.
2. Secure Boot is opt-in by enrolling our certificate. SexOS boots the same with it off.
3. Our keys sign; they never sit on the machine they protect.
4. Every refusal names what it refused (firmware, Limine, Files), never a silent fallback
   to an unverified path.

## Stage 1 (this PR): signed, locked boot of a fixed image

`tools/sexos_secureboot.py` makes PK/KEK/db, signs Limine with db, enrols the menu's
BLAKE2B into Limine (`limine enroll-config`), puts a BLAKE2B on every `boot:///` path in
the menu, and turns the menu editor off. `usb` writes a GPT USB image of the ISO root
(signed or not). `scripts/secureboot_gate.py` runs OVMF with Secure Boot and only our keys:
signed starts the kernel; unsigned, a stranger's key, a changed menu and a changed kernel
are each refused (CI: editions job). The x17 guide is `docs/SECURE_BOOT.md`.

## Stage 2: installed A/B systems under Secure Boot

Why it is not stage 1: today Limine on the ESP reads `\EFI\BOOT\LIMINE.CFG`, which Files
rewrites on every update (new slot entry, `DEFAULT_ENTRY`, the `# sexos-state` trial line).
A locked menu's hash is baked into a signed loader, so any rewrite would need the private
key on the machine. That is ruled out (rule 3).

Design: **each system slot boots itself.** A slot image (`scripts/make_boot_image.py`)
already holds `EFI\BOOT\BOOTX64.EFI`, `limine.cfg`, the kernel and every module. The
release signer (where the release key already signs the update index) signs and locks the
slot image once per release. Nothing in it changes after that, so one signature covers it
for good, whichever slot it lands in.

- The firmware starts a slot directly: two UEFI boot entries, `SexOS A` and `SexOS B`,
  each `HD(slot partition)/\EFI\BOOT\BOOTX64.EFI`. The trial is `BootNext` (start the new
  slot once); passing the trial moves it first in `BootOrder`. A failed trial falls back
  to the old slot by firmware order, with no menu rewrite.
- The ESP's Limine and its mutable menu stay for machines with Secure Boot off and for
  starting the other systems on the disk (dual boot).
- The NVIDIA GSP pack moves into the release (hashed in the slot menu) or gets its own
  signed slot file, since a locked menu cannot name a file outside its own volume.
- Programs outside the slot (the program store and `/bin` copies) are loaded by Files, not
  Limine. Under Secure Boot Files takes only programs that the release index names by
  SHA-256 (the index is already signed by the release key) and refuses unnamed `/bin`
  overrides, so the chain does not stop at the slot.

Needs, in order: EFI runtime `GetVariable`/`SetVariable` reachable from Files (to read
`SecureBoot`, write `BootNext`/`BootOrder`; a kernel-side change, counted against the
privileged-code budget), `x17_release.py --secureboot-keys` signing the slot image, the
update path switching from menu rewrites to boot variables when Secure Boot is on, and
Files' program check. Its x17 proof: 10 updates and a rollback with Secure Boot on.

## Stage 3: TPM-measured boot

The x17's TPM is Intel PTT (fTPM, CRB interface, ACPI `TPM2` table). Limine v7 measures
nothing, so SexOS reads PCR 7 (the Secure Boot policy, measured by the firmware) and
extends its own PCR (14) with the slot image's hash before Files starts. A driver for the
CRB interface in userspace, leased like any device. Use: the home key can be sealed to
PCR 7 + 14 as an extra slot, so a disk moved to another machine, or booted with another
loader, cannot unseal it.

## Stage 4: the encrypted home bound to the passkey

What exists: `/home` can be an XTS-AES-256 volume (`servers/sexfiles/src/home.rs`) whose
random 512-bit key is wrapped by the person's password through Argon2id (`sex-crypt`).
Wink (`crates/leeloo-wink`) already asks the phone's passkey for its WebAuthn PRF value
(`ctap::GetAssertion::prf_salt`).

Plan: the home header gets key slots, as LUKS does. Slot 0 stays the password (Argon2id).
Slot 1 wraps the same key under HKDF-SHA384(PRF output, salt) with AES-256-GCM (the
CNSA 2.0 sealing from PR #1270), PRF salt = `prf_salt("sexos-home-v1" ‖ volume id)`. The
lock screen's Wink sign-in then unlocks home with no password typed. Adding the passkey
slot needs the home unlocked (the key is in memory) and changes only the header, never a
data block. A TPM slot (stage 3) can follow the same way.

x17 proof for stages 1 to 4 together: Secure Boot on with our db enrolled; a stranger-signed
stick refused; home unlocked by the phone's passkey; the NVMe read from Linux on a stick
shows `/.home.sexcrypt` as noise and nothing of `/home`'s names or contents.
