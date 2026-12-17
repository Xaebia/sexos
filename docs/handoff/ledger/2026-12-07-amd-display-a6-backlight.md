# AMD eDP backlight: PWM, amdgpu's brightness curve, keys and ATIF (slice A6, ASUS TUF A14)

Radeon 8060S (Strix Halo, DCN 3.5.1, 1002:1586), 14" 2560x1600 IPS eDP panel. Every register,
field, value, formula and order comes from Linux amdgpu at
007722b8211f7b34fdf21b1e6a9c32497633ea29, re-implemented in Rust (no copied C, no copied
comments). The guesses are G1..G3 below. `crates/sex-gpu-amd/src/backlight.rs` is heap-free
(`cargo build -p sex-gpu-amd --no-default-features` is clean).

**Gated.** The register writes only happen inside sexdisplay's `TAKEOVER` path, which is still
`false`. With the gate off, the only addition on the A14 is a read-only receipt line. Intel
machines (x17) are unchanged: Display asks AMD only when the Intel path answers `None`, and the
AMD functions return at once when Display holds no AMD state. No kernel change. sexacpi
`main.rs` and `sex-pdx` `power.rs` are untouched (`self_wait_pin.py check`: every pin matches).

## Which Linux path, and why

- **DCN 3.5 in Linux goes through DMUB for everything.** `dcn351_resource.c` builds
  `dcn31_panel_cntl` and `dmub_abm`. `dcn31_panel_cntl.c` sends `DMUB_CMD__PANEL_CNTL` for
  `hw_init`, the level and BLON. `dcn31_set_backlight_level` sends `DMUB_CMD__ABM_SET_BACKLIGHT`
  for LCD panels. No DCN 3.5 code in Linux writes the backlight registers from the driver.
- **SexOS has no DMUB.** The register-level equivalent in the same tree is the driver side of
  the older panel controls. Both work on the same register block, which DCN 3.1+ calls PWRSEQn:
  - `dcn301_panel_cntl.c` (Van Gogh, the APU with per-instance PANEL_PWRSEQn and BL_PWMn) gives
    `hw_init`, the 16-bit level read back from the PWM, `is_panel_backlight_on`,
    `is_panel_powered_on` and `store_backlight_level`;
  - `dce_panel_cntl.c` `dce_driver_set_backlight` is the one function in Linux that writes a
    level without firmware. `dce110_set_backlight_level` takes it when the DMCU is not
    initialized.
- **The registers.** `dcn_3_5_1_offset.h` (and `dcn_3_5_0`, identical) puts PWRSEQ0 in
  segment 2:

  | Register | Offset |
  |---|---|
  | PANEL_PWRSEQ_CNTL | 0x2F14 |
  | PANEL_PWRSEQ_STATE | 0x2F15 |
  | PANEL_PWRSEQ_REF_DIV1 | 0x2F18 |
  | BL_PWM_CNTL | 0x2F19 |
  | BL_PWM_CNTL2 | 0x2F1A |
  | BL_PWM_PERIOD_CNTL | 0x2F1B |
  | BL_PWM_GRP1_REG_LOCK | 0x2F1C |

  PWRSEQ1 starts 0x6C dwords later. The `sh_mask` fields match the ones those functions use
  bit for bit: BL_ACTIVE_INT_FRAC_CNT 15:0, FRACTIONAL_EN 30, EN 31, PERIOD 15:0, BITCNT 19:16,
  GRP1 LOCK 0 / PENDING 8 / IGNORE_MASTER_LOCK_EN 31, BL_PWM_REF_DIV 31:16, BLON 24, DIGON 16,
  DIGON_OVRD 17, TARGET_STATE_R 0.
- **The instance.** `pwrseq_inst` is the panel instance, 0 for the first eDP.
  `support_edp0_on_dp1` is a DMI quirk the A14 does not have.
- **The VBIOS route was not chosen.** DCN-era AtomBIOS has no brightness-level command table.
  The VBIOS route only covers BLON/BLOFF (DIG1TransmitterControl `TRANSMITTER_CONTROL_BACKLIGHT_ON/OFF`),
  which `modeset.rs` already runs as `dce110_edp_backlight_control` (slice A5c). The power
  sequencing therefore needs nothing new here.
- **AUX backlight.** `amdgpu_dm_update_connector_ext_caps` with the default
  `amdgpu_backlight=-1` selects AUX only for an OLED sink: `DP_SOURCE_SINK_CAP` (0x317) bit 4.
  The SDR/HDR AUX bits are commented out there. On DCN 3.5 the AUX path is DMUB as well (CACP).
  Display reads 0x317 and refuses AUX (`refused=aux_backlight_not_done`). The A14's IPS panel
  should take the PWM path; the receipt says `path=`.

## What the slice does

### `sex-gpu-amd::backlight`

`PanelCntl`:
- **`current`**: `dcn301_get_16_bit_backlight_from_pwm`, including its last multiply by the
  period and round. It returns period × 2^-bits of DCE's value. For example, firmware's
  0xFA00 duty of a 4000/12-bit period reads 64000.
- **`hw_init`**: `dcn301_panel_cntl_hw_init`.
  - Duty 0 or 1 with stored registers: write CNTL, CNTL2, PERIOD, then update REF_DIV1.
  - Duty 0 or 1 without stored registers: the defaults 0xC000FA00 and 0x000C0FA0.
  - Otherwise: store the registers.
  - Then BL_PWM_EN = 1 and GRP1_REG_LOCK = 0 (read-modify-write). Returns the level.
- **`driver_set`**: `dce_driver_set_backlight`.
  1. Duty = (pwm × masked period) >> bitcount, plus the round bit.
  2. GRP1 IGNORE_MASTER_LOCK_EN | LOCK.
  3. BL_ACTIVE_INT_FRAC_CNT.
  4. Unlock.
  5. Wait for UPDATE_PENDING 0 (10000 tries).
- **`store`, `is_backlight_on`, `is_powered_on`**: the dcn301 functions.

The curve, from `amdgpu_dm_backlight.c` and `modules/power/power_abm.c`:
- **`Caps`** (`amdgpu_dm_backlight_caps`):
  - `from_atif` follows `amdgpu_atif_call`'s buffer checks and `amdgpu_atif_query_backlight_caps`:
    min header 10, at most 99 points, the error code ignored as Linux does;
  - `valid` is `amdgpu_dm_validate_backlight_caps` (spread at least 121);
  - `resolve` falls back to AMDGPU_DM_DEFAULT_MIN/MAX_BACKLIGHT 12/255 with AC/DC 50;
  - `range` is `get_brightness_range` (×0x101);
  - `to_millipercent` is `convert_brightness_to_millipercent` with `backlight_signal_to_luminance`;
  - `to_user` is `convert_brightness_to_user`;
  - `user_for_percent` is `fill_props`' rounding.
- **`Lut`**: `mod_power_create` plus `initialize_backlight_caps` for 101 levels.
  `dm_query_extended_brightness_caps` always answers, so the "custom" branch runs even with
  default caps, and gives a linear table between 0x101×min and 0x101×max. The quadratic default
  curve runs only when the ext validation (`validate_ext_backlight_caps`) fails. `pwm` is
  `backlight_millipercent_to_pwm_legacy`.
- **`Backlight`**: `init` (hw_init, then the firmware level as the user level, as
  `amdgpu_dm_register_backlight_device` keeps the real one), `set_user`
  (`amdgpu_dm_backlight_set_level` → `mod_power_set_backlight_percent` → `driver_set`),
  `step`, `sleep` (store) and `wake` (hw_init, then the user level again, which DMUB's
  `abm_init(backlight, user_level)` would reprogram).
- **`step_percent`**: SexOS's key policy, the same as Display's Intel path: 5 % steps up to
  10 %, 10 % above, never below 5 %. Linux leaves the step to userspace.

### sexdisplay (`amd.rs`; two lines in `main.rs`)

- **Receipt (always, read only)**: `[display.amd.backlight] pwrseq=0 blon= powered= pwm_cntl=
  period_cntl= ref_div1= level16= sink_ext_caps= path=pwm|aux|unknown`.
- **At takeover**: `backlight_take` runs on DCN 3.5.x with an eDP path and a PWM sink: hw_init
  plus default caps, logged as `[display.amd.backlight.init]`.
- **`OP_DISPLAY_BACKLIGHT`**: if `intel::backlight_step` returns `None`,
  `amd::backlight_step` runs, logged as `[display.amd.backlight.step] ... ok=`.
- **`OP_DEVICE_SLEEP`**: `amd::device_sleep` stores before sleep and restores on wake. The
  Intel line is unchanged.

### The request path (unchanged, now reaching AMD)

ASUS WMI brightness codes 0x11..0x1F (and ACPI video notifies) go through the following
chain. Keyboard brightness keys join it at Shell.
1. sexacpi `Event::Brightness`.
2. Input `OP_HOTKEY` 0xEE/0xED.
3. Shell `brightness_key`.
4. Display `OP_DISPLAY_BACKLIGHT` (now Intel, else AMD), and ACPI `CTL_BRIGHTNESS_STEP`
   (`_BCM`) as before.

### sexacpi (`amd.rs` only)

`amdgpu_acpi_detect`'s order on AMD machines:
1. The first device with an `ATIF`: `ATIF(0, 0)` (verify interface).
2. If bit 15 is set, `ATIF(0x10, {3, 0, 0})` for LCD1.
3. Log `[sexacpi.amd.atif]` and `[sexacpi.amd.atif.backlight] ac dc min max points valid curve`.

This is a receipt only: there is no sexacpi → Display channel. sexacpi now depends on
`sex-gpu-amd` (no default features) for the parser.

## Guesses

| # | What | Why it is needed | How to confirm on the A14 |
|---|------|------------------|---------------------------|
| G1 | The driver writes PWRSEQ0's BL_PWM registers itself, the way dcn301 and DCE drivers did. On DCN 3.5 Linux has DMUB do it. | No DMUB. Offsets and fields are identical in the headers, but no Linux code shows a CPU write to them on DCN 3.5. | The receipt: `pwm_cntl` has EN (bit 31) and a nonzero duty, and `period_cntl` is nonzero, so GOP/VBIOS programmed the same block. Then a key press: `[display.amd.backlight.step] ok=1` and the panel visibly dims. |
| G2 | The GRP1 update latches without DMUB or ABM running (the 10000-read pending wait). | `dce_driver_set_backlight` waits for it. With the OTG running it should latch at frame start. | `ok=1` rather than `error=Timeout(..)`. |
| G3 | The ATIF device is the first namespace device with an `ATIF` method. Linux uses the ACPI companion of each display-class PCI device. | sexacpi has no PCI→ACPI map for the iGPU here. The A14 has one GPU. | `[sexacpi.amd.atif] path=` names the GPU's node (e.g. `\_SB.PCI0.GP17.VGA_`). |

**Deviations (not guesses; differences in scope)**
- **Default caps instead of ATIF.** Display uses amdgpu_dm's default caps even when ATIF has
  some, because ATIF is read in sexacpi and nothing carries it to Display. The library takes
  `Caps::from_atif` directly once a channel exists.
- **BIOS scratch not written.** `amdgpu_atombios_scratch_regs_set_backlight_level`
  (BIOS_SCRATCH_2 current level) is not written: it is an NBIO register outside the DCN lease.
- **No ramping.** `frame_ramp` is DMUB/ABM-only. The driver path writes the level at once,
  as `dce_driver_set_backlight` does.
- **Wait by read count.** The pending wait counts reads (crate convention) instead of 1 µs per
  try.

## Unsure points

- **The level readback.** It follows dcn301, so a full PWM reads about 98 %. A level written by
  the curve reads back slightly different, because `convert_brightness_to_user` does not invert
  the LUT. Display keeps the user level after the first read, as `dm->brightness` does.
- **ASUS `_BCM` on AMD.** Shell still also sends `CTL_BRIGHTNESS_STEP` to sexacpi (`_BCM`). On
  AMD laptops firmware `_BCM` usually only raises an ATIF brightness request for the graphics
  driver. Linux would apply that request (`amdgpu_atif_handler`); SexOS does not. If the A14's
  `_BCM` instead drives the PWM through the EC, the two could step twice. Check the
  `[sexacpi.backlight.set]` line next to the step line.

## Left

- An ATIF caps channel from sexacpi to Display. The data exists in the receipt and the parser
  is ready.
- The Settings slider (`CTL_BRIGHTNESS_SET`) reaches only ACPI, on Intel as on AMD. Display
  has no "set percent" op yet; `Backlight::set_percent` exists.
- AUX/OLED backlight (VESA `DP_EDP_BACKLIGHT_*`, AMD AUX nits); ABM/CACP (DMUB); a second eDP.
- Turning `TAKEOVER` on after the A14 receipt.

## Tests (host)

`crates/sex-gpu-amd/tests/backlight.rs`, with literal offsets. The expected numbers come from
the Linux formulas, transcribed separately:
- PWRSEQ0/1 offsets.
- The level read back (fractional, 16-bit masked).
- The exact write sequences of `hw_init` (keep, default, restore after a reset PWM) and
  `driver_set` (lock 0x80000001, duty, unlock 0x80000000, pending wait), and a timeout.
- The default curve: LUT ends and midpoints, and percent → user → millipercent → PWM at 5,
  50 and 100 %.
- The ATIF buffer checks, verify bits, a two-point custom curve (LUT entries and four
  percents), the spread fallback, the 99-point clamp, and the quadratic fallback for
  non-ascending points.
- OLED detection and the step policy.
- A key from firmware's level to the register writes, then sleep and wake.

**Gates run**
- `bash scripts/kms_host_gate.sh`: PASS.
- `bash scripts/power_host_gate.sh`: PASS.
- `python3 -m pytest -q scripts/tests -k "display or kms or acpi or power or backlight"`: 17 passed.
- The same with `-k "cargo or lock or depend or sexacpi or amd or abi"`: 131 passed.
- The SexOS cross check (`-p sexdisplay -p sexacpi -p sex-kernel`): clean, with no new
  warnings (sexdisplay 96 before and after).
- `scripts/self_wait_pin.py check`: OK.
