# 2026-12-06 Intel GPIO interrupt registers + x17 touchpad facts (lane L17)

Why: the x17 R1 touchpad polls (`[sexinput.touchpad.mode] mode=poll reason=no_line`):
its GpioInt pin 331 (GPP_F11, PADCFG0 0x40800100) is in GPIO-driver mode, not routed
to the I/O APIC, so it needs Linux's `pinctrl-intel` path (shared controller interrupt,
GPI_IE enable, GPI_IS acknowledge).

What:
- crates/sex-laptop/src/intel_gpio.rs: per-chip `Regs` (PAD_OWN, PADCFGLOCK, HOSTSW_OWN,
  GPI_IS, GPI_IE) for TGL-LP/TGL-H/ADL-S/ADL-N from Linux pinctrl-{tigerlake,alderlake}.c
  (d14d00a5); `Chip::irq_bit` (reg_num, bit, PAD_OWN nibble with Linux `padown_num`);
  `Owner` (host-owned, driver mode, locked = `intel_pad_usable` / `intel_pad_acpi_mode`);
  `Pad::linux_irq_dw0` (`intel_gpio_set_gpio_mode` + `intel_gpio_irq_type`); `pending`.
- servers/sexacpi/src/touchpad.rs: when a pad is not APIC-routed, log
  `[sexacpi.touchpad.gpio_irq]` with those facts plus the GPIO controller's `_CRS`
  Interrupt. Read only: nothing is written, Input still polls. Behaviour unchanged.

Proof: host tests (sex-laptop intel_gpio, x17 pad values from the hdmi-pace hwsave).
x17: the next boot's log line decides the wiring.

Next (needs that line): Input binds the controller's shared line, GPI_IE set for the pad,
GPI_IS acknowledged after each report read. Input needs the community page: the base is
only in the GPIO controller's `_CRS`, so either BOOT lends it (chip-fixed P2SB address,
a guess until the x17 line shows it) or the ACPI service acknowledges for Input.
