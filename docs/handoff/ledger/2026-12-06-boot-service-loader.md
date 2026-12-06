# BOOT services load through the one shared image loader

`kernel/src/elf.rs` no longer parses ELF files itself. `load_elf_for_pd` calls
`sex_pdx::program_image::parse` and `fill`, the loader that programs, program
records and replaced services already use, then scans code and sets final page
flags. `app_resources::capture_boot_image` takes the image's spans from that
result instead of reading the program headers a second time.

- One rule for every image the kernel starts: segments page-separate, never
  writable and executable, every relocation `R_X86_64_RELATIVE` and inside the
  image, image within its 16 MiB service window. A BOOT service file that breaks a
  rule is refused with `[boot.service.rejected] reason=image check=<rule>`.
  Before, the BOOT loader skipped relocations it did not know and did not bound
  the image.
- Relocations are written before the final page flags are set (they were written
  after).
- `[boot.service.rejected] reason=key_instruction segment= offset=` is unchanged.
- The `ELF:` boot trace lines are gone; no gate read them.
- Kernel code drops by about 270 formatted lines.
- Needs a boot of every service on the x17 before it merges.
