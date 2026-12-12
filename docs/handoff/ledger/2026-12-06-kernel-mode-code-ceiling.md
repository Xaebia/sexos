# Two kernel size numbers: the kernel tree and all kernel-mode code

The kernel budget counted only `kernel/src`. Moving a file into a crate the kernel
links lowered that number while the code kept running in kernel mode. A second
number now counts all of it, with its own ceiling in CI.

- `python3 scripts/kernel_size.py` prints both: `kernel/src` 31,153 and kernel-mode
  code 38,252 on master cf8651c1 (kernel tree plus sex-gate, sex-hotplug, sex-hwdb,
  sex-idle, sex-iommu, sex-pcipm, sex-program-rules, sex-vmd, the five Radeon modules
  the kernel reads, and sex-pdx's image loader and code scan).
- Ceiling: `spec/privileged_budget/` (base 38,550, one change file per PR, as for the
  kernel budget). `test_privileged_code_budget` fails above it.
- `spec/privileged/crates.toml` lists every crate the kernel links and what is
  counted. A new path dependency in `kernel/Cargo.toml` without a row fails the test.
- `spec/privileged/sex_pdx_modules.txt` lists the sex-pdx modules kernel-mode code
  names. A new name fails `test_kernel_names_only_listed_interface_modules` until it
  is listed, so logic cannot move into the shared interface crate unseen.
- Only moving code to a server, or deleting it, lowers both numbers.
