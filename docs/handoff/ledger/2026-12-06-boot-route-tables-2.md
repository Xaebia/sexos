# Boot setup as tables, slice 1: thirteen more fixed routes are rows

Thirteen capability grants that `kernel/src/init.rs` made by hand are now rows of
`sex_pdx::boot_routes`, made by the same `grant_routes` loop as the EARLY and LATE
tables:

- `PAGING` (7): Shell to Files on the program route slot, the pager's two clients
  (Browser, Bell) on `SLOT_SEXT`, Browser to Bell, and the Browser's Display, Shell
  and Files edges.
- `CLOSE` (3): the Shell's close routes to Quil, Spindle and the Browser.
- `SEALED` (3): Shell to the network service for program runs, Files to the Shell
  (recordings, slot 6 now named `SLOT_FILES_SHELL`), Files to the network service
  (keychain values).

Boot-log lines are the same, in the same order
(`crates/sex-pdx/tests/boot_routes.rs` checks them line for line). Slots that had
to be empty still stop BOOT if they are not (`FRESH`). One difference: a route
whose service is absent is now left out instead of stopping BOOT, which is what a
headless edition needs; `BOOT_PAGING_DOMAINS_MISSING` still stops BOOT when the
pager or its clients are missing.

Kernel code 31,153 to 31,042 formatted lines. Needs an x17 boot before it merges.
