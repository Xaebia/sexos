# Kernel half-size plan

Dec 4, 2026 · measured on master bd160b7b and Codex's codex/image66-rtx-v316 (ee8b1587)

## What the budget counts today

The guardrail test counts every non-blank line of Rust under kernel/src. Comments are counted. Blank lines are not. Tests that sit inside kernel/src are counted too. Code the kernel links from crates (sex-iommu, sex-pcipm, sex-hotplug, sex-vmd, sex-gate, sex-idle, sex-hwdb, about 3,000 lines, plus parts of sex-pdx) is not counted.

|  | Master | Codex RTX branch |
| --- | --- | --- |
| Budget count (non-blank, limit 24,700) | 24,251 | 29,495 |
| Comments | 3,825 (16%) | 4,287 |
| Code as written | 20,426 | 25,208 |
| Code in normal Rust formatting (rustfmt) | 33,686 | 40,155 |
| Of that, tests inside kernel/src | 192 | 1,795 |

Two findings:

1. Comments are about one line in six, so not counting them would not come close to halving anything.
2. The count understates the kernel. Much of it is written squeezed to fit the budget (several statements per line, no spaces, structs on one line). app\_resources.rs is 809 code lines as written and 1,929 formatted. In normal formatting the kernel is about 33,700 code lines, not 20,400. Gemini's four diet commits did the same thing (joined lines, deleted comments), which is why they were dropped. They hold no ideas worth porting.

So the honest baseline is 33,700 formatted code lines, and half is about 17,000.

## Where the lines are (formatted code, master)

| Area | Lines | Belongs in a microkernel? |
| --- | --- | --- |
| Devices: ACPI tables, PCI, IOMMU, VMD, IRQ routing, leases, hotplug, dGPU | 6,801 | Partly. Mechanism stays, discovery and policy move |
| Apps and programs: catalog, resources, rows, records, tenancy, loader | 5,637 | Mostly no. Frames and tasks stay, lifecycle moves |
| Boot setup: init, boot\_memory | 5,023 | Mostly data written as code |
| Interrupts, APIC, SMP, GDT, FPU, syscalls | 2,949 | Yes |
| Scheduler | 2,591 | Yes |
| IPC | 1,962 | Yes |
| Capabilities, gates, views, PKU, SMAP | 1,929 | Yes |
| Memory and paging | 1,737 | Yes |
| Console, font, keyboard, serial, crash log | 1,585 | Small part |
| aarch64 port | 1,377 | Separate architecture |
| Virtual machines (VT-x, SVM) | 1,269 | Entry/exit only |
| Driver restart | 826 | Partly |

The true core is about 11,200 lines, one third of the kernel. The other two thirds are where the halving comes from. Examples of what is in the kernel today and should not be: one 1,834-line init function that hand-wires every service and grant; per-feature shared-memory setup for Bluetooth, webcams, sound rings, browser regions and documents; a 251-line network diagnostics text builder; browser source grants; a document self-test.

## Plan

Rule for every stage: behaviour is unchanged. Each stage is proven by the existing gates and on the x17 over OTA before merge. Safety comments that carry invariants stay.

**Stage 0. Fix the measure (days).** The budget counts formatted code lines only, so comments and readable formatting are free and squeezing gains nothing. In-kernel tests move to kernel/tests. The kernel is reformatted only after the open kernel PRs land, to avoid conflicts. New ceiling 33,700 on master, lowered by every stage.

**Stage 1. Data instead of code (about -3,000).** The boot wiring in init() and the per-feature region setup in boot\_memory become tables read by one small loop. Same services, ids, keys and grants. The network diagnostics text, document self-test and browser grant checks leave the kernel. Dead code flagged by the compiler is deleted.

**Stage 2. Codex's GPU work (about -4,000 on the RTX branch).** Codex's branch adds twelve GPU-specific files (BAR0 window, FLR policy, postflight, sibling receipts, IOMMU detach, survivor readback) and 750 lines in pci\_command. The kernel keeps three generic mechanisms any driver can use: a register window lease, a function-level reset with a receipt, and an IOMMU detach. The NVIDIA-specific sequencing and checks move into the Satin GPU service. I will propose the split on PR 1024 and do it with Codex after its current x17 GPU runs, without touching the x17 meanwhile.

**Stage 3. Devices out (about -4,000).** PCI enumeration, device census, lease policy, hotplug policy and ACPI sensor/firmware windows move to a device manager service (Saddle and sexacpi already exist as homes). The kernel keeps config-space access checks, IRQ routing, DMA domains and the lease check itself.

**Stage 4. Program lifecycle out (about -3,500).** Catalog, activation, rebirth, retire, exit notifications and tenancy move to a program manager service. The kernel keeps address spaces, frames, tasks and the fault path. This is the largest redesign and goes after kernel pass 2 settles.

**Stage 5. The rest (about -2,500).** Stop screen and crash log viewing shrink to a minimal panic path with the rest in a service. VM code keeps entry/exit and moves setup to Drag. Driver restart policy moves next to the device manager. The aarch64 port becomes its own crate and is counted separately.

**Result.** About 33,700 down to 16,500 to 17,500 formatted code lines, with the core third untouched in function. Stages 0 to 2 are low risk. Stages 3 and 4 change who does the work at run time, so each lands in slices behind the same gates, with performance checked so no new bottleneck appears.

**Stage 6. Live kernel hotswap (after stages 3 and 4).** Today hotswap replaces services live; the kernel itself still needs a reboot. With device and program state held by services, the kernel has little left to hand over, so a new kernel can be loaded beside the old one, all cores paused for a moment, state handed across and execution resumed. Condition from Andreas (2026-12-04): only if it enhances the system and takes nothing from performance or capability. The swap code runs only during an upgrade, so normal running is unaffected. Gemini's wave 41 capsule format and handoff trampoline are the starting material to review.

## Estimates

The per-stage numbers are estimates from reading file and function sizes, not from finished patches. The baseline numbers in the tables are measured.
