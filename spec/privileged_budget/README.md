# Kernel-mode code ceiling, one file per change

`kernel/src` is one number (spec/kernel_budget). This is the other: every line that
runs in kernel mode, which is `kernel/src` plus the crates the kernel links
(`spec/privileged/crates.toml` says how much of each is counted). Moving a file from
`kernel/src` into a linked crate lowers the first number and leaves this one where
it was. Only a move to a server, or deleting code, lowers both.

`python3 scripts/kernel_size.py` prints both numbers.

Same scheme as the kernel budget: one base file with `budget =`, and each PR that
moves the ceiling adds ONE file `YYYY-MM-DD-topic.toml` with `change = N` and a
`reason`. A raise says why the code cannot be a server. A PR that makes the kernel
link a new crate adds its row to `spec/privileged/crates.toml`.
