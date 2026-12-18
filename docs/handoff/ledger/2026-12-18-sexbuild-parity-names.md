# sexbuild verify-parity names the differing iso_root entries

`sexbuild verify-parity` only printed the two entry counts on a list mismatch
(nightly "Rust image builder parity and boot": shell 137 vs sexbuild 136 since
at least 2026-12-11). It now also prints the entries found only in the shell
tree and only in the sexbuild tree, so the missing stage can be named from the
job log alone (artifacts can't be downloaded from the cloud sessions).
