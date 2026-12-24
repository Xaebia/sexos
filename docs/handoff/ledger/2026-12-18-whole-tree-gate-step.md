# The program gate can go on to the whole tree

Megawave 6 lane P8 (issue 1557). The native gate (`scripts/selfbuild/cargo_program_gate.py`)
takes `--tree DIR`: the tar files of `stage_whole_tree.py`. After its proof it fetches
and unpacks them part by part (each tar is removed once unpacked, the guest disk is
16 GiB then), runs `run sexbuild stages --root /tree <ids>` and records one time per
stage in `result.json` under `tree`. `--tree-stages all` builds every Rust stage.

- Default ids: `build_sexinput build_sexdisplay build_spindle build_stdhello` (two
  services, a no-std app, a std program).
- CI: manual runs pack the tree, add its tar files to the `x17-selfbuild-kit`
  artifact, and hand them to the gate when the runner has KVM with protection keys.
  Pull request and queue runs are unchanged.
- `sexbuild stages` gives its tools the shared folder and the wait notes, as
  `sexbuild run` does.
- A failure in the tree part fails the step after the proof's result is written.

Not yet run in a guest: Files with 70,000 files and 1.6 GB is unmeasured.
On the x17 the same three lines apply: fetch each `tree-NN.tar`, `run sexbuild unpack
/tree-NN.tar /`, then `run sexbuild stages --root /tree`.
