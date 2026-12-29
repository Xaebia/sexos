# Diagnostic keyboard payload proof: time limit 90 -> 150 minutes

`Diagnostic keyboard payload proof (UNSAFE)` builds a full diagnostic image
(`SEXOS_INPUT_PROOF_SKIP_NORMAL=1`) and runs three short physical-key oracle
gates (~4 minutes). On 2026-12-27, two passing merge-queue runs took 71 minutes
(#1587, run 52064419302) and 78 minutes (#1946, run 52064424254), while three
subsequent runs were cancelled at the 90-minute limit while still actively
compiling (orphan `cargo`/`rustc`/`clang` processes killed on cancellation):

- #1962 (run 52064425574, job 160985049343): 05:47:34Z -> 07:17:51Z
- #1955 (run 52079126920, job 161032239025): 08:16:44Z -> 09:47:01Z
- #1964 (run 52079129114, job 161032716088): 08:19:34Z -> 09:49:50Z

Raising `timeout-minutes` from 90 to 150 gives ~2x headroom over the 71-78m
baseline (well under the 360-minute merge-queue check timeout and the 210-minute
limit used by `image` and `wild-linker`), avoiding false cancellations under
runner contention without obscuring a genuine hang.
