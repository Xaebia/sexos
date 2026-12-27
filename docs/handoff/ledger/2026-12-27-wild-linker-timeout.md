# Wild linker job: time limit 120 -> 210 minutes

`Pure-Rust linker (wild, programs)` builds and boots a whole image with the wild linker.
On 2026-12-27 its image step took 114 minutes and more, and the job was cancelled at its
120-minute limit in several merge-queue groups (PRs 1870 and 1940 were marked
UNMERGEABLE for it); one run passed in 87 minutes. The image job already has 210
minutes for the same work (2026-12-23 ledger: lossless encoder timeout), so this job
gets the same limit. The queue's own check limit is 360 minutes.
