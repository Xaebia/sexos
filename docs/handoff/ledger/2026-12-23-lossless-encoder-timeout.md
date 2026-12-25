# Lossless encoder guest proof: 210 minute limit

2026-12-23. Merge queue groups for 1598 and 1686 (runs 51370786709, 51370880726)
were cancelled when "Lossless encoder guest proof" reached its 120 minute limit
inside the FilmCraft step. Cold run: the `recording` target cache and the
`ffmpeg-true-*` cache were missing (only master runs save them; GitHub evicts
caches when the repository's 10 GB fills), so setup took 21 min (8 warm),
"Independent decoder" 45 min (15 s warm) and the recording candidate 40 min
(21 warm). A warm run takes 55 min. The limit is now 210 minutes, under the
queue's 360 minute check timeout.

Same day: this PR's own image build (run 51401689885) found no cache at all:
target-image, ffmpeg-false and libcxx all missed, and the build step hit its
105 minute stop. The image job is now 210 minutes, with the build step stopping
at 195, so a fully cold build finishes and saves the master cache again.

12-24: queue group run 51517171431 (1535) lost "Host kernel-model regressions (2/3)" at its 30 minute limit after 18 minutes of setup; GitHub runners now get 50.
