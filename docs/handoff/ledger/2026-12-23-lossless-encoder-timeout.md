# Lossless encoder guest proof: 210 minute limit

2026-12-23. Merge queue groups for 1598 and 1686 (runs 51370786709, 51370880726)
were cancelled when "Lossless encoder guest proof" reached its 120 minute limit
inside the FilmCraft step. Cold run: the `recording` target cache and the
`ffmpeg-true-*` cache were missing (only master runs save them; GitHub evicts
caches when the repository's 10 GB fills), so setup took 21 min (8 warm),
"Independent decoder" 45 min (15 s warm) and the recording candidate 40 min
(21 warm). A warm run takes 55 min. The limit is now 210 minutes, under the
queue's 360 minute check timeout.
