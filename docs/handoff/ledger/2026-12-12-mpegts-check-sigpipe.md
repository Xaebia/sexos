# Stream Tube mpegts check: no SIGPIPE false failure

Date: 2026-12-12
File: .github/workflows/ci.yml (media job, "Stream Tube builds against this FFmpeg")

#1446 added `nm -A libavformat.a | grep -q ' [DR] ff_mpegts_demuxer$'`. Steps run
under `bash -e -o pipefail`: grep -q exits at the first match, nm (still writing the
rest of the archive's symbols) dies with SIGPIPE, the pipeline fails, and the step
printed "FFmpeg was built without the mpegts demuxer" although the symbol is there.
Every merge-group run failed on it from 2026-12-11 ~22:30Z (the media job only runs
in full/merge-group scope, so #1446's own PR run never hit it).

Fix: read nm's output into a variable, then grep it. On a real miss the step now
also prints any mpegts symbols it did find. Same bug class as apt_install.sh's
`apt-cache policy | grep -q` (2026-12-10).

## Second cause: stale FFmpeg saved under the new key (the real one)
The SIGPIPE fix alone still failed (group run 48935190570: no mpegts symbol at all).
Master run 48878374903, job "Build and boot the image once": the FFmpeg cache
missed for the new key `ffmpeg-false-1948e69b…`, but "Build FFmpeg for programs"
took 16 ms. target/ffmpeg was already there from the restored target cache (its
`!target/ffmpeg` exclusion does not keep the files out), the old libraries passed
every check, and actions/cache then saved them under the new key. Every later job
got the pre-#1446 FFmpeg without mpegts.

Fix (.github/actions/setup/action.yml): the build step stamps
target/ffmpeg/sexos-build-scripts with the sha256 of the six build scripts and
rebuilds when the stamp differs. The stamp is a cache path, so the cache version
changes and the poisoned entry is no longer used.
