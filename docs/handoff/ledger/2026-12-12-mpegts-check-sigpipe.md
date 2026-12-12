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
