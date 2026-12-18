# x17_release.py always removes its work folder

The release script downloads the ~840 MB `sexos-image` artifact into an `x17-release-*`
temp folder. It removed the folder only on success, so failed installs (download, tar,
signing, OTA) left it behind on the Mac, whose disk was at 19 GB free on 2026-12-18.
Now an atexit hook removes it on every exit, and each run first removes `x17-release-*`
folders older than 2 h left by killed runs.
