# CI: apt installs survive a bad mirror (2026-12-10)

Why: merge-queue runs on 2026-12-10 failed in "Proof builds" and "Phone link and maps"
with "Unable to locate package cmake / qemu-system-x86 / ripgrep / xorriso" (e.g. run
48557993905, job 149224569608): `apt-get update -qq` returned 0 in about a second with
empty or half-synced lists, and the install failed. The queue dropped good PRs (#1138,
probably #1193) for it.

Change: scripts/ci/apt_install.sh PKG... replaces every `apt-get update` + `apt-get
install` in the setup action, ci.yml, sysroot.yml and selfbuild-guest.yml:
- no update at all when every package already has a candidate (saves a few seconds);
- otherwise update with APT::Update::Error-Mode=any, check candidates again, and on a
  miss wipe /var/lib/apt/lists, switch mirror (azure.archive -> archive -> us.archive),
  wait and retry, 4 tries, then print the sources and fail;
- the install retries 3 times with a list refresh in between;
- keeps the 30 s connection timeout and 5 retries from PR #433.
Tested in an Ubuntu 24.04 container: known package installs without an update, unknown
package fails after 4 tries with the mirror switch logged.
