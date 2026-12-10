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

## Root cause: one broken ubuntu-26.04 runner image (same day)
This PR's first run failed the same way, and the script's diagnostics showed why: runner
image ubuntu-26.04 20261207.23 has no Ubuntu archive in its apt sources (only
packages.microsoft.com, resolute), so nothing resolves. Master's green runs use ubuntu-26.04
20261129.15, which is fine, and master's code already relies on 26.04 (Pillow's
get_flattened_data, clang for the libc++ 20 headers), so pinning ubuntu-24.04 broke three
gates (tried and reverted). Instead apt_install.sh adds the standard ubuntu.sources for the
image's codename when no Ubuntu archive is configured. Tested by removing the sources in an
Ubuntu 24.04 container: the file is added and the package installs.
