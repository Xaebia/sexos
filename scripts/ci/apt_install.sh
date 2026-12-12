#!/usr/bin/env bash
# apt_install.sh PKG... — install Ubuntu packages on a CI runner, surviving a bad mirror.
#
# 2026-12-10: merge-queue runs failed in "Proof builds" and "Phone link and maps" with
# "Unable to locate package cmake / qemu-system-x86 / ripgrep" right after a silent
# `apt-get update -qq` that left the package lists empty or half-synced (the runner's
# Azure mirror). Good PRs left the queue for it. Now:
#   * if every package already has an install candidate, install without updating;
#   * otherwise update (errors fatal, not silent), check candidates again, and on a miss
#     wipe the lists, switch to the next mirror, wait and retry (4 tries);
#   * the install itself retries too (a mirror can drop a file mid-download).
set -uo pipefail
[ $# -gt 0 ] || { echo "usage: $0 PKG..." >&2; exit 2; }
export DEBIAN_FRONTEND=noninteractive
conf=/etc/apt/apt.conf.d/99sexos-ci-net
[ -f "$conf" ] || printf 'Acquire::http::Timeout "30";\nAcquire::https::Timeout "30";\nAcquire::Retries "5";\n' | sudo tee "$conf" >/dev/null
sudo rm -f /var/lib/man-db/auto-update

missing() {
  local p out=()
  for p in "$@"; do
    # Read the whole answer first: grep -q quitting early would SIGPIPE apt-cache and,
    # under pipefail, count a known package as missing.
    local pol; pol="$(apt-cache policy "$p" 2>/dev/null)"
    [[ "$pol" =~ Candidate:\ [^\(] ]] || out+=("$p")
  done
  echo "${out[*]}"
}

# Ubuntu runners name their mirror in sources.list and/or deb822 .sources files.
switch_mirror() {
  local from="$1" to="$2" f
  for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
    [ -f "$f" ] && sudo sed -i "s#$from#$to#g" "$f"
  done
}

# Runner image ubuntu-26.04 20261207.23 shipped with no Ubuntu archive in its apt sources
# (only packages.microsoft.com), so nothing resolved however often apt retried; images up
# to 20261129.15 were fine. If no Ubuntu archive is configured, add the standard one.
if ! grep -rqsE 'archive\.ubuntu\.com|ports\.ubuntu\.com' /etc/apt/sources.list /etc/apt/sources.list.d/; then
  . /etc/os-release
  key=/usr/share/keyrings/ubuntu-archive-keyring.gpg
  echo "[apt] no Ubuntu archive in apt sources (${VERSION_CODENAME:-?}): adding ubuntu.sources"
  {
    printf 'Types: deb\nURIs: http://azure.archive.ubuntu.com/ubuntu/\nSuites: %s %s-updates %s-backports\nComponents: main universe restricted multiverse\n' \
      "$VERSION_CODENAME" "$VERSION_CODENAME" "$VERSION_CODENAME"
    [ -f "$key" ] && printf 'Signed-By: %s\n' "$key"
    printf '\nTypes: deb\nURIs: http://security.ubuntu.com/ubuntu/\nSuites: %s-security\nComponents: main universe restricted multiverse\n' "$VERSION_CODENAME"
    [ -f "$key" ] && printf 'Signed-By: %s\n' "$key"
  } | sudo tee /etc/apt/sources.list.d/ubuntu.sources >/dev/null
  sudo rm -rf /var/lib/apt/lists/*
fi

mirrors=(azure.archive.ubuntu.com archive.ubuntu.com us.archive.ubuntu.com)
current=""
for m in "${mirrors[@]}"; do
  if grep -rqs "$m" /etc/apt/sources.list /etc/apt/sources.list.d/; then current="$m"; break; fi
done

miss="$(missing "$@")"
attempt=1
while [ -n "$miss" ]; do
  echo "[apt] attempt $attempt: no candidate yet for: $miss"
  if [ "$attempt" -gt 1 ]; then
    sudo rm -rf /var/lib/apt/lists/*
    if [ -n "$current" ]; then
      next="${mirrors[$(( attempt - 1 ))]:-archive.ubuntu.com}"
      if [ "$next" != "$current" ]; then
        echo "[apt] switching mirror $current -> $next"
        switch_mirror "$current" "$next"; current="$next"
      fi
    fi
    sleep $(( attempt * 10 ))
  fi
  sudo apt-get update -o APT::Update::Error-Mode=any 2>&1 | grep -vE '^(Hit|Get|Ign):' || true
  miss="$(missing "$@")"
  [ -z "$miss" ] && break
  if [ "$attempt" -ge 4 ]; then
    echo "[apt] still no candidate after $attempt tries: $miss" >&2
    grep -rhs '^[^#]' /etc/apt/sources.list /etc/apt/sources.list.d/ >&2 || true
    exit 100
  fi
  attempt=$(( attempt + 1 ))
done

for try in 1 2 3; do
  if sudo apt-get install -y -qq --no-install-recommends "$@"; then exit 0; fi
  echo "[apt] install failed (try $try); refreshing lists and retrying"
  sleep $(( try * 10 ))
  sudo apt-get update -qq || true
done
exit 100
