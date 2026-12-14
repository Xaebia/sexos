#!/usr/bin/env bash
# ci_paths.sh [--scoped-planner] JOB EVENT [BASE] — does this change need CI job JOB? Prints true or false.
# ci_paths.sh [--scoped-planner] --skips EVENT [BASE] — the narrowed jobs this change does not need,
#   one line, comma separated with a comma at each end (",a,b," or ","), for `contains()`
#   in ci.yml.
#
# Opt-in scoped gate planner: pass `--scoped-planner` or set `SEXOS_CI_SCOPED_PLANNER=1`
# to delegate skip planning to `python3 scripts/ci_scoped_gates.py` (organ-scoped QEMU
# gates + kernel/ABI/workflow/unknown fail-safe). Any planner or Python failure falls
# back safely to empty skips ("," / full suite). When unset, default behavior is 100%
# unchanged.
#
# For heavy jobs whose inputs are narrow (scripts/ci_paths.conf lists the path patterns
# per job). Only pull requests are narrowed: every other event (master push, nightly,
# manual) needs every job, so the nightly full run still runs them all and catches
# anything a pattern missed. A job with no patterns, or a diff that cannot be read, is
# needed.
#
# Two kinds of job in the conf:
#   plain patterns (llvm-sexos)  the job is needed only when a changed file matches one
#   +/- patterns (system jobs)   per changed file the first matching line decides (+
#                                needs the job, - does not); a file no line matches
#                                needs it. The job is needed when any changed file does.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
CONF=${CI_PATHS_CONF:-scripts/ci_paths.conf}
shopt -s extglob globstar

changed_files() {
  mapfile -t changed < <(git diff --no-renames --name-only "${1:-HEAD^1}" HEAD) || return 1
  [[ ${#changed[@]} -gt 0 ]]
}

# needs JOB: 0 (needed) or 1 (not needed), from the conf and ${changed[@]}.
needs() {
  local job=$1 path pat line
  mapfile -t pats < <(awk -v j="$job" '$1 == j { print $2 }' "$CONF")
  [[ ${#pats[@]} -gt 0 ]] || return 0
  if [[ ${pats[0]} == [+-]* ]]; then
    for path in "${changed[@]}"; do
      line=+
      for pat in "${pats[@]}"; do
        # shellcheck disable=SC2053  # the pattern is a glob on purpose
        if [[ "$path" == ${pat:1} ]]; then line=${pat:0:1}; break; fi
      done
      if [[ $line == + ]]; then echo "[ci.paths] $job: $path" >&2; return 0; fi
    done
    echo "[ci.paths] $job: every one of ${#changed[@]} changed files leaves it out" >&2
    return 1
  fi
  for path in "${changed[@]}"; do
    for pat in "${pats[@]}"; do
      # shellcheck disable=SC2053
      if [[ "$path" == $pat ]]; then echo "[ci.paths] $job: $path" >&2; return 0; fi
    done
  done
  echo "[ci.paths] $job: none of ${#changed[@]} changed files are its inputs" >&2
  return 1
}

# scoped_planner_skips EVENT [BASE]: delegate skip calculation to scripts/ci_scoped_gates.py.
# Fail-safe: any error (non-PR event, unreadable/empty diff, missing Python or planner,
# non-zero exit, or malformed skip_csv) prints "," (empty skips / full suite) and returns 0.
scoped_planner_skips() {
  local event=$1 base=${2:-HEAD^1}
  local py=${SEXOS_CI_PYTHON:-python3}
  local planner="scripts/ci_scoped_gates.py"
  local plan_out="" skip_csv="" scope="" full_fallback="" merkle="" line

  if [[ "$event" != pull_request && "$event" != merge_group ]]; then
    echo ","
    return 0
  fi

  if ! changed_files "$base"; then
    echo "[ci.paths] scoped-planner: diff against '$base' unreadable or empty; falling back to full suite" >&2
    echo ","
    return 0
  fi

  if ! command -v "$py" >/dev/null 2>&1; then
    echo "[ci.paths] scoped-planner: '$py' unavailable; falling back to full suite" >&2
    echo ","
    return 0
  fi

  if [[ ! -f "$planner" ]]; then
    echo "[ci.paths] scoped-planner: '$planner' not found; falling back to full suite" >&2
    echo ","
    return 0
  fi

  if ! plan_out=$("$py" "$planner" \
        --repo-root "$PWD" \
        --conf "$CONF" \
        --event "$event" \
        --base-ref "$base" \
        --head-ref HEAD); then
    echo "[ci.paths] scoped-planner: planner failed; falling back to full suite" >&2
    echo ","
    return 0
  fi

  while IFS= read -r line; do
    case "$line" in
      skip_csv=*)         skip_csv=${line#skip_csv=} ;;
      scope=*)            scope=${line#scope=} ;;
      full_fallback=*)    full_fallback=${line#full_fallback=} ;;
      merkle_cache_key=*) merkle=${line#merkle_cache_key=} ;;
    esac
  done <<< "$plan_out"

  if [[ ! "$skip_csv" =~ ^,([A-Za-z0-9_-]+,)*$ ]]; then
    echo "[ci.paths] scoped-planner: malformed skip_csv '${skip_csv}'; falling back to full suite" >&2
    echo ","
    return 0
  fi

  echo "[ci.paths] scoped-planner: scope=${scope:-unknown} full_fallback=${full_fallback:-unknown} merkle=${merkle:-none}" >&2
  echo "$skip_csv"
}

SCOPED_PLANNER=0
if [[ "${SEXOS_CI_SCOPED_PLANNER:-0}" == "1" ]]; then
  SCOPED_PLANNER=1
fi

MODE=job
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --scoped-planner)
      SCOPED_PLANNER=1
      shift
      ;;
    --skips)
      MODE=skips
      shift
      ;;
    --)
      shift
      ARGS+=("$@")
      break
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ "$MODE" == skips ]]; then
  event="${ARGS[0]:?usage: ci_paths.sh [--scoped-planner] --skips EVENT [BASE]}"
  base="${ARGS[1]:-}"
  if [[ "$SCOPED_PLANNER" == 1 ]]; then
    scoped_planner_skips "$event" "$base"
    exit 0
  fi
  out=","
  if [[ "$event" == pull_request || "$event" == merge_group ]] && changed_files "$base"; then
    for job in $(awk '!/^#/ && NF >= 2 { print $1 }' "$CONF" | awk '!seen[$0]++'); do
      needs "$job" || out+="$job,"
    done
  fi
  echo "$out"
  exit 0
fi

job="${ARGS[0]:?usage: ci_paths.sh [--scoped-planner] JOB EVENT [BASE]}"
event="${ARGS[1]:?usage: ci_paths.sh [--scoped-planner] JOB EVENT [BASE]}"
base="${ARGS[2]:-}"
[[ "$event" == pull_request || "$event" == merge_group ]] || { echo true; exit 0; }
if [[ "$SCOPED_PLANNER" == 1 ]]; then
  skip_csv="$(scoped_planner_skips "$event" "$base")"
  if [[ "$skip_csv" == *",$job,"* ]]; then
    echo false
  else
    echo true
  fi
  exit 0
fi
changed_files "$base" || { echo true; exit 0; }
if needs "$job"; then echo true; else echo false; fi
