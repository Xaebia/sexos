#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""2-minute Tether hot-swap micro-trains for x17 (Kintsugi Seam 9, Slice 1).

Classifies a PR's changed files strictly fail-closed:
  - MICRO_TRAIN: changes limited to known hot-swappable userspace server(s) captured
    by kernel/src/init.rs (`service_restart::capture`) and/or standalone program ELF(s)
    installed to `iso_root/programs/*` (pushed to `/bin/*`), plus their own tests,
    markdown docs under `docs/`, and `scripts/x17/checks/pr-<N>.toml`.
  - FULL_TRAIN (P3): ANY touch to `kernel/`, `kernel-arm64/`, `limine`,
    `spec/abi_inputs.d/`, `crates/sex-pdx/`, `crates/organza/`, bootloader, firmware,
    Cargo lock/core manifests, non-hot-restartable servers (e.g. `silkbar`, `sexuvc`),
    boot-embedded non-restartable apps (e.g. `spindle`, `kaleidoscope`), unknown paths,
    invalid/traversal paths, or a missing/invalid check manifest.

For eligible MICRO_TRAIN PRs on a tethered x17, this script:
  1. Enforces the 10-swap warm-reboot guard (sends Spindle `restart` and waits for
     tether reconnect before exceeding 10 consecutive swaps since boot).
  2. Restores baseline `x17-proven` ELF(s) for dirty targets from previous micro-swaps
     before pushing the PR's new ELF(s) and running its check.
  3. Builds only the changed server/program ELF(s) using exact stage definitions from
     `sexos_build_spec.toml` (manifest, target, build_std, rustflags).
  4. Uploads servers with `tether_host.py push-server NAME ELF` (<= 8 MiB) and programs
     with `tether_host.py push-file ELF /bin/NAME` (<= 16 MiB).
  5. Waits for the tether to remain/re-attach connected. Any push failure, oversized ELF,
     missing baseline, or tether re-attach timeout is classified as
     `PROMOTE_TO_FULL_TRAIN` (exit 2), never silently passing.
  6. Runs `scripts/x17/run_checks.py --check scripts/x17/checks/pr-<N>.toml`.

Exit codes:
  0  PASS (live run succeeded) or clean --dry-run (receipt written; passed=false)
  1  BUILD_FAILED, CHECK_FAILED, or CLI/config error
  2  PROMOTE_TO_FULL_TRAIN (live run must fall back to the full ISO train)

Usage:
  micro_train.py classify --files PATH ... [--pr N] [--check PATH] [--json PATH]
  micro_train.py classify --git-diff BASE HEAD [--pr N] [--check PATH] [--json PATH]
  micro_train.py run (--files ... | --git-diff BASE HEAD) --pr N [--dry-run] [--json PATH]
                     [--baseline-dir DIR] [--state-file PATH] [--tether-host PATH]
                     [--tether-dir DIR] [--target-dir DIR] [--out DIR] [--wait-tether S]
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
    sys.exit('micro_train.py needs Python 3.11+ (tomllib)')

ROOT = Path(__file__).resolve().parents[2]
BUILD_SPEC = 'sexos_build_spec.toml'
RUN_CHECKS_SCRIPT = Path(__file__).resolve().parent / 'run_checks.py'

RECEIPT_SCHEMA = 'sexos.x17_micro_train/1'
STATE_SCHEMA = 'sexos.x17_micro_train_state/1'

MAX_SWAPS_BEFORE_REBOOT = 10
HOTSWAP_MAX_BYTES = 8 * 1024 * 1024   # sex_pdx::crash_log::HOTSWAP_MAX_BYTES
PUSHFILE_MAX_BYTES = 16 * 1024 * 1024  # sex_pdx::crash_log::PUSHFILE_MAX_BYTES
RESTART_COMMAND = 'restart'           # apps/spindle/src/main.rs:902

# Exact 12 Tether-safe restartable services captured by kernel/src/init.rs (`service_restart::capture`)
# and mapped in crates/sex-pdx/src/crash_log.rs (`server_pd_by_name`).
# `servers/sexnet` (PD 13) IS kernel-restartable, but is excluded below because hot-swapping it
# drops the active Tether TCP transport mid-swap.
HOT_SWAPPABLE_SERVERS = {
    'servers/sexdisplay': ('sexdisplay', 1),
    'apps/sexdrive': ('sexdrive', 2),
    'servers/silk-shell': ('silk-shell', 3),
    'servers/sexinput': ('sexinput', 4),
    'servers/sexusb': ('sexusb', 5),
    'servers/sexbell': ('sexbell', 10),
    'servers/sexfiles': ('sexfiles', 11),
    'servers/sexacpi': ('sexacpi', 50),
    'servers/denim': ('denim', 51),
    'servers/cufflinks': ('cufflinks', 52),
    'servers/sexgpu-nv': ('sexgpu-nv', 53),
    'servers/saddle': ('saddle', 54),
}

# Kernel-restartable server excluded from live Tether micro-trains because swapping it drops Tether.
TETHER_TRANSPORT_SERVERS = {
    'servers/sexnet': ('sexnet', 13),
}

# Known non-hot-restartable servers (not captured by `service_restart::capture`).
NON_HOT_RESTARTABLE_SERVERS = {
    'servers/silkbar',
    'servers/linen',
    'servers/quil',
    'servers/sexstore',
    'servers/sext',
    'servers/sexuvc',
    'servers/collar',
    'servers/patchwork',
    'servers/sexinit',
    'servers/soma',
    'servers/tuxedo',
    'servers/ui',
    'servers/sexshop',
    'servers/sex-acquire',
    'servers/sex-agent',
    'servers/sex-comms',
    'servers/sex-debrid',
    'servers/sex-edge',
    'servers/sex-media-srv',
    'servers/sex-vault',
}

# Boot-embedded apps not captured by `service_restart::capture` (incl. Spindle, which hosts tether).
BOOT_EMBEDDED_NON_RESTARTABLE_APPS = {
    'apps/spindle',
    'apps/kaleidoscope',
    'apps/purple-scanout',
    'apps/hello',
}

P3_EXACT_REASONS = {
    'spec/abi_inputs.sha256': 'abi_pin',
    'Cargo.lock': 'toolchain_or_manifest',
    'Cargo.toml': 'toolchain_or_manifest',
    'rust-toolchain': 'toolchain_or_manifest',
    'rust-toolchain.toml': 'toolchain_or_manifest',
    'sexos_build_spec.toml': 'toolchain_or_manifest',
    'sexos_contract.toml': 'toolchain_or_manifest',
}

MANIFEST_OR_TOOLCHAIN_NAMES = frozenset({
    'Cargo.toml',
    'Cargo.lock',
    'rust-toolchain',
    'rust-toolchain.toml',
    'build.rs',
})

P3_PREFIX_REASONS = (
    ('kernel/', 'kernel_change'),
    ('kernel-arm64/', 'kernel_change'),
    ('crates/sex-pdx/', 'abi_crate:sex-pdx'),
    ('crates/organza/', 'abi_crate:organza'),
    ('crates/sex-init/', 'boot_or_firmware'),
    ('spec/abi_inputs.d/', 'abi_pin'),
    ('spec/', 'spec_change'),
    ('firmware/', 'boot_or_firmware'),
    ('bootloader/', 'boot_or_firmware'),
    ('iso_root/', 'boot_or_firmware'),
    ('tools/sexbuild/', 'boot_or_firmware'),
    ('.cargo/', 'toolchain_or_manifest'),
    ('.github/', 'ci_workflow'),
    ('crates/', 'shared_crate'),
    ('vendor/', 'vendor_change'),
)

SAFE_PATH_RE = re.compile(r'^[A-Za-z0-9._/@+\-]+$')
SAFE_GIT_REF_RE = re.compile(r'^[A-Za-z0-9._/@+\-\^~{}]+$')
CHECK_PR_RE = re.compile(r'^scripts/x17/checks/pr-([0-9]+)\.toml$')
TOOLCHAIN_FILE_RE = re.compile(r'^(x86_64|aarch64)-sex[^/]*\.json$')


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def default_tether_host(repo_root=ROOT):
    work = Path.home() / 'Projects/Sex/sexwork/tether/tether_host.py'
    return work if work.exists() else Path(repo_root) / 'scripts/tether_host.py'


def default_tether_dir():
    if os.environ.get('SEXOS_TETHER_DIR'):
        return Path(os.environ['SEXOS_TETHER_DIR'])
    work = Path.home() / 'Projects/Sex/sexwork/tether/logs'
    return work if work.exists() else Path('tether-logs')


def default_state_file(tether_dir):
    return Path(tether_dir) / 'micro_train_state.json'


def validate_changed_path(raw):
    """Return (clean_path, None) or (None, reason) strictly fail-closed."""
    if not isinstance(raw, str) or not raw:
        return None, 'empty'
    if raw != raw.strip():
        return None, 'whitespace'
    if raw.startswith('/') or raw.startswith('~'):
        return None, 'absolute_path'
    if '\\' in raw:
        return None, 'backslash'
    if any(ord(ch) < 0x20 or ord(ch) == 0x7f for ch in raw):
        return None, 'control_char'
    if re.match(r'^[A-Za-z]:', raw):
        return None, 'drive_prefix'
    if not SAFE_PATH_RE.match(raw):
        return None, 'unsafe_chars'
    parts = raw.split('/')
    for part in parts:
        if not part:
            return None, 'empty_segment'
        if part in ('.', '..'):
            return None, 'path_traversal'
        if part.startswith('-'):
            return None, 'leading_dash'
    return raw, None


def validate_git_ref(raw):
    """Return (clean_ref, None) or (None, reason) preventing git flag/range injection."""
    if not isinstance(raw, str) or not raw:
        return None, 'empty_ref'
    if raw != raw.strip():
        return None, 'whitespace_ref'
    if raw.startswith('-'):
        return None, 'leading_dash_ref'
    if '..' in raw:
        return None, 'range_in_ref'
    if any(ord(ch) < 0x20 or ord(ch) == 0x7f for ch in raw):
        return None, 'control_char_ref'
    if not SAFE_GIT_REF_RE.match(raw):
        return None, 'unsafe_chars_ref'
    return raw, None


def _crate_bin_names(repo_root, manifest_rel):
    """Collect declared [[bin]] and implicit src/bin/*.rs names for a crate manifest."""
    mp = Path(repo_root) / manifest_rel
    names = set()
    if mp.is_file():
        try:
            ct = tomllib.loads(mp.read_text(encoding='utf-8'))
            for b in ct.get('bin', []):
                if isinstance(b, dict) and b.get('name'):
                    names.add(str(b['name']))
        except (OSError, tomllib.TOMLDecodeError):
            pass
    src_bin = mp.parent / 'src' / 'bin'
    if src_bin.is_dir():
        for entry in src_bin.iterdir():
            if entry.suffix == '.rs':
                names.add(entry.stem)
    return names


def load_build_spec(repo_root=ROOT):
    """Parse sexos_build_spec.toml into safe single-binary targets and blocked coupled crates."""
    repo_root = Path(repo_root)
    spec_path = repo_root / BUILD_SPEC
    data = tomllib.loads(spec_path.read_text(encoding='utf-8'))
    stages = data.get('stage', [])
    default_target = data.get('spec', {}).get('target') or 'x86_64-sex.json'

    all_consumed = {
        ci for s in stages
        for ci in s.get('consumed_inputs', [])
        if isinstance(ci, str) and ci
    }
    copy_file_srcs = {
        Path(s['src']).as_posix()
        for s in stages
        if s.get('action') == 'copy_file' and isinstance(s.get('src'), str) and s['src']
    }

    stages_by_dir = defaultdict(list)
    for stage in stages:
        if stage.get('action') != 'cargo_manifest':
            continue
        manifest = stage.get('manifest')
        dest = stage.get('dest_artifact')
        source = stage.get('source_artifact')
        if not manifest or not dest or not source:
            continue
        crate_dir = str(Path(manifest).parent.as_posix())
        stages_by_dir[crate_dir].append(stage)

    targets = {}
    blocked = {}
    for crate_dir, crate_stages in stages_by_dir.items():
        if crate_dir in TETHER_TRANSPORT_SERVERS:
            blocked[crate_dir] = f'tether_transport:{TETHER_TRANSPORT_SERVERS[crate_dir][0]}'
            continue
        # SHA-pin / consumed_inputs coupling: fail closed for both producer and consumer.
        for s in crate_stages:
            sid = s.get('id', crate_dir)
            if s.get('consumed_inputs'):
                blocked[crate_dir] = f'consumed_inputs_coupled:{sid}'
                break
            if s.get('dest_artifact') in all_consumed:
                blocked[crate_dir] = f'sha_pinned_input:{sid}'
                break
        if crate_dir in blocked:
            continue

        # Multi-stage crate directories (e.g. apps/hum, apps/leather-samples) fail closed.
        if len(crate_stages) > 1:
            blocked[crate_dir] = f'multi_binary_crate:{crate_dir}'
            continue

        stage = crate_stages[0]
        target_spec = stage.get('target') or default_target
        profile = stage.get('profile') or 'release'
        source = stage['source_artifact']
        dest = stage['dest_artifact']
        bin_names = _crate_bin_names(repo_root, stage['manifest'])
        if len(bin_names) > 1:
            blocked[crate_dir] = f'multi_binary_crate:{crate_dir}'
            continue
        # Any copy_file stage consuming a binary built by this crate couples them together.
        triple_dir = _target_triple_dir(target_spec)
        candidate_srcs = {Path(source).as_posix()} | {
            f'target/{triple_dir}/{profile}/{bn}' for bn in bin_names
        }
        if candidate_srcs & copy_file_srcs:
            blocked[crate_dir] = f'copy_file_coupled:{crate_dir}'
            continue

        build_std = stage.get('build_std') or 'core,compiler_builtins,alloc'
        rustflags = stage.get('rustflags') or ''
        if crate_dir in HOT_SWAPPABLE_SERVERS:
            server_name, pd = HOT_SWAPPABLE_SERVERS[crate_dir]
            targets[crate_dir] = {
                'kind': 'server',
                'crate_dir': crate_dir,
                'name': server_name,
                'pd': pd,
                'stage_id': stage.get('id', ''),
                'manifest': stage['manifest'],
                'target': target_spec,
                'build_std': build_std,
                'profile': profile,
                'rustflags': rustflags,
                'source_artifact': source,
                'dest_artifact': dest,
                'remote_path': None,
                'max_bytes': HOTSWAP_MAX_BYTES,
            }
        elif dest.startswith('iso_root/programs/'):
            prog_name = Path(dest).name
            targets[crate_dir] = {
                'kind': 'program',
                'crate_dir': crate_dir,
                'name': prog_name,
                'pd': None,
                'stage_id': stage.get('id', ''),
                'manifest': stage['manifest'],
                'target': target_spec,
                'build_std': build_std,
                'profile': profile,
                'rustflags': rustflags,
                'source_artifact': source,
                'dest_artifact': dest,
                'remote_path': f'/bin/{prog_name}',
                'max_bytes': PUSHFILE_MAX_BYTES,
            }
    return {'targets': targets, 'blocked': blocked}


def load_build_targets(repo_root=ROOT):
    """Index safe single-binary swappable build targets from sexos_build_spec.toml."""
    return load_build_spec(repo_root)['targets']


def _validate_check_manifest(rel_or_abs, repo_root):
    """Return (resolved_path_str, None) or (None, reason)."""
    p = Path(rel_or_abs)
    full = p if p.is_absolute() else Path(repo_root) / p
    if full.is_symlink():
        return None, 'invalid_check_manifest:symlink'
    if not full.is_file():
        return None, 'missing_check_manifest'
    try:
        parsed = tomllib.loads(full.read_text(encoding='utf-8'))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        return None, f'invalid_check_manifest:{exc}'
    steps = parsed.get('step')
    if not isinstance(steps, list) or not steps:
        return None, 'invalid_check_manifest:no_steps'
    return str(rel_or_abs), None


def _classify_single_path(path, build_targets, blocked_crates, pr_number, check_path=None):
    """Return (category, value_or_reason) for a validated repo-relative path."""
    lower = path.lower()
    parts = path.split('/')
    fname = parts[-1]

    if path in P3_EXACT_REASONS:
        return 'promote', P3_EXACT_REASONS[path]
    if fname in MANIFEST_OR_TOOLCHAIN_NAMES:
        return 'promote', f'manifest_or_toolchain:{fname}'
    if '.cargo' in parts:
        return 'promote', 'cargo_config'
    if 'limine' in lower:
        return 'promote', 'bootloader_limine'
    if TOOLCHAIN_FILE_RE.match(fname):
        return 'promote', 'toolchain_or_manifest'
    for prefix, reason in P3_PREFIX_REASONS:
        if path.startswith(prefix):
            return 'promote', reason

    # Check manifest handling: only this PR's pr-<N>.toml is allowed.
    m = CHECK_PR_RE.match(path)
    if m:
        if pr_number is not None:
            if int(m.group(1)) == int(pr_number):
                return 'check', path
            return 'promote', f'other_pr_check:{path}'
        if check_path is not None and Path(check_path).as_posix() == path:
            return 'check', path
        return 'promote', f'other_pr_check:{path}'
    if path.startswith('scripts/'):
        return 'promote', 'scripts_change'

    # Pure markdown docs under docs/.
    if path.startswith('docs/') and path.endswith('.md'):
        return 'doc', path

    # Explicit tether-transport exclusion, non-hot-restartable servers, and boot-embedded apps.
    if len(parts) >= 2:
        top2 = f'{parts[0]}/{parts[1]}'
        if top2 in TETHER_TRANSPORT_SERVERS:
            return 'promote', f'tether_transport:{TETHER_TRANSPORT_SERVERS[top2][0]}'
        if top2 in NON_HOT_RESTARTABLE_SERVERS:
            return 'promote', f'non_hot_restartable:{parts[1]}'
        if top2 in BOOT_EMBEDDED_NON_RESTARTABLE_APPS:
            return 'promote', f'boot_embedded_non_restartable:{parts[1]}'
        if top2 in blocked_crates:
            return 'promote', blocked_crates[top2]
        if top2 in build_targets:
            if 'build' in parts[2:-1]:
                return 'promote', f'build_script_dir:{top2}'
            return 'target', top2

    return 'promote', 'unknown_path'


def classify_diff(
    changed_files,
    repo_root=ROOT,
    pr_number=None,
    check_path=None,
    build_targets=None,
    blocked_crates=None,
    forced_promote_reasons=(),
):
    """Fail-closed PR diff classifier. Returns structured classification dict."""
    repo_root = Path(repo_root)
    promote_reasons = []
    seen_reasons = set()
    normalized_files = []
    matched_target_dirs = set()
    check_candidates = []
    doc_files = []

    def add_reason(reason):
        if reason not in seen_reasons:
            seen_reasons.add(reason)
            promote_reasons.append(reason)

    for reason in forced_promote_reasons:
        add_reason(reason)

    if build_targets is None or blocked_crates is None:
        try:
            spec = load_build_spec(repo_root)
            if build_targets is None:
                build_targets = spec['targets']
            if blocked_crates is None:
                blocked_crates = spec['blocked']
        except (OSError, tomllib.TOMLDecodeError) as exc:
            add_reason(f'build_spec_unreadable:{exc}')
            build_targets = {} if build_targets is None else build_targets
            blocked_crates = {} if blocked_crates is None else blocked_crates

    if not changed_files:
        add_reason('empty_diff')

    for raw in changed_files:
        clean, bad = validate_changed_path(raw)
        if bad is not None:
            add_reason(f'invalid_path:{bad}:{raw!r}')
            continue
        normalized_files.append(clean)
        # Never allow a symlinked path inside the checkout to bypass prefix guards.
        candidate = repo_root / clean
        if candidate.is_symlink():
            add_reason(f'symlink_path:{clean}')
            continue
        cat, val = _classify_single_path(clean, build_targets, blocked_crates, pr_number, check_path=check_path)
        if cat == 'promote':
            add_reason(f'{val}:{clean}')
        elif cat == 'target':
            matched_target_dirs.add(val)
        elif cat == 'check':
            check_candidates.append(val)
        elif cat == 'doc':
            doc_files.append(val)

    if not matched_target_dirs and changed_files:
        add_reason('no_swappable_targets')

    # Resolve & validate the check manifest (required, fail-closed).
    resolved_check = None
    if check_path is not None:
        resolved_check, err = _validate_check_manifest(check_path, repo_root)
        if err:
            add_reason(err)
    elif pr_number is not None:
        expected_rel = f'scripts/x17/checks/pr-{int(pr_number)}.toml'
        resolved_check, err = _validate_check_manifest(expected_rel, repo_root)
        if err:
            add_reason(err)
    elif len(check_candidates) == 1:
        resolved_check, err = _validate_check_manifest(check_candidates[0], repo_root)
        if err:
            add_reason(err)
    else:
        add_reason('missing_check_manifest')

    # Deterministic order: servers by PD first, then programs alphabetically.
    targets = [build_targets[d] for d in matched_target_dirs]
    targets.sort(key=lambda t: (0 if t['kind'] == 'server' else 1, t['pd'] or 0, t['name']))

    classification = 'MICRO_TRAIN' if (not promote_reasons and targets and resolved_check) else 'FULL_TRAIN'
    return {
        'classification': classification,
        'pr': pr_number,
        'changed_files': normalized_files,
        'targets': targets,
        'docs': sorted(doc_files),
        'check_file': resolved_check,
        'promote_reasons': promote_reasons,
    }


def _target_triple_dir(target_spec):
    return Path(target_spec).stem


def resolved_elf_path(target, target_dir):
    profile = target.get('profile') or 'release'
    return Path(target_dir) / _target_triple_dir(target['target']) / profile / Path(target['source_artifact']).name


def build_command_for_target(target, target_dir, repo_root=ROOT):
    """Build argv list + env dict grounded in sexos_build_spec.toml and sexbuild/driver.rs."""
    manifest_abs = str(Path(repo_root) / target['manifest'])
    target_abs = str(Path(repo_root) / target['target'])
    build_std = target.get('build_std') or 'core,compiler_builtins,alloc'
    profile = target.get('profile') or 'release'
    cmd = [
        'cargo', 'build', '--locked',
        '-Z', f'build-std={build_std}',
        '-Z', 'build-std-features=compiler-builtins-mem',
        '--manifest-path', manifest_abs,
        '--target', target_abs,
        '--profile', profile,
    ]
    extra_rf = target.get('rustflags') or ''
    rustflags = f'-C relocation-model=pic -C link-arg=-pie {extra_rf}'.strip()
    env = {'CARGO_TARGET_DIR': str(target_dir), 'RUSTFLAGS': rustflags}
    needs_std_src = Path(target['target']).name == 'x86_64-sex-std.json'
    return {
        'target': target['name'],
        'kind': target['kind'],
        'stage_id': target['stage_id'],
        'argv': cmd,
        'env': env,
        'needs_std_src': needs_std_src,
        'std_src_cmd': [sys.executable, str(Path(repo_root) / 'scripts/sex_std_source.py')] if needs_std_src else None,
        'elf_path': str(resolved_elf_path(target, target_dir)),
    }


def resolve_baseline_elf(target, baseline_dir):
    """Locate the baseline x17-proven ELF for a server or program target."""
    if not baseline_dir:
        return None
    base = Path(baseline_dir)
    dest = target['dest_artifact']  # e.g. iso_root/servers/sexbell or iso_root/programs/vellum
    candidates = [
        base / dest,
        base / dest.removeprefix('iso_root/'),
        base / target['name'],
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def push_command_for_target(target, elf_path, tether_host, tether_dir, push_wait=60):
    """Return exact tether_host.py argv for server hot-swap or program push."""
    base = [sys.executable, str(tether_host), '--dir', str(tether_dir)]
    if target['kind'] == 'server':
        return [*base, 'push-server', target['name'], str(elf_path), '--wait', str(push_wait)]
    return [*base, 'push-file', str(elf_path), target['remote_path'], '--wait', str(push_wait)]


def restart_command(tether_host, tether_dir):
    """Exact warm-reboot command using Spindle's `restart` verb (apps/spindle/src/main.rs:902)."""
    return [sys.executable, str(tether_host), '--dir', str(tether_dir), 'send', RESTART_COMMAND, '--wait', '10']


def check_command(check_file, tether_host, tether_dir, out_dir):
    return [
        sys.executable, str(RUN_CHECKS_SCRIPT),
        '--check', str(check_file),
        '--tether-host', str(tether_host),
        '--tether-dir', str(tether_dir),
        '--out', str(out_dir),
    ]


def load_state(state_file):
    """Load micro-train swap state. Corrupt state fails closed by forcing a warm reboot."""
    p = Path(state_file)
    default = {
        'schema': STATE_SCHEMA,
        'swaps_since_reboot': 0,
        'max_swaps_before_reboot': MAX_SWAPS_BEFORE_REBOOT,
        'dirty_servers': [],
        'dirty_programs': [],
        'last_reboot_at': None,
        'history': [],
        '_corrupt': False,
    }
    if not p.exists():
        return default
    try:
        data = json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        data = None
    if (
        not isinstance(data, dict)
        or data.get('schema') != STATE_SCHEMA
        or not isinstance(data.get('swaps_since_reboot'), int)
        or isinstance(data.get('swaps_since_reboot'), bool)
        or data.get('swaps_since_reboot') < 0
        or not isinstance(data.get('dirty_servers'), list)
        or not isinstance(data.get('dirty_programs'), list)
    ):
        corrupt = dict(default)
        corrupt['swaps_since_reboot'] = MAX_SWAPS_BEFORE_REBOOT
        corrupt['_corrupt'] = True
        return corrupt
    return {
        'schema': STATE_SCHEMA,
        'swaps_since_reboot': data['swaps_since_reboot'],
        'max_swaps_before_reboot': MAX_SWAPS_BEFORE_REBOOT,
        'dirty_servers': sorted({str(x) for x in data['dirty_servers'] if isinstance(x, str)}),
        'dirty_programs': sorted({str(x) for x in data['dirty_programs'] if isinstance(x, str)}),
        'last_reboot_at': data.get('last_reboot_at'),
        'history': data.get('history', [])[-50:] if isinstance(data.get('history'), list) else [],
        '_corrupt': False,
    }


def save_state(state_file, state):
    p = Path(state_file)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = {k: v for k, v in state.items() if not k.startswith('_')}
    payload = (json.dumps(out, indent=2) + '\n').encode('utf-8')
    fd, tmp_name = tempfile.mkstemp(dir=p.parent, prefix=f'.{p.name}.{os.getpid()}.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, p)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def needs_warm_reboot(state, pending_swap_count):
    """10-swap warm-reboot guard to prevent stale runtime drift across micro-swaps."""
    if state.get('_corrupt'):
        return True, 'corrupt_state'
    swaps = state['swaps_since_reboot']
    if swaps >= MAX_SWAPS_BEFORE_REBOOT:
        return True, f'swap_limit_reached:{swaps}>={MAX_SWAPS_BEFORE_REBOOT}'
    if swaps + pending_swap_count > MAX_SWAPS_BEFORE_REBOOT:
        return True, f'swap_batch_exceeds_limit:{swaps}+{pending_swap_count}>{MAX_SWAPS_BEFORE_REBOOT}'
    return False, ''


def _target_from_name(kind, name, build_targets):
    for t in build_targets.values():
        if t['kind'] == kind and t['name'] == name:
            return t
    return None


def plan_baseline_restores(state, warm_reboot_required, baseline_dir, build_targets, tether_host, tether_dir, push_wait=60):
    """Plan x17-proven baseline ELF restores BEFORE pushing new PR ELF(s).

    A warm reboot resets boot-embedded servers back to x17-proven, so dirty servers
    only need explicit restore when no reboot ran. Programs under `/bin` persist on
    disk across reboots, so dirty programs are ALWAYS restored from baseline.
    """
    servers_to_restore = [] if warm_reboot_required else sorted(state['dirty_servers'])
    programs_to_restore = sorted(state['dirty_programs'])
    plan = []
    missing = []
    for kind, names in (('server', servers_to_restore), ('program', programs_to_restore)):
        for name in names:
            target = _target_from_name(kind, name, build_targets)
            if target is None:
                missing.append(f'unknown_dirty_{kind}:{name}')
                continue
            elf = resolve_baseline_elf(target, baseline_dir)
            cmd_elf = str(elf) if elf is not None else f'<baseline>/{target["dest_artifact"]}'
            plan.append({
                'kind': kind,
                'name': name,
                'remote_path': target['remote_path'],
                'baseline_elf': str(elf) if elf is not None else None,
                'argv': push_command_for_target(target, cmd_elf, tether_host, tether_dir, push_wait=push_wait),
            })
            if elf is None:
                missing.append(f'missing_baseline_{kind}:{name}')
    return plan, missing


def read_tether_state(tether_dir):
    try:
        data = json.loads((Path(tether_dir) / 'state.json').read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def tether_connected(tether_dir):
    return bool(read_tether_state(tether_dir).get('connected'))


def tether_session_key(tether_dir):
    data = read_tether_state(tether_dir)
    if not data.get('connected'):
        return None
    sess = data.get('session')
    started = data.get('started')
    if sess is None and started is None:
        return None
    return (sess, started)


def wait_for_tether(tether_dir, wait_seconds, sleep_fn=time.sleep, clock_fn=time.monotonic):
    deadline = clock_fn() + max(wait_seconds, 0)
    while True:
        if tether_connected(tether_dir):
            return True
        if clock_fn() >= deadline:
            return False
        sleep_fn(1.0)


def wait_for_new_tether_session(tether_dir, prev_key, wait_seconds, sleep_fn=time.sleep, clock_fn=time.monotonic):
    """Wait until Tether reconnects with a strictly new (session, started) identity."""
    deadline = clock_fn() + max(wait_seconds, 0)
    while True:
        cur = tether_session_key(tether_dir)
        if cur is not None and cur != prev_key:
            return True
        if clock_fn() >= deadline:
            return False
        sleep_fn(1.0)


def _run_cmd(argv, env=None, timeout=600, cwd=ROOT):
    merged_env = os.environ.copy()
    if env:
        for k, v in env.items():
            if v is None:
                merged_env.pop(k, None)
            else:
                merged_env[k] = v
    r = subprocess.run(argv, cwd=cwd, env=merged_env, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def _check_elf_size(elf_path, target):
    p = Path(elf_path)
    if not p.is_file():
        return False, f'missing_elf:{elf_path}'
    size = p.stat().st_size
    limit = target['max_bytes']
    if size <= 0 or size > limit:
        return False, f'elf_size_out_of_bounds:{target["name"]}:{size}>{limit}'
    return True, ''


def _base_receipt(cls, a, target_dir, state):
    return {
        'schema': RECEIPT_SCHEMA,
        'generated_at': utc_now(),
        'decision': 'FULL_TRAIN' if cls['classification'] == 'FULL_TRAIN' else 'PENDING',
        'classification': cls['classification'],
        'passed': False,
        'dry_run': bool(a.dry_run),
        'pr': cls['pr'],
        'base_ref': a.base,
        'changed_files': cls['changed_files'],
        'targets': [
            {
                'kind': t['kind'],
                'name': t['name'],
                'crate_dir': t['crate_dir'],
                'pd': t['pd'],
                'remote_path': t['remote_path'],
                'dest_artifact': t['dest_artifact'],
            }
            for t in cls['targets']
        ],
        'docs': cls['docs'],
        'check_file': cls['check_file'],
        'promote_reasons': list(cls['promote_reasons']),
        'target_dir': str(target_dir),
        'baseline_dir': str(a.baseline_dir) if a.baseline_dir else None,
        'state_file': str(a.state_file),
        'max_swaps_before_reboot': MAX_SWAPS_BEFORE_REBOOT,
        'swaps_before': state['swaps_since_reboot'],
        'swaps_after': state['swaps_since_reboot'],
        'warm_reboot_required': False,
        'warm_reboot_reason': '',
        'warm_reboot_executed': False,
        'baseline_restore_commands': [],
        'build_commands': [],
        'push_commands': [],
        'check_command': None,
        'steps': [],
        'check_exit_code': None,
        'exit_code': 2 if cls['classification'] == 'FULL_TRAIN' else 0,
    }


def render_summary(rec):
    lines = [
        f'## x17 micro-train PR #{rec["pr"] if rec["pr"] is not None else "?"}: `{rec["decision"]}`',
        '',
        f'- Classification: `{rec["classification"]}` (dry_run=`{str(rec["dry_run"]).lower()}`, passed=`{str(rec["passed"]).lower()}`)',
        f'- Swaps since boot: `{rec["swaps_before"]}` -> `{rec["swaps_after"]}` / `{rec["max_swaps_before_reboot"]}`'
        + (f' (warm reboot required: `{rec["warm_reboot_reason"]}`)' if rec['warm_reboot_required'] else ''),
        f'- Check file: `{rec["check_file"] or "none"}`',
    ]
    if rec['targets']:
        t_list = ', '.join(f'`{t["name"]}` ({t["kind"]})' for t in rec['targets'])
        lines.append(f'- Targets: {t_list}')
    if rec['promote_reasons']:
        lines.append('- Promote reasons: ' + ', '.join(f'`{r}`' for r in rec['promote_reasons']))
    if rec['baseline_restore_commands']:
        lines.append(f'- Baseline restores: {len(rec["baseline_restore_commands"])}')
    if rec['steps']:
        lines += ['', '| Phase | Detail | OK |', '|---|---|---|']
        for s in rec['steps']:
            lines.append(f'| {s["phase"]} | {s["detail"]} | {"yes" if s["ok"] else "NO"} |')
    return '\n'.join(lines) + '\n'


def emit_receipt(rec, json_path=None):
    text = render_summary(rec)
    print(text)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as f:
            f.write(text)
    if json_path:
        p = Path(json_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=2) + '\n', encoding='utf-8')


def run_micro_train(a, repo_root=ROOT, runner=_run_cmd, waiter=wait_for_tether, reboot_waiter=wait_for_new_tether_session):
    """Execute or dry-run a micro-train and return (exit_code, receipt)."""
    repo_root = Path(repo_root)
    changed, forced_reasons = _resolve_changed_files_and_reasons(a, repo_root)
    spec = load_build_spec(repo_root)
    build_targets, blocked_crates = spec['targets'], spec['blocked']
    cls = classify_diff(
        changed,
        repo_root=repo_root,
        pr_number=a.pr,
        check_path=a.check,
        build_targets=build_targets,
        blocked_crates=blocked_crates,
        forced_promote_reasons=forced_reasons,
    )
    target_dir = Path(a.target_dir)
    state = load_state(a.state_file)
    rec = _base_receipt(cls, a, target_dir, state)

    if cls['classification'] != 'MICRO_TRAIN':
        rec['decision'] = 'FULL_TRAIN'
        rec['exit_code'] = 0 if a.dry_run else 2
        return rec['exit_code'], rec

    # Count baseline server restores toward the 10-swap warm-reboot budget too.
    pending_server_restores = len(state['dirty_servers'])
    reboot_req, reboot_reason = needs_warm_reboot(state, len(cls['targets']) + pending_server_restores)
    rec['warm_reboot_required'] = reboot_req
    rec['warm_reboot_reason'] = reboot_reason

    restores, missing_baselines = plan_baseline_restores(
        state, reboot_req, a.baseline_dir, build_targets, a.tether_host, a.tether_dir, push_wait=a.push_wait
    )
    rec['baseline_restore_commands'] = restores
    rec['build_commands'] = [build_command_for_target(t, target_dir, repo_root=repo_root) for t in cls['targets']]
    rec['push_commands'] = [
        {
            'kind': t['kind'],
            'name': t['name'],
            'remote_path': t['remote_path'],
            'argv': push_command_for_target(
                t, resolved_elf_path(t, target_dir), a.tether_host, a.tether_dir, push_wait=a.push_wait
            ),
        }
        for t in cls['targets']
    ]
    rec['check_command'] = check_command(cls['check_file'], a.tether_host, a.tether_dir, a.out)

    planned_server_restores = sum(1 for r in restores if r['kind'] == 'server')
    if a.dry_run:
        rec['decision'] = 'DRY_RUN'
        rec['passed'] = False
        base_swaps = 0 if reboot_req else state['swaps_since_reboot']
        rec['swaps_after'] = base_swaps + planned_server_restores + len(cls['targets'])
        rec['exit_code'] = 0
        if missing_baselines:
            rec['steps'].append({'phase': 'baseline_plan', 'detail': ', '.join(missing_baselines), 'ok': False})
        return 0, rec

    def promote(phase, reason):
        rec['swaps_after'] = state['swaps_since_reboot']
        rec['steps'].append({'phase': phase, 'detail': reason, 'ok': False})
        rec['promote_reasons'].append(reason)
        rec['decision'] = 'PROMOTE_TO_FULL_TRAIN'
        rec['passed'] = False
        rec['exit_code'] = 2
        return 2, rec

    if missing_baselines:
        return promote('baseline_restore', ';'.join(missing_baselines))

    # 1. Targeted build of ONLY the changed server/program ELF(s).
    cached_std_src = None
    for bc in rec['build_commands']:
        env = dict(bc['env'])
        if bc.get('needs_std_src'):
            if cached_std_src is None:
                src_rc, src_out = runner(bc['std_src_cmd'], timeout=120, cwd=repo_root)
                std_root = src_out.strip().splitlines()[-1] if src_out.strip() else ''
                if src_rc != 0 or not std_root:
                    rec['steps'].append({'phase': 'build', 'detail': f'{bc["target"]} std_src rc={src_rc}: {src_out.strip()[-200:]}', 'ok': False})
                    rec['decision'] = 'BUILD_FAILED'
                    rec['passed'] = False
                    rec['exit_code'] = 1
                    return 1, rec
                cached_std_src = std_root
            env['__CARGO_TESTS_ONLY_SRC_ROOT'] = cached_std_src
        else:
            # Never leak a parent shell's __CARGO_TESTS_ONLY_SRC_ROOT into non-std builds.
            env['__CARGO_TESTS_ONLY_SRC_ROOT'] = None
        rc, out = runner(bc['argv'], env=env, timeout=900, cwd=repo_root)
        if rc != 0:
            rec['steps'].append({'phase': 'build', 'detail': f'{bc["target"]} rc={rc}: {out.strip()[-200:]}', 'ok': False})
            rec['decision'] = 'BUILD_FAILED'
            rec['passed'] = False
            rec['exit_code'] = 1
            return 1, rec
        rec['steps'].append({'phase': 'build', 'detail': bc['target'], 'ok': True})

    # Verify built ELF sizes before touching the x17.
    for t in cls['targets']:
        elf = resolved_elf_path(t, target_dir)
        ok, err = _check_elf_size(elf, t)
        if not ok:
            return promote('size_check', err)

    # 2. Enforce 10-swap warm-reboot guard BEFORE baseline restore & new swaps.
    if reboot_req:
        pre_reboot_key = tether_session_key(a.tether_dir)
        rc, out = runner(restart_command(a.tether_host, a.tether_dir), timeout=60, cwd=repo_root)
        if rc != 0 or 'Restarting...' not in out or 'not allowed' in out.lower():
            return promote('warm_reboot', f'restart_failed:rc={rc}')
        if not reboot_waiter(a.tether_dir, pre_reboot_key, a.wait_tether):
            return promote('warm_reboot', f'tether_reboot_session_timeout:{a.wait_tether}s')
        rec['warm_reboot_executed'] = True
        state['swaps_since_reboot'] = 0
        state['dirty_servers'] = []  # boot image restored servers to x17-proven
        state['last_reboot_at'] = utc_now()
        state['_corrupt'] = False
        save_state(a.state_file, state)
        rec['steps'].append({'phase': 'warm_reboot', 'detail': reboot_reason, 'ok': True})

    # 3. Restore baseline x17-proven ELF(s) for dirty targets BEFORE pushing new PR ELF(s).
    for rest in restores:
        rc, out = runner(rest['argv'], timeout=a.push_wait + 60, cwd=repo_root)
        err_marker = 'hotswap: err ' if rest['kind'] == 'server' else 'push-file: err '
        if rc != 0 or err_marker in out:
            state['swaps_since_reboot'] = MAX_SWAPS_BEFORE_REBOOT
            save_state(a.state_file, state)
            return promote('baseline_restore', f'restore_failed:{rest["kind"]}:{rest["name"]}:rc={rc}')
        if not waiter(a.tether_dir, a.wait_tether):
            state['swaps_since_reboot'] = MAX_SWAPS_BEFORE_REBOOT
            save_state(a.state_file, state)
            return promote('baseline_restore', f'restore_tether_reattach_timeout:{rest["name"]}')
        if rest['kind'] == 'server':
            state['swaps_since_reboot'] += 1
            if rest['name'] in state['dirty_servers']:
                state['dirty_servers'].remove(rest['name'])
        if rest['kind'] == 'program' and rest['name'] in state['dirty_programs']:
            state['dirty_programs'].remove(rest['name'])
        save_state(a.state_file, state)
        rec['steps'].append({'phase': 'baseline_restore', 'detail': f'{rest["kind"]}:{rest["name"]}', 'ok': True})

    # 4. Push/hot-swap each changed target and confirm tether remains/re-attaches live.
    # Persist dirty marker BEFORE invoking push so an interrupted/failed swap is never forgotten.
    for pc in rec['push_commands']:
        bucket = 'dirty_servers' if pc['kind'] == 'server' else 'dirty_programs'
        if pc['name'] not in state[bucket]:
            state[bucket] = sorted([*state[bucket], pc['name']])
        save_state(a.state_file, state)

        rc, out = runner(pc['argv'], timeout=a.push_wait + 60, cwd=repo_root)
        err_marker = 'hotswap: err ' if pc['kind'] == 'server' else 'push-file: err '
        if rc != 0 or err_marker in out:
            state['swaps_since_reboot'] = MAX_SWAPS_BEFORE_REBOOT
            save_state(a.state_file, state)
            return promote('push', f'hotswap_failed:{pc["kind"]}:{pc["name"]}:rc={rc}')
        if not waiter(a.tether_dir, a.wait_tether):
            state['swaps_since_reboot'] = MAX_SWAPS_BEFORE_REBOOT
            save_state(a.state_file, state)
            return promote('push', f'tether_reattach_timeout:{pc["name"]}:{a.wait_tether}s')
        state['swaps_since_reboot'] += 1
        state['history'] = [*state['history'], {
            'at': utc_now(), 'pr': cls['pr'], 'kind': pc['kind'], 'name': pc['name'],
        }][-50:]
        save_state(a.state_file, state)
        rec['steps'].append({'phase': 'push', 'detail': f'{pc["kind"]}:{pc["name"]}', 'ok': True})

    rec['swaps_after'] = state['swaps_since_reboot']

    # 5. Run the PR's unattended check manifest over the tether.
    Path(a.out).mkdir(parents=True, exist_ok=True)
    check_rc, check_out = runner(rec['check_command'], timeout=600, cwd=repo_root)
    rec['check_exit_code'] = check_rc
    if check_rc == 2:
        return promote('check', 'tether_down_during_check')
    if check_rc != 0:
        rec['steps'].append({'phase': 'check', 'detail': f'check_failed:rc={check_rc}: {check_out.strip()[-200:]}', 'ok': False})
        rec['decision'] = 'CHECK_FAILED'
        rec['passed'] = False
        rec['exit_code'] = 1
        return 1, rec

    rec['steps'].append({'phase': 'check', 'detail': cls['check_file'], 'ok': True})
    rec['decision'] = 'PASS'
    rec['passed'] = True
    rec['exit_code'] = 0
    return 0, rec


def _parse_git_raw_z(raw_bytes):
    """Parse `git diff --raw -z` output into (paths, forced_promote_reasons)."""
    if not raw_bytes:
        return [], []
    tokens = raw_bytes.split(b'\x00')
    paths = []
    reasons = []
    i = 0
    while i < len(tokens):
        header = tokens[i]
        i += 1
        if not header:
            continue
        text = header.decode('utf-8', 'replace')
        if not text.startswith(':'):
            reasons.append(f'invalid_git_diff_header:{text!r}')
            continue
        parts = text[1:].split()
        if len(parts) < 5:
            reasons.append(f'invalid_git_diff_header:{text!r}')
            continue
        old_mode, new_mode, status = parts[0], parts[1], parts[4]
        n_paths = 2 if status[:1] in ('R', 'C') else 1
        rec_paths = []
        for _ in range(n_paths):
            if i >= len(tokens):
                reasons.append(f'truncated_git_diff:{text!r}')
                break
            rec_paths.append(tokens[i].decode('utf-8', 'surrogateescape'))
            i += 1
        for p in rec_paths:
            paths.append(p)
            if '120000' in (old_mode, new_mode):
                reasons.append(f'symlink_mode:{p}')
            if '160000' in (old_mode, new_mode):
                reasons.append(f'submodule_mode:{p}')
    return paths, reasons


def _resolve_changed_files_and_reasons(a, repo_root):
    if a.files is not None:
        return list(a.files), []
    base, head = a.git_diff
    for label, ref in (('base', base), ('head', head)):
        _clean, err = validate_git_ref(ref)
        if err is not None:
            return [], [f'invalid_git_ref:{label}:{err}:{ref!r}']
    r = subprocess.run(
        ['git', '-c', 'core.quotepath=false', 'diff', '--raw', '-z', f'{base}...{head}', '--'],
        cwd=repo_root, capture_output=True, check=True,
    )
    return _parse_git_raw_z(r.stdout)


def _add_common_input_args(p):
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--files', nargs='*', help='explicit list of changed repo-relative paths')
    g.add_argument('--git-diff', nargs=2, metavar=('BASE', 'HEAD'), help='changed paths from git diff BASE...HEAD')
    p.add_argument('--pr', type=int, help='PR number (matches scripts/x17/checks/pr-<N>.toml)')
    p.add_argument('--check', help='explicit check manifest path (default: scripts/x17/checks/pr-<N>.toml)')
    p.add_argument('--base', default='x17-proven', help='baseline ref name recorded in receipt (default: x17-proven)')
    p.add_argument('--json', help='write structured JSON receipt to this path')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    c = sub.add_parser('classify', help='classify changed files as MICRO_TRAIN or FULL_TRAIN (P3)')
    _add_common_input_args(c)

    r = sub.add_parser('run', help='classify, build, guard/restore, push, and check a micro-train PR')
    _add_common_input_args(r)
    r.add_argument('--dry-run', action='store_true', help='emit planned JSON receipt; run no commands, touch no state')
    r.add_argument('--tether-host', type=Path, default=default_tether_host())
    r.add_argument('--tether-dir', type=Path, default=default_tether_dir())
    r.add_argument('--state-file', type=Path, help='swap-counter & dirty-target state JSON path')
    r.add_argument('--baseline-dir', type=Path, help='directory containing x17-proven baseline ELFs')
    r.add_argument('--target-dir', type=Path, default=Path(os.environ.get('CARGO_TARGET_DIR', 'target')))
    r.add_argument('--out', type=Path, default=Path('x17-checks/micro-train'))
    r.add_argument('--wait-tether', type=int, default=120, metavar='S')
    r.add_argument('--push-wait', type=int, default=60, metavar='S')

    a = p.parse_args(argv)
    try:
        if a.cmd == 'classify':
            changed, forced_reasons = _resolve_changed_files_and_reasons(a, ROOT)
            cls = classify_diff(
                changed,
                repo_root=ROOT,
                pr_number=a.pr,
                check_path=a.check,
                forced_promote_reasons=forced_reasons,
            )
            receipt = {
                'schema': RECEIPT_SCHEMA,
                'generated_at': utc_now(),
                'decision': cls['classification'],
                'classification': cls['classification'],
                'passed': False,
                'dry_run': True,
                'pr': cls['pr'],
                'base_ref': a.base,
                'changed_files': cls['changed_files'],
                'targets': [
                    {
                        'kind': t['kind'],
                        'name': t['name'],
                        'crate_dir': t['crate_dir'],
                        'pd': t['pd'],
                        'remote_path': t['remote_path'],
                        'dest_artifact': t['dest_artifact'],
                    }
                    for t in cls['targets']
                ],
                'docs': cls['docs'],
                'check_file': cls['check_file'],
                'promote_reasons': cls['promote_reasons'],
                'max_swaps_before_reboot': MAX_SWAPS_BEFORE_REBOOT,
                'swaps_before': 0,
                'swaps_after': 0,
                'warm_reboot_required': False,
                'warm_reboot_reason': '',
                'baseline_restore_commands': [],
                'steps': [],
                'exit_code': 0 if cls['classification'] == 'MICRO_TRAIN' else 2,
            }
            emit_receipt(receipt, a.json)
            return receipt['exit_code']

        if a.state_file is None:
            a.state_file = default_state_file(a.tether_dir)
        rc, rec = run_micro_train(a, repo_root=ROOT)
        emit_receipt(rec, a.json)
        return rc
    except (subprocess.CalledProcessError, OSError, tomllib.TOMLDecodeError) as exc:
        print(f'x17 micro-train: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
