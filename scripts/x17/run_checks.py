#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Run the unattended x17 checks of one image train over the tether, and table the results.

  run_checks.py --train test/x17-N [--only NAME ...] [--out DIR]
  run_checks.py --check scripts/x17/checks/foo.toml          one file, no train needed
  run_checks.py --suite v1.0-beta --proofs DIR [--image ID] [--skip-unattached] [--hardware TAG ...] [--out DIR]

Run it on the Mac after the train is installed and the x17 is tethered (tether_host.py
serve running, Spindle connected). For every series the train carries, it runs the
series' check file (scripts/x17/checks/<name>.toml, as the train's tree has it) step by
step through tether_host.py, then writes DIR/results.md (post it as the train's result
table) and DIR/results.json. Screenshots land in DIR too.

A check file:

  name  = "pr-1131"                       # defaults to the file name
  about = "live RTX on/off keeps 01:00.1 parked"
  proof = "P3"
  [[step]]
  send   = "gpu nvidia on"                # a Spindle command over the tether
  wait   = 10                             # seconds of reply to read (default 6)
  expect = ['action=on ok=1']             # regexes that must all appear in the reply
  forbid = ['panic', 'fault']             # regexes that must not
  [[step]]
  grep   = '\\[lease\\] .* parked'          # regex in the session log since this check began
  within = 20                             # seconds to keep looking (default 5)
  [[step]]
  keys = "ctrl+alt+t"                     # Tether hands (PR 1097): keys, type, click,
  [[step]]                                # point, scroll, shot; they need Full Control
  type = "hello"                          # on the x17 (red TH in the tray)
  enter = true
  [[step]]
  click = [640, 400]
  [[step]]
  shot = "after.png"
  [[step]]
  sleep = 2

Run it right after the train's restart: it waits up to --wait-tether seconds (default 240)
for the x17 to reconnect by itself. A train whose tether does not come back on its own
fails (results.md says so) and the exit is 2.

Exit 0 when every check that ran passed, 1 when one failed, 2 when the tether is down.

--suite: a lane passes only when BOTH its on-device check passes AND the lane's x17
proof receipt is present and valid. The on-device checks are short smoke tests; the
#1557 proofs (8 h on the RTX, a 7-day soak, 2 h of Bluetooth music, ...) are long runs
recorded as receipts, one per lane, at PROOFS/<lane>.json:

  {"schema": "sexos.x17_proof/1", "lane": "P1", "result": "pass",
   "image": "test/x17-N or the image hash", "date": "2026-12-18",
   "summary": "8 h 04 min on the RTX, 50/50 switches, 0 hangs, reset recovered",
   "evidence": ["p1/soak.log", "p1/switches.log"]}

evidence paths are relative to PROOFS and must be non-empty files. A missing, unreadable
or non-pass receipt FAILs the lane: no receipt, no pass. --image, when given, must match
every receipt's image. A skipped lane (--skip-unattached, a failed dependency) or a dry
run never counts as a pass; release_ready is true only when every lane of the full suite
passed. Exit 0 only when every selected lane passed (a dry run exits 0 and passes nothing).
"""
import argparse, datetime, json, os, re, subprocess, sys, tempfile, time
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    sys.exit('run_checks.py needs Python 3.11+ (tomllib)')

ROOT = Path(__file__).resolve().parents[2]
WORK = Path.home() / 'Projects/Sex/sexwork/tether'
RECORD = '.x17-train.json'
SUITES = {'v1.0-beta': Path(__file__).resolve().parent / 'beta_suite.toml'}
SUITE_SCHEMA = 'sexos.beta_suite/1'
REPORT_SCHEMA = 'sexos.beta_gate_report/1'
PROOF_SCHEMA = 'sexos.x17_proof/1'
VALID_CATEGORIES = ('A', 'B', 'C', 'D')
VALID_TIERS = ('required', 'hardware_optional')
VALID_ASSERTIONS = ('tether', 'serial', 'log', 'screenshot')
EXPECTED_BETA_LANES = tuple(f'P{i}' for i in range(1, 20))


def default_host():
    w = WORK / 'tether_host.py'
    return w if w.exists() else ROOT / 'scripts/tether_host.py'


def default_dir():
    if os.environ.get('SEXOS_TETHER_DIR'):
        return Path(os.environ['SEXOS_TETHER_DIR'])
    return WORK / 'logs' if (WORK / 'logs').exists() else Path('tether-logs')


class Tether:
    def __init__(self, host, d, dry=False):
        self.host, self.dir, self.dry = Path(host), Path(d), dry

    def run(self, *args, timeout=120):
        if self.dry:
            return 0, f'(dry run) tether {" ".join(map(str, args))}\n'
        r = subprocess.run([sys.executable, str(self.host), '--dir', str(self.dir), *map(str, args)],
                           capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr

    def connected(self):
        if self.dry:
            return True
        try:
            return bool(json.loads((self.dir / 'state.json').read_text()).get('connected'))
        except (OSError, ValueError):
            return False

    def link(self):
        """The name of this connection's log; every new connection gets its own."""
        try:
            return json.loads((self.dir / 'state.json').read_text()).get('session')
        except (OSError, ValueError):
            return None

    def log(self):
        for name in ('current.log',):
            p = self.dir / name
            if p.exists():
                return p
        t = self.dir / 'current.txt'
        if t.exists():
            p = self.dir / t.read_text().strip()
            if p.exists():
                return p
        return None

    def log_size(self):
        p = self.log()
        return p.stat().st_size if p else 0

    def log_since(self, at):
        p = self.log()
        if not p:
            return ''
        with p.open('rb') as f:
            f.seek(at if p.stat().st_size >= at else 0)  # a reconnect starts a new log
            return f.read().decode('utf-8', 'replace')


def step_text(step):
    for k in ('send', 'grep', 'keys', 'type', 'click', 'point', 'scroll', 'shot', 'sleep'):
        if k in step:
            return f'{k} {step[k]}'
    return json.dumps(step)


def run_step(t, step, out, log_at, sink=None):
    """Returns (ok, detail)."""
    if 'send' in step:
        code, reply = t.run('send', step['send'], '--wait', step.get('wait', 6), timeout=step.get('wait', 6) + 60)
        if code:
            return False, reply.strip()[-200:] or f'send exited {code}'
        body = '\n'.join(ln for ln in reply.splitlines() if not ln.startswith('remote> '))
        if sink is not None:
            sink.append(body)
        if re.search(r'remote:\s*unknown command', body):
            return False, 'remote: unknown command.'
        for rx in step.get('expect', []):
            if not re.search(rx, body):
                return False, f'reply lacks /{rx}/'
        for rx in step.get('forbid', []):
            if m := re.search(rx, body):
                return False, f'reply has /{rx}/: {m.group(0)[:80]}'
        return True, ''
    if 'grep' in step:
        end = time.time() + step.get('within', 5)
        while True:
            if t.dry or re.search(step['grep'], t.log_since(log_at)):
                return True, ''
            if time.time() > end:
                return False, f'log lacks /{step["grep"]}/ after {step.get("within", 5)} s'
            time.sleep(0.5)
    if 'sleep' in step:
        if not t.dry:
            time.sleep(float(step['sleep']))
        return True, ''
    if 'keys' in step:
        args = ['keys', step['keys']]
    elif 'type' in step:
        args = ['type', step['type']] + (['--enter'] if step.get('enter') else [])
    elif 'click' in step:
        x, y = step['click']
        args = ['click', x, y] + (['--double'] if step.get('double') else []) \
            + (['--button', step['button']] if step.get('button') else [])
    elif 'point' in step:
        args = ['point', *step['point']]
    elif 'scroll' in step:
        args = ['scroll', *map(str, step['scroll'] if isinstance(step['scroll'], list) else [step['scroll']])]
    elif 'shot' in step:
        args = ['shot', out / step['shot']]
    else:
        return False, f'unknown step {step}'
    code, reply = t.run(*args)
    if code:
        return False, reply.strip().splitlines()[-1][:200] if reply.strip() else f'{args[0]} exited {code}'
    return True, ''


def _reject_json_constant(token):
    raise ValueError(f'non-finite JSON constant not allowed: {token}')


def _no_duplicate_json_keys(pairs):
    obj = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f'duplicate JSON key: {key!r}')
        obj[key] = val
    return obj


def _strict_json_loads(text):
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_no_duplicate_json_keys,
    )


def run_budget_gate(budget_gate, transcript):
    """Run scripts/perf/enforce_x17_budgets.py against captured check output (fail-closed)."""
    if not isinstance(budget_gate, str) or not budget_gate.strip():
        return False, f'budget_gate must be a non-empty path string, got {budget_gate!r}'
    budgets_path = _resolve_repo_file(budget_gate.strip(), ROOT)
    gate_script = ROOT / 'scripts' / 'perf' / 'enforce_x17_budgets.py'
    if not gate_script.is_file():
        return False, f'budget gate script not found: {gate_script}'
    if not budgets_path.is_file():
        return False, f'budget gate file not found: {budgets_path}'
    with tempfile.TemporaryDirectory(prefix='sexos-x17-budget-') as tmp:
        log_path = Path(tmp) / 'serial.log'
        log_path.write_text(transcript, encoding='utf-8')
        try:
            proc = subprocess.run(
                [sys.executable, str(gate_script), '--budgets', str(budgets_path), '--serial-log', str(log_path), '--json'],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f'budget gate exec error: {exc}'
    try:
        payload = _strict_json_loads(proc.stdout)
    except (ValueError, json.JSONDecodeError) as exc:
        detail = (proc.stderr or proc.stdout).strip()[-200:] or str(exc)
        return False, f'budget gate invalid JSON (exit {proc.returncode}): {detail}'
    if not isinstance(payload, dict):
        return False, f'budget gate JSON root must be an object (exit {proc.returncode})'
    status = payload.get('status')
    failures = payload.get('failures')
    forbid_hits = payload.get('forbid_hits')
    checked_count = payload.get('checked_count')
    passed_count = payload.get('passed_count')
    failed_count = payload.get('failed_count')
    missing_count = payload.get('missing_count')
    if (
        proc.returncode == 0
        and status == 'PASS'
        and isinstance(failures, list) and not failures
        and isinstance(forbid_hits, list) and not forbid_hits
        and isinstance(checked_count, int) and not isinstance(checked_count, bool) and checked_count > 0
        and isinstance(passed_count, int) and not isinstance(passed_count, bool) and passed_count == checked_count
        and isinstance(failed_count, int) and not isinstance(failed_count, bool) and failed_count == 0
        and isinstance(missing_count, int) and not isinstance(missing_count, bool) and missing_count == 0
    ):
        return True, f'x17 budget gate PASS ({passed_count} metrics within {budgets_path.name})'
    if isinstance(failures, list) and failures:
        return False, f'budget gate FAIL: {"; ".join(str(x) for x in failures[:3])}'
    err = payload.get('error') or (proc.stderr.strip() if proc.stderr else '') or f'status={status}'
    return False, f'budget gate FAIL (exit {proc.returncode}): {err}'


def run_check(t, name, text, out):
    data = tomllib.loads(text)
    res = {'name': data.get('name', name), 'about': data.get('about', ''), 'proof': data.get('proof', ''),
           'result': 'pass', 'steps': 0, 'detail': '', 'seconds': 0}
    if not t.connected():
        res.update(result='no tether', detail='the x17 is not connected')
        return res
    began, log_at = time.time(), t.log_size()
    captured = []
    for i, step in enumerate(data.get('step', []), 1):
        ok, detail = run_step(t, step, out, log_at, sink=captured)
        res['steps'] = i
        if not ok:
            res.update(result='fail', detail=f'step {i} ({step_text(step)[:60]}): {detail}')
            break
    if res['result'] == 'pass' and 'budget_gate' in data and not t.dry:
        transcript = '\n'.join([t.log_since(log_at), *captured]) + '\n'
        ok, detail = run_budget_gate(data['budget_gate'], transcript)
        if ok:
            res['detail'] = detail
        else:
            res.update(result='fail', detail=detail)
    res['seconds'] = round(time.time() - began, 1)
    return res


def train_checks(train, only):
    subprocess.run(['git', 'fetch', '-q', 'origin', train], cwd=ROOT, check=True)
    rec = json.loads(subprocess.run(['git', 'show', f'FETCH_HEAD:{RECORD}'], cwd=ROOT, check=True,
                                    capture_output=True, text=True).stdout)
    todo = []
    base = subprocess.run(['git', 'show', 'FETCH_HEAD:scripts/x17/checks/train.toml'], cwd=ROOT, capture_output=True, text=True)
    if base.returncode == 0 and not only:
        todo.append(('train', base.stdout))  # every train: the x17 came up healthy
    for s in rec['series']:
        if only and s['name'] not in only:
            continue
        if s['result'] != 'in':
            continue
        if not s.get('check'):
            todo.append((s['name'], None))
            continue
        text = subprocess.run(['git', 'show', f'FETCH_HEAD:{s["check"]}'], cwd=ROOT, capture_output=True, text=True)
        todo.append((s['name'], text.stdout if text.returncode == 0 else None))
    return rec, todo


def table(title, results):
    lines = [f'## {title}', '', '| Check | Result | Steps | Time | Detail |', '|---|---|---|---|---|']
    for r in results:
        lines.append(f'| {r["name"]} | {r["result"]} | {r["steps"]} | {r["seconds"]} s | {r["detail"] or r["about"]} |')
    passed = sum(r['result'] == 'pass' for r in results)
    lines += ['', f'{passed} of {len(results)} passed; {sum(r["result"] == "no check" for r in results)} series have no check file.']
    return '\n'.join(lines) + '\n'


def parse_csv_flags(values):
    items = []
    for v in values or ():
        for part in str(v).split(','):
            part = part.strip()
            if part and part not in items:
                items.append(part)
    return items


def resolve_suite_path(suite_arg):
    if suite_arg in SUITES:
        return SUITES[suite_arg]
    p = Path(suite_arg)
    if p.is_file():
        return p
    raise ValueError(f'unknown suite {suite_arg!r} (known: {", ".join(sorted(SUITES))}, or pass a TOML file path)')


def infer_assertions(check_data):
    found = set()
    for step in check_data.get('step', []):
        if 'send' in step:
            found.add('tether')
            if step.get('expect') or step.get('forbid'):
                found.add('serial')
        if 'grep' in step:
            found.add('log')
        if any(k in step for k in ('keys', 'type', 'click', 'point', 'scroll')):
            found.add('tether')
        if 'shot' in step:
            found.add('screenshot')
    return found


def toposort_lanes(lanes):
    by_id = {ln['id']: ln for ln in lanes}
    order_idx = {ln['id']: i for i, ln in enumerate(lanes)}
    indeg = {ln['id']: 0 for ln in lanes}
    children = {ln['id']: [] for ln in lanes}
    for ln in lanes:
        for dep in ln['depends_on']:
            children[dep].append(ln['id'])
            indeg[ln['id']] += 1
    ready = sorted((lid for lid, d in indeg.items() if d == 0), key=order_idx.__getitem__)
    out = []
    while ready:
        cur = ready.pop(0)
        out.append(by_id[cur])
        for nxt in children[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=order_idx.__getitem__)
    if len(out) != len(lanes):
        cyclic = sorted(lid for lid, d in indeg.items() if d > 0)
        raise ValueError(f'dependency cycle involving lanes: {", ".join(cyclic)}')
    return out


def _resolve_repo_file(rel_path, repo_root):
    p = Path(rel_path)
    return p if p.is_absolute() else repo_root / p


def _validate_str_list(val, field, where, allow_empty=True):
    if not isinstance(val, list):
        raise ValueError(f'{where}: {field} must be a list of strings, got {type(val).__name__}')
    seen = set()
    out = []
    for item in val:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f'{where}: {field} has invalid entry {item!r}')
        if item in seen:
            raise ValueError(f'{where}: {field} has duplicate entry {item!r}')
        seen.add(item)
        out.append(item)
    if not allow_empty and not out:
        raise ValueError(f'{where}: {field} must not be empty')
    return out


def _validate_check_steps(check_data, where, require_send_expect=True):
    steps = check_data.get('step')
    if not isinstance(steps, list) or not steps:
        raise ValueError(f'{where}: check file has no [[step]] entries')
    for i, step in enumerate(steps, 1):
        step_where = f'{where} step {i}'
        if not isinstance(step, dict):
            raise ValueError(f'{step_where}: step must be a table')
        if 'send' in step:
            if not isinstance(step['send'], str) or not step['send'].strip():
                raise ValueError(f'{step_where}: send must be a non-empty string')
            expect = _validate_str_list(step.get('expect', []), 'expect', step_where, allow_empty=not require_send_expect)
            forbid = _validate_str_list(step.get('forbid', []), 'forbid', step_where, allow_empty=True)
            for field, patterns in (('expect', expect), ('forbid', forbid)):
                for rx in patterns:
                    try:
                        re.compile(rx)
                    except re.error as exc:
                        raise ValueError(f'{step_where}: invalid {field} regex {rx!r}: {exc}') from exc
        if 'grep' in step:
            rx = step['grep']
            if not isinstance(rx, str) or not rx.strip():
                raise ValueError(f'{step_where}: grep must be a non-empty regex string')
            try:
                re.compile(rx)
            except re.error as exc:
                raise ValueError(f'{step_where}: invalid grep regex {rx!r}: {exc}') from exc


def load_suite(suite_path, repo_root=ROOT):
    suite_path = Path(suite_path)
    data = tomllib.loads(suite_path.read_text())
    if data.get('schema') != SUITE_SCHEMA:
        raise ValueError(f'{suite_path}: expected schema = {SUITE_SCHEMA!r}, got {data.get("schema")!r}')
    name = data.get('name', '').strip()
    if not name:
        raise ValueError(f'{suite_path}: missing suite name')
    raw_lanes = data.get('lane', [])
    if not isinstance(raw_lanes, list) or not raw_lanes:
        raise ValueError(f'{suite_path}: suite declares no [[lane]] entries')
    seen_ids = set()
    lanes = []
    for raw in raw_lanes:
        lid = str(raw.get('id', '')).strip()
        if not lid or lid in seen_ids:
            raise ValueError(f'{suite_path}: missing or duplicate lane id {lid!r}')
        seen_ids.add(lid)
        where = f'{suite_path}: lane {lid}'
        cat = raw.get('category')
        if cat not in VALID_CATEGORIES:
            raise ValueError(f'{where} has invalid category {cat!r}')
        tier = raw.get('tier')
        if tier not in VALID_TIERS:
            raise ValueError(f'{where} has invalid tier {tier!r}')
        hw = _validate_str_list(raw.get('hardware', []), 'hardware', where, allow_empty=True)
        if tier == 'required' and hw:
            raise ValueError(f'{where}: required lane {lid} must not declare optional hardware {hw!r}')
        depends_on = _validate_str_list(raw.get('depends_on', []), 'depends_on', where, allow_empty=True)
        check_rel = str(raw.get('check', '')).strip()
        check_path = _resolve_repo_file(check_rel, repo_root)
        if not check_rel or not check_path.is_file():
            raise ValueError(f'{where} check file not found: {check_rel}')
        check_text = check_path.read_text()
        check_data = tomllib.loads(check_text)
        _validate_check_steps(check_data, f'{check_path} (lane {lid})', require_send_expect=True)
        if 'budget_gate' in check_data:
            bg = check_data['budget_gate']
            if not isinstance(bg, str) or not bg.strip():
                raise ValueError(f'{where}: budget_gate must be a non-empty string, got {bg!r}')
            if not _resolve_repo_file(bg.strip(), repo_root).is_file():
                raise ValueError(f'{where}: budget_gate file not found: {bg}')
        assertions = _validate_str_list(raw.get('assertions', []), 'assertions', where, allow_empty=False)
        if any(a not in VALID_ASSERTIONS for a in assertions):
            raise ValueError(f'{where} has invalid assertions {assertions!r}')
        actual = infer_assertions(check_data)
        missing_asserts = sorted(set(assertions) - actual)
        if missing_asserts:
            raise ValueError(f'{where} declares assertions {missing_asserts} not exercised by {check_rel}')
        lanes.append({
            'id': lid,
            'name': str(raw.get('name', lid)).strip(),
            'title': str(raw.get('title', lid)).strip(),
            'category': cat,
            'tier': tier,
            'check': check_rel,
            'depends_on': depends_on,
            'hardware': hw,
            'assertions': assertions,
            'proof_goal': str(raw.get('proof_goal', '')).strip(),
            'status_note': str(raw.get('status_note', '')).strip(),
            '_check_text': check_text,
        })
    if name == 'v1.0-beta':
        missing = [lid for lid in EXPECTED_BETA_LANES if lid not in seen_ids]
        if missing:
            raise ValueError(f'{suite_path}: v1.0-beta suite missing lanes: {", ".join(missing)}')
    by_id = {ln['id']: ln for ln in lanes}
    for ln in lanes:
        for dep in ln['depends_on']:
            if dep == ln['id'] or dep not in by_id:
                raise ValueError(f'{suite_path}: lane {ln["id"]} has invalid depends_on entry {dep!r}')
            if ln['tier'] == 'required' and by_id[dep]['tier'] == 'hardware_optional':
                raise ValueError(f'{suite_path}: required lane {ln["id"]} cannot depend on hardware_optional lane {dep}')
    ordered = toposort_lanes(lanes)
    preflight_rel = str(data.get('preflight', '')).strip()
    preflight_text = None
    if preflight_rel:
        pp = _resolve_repo_file(preflight_rel, repo_root)
        if not pp.is_file():
            raise ValueError(f'{suite_path}: preflight check not found: {preflight_rel}')
        preflight_text = pp.read_text()
        _validate_check_steps(tomllib.loads(preflight_text), f'{pp} (preflight)', require_send_expect=True)
    return {
        'schema': SUITE_SCHEMA,
        'name': name,
        'title': str(data.get('title', name)).strip(),
        'issue': data.get('issue'),
        'tag': str(data.get('tag', '')).strip(),
        'preflight': preflight_rel or None,
        '_preflight_text': preflight_text,
        'lanes': ordered,
    }


def check_receipt(proofs_dir, lane_id, image=None):
    """(ok, detail, receipt) for PROOFS/<lane>.json. Anything short of a well-formed pass
    receipt with existing, non-empty evidence files is a failure."""
    if proofs_dir is None:
        return False, 'no x17 proof receipt (pass --proofs DIR)', None
    path = Path(proofs_dir) / f'{lane_id}.json'
    if not path.is_file():
        return False, f'no x17 proof receipt ({path} missing)', None
    try:
        rec = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return False, f'x17 proof receipt unreadable: {exc}', None
    if not isinstance(rec, dict) or rec.get('schema') != PROOF_SCHEMA:
        return False, f'x17 proof receipt {path.name}: schema is not {PROOF_SCHEMA}', None
    if rec.get('lane') != lane_id:
        return False, f'x17 proof receipt {path.name} is for lane {rec.get("lane")!r}', None
    if rec.get('result') != 'pass':
        return False, f'x17 proof receipt says result={rec.get("result")!r}', None
    for field in ('image', 'date', 'summary'):
        if not isinstance(rec.get(field), str) or not rec[field].strip():
            return False, f'x17 proof receipt {path.name}: {field} missing', None
    if image and rec['image'] != image:
        return False, f'x17 proof receipt is for image {rec["image"]!r}, not {image!r}', None
    evidence = rec.get('evidence')
    if not isinstance(evidence, list) or not evidence:
        return False, f'x17 proof receipt {path.name}: no evidence files', None
    base = Path(proofs_dir).resolve()
    for ev in evidence:
        if not isinstance(ev, str) or not ev.strip():
            return False, f'x17 proof receipt {path.name}: bad evidence entry {ev!r}', None
        f = (base / ev).resolve()
        if base not in f.parents:
            return False, f'x17 proof receipt {path.name}: evidence {ev!r} is outside {proofs_dir}', None
        if not f.is_file() or f.stat().st_size == 0:
            return False, f'x17 proof receipt {path.name}: evidence {ev!r} missing or empty', None
    return True, f'proof: {rec["summary"].strip()} ({rec["image"]})', rec


def suite_counts(lanes):
    req = [ln for ln in lanes if ln['tier'] == 'required']
    opt = [ln for ln in lanes if ln['tier'] == 'hardware_optional']
    return {
        'total': len(lanes),
        'passed': sum(ln['status'] == 'PASS' for ln in lanes),
        'failed': sum(ln['status'] == 'FAIL' for ln in lanes),
        'skipped': sum(ln['status'] == 'SKIPPED' for ln in lanes),
        'not_run': sum(ln['status'] == 'DRY' for ln in lanes),
        'required_total': len(req),
        'required_passed': sum(ln['status'] == 'PASS' for ln in req),
        'required_failed': sum(ln['status'] == 'FAIL' for ln in req),
        'required_skipped': sum(ln['status'] == 'SKIPPED' for ln in req),
        'optional_total': len(opt),
        'optional_passed': sum(ln['status'] == 'PASS' for ln in opt),
        'optional_failed': sum(ln['status'] == 'FAIL' for ln in opt),
        'optional_skipped': sum(ln['status'] == 'SKIPPED' for ln in opt),
    }


def suite_table(report):
    lines = [
        f'## {report["title"]} ({report["suite"]})',
        '',
        '| Lane | Cat | Tier | Status | Steps | Time | Assertions | Detail |',
        '|---|---|---|---|---|---|---|---|',
    ]
    if report.get('preflight'):
        pf = report['preflight']
        lines.append(
            f'| preflight | - | required | {pf["status"]} | {pf["steps"]} | {pf["seconds"]} s | '
            f'tether,serial | {pf["detail"] or pf["about"]} |'
        )
    for ln in report['lanes']:
        label = f'{ln["id"]} {ln["name"]}'
        detail = ln['detail'] or ln['status_note'] or ln['proof_goal']
        lines.append(
            f'| {label} | {ln["category"]} | {ln["tier"]} | {ln["status"]} | '
            f'{ln["steps"]} | {ln["seconds"]} s | {",".join(ln["assertions"])} | {detail} |'
        )
    c = report['counts']
    lines.append('')
    cat_parts = []
    for cat in VALID_CATEGORIES:
        cl = [ln for ln in report['lanes'] if ln['category'] == cat]
        if cl:
            cat_parts.append(
                f'{cat}: {sum(x["status"] == "PASS" for x in cl)}P/'
                f'{sum(x["status"] == "FAIL" for x in cl)}F/'
                f'{sum(x["status"] == "SKIPPED" for x in cl)}S'
            )
    if cat_parts:
        lines.append('Categories: ' + ' | '.join(cat_parts))
    lines.append(
        f'Required: {c["required_passed"]}/{c["required_total"]} PASS '
        f'({c["required_failed"]} FAIL, {c["required_skipped"]} SKIPPED); '
        f'Optional: {c["optional_passed"]}/{c["optional_total"]} PASS '
        f'({c["optional_failed"]} FAIL, {c["optional_skipped"]} SKIPPED).'
    )
    lines.append(
        f'all_required_passed={str(report["all_required_passed"]).lower()} '
        f'all_checks_passed={str(report["all_checks_passed"]).lower()} '
        f'release_ready={str(report["release_ready"]).lower()} '
        f'exit_code={report["exit_code"]}'
    )
    return '\n'.join(lines) + '\n'


def _dry_run_check(name, text):
    data = tomllib.loads(text)
    return {
        'name': data.get('name', name),
        'about': data.get('about', ''),
        'proof': data.get('proof', ''),
        'result': 'dry run',
        'steps': len(data.get('step', [])),
        'detail': '(dry run: nothing was checked)',
        'seconds': 0.0,
    }


def _lane_record(ln, status, result, steps=0, seconds=0.0, detail='', missing_hw=(), blocked_by=()):
    return {
        'id': ln['id'],
        'name': ln['name'],
        'title': ln['title'],
        'category': ln['category'],
        'tier': ln['tier'],
        'check': ln['check'],
        'depends_on': list(ln['depends_on']),
        'hardware': list(ln['hardware']),
        'missing_hardware': list(missing_hw),
        'blocked_by': list(blocked_by),
        'assertions': list(ln['assertions']),
        'proof_goal': ln['proof_goal'],
        'status_note': ln['status_note'],
        'status': status,
        'result': result,
        'steps': steps,
        'seconds': seconds,
        'detail': detail,
    }


def _write_suite_outputs(out, report):
    md = suite_table(report)
    (out / 'results.md').write_text(md)
    (out / 'beta_gate_report.json').write_text(json.dumps(report, indent=2) + '\n')
    flat = []
    if report.get('preflight'):
        pf = report['preflight']
        flat.append({
            'name': 'preflight', 'about': pf['about'], 'proof': 'P3',
            'result': pf['result'], 'steps': pf['steps'], 'detail': pf['detail'], 'seconds': pf['seconds'],
        })
    for ln in report['lanes']:
        flat.append({
            'name': f'{ln["id"]}-{ln["name"]}', 'about': ln['title'], 'proof': ln['category'],
            'result': ln['result'], 'steps': ln['steps'], 'detail': ln['detail'], 'seconds': ln['seconds'],
        })
    (out / 'results.json').write_text(json.dumps(flat, indent=1) + '\n')
    print(md)


def _base_report(suite, a, attached_hw, full_suite, boot_ok):
    return {
        'schema': REPORT_SCHEMA,
        'suite': suite['name'],
        'title': suite['title'],
        'tag': suite['tag'],
        'issue': suite['issue'],
        'generated_at': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'dry_run': bool(a.dry_run),
        'full_suite': bool(full_suite),
        'skip_unattached': bool(a.skip_unattached),
        'proofs': str(a.proofs) if a.proofs else None,
        'image': a.image,
        'attached_hardware': sorted(attached_hw),
        'boot_cmd': a.boot_cmd,
        'boot_ok': boot_ok,
        'tether_connected': False,
        'preflight': None,
        'counts': {},
        'all_required_passed': False,
        'all_checks_passed': False,
        'release_ready': False,
        'exit_code': 2,
        'lanes': [],
    }


def _wait_for_tether(t, wait_seconds):
    deadline = time.time() + max(wait_seconds, 0)
    while not t.connected() and time.time() < deadline:
        time.sleep(5)
    return t.connected()


def run_suite(t, suite, a, out):
    attached_hw = set(parse_csv_flags([os.environ.get('SEXOS_ATTACHED_HW', ''), *(a.hardware or ())]))
    selectors = [s.lower() for s in parse_csv_flags(a.only)]
    selected = []
    if selectors:
        matched = set()
        for ln in suite['lanes']:
            if ln['id'].lower() in selectors or ln['name'].lower() in selectors:
                selected.append(ln)
                matched.add(ln['id'].lower())
                matched.add(ln['name'].lower())
        unknown = [s for s in selectors if s not in matched]
        if unknown:
            print(f'x17 suite: unknown lane(s) in --only: {", ".join(unknown)}', file=sys.stderr)
            return 1
    else:
        selected = list(suite['lanes'])
    selected_ids = {ln['id'] for ln in selected}
    full_suite = len(selected_ids) == len(suite['lanes'])
    if not full_suite:
        for ln in selected:
            outside = [d for d in ln['depends_on'] if d not in selected_ids]
            if outside:
                print(f'note: {ln["id"]} depends on {", ".join(outside)} (not selected in --only)', file=sys.stderr)

    boot_ok = None
    if a.boot_cmd:
        if a.dry_run:
            boot_ok = True
        else:
            try:
                br = subprocess.run(a.boot_cmd, shell=True, timeout=a.boot_timeout)
                boot_ok = br.returncode == 0
                boot_detail = f'boot command exited {br.returncode}' if not boot_ok else ''
            except (OSError, subprocess.TimeoutExpired) as exc:
                boot_ok = False
                boot_detail = f'boot command failed: {exc}'
            if not boot_ok:
                report = _base_report(suite, a, attached_hw, full_suite, False)
                report['lanes'] = [_lane_record(ln, 'SKIPPED', 'skipped', detail=boot_detail) for ln in selected]
                report['counts'] = suite_counts(report['lanes'])
                _write_suite_outputs(out, report)
                print(f'x17 suite: {boot_detail}', file=sys.stderr)
                return 2

    if not _wait_for_tether(t, a.wait_tether):
        report = _base_report(suite, a, attached_hw, full_suite, boot_ok)
        detail = f'the x17 did not reconnect on its own within {a.wait_tether} s'
        report['preflight'] = {
            'name': 'tether', 'about': 'tether auto-reconnect', 'status': 'FAIL',
            'result': 'no tether', 'steps': 0, 'seconds': a.wait_tether, 'detail': detail,
        }
        report['lanes'] = [_lane_record(ln, 'SKIPPED', 'skipped', detail='tether is down') for ln in selected]
        report['counts'] = suite_counts(report['lanes'])
        _write_suite_outputs(out, report)
        print('x17 checks: the tether is down (serve on the Mac; it must come up without a hand on the x17)', file=sys.stderr)
        return 2

    report = _base_report(suite, a, attached_hw, full_suite, boot_ok)
    report['tether_connected'] = True

    preflight_ok = True
    if suite.get('_preflight_text') and full_suite and not a.no_preflight:
        pf = _dry_run_check('preflight', suite['_preflight_text']) if a.dry_run else run_check(t, 'preflight', suite['_preflight_text'], out)
        pf_status = 'DRY' if a.dry_run else ('PASS' if pf['result'] == 'pass' else 'FAIL')
        report['preflight'] = {**pf, 'status': pf_status}
        preflight_ok = pf_status in ('PASS', 'DRY')
        print(f'preflight: {pf_status} {pf["detail"]}', flush=True)

    lane_records = []
    lane_status = {}
    for ln in selected:
        missing_hw = [h for h in ln['hardware'] if h not in attached_hw]
        # Blocked when a dependency's on-device check did not pass (a dependency that only
        # lacks its proof receipt still FAILs, but its dependents are still checked).
        blocked_by = [d for d in ln['depends_on'] if d in lane_status and lane_status[d] not in ('PASS', 'DRY', 'NO_PROOF')]
        if not preflight_ok:
            rec = _lane_record(ln, 'SKIPPED', 'skipped', detail='preflight failed', missing_hw=missing_hw)
        elif ln['tier'] == 'hardware_optional' and missing_hw and a.skip_unattached:
            rec = _lane_record(
                ln, 'SKIPPED', 'skipped',
                detail=f'missing optional hardware: {", ".join(missing_hw)}',
                missing_hw=missing_hw,
            )
        elif blocked_by:
            rec = _lane_record(
                ln, 'SKIPPED', 'skipped',
                detail=f'blocked by dependency: {", ".join(blocked_by)}',
                missing_hw=missing_hw, blocked_by=blocked_by,
            )
        else:
            r = _dry_run_check(ln['name'], ln['_check_text']) if a.dry_run else run_check(t, ln['name'], ln['_check_text'], out)
            detail = r['detail']
            if a.dry_run:
                st = 'DRY'
            elif r['result'] != 'pass':
                st = 'FAIL'
            else:
                ok, why, _ = check_receipt(a.proofs, ln['id'], a.image)
                st = 'PASS' if ok else 'FAIL'
                detail = why if ok else f'on-device check passed, but {why}; needed: {ln["proof_goal"]}'
            rec = _lane_record(
                ln, st, r['result'], steps=r['steps'], seconds=r['seconds'],
                detail=detail, missing_hw=missing_hw,
            )
        lane_records.append(rec)
        lane_status[ln['id']] = 'NO_PROOF' if (rec['status'] == 'FAIL' and rec['result'] == 'pass') else rec['status']
        print(f'{ln["id"]} ({ln["name"]}): {rec["status"]} {rec["detail"]}', flush=True)

    counts = suite_counts(lane_records)
    preflight_ran = report.get('preflight') is not None and report['preflight']['status'] == 'PASS'
    # A pass is a PASS: skipped, dry-run and failed lanes all count against these.
    all_required_passed = preflight_ok and counts['required_passed'] == counts['required_total']
    all_checks_passed = preflight_ok and counts['passed'] == counts['total']
    if a.dry_run:
        exit_code = 0
    else:
        exit_code = 0 if all_checks_passed else 1
    report['lanes'] = lane_records
    report['counts'] = counts
    report['all_required_passed'] = all_required_passed
    report['all_checks_passed'] = all_checks_passed
    report['release_ready'] = bool(full_suite and not a.dry_run and preflight_ran and all_checks_passed)
    report['exit_code'] = exit_code
    _write_suite_outputs(out, report)
    return exit_code


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--train', help='test/x17-N branch whose series to check')
    g.add_argument('--check', type=Path, action='append', help='run this check file (repeatable)')
    g.add_argument('--suite', help='run a release suite (e.g. v1.0-beta) or path to a suite TOML')
    p.add_argument('--only', action='append', help='only these series names (or lane IDs/names for --suite, comma-separated)')
    p.add_argument('--out', type=Path, help='results folder (default x17-checks/<train|suite>)')
    p.add_argument('--tether-host', type=Path, default=default_host())
    p.add_argument('--tether-dir', type=Path, default=default_dir())
    p.add_argument('--dry-run', action='store_true', help='print the steps, touch nothing')
    p.add_argument('--wait-tether', type=int, default=240, metavar='S',
                   help='seconds to wait for the x17 to reconnect on its own (default 240)')
    p.add_argument('--hardware', action='append',
                   help='attached external hardware tags for --suite (repeatable/comma-separated; or SEXOS_ATTACHED_HW)')
    p.add_argument('--skip-unattached', action='store_true',
                   help='skip hardware_optional --suite lanes whose required hardware tag is not attached')
    p.add_argument('--proofs', type=Path,
                   help='--suite: folder of x17 proof receipts (<lane>.json + evidence); a lane without one FAILs')
    p.add_argument('--image', help='--suite: image id every proof receipt must name')
    p.add_argument('--boot-cmd', help='optional shell command to boot/reboot the target image before --suite waits for tether')
    p.add_argument('--boot-timeout', type=int, default=600, metavar='S',
                   help='timeout in seconds for --boot-cmd (default 600)')
    p.add_argument('--no-preflight', action='store_true', help='skip suite preflight check')
    a = p.parse_args(argv)
    t = Tether(a.tether_host, a.tether_dir, a.dry_run)
    if a.suite:
        try:
            suite_path = resolve_suite_path(a.suite)
            suite = load_suite(suite_path, repo_root=ROOT)
        except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
            print(f'x17 suite: {exc}', file=sys.stderr)
            return 1
        out = a.out or Path('x17-checks') / suite['name'].replace('/', '-')
        out.mkdir(parents=True, exist_ok=True)
        return run_suite(t, suite, a, out)
    if a.train:
        rec, todo = train_checks(a.train, a.only)
        title = f'x17 checks for {a.train} (base {rec["base"]})'
    else:
        todo = [(c.stem, c.read_text()) for c in a.check]
        title = 'x17 checks'
    out = a.out or Path('x17-checks') / (a.train or 'adhoc').replace('/', '-')
    out.mkdir(parents=True, exist_ok=True)
    if not _wait_for_tether(t, a.wait_tether):
        res = {'name': 'tether', 'about': '', 'proof': 'P3', 'result': 'fail', 'steps': 0, 'seconds': a.wait_tether,
               'detail': f'the x17 did not reconnect on its own within {a.wait_tether} s; every boot must bring the tether up'}
        md = table(title, [res])
        (out / 'results.md').write_text(md)
        (out / 'results.json').write_text(json.dumps([res], indent=1) + '\n')
        print(md)
        print('x17 checks: the tether is down (serve on the Mac; it must come up without a hand on the x17)', file=sys.stderr)
        return 2
    results = []
    for name, text in todo:
        if text is None:
            results.append({'name': name, 'about': '', 'proof': '', 'result': 'no check', 'steps': 0,
                            'detail': f'add scripts/x17/checks/{name}.toml', 'seconds': 0})
            continue
        r = run_check(t, name, text, out)
        results.append(r)
        print(f'{r["name"]}: {r["result"]} {r["detail"]}', flush=True)
    md = table(title, results)
    (out / 'results.md').write_text(md)
    (out / 'results.json').write_text(json.dumps(results, indent=1) + '\n')
    print(md)
    return 1 if any(r['result'] in ('fail', 'no tether') for r in results) else 0


if __name__ == '__main__':
    sys.exit(main())
