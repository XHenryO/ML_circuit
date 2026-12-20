#!/usr/bin/env python3
"""SD-CTLE Stage 4C. Frozen manifests only. Use the shell launcher."""
import copy
import csv
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sd_ctle_five as core
import sd_ctle_stage4b as previous

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
BASE = PROJECT / 'dataset/setup/stage4'
PREFLIGHT = BASE / 'stage4c_preflight'
PRIVATE = PREFLIGHT / 'private_blind'
REFERENCE = BASE / 'SD-CTLE/stage4b'
DEV_OUT = BASE / 'SD-CTLE/stage4c'
BLIND_OUT = PRIVATE / 'stage4c_results/SD-CTLE'
SPEC = core.load_json(ROOT / 'sd_ctle_stage4c_v01.json')
FIELDS = tuple(previous.FIELDS)
GROUPS = tuple(SPEC['quotas'])
BATCHES = {'development': tuple('development_%03d' % i for i in range(1, 10)),
           'blind': ('blind_001',)}
GEOM = {'w_finger_m': 1e-8, 'l_m': 1e-9}
UNITS = dict(zip(FIELDS, ('m', 'm', 'ohm', 'ohm', 'F', 'A')))
SYMBOLS = dict(zip(FIELDS, ('W', 'L', 'RL', 'Rs', 'CS', 'ibias')))
VERSION = 'stage4c_preflight_v1'
AUDIT_FIELDS = ('sample_id', 'planned_uid', 'simulation_uid', 'replaced_uid',
                'sampling_group', 'split', 'batch_id', 'attempt_number',
                'technical_status', 'technical_reason', 'launch_intents',
                'numeric_op_pass', 'ac_data_pass')


class StageError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise StageError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(rows):
    return ''.join(json.dumps(r, sort_keys=True, separators=(',', ':'),
                              ensure_ascii=False) + '\n' for r in rows).encode('utf-8')


def jsonl(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def read_pinned(path, digest):
    require(path.is_file() and core.digest(path) == digest, 'Pinned file missing or changed: ' + path.name)


def design_key(p):
    return tuple(str(round(p[k] / GEOM[k])) if k in GEOM else format(p[k], '.15g')
                 for k in FIELDS)


def validate_row(r, group, config_hash, split):
    require(r.get('topology') == 'SD-CTLE' and r.get('group') == group['name']
            and r.get('split') == split and r.get('sampler_version') == VERSION
            and r.get('config_sha256') == config_hash, 'Frozen row identity or configuration mismatch')
    cid = r.get('candidate_id', '')
    require(re.fullmatch(r'SD_4C_(?:D_[0-9]{6}|B_[0-9]{6}|R_[a-z_]+_[0-9]{3})', cid) is not None
            and r.get('uid') == 'SD-CTLE|stage4c|' + cid, 'Invalid frozen UID')
    p, pre, u, strata = (r[k] for k in ('parameters_si', 'prequant_si', 'lhs_u', 'lhs_strata'))
    require(all(set(x) == set(FIELDS) for x in (p, pre, u, strata)), 'Invalid parameter fields')
    n = 64 if split == 'reserve_unscheduled' else group[split + '_count']
    i = r['group_index']
    require(type(i) is int and 1 <= i <= n, 'Invalid group index')
    for k in FIELDS:
        s = group['parameter_bounds'][k]
        lo, hi = s['lower'], s['upper']
        require(s['unit'] == UNITS[k] and s['distribution'] == ('linear' if k in GEOM else 'log')
                and s['quantization_step'] == GEOM.get(k), 'Invalid frozen units or scale')
        require(all(type(x) in (float, int) and math.isfinite(x) for x in (p[k], pre[k], u[k]))
                and lo - 1e-20 <= p[k] <= hi + 1e-20 and 0 <= u[k] < 1
                and type(strata[k]) is int and strata[k] == math.floor(u[k] * n), 'Invalid frozen bounds or strata')
        expected = lo + u[k] * (hi-lo) if k in GEOM else math.exp(math.log(lo) + u[k] * (math.log(hi)-math.log(lo)))
        require(math.isclose(pre[k], expected, rel_tol=1e-12), 'Frozen transform mismatch')
        q = min(hi, max(lo, lo + round((pre[k]-lo)/GEOM[k])*GEOM[k])) if k in GEOM else pre[k]
        require(math.isclose(p[k], q, rel_tol=1e-12 if k in GEOM else 1e-14, abs_tol=1e-22),
                'Frozen quantization mismatch')
    if split == 'reserve_unscheduled':
        require(r.get('batch_id') == 'unscheduled_reserve'
                and r.get('reserve_for') == ('development' if i % 2 else 'blind')
                and r.get('reserve_order_within_split') == (i+1)//2
                and cid == 'SD_4C_R_%s_%03d' % (group['name'], i), 'Invalid reserve order')
    else:
        letter = 'D' if split == 'development' else 'B'
        require(cid.startswith('SD_4C_' + letter + '_') and r.get('batch_id') in BATCHES[split],
                'Invalid frozen batch')
        seq = int(cid.rsplit('_', 1)[1])
        require(1 <= seq <= len(BATCHES[split])*500 and r['batch_id'] == BATCHES[split][(seq-1)//500],
                'Frozen batch index mismatch')
    return p


def load_inputs(preflight=PREFLIGHT, spec=None):
    """Check the original bytes and per-topology canonical hashes. Never sample."""
    spec = SPEC if spec is None else spec
    require(spec['extra_simulation_budget_per_topology'] == 50, 'Invalid extra simulation budget')
    require(spec['topology'] == 'SD-CTLE' and spec['batch_size'] == 500
            and spec['development_batches'] == 9 and spec['blind_batches'] == 1,
            'Invalid Stage 4C settings')
    require(list(spec['quotas'].values()) == [[2300, 200], [1150, 200], [80, 20], [370, 80], [600, 0]],
            'Invalid Stage 4C quotas')
    for name, digest in spec['preflight_pins'].items():
        read_pinned(preflight / name, digest)
    cfg = core.load_json(preflight / 'stage4c_preflight_config.json')
    result = core.load_json(preflight / 'preflight_results.json')
    report = core.load_json(preflight / 'validation_report.json')
    require(cfg['version'] == VERSION and result['status'] == 'STATIC_PASS_PENDING_RESEARCH_REVIEW'
            and result['reproducibility'] == 'PASS' and not result['spectre_executed']
            and report['offline_checks_status'] == 'PASS' and not report['spectre_executed'],
            'Preflight did not pass')
    isolation = core.load_json(preflight / 'git_isolation_check.json')
    require(isolation['status'] == 'PASS' and not isolation['git_ls_files_private_blind'],
            'Preflight Git isolation did not pass')
    with (preflight / 'netlist_mapping_review.csv').open(newline='', encoding='utf-8') as f:
        mapping_csv = [r for r in csv.DictReader(f) if r['topology'] == 'SD-CTLE']
    mapping_json = [r for r in core.load_json(preflight / 'netlist_mapping_review.json')
                    if '/SD-CTLE/' in r['template']]
    require(len(mapping_csv) == len(mapping_json) and all(
            a['field'] == b['field'] and a['symbol'] == b['symbol'] and b['declared'] is True
            and b['used'] is True and a['declared'] == 'True' and a['used'] == 'True'
            for a,b in zip(mapping_csv, mapping_json)), 'Preflight mapping reviews disagree')
    require({r['field']:r['symbol'] for r in mapping_json if r['field'] in FIELDS} == SYMBOLS,
            'Preflight six-variable mapping mismatch')
    tp = [x for x in cfg['topologies'] if x['topology'] == 'SD-CTLE']
    rs = [x for x in result['groups'] if x['topology'] == 'SD-CTLE']
    require(len(tp) == len(rs) == 1, 'Missing SD-CTLE preflight')
    groups = {g['name']: g for g in tp[0]['groups']}
    require(set(groups) == set(GROUPS) and not rs[0]['mapping_errors'], 'Invalid group mapping')
    for name in GROUPS:
        require([groups[name]['development_count'], groups[name]['blind_count']] == spec['quotas'][name],
                'Preflight quota mismatch')
    for name in ('template.scs', 'topology.json'):
        require(core.digest(REFERENCE / name) == rs[0]['template_sha256' if name == 'template.scs' else 'topology_sha256'],
                'Preflight reference mismatch')
    for name, digest in spec['stage4b_reference_pins'].items():
        read_pinned(REFERENCE / name, digest)
    paths = {'development': preflight / 'development_manifest.jsonl',
             'blind': preflight / 'private_blind/blind_manifest.jsonl',
             'reserve_unscheduled': preflight / 'private_blind/reserve_manifest.jsonl'}
    hashes = {'development': 'development_sha256', 'blind': 'blind_sha256',
              'reserve_unscheduled': 'reserve_sha256'}
    per_hashes = {'development': 'development_manifest_sha256', 'blind': 'blind_manifest_sha256',
                  'reserve_unscheduled': 'reserve_sha256'}
    records = {}
    for split, path in paths.items():
        require(path.is_file() and core.digest(path) == result[hashes[split]],
                'Frozen manifest missing or SHA-256 mismatch: ' + split)
        rows = [r for r in jsonl(path) if r['topology'] == 'SD-CTLE']
        require(sha(canonical(rows)) == rs[0][per_hashes[split]], 'Topology manifest hash mismatch: ' + split)
        records[split] = rows
    seen_uid, seen_design = set(), set()
    for split, rows in records.items():
        counts = Counter()
        strata = defaultdict(list)
        indices = defaultdict(list)
        for r in rows:
            g = groups.get(r.get('group'))
            require(g is not None, 'Unknown frozen group')
            p = validate_row(r, g, spec['preflight_pins']['stage4c_preflight_config.json'], split)
            key = design_key(p)
            require(r['uid'] not in seen_uid and key not in seen_design, 'Duplicate frozen UID or design')
            seen_uid.add(r['uid'])
            seen_design.add(key)
            counts[g['name']] += 1
            indices[g['name']].append(r['group_index'])
            for field in FIELDS:
                strata[(g['name'], field)].append(r['lhs_strata'][field])
        for name in GROUPS:
            n = 64 if split == 'reserve_unscheduled' else spec['quotas'][name][0 if split == 'development' else 1]
            require(counts[name] == n and sorted(indices[name]) == list(range(1,n+1)),
                    'Frozen group quota or index mismatch')
            for field in FIELDS:
                require(sorted(strata[(name, field)]) == list(range(n)), 'Incomplete LHS strata')
        if split != 'reserve_unscheduled':
            require(Counter(r['batch_id'] for r in rows) == Counter({b: 500 for b in BATCHES[split]}),
                    'Frozen batch counts mismatch')
    require(len(records['development']) == 4500 and len(records['blind']) == 500
            and len(records['reserve_unscheduled']) == 320, 'Frozen totals mismatch')
    return records


def check_git_isolation():
    """Require ignored and untracked private paths before any private writes."""
    def git(*args):
        return subprocess.run(['git', '-C', str(PROJECT)] + list(args),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    root = git('rev-parse', '--show-toplevel')
    require(root.returncode == 0, 'Git repository required to verify private output isolation')
    for path in (PRIVATE / 'blind_manifest.jsonl', PRIVATE / 'private_seeds.json',
                 PRIVATE / 'reserve_manifest.jsonl', BLIND_OUT / 'data/probe'):
        rel = str(path.relative_to(PROJECT))
        require(git('check-ignore', '-q', '--no-index', '--', rel).returncode == 0,
                'Private input/output is not Git ignored')
    tracked = git('ls-files', '--', str(PRIVATE.relative_to(PROJECT)))
    require(tracked.returncode == 0 and not tracked.stdout.strip(), 'Private directory contains tracked files')


def sanitize(r, split):
    # Private stream IDs and private seeds are deliberately excluded.
    return {'uid': r['uid'], 'candidate_id': r['candidate_id'], 'group': r['group'],
            'split': split, 'batch_id': r['batch_id'], 'group_index': r['group_index'],
            'parameters_si': r['parameters_si'],
            'group_seed': r.get('random_stream_id', '') if split == 'development' else '',
            'reserve_order': r.get('reserve_order_within_split')}


def stream_plan(records, split):
    originals = [sanitize(r, split) for r in records[split]]
    reserves = [sanitize(r, 'reserve') for r in records['reserve_unscheduled'] if r['reserve_for'] == split]
    for r in reserves:
        r['split'] = split
    originals.sort(key=lambda r: r['candidate_id'])
    reserves.sort(key=lambda r: (GROUPS.index(r['group']), r['reserve_order']))
    report = core.load_json(PREFLIGHT / 'preflight_results.json')
    topology_report = next(r for r in report['groups'] if r['topology'] == 'SD-CTLE')
    source = {'config_sha256': SPEC['preflight_pins']['stage4c_preflight_config.json'],
              'preflight_results_sha256': SPEC['preflight_pins']['preflight_results.json'],
              'validation_report_sha256': SPEC['preflight_pins']['validation_report.json'],
              'topology_manifest_sha256': topology_report[
                  'development_manifest_sha256' if split == 'development' else 'blind_manifest_sha256'],
              'topology_reserve_sha256': topology_report['reserve_sha256']}
    return {'topology': 'SD-CTLE', 'stage': 'stage4c', 'split': split,
            'sampling_config_version': VERSION, 'frozen_source': source,
            'originals': originals, 'reserves': reserves}


def output(split):
    return DEV_OUT if split == 'development' else BLIND_OUT


def code_hashes():
    names = ('sd_ctle_stage4c.py', 'sd_ctle_stage4c.ocn', 'sd_ctle_stage4c_v01.json',
             'run_sd_ctle_stage4c.sh', 'sd_ctle_stage4b.py', 'sd_ctle_five.py',
             'sd_ctle_joint.py', 'sd_ctle_v03.json')
    return {n: core.digest(ROOT / n) for n in names}


def reference_setup():
    topo = core.load_json(REFERENCE / 'topology.json')
    cfg = core.load_json(REFERENCE / 'config.json')
    require(cfg['points_per_decade'] == 200 and cfg['expected_points'] == 1201
            and np.array_equal(core.GRID, np.logspace(5, 11, 1201)), 'Frequency grid changed')
    require({p['field']: p['netlist'] for p in topo['parameters']} == SYMBOLS
            and cfg['number_of_fingers'] == 8 and cfg['multiplicity'] == 1,
            'Stage 4B parameter mapping changed')
    return topo, cfg


def prepare_renderer():
    topo, cfg = reference_setup()
    mapped = copy.deepcopy(topo)
    lines, names, includes = core.prepare_netlist(REFERENCE / 'template.scs', mapped)
    for k in ('ports', 'nodes', 'sources', 'response_definition'):
        require(mapped[k] == topo[k], 'Automatic port mapping differs from Stage 4B')
    require(includes == cfg['provenance']['resolved_model_files'], 'PDK include hash or section changed')
    require(all(all(a.get(k) == b.get(k) for k in ('name','role','d','g','s','b'))
                for a,b in zip(mapped['devices'], topo['devices'])), 'MOS mapping changed')
    require(all(names.get(sym) == field for field, sym in SYMBOLS.items()), 'Netlist binding changed')
    return topo, cfg, lines, names


def state_initial(plan):
    batches = {}
    for b in BATCHES[plan['split']]:
        rows = [r for r in plan['originals'] if r['batch_id'] == b]
        require(len(rows) == SPEC['batch_size'], 'Invalid batch length')
        batches[b] = [{'planned_uid': r['uid'], 'group': r['group'], 'chain': [r['candidate_id']]} for r in rows]
    return {'batches': batches}


def initialize(split, plan, renderer):
    dest = output(split)
    if dest.exists():
        verify_metadata(dest, plan)
        return
    topo, cfg, _, _ = renderer
    dest.parent.mkdir(mode=0o700 if split == 'blind' else 0o755, parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.stage4c_prepare_', dir=str(dest.parent)))
    try:
        cfg = copy.deepcopy(cfg)
        cfg.pop('seed', None)
        cfg.pop('pilot_n', None)
        cfg['sampling'] = {'version': VERSION, 'split': split, 'batch_size': 500,
                           'quotas': {g: SPEC['quotas'][g][0 if split == 'development' else 1] for g in GROUPS}}
        cfg['stage'] = 'stage4c'
        previous.atomic_json(staging / 'config.json', cfg)
        topo = copy.deepcopy(topo)
        topo['config_sha256'] = core.digest(staging / 'config.json')
        shutil.copyfile(str(REFERENCE / 'template.scs'), str(staging / 'template.scs'))
        previous.atomic_json(staging / 'topology.json', topo)
        (staging / 'mapping.il').write_text(core.ocean_mapping_text(topo) +
            'ctleSweepMode="sd_stage4c_v01"\nctleSweepCount=500\n', encoding='utf-8')
        locked = copy.deepcopy(plan)
        locked['metadata_sha256'] = {n: core.digest(staging / n) for n in
                                      ('config.json','topology.json','template.scs','mapping.il')}
        locked['code_sha256'] = code_hashes()
        previous.atomic_json(staging / 'sampling_plan.json', locked)
        previous.atomic_json(staging / 'state.json', state_initial(plan))
        previous.fsync_files(staging)
        previous.commit_directory(staging, dest)
    except BaseException:
        shutil.rmtree(str(staging), ignore_errors=True)
        raise


def known_legacy(hashes):
    expected = SPEC['legacy_code_sha256']
    if hashes == expected:
        return True
    # Stage 4B accepts the historical v03 JSON with either LF or CRLF.
    alternate = dict(expected, **{'sd_ctle_v03.json':
                     '540e802cd71a5993efc09bdd51f160af61fec2d82165425fb967c90364746061'})
    return hashes == alternate


def verify_metadata(dest, plan, allow_legacy=False):
    locked = core.load_json(dest / 'sampling_plan.json')
    require(all(locked.get(k) == v for k, v in plan.items()), 'Locked frozen plan changed')
    require(locked['metadata_sha256'] == {n: core.digest(dest / n) for n in
            ('config.json','topology.json','template.scs','mapping.il')}, 'Stage 4C metadata changed')
    current = code_hashes()
    if locked['code_sha256'] != current:
        legacy = locked['code_sha256']
        require(known_legacy(legacy), 'Code changed after Stage 4C initialization')
        sidecar = dest / 'runtime_code_lock.json'
        expected = {'legacy_plan_sha256': core.digest(dest / 'sampling_plan.json'),
                    'legacy_code_sha256': legacy, 'code_sha256': current}
        require(allow_legacy or (sidecar.is_file() and core.load_json(sidecar) == expected),
                'Previous delivery detected; run adopt for this split after its workers exit')
    return locked


def adopt(dest, plan):
    """Authorize the known previous delivery without rewriting published metadata."""
    require(dest.is_dir(), 'Stream not initialized')
    locked = verify_metadata(dest, plan, allow_legacy=True)
    if locked['code_sha256'] == code_hashes():
        return
    no_live_marker(dest / '_ocean_active.json')
    for root in (dest / '_work', dest / 'raw'):
        if root.exists():
            for d in root.iterdir():
                require(d.is_dir() and not d.is_symlink(), 'Unsafe raw directory')
                no_live_marker(d / 'running.json')
    state = validate_state(dest, plan)
    byid = candidates_by_id(plan)
    for p in record_paths(dest):
        require(p.name in byid, 'Unknown stored attempt')
        r = read_record(dest, p.name)
        require(r['point'] == dict(byid[p.name]['parameters_si'], sample_id=p.name),
                'Stored attempt differs from frozen candidate')
        d = raw_directory(dest, p.name)
        require((d / 'input.scs').is_file() and core.digest(d / 'input.scs') == r['deck_sha256']
                and core.load_json(d / 'parameters.json') == r['point'], 'Stored raw input changed')
        v = copy.deepcopy(r['validation'])
        mark_model_range(d, v)
        require('MODEL_RANGE' not in (v.get('failure_reason') or '')
                or (r['technical_status'] == 'failed' and 'MODEL_RANGE' in r['technical_reason']),
                'Previous attempt needs model-range review; retain files and do not resume')
    committed = []
    for batch in BATCHES[plan['split']]:
        cp = dest / '_checkpoints' / batch
        if cp.exists():
            verify_publication(dest, cp, plan, state, [batch])
            committed.append(batch)
    if (dest / 'summary.json').exists():
        require(len(committed) == len(BATCHES[plan['split']]), 'Incomplete previous publication')
        verify_publication(dest, dest, plan, state, BATCHES[plan['split']])
        verify_raw(dest, state, BATCHES[plan['split']])
    sidecar = dest / 'runtime_code_lock.json'
    expected = {'legacy_plan_sha256': core.digest(dest / 'sampling_plan.json'),
                'legacy_code_sha256': locked['code_sha256'], 'code_sha256': code_hashes()}
    require(not sidecar.exists() or core.load_json(sidecar) == expected, 'Runtime code lock changed')
    previous.atomic_json(sidecar, expected)


def linux_identity(pid):
    return previous.linux_process_identity(pid)


def live_session(identity):
    require(all(k in identity for k in ('pid','start_ticks','boot_id','session')),
            'Unrecognized process marker; retain raw files')
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if identity['boot_id'] != boot:
        return False
    now = linux_identity(identity['pid'])
    if now and now['start_ticks'] == identity['start_ticks'] and now['state'] != 'Z':
        return True
    if identity['session'] == identity['pid']:
        # The session can outlive its leader. A reused PID is ambiguous, so
        # retain the files while any process still has the recorded session.
        for p in Path('/proc').iterdir():
            if p.name.isdigit():
                child = linux_identity(int(p.name))
                if child and child['session'] == identity['pid'] and child['state'] != 'Z':
                    return True
    return False


def no_live_marker(path):
    if path.exists():
        require(not live_session(core.load_json(path)), 'Managed Cadence process still active; retry after exit')


def raw_directory(dest, cid):
    require(re.fullmatch(r'SD_4C_(?:D_[0-9]{6}|B_[0-9]{6}|R_[a-z_]+_[0-9]{3})', cid),
            'Invalid candidate identifier')
    a, b = dest / '_work' / cid, dest / 'raw' / cid
    require(not (a.exists() and b.exists()), 'Duplicate raw directory')
    return b if b.exists() else a


def worker_item(index):
    dest = Path(os.environ.get('CTLE_SD4C_ROOT', '')).resolve()
    require(dest in (DEV_OUT.resolve(), BLIND_OUT.resolve()), 'Unmanaged worker root')
    rd = Path(os.environ.get('CTLE_SD4C_ROUND', '')).resolve()
    require(dest / '_rounds' in rd.parents, 'Unmanaged worker round')
    marker = dest / '_ocean_active.json'
    for unused in range(100):
        if marker.is_file():
            m = core.load_json(marker)
            if m.get('token') == os.environ.get('CTLE_SD4C_TOKEN'):
                break
        time.sleep(.1)
    else:
        raise ValueError('Missing managed Ocean marker')
    require(live_session(m) and m['round'] == str(rd)
            and m['queue_sha256'] == core.digest(rd / 'queue.json')
            and m['work_sha256'] == core.digest(rd / 'work.il'), 'Managed worker marker mismatch')
    queue = core.load_json(rd / 'queue.json')
    require(1 <= index <= len(queue) <= 500, 'Worker index outside round')
    item = queue[index - 1]
    d = raw_directory(dest, item['candidate_id'])
    require(core.load_json(d / 'parameters.json') == item['point']
            and core.digest(d / 'input.scs') == item['deck_sha256'], 'Worker input changed')
    return dest, d, item


def simulate(index):
    dest, d, item = worker_item(index)
    if (d / 'execution.json').exists():
        require((d / 'console.log').exists(), 'Execution record has no console log')
        return 0
    no_live_marker(d / 'running.json')
    # Preserve all partial or uncertain files before another launch of this UID.
    extra = [p for p in d.iterdir() if p.name not in ('input.scs', 'parameters.json')]
    if extra:
        old = d / ('interrupted_' + uuid.uuid4().hex)
        old.mkdir()
        for p in extra:
            p.rename(old / p.name)
    starts = dest / '_starts' / item['candidate_id']
    starts.mkdir(parents=True, exist_ok=True)
    intent = starts / (uuid.uuid4().hex + '.json')
    previous.atomic_json(intent, {'state': 'launch_intent', 'time_utc_epoch': time.time()})
    began = time.monotonic()
    with (d / 'console.log').open('x', encoding='utf-8') as log:
        try:
            proc = subprocess.Popen(['spectre', 'input.scs', '-format', 'psfbin', '-raw', 'psf',
                                     '+log', 'spectre.log'], cwd=str(d), stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True,
                                    env=core.cadence_env())
        except OSError as exc:
            log.write(str(exc) + '\n')
            code, status = -1, 'sim_error'
            previous.atomic_json(intent, {'state': 'not_started', 'time_utc_epoch': time.time()})
        else:
            # If a marker cannot be written, wait for our child before stopping.
            # A missing marker must never turn a live child into a failed sample.
            try:
                ident = linux_identity(proc.pid)
                if ident:
                    previous.atomic_json(d / 'running.json', ident)
                previous.atomic_json(intent, {'state': 'started', 'pid': proc.pid,
                                             'time_utc_epoch': time.time()})
            except BaseException:
                proc.wait()
                raise
            try:
                code = proc.wait(timeout=core.CFG['timeout_s'])
                status = 'completed' if code == 0 else 'sim_error'
            except subprocess.TimeoutExpired:
                # This process group was created by this worker.
                os.killpg(proc.pid, signal.SIGKILL)
                code, status = proc.wait(), 'timeout'
    previous.atomic_json(d / 'execution.json', {'status': status, 'seconds': time.monotonic()-began,
                                               'returncode': code})
    return 0


def needs_extract(index):
    _, d, _ = worker_item(index)
    require((d / 'execution.json').exists(), 'Missing execution record')
    if not (d / 'psf').is_dir() or (d / 'extraction_done.json').exists():
        return 1
    # Preserve partial extraction before retrying it on the existing PSF.
    files = [d / n for n in ('ac.tsv', 'dc.tsv', 'extraction.log') if (d / n).exists()]
    if files:
        old = d / ('previous_extraction_' + uuid.uuid4().hex)
        old.mkdir()
        for f in files:
            f.rename(old / f.name)
    return 0


def mark_extract(index, success):
    _, d, _ = worker_item(index)
    if not success:
        with (d / 'extraction.log').open('a', encoding='utf-8') as f:
            f.write('RESULT_ENUM_ERROR\tOCEAN ctleExtract raised an exception\n')
    previous.atomic_json(d / 'extraction_done.json', {'ocean_returned': success})
    return 0


def make_queue(dest, batch, candidates, renderer):
    topo, _, lines, names = renderer
    rd = dest / '_rounds' / batch / uuid.uuid4().hex
    rd.mkdir(parents=True)
    queue, paths = [], []
    for c in candidates:
        cid = c['candidate_id']
        d = raw_directory(dest, cid)
        require(dest / 'raw' not in d.parents, 'Cannot rerun archived raw data')
        d.mkdir(parents=True, exist_ok=True)
        point = dict(c['parameters_si'], sample_id=cid)
        deck = core.render(lines, names, point, topo)
        deck_hash = sha(deck.encode('utf-8'))
        if (d / 'input.scs').exists():
            require(core.load_json(d / 'parameters.json') == point and core.digest(d / 'input.scs') == deck_hash,
                    'Existing input deck changed')
        else:
            previous.atomic_json(d / 'parameters.json', point)
            (d / 'input.scs').write_text(deck, encoding='utf-8')
        queue.append({'candidate_id': cid, 'point': point, 'deck_sha256': deck_hash})
        paths.append(str(d.resolve()))
    previous.atomic_json(rd / 'queue.json', queue)
    (rd / 'work.il').write_text('ctleWorkPaths=list(' + ' '.join(json.dumps(p) for p in paths) + ')\n',
                                encoding='utf-8')
    return rd, len(queue)


def run_ocean(dest, rd, count, lock):
    previous.verify_models(dest)
    no_live_marker(dest / '_ocean_active.json')
    token = uuid.uuid4().hex
    env = core.cadence_env()
    env.update(CTLE_SD4C_ROOT=str(dest.resolve()), CTLE_SD4C_ROUND=str(rd.resolve()),
               CTLE_SD4C_COUNT=str(count), CTLE_SD4C_TOKEN=token)
    # Ocean output stays inside the corresponding stream, including blind logs.
    with (rd / 'ocean.log').open('xb') as log:
        proc = subprocess.Popen(['ocean', '-nograph', '-restore', 'script/sd_ctle_stage4c.ocn'],
                                cwd=str(PROJECT), env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, pass_fds=(lock.fileno(),))
        ident = linux_identity(proc.pid)
        require(ident is not None, 'Cannot identify managed Ocean process')
        marker = dict(ident, token=token, round=str(rd.resolve()),
                      queue_sha256=core.digest(rd / 'queue.json'), work_sha256=core.digest(rd / 'work.il'))
        previous.atomic_json(dest / '_ocean_active.json', marker)
        # On interruption leave the marker and inherited lock for the live worker.
        rc = proc.wait()
    require(rc == 0, 'Ocean worker failed; inspect the stream log and resume')
    no_live_marker(dest / '_ocean_active.json')


def technical_reason(execution, v, h):
    reasons = []
    if execution['status'] != 'completed':
        reasons.append('SPECTRE_' + execution['status'].upper())
    if h is None or v.get('ac_data_pass') != 'pass':
        reasons.append('AC_INVALID')
    if v.get('op_data_pass') != 'pass' or v.get('dc_success') != 'pass':
        reasons.append('OP_EXTRACTION_MISSING')
    if 'MODEL_RANGE' in (v.get('failure_reason') or ''):
        reasons.append('MODEL_RANGE')
    if v.get('run_status') != 'completed' and not reasons:
        reasons.append('EXTRACTION_PARTIAL')
    return ';'.join(reasons)


def mark_model_range(directory, validation):
    # Stage 4B recognizes CMI-2440 in spectre.log. Also retain explicit
    # MODEL_RANGE diagnostics and messages emitted only to the console log.
    logs = '\n'.join((directory / n).read_text(encoding='utf-8', errors='replace')
                     for n in ('spectre.log', 'console.log') if (directory / n).is_file())
    if (re.search(r'\b(?:MODEL_RANGE|CMI-2440)\b', logs, re.I)
            and 'MODEL_RANGE' not in (validation.get('failure_reason') or '')):
        validation['failure_reason'] = ';'.join(filter(None, (validation.get('failure_reason'), 'MODEL_RANGE')))
        reasons = json.loads(validation.get('reasons_json') or '[]')
        reasons.append(dict(code='MODEL_RANGE', severity='error', scope='spectre',
                            measured=None, limit=None, message='MODEL_RANGE'))
        validation['reasons_json'] = json.dumps(reasons, separators=(',', ':'), allow_nan=False)
        validation['final_valid'] = 'false'


def collect_attempt(dest, candidate, topo):
    cid = candidate['candidate_id']
    record = dest / '_records' / cid
    if record.exists():
        return read_record(dest, cid)
    d = raw_directory(dest, cid)
    execution = core.load_json(d / 'execution.json')
    require(execution['status'] in ('completed','sim_error','timeout') and
            math.isfinite(execution['seconds']), 'Invalid execution record')
    require(not (d / 'psf').is_dir() or (d / 'extraction_done.json').exists(), 'Extraction incomplete')
    try:
        point, mos, circuit, v, h = core.collect(d, topo)
    except (ValueError, UnicodeError, OverflowError):
        # Use the Stage 4B recovery path for malformed DC records. Keep the original.
        view = d / ('collection_recovery_' + uuid.uuid4().hex)
        view.mkdir()
        for name in ('parameters.json','execution.json','console.log','spectre.log','ac.tsv','extraction.log'):
            if (d / name).is_file():
                shutil.copyfile(str(d / name), str(view / name))
        clean = []
        if (d / 'dc.tsv').exists():
            for line in (d / 'dc.tsv').read_text(encoding='utf-8', errors='replace').splitlines():
                parts = line.split('\t')
                if len(parts) != 2:
                    continue
                try:
                    if parts[0].endswith('.path') or math.isfinite(float(parts[1])):
                        clean.append(line)
                except ValueError:
                    continue
        (view / 'dc.tsv').write_text('\n'.join(clean)+'\n', encoding='utf-8')
        with (view / 'extraction.log').open('a', encoding='utf-8') as f:
            f.write('DC_EXTRACT_ERROR\tMalformed extraction\n')
        point, mos, circuit, v, h = core.collect(view, topo)
    require(point == dict(candidate['parameters_si'], sample_id=cid) and v['sample_id'] == cid
            and circuit['sample_id'] == cid, 'Collected identity mismatch')
    require([(x['sample_id'], x['device_name']) for x in mos] ==
            [(cid, x['name']) for x in topo['devices']], 'Collected MOS identity mismatch')
    for dev, row in zip(topo['devices'], mos):
        require(not row['op_path'] or dev.get('op_path') in (None, row['op_path']), 'MOS hierarchy changed')
    require((h is not None) == (v['ac_data_pass'] == 'pass'), 'AC status mismatch')
    if h is not None:
        require(h.shape == core.GRID.shape and np.isfinite(h).all(), 'Invalid complex response')
    mark_model_range(d, v)
    v['dc_operating_valid'] = previous.dc_status(v)
    if v['dc_operating_valid'] != 'pass':
        v['final_valid'] = 'false'
    v['numeric_op_pass'] = previous.boolean(previous.numeric_op_ok(v))
    reason = technical_reason(execution, v, h)
    starts = dest / '_starts' / cid
    n = len(list(starts.glob('*.json'))) if starts.exists() else 0
    require(n > 0, 'Missing launch intent')
    record.parent.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='.record_', dir=str(record.parent)))
    try:
        if h is not None:
            np.save(str(tmp / 'response.npy'), h, allow_pickle=False)
        obj = {'candidate_id': cid, 'point': point, 'mos': mos, 'circuit': circuit, 'validation': v,
               'deck_sha256': core.digest(d / 'input.scs'),
               'execution_status': execution['status'], 'technical_status': 'failed' if reason else 'pass',
               'technical_reason': reason, 'launch_intents': n,
               'response_sha256': core.digest(tmp / 'response.npy') if h is not None else None}
        previous.atomic_json(tmp / 'record.json', obj)
        previous.fsync_files(tmp)
        previous.commit_directory(tmp, record)
    except BaseException:
        shutil.rmtree(str(tmp), ignore_errors=True)
        raise
    return read_record(dest, cid)


def read_record(dest, cid):
    p = dest / '_records' / cid
    if not p.exists():
        return None
    r = core.load_json(p / 'record.json')
    require(r['candidate_id'] == cid and r['point']['sample_id'] == cid
            and r['validation']['sample_id'] == cid, 'Attempt record identity mismatch')
    if r['response_sha256'] is not None:
        require(core.digest(p / 'response.npy') == r['response_sha256'], 'Attempt response hash mismatch')
    require(r['technical_status'] == ('failed' if r['technical_reason'] else 'pass'),
            'Attempt classification mismatch')
    return r


def record_paths(dest):
    # A crash can leave an uncommitted temporary directory. Preserve it.
    for p in (dest / '_records').glob('*'):
        if p.name.startswith('.record_') and p.is_dir() and not p.is_symlink():
            continue
        require(p.is_dir() and not p.is_symlink(), 'Unexpected attempt record entry')
        yield p


def candidates_by_id(plan):
    return {c['candidate_id']: c for c in plan['originals'] + plan['reserves']}


def advance_state(dest, plan, batch):
    state = core.load_json(dest / 'state.json')
    candidates = candidates_by_id(plan)
    used = {cid for slots in state['batches'].values() for slot in slots for cid in slot['chain']}
    pending = []
    for slot in state['batches'][batch]:
        cid = slot['chain'][-1]
        r = read_record(dest, cid)
        if r and r['technical_status'] == 'failed':
            options = [c for c in plan['reserves'] if c['group'] == slot['group'] and c['candidate_id'] not in used]
            require(options, 'Frozen reserve exhausted for a group; stop and review budget')
            c = min(options, key=lambda x: x['reserve_order'])
            cid = c['candidate_id']
            slot['chain'].append(cid)
            used.add(cid)
            r = read_record(dest, cid)
        if r is None:
            pending.append(candidates[cid])
    previous.atomic_json(dest / 'state.json', state)
    return state, pending


def validate_state(dest, plan):
    state = core.load_json(dest / 'state.json')
    initial = state_initial(plan)
    require(set(state['batches']) == set(initial['batches']), 'State batch mismatch')
    byid = candidates_by_id(plan)
    used = set()
    reserves = defaultdict(list)
    for c in plan['reserves']:
        reserves[c['group']].append(c)
    for group in reserves:
        reserves[group].sort(key=lambda c: c['reserve_order'])
    reserve_used = defaultdict(set)
    for batch in BATCHES[plan['split']]:
        slots = state['batches'][batch]
        require(len(slots) == len(initial['batches'][batch]), 'State slot count mismatch')
        for slot, orig in zip(slots, initial['batches'][batch]):
            require(slot['planned_uid'] == orig['planned_uid'] and slot['group'] == orig['group']
                    and slot['chain'] and slot['chain'][0] == orig['chain'][0], 'State original changed')
            for j, cid in enumerate(slot['chain']):
                require(cid in byid and cid not in used and byid[cid]['group'] == slot['group'],
                        'Invalid state candidate')
                used.add(cid)
                if j:
                    g = slot['group']
                    require(byid[cid]['reserve_order'] is not None, 'Replacement is not a reserve')
                    reserve_used[g].add(byid[cid]['reserve_order'])
                    prior = read_record(dest, slot['chain'][j-1])
                    require(prior and prior['technical_status'] == 'failed', 'Replacement without technical failure')
    for g, orders in reserve_used.items():
        require(orders == set(range(1, len(orders)+1)), 'Reserve order has gaps')
    return state


def build_tables(dest, plan, state, batches):
    byid = candidates_by_id(plan)
    topo = core.load_json(dest / 'topology.json')
    tables = {k: [] for k in previous.schemas()}
    audit, ids, responses = [], [], []
    for batch in batches:
        for slot in state['batches'][batch]:
            chain = slot['chain']
            for j, cid in enumerate(chain):
                r = read_record(dest, cid)
                require(r is not None, 'Unfinished attempt')
                c = byid[cid]
                require(r['point'] == dict(c['parameters_si'], sample_id=cid), 'Record parameter mismatch')
                audit.append(dict(sample_id=cid, planned_uid=slot['planned_uid'], simulation_uid=c['uid'],
                                  replaced_uid=byid[chain[j-1]]['uid'] if j else '',
                                  sampling_group=slot['group'], split=plan['split'], batch_id=batch,
                                  attempt_number=j+1, technical_status=r['technical_status'],
                                  technical_reason=r['technical_reason'], launch_intents=r['launch_intents'],
                                  numeric_op_pass=r['validation']['numeric_op_pass'],
                                  ac_data_pass=r['validation']['ac_data_pass']))
                if j < len(chain)-1:
                    require(r['technical_status'] == 'failed', 'A passing attempt was replaced')
            require(r['technical_status'] == 'pass', 'Unresolved technical failure')
            v = r['validation']
            require(v['ac_data_pass'] == 'pass' and v['op_data_pass'] == 'pass'
                    and v['numeric_op_pass'] == previous.boolean(previous.numeric_op_ok(v)),
                    'Selected record failed technical validation')
            h = np.load(str(dest / '_records' / cid / 'response.npy'), allow_pickle=False)
            require(h.shape == core.GRID.shape and h.dtype == np.complex128 and np.isfinite(h).all(),
                    'Invalid saved response')
            ids.append(cid)
            responses.append(h)
            tables['parameters'].append(r['point'])
            tables['circuit_op'].append(r['circuit'])
            tables['mos_op'].extend(r['mos'])
            tables['validation'].append(v)
            tables['response_metrics'].append(previous.response_metrics(cid, h))
            tables['sampling_manifest'].append(dict(
                r['point'], topology='SD-CTLE', stage='stage4c', batch_id=batch,
                sampling_group=slot['group'], random_seed='', group_seed=c['group_seed'],
                sampling_method='lhs', sampling_config_version=VERSION,
                include_in_formal_stage4='true', run_status=v['run_status'],
                spectre_status=r['execution_status'], ac_data_pass=v['ac_data_pass'],
                op_data_pass=v['op_data_pass'], numeric_op_pass=v['numeric_op_pass'],
                diagnostics_retained='false', diagnostics_path='',
                sampling_origin='frozen_reserve' if len(chain)>1 else 'frozen_'+plan['split'],
                group_row=c['group_index'], batch_shuffle_seed='', batch_assignment_seed='',
                exploratory_group=previous.boolean(slot['group']=='high_frequency_long_channel')))
    require(len(ids) == len(set(ids)), 'Duplicate selected IDs')
    return tables, ids, np.asarray(responses, dtype=np.complex128), audit


def csv_strings(rows):
    return [{k: '' if v is None else str(v) for k,v in row.items()} for row in rows]


def verify_payload(location, tables, ids, responses, audit):
    data = location / 'data'
    require(set(p.name for p in data.iterdir()) == set(previous.DATA_FILES), 'Unexpected data files')
    for k, fields in previous.schemas().items():
        head, rows = previous.read_csv(data / (k + '.csv'))
        require(head == fields and rows == csv_strings(tables[k]), 'CSV mismatch: ' + k)
    head, rows = previous.read_csv(location / 'attempts.csv')
    require(head == list(AUDIT_FIELDS) and rows == csv_strings(audit), 'Attempt audit mismatch')
    grid = np.load(str(data / 'frequency.npy'), allow_pickle=False)
    require(grid.dtype == np.float64 and np.array_equal(grid, core.GRID), 'Frequency grid mismatch')
    with np.load(str(data / 'ac_response.npz'), allow_pickle=False) as z:
        require(set(z.files) == {'sample_ids','H_real','H_imag'} and
                z['sample_ids'].dtype.kind == 'U' and z['sample_ids'].tolist() == ids,
                'Response IDs mismatch')
        for k, a in (('H_real', responses.real), ('H_imag', responses.imag)):
            require(z[k].dtype == np.float64 and z[k].shape == (len(ids),1201)
                    and np.array_equal(z[k], a), 'Response array mismatch')
    return True


def publication_summary(dest, location, plan, batches, tables, ids, audit):
    starts = Counter()
    for row in audit:
        for p in (dest / '_starts' / row['sample_id']).glob('*.json'):
            starts[core.load_json(p)['state']] += 1
    groups = {}
    for group in GROUPS:
        selected = [r for r in tables['sampling_manifest'] if r['sampling_group'] == group]
        attempted = [r for r in audit if r['sampling_group'] == group]
        groups[group] = {'selected_count': len(selected), 'attempt_count': len(attempted),
                         'technical_failure_count': sum(r['technical_status']=='failed' for r in attempted)}
    return {'topology': 'SD-CTLE', 'stage': 'stage4c', 'split': plan['split'],
            'schema_version': '0.3', 'sampling_config_version': VERSION, 'batch_ids': list(batches),
            'planned_count': len(ids), 'ac_valid_count': len(ids),
            'numeric_op_pass_count': sum(previous.numeric_op_ok(r) for r in tables['validation']),
            'numeric_op_not_pass_count': sum(not previous.numeric_op_ok(r) for r in tables['validation']),
            'candidate_attempt_count': len(audit),
            'technical_failure_count': sum(r['technical_status']=='failed' for r in audit),
            'launch_intent_count': sum(r['launch_intents'] for r in audit),
            'confirmed_launch_count': starts['started'],
            'uncertain_launch_intent_count': starts['launch_intent'],
            'frequency_points': 1201, 'sampling_group_counts': groups, 'integrity_verified': True,
            'data_sha256': {n: core.digest(location / 'data' / n) for n in previous.DATA_FILES},
            'attempts_sha256': core.digest(location / 'attempts.csv'),
            'metadata_sha256': {n: core.digest(dest / n) for n in
                ('config.json','topology.json','template.scs','mapping.il','sampling_plan.json')}}


def verify_publication(dest, location, plan, state, batches):
    tables, ids, responses, audit = build_tables(dest, plan, state, batches)
    verify_payload(location, tables, ids, responses, audit)
    expected = publication_summary(dest, location, plan, batches, tables, ids, audit)
    require(core.load_json(location / 'summary.json') == expected, 'Publication summary mismatch')
    return expected


def write_payload(location, tables, ids, responses, audit):
    previous.write_data(location / 'data', tables, ids, responses)
    previous.write_csv(location / 'attempts.csv', audit, AUDIT_FIELDS)
    verify_payload(location, tables, ids, responses, audit)


def publish_checkpoint(dest, plan, state, batch):
    parent = dest / '_checkpoints'
    parent.mkdir(exist_ok=True)
    target = parent / batch
    if target.exists():
        return verify_publication(dest, target, plan, state, [batch])
    tmp = Path(tempfile.mkdtemp(prefix='.publish_', dir=str(parent)))
    try:
        tables, ids, responses, audit = build_tables(dest, plan, state, [batch])
        write_payload(tmp, tables, ids, responses, audit)
        summary = publication_summary(dest, tmp, plan, [batch], tables, ids, audit)
        previous.atomic_json(tmp / 'summary.json', summary)
        verify_publication(dest, tmp, plan, state, [batch])
        previous.commit_directory(tmp, target)
        return summary
    except BaseException:
        shutil.rmtree(str(tmp), ignore_errors=True)
        raise


def finalize(dest, plan):
    """Publish only existing verified checkpoints. Never launches a process."""
    state = validate_state(dest, plan)
    batches = BATCHES[plan['split']]
    for b in batches:
        require((dest / '_checkpoints' / b / 'summary.json').is_file(), 'Not all batches are committed')
        verify_publication(dest, dest / '_checkpoints' / b, plan, state, [b])
    if (dest / 'summary.json').exists():
        return verify_publication(dest, dest, plan, state, batches)
    tables, ids, responses, audit = build_tables(dest, plan, state, batches)
    tmp = Path(tempfile.mkdtemp(prefix='.final_publish_', dir=str(dest)))
    try:
        write_payload(tmp, tables, ids, responses, audit)
        # A crash may have occurred after a rename and before summary publication.
        if (dest / 'data').exists():
            if (dest / 'attempts.csv').exists():
                verify_payload(dest, tables, ids, responses, audit)
            else:
                # Verify the existing data against the staged audit without modifying it.
                check = tmp / 'check'
                check.mkdir()
                (check / 'data').symlink_to((dest / 'data').resolve(), target_is_directory=True)
                shutil.copyfile(str(tmp / 'attempts.csv'), str(check / 'attempts.csv'))
                verify_payload(check, tables, ids, responses, audit)
        else:
            previous.commit_directory(tmp / 'data', dest / 'data')
        if not (dest / 'attempts.csv').exists():
            os.replace(str(tmp / 'attempts.csv'), str(dest / 'attempts.csv'))
        verify_payload(dest, tables, ids, responses, audit)
        summary = publication_summary(dest, dest, plan, batches, tables, ids, audit)
        previous.atomic_json(dest / 'summary.json', summary)
        return verify_publication(dest, dest, plan, state, batches)
    finally:
        shutil.rmtree(str(tmp), ignore_errors=True)



def verify_raw(dest, state, batches):
    # Raw PSF contents are retained. Check their presence and the input hashes.
    for batch in batches:
        for slot in state['batches'][batch]:
            for cid in slot['chain']:
                r = read_record(dest, cid)
                d = raw_directory(dest, cid)
                require(r and (d / 'input.scs').is_file()
                        and core.digest(d / 'input.scs') == r['deck_sha256']
                        and core.load_json(d / 'parameters.json') == r['point']
                        and (d / 'execution.json').is_file() and (d / 'console.log').is_file(),
                        'Raw input or execution record missing or changed')
                if r['technical_status'] == 'pass':
                    require((d / 'psf').is_dir(), 'Successful raw PSF directory missing')


def cleanup(dest, plan):
    """Archive all raw data after publication and process exit. Preserve PSFs."""
    state = validate_state(dest, plan)
    verify_publication(dest, dest, plan, state, BATCHES[plan['split']])
    no_live_marker(dest / '_ocean_active.json')
    verify_raw(dest, state, BATCHES[plan['split']])
    work, raw = dest / '_work', dest / 'raw'
    require(not work.is_symlink() and not raw.is_symlink(), 'Unsafe raw directory')
    if not work.exists():
        return
    raw.mkdir(exist_ok=True)
    # Precheck every process before moving any directory.
    for d in work.iterdir():
        require(d.is_dir() and not d.is_symlink(), 'Unexpected work entry')
        no_live_marker(d / 'running.json')
    for d in list(work.iterdir()):
        target = raw / d.name
        require(not target.exists(), 'Raw archive collision')
        for attempt in range(6):
            try:
                d.rename(target)
                break
            except OSError as exc:
                if exc.errno not in (errno.ENOTEMPTY, errno.EBUSY, errno.EAGAIN, errno.EACCES) or attempt == 5:
                    raise
                time.sleep(min(2**attempt, 8))
    if work.exists():
        work.rmdir()
    verify_publication(dest, dest, plan, state, BATCHES[plan['split']])


def run_stream(dest, plan, renderer, lock, budget_callback=None):
    initialize(plan['split'], plan, renderer)
    for batch in BATCHES[plan['split']]:
        state = validate_state(dest, plan)
        cp = dest / '_checkpoints' / batch
        if cp.exists():
            verify_publication(dest, cp, plan, state, [batch])
            continue
        while True:
            state, pending = advance_state(dest, plan, batch)
            if not pending:
                # A reserve can itself fail. Re-evaluate before publishing.
                for slot in state['batches'][batch]:
                    r = read_record(dest, slot['chain'][-1])
                    require(r is not None, 'Missing attempt')
                if any(read_record(dest, s['chain'][-1])['technical_status']=='failed'
                       for s in state['batches'][batch]):
                    continue
                publish_checkpoint(dest, plan, state, batch)
                break
            rd, count = make_queue(dest, batch, pending, renderer)
            run_ocean(dest, rd, count, lock)
            for c in pending:
                collect_attempt(dest, c, renderer[0])
        print('Stage 4C %s batch committed.' % plan['split'], flush=True)
        if budget_callback:
            budget_callback()
    finalize(dest, plan)
    cleanup(dest, plan)


def check_dependencies():
    pins = {'sd_ctle_stage4b.py': '3f2c3eb4af3149a743455e43a5bad2493744a06180d50b8d30dad0ef07238b55',
            'sd_ctle_five.py': '719e43b6d872bebb06945e822258ce7f7fd926de47d8f7bf03c59cf614db95e8',
            'sd_ctle_joint.py': 'eb6f418ffdb274edf75bd655f73963bd80ebb01503d649ef9f0312e62645e626'}
    for name, digest in pins.items():
        read_pinned(ROOT / name, digest)
    # Git stores LF; the Stage 4B locked v03 hash was computed with CRLF.
    v03 = (ROOT / 'sd_ctle_v03.json').read_bytes().replace(b'\r\n', b'\n')
    require(sha(v03.replace(b'\n', b'\r\n')) ==
            '540e802cd71a5993efc09bdd51f160af61fec2d82165425fb967c90364746061',
            'Stage 4B base configuration changed')



def deck_check(plans, renderer):
    """Render a small selection in memory. Never invokes Ocean or Spectre."""
    topo, _, lines, names = renderer
    for split, plan in plans.items():
        require(plan['originals'], 'Empty stream')
        for row in plan['originals'][:3 if split == 'development' else 1]:
            point = dict(row['parameters_si'], sample_id=row['candidate_id'])
            deck = core.render(lines, names, point, topo)
            declarations = [line for line in deck.splitlines() if line.strip().startswith('parameters ')]
            require(len(declarations) == 1, 'Rendered parameter declaration mismatch')
            for field, symbol in SYMBOLS.items():
                value = core.attribute(declarations[0], symbol)
                require(value is not None and float(value) == point[field], 'Rendered SI parameter mismatch')
            require(deck.count('acResp ac start=100k stop=100G dec=200') == 1,
                    'Rendered AC setup changed')
    print('In-memory deck checks passed for the selected split.')
    return 0


def project_lock():
    directory = Path(tempfile.gettempdir()) / ('ctle_stage4c_locks_%d' % os.getuid())
    directory.mkdir(mode=0o700, exist_ok=True)
    require(not directory.is_symlink() and directory.stat().st_uid == os.getuid()
            and not (directory.stat().st_mode & 0o077), 'Unsafe local lock directory')
    return directory / (sha(str(PROJECT.resolve()).encode('utf-8')) + '.lock')


def stream_plans(records):
    return {s: stream_plan(records, s) for s in BATCHES}


def existing_plans(plans):
    for split, plan in plans.items():
        dest = output(split)
        if dest.exists():
            verify_metadata(dest, plan)
            validate_state(dest, plan)


def status_report(plans):
    result = {}
    for split, plan in plans.items():
        dest = output(split)
        if not dest.exists():
            result[split] = {'state': 'not_started'}
            continue
        verify_metadata(dest, plan)
        state = validate_state(dest, plan)
        result[split] = {'state': 'published' if (dest / 'summary.json').is_file() else 'in_progress',
                         'batches': {b: (dest / '_checkpoints' / b / 'summary.json').is_file()
                                     for b in BATCHES[split]}}
    print(json.dumps(result, indent=2))


def stream_budget(dest, plan):
    """Count persisted launches without including candidate IDs or parameters."""
    ids = candidates_by_id(plan)
    originals = {r['candidate_id'] for r in plan['originals']}
    counts = Counter()
    extra_confirmed = extra_possible = 0
    for d in (dest / '_starts').glob('*'):
        require(d.is_dir() and d.name in ids, 'Unknown launch record')
        states = Counter()
        for p in d.glob('*.json'):
            state = core.load_json(p)['state']
            require(state in ('started', 'launch_intent', 'not_started'), 'Invalid launch state')
            states[state] += 1
        confirmed = states['started']
        possible = confirmed + states['launch_intent']
        baseline = 1 if d.name in originals else 0
        extra_confirmed += max(0, confirmed - baseline)
        extra_possible += max(0, possible - baseline)
        counts.update(states)
    records = Counter()
    for p in record_paths(dest):
        require(p.name in ids, 'Unknown attempt record')
        r = read_record(dest, p.name)
        records['attempts'] += 1
        records['technical_failures'] += r['technical_status'] == 'failed'
        records['reserve_attempts'] += p.name not in originals
    return {'initialized': dest.is_dir(), 'confirmed_launches': counts['started'],
            'uncertain_launch_intents': counts['launch_intent'],
            'not_started': counts['not_started'], 'recorded_attempts': records['attempts'],
            'technical_failures': records['technical_failures'],
            'recorded_reserve_attempts': records['reserve_attempts'],
            'extra_confirmed': extra_confirmed, 'extra_possible': extra_possible}


def budget_report(split, plan, development_plan=None):
    """Development never inspects blind output. Combined totals stay private."""
    streams = {split: stream_budget(output(split), plan)}
    if split == 'blind' and development_plan is not None and DEV_OUT.is_dir():
        verify_metadata(DEV_OUT, development_plan, allow_legacy=True)
        streams['development'] = stream_budget(DEV_OUT, development_plan)
    limit = SPEC['extra_simulation_budget_per_topology']
    confirmed = sum(s['extra_confirmed'] for s in streams.values())
    possible = sum(s['extra_possible'] for s in streams.values())
    return {'topology': 'SD-CTLE', 'scope': 'development_only' if split == 'development'
            else 'blind_and_available_development', 'budget_extra_simulations': limit,
            'streams': streams, 'extra_confirmed': confirmed, 'extra_possible': possible,
            'remaining_conservative': limit - possible,
            'budget_status': 'EXCEEDED' if possible > limit else
                             'AT_BUDGET' if possible == limit else 'WITHIN_BUDGET'}


def write_budget(split, plan, development_plan=None):
    dest = output(split)
    if not dest.is_dir():
        return
    report = budget_report(split, plan, development_plan)
    previous.atomic_json(dest / 'budget_report.json', report)
    if report['budget_status'] != 'WITHIN_BUDGET':
        print('Stage 4C %s extra-simulation budget: %s.' % (split, report['budget_status']), flush=True)


def parse_cli(args):
    require(args.count('--blind') <= 1, 'Duplicate --blind')
    split = 'blind' if '--blind' in args else 'development'
    rest = [a for a in args if a != '--blind']
    require(len(rest) <= 1 and (not rest or rest[0] in
            ('run','preflight','deck-check','status','verify','finalize','cleanup','budget','adopt')),
            'Usage: run_sd_ctle_stage4c.sh [--blind] [run|preflight|deck-check|status|verify|finalize|cleanup|budget|adopt]')
    return split, rest[0] if rest else 'run'


def main():
    args = sys.argv[1:]
    if args and args[0].startswith('_'):
        if args[0] == '_simulate' and len(args) == 2:
            return simulate(int(args[1]))
        if args[0] == '_needs_extract' and len(args) == 2:
            return needs_extract(int(args[1]))
        if args[0] == '_mark_extract' and len(args) == 3 and args[2] in ('0','1'):
            return mark_extract(int(args[1]), args[2] == '1')
        raise ValueError('Invalid internal worker command')
    split, mode = parse_cli(args)
    check_dependencies()
    check_git_isolation()
    records = load_inputs()
    reference_setup()
    plan = stream_plan(records, split)
    plans = {split: plan}
    # The development plan is used only for the explicitly requested private total.
    development_plan = stream_plan(records, 'development') if split == 'blind' else None
    dest = output(split)
    if mode == 'preflight':
        print('Frozen inputs, quotas, mapping references and Git isolation verified. No simulation started.')
        return 0
    if mode == 'deck-check':
        return deck_check(plans, prepare_renderer())
    if mode == 'status':
        status_report(plans)
        return 0
    if mode == 'budget':
        if dest.exists():
            verify_metadata(dest, plan)
        print(json.dumps(budget_report(split, plan, development_plan), indent=2))
        return 0
    if mode == 'verify':
        existing_plans(plans)
        require((dest / 'summary.json').is_file(), 'Publication incomplete: ' + split)
        state = validate_state(dest, plan)
        for batch in BATCHES[split]:
            verify_publication(dest, dest / '_checkpoints' / batch, plan, state, [batch])
        verify_publication(dest, dest, plan, state, BATCHES[split])
        verify_raw(dest, state, BATCHES[split])
        print('Stage 4C %s publication verified.' % split)
        return 0
    with project_lock().open('a+') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                raise StageError('Stage 4C is already running; no concurrent writes')
            raise
        if mode == 'adopt':
            adopt(dest, plan)
            print('Stage 4C %s runtime lock verified.' % split)
            return 0
        existing_plans(plans)
        if mode in ('finalize', 'cleanup'):
            require(dest.is_dir(), 'Stream not initialized: ' + split)
            if mode == 'finalize':
                finalize(dest, plan)
            else:
                cleanup(dest, plan)
            write_budget(split, plan, development_plan)
            print('Stage 4C %s %s completed.' % (split, mode))
            return 0
        if split == 'blind':
            # Validate any available development totals before starting private work.
            budget_report(split, plan, development_plan)
        # Publishing complete checkpoints needs no Cadence installation.
        unfinished = not (dest / 'summary.json').is_file() and not all(
            (dest / '_checkpoints' / b / 'summary.json').is_file() for b in BATCHES[split])
        renderer = None
        if unfinished:
            for tool in ('ocean','spectre'):
                require(shutil.which(tool), 'Cadence executable unavailable: ' + tool)
            renderer = prepare_renderer()
            version = subprocess.run(['spectre', '-W'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     universal_newlines=True, env=core.cadence_env())
            require(version.returncode == 0, 'Spectre version check failed')
            renderer[1]['provenance']['spectre_version'] = version.stdout.strip()
            if (dest / 'config.json').is_file():
                old = core.load_json(dest / 'config.json')['provenance']['spectre_version']
                require(old == version.stdout.strip(), 'Spectre version changed since initialization')
        try:
            if not unfinished:
                finalize(dest, plan)
                cleanup(dest, plan)
            else:
                run_stream(dest, plan, renderer, lock,
                           budget_callback=lambda: write_budget(split, plan, development_plan))
        except BaseException:
            if split == 'blind' and dest.is_dir():
                with (dest / 'orchestrator.log').open('a', encoding='utf-8') as f:
                    traceback.print_exc(file=f)
            raise
        finally:
            write_budget(split, plan, development_plan)
        print('Stage 4C %s publication verified.' % split)
    return 0


if __name__ == '__main__':
    def interrupted(signum, frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupted)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('Interrupted. Raw files and checkpoints retained; rerun the launcher after workers exit.',
              file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        # Never print row contents or private exception messages to the terminal.
        if sys.argv[1:2] and not sys.argv[1].startswith('_') and isinstance(exc, StageError):
            message = str(exc)
            if any(x in message for x in ('parameters_si', 'SD_4C_', 'random_stream_id')):
                message = 'Private input validation failed'
            print('Stage 4C stopped: ' + message, file=sys.stderr)
        else:
            print('Stage 4C stopped (%s). Inspect the corresponding stream logs; '
                  'raw files retained.' % type(exc).__name__, file=sys.stderr)
        sys.exit(2)
