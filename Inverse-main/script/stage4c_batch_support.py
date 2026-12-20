"""Frozen-plan and publication additions for the four Stage 4B simulation cores."""
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from stage4c_frozen_inputs import PREFLIGHT, ROOT, read_json, sha


META = ('config.json', 'topology.json', 'sampling_plan.json', 'template.scs', 'mapping.il')
TABLES = ('parameters', 'circuit_op', 'mos_op', 'validation', 'response_metrics',
          'sampling_manifest')
EXTRA = ('split', 'frozen_uid', 'actual_uid', 'frozen_candidate_id', 'attempt_number')
GRID = np.logspace(5, 11, 1201)
TRUE = ('true', 'pass', '1')
# The original launcher passed relative worker paths to an Ocean started in the batch directory.
RELATIVE_LAUNCHER_SHA256 = 'e733c875ddb072395976f5dded7ce7d8333748c82e07422a49e4783cec459366'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def atomic(path, payload):
    tmp = path.with_name('.' + path.name + '.tmp')
    with tmp.open('wb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(tmp), str(path))
    syncdir(path.parent)


def syncdir(path):
    if os.name == 'posix':
        import errno
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        except OSError as error:
            if error.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EBADF):
                raise
        finally:
            os.close(fd)


def save(path, obj):
    atomic(path, (json.dumps(obj, sort_keys=True, allow_nan=False) + '\n').encode('utf-8'))


def canonical(rows):
    return ''.join(json.dumps(r, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
                   + '\n' for r in rows).encode('utf-8')


def private_check():
    private = PREFLIGHT / 'private_blind'
    require(private.is_dir() and not private.is_symlink(), 'Private directory unavailable or redirected')
    # The nested rule also covers a checkout exported to Linux without .git.
    require('/private_blind/' in (PREFLIGHT / '.gitignore').read_text().splitlines(),
            'Private Stage 4C ignore rule missing')
    relative = str(private.relative_to(ROOT))
    git = ['git', '-C', str(ROOT)]
    if shutil.which('git') and subprocess.call(git + ['rev-parse', '--is-inside-work-tree'],
                                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
        for name in ('blind_manifest.jsonl', 'reserve_manifest.jsonl', 'private_seeds.json',
                     'stage4c/output-probe'):
            require(subprocess.call(git + ['check-ignore', '-q', '--', relative + '/' + name]) == 0,
                    'Private Stage 4C path not ignored')
        require(not subprocess.check_output(git + ['ls-files', '--', relative]),
                'Private Stage 4C path is Git tracked')
    return private


def frozen(spec, split):
    """Hash full JSONL bytes, then hash canonical filtered rows in source order."""
    private = private_check()
    config_path = PREFLIGHT / 'stage4c_preflight_config.json'
    report_path = PREFLIGHT / 'preflight_results.json'
    require(sha(config_path) == spec['freeze_config_sha256'] and
            sha(report_path) == spec['freeze_report_sha256'], 'Frozen config/report hash changed')
    config, report = read_json(config_path), read_json(report_path)
    top = spec['topology']
    policy = next(t for t in config['topologies'] if t['topology'] == top)
    groups = {g['name']: g for g in policy['groups']}
    stats = next(t for t in report['groups'] if t['topology'] == top)
    manifest = (PREFLIGHT if split == 'development' else private) / (split + '_manifest.jsonl')

    def records(path, glob_hash, topo_hash):
        require(path.is_file(), 'Missing frozen file %s (SHA-256 %s)' % (path.name, glob_hash))
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == glob_hash, 'Frozen file hash changed: ' + path.name)
        rows = [json.loads(line) for line in data.splitlines()]
        selected = [r for r in rows if r['topology'] == top]
        require(hashlib.sha256(canonical(selected)).hexdigest() == topo_hash,
                'Topology-specific hash changed: ' + path.name)
        return selected

    candidates = records(manifest, report[split + '_sha256'], stats[split + '_manifest_sha256'])
    reserves = records(private / 'reserve_manifest.jsonl', report['reserve_sha256'], stats['reserve_sha256'])
    require(len(reserves) == spec['reserve_count'], 'Reserve count mismatch')
    seen = set()
    for row in candidates + reserves:
        cid, uid = row['candidate_id'], row['uid']
        require(isinstance(cid, str) and re.fullmatch(r'[A-Za-z0-9_]+', cid)
                and uid == top + '|stage4c|' + cid and uid not in seen
                and row['config_sha256'] == spec['freeze_config_sha256'], 'Frozen identity mismatch')
        seen.add(uid)
        bounds = groups[row['group']]['parameter_bounds']
        require(set(bounds) == set(row['parameters_si']) == set(spec['fields']), 'Parameter fields differ')
        for field, value in row['parameters_si'].items():
            b = bounds[field]
            require(math.isfinite(value) and b['lower'] - 1e-20 <= value <= b['upper'] + 1e-20,
                    'Frozen design outside group bounds')
            step = b['quantization_step']
            require(step is None or abs(value / step - round(value / step)) < 1e-6,
                    'Frozen design off geometry grid')
    require(all(r['split'] == split for r in candidates), 'Mixed candidate split')
    batches = defaultdict(list)
    for row in candidates:
        batches[row['batch_id']].append(row)
    expected = {'%s_%03d' % (split, n) for n in range(1, 10 if split == 'development' else 2)}
    require(set(batches) == expected and all(len(b) == 500 for b in batches.values()),
            'Frozen batch allocation mismatch')
    counts = Counter(r['group'] for r in candidates)
    require(all(counts[g] == groups[g][split + '_count'] for g in groups), 'Frozen group quota mismatch')
    selected = defaultdict(list)
    for row in reserves:
        require(row['split'] == 'reserve_unscheduled' and row['batch_id'] == 'unscheduled_reserve'
                and row['reserve_for'] in ('development', 'blind'), 'Reserve identity changed')
        if row['reserve_for'] == split:
            selected[row['group']].append(row)
    for group in groups:
        rows = selected[group]
        rows.sort(key=lambda r: r['reserve_order_within_split'])
        require([r['reserve_order_within_split'] for r in rows] == list(range(1, 33)),
                'Reserve ordering changed')
    return {'split': split, 'topology': top, 'count': len(candidates), 'groups': counts,
            'freeze_config_sha256': spec['freeze_config_sha256'],
            'manifest_sha256': stats[split + '_manifest_sha256'], 'reserve_sha256': stats['reserve_sha256'],
            'batches': dict(batches), 'reserves': dict(selected),
            'global_bounds': groups['global_lhs']['parameter_bounds']}


def process_id(pid):
    try:
        rest = Path('/proc/%d/stat' % pid).read_text().rsplit(')', 1)[1].split()
        if rest[0] != 'Z':
            return [pid, rest[19], Path('/proc/sys/kernel/random/boot_id').read_text().strip()]
    except (OSError, IndexError):
        pass
    return None


def active(path):
    if not path.exists():
        return False
    identity = read_json(path)
    return identity is not None and identity == process_id(identity[0])


def quiescence_issue(out):
    if active(out / '_ocean.json'):
        return 'Previous OCEAN still active'
    work = out / '_work_tmp'
    for marker in work.rglob('stage4c_helper.json'):
        if active(marker):
            return 'Previous Python helper still active'
    # Path's Stage 4B process-cwd guard also catches children detached from Ocean.
    prefix = str(work.resolve()) + '/'
    for path in Path('/proc').glob('[0-9]*/cwd'):
        try:
            cwd = os.readlink(str(path))
        except OSError:
            continue
        if cwd.startswith(prefix):
            return 'A Cadence process still owns work files'
    return None


def quiet(out, wait=0):
    deadline = time.monotonic() + wait
    issue = quiescence_issue(out)
    while issue and time.monotonic() < deadline:
        time.sleep(1)
        issue = quiescence_issue(out)
    require(issue is None, issue)


def hash_files(path, names):
    return {name: sha(path / name) for name in names}


def compare_mapping(mapped, reference, includes, expected):
    require(includes == expected, 'Stage 4B PDK include or section differs')
    for key in ('ports', 'nodes', 'sources', 'response_definition'):
        require(mapped[key] == reference[key], 'Stage 4B mapping changed: ' + key)
    keys = ('name', 'd', 'g', 's', 'b')
    logical = lambda topology: [tuple(d.get(k) for k in keys) for d in topology['devices']]
    require(logical(mapped) == logical(reference), 'Stage 4B MOS connectivity changed')


def guarded_cli(adapter, config, argv):
    try:
        return main(adapter, config, argv)
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print('%s Stage 4C: %s' % (adapter.PREFIX, error), file=sys.stderr)
        return 2


def atomic_directory(staging, destination):
    for file in staging.rglob('*'):
        if file.is_file():
            with file.open('r+b') as stream:
                os.fsync(stream.fileno())
    for path in sorted((p for p in staging.rglob('*') if p.is_dir()),
                       key=lambda p: -len(p.parts)):
        syncdir(path)
    syncdir(staging)
    require(not destination.exists(), 'Refusing to overwrite ' + str(destination))
    staging.rename(destination)
    syncdir(destination.parent)


def choose_candidate(original, attempts, reserves, consumed):
    if not attempts:
        return original
    group = original['group']
    index = consumed.get(group, 0)
    require(index < len(reserves[group]), 'Frozen reserve exhausted: ' + group)
    return reserves[group][index]


def technical_failure(execution, extraction_ok, validation, response, log):
    if execution['status'] != 'completed':
        return 'SPECTRE_' + execution['status'].upper()
    if re.search(r'\b(?:MODEL_RANGE|CMI-2440)\b', log + '\n' + (validation.get('failure_reason') or ''), re.I):
        return 'MODEL_RANGE'
    if response is None or validation.get('ac_data_pass') != 'pass' or (
            response.shape != GRID.shape or not np.isfinite(response).all()):
        return 'AC_INVALID'
    if (not extraction_ok or validation.get('op_data_pass') != 'pass'
            or validation.get('dc_success') != 'pass' or validation.get('run_status') != 'completed'):
        return 'OP_OR_EXTRACTION_INCOMPLETE'
    return None


def headers(reference):
    result = {}
    for table in TABLES:
        with (reference / 'data' / (table + '.csv')).open(newline='', encoding='utf-8-sig') as f:
            result[table] = next(csv.reader(f))
    result['sampling_manifest'] += list(EXTRA)
    return result


def csv_rows(directory, table):
    with (directory / (table + '.csv')).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def payload(directory, schema, tables, responses):
    directory.mkdir()
    for name, fields in schema.items():
        with (directory / (name + '.csv')).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows({field: row.get(field) for field in fields} for row in tables[name])
    ids = [r['sample_id'] for r in tables['parameters']]
    values = np.asarray(responses, dtype=np.complex128).reshape(len(ids), len(GRID))
    np.save(str(directory / 'frequency.npy'), GRID, allow_pickle=False)
    np.savez_compressed(str(directory / 'ac_response.npz'), sample_ids=np.asarray(ids, dtype=str),
                        H_real=values.real, H_imag=values.imag)


def verify_payload(directory, schema, slots, devices):
    tables = {t: csv_rows(directory, t) for t in TABLES}
    for table, fields in schema.items():
        with (directory / (table + '.csv')).open(newline='', encoding='utf-8') as f:
            require(next(csv.reader(f)) == fields, 'CSV schema changed: ' + table)
    manifests = tables['sampling_manifest']
    ids = [r['sample_id'] for r in manifests]
    require(len(ids) == len(slots) == len(set(ids)), 'Invalid sample ID coverage')
    for table in set(TABLES) - {'mos_op'}:
        require([r['sample_id'] for r in tables[table]] == ids, 'Row order mismatch: ' + table)
    require([(r['sample_id'], r['device_name']) for r in tables['mos_op']]
            == [(sid, device) for sid in ids for device in devices], 'MOS sample/device mismatch')
    for actual, original, params, check, metrics in zip(manifests, slots, tables['parameters'],
            tables['validation'], tables['response_metrics']):
        require(actual['frozen_uid'] == original['uid'] and actual['batch_id'] == original['batch_id']
                and actual['sampling_group'] == original['group'] and actual['split'] == original['split'],
                'Frozen slot identity mismatch')
        require(all(params[k] == actual[k] for k in original['parameters_si'])
                and actual['ac_data_pass'] == metrics['ac_data_pass'] == 'pass'
                and all(actual[k] == check[k] for k in ('numeric_op_pass', 'op_data_pass', 'run_status')),
                'Manifest, validation, OP or SI parameters disagree')
    require(np.array_equal(np.load(str(directory / 'frequency.npy'), allow_pickle=False), GRID),
            'Frequency grid mismatch')
    with np.load(str(directory / 'ac_response.npz'), allow_pickle=False) as z:
        require(set(z.files) == {'sample_ids', 'H_real', 'H_imag'} and list(z['sample_ids']) == ids,
                'NPZ sample order mismatch')
        for field in ('H_real', 'H_imag'):
            require(z[field].dtype == np.float64 and z[field].shape == (len(ids), len(GRID))
                    and np.isfinite(z[field]).all(), 'Invalid NPZ data')
        response = z['H_real'] + 1j * z['H_imag']
    return tables, response


class BatchDriver:
    def __init__(self, adapter, config, split, out=None):
        self.adapter = adapter
        # Python 3.6 can leave __file__ relative when called as "python script/helper.py".
        self.config_path = config.resolve()
        self.spec = read_json(self.config_path)
        self.split = split
        self.top = self.spec['topology']
        stage = PREFLIGHT.parent
        self.reference = stage / self.top / 'stage4b'
        self.out = out or (stage / self.top / 'stage4c' if split == 'development'
                           else PREFLIGHT / 'private_blind' / 'stage4c' / self.top)
        self.reserve_file = (out.parent / ('private-reserve-' + split + '.json') if out else
                             PREFLIGHT / 'private_blind' / 'stage4c' / '_reserve_index' /
                             (self.top + '_' + split + '.json'))
        self.schema = headers(self.reference)

    def reference_metadata(self):
        require(hash_files(self.reference, self.spec['reference_sha256']) ==
                self.spec['reference_sha256'], 'Stage 4B reference changed')
        config = read_json(self.reference / 'config.json')
        topology = read_json(self.reference / 'topology.json')
        require(config['expected_points'] == 1201 and config['points_per_decade'] == 200
                and config['phase_minus_deg'] == 180 and config['number_of_fingers'] == 8
                and config['multiplicity'] == 1
                and topology['response_definition'] == '(out_p-out_n)/(in_p-in_n)',
                'Historical circuit or grid mismatch')
        require({x['field'] for x in topology['parameters']} == set(self.spec['fields']),
                'Historical parameter fields mismatch')
        return config, topology

    def bindings(self, offline=False):
        config, topology = self.reference_metadata()
        includes = config['provenance']['resolved_model_files']
        require(includes, 'No verified Stage 4B model include')
        if not offline:
            for model in includes:
                require(sha(Path(model['path'])) == model['sha256'], 'Stage 4B PDK include hash changed')
            return self.adapter.prepare(self.reference / 'template.scs', config, topology, includes)
        # A local stub lets the unchanged Stage 4B parser exercise the real circuit
        # on hosts without the licensed PDK. No render path can execute a deck.
        with tempfile.TemporaryDirectory(prefix='ctle4c-deck-') as temp:
            stub = Path(temp) / 'offline_stub.scs'
            stub.write_text('// offline parser fixture\n', encoding='utf-8')
            source = Path(temp) / 'template.scs'
            raw = (self.reference / 'template.scs').read_text(encoding='utf-8')
            raw = re.sub(r'^(\s*include\s+)"[^"]+"', lambda m: m[1] + '"' + stub.as_posix() + '"',
                         raw, flags=re.M)
            source.write_text(raw, encoding='utf-8')
            config['model_include'] = stub.as_posix()
            fixture = [dict(path=str(stub.resolve()), sha256=sha(stub),
                            section=config['model_section'])]
            lines, names = self.adapter.prepare(source, config, topology, fixture)
            replacement = ('include "%s" section=%s' % (includes[0]['path'], includes[0]['section']))
            lines = [replacement if line.lstrip().startswith('include ') else line for line in lines]
            return lines, names

    def check_paths(self):
        # Allow the mounted project itself to be a link. Reject redirects within stage4.
        for path in (self.out,) + tuple(self.out.parents):
            if path == PREFLIGHT.parent:
                break
            require(not path.is_symlink(), 'Redirected Stage 4C output path')

    def code_hashes(self):
        home = self.config_path.parent
        entry = self.spec['entry']
        names = [entry + ext for ext in ('.py', '.ocn', '_v01.json')]
        names += [entry.replace('stage4c', 'stage4b') + '.py',
                  Path(__file__).name, 'stage4c_frozen_inputs.py']
        names.extend(self.adapter.CORE_DEPENDENCIES)
        return hash_files(home, names)

    def initialize(self, plan, bindings):
        if self.out.exists():
            self.check_metadata(plan)
            return
        self.out.parent.mkdir(parents=True, exist_ok=True)
        config, topology = self.reference_metadata()
        config.pop('sampling', None)
        config.update(stage='stage4c', split=self.split, pilot_n=plan['count'],
                      sampling_method='lhs', sampling_source='frozen_stage4c')
        if 'lhs_sample_count' in config:
            config['lhs_sample_count'] = plan['count']
        # Do not publish unused reserve vectors, including development reserves.
        mask = os.umask(0o077)
        try:
            self.reserve_file.parent.mkdir(parents=True, exist_ok=True)
            for path in (self.reserve_file, self.reserve_file.parent,
                         self.reserve_file.parent.parent):
                require(not path.is_symlink(), 'Redirected private reserve path')
            if self.reserve_file.exists():
                require(read_json(self.reserve_file) == plan['reserves'], 'Private reserve index changed')
            else:
                save(self.reserve_file, plan['reserves'])
        finally:
            os.umask(mask)
        staging = Path(tempfile.mkdtemp(prefix='.stage4c-prepare-', dir=str(self.out.parent)))
        try:
            for name in ('template.scs', 'mapping.il'):
                shutil.copyfile(str(self.reference / name), str(staging / name))
            save(staging / 'config.json', config)
            save(staging / 'sampling_plan.json', {k: v for k, v in plan.items()
                                                  if k not in ('originals', 'reserves')})
            topology.update(stage='stage4c', split=self.split, sample_prefix=self.adapter.PREFIX)
            if 'sweep' in topology:
                topology['sweep'] = dict(mode='frozen_stage4c', count=plan['count'])
            if 'sampling_mode' in topology:
                topology['sampling_mode'] = 'frozen_stage4c'
            for name in ('config', 'sampling_plan', 'template', 'mapping'):
                suffix = {'template':'.scs', 'mapping':'.il'}.get(name, '.json')
                topology[name + '_sha256'] = sha(staging / (name + suffix))
            # The original RC map contains per-sample hashes belonging to Stage 4B.
            topology.pop('input_sha256_by_sample', None)
            save(staging / 'topology.json', topology)
            plans = staging / '_plans'
            plans.mkdir()
            save(plans / 'bindings.json', bindings)
            for batch, slots in plan['batches'].items():
                save(plans / (batch + '.json'), dict(slots=slots, global_bounds=plan['global_bounds']))
            metadata = hash_files(staging, META)
            metadata.update(hash_files(staging, sorted('_plans/' + p.name for p in plans.iterdir())))
            save(staging / '_locked.json', dict(metadata=metadata, code_sha256=self.code_hashes(),
                                                reserve_index_sha256=sha(self.reserve_file)))
            atomic_directory(staging, self.out)
        finally:
            if staging.is_dir():
                shutil.rmtree(str(staging))

    def check_metadata(self, plan, repair_unstarted_launcher=False):
        self.check_paths()
        require((self.out / '_locked.json').is_file(),
                'Existing output is from a different implementation. Preserve it before starting.')
        lock = read_json(self.out / '_locked.json')
        required = set(META) | {'_plans/bindings.json'} | {
            '_plans/%s.json' % batch for batch in plan['batches']}
        require(set(lock['metadata']) == required and
                lock['metadata'] == hash_files(self.out, lock['metadata'])
                and lock['reserve_index_sha256'] == sha(self.reserve_file)
                and read_json(self.reserve_file) == plan['reserves']
                and read_json(self.out / 'sampling_plan.json') ==
                {k: v for k, v in plan.items() if k not in ('originals', 'reserves')},
                'Resume input or locked metadata changed')
        current = self.code_hashes()
        if lock['code_sha256'] == current:
            return
        previous = dict(current)
        previous[Path(__file__).name] = RELATIVE_LAUNCHER_SHA256
        require(repair_unstarted_launcher and lock['code_sha256'] == previous,
                'Locked Stage 4C code changed')
        # Called by run while holding the stage lock. A completed or partial
        # sample must never be adopted under a different implementation.
        quiet(self.out)
        work = self.out / '_work_tmp'
        require(not any((self.out / name).exists() for name in (
            'data', 'summary.json', 'attempts.json', '_checkpoints', '_final_pending')),
            'Launcher repair requires an unstarted output')
        for path in work.iterdir() if work.exists() else ():
            require(path.name in plan['batches'] and path.is_dir() and not path.is_symlink()
                    and all(p.is_file() and not p.is_symlink()
                            and p.name in ('state.json', 'ocean_console.log') for p in path.iterdir()),
                    'Launcher repair requires a batch with no sample artifacts')
            state = read_json(path / 'state.json')
            require(state == dict(next_slot=0, accepted=[], attempts=[], used={}, initial_used={}),
                    'Launcher repair requires an empty batch state')
        lock['code_sha256'] = current
        save(self.out / '_locked.json', lock)
        print('Updated launcher lock for the unstarted Stage 4C output.', flush=True)

    def work(self, batch):
        return self.out / '_work_tmp' / batch

    def checkpoint(self, batch):
        return self.out / '_checkpoints' / batch

    def raw(self, batch, cid):
        return self.adapter.raw_directory(self.work(batch), cid)

    def state(self, batch):
        return read_json(self.work(batch) / 'state.json')

    def batch_setup(self, batch, used):
        path = self.work(batch) / 'state.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            save(path, dict(next_slot=0, accepted=[], attempts=[], used=dict(used), initial_used=dict(used)))
        require(self.state(batch)['initial_used'] == dict(used), 'Batch reserve cursor differs')

    def load_worker(self, batch):
        expected = os.environ['CTLE4C_BATCH_HASH']
        path = self.out / '_plans' / (batch + '.json')
        require(sha(path) == expected, 'Worker batch plan changed')
        bindings = self.out / '_plans' / 'bindings.json'
        require(sha(bindings) == os.environ['CTLE4C_BINDINGS_HASH'], 'Worker netlist bindings changed')
        self.topology = read_json(self.out / 'topology.json')
        require(sha(self.out / 'topology.json') == os.environ['CTLE4C_TOPOLOGY_HASH']
                and sha(self.out / 'config.json') == self.topology['config_sha256'],
                'Worker topology/config changed')
        self.adapter.configure(read_json(self.out / 'config.json'))
        self.lines, self.names = read_json(bindings)
        require(sha(self.reserve_file) == os.environ['CTLE4C_RESERVE_HASH'], 'Worker reserve index changed')
        return dict(read_json(path), reserves=read_json(self.reserve_file))

    def attempt(self, batch, candidate):
        point = dict(candidate['parameters_si'], sample_id=candidate['candidate_id'])
        directory = self.raw(batch, point['sample_id'])
        directory.mkdir(parents=True, exist_ok=True)
        deck = self.adapter.render(self.lines, self.names, point, self.topology).encode('utf-8')
        for name, data in (('parameters.json', canonical([point])), ('input.scs', deck)):
            path = directory / name
            if path.exists():
                require(path.read_bytes() == data, 'Existing attempt input changed')
            else:
                atomic(path, data)
        return directory, point

    def worker(self, action, batch, args):
        require(re.fullmatch(self.split + r'_\d{3}', batch), 'Invalid worker batch')
        require(process_id(int(os.environ['CTLE4C_OWNER'])) == json.loads(os.environ['CTLE4C_OWNER_ID']),
                'Driver is inactive')
        locked = self.load_worker(batch)
        state = self.state(batch)
        limit = int(os.environ.get('CTLE4C_SLOT_LIMIT', len(locked['slots'])))
        if state['next_slot'] >= min(limit, len(locked['slots'])):
            print('done')
            return
        original = locked['slots'][state['next_slot']]
        chain = state['attempts']
        current = choose_candidate(original, chain, locked['reserves'], state['used'])
        path, point = self.attempt(batch, current)
        record_path = self.work(batch) / 'records' / (point['sample_id'] + '.json')
        record_path.parent.mkdir(exist_ok=True)
        extraction_path = path / 'stage4c_extraction.json'
        if action == 'next' and not record_path.exists():
            if not (path / 'execution.json').exists():
                helper = self.work(batch) / ('stage4c_helper.json')
                save(helper, process_id(os.getpid()))
                try:
                    self.adapter.recover(path)
                    if not (path / 'execution.json').exists():
                        launches = record_path.with_suffix('.launches')
                        count = read_json(launches) if launches.exists() else 0
                        save(launches, count + 1)
                        self.adapter.simulate(path, self.out)
                finally:
                    helper.unlink()
            if (path / 'psf').is_dir() and not extraction_path.exists():
                old = [path / n for n in ('ac.tsv', 'dc.tsv', 'extraction.log') if (path / n).is_file()]
                if old:
                    archive = Path(tempfile.mkdtemp(prefix='interrupted_extraction_', dir=str(path)))
                    for file in old:
                        file.rename(archive / file.name)
                print('extract')
                print(str(path))
                return
        if action == 'extracted':
            require(args in (['pass'], ['fail']) and (path / 'psf').is_dir()
                    and not extraction_path.exists(), 'Invalid extraction transition')
            names = [n for n in ('ac.tsv', 'dc.tsv', 'extraction.log') if (path / n).is_file()]
            for name in names:
                with (path / name).open('r+b') as stream:
                    os.fsync(stream.fileno())
            save(extraction_path, {'status': args[0], 'hashes': hash_files(path, names)})
        require(action in ('next', 'extracted'), 'Unknown worker operation')
        if record_path.exists():
            record = read_json(record_path)
        else:
            launches = record_path.with_suffix('.launches')
            record = self.collect(path, point, batch, original, current, len(chain) + 1,
                                  read_json(launches) if launches.exists() else 1,
                                  locked['global_bounds'])
            save(record_path, record)
        require(record['actual_uid'] == current['uid'] and record['frozen_uid'] == original['uid'],
                'Attempt record belongs to another frozen slot')
        if chain:
            group = original['group']
            state['used'][group] = state['used'].get(group, 0) + 1
        if record['technical_reason']:
            chain.append(point['sample_id'])
        else:
            state['accepted'].append({'sample_id': point['sample_id'], 'failed': list(chain)})
            state['next_slot'] += 1
            state['attempts'] = []
        save(self.work(batch) / 'state.json', state)
        if sum(state['used'].values()) > self.spec['extra_attempt_budget']:
            warning = self.work(batch) / 'reserve_budget_warning.json'
            if not warning.exists():
                save(warning, {'additional_reserve_attempts': sum(state['used'].values())})
                print('Additional Spectre attempt budget exceeded in selected split', file=sys.stderr)
        print('continue')

    def collect(self, path, point, batch, original, candidate, attempt_num, launch_count, global_bounds):
        execution = read_json(path / 'execution.json')
        flag = path / 'stage4c_extraction.json'
        passed = False
        if flag.is_file():
            mark = read_json(flag)
            require(mark['hashes'] == hash_files(path, mark['hashes']), 'Extracted files changed')
            passed = mark['status'] == 'pass' and set(mark['hashes']) == {
                'ac.tsv', 'dc.tsv', 'extraction.log'}
        log = '\n'.join((path / n).read_text(errors='replace')
                        for n in ('extraction.log', 'spectre.log', 'console.log') if (path / n).is_file())
        fatal = re.search(r'(?m)^(?:PSF_OPEN_ERROR|RESULT_ENUM_ERROR|DC_RESULT_MISSING|'
                          r'OP_RESULT_MISSING|AC_RESULT_MISSING|DC_EXTRACT_ERROR|OP_EXTRACT_ERROR|'
                          r'AC_EXTRACT_ERROR|OP_PATH_MISSING|BIAS_NONNUMERIC|BIAS_READ_ERROR|BIAS_SOURCE_MISSING)\b', log)
        audit = dict(frozen_uid=original['uid'], actual_uid=candidate['uid'], parameters=point,
                     attempt_number=attempt_num, batch_id=original['batch_id'],
                     split=self.split, sampling_group=original['group'], execution=execution,
                     launch_count=launch_count, raw_path=path.relative_to(self.out).as_posix())
        # Malformed extraction is an observed technical failure. Programming errors
        # and file-access problems propagate so they never consume frozen reserves.
        try:
            found, mos, circuit, v, response = self.adapter.collect(path, self.topology)
        except (ValueError, UnicodeError, OverflowError) as error:
            return dict(audit, technical_reason='EXTRACTION_PARSE_ERROR', detail=str(error))
        require(found == point, 'Collector SI parameters changed')
        self.adapter.numeric(v)
        reason = technical_failure(execution, passed and not fatal, v, response, log)
        if not reason and not self.adapter.complete_op(mos, circuit, self.topology):
            reason = 'OP_FIELDS_MISSING'
        if reason:
            return dict(audit, technical_reason=reason, validation=v)
        cid = point['sample_id']
        require([m['device_name'] for m in mos] == [d['name'] for d in self.topology['devices']],
                'Collector MOS order mismatch')
        if self.top == 'SD-CTLE':
            require(all(not m.get('op_path') or d.get('op_path') in (None, m['op_path'])
                        for m, d in zip(mos, self.topology['devices'])), 'SD MOS OP hierarchy changed')
        diagnostic = (bool((path / 'extraction.log').read_text(errors='replace').strip())
                      or any(path.glob('interrupted_*')) or bool(execution.get('recovered')))
        manifest = dict(point, **{k: v[k] for k in ('run_status', 'ac_data_pass', 'op_data_pass',
                                                   'numeric_op_pass', 'dc_operating_valid')})
        manifest.update({k: v.get(k) for k in ('region_pass', 'saturation_pass', 'voltage_pass',
                                               'body_junction_pass', 'frequency_grid_pass')})
        manifest.update(sample_id=cid, topology=self.top, stage='stage4c', batch_id=original['batch_id'],
                        sampling_group=original['group'], sampling_method='lhs',
                        sampling_config_version='v01', include_in_formal_stage4='true',
                        spectre_status=execution['status'], spectre_returncode=execution.get('returncode'),
                        diagnostics_retained=str(diagnostic).lower(),
                        diagnostics_path=str(path.relative_to(self.out).as_posix()) if diagnostic else '',
                        group_row=candidate['group_index'], sampling_origin='frozen_reserve' if attempt_num > 1 else 'frozen_lhs',
                        lhs_strata=json.dumps([candidate['lhs_strata'][f] for f in self.spec['fields']]),
                        outside_global_bounds=';'.join(f for f in self.spec['fields']
                            if not global_bounds[f]['lower'] <= point[f] <= global_bounds[f]['upper']),
                        exploratory_group=str(original['group'] in ('low_rlf', 'high_clf')
                            if self.top == 'CTLE-RC' else original['group'] == 'high_frequency_long_channel').lower(),
                        sampling_evidence_status='frozen_stage4c', group_seed=(candidate['random_stream_id']
                            if self.split == 'development' and attempt_num == 1 else None),
                        extraction_status='pass', attempted='true', completed='true', op_extraction_complete='true',
                        parameter_mapping_pass='pass', input_sha256=sha(path / 'input.scs'),
                        deck_sha256=sha(path / 'input.scs'), split=self.split,
                        frozen_uid=original['uid'], actual_uid=candidate['uid'],
                        frozen_candidate_id=original['candidate_id'], attempt_number=attempt_num)
        table = dict(parameters=[point], mos_op=mos, circuit_op=[circuit], validation=[v],
                     response_metrics=[self.adapter.metrics(cid, response)], sampling_manifest=[manifest])
        buffer = path / 'accepted_response.npz'
        with tempfile.TemporaryFile() as stream:
            np.savez_compressed(stream, H_real=response.real, H_imag=response.imag)
            stream.seek(0)
            atomic(buffer, stream.read())
        return dict(audit, technical_reason=None, tables=table, response_sha256=sha(buffer))

    def verify_audit(self, summary, manifests, plan, used):
        cursor = Counter(used)
        attempts = summary['attempts']
        ids = set()
        by_slot = defaultdict(list)
        for entry in attempts:
            by_slot[entry['frozen_uid']].append(entry)
        for row in manifests:
            original = plan['originals'][row['frozen_uid']]
            chain = by_slot.pop(original['uid'])
            for number, entry in enumerate(chain, 1):
                candidate = original if number == 1 else plan['reserves'][original['group']][cursor[original['group']]]
                if number > 1:
                    cursor[original['group']] += 1
                require(entry['actual_uid'] == candidate['uid'] and candidate['uid'] not in ids
                        and entry['attempt_number'] == number
                        and entry['parameters'] == dict(candidate['parameters_si'], sample_id=candidate['candidate_id'])
                        and entry['batch_id'] == original['batch_id'] and entry['split'] == self.split
                        and entry['sampling_group'] == original['group']
                        and bool(entry['technical_reason']) == (number < len(chain)),
                        'Attempt history or reserve order mismatch')
                ids.add(candidate['uid'])
            require(row['actual_uid'] == candidate['uid'] and row['sample_id'] == candidate['candidate_id']
                    and row['attempt_number'] == str(len(chain))
                    and all(float(row[k]) == value for k, value in candidate['parameters_si'].items()),
                    'Published parameters differ from accepted frozen candidate')
        require(not by_slot and dict(cursor) == summary['reserve_used'], 'Reserve totals differ')
        expected = self.counts(manifests, attempts)
        require(all(summary[k] == v for k, v in expected.items()), 'Summary totals differ')
        return cursor

    @staticmethod
    def counts(rows, attempts):
        extra = sum(e['attempt_number'] > 1 for e in attempts)
        return dict(planned_count=len(rows), actual_attempt_count=sum(e['launch_count'] for e in attempts),
                    attempted_count=len(attempts), technical_failure_count=sum(bool(e['technical_reason'])
                    for e in attempts), replacement_count=extra, ac_valid_count=len(rows),
                    numeric_op_pass_count=sum(r['numeric_op_pass'] in TRUE for r in rows),
                    sampling_group_counts=dict(Counter(r['sampling_group'] for r in rows)))

    def publish_batch(self, batch, slots):
        quiet(self.out)
        dest = self.checkpoint(batch)
        if dest.exists():
            return
        state = self.state(batch)
        require(state['next_slot'] == len(slots) and len(state['accepted']) == len(slots)
                and not state['attempts'], 'Batch has unfilled slots')
        dest.parent.mkdir(exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix='.batch-', dir=str(dest.parent)))
        tables = {table: [] for table in TABLES}
        responses, attempts = [], []
        try:
            for slot in state['accepted']:
                for cid in slot['failed'] + [slot['sample_id']]:
                    record = read_json(self.work(batch) / 'records' / (cid + '.json'))
                    attempts.append({k: v for k, v in record.items() if k not in ('tables', 'response_sha256')})
                for name, rows in record['tables'].items():
                    tables[name].extend(rows)
                path = self.raw(batch, slot['sample_id']) / 'accepted_response.npz'
                require(sha(path) == record['response_sha256'], 'Accepted response changed')
                with np.load(str(path), allow_pickle=False) as z:
                    responses.append(z['H_real'] + 1j * z['H_imag'])
            payload(staging / 'data', self.schema, tables, responses)
            verify_payload(staging / 'data', self.schema, slots, self.devices())
            summary = dict(self.counts(tables['sampling_manifest'], attempts), batch_id=batch,
                           attempts=attempts, reserve_used=state['used'],
                           data_sha256=hash_files(staging / 'data', self.data_names()))
            save(staging / 'summary.json', summary)
            atomic_directory(staging, dest)
        finally:
            if staging.is_dir():
                shutil.rmtree(str(staging))

    def devices(self):
        return [x['name'] for x in read_json(self.out / 'topology.json')['devices']]

    @staticmethod
    def data_names():
        return ['frequency.npy', 'ac_response.npz'] + [t + '.csv' for t in TABLES]

    def read_batch(self, batch, plan, used):
        cp = self.checkpoint(batch)
        summary = read_json(cp / 'summary.json')
        require(summary['batch_id'] == batch and summary['data_sha256'] ==
                hash_files(cp / 'data', self.data_names()), 'Checkpoint hash mismatch')
        tables, response = verify_payload(cp / 'data', self.schema, plan['batches'][batch], self.devices())
        self.verify_audit(summary, tables['sampling_manifest'], plan, used)
        return summary, tables, response

    def cleanup_batch(self, batch, summary, manifests):
        quiet(self.out)
        diagnostics = {r['sample_id'] for r in manifests if r['diagnostics_retained'] == 'true'}
        # Keep failed attempts and any successful attempt with extraction warnings.
        # Delete only known successful PSF trees, after verified checkpoint/Ocean exit.
        for attempt in summary['attempts']:
            cid = attempt['parameters']['sample_id']
            path = self.raw(batch, cid)
            if attempt['technical_reason'] or cid in diagnostics:
                continue
            psf = path / 'psf'
            if psf.exists():
                require(not psf.is_symlink(), 'Refusing redirected PSF cleanup')
                for retry in range(7):
                    try:
                        shutil.rmtree(str(psf))
                        break
                    except FileNotFoundError:
                        if not psf.exists():
                            break
                        if retry == 6:
                            raise
                    except OSError:
                        if retry == 6:
                            raise
                    time.sleep(min(0.25 * (2 ** retry), 4))

    def verify_final(self, plan):
        summary = read_json(self.out / 'summary.json')
        require(summary['integrity_verified'] is True and summary['topology'] == self.top
                and summary['split'] == self.split
                and summary['data_sha256'] == hash_files(self.out / 'data', self.data_names())
                and summary['metadata_sha256'] == hash_files(self.out, META), 'Final output hash mismatch')
        originals = [r for batch in sorted(plan['batches']) for r in plan['batches'][batch]]
        tables, responses = verify_payload(self.out / 'data', self.schema, originals, self.devices())
        audit = dict(summary, attempts=read_json(self.out / 'attempts.json'))
        require(sha(self.out / 'attempts.json') == summary['attempts_sha256'], 'Final attempts audit changed')
        self.verify_audit(audit, tables['sampling_manifest'], plan, {})
        return summary

    def finalize(self, plan):
        quiet(self.out)
        if (self.out / 'summary.json').exists():
            return self.verify_final(plan)
        staging = self.out / '_final_pending'
        if not (staging / 'summary.json').is_file():
            if staging.exists():
                # An uncommitted merge is disposable. All inputs remain in verified checkpoints.
                require(not staging.is_symlink(), 'Unsafe finalize staging directory')
                shutil.rmtree(str(staging))
            staging.mkdir()
            tables = {table: [] for table in TABLES}
            attempts, responses, used = [], [], {}
            for batch in sorted(plan['batches']):
                summary, batch_tables, batch_response = self.read_batch(batch, plan, used)
                used = summary['reserve_used']
                attempts.extend(summary['attempts'])
                responses.extend(batch_response)
                for name, rows in batch_tables.items():
                    tables[name].extend(rows)
            payload(staging / 'data', self.schema, tables, responses)
            save(staging / 'attempts.json', attempts)
            slots = [r for batch in sorted(plan['batches']) for r in plan['batches'][batch]]
            verify_payload(staging / 'data', self.schema, slots, self.devices())
            counts = self.counts(tables['sampling_manifest'], attempts)
            budget_extra = counts['actual_attempt_count'] - counts['planned_count']
            summary = dict(counts, topology=self.top, stage='stage4c', split=self.split, frequency_points=1201,
                           integrity_verified=True, reserve_used=used, additional_attempt_count=budget_extra,
                           attempt_budget_exceeded=budget_extra > 50,
                           data_sha256=hash_files(staging / 'data', self.data_names()),
                           metadata_sha256=hash_files(self.out, META),
                           attempts_sha256=sha(staging / 'attempts.json'))
            save(staging / 'summary.json', summary)
        summary = read_json(staging / 'summary.json')
        if not (self.out / 'data').exists():
            atomic_directory(staging / 'data', self.out / 'data')
        require(hash_files(self.out / 'data', self.data_names()) == summary['data_sha256'],
                'Existing data directory differs from pending merge')
        audit = self.out / 'attempts.json'
        if not audit.exists():
            atomic(audit, (staging / 'attempts.json').read_bytes())
        require(sha(audit) == summary['attempts_sha256'], 'Existing audit differs from pending merge')
        atomic(self.out / 'summary.json', (staging / 'summary.json').read_bytes())
        return self.verify_final(plan)

    def run_ocean(self, batch, lock, limit):
        quiet(self.out)
        helper = self.config_path.with_name(self.spec['entry'] + '.py')
        ocn = helper.with_suffix('.ocn')
        require(helper.is_file() and ocn.is_file(), 'Missing Stage 4C worker: %s or %s' % (helper, ocn))
        work = self.work(batch)
        env = self.adapter.cadence_env()
        env.update(CTLE4C_OUTPUT=str(self.out), CTLE4C_SPLIT=self.split, CTLE4C_BATCH=batch,
                   CTLE4C_OWNER=str(os.getpid()), CTLE4C_PYTHON=sys.executable,
                   CTLE4C_OWNER_ID=json.dumps(process_id(os.getpid())),
                   CTLE4C_SLOT_LIMIT=str(limit),
                   CTLE4C_HELPER=str(helper), CTLE4C_BATCH_HASH=sha(self.out / '_plans' / (batch + '.json')),
                   CTLE4C_BINDINGS_HASH=sha(self.out / '_plans' / 'bindings.json'),
                   CTLE4C_RESERVE_HASH=sha(self.reserve_file),
                   CTLE4C_TOPOLOGY_HASH=sha(self.out / 'topology.json'),
                   PYTHONDONTWRITEBYTECODE='1')
        log_path = work / 'ocean_console.log'
        with log_path.open('ab') as log:
            offset = log.tell()
            proc = subprocess.Popen(['ocean', '-nograph', '-restore', str(ocn)], cwd=str(work),
                                    env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, pass_fds=(lock.fileno(),))
            save(self.out / '_ocean.json', process_id(proc.pid))
            status = proc.wait()
        if status != 0:
            message = 'OCEAN failed in %s (exit %d). Log: %s' % (batch, status, log_path)
            if self.split == 'development':
                with log_path.open('rb') as log:
                    log.seek(max(offset, log_path.stat().st_size - 4096))
                    tail = log.read().decode('utf-8', errors='replace').strip()
                if tail:
                    message += '\n' + '\n'.join(tail.splitlines()[-8:])
            raise ValueError(message)
        quiet(self.out, wait=120)

    def run(self, plan, lock, pilot_slots=None):
        require(os.name == 'posix' and all(shutil.which(x) for x in ('ocean', 'spectre')),
                'Use the Stage 4B Linux host with Ocean and Spectre on PATH')
        self.initialize(plan, self.bindings())
        if (self.out / 'summary.json').exists():
            return self.verify_final(plan)
        used = {}
        additional = 0
        for batch, slots in sorted(plan['batches'].items()):
            if not self.checkpoint(batch).exists():
                self.batch_setup(batch, used)
                limit = pilot_slots or len(slots)
                if self.state(batch)['next_slot'] < limit:
                    self.run_ocean(batch, lock, limit)
                if pilot_slots is not None:
                    reached = self.state(batch)['next_slot']
                    require(reached >= limit, 'Pilot stopped before completing the requested slots')
                    return {'topology': self.top, 'split': self.split, 'batch': batch,
                            'accepted_slots': reached, 'pilot_paused': True}
                self.publish_batch(batch, slots)
            summary, tables, _ = self.read_batch(batch, plan, used)
            self.cleanup_batch(batch, summary, tables['sampling_manifest'])
            used = summary['reserve_used']
            additional += summary['actual_attempt_count'] - len(slots)
            print('%s %s checkpoint verified (%d/500)' % (self.top, batch, len(slots)), flush=True)
            if additional > self.spec['extra_attempt_budget']:
                print('Additional Spectre attempt budget exceeded (%d)' % additional, flush=True)
            if pilot_slots is not None:
                return {'topology': self.top, 'split': self.split, 'batch': batch,
                        'accepted_slots': len(slots), 'already_checkpointed': True}
        return self.finalize(plan)


def main(adapter, config_path, argv):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--blind', action='store_true', help='use only the private blind split')
    parser.add_argument('--pilot-slots', type=int, help='pause development after N accepted slots in batch 001')
    parser.add_argument('command', nargs='?', default='run',
                        choices=('run', 'preflight', 'status', 'finalize', 'verify', 'cleanup', '_worker'))
    parser.add_argument('worker_args', nargs='*')
    args = parser.parse_args(argv)
    require(args.pilot_slots is None or (args.command == 'run' and not args.blind
            and 1 <= args.pilot_slots < 500), 'Pilot slots must be 1–499, development run only')
    split = 'blind' if args.blind else 'development'
    if args.command == '_worker':
        split = os.environ['CTLE4C_SPLIT']
    driver = BatchDriver(adapter, config_path, split)
    driver.check_paths()
    os.umask(0o077 if split == 'blind' else 0o022)
    if args.command == '_worker':
        require(str(driver.out) == os.environ['CTLE4C_OUTPUT'], 'Worker split/output does not match driver')
        return driver.worker(args.worker_args[0], os.environ['CTLE4C_BATCH'], args.worker_args[1:])
    require(not args.worker_args, 'Unexpected command arguments')
    plan = frozen(driver.spec, split)
    if args.command == 'preflight':
        _, topology = driver.reference_metadata()
        print(json.dumps({'topology': driver.top, 'split': split, 'count': plan['count'],
                          'batches': sorted(plan['batches']), 'parameters': len(topology['parameters']),
                          'manifest_sha256': plan['manifest_sha256']}, indent=2))
        return
    # The immutable plan on disk has no extra lookup copy.
    if args.command == 'status' and not driver.out.exists():
        print('Not started')
        return
    import fcntl
    lockdir = Path(tempfile.gettempdir()) / ('ctle_stage4c_locks_%d' % os.getuid())
    lockdir.mkdir(mode=0o700, exist_ok=True)
    require(not lockdir.is_symlink() and lockdir.stat().st_uid == os.getuid()
            and not lockdir.stat().st_mode & 0o077, 'Unsafe Linux lock directory')
    lockpath = lockdir / (hashlib.sha256(str(driver.out.resolve()).encode('utf-8')).hexdigest() + '.lock')
    with lockpath.open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command != 'run' or driver.out.exists():
            driver.check_metadata(plan, repair_unstarted_launcher=args.command == 'run')
        plan['originals'] = {r['uid']: r for slots in plan['batches'].values() for r in slots}
        if args.command == 'run':
            result = driver.run(plan, lock, args.pilot_slots)
        elif args.command == 'verify':
            result = driver.verify_final(plan)
        elif args.command == 'finalize':
            result = driver.finalize(plan)
        elif args.command == 'cleanup':
            used = {}
            for batch in sorted(plan['batches']):
                if not driver.checkpoint(batch).exists():
                    break
                summary, tables, _ = driver.read_batch(batch, plan, used)
                driver.cleanup_batch(batch, summary, tables['sampling_manifest'])
                used = summary['reserve_used']
            result = {'cleanup': 'committed batches only'}
        else:
            result = {'checkpointed': [b for b in sorted(plan['batches']) if driver.checkpoint(b).exists()],
                      'finalized': (driver.out / 'summary.json').is_file()}
        print(json.dumps(result, indent=2, ensure_ascii=False))
