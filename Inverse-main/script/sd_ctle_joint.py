"""Stage 3 SD-CTLE joint Latin hypercube sampling; Python 3.6 compatible.
Place beside the latest working sd_ctle_five.py and sd_ctle_v03.json.
The existing module supplies netlist preparation, rendering, extraction and validation.
"""
import csv
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import sd_ctle_five as core

ROOT = Path(__file__).resolve().parent
SECTION = core.SECTION
FIELDS = ('w_finger_m', 'l_m', 'rl_ohm', 'rs_ohm', 'cs_f', 'ibias_a')
BASE = dict(zip(FIELDS, (1.61e-6, 30e-9, 336.4102564, 298.1012658,
                         74.30379747e-15, 1e-3)))
# Stage 3 configuration. Change only these settings for a new batch.
SAMPLE_COUNT = 500
RANDOM_SEED = 42
SAMPLING_SCALES = {
    'w_finger_m': 'linear',
    'l_m': 'linear',
    'rl_ohm': 'log',
    'rs_ohm': 'log',
    'cs_f': 'log',
    'ibias_a': 'log',
}
MODE = 'joint_lhs_v1'
SAME_STRATUM_RETRIES = 64
MAX_SUPPLEMENTAL_DRAWS = 100000


def parameter_specs(topology):
    specs = {s['field']: s for s in topology['parameters']}
    if set(specs) != set(FIELDS) or len(topology['parameters']) != len(FIELDS):
        raise ValueError('Expected the six established SD-CTLE design variables')
    return specs


def check_settings(specs, count, seed, scales):
    if type(count) is not int or not 1 <= count <= 999999:
        raise ValueError('SAMPLE_COUNT must be an integer in [1, 999999]')
    if type(seed) is not int or not 0 <= seed <= 4294967295:
        raise ValueError('RANDOM_SEED must be a 32-bit unsigned integer')
    if set(scales) != set(FIELDS):
        raise ValueError('Specify a sampling scale for every design variable')
    for k in FIELDS:
        s = specs[k]
        lo, hi = float(s['min']), float(s['max'])
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError('Invalid parameter range: ' + k)
        if scales[k] not in ('linear', 'log') or (scales[k] == 'log' and lo <= 0):
            raise ValueError('Invalid sampling scale: ' + k)
        if 'step' in s:
            step = float(s['step'])
            if not math.isfinite(step) or step <= 0:
                raise ValueError('Invalid geometry step: ' + k)
            ticks = (hi - lo) / step
            if not math.isclose(ticks, round(ticks), rel_tol=0., abs_tol=1e-7):
                raise ValueError('Bounds not on the configured grid: ' + k)
    if all('step' in specs[k] for k in FIELDS):
        capacity = 1
        for k in FIELDS:
            s = specs[k]
            capacity *= 1 + int(round((s['max'] - s['min']) / s['step']))
        if count > capacity:
            raise ValueError('Requested sample count exceeds the legal discrete space')


def lhs(rng, count, dimension):
    """One independently permuted stratum per column; random jitter in each."""
    u = np.empty((count, dimension), dtype=np.float64)
    for j in range(dimension):
        u[:, j] = (rng.permutation(count) + rng.random_sample(count)) / count
    return u


def map_coordinate(u, spec, scale):
    lo, hi = float(spec['min']), float(spec['max'])
    if not 0. <= u < 1.:
        raise ValueError('LHS coordinate outside [0, 1)')
    if scale == 'linear':
        value = lo + (hi - lo) * u
    else:
        value = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
    if 'step' in spec:
        step = float(spec['step'])
        last = int(round((hi - lo) / step))
        # Map first, then snap to the nearest legal tick anchored at min.
        tick = max(0, min(last, int(math.floor((value - lo) / step + 0.5))))
        value = lo if tick == 0 else hi if tick == last else lo + tick * step
    return float(max(lo, min(hi, value)))


def map_row(u, specs, scales):
    return {k: map_coordinate(float(v), specs[k], scales[k]) for k, v in zip(FIELDS, u)}


def build_plan(topology=None, count=None, seed=None, scales=None):
    topology = core.SPEC['topology'] if topology is None else topology
    count = SAMPLE_COUNT if count is None else count
    seed = RANDOM_SEED if seed is None else seed
    scales = dict(SAMPLING_SCALES if scales is None else scales)
    specs = parameter_specs(topology)
    check_settings(specs, count, seed, scales)
    rng = np.random.RandomState(seed)
    initial = lhs(rng, count, len(FIELDS))
    rows, seen, repairs = [], set(), []
    supplemental_draws = 0
    def key(p):
        return tuple(p[k] for k in FIELDS)
    # Reserve all original distinct combinations before repairing collisions.
    # This avoids replacing any originally unique LHS sample unnecessarily.
    pending = []
    for i, u in enumerate(initial):
        p = map_row(u, specs, scales)
        sample_id = 'SD_%06d' % (i + 1)
        row = {'parameters': dict(p, sample_id=sample_id), 'groups': ['joint_lhs'],
               'normalized': u.tolist(), 'origin': 'initial_lhs'}
        rows.append(row)
        if key(p) in seen:
            pending.append(i)
        else:
            seen.add(key(p))
    for i in pending:
        original = initial[i]
        strata = np.floor(original * count).astype(np.int64)
        replacement = None
        for attempt in range(1, SAME_STRATUM_RETRIES + 1):
            u = (strata + rng.random_sample(len(FIELDS))) / count
            p = map_row(u, specs, scales)
            if key(p) not in seen:
                replacement = (u, p, 'same_stratum_repair', attempt)
                break
        if replacement is None:
            # A one-row supplemental LHS (uniform in every coordinate).
            # May relax the original marginal stratification; explicitly logged.
            while supplemental_draws < MAX_SUPPLEMENTAL_DRAWS:
                supplemental_draws += 1
                u = lhs(rng, 1, len(FIELDS))[0]
                p = map_row(u, specs, scales)
                if key(p) not in seen:
                    replacement = (u, p, 'supplemental_lhs_repair', supplemental_draws)
                    break
        if replacement is None:
            raise ValueError('Cannot obtain enough distinct legal designs; no simulation started')
        u, p, origin, attempts = replacement
        seen.add(key(p))
        old = rows[i]
        sample_id = old['parameters']['sample_id']
        repairs.append({'sample_id': sample_id, 'original_normalized': old['normalized'],
                        'original_parameters': old['parameters'], 'method': origin,
                        'attempt_counter': attempts, 'replacement_normalized': u.tolist(),
                        'replacement_parameters': dict(p, sample_id=sample_id)})
        rows[i] = {'parameters': dict(p, sample_id=sample_id), 'groups': ['joint_lhs'],
                   'normalized': u.tolist(), 'origin': origin}
    normalized = np.asarray([r['normalized'] for r in rows])
    strata = np.floor(normalized * count).astype(np.int64)
    strict = all(len(set(strata[:, j].tolist())) == count for j in range(len(FIELDS)))
    return {'mode': MODE, 'count': count, 'seed': seed, 'rng': 'numpy.RandomState(MT19937)',
            'numpy_version': np.__version__, 'parameter_order': list(FIELDS),
            'baseline': dict(BASE), 'baseline_policy': 'Reference only; not forced into joint sampling.',
            'sampling_scales': scales,
            'parameter_specs': {k: {name: specs[k][name] for name in ('min', 'max', 'step') if name in specs[k]} for k in FIELDS},
            'duplicate_policy': 'Reserve first unique original designs; redraw duplicates in original strata, then supplemental one-row LHS if necessary.',
            'initial_duplicate_count': len(pending), 'repairs': repairs,
            'supplemental_draws': supplemental_draws, 'strict_lhs_after_repairs': strict,
            'samples': rows,
            'region_policy': 'Record raw region; no region-based simulation or AC retention gate. Unverified mapping remains unknown.'}


def validate_plan(plan, topology):
    if plan.get('mode') != MODE:
        raise ValueError('Not a Stage 3 joint LHS batch')
    expected = build_plan(topology, plan['count'], plan['seed'], plan['sampling_scales'])
    if plan != expected:
        raise ValueError('Saved LHS plan does not match its declared seed, count, ranges and sampling rules')
    specs = parameter_specs(topology)
    seen = set()
    for row in plan['samples']:
        p = row['parameters']
        key = tuple(p[k] for k in FIELDS)
        if key in seen:
            raise ValueError('Duplicate actual parameter combination')
        seen.add(key)
        for k in FIELDS:
            s, x = specs[k], p[k]
            if not math.isfinite(x) or not s['min'] <= x <= s['max']:
                raise ValueError('Parameter outside configured bounds: ' + k)
            if 'step' in s:
                grid = (x - s['min']) / s['step']
                if abs(grid - round(grid)) > 1e-7:
                    raise ValueError('Parameter outside configured grid: ' + k)
    if len(seen) != plan['count']:
        raise ValueError('Incorrect final number of unique designs')

def prepare():
    for tool in ('spectre', 'ocean'):
        if not shutil.which(tool):
            raise ValueError('Cadence executable unavailable: ' + tool)
    default = core.ADE_DIR / 'input.scs'
    source = Path(os.getenv('CTLE_NETLIST', default if default.exists() else core.ADE_DIR / 'netlist')).resolve()
    if not source.is_file():
        raise ValueError('ADE netlist missing: ' + str(source))
    spec = core.load_json(ROOT / 'sd_ctle_v03.json')
    topology, config = spec['topology'], spec['config']
    plan = build_plan(topology)
    validate_plan(plan, topology)
    config['seed'] = plan['seed']
    config['pilot_n'] = plan['count']
    lines, parameter_names, includes = core.prepare_netlist(source, topology)
    rendered = [core.render(lines, parameter_names, r['parameters'], topology) for r in plan['samples']]
    output = ROOT.parent / 'dataset' / 'setup' / 'SD-CTLE'
    output.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix='joint%d_v03_' % plan['count'], dir=str(output)))
    work = batch / 'CTLE_Work'
    work.mkdir()
    shutil.copyfile(str(source), str(work / 'template.scs'))
    topology['template_sha256'] = core.digest(work / 'template.scs')
    topology['native_voltage_sources'] = 'Primitive OP; unavailable vgd/vgb/vbd derived from same primitive vgs/vds/vbs.'
    topology['current_sign_conventions'] = 'Supply current negates mapped source positive-terminal current; bias sinks use their positive-terminal currents. Verify against ADE.'
    topology['geometry_status'] = 'unverified'
    version = subprocess.run(['spectre', '-W'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             universal_newlines=True, env=core.cadence_env())
    config['provenance'] = {'spectre_version': version.stdout.strip() if version.returncode == 0 else None,
                            'extraction_backend': 'OCEAN', 'resolved_model_files': includes,
                            'effective_options': None}
    core.save_json(work / 'config.json', config)
    topology['config_sha256'] = core.digest(work / 'config.json')
    core.save_json(work / 'topology.json', topology)
    core.save_json(work / 'sweep_plan.json', plan)
    (work / 'mapping.il').write_text(core.ocean_mapping_text(topology) +
                                    'ctleSweepMode="%s"\nctleSweepCount=%d\n' % (MODE, plan['count']), encoding='utf-8')
    for row, netlist in zip(plan['samples'], rendered):
        point = row['parameters']
        directory = work / SECTION / point['sample_id']
        directory.mkdir(parents=True)
        core.save_json(directory / 'parameters.json', point)
        (directory / 'input.scs').write_text(netlist, encoding='utf-8')
    return batch


def get_plan(batch):
    work = batch / 'CTLE_Work'
    plan = core.load_json(work / 'sweep_plan.json')
    validate_plan(plan, core.load_json(work / 'topology.json'))
    return plan


def simulate(batch, index):
    plan = get_plan(batch)
    if not 1 <= index <= plan['count']:
        raise ValueError('Invalid sample index')
    point = plan['samples'][index - 1]['parameters']
    directory = batch / 'CTLE_Work' / SECTION / point['sample_id']
    if core.load_json(directory / 'parameters.json') != point:
        raise ValueError('Sample parameter mismatch')
    began = time.monotonic()
    # Same Spectre invocation as the verified five-point driver.
    with (directory / 'console.log').open('x', encoding='utf-8') as log:
        try:
            process = subprocess.Popen(['spectre', 'input.scs', '-format', 'psfbin', '-raw', 'psf', '+log', 'spectre.log'],
                                       cwd=str(directory), stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, env=core.cadence_env())
            try:
                code = process.wait(timeout=core.CFG['timeout_s'])
                status = 'completed' if code == 0 else 'sim_error'
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                code, status = process.wait(), 'timeout'
        except OSError as error:
            log.write(str(error) + '\n')
            code, status = -1, 'sim_error'
    core.save_json(directory / 'execution.json', {'status': status, 'seconds': time.monotonic() - began, 'returncode': code})
    return 0 if (directory / 'psf').is_dir() else 1


def finish(batch):
    work = batch / 'CTLE_Work'
    plan = get_plan(batch)
    topology = core.load_json(work / 'topology.json')
    staging = Path(tempfile.mkdtemp(prefix='publish_', dir=str(work)))
    destination = staging / SECTION
    destination.mkdir()
    shutil.copyfile(str(work / 'config.json'), str(staging / 'config.json'))
    shutil.copyfile(str(work / 'template.scs'), str(destination / 'template.scs'))
    if core.digest(staging / 'config.json') != topology['config_sha256'] or core.digest(destination / 'template.scs') != topology['template_sha256']:
        raise ValueError('Config/template hash changed during collection')
    tables = {key: [] for key in core.SPEC['headers']}
    ac_ids, responses = [], []
    for row in plan['samples']:
        expected_point = row['parameters']
        sample_id = expected_point['sample_id']
        directory = work / SECTION / sample_id
        if not (directory / 'execution.json').is_file():
            raise ValueError('Sample has no execution record: ' + sample_id)
        point, mos, circuit, validation, response = core.collect(directory, topology)
        if point != expected_point or circuit['sample_id'] != sample_id or validation['sample_id'] != sample_id:
            raise ValueError('Sample ID or parameter mismatch')
        if [(r['sample_id'], r['device_name']) for r in mos] != [(sample_id, d['name']) for d in topology['devices']]:
            raise ValueError('MOS identity mismatch: ' + sample_id)
        for device, record in zip(topology['devices'], mos):
            if record['op_path']:
                if device['op_path'] not in (None, record['op_path']):
                    raise ValueError('Inconsistent OP hierarchy')
                device['op_path'] = record['op_path']
        for key, records in (('parameters', [point]), ('mos_op', mos), ('circuit_op', [circuit]), ('validation', [validation])):
            tables[key].extend(records)
        # Deliberately independent of OP region or final_valid.
        if response is not None:
            ac_ids.append(sample_id)
            responses.append(response)
        print(sample_id, ','.join(row['groups']), validation['run_status'],
              'AC=' + validation['ac_data_pass'], 'OP=' + validation['op_data_pass'], flush=True)
    core.save_json(destination / 'topology.json', topology)
    for key, rows in tables.items():
        with (destination / (key + '.csv')).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=core.SPEC['headers'][key].split(','))
            writer.writeheader()
            for row in rows:
                if any(isinstance(v, float) and not math.isfinite(v) for v in row.values()):
                    raise ValueError('Nonfinite value in ' + key)
                writer.writerow(row)
    np.save(str(staging / 'frequency.npy'), core.GRID, allow_pickle=False)
    array = np.asarray(responses, dtype=np.complex128).reshape(len(responses), len(core.GRID))
    np.savez_compressed(str(destination / 'ac_response.npz'), sample_ids=np.asarray(ac_ids, dtype='U9'),
                        H_real=array.real, H_imag=array.imag)
    with np.load(str(destination / 'ac_response.npz'), allow_pickle=False) as archive:
        expected_ids = [r['sample_id'] for r in tables['validation'] if r['ac_data_pass'] == 'pass']
        if archive['sample_ids'].tolist() != expected_ids or not np.array_equal(archive['H_real'] + 1j * archive['H_imag'], array):
            raise ValueError('AC membership or values mismatch')
    published = batch / 'CTLE_Dataset'
    if published.exists():
        backup = Path(tempfile.mkdtemp(prefix='CTLE_Dataset_previous_', dir=str(batch)))
        backup.rmdir()
        published.rename(backup)
        try:
            staging.rename(published)
        except OSError:
            backup.rename(published)
            raise
    else:
        staging.rename(published)
    total = plan['count']
    op_count = sum(r['op_data_pass'] == 'pass' for r in tables['validation'])
    print('Valid AC: %d/%d. Complete OP: %d/%d. Output: %s' % (len(ac_ids), total, op_count, total, batch), flush=True)
    return 0 if len(ac_ids) == total and op_count == total and all(r['run_status'] == 'completed' for r in tables['validation']) else 1


def main():
    args = sys.argv[1:]
    if args == ['plan']:
        plan = build_plan()
        validate_plan(plan, core.SPEC['topology'])
        print(json.dumps(plan, indent=2, allow_nan=False))
    elif args == ['prepare']:
        print(prepare(), flush=True)
    elif len(args) == 2 and args[0] == 'simulate':
        return simulate(Path(os.environ['CTLE_BATCH']), int(args[1]))
    elif args == ['finish']:
        return finish(Path(os.environ['CTLE_BATCH']))
    else:
        raise ValueError('Usage: sd_ctle_joint.py plan|prepare|simulate N|finish')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as error:
        sys.exit('SD-CTLE joint LHS: ' + str(error))
