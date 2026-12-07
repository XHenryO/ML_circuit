"""Deterministic SD-CTLE single-parameter sweep; Python 3.6 compatible.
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
# Sweep configuration: change this integer to change the number of points
# per variable. Baseline is additional only when not already on the grid.
POINTS_PER_PARAMETER = 7
MODE = 'single_parameter_v2'


def same(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=0.)


def parameter_specs(topology):
    specs = {s['field']: s for s in topology['parameters']}
    if set(specs) != set(FIELDS) or len(topology['parameters']) != len(FIELDS):
        raise ValueError('Expected the six established SD-CTLE design variables')
    return specs


def sweep_levels(spec, count):
    """Use existing bounds, distribution and geometry grid; never shrink them."""
    lo, hi = float(spec['min']), float(spec['max'])
    mode = spec['distribution']
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError('Invalid configured bounds: ' + spec['field'])
    if mode == 'uniform_grid':
        step = float(spec['step'])
        if not math.isfinite(step) or step <= 0:
            raise ValueError('Invalid geometry step: ' + spec['field'])
        ticks = (hi - lo) / step
        last = int(round(ticks))
        if not math.isclose(ticks, last, rel_tol=0., abs_tol=1e-7):
            raise ValueError('Bounds not on the configured grid: ' + spec['field'])
        if count > last + 1:
            raise ValueError('Too many distinct points for the geometry grid: ' + spec['field'])
        # Uniformly spaced integer grid indices, rounded to the nearest tick.
        indices = [int(round(i * last / (count - 1))) for i in range(count)]
        values = [lo + k * step for k in indices]
    elif mode == 'log_uniform':
        if lo <= 0:
            raise ValueError('Logarithmic sweep needs positive bounds: ' + spec['field'])
        values = np.geomspace(lo, hi, count).tolist()
    elif mode == 'uniform':
        values = np.linspace(lo, hi, count).tolist()
    else:
        raise ValueError('Unsupported sampling mode: ' + str(mode))
    values[0], values[-1] = lo, hi  # exact configured endpoints
    if any(a >= b or same(a, b) for a, b in zip(values, values[1:])):
        raise ValueError('Sweep has indistinguishable points: ' + spec['field'])
    return values


def build_plan(topology=None, points_per_parameter=None):
    topology = core.SPEC['topology'] if topology is None else topology
    count = POINTS_PER_PARAMETER if points_per_parameter is None else points_per_parameter
    if type(count) is not int or not 2 <= count <= 166666:
        raise ValueError('POINTS_PER_PARAMETER must be an integer >= 2, within the sample ID limit')
    specs = parameter_specs(topology)
    levels = {k: sweep_levels(specs[k], count) for k in FIELDS}
    rows = []

    def add(values, group):
        for row in rows:
            if all(same(row['parameters'][k], values[k]) for k in FIELDS):
                if group not in row['groups']:
                    row['groups'].append(group)
                return row['parameters']['sample_id']
        point = dict(values, sample_id='SD_%06d' % (len(rows) + 1))
        rows.append({'parameters': point, 'groups': [group]})
        return point['sample_id']

    # Keep exactly one baseline for all six independent sweeps.
    baseline_id = add(BASE, 'baseline')
    sweep_ids = {}
    for field in FIELDS:
        sweep_ids[field] = []
        for value in levels[field]:
            point = dict(BASE)
            point[field] = BASE[field] if same(value, BASE[field]) else value
            sweep_ids[field].append(add(point, field))
    return {'mode': MODE, 'points_per_parameter': count, 'count': len(rows),
            'baseline': dict(BASE), 'baseline_sample_id': baseline_id,
            'levels': levels, 'sweep_sample_ids': sweep_ids,
            'sampling_modes': {k: specs[k]['distribution'] for k in FIELDS},
            'samples': rows,
            'region_policy': 'Record raw region; no region-based simulation or AC retention gate. '
                             'Unverified region mapping remains unknown in validation.'}


def validate_plan(plan, topology):
    if plan.get('mode') != MODE:
        raise ValueError('Not a v2 single-parameter sweep batch')
    # Reconstruct from the saved point count and existing topology bounds,
    # not the current POINTS_PER_PARAMETER setting (which may have changed).
    expected = build_plan(topology, plan['points_per_parameter'])
    if plan != expected:
        raise ValueError('Saved sweep plan does not match its declared baseline, bounds and sampling rule')
    specs = parameter_specs(topology)
    for row in plan['samples']:
        p = row['parameters']
        for k in FIELDS:
            s, x = specs[k], p[k]
            if not math.isfinite(x) or (x < s['min'] and not same(x, s['min'])) or (x > s['max'] and not same(x, s['max'])):
                raise ValueError('Parameter outside configured bounds: ' + k)
            if 'step' in s:
                grid = (x - s['min']) / s['step']
                if abs(grid - round(grid)) > 1e-7:
                    raise ValueError('Parameter outside configured grid: ' + k)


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
    lines, parameter_names, includes = core.prepare_netlist(source, topology)
    rendered = [core.render(lines, parameter_names, r['parameters'], topology) for r in plan['samples']]
    output = ROOT.parent / 'dataset' / 'setup' / 'SD-CTLE'
    output.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix='single%d_v03_' % plan['count'], dir=str(output)))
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
        raise ValueError('Usage: sd_ctle_single.py plan|prepare|simulate N|finish')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as error:
        sys.exit('SD-CTLE single sweep: ' + str(error))
