#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SD-CTLE Stage 4 TEST ONLY (10 global LHS points), Python 3.6+.
Run from Inverse-main via sd_ctle_stage4_test.ocn. Existing core and LHS modules
must be the verified versions from the successful Stage 3B/RL-Cs experiments.
No Stage 4A/4B/4C data is written. Raw results survive until publication checks.
"""
import csv
import errno
import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import sd_ctle_five as core
import sd_ctle_joint as joint

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
OUT = PROJECT / 'dataset' / 'setup' / 'stage4' / 'test' / 'SD-CTLE'
HISTORY = PROJECT / 'dataset' / 'setup' / 'SD-CTLE' / 'joint500_v03_g6th_4zh' / 'CTLE_Dataset'
SPEC_FILE = ROOT / 'sd_ctle_stage4_test_v03.json'
MODE = 'sd_stage4_test_v1'
# Exact previously delivered orchestration files; scientific dependencies must still match.
LEGACY_ORCHESTRATION = {
    'sd_ctle_stage4_test.py': '60cdeacf8fb14ef325c07f695a75bb6efd94d09630c5f266ae375bcc6b73613f',
    'sd_ctle_stage4_test.ocn': 'fa96e38073b1fafe6e48d345accd3d4c19c5a3a31c5d4e94911c092089fee4ac'}
# Previous single-command release: same scientific settings and HGFS workspace.
ONE_COMMAND_ORCHESTRATION = {
    'sd_ctle_stage4_test.py': '09add386fe549cf4312d7e7663736b422869abcbde4af13e17b779cac19710d4',
    'sd_ctle_stage4_test.ocn': '40d8103e27887cca9cd2e15c8b48f024fdf814dfa5f8f6a5a59a67f2fd2dc2c4'}
STAGE = 'stage4_test'
GROUP = 'global_lhs'
COUNT = 10
SEED = 42
FIELDS = joint.FIELDS
SCALES = dict(joint.SAMPLING_SCALES)
BOUNDS = {'w_finger_m': (3e-7, 2.7e-6), 'l_m': (30e-9, 216e-9),
          'rl_ohm': (100., 600.), 'rs_ohm': (50., 2000.),
          'cs_f': (10e-15, 600e-15), 'ibias_a': (100e-6, 1500e-6)}
OP_CHECKS = ('parameter_valid', 'dc_success', 'op_data_pass', 'saturation_pass',
             'voltage_pass', 'bias_pass', 'node_pass', 'symmetry_pass',
             'power_pass', 'body_junction_pass')
METRIC_FIELDS = ('sample_id', 'ac_data_pass', 'lf_gain_db', 'peak_gain_db',
                 'peaking_db', 'peak_frequency_hz', 'peak_location',
                 'peak_relative_3db_upper_hz', 'upper_bw_boundary_status',
                 'gain_10ghz_db', 'gain_25ghz_db', 'gain_40ghz_db', 'gain_50ghz_db')
MANIFEST_FIELDS = ('sample_id', 'topology', 'stage', 'sampling_group', 'random_seed',
                   'sampling_origin') + tuple(FIELDS) + ('run_status', 'ac_data_pass',
                   'numeric_op_pass', 'diagnostics_path')
DATA_FILES = ('frequency.npy', 'ac_response.npz', 'parameters.csv', 'circuit_op.csv',
              'mos_op.csv', 'validation.csv', 'response_metrics.csv', 'sampling_manifest.csv')


def atomic_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(path))


def fsync_files(directory):
    for p in directory.iterdir():
        if p.is_file():
            with p.open('rb') as stream:
                os.fsync(stream.fileno())


def sid(index):
    return 'SD_TEST_%06d' % index


def numeric_op_ok(v):
    # Same provisional numerical policy as sd_ctle_rl_cs.py. Unknown region
    # is NOT a certification of device region, reliability, or final_valid.
    return (v.get('run_status') == 'completed' and
            all(v.get(k) == 'pass' for k in OP_CHECKS) and
            v.get('region_pass') in ('pass', 'unknown') and
            'MODEL_RANGE' not in (v.get('failure_reason') or ''))


def spec():
    s = core.load_json(SPEC_FILE)
    if s['headers'] != core.SPEC['headers']:
        raise ValueError('Core CSV header mismatch: use the verified Stage 3 core')
    cfg = s['config']
    for k, value in core.CFG.items():
        if k not in ('seed', 'pilot_n', 'provenance') and cfg.get(k) != value:
            raise ValueError('Stage 4 test changes fixed core config: ' + k)
    if cfg['seed'] != SEED or cfg['pilot_n'] != COUNT:
        raise ValueError('This test is hard-limited to 10 points with seed 42')
    specs = joint.parameter_specs(s['topology'])
    for k, (lo, hi) in BOUNDS.items():
        if not (math.isclose(specs[k]['min'], lo, rel_tol=1e-12) and
                math.isclose(specs[k]['max'], hi, rel_tol=1e-12)):
            raise ValueError('Unexpected Stage 4 test range: ' + k)
    for k, step in [('w_finger_m', 1e-8), ('l_m', 1e-9)]:
        if specs[k].get('step') != step:
            raise ValueError('Geometry grid changed: ' + k)
    if len(core.GRID) != 1201 or not np.array_equal(core.GRID, np.logspace(5, 11, 1201)):
        raise ValueError('Core frequency grid changed')
    return s


def make_plan(topology):
    plan = joint.build_plan(topology, COUNT, SEED, SCALES)
    joint.validate_plan(plan, topology)
    if not plan['strict_lhs_after_repairs'] or plan['supplemental_draws']:
        raise ValueError('Cannot preserve strict 10-row LHS; no simulation started')
    for i, row in enumerate(plan['samples'], 1):
        row['parameters']['sample_id'] = sid(i)
        row['groups'] = [GROUP]
    for repair in plan['repairs']:
        new_id = sid(int(repair['sample_id'].rsplit('_', 1)[1]))
        repair['sample_id'] = new_id
        for k in ('original_parameters', 'replacement_parameters'):
            repair[k]['sample_id'] = new_id
    plan.update(mode=MODE, stage=STAGE, topology='SD-CTLE',
                sampling_group=GROUP, include_in_formal_stage4=False)
    return plan


def code_hashes():
    paths = [Path(__file__).resolve(), Path(core.__file__).resolve(),
             Path(joint.__file__).resolve(), SPEC_FILE,
             ROOT / 'sd_ctle_stage4_test.ocn', ROOT / 'sd_ctle_v03.json']
    return {p.name: core.digest(p) for p in paths}


def workdir(batch):
    return batch / '_work_tmp'


def verify_plan(batch):
    topology = core.load_json(batch / 'topology.json')
    plan = core.load_json(batch / 'sampling_plan.json')
    if core.digest(batch / 'config.json') != topology['config_sha256']:
        raise ValueError('Config hash mismatch')
    if core.digest(batch / 'template.scs') != topology['template_sha256']:
        raise ValueError('Template hash mismatch')
    if core.digest(batch / 'mapping.il') != plan['mapping_sha256']:
        raise ValueError('Mapping hash mismatch')
    current = code_hashes()
    legacy = dict(current, **LEGACY_ORCHESTRATION)
    previous = dict(current, **ONE_COMMAND_ORCHESTRATION)
    if 'local_workspace_token' in plan:
        raise ValueError('Local-workspace variant batch detected; use its original scripts to preserve its raw results')
    if plan['code_sha256'] not in (current, legacy, previous):
        raise ValueError('Unrecognized script/config change after prepare; existing batch preserved')
    expected = make_plan(topology)
    if any(plan.get(k) != v for k, v in expected.items()):
        raise ValueError('Plan differs from deterministic 10-point LHS')
    if core.load_json(batch / 'config.json')['pilot_n'] != COUNT:
        raise ValueError('Not a 10-sample test batch')
    return plan, topology


def prepare():
    if OUT.exists():
        verify_plan(OUT)
        if (OUT / 'summary.json').exists():
            verify_published(OUT)
        elif not workdir(OUT).is_dir():
            raise ValueError('Incomplete batch has no recoverable _work_tmp')
        else:
            cfg = core.load_json(OUT / 'config.json')
            for item in cfg['provenance']['resolved_model_files']:
                if core.digest(Path(item['path'])) != item['sha256']:
                    raise ValueError('Model include changed since prepare: ' + item['path'])
        return OUT
    for tool in ('spectre', 'ocean'):
        if not shutil.which(tool):
            raise ValueError('Cadence executable unavailable: ' + tool)
    if not hasattr(core, 'ocean_mapping_text'):
        raise ValueError('Old sd_ctle_five.py detected; use the version that ran RL-Cs successfully')
    s = spec()
    topology, cfg = s['topology'], s['config']
    historical = Path(os.getenv('CTLE_STAGE4_REFERENCE', str(HISTORY))).resolve()
    old_topo = core.load_json(historical / core.SECTION / 'topology.json')
    old_cfg = core.load_json(historical / 'config.json')
    source = Path(os.getenv('CTLE_NETLIST', str(historical / core.SECTION / 'template.scs'))).resolve()
    if core.digest(source) != old_topo['template_sha256']:
        raise ValueError('Netlist differs from verified historical SD-CTLE template')
    if core.digest(historical / 'config.json') != old_topo['config_sha256']:
        raise ValueError('Historical config hash mismatch')
    for k, value in cfg.items():
        if k not in ('seed', 'pilot_n', 'provenance') and old_cfg.get(k) != value:
            raise ValueError('Historical simulation setting differs: ' + k)
    lines, names, includes = core.prepare_netlist(source, topology)
    if includes != old_cfg['provenance']['resolved_model_files']:
        raise ValueError('Model include path/section/hash differs from verified history')
    for k in ('ports', 'nodes', 'sources', 'response_definition', 'region_mapping', 'variant_id'):
        if topology[k] != old_topo[k]:
            raise ValueError('Historical mapping/variant changed: ' + k)
    if len(topology['devices']) != len(old_topo['devices']):
        raise ValueError('MOS count changed')
    for old, new in zip(old_topo['devices'], topology['devices']):
        if any(old.get(k) != new.get(k) for k in ('name', 'role', 'expected_region', 'd', 'g', 's', 'b')):
            raise ValueError('MOS mapping changed')
    for k in ('native_voltage_sources', 'current_sign_conventions', 'capacitance_definitions', 'geometry_status'):
        topology[k] = old_topo[k]
    plan = make_plan(topology)
    rendered = [core.render(lines, names, row['parameters'], topology) for row in plan['samples']]
    version = subprocess.run(['spectre', '-W'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             universal_newlines=True, env=core.cadence_env())
    if version.returncode:
        raise ValueError('Spectre version check failed: ' + version.stdout)
    cfg['provenance'] = {'spectre_version': version.stdout.strip(), 'extraction_backend': 'OCEAN',
                         'resolved_model_files': includes, 'effective_options': None}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.SD-CTLE_prepare_', dir=str(OUT.parent)))
    try:
        work = workdir(staging)
        work.mkdir()
        shutil.copyfile(str(source), str(staging / 'template.scs'))
        topology['template_sha256'] = core.digest(staging / 'template.scs')
        atomic_json(staging / 'config.json', cfg)
        topology['config_sha256'] = core.digest(staging / 'config.json')
        atomic_json(staging / 'topology.json', topology)
        (staging / 'mapping.il').write_text(core.ocean_mapping_text(topology) +
            'ctleSweepMode="%s"\nctleSweepCount=%d\n' % (MODE, COUNT), encoding='utf-8')
        plan['mapping_sha256'] = core.digest(staging / 'mapping.il')
        plan['code_sha256'] = code_hashes()
        plan['historical_template'] = str(source)
        plan['input_sha256'] = {}
        for row, netlist in zip(plan['samples'], rendered):
            p = row['parameters']
            d = work / p['sample_id']
            d.mkdir()
            atomic_json(d / 'parameters.json', p)
            (d / 'input.scs').write_text(netlist, encoding='utf-8')
            plan['input_sha256'][p['sample_id']] = core.digest(d / 'input.scs')
        atomic_json(staging / 'sampling_plan.json', plan)
        verify_plan(staging)
        if OUT.exists():
            raise ValueError('Output appeared during prepare; refusing overwrite')
        staging.rename(OUT)
    except BaseException:
        # Only unpublished preparation files, never historical or simulated data.
        shutil.rmtree(str(staging), ignore_errors=True)
        raise
    return OUT


def checked_directory(batch, index):
    if not 1 <= index <= COUNT:
        raise ValueError('Sample index outside 1..10')
    plan = core.load_json(batch / 'sampling_plan.json')
    p = plan['samples'][index - 1]['parameters']
    d = workdir(batch) / sid(index)
    if p['sample_id'] != sid(index) or core.load_json(d / 'parameters.json') != p:
        raise ValueError('Sample identity/parameter mismatch: ' + str(d))
    if core.digest(d / 'input.scs') != plan['input_sha256'][sid(index)]:
        raise ValueError('Rendered netlist hash mismatch: ' + str(d))
    return d


def linux_process_identity(pid):
    # Linux /proc start ticks distinguish a still-running child from a reused PID.
    try:
        tail = Path('/proc/%d/stat' % pid).read_text().rsplit(')', 1)[1].split()
        return {'pid': pid, 'start_ticks': tail[19], 'state': tail[0]}
    except (OSError, IndexError):
        return None


def simulate(batch, index):
    if (batch / 'summary.json').exists():
        return 0
    d = checked_directory(batch, index)
    if (d / 'execution.json').exists():
        if not (d / 'console.log').exists():
            raise ValueError('Execution record without console log: ' + str(d))
        # If interrupted during extraction, re-use the completed Spectre PSF.
        if not (d / 'extraction_done.json').exists():
            # Keep previous partial extraction files for diagnosis, if any.
            existing = [d / n for n in ('ac.tsv', 'dc.tsv', 'extraction.log') if (d / n).exists()]
            if existing:
                prior = d / ('previous_extraction_' + uuid.uuid4().hex)
                prior.mkdir()
                for f in existing:
                    f.rename(prior / f.name)
        return 0
    active = d / 'running.json'
    if active.exists():
        previous = core.load_json(active)
        now = linux_process_identity(previous['pid'])
        if now and now['start_ticks'] == previous['start_ticks'] and now['state'] != 'Z':
            raise ValueError('Previous Spectre process still running (PID %d); do not resume until it has exited' % previous['pid'])
    # A previous process may have died before writing execution.json.
    # Never overwrite its logs/PSF: archive and repeat this SAME design only.
    if any(p.name not in ('input.scs', 'parameters.json') for p in d.iterdir()):
        interrupted = batch / 'diagnostics' / 'interrupted_attempts' / (d.name + '_' + uuid.uuid4().hex)
        interrupted.mkdir(parents=True, exist_ok=False)
        # Keep the verified input and parameters at their original location,
        # so interruption during archiving cannot lose the restart information.
        shutil.copy2(str(d/'input.scs'), str(interrupted/'input.scs'))
        shutil.copy2(str(d/'parameters.json'), str(interrupted/'parameters.json'))
        for item in list(d.iterdir()):
            if item.name not in ('input.scs', 'parameters.json'):
                item.rename(interrupted / item.name)
    began = time.monotonic()
    with (d / 'console.log').open('x', encoding='utf-8') as log:
        try:
            process = subprocess.Popen(['spectre', 'input.scs', '-format', 'psfbin', '-raw', 'psf', '+log', 'spectre.log'],
                                       cwd=str(d), stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, env=core.cadence_env())
            try:
                identity = linux_process_identity(process.pid)
                if identity is not None:
                    atomic_json(d / 'running.json', identity)
                code = process.wait(timeout=core.CFG['timeout_s'])
                status = 'completed' if code == 0 else 'sim_error'
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                code, status = process.wait(), 'timeout'
            except BaseException:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                raise
        except OSError as error:
            log.write(str(error) + '\n')
            code, status = -1, 'sim_error'
    atomic_json(d / 'execution.json', {'status': status, 'seconds': time.monotonic() - began, 'returncode': code})
    return 0  # A simulated failure is data, not a failure of orchestration.


def needs_extract(batch, index):
    if (batch / 'summary.json').exists():
        return 1
    d = checked_directory(batch, index)
    if not (d / 'execution.json').exists():
        raise ValueError('Missing execution record')
    return 0 if (d / 'psf').is_dir() and not (d / 'extraction_done.json').exists() else 1


def mark_extract(batch, index, success):
    d = checked_directory(batch, index)
    if not success:
        with (d / 'extraction.log').open('a', encoding='utf-8') as f:
            f.write('RESULT_ENUM_ERROR\tOCEAN ctleExtract raised an exception\n')
    atomic_json(d / 'extraction_done.json', {'ocean_returned': bool(success)})
    return 0


def response_metrics(sample_id, response):
    m = dict.fromkeys(METRIC_FIELDS)
    m.update(sample_id=sample_id, ac_data_pass='pass' if response is not None else 'fail')
    if response is None:
        m['peak_location'] = 'invalid_ac'
        m['upper_bw_boundary_status'] = 'invalid_ac'
        return m
    f = core.GRID
    # Do not change H. dB of exact zero is undefined for CSV purposes;
    # retain the complex response, but leave the affected derived field blank.
    mag = np.abs(response)
    if not np.any(mag > 0):
        m['peak_location'] = 'undefined_zero_response'
        m['upper_bw_boundary_status'] = 'undefined_zero_response'
        return m
    db = np.full(len(f), -np.inf, dtype=np.float64)
    positive = mag > 0
    db[positive] = 20. * np.log10(mag[positive])
    i = int(np.argmax(db))
    peak = float(db[i])
    lf = float(db[0]) if positive[0] else None
    m.update(lf_gain_db=lf, peak_gain_db=peak, peaking_db=peak-lf if lf is not None else None,
             peak_frequency_hz=float(f[i]), peak_location='lower_edge' if i == 0 else
             'upper_edge' if i == len(f)-1 else 'interior')
    if i == len(f)-1:
        m['upper_bw_boundary_status'] = 'peak_at_upper_edge'
    else:
        m['upper_bw_boundary_status'] = 'right_censored_at_100ghz'
        for j in range(i+1, len(f)):
            if db[j] <= peak - 3.:
                if not np.isfinite(db[j]):
                    m['upper_bw_boundary_status'] = 'crossing_bracket_zero_magnitude'
                else:
                    t = (peak-3.-db[j-1])/(db[j]-db[j-1])
                    m['peak_relative_3db_upper_hz'] = float(np.exp(np.log(f[j-1])+t*(np.log(f[j])-np.log(f[j-1]))))
                    m['upper_bw_boundary_status'] = 'crossing_found_at_upper_edge' if j == len(f)-1 and t == 1. else 'crossing_found'
                break
    for ghz in (10, 25, 40, 50):
        v = float(np.interp(np.log(ghz*1e9), np.log(f), db))
        m['gain_%dghz_db' % ghz] = v if math.isfinite(v) else None
    return m


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            if set(row) != set(fields):
                raise ValueError('CSV schema mismatch: ' + str(path) + ' ' + str(set(row)^set(fields)))
            if any(isinstance(v, (float, np.floating)) and not math.isfinite(v) for v in row.values()):
                raise ValueError('Nonfinite value in ' + str(path))
            w.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def verify_data(data, plan, topology, tables=None, expected_ac=None):
    if set(p.name for p in data.iterdir()) != set(DATA_FILES):
        raise ValueError('Unexpected data directory contents')
    ids = [row['parameters']['sample_id'] for row in plan['samples']]
    if ids != [sid(i) for i in range(1, COUNT+1)]:
        raise ValueError('Planned sample IDs changed')
    loaded = {}
    schemas = {k: v.split(',') for k, v in core.SPEC['headers'].items()}
    schemas.update(response_metrics=list(METRIC_FIELDS), sampling_manifest=list(MANIFEST_FIELDS))
    for name, fields in schemas.items():
        actual, rows = read_csv(data / (name+'.csv'))
        if actual != fields or any(None in r or any(v is None for v in r.values()) for r in rows):
            raise ValueError('CSV header or row width mismatch: ' + name)
        loaded[name] = rows
        if tables is not None:
            expected = [{k: '' if v is None else str(v) for k, v in row.items()} for row in tables[name]]
            if rows != expected:
                raise ValueError('CSV roundtrip mismatch: ' + name)
        if name == 'mos_op':
            if [(r['sample_id'], r['device_name']) for r in rows] != [(s, d['name']) for s in ids for d in topology['devices']]:
                raise ValueError('MOS identity/count mismatch')
        elif [r['sample_id'] for r in rows] != ids:
            raise ValueError('CSV sample IDs/order mismatch: ' + name)
    for p, q, man, v, m in zip(plan['samples'], loaded['parameters'], loaded['sampling_manifest'], loaded['validation'], loaded['response_metrics']):
        if any(float(q[k]) != p['parameters'][k] or float(man[k]) != p['parameters'][k] for k in FIELDS):
            raise ValueError('Published design parameters differ from plan')
        if (man['run_status'] != v['run_status'] or man['ac_data_pass'] != v['ac_data_pass'] or
                m['ac_data_pass'] != v['ac_data_pass'] or man['numeric_op_pass'] != str(numeric_op_ok(v)).lower()):
            raise ValueError('Published status mismatch')
        if (man['stage'], man['sampling_group'], man['topology'], man['random_seed']) != (STAGE, GROUP, 'SD-CTLE', str(SEED)):
            raise ValueError('Sampling manifest metadata mismatch')
    if not np.array_equal(np.load(str(data/'frequency.npy'), allow_pickle=False), core.GRID):
        raise ValueError('Published frequency grid mismatch')
    expected_ids = [r['sample_id'] for r in loaded['validation'] if r['ac_data_pass'] == 'pass']
    with np.load(str(data/'ac_response.npz'), allow_pickle=False) as z:
        if set(z.files) != {'sample_ids', 'H_real', 'H_imag'}:
            raise ValueError('Unexpected NPZ keys')
        if z['sample_ids'].dtype.kind != 'U' or z['sample_ids'].dtype.itemsize//4 < len(sid(1)):
            raise ValueError('NPZ sample ID string width is insufficient')
        if z['sample_ids'].tolist() != expected_ids:
            raise ValueError('NPZ/CSV membership mismatch')
        for k in ('H_real', 'H_imag'):
            a = z[k]
            if a.dtype != np.float64 or a.shape != (len(expected_ids), 1201) or not np.isfinite(a).all():
                raise ValueError('Invalid response array: ' + k)
        if expected_ac is not None and (not np.array_equal(z['H_real'], expected_ac.real) or not np.array_equal(z['H_imag'], expected_ac.imag)):
            raise ValueError('NPZ roundtrip value mismatch')
    return loaded


def verify_published(batch):
    plan, topology = verify_plan(batch)
    summary = core.load_json(batch/'summary.json')
    if summary['planned_count'] != COUNT or summary['attempted_count'] != COUNT:
        raise ValueError('Invalid published summary')
    for name, digest in summary['data_sha256'].items():
        if core.digest(batch/'data'/name) != digest:
            raise ValueError('Published file hash mismatch: ' + name)
    if set(summary['data_sha256']) != set(DATA_FILES):
        raise ValueError('Missing published file hash')
    if core.digest(batch/'topology.json') != summary['topology_sha256'] or core.digest(batch/'sampling_plan.json') != summary['sampling_plan_sha256']:
        raise ValueError('Published topology/plan hash mismatch')
    loaded = verify_data(batch/'data', plan, topology)
    v = loaded['validation']
    counts = {'completed_count':sum(r['run_status']=='completed' for r in v),
              'ac_valid_count':sum(r['ac_data_pass']=='pass' for r in v),
              'provisional_op_pass_count':sum(numeric_op_ok(r) for r in v),
              'failed_count':sum(run_failed(r) for r in v)}
    if any(summary[k] != n for k,n in counts.items()):
        raise ValueError('Published summary count mismatch')
    return summary


def run_failed(v):
    return (v['run_status'] != 'completed' or v['ac_data_pass'] != 'pass' or
            v['op_data_pass'] != 'pass' or 'MODEL_RANGE' in (v.get('failure_reason') or ''))


def remove_tree_retry(path):
    # HGFS may need time after OCEAN releases PSF handles.
    for attempt in range(6):
        try:
            shutil.rmtree(str(path))
            return
        except FileNotFoundError:
            if not path.exists():
                return
            if attempt == 5:
                raise
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.EBUSY, errno.EAGAIN, errno.EACCES) or attempt == 5:
                raise
        time.sleep(min(2 ** attempt, 8))


def cleanup(batch, summary):
    # Only invoked AFTER OCEAN exits, never from the OCEAN finish command.
    work = workdir(batch)
    diag = batch / 'diagnostics'
    if work.is_symlink() or diag.is_symlink() or (work.exists() and not work.is_dir()):
        raise ValueError('Unsafe working or diagnostic directory; refusing cleanup')
    ids = summary['diagnostic_sample_ids']
    if len(set(ids)) != len(ids) or not set(ids).issubset({sid(i) for i in range(1, COUNT+1)}):
        raise ValueError('Invalid diagnostic IDs; refusing cleanup')
    for sample_id in ids:
        src = work / sample_id
        dst = diag / sample_id
        if src.is_symlink() or dst.is_symlink():
            raise ValueError('Unexpected diagnostic symlink')
        if src.exists():
            dst.parent.mkdir(exist_ok=True)
            if dst.exists():
                raise ValueError('Diagnostic collision, leaving raw data intact: ' + str(dst))
            src.rename(dst)
        elif not dst.is_dir():
            raise ValueError('Missing expected diagnostic directory: ' + sample_id)
    if work.exists():
        remove_tree_retry(work)
    if work.exists():
        raise OSError(errno.ENOTEMPTY, 'Working directory remains', str(work))


def cleanup_verified(batch):
    # Verify published data before touching PSF, then verify again after removal.
    summary = verify_published(batch)
    if summary.get('publication_verified') is not True:
        raise ValueError('No verified publication; raw work retained')
    try:
        cleanup(batch, summary)
        verify_published(batch)
    except (OSError, ValueError, KeyError) as exc:
        summary['cleanup_status'] = 'failed'
        summary['cleanup_error'] = str(exc)
        summary['temporary_files_retained'] = workdir(batch).exists()
        atomic_json(batch/'summary.json', summary)
        print('Cleanup failed: ' + str(exc), file=sys.stderr, flush=True)
        return 1
    summary['cleanup_status'] = 'complete'
    summary['temporary_files_retained'] = False
    summary.pop('cleanup_error', None)
    atomic_json(batch/'summary.json', summary)
    print('SD-CTLE: published data verified; temporary directory removed.', flush=True)
    return 0


def finish(batch):
    if (batch/'summary.json').exists():
        summary = verify_published(batch)
        print(json.dumps(summary, indent=2), flush=True)
        print('Existing data verified. After OCEAN exits, run: python3 script/sd_ctle_stage4_test.py cleanup', flush=True)
        return 1 if summary['failed_count'] else 0
    plan, topology = verify_plan(batch)
    tables = {k: [] for k in core.SPEC['headers']}
    tables.update(response_metrics=[], sampling_manifest=[])
    ac_ids, responses, diagnostic_ids = [], [], []
    for i, row in enumerate(plan['samples'], 1):
        d = checked_directory(batch, i)
        if not (d/'execution.json').exists() or ((d/'psf').is_dir() and not (d/'extraction_done.json').exists()):
            raise ValueError('Missing execution/extraction record for ' + sid(i))
        try:
            point, mos, circuit, v, h = core.collect(d, topology)
        except Exception as error:
            # Unexpected parser/core failure: do not invent validation rows or
            # lose partial OP. Preserve all raw files; resume/re-extract explicitly.
            diag = batch/'diagnostics'/'collection_errors'
            diag.mkdir(parents=True, exist_ok=True)
            snapshot = diag/(sid(i)+'_'+uuid.uuid4().hex)
            shutil.copytree(str(d), str(snapshot))
            atomic_json(snapshot/'collection_error.json', {'sample_id': sid(i), 'error': repr(error), 'raw_path': str(d)})
            raise
        sample_id = sid(i)
        if point != row['parameters'] or circuit['sample_id'] != sample_id or v['sample_id'] != sample_id:
            raise ValueError('Core returned wrong sample ID/parameters')
        if [(r['sample_id'], r['device_name']) for r in mos] != [(sample_id, dev['name']) for dev in topology['devices']]:
            raise ValueError('Core returned wrong MOS identity')
        for dev, record in zip(topology['devices'], mos):
            if record['op_path']:
                if dev['op_path'] not in (None, record['op_path']):
                    raise ValueError('Inconsistent OP hierarchy: ' + sample_id)
                dev['op_path'] = record['op_path']
        if (h is not None) != (v['ac_data_pass'] == 'pass'):
            raise ValueError('AC response disagrees with core validation')
        if h is not None:
            if h.shape != core.GRID.shape or not np.isfinite(h).all():
                raise ValueError('Invalid AC shape/value despite pass label')
            ac_ids.append(sample_id)
            responses.append(h)
        # Preserve PSF for simulator/extraction errors or any OCEAN extraction
        # anomaly; mere provisional OP failure/unknown region is not corruption.
        extraction_log = d/'extraction.log'
        preserve = run_failed(v) or (extraction_log.exists() and bool(extraction_log.stat().st_size)) or any(d.glob('previous_extraction_*'))
        if preserve:
            diagnostic_ids.append(sample_id)
        for key, records in [('parameters',[point]), ('mos_op',mos), ('circuit_op',[circuit]), ('validation',[v])]:
            tables[key].extend(records)
        tables['response_metrics'].append(response_metrics(sample_id, h))
        tables['sampling_manifest'].append(dict(point, topology='SD-CTLE', stage=STAGE,
            sampling_group=GROUP, random_seed=SEED, sampling_origin=row['origin'], run_status=v['run_status'],
            ac_data_pass=v['ac_data_pass'], numeric_op_pass=str(numeric_op_ok(v)).lower(),
            diagnostics_path='diagnostics/'+sample_id if preserve else ''))
        print('%s %s AC=%s OP=%s' % (sample_id,v['run_status'],v['ac_data_pass'],numeric_op_ok(v)), flush=True)
    staging = Path(tempfile.mkdtemp(prefix='publish_', dir=str(workdir(batch))))
    schemas = {k: v.split(',') for k,v in core.SPEC['headers'].items()}
    schemas.update(response_metrics=list(METRIC_FIELDS), sampling_manifest=list(MANIFEST_FIELDS))
    for name, fields in schemas.items():
        write_csv(staging/(name+'.csv'), tables[name], fields)
    np.save(str(staging/'frequency.npy'), core.GRID, allow_pickle=False)
    a = np.asarray(responses, dtype=np.complex128).reshape(len(ac_ids), len(core.GRID))
    np.savez_compressed(str(staging/'ac_response.npz'), sample_ids=np.asarray(ac_ids, dtype='U%d'%len(sid(1))), H_real=a.real, H_imag=a.imag)
    fsync_files(staging)
    verify_data(staging, plan, topology, tables, a)
    atomic_json(batch/'topology.json', topology)
    published = batch/'data'
    if published.exists():
        # Recovery after interruption between data rename and summary commit.
        # Do not replace even a partial existing publication without verification.
        verify_data(published, plan, topology, tables, a)
        shutil.rmtree(str(staging))
    else:
        staging.rename(published)
    verify_data(published, plan, topology, tables, a)
    v = tables['validation']
    summary = {'stage':STAGE, 'topology':'SD-CTLE', 'include_in_formal_stage4':False,
               'random_seed':SEED, 'planned_count':COUNT, 'attempted_count':len(v),
               'completed_count':sum(r['run_status']=='completed' for r in v),
               'ac_valid_count':len(ac_ids), 'ac_invalid_count':COUNT-len(ac_ids),
               'op_data_complete_count':sum(r['op_data_pass']=='pass' for r in v),
               'provisional_op_pass_count':sum(numeric_op_ok(r) for r in v),
               'provisional_op_not_pass_count':sum(not numeric_op_ok(r) for r in v),
               'ac_valid_and_provisional_op_pass_count':sum(r['ac_data_pass']=='pass' and numeric_op_ok(r) for r in v),
               'failed_count':sum(run_failed(r) for r in v),
               'failed_definition':'Non-completed status, invalid AC, incomplete OP extraction or MODEL_RANGE; numerical OP noncompliance alone is not execution failure.',
               'run_status_counts':{k:sum(r['run_status']==k for r in v) for k in sorted(set(r['run_status'] for r in v))},
               'region_unknown_count':sum(r['region_pass']=='unknown' for r in v),
               'diagnostic_sample_ids':diagnostic_ids,
               'data_sha256':{k:core.digest(published/k) for k in DATA_FILES},
               'topology_sha256':core.digest(batch/'topology.json'),
               'sampling_plan_sha256':core.digest(batch/'sampling_plan.json'),
               'publication_verified':True, 'cleanup_status':'pending',
               'temporary_files_retained':True}
    atomic_json(batch/'summary.json', summary)
    verify_published(batch)
    # Same as CTLE-RC/Path: OCEAN is still alive, do not remove PSF here.
    print(json.dumps(summary, indent=2), flush=True)
    print('Publication verified. After OCEAN exits, run: python3 script/sd_ctle_stage4_test.py cleanup', flush=True)
    return 1 if summary['failed_count'] else 0


def lock_path():
    # Retain the existing batch lock; PSF remains on HGFS as in CTLE-RC/Path.
    directory = Path(tempfile.gettempdir()) / ('ctle_stage4_locks_%d' % os.getuid())
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
        raise ValueError('Unsafe local lock directory')
    key = hashlib.sha256(str(OUT.resolve()).encode('utf-8')).hexdigest()
    return directory / (key + '.lock')


def guard():
    with lock_path().open('a+') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                print('BUSY', flush=True)
                return 2
            raise
        print('READY', flush=True)
        # A newline from OCEAN, or EOF on OCEAN exit, releases the kernel lock.
        sys.stdin.readline()
    return 0


def main():
    args = sys.argv[1:]
    if args == ['guard']:
        return guard()
    if args == ['cleanup']:
        # Independent terminal command. Refuse if a new OCEAN batch holds the lock.
        with lock_path().open('a+') as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in (errno.EACCES, errno.EAGAIN):
                    raise ValueError('OCEAN batch is still running; cleanup refused')
                raise
            return cleanup_verified(OUT)
    if args == ['plan']:
        print(json.dumps(make_plan(spec()['topology']), indent=2, allow_nan=False))
    elif args == ['prepare']:
        print(prepare(), flush=True)
    elif len(args)==2 and args[0]=='simulate':
        return simulate(OUT, int(args[1]))
    elif len(args)==2 and args[0]=='needs_extract':
        return needs_extract(OUT, int(args[1]))
    elif len(args)==3 and args[0]=='mark_extract' and args[2] in ('0','1'):
        return mark_extract(OUT, int(args[1]), args[2]=='1')
    elif args==['finish']:
        return finish(OUT)
    else:
        raise ValueError('Usage: guard | plan | prepare | simulate N | needs_extract N | mark_extract N 0/1 | finish | cleanup')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, RuntimeError) as e:
        print('SD-CTLE Stage4 TEST: '+str(e), file=sys.stderr)
        sys.exit(2)
