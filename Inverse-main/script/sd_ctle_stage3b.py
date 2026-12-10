#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SD-CTLE Stage 3B: targeted LHS + Rs/Cs boundary grid, Python 3.6+.
Install beside sd_ctle_five.py, sd_ctle_joint.py, sd_ctle_v03.json and
sd_ctle_stage3b.ocn in Inverse-main/script. Run from Inverse-main:
  ocean -nograph -restore script/sd_ctle_stage3b.ocn
Optional plan inspection:
  python3 script/sd_ctle_stage3b.py plan
The OCEAN driver calls prepare, simulate N and finish as in Stage 3.
Original Stage 3 data are read locally, never overwritten.
"""
from __future__ import print_function
import argparse
import copy
import csv
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import sd_ctle_five as core
import sd_ctle_joint as joint

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
OUT = PROJECT / 'dataset' / 'setup' / 'SD-CTLE'
DEFAULT_STAGE3 = OUT / 'joint500_v03_g6th_4zh' / 'CTLE_Dataset'
SECTION = core.SECTION
FIELDS = joint.FIELDS
MODE = 'sd_stage3b_v1'
TARGET_COUNT = 200
SEED = 43
REFERENCE_COUNT = 5
SCALES = dict(joint.SAMPLING_SCALES)
TARGET = {'w_finger_m': (1.2e-6, 2.7e-6), 'l_m': (30e-9, 90e-9),
          'rs_ohm': (500., 1000.), 'cs_f': (100e-15, 300e-15)}
RS_GRID = (500., 750., 1000., 1200., 1500., 1750., 2000.)
CS_GRID = tuple(x * 1e-15 for x in (100, 150, 200, 300, 400, 500, 600))
# Original numerical DC checks, excluding only the unverified region mapping.
OP_CHECKS = ('parameter_valid', 'dc_success', 'op_data_pass', 'saturation_pass',
             'voltage_pass', 'bias_pass', 'node_pass', 'symmetry_pass',
             'power_pass', 'body_junction_pass')
FIXED = ('w_finger_m', 'l_m', 'rl_ohm', 'ibias_a')
EXPECTED_ORIGINAL = {'w_finger_m': (3e-7, 2.7e-6), 'l_m': (30e-9, 216e-9),
                     'rl_ohm': (100., 600.), 'rs_ohm': (50., 1000.),
                     'cs_f': (10e-15, 300e-15), 'ibias_a': (0.0001, 0.0015)}


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=0.)


def in_bounds(x, lo, hi):
    return (x >= lo or close(x, lo)) and (x <= hi or close(x, hi))


def specs_of(topology):
    return joint.parameter_specs(topology)


def bounds_of(specs):
    return {k: [float(specs[k]['min']), float(specs[k]['max'])] for k in FIELDS}


def assert_original(topology):
    specs = specs_of(topology)
    for k, (lo, hi) in EXPECTED_ORIGINAL.items():
        if not close(specs[k]['min'], lo) or not close(specs[k]['max'], hi):
            raise ValueError('Original Stage 3 range changed: ' + k)
    for k, step in [('w_finger_m', 1e-8), ('l_m', 1e-9)]:
        if not close(specs[k].get('step', 0), step):
            raise ValueError('Original geometry grid changed: ' + k)
    return specs


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    out = {r['sample_id']: r for r in rows}
    if len(out) != len(rows):
        raise ValueError('Duplicate IDs: ' + str(path))
    return out


def numeric_op_ok(row):
    return (row.get('run_status') == 'completed' and
            all(row.get(k) == 'pass' for k in OP_CHECKS) and
            row.get('region_pass') in ('pass', 'unknown') and
            'MODEL_RANGE' not in row.get('failure_reason', ''))


def key(p):
    # Tolerant to decimal roundoff, not to physical grid differences.
    return tuple(format(float(p[k]), '.13g') for k in FIELDS)


def metric(f, h):
    mag = 20 * np.log10(np.maximum(np.abs(h), 1e-300))
    i = int(np.argmax(mag))
    peak = float(mag[i])
    # First falling-side peak-minus-3 dB crossing, interpolated in log(f).
    bw = None
    for j in range(i + 1, len(f)):
        if mag[j] <= peak - 3.0:
            a, b = float(mag[j-1]), float(mag[j])
            t = (peak - 3.0 - a) / (b - a) if b != a else 0.
            bw = float(np.exp(np.log(f[j-1]) + t * (np.log(f[j]) - np.log(f[j-1]))))
            break
    return {'lf_gain_db': float(mag[0]), 'peak_gain_db': peak,
            'peaking_db': peak - float(mag[0]), 'peak_frequency_hz': float(f[i]),
            'peak_relative_3db_upper_hz': bw,
            'upper_bw_censored': bw is None,
            'peak_at_upper_edge': i == len(f)-1}


def load_stage3(dataset, topology):
    dataset = Path(dataset).resolve()
    section = dataset / SECTION
    old_topo = core.load_json(section / 'topology.json')
    assert_original(old_topo)
    old_cfg = core.load_json(dataset / 'config.json')
    if old_topo['topology_id'] != topology['topology_id'] or old_topo['variant_id'] != topology['variant_id']:
        raise ValueError('Wrong original topology/variant')
    # Only run-specific fields may differ.
    for k, val in core.CFG.items():
        if k not in ('seed', 'pilot_n', 'provenance') and old_cfg.get(k) != val:
            raise ValueError('Original and current testbench config differ: ' + k)
    for p, hash_field in ((dataset/'config.json', 'config_sha256'),
                          (section/'template.scs', 'template_sha256')):
        if core.digest(p) != old_topo[hash_field]:
            raise ValueError('Original dataset hash mismatch: ' + str(p))
    p_rows, v_rows = read_csv(section/'parameters.csv'), read_csv(section/'validation.csv')
    if len(p_rows) != 500 or set(p_rows) != set(v_rows):
        raise ValueError('Expected all 500 original Stage 3 records with matching IDs')
    params = {sid: {k: float(row[k]) for k in FIELDS} for sid, row in p_rows.items()}
    for p in params.values():
        validate_point(p, specs_of(old_topo))
    f = np.load(str(dataset/'frequency.npy'), allow_pickle=False)
    if f.shape != core.GRID.shape or not np.allclose(f, core.GRID, rtol=1e-8, atol=0):
        raise ValueError('Original AC frequency grid mismatch')
    with np.load(str(section/'ac_response.npz'), allow_pickle=False) as a:
        ids = [str(x) for x in a['sample_ids'].tolist()]
        h = a['H_real'] + 1j*a['H_imag']
    expected = {sid for sid, v in v_rows.items() if v['ac_data_pass'] == 'pass'}
    if len(ids) != len(set(ids)) or set(ids) != expected or h.shape != (len(ids), len(f)) or not np.isfinite(h).all():
        raise ValueError('Original AC array/ID mismatch')
    metrics = {sid: metric(f, y) for sid, y in zip(ids, h)}
    candidates = sorted(sid for sid in ids if numeric_op_ok(v_rows[sid]))
    return params, v_rows, metrics, candidates, old_cfg, old_topo


def validate_point(p, specs):
    for k in FIELDS:
        x = float(p[k]); s = specs[k]
        if not math.isfinite(x) or not in_bounds(x, s['min'], s['max']):
            raise ValueError('Out of bounds: %s=%g' % (k, x))
        if 'step' in s:
            n = (x - s['min']) / s['step']
            if abs(n - round(n)) > 1e-7:
                raise ValueError('Off geometry grid: ' + k)


def select_refs(params, validation, metrics, candidates, n, specs):
    if len(candidates) < n:
        raise ValueError('Only %d provisional OP candidates; need %d' % (len(candidates), n))
    # Fixed W/L/RL/Ibias coordinates normalized on their original scales.
    # Also include original peaking as a fifth feature for diversity.
    x = []
    peaks = [metrics[s]['peaking_db'] for s in candidates]
    span = max(peaks) - min(peaks)
    for sid in candidates:
        row = []
        for k in FIXED:
            lo, hi = specs[k]['min'], specs[k]['max']; p = params[sid][k]
            if SCALES[k] == 'log':
                row.append(math.log(p/lo) / math.log(hi/lo))
            else:
                row.append((p-lo)/(hi-lo))
        row.append((metrics[sid]['peaking_db']-min(peaks))/span if span else 0.)
        x.append(row)
    x = np.asarray(x)
    center = np.median(x, axis=0)
    chosen = [int(np.argmin(np.sum((x-center)**2, axis=1)))]
    while len(chosen) < n:
        d = np.min(np.sum((x[:,None,:]-x[chosen][None,:,:])**2, axis=2), axis=1)
        # Exclude repeated fixed-variable tuples (grid would duplicate).
        fixed_keys = {tuple(format(params[candidates[j]][k], '.13g') for k in FIXED) for j in chosen}
        for j, sid in enumerate(candidates):
            if tuple(format(params[sid][k], '.13g') for k in FIXED) in fixed_keys:
                d[j] = -1.
        j = int(np.argmax(d))
        if d[j] < 0:
            raise ValueError('Not enough distinct reference circuits')
        chosen.append(j)
    return [{'reference_id': candidates[j], 'parameters': params[candidates[j]],
             'metrics': metrics[candidates[j]],
             'region_pass': validation[candidates[j]]['region_pass'],
             'dc_operating_valid': validation[candidates[j]]['dc_operating_valid']}
            for j in chosen]


def make_plan(dataset, step='both', reference_count=REFERENCE_COUNT, seed=SEED):
    original = assert_original(core.SPEC['topology'])
    target = copy.deepcopy(original)
    for k, (lo, hi) in TARGET.items():
        if not in_bounds(lo, original[k]['min'], original[k]['max']) or not in_bounds(hi, original[k]['min'], original[k]['max']):
            raise ValueError('Target range is not a subset: ' + k)
        target[k]['min'], target[k]['max'] = lo, hi
    params, val, metrics, candidates, _, old_topo = load_stage3(dataset, core.SPEC['topology'])
    refs = select_refs(params, val, metrics, candidates, reference_count, original) if step != '1' else []
    expanded = copy.deepcopy(original)
    if step != '1':
        expanded['rs_ohm']['max'] = max(RS_GRID)
        expanded['cs_f']['max'] = max(CS_GRID)
    rows, used = [], set()
    old_keys = {key(p) for p in params.values()}
    def add(p, group, **meta):
        specs = target if group == 'targeted' else expanded
        validate_point(p, specs)
        k = key(p)
        if k in used:
            raise ValueError('Duplicate actual new combination: ' + str(p))
        used.add(k)
        sid = 'SD_%06d' % (len(rows)+1)
        p = dict(p, sample_id=sid)
        rows.append(dict(meta, parameters=p, groups=[group],
                         overlaps_original_stage3=k in old_keys,
                         ideal_vout_cm_v=float(core.CFG['vdd_v']-p['rl_ohm']*p['ibias_a'])))
    # Reserve grid keys so that targeted samples cannot collide with grid controls.
    grid_keys = set()
    for ref in refs:
        for rs, cs in itertools.product(RS_GRID, CS_GRID):
            p = dict(ref['parameters'], rs_ohm=rs, cs_f=cs)
            grid_keys.add(key(p))
    if step != '2':
        joint.check_settings(target, TARGET_COUNT, seed, SCALES)
        rng = np.random.RandomState(seed)
        for u in joint.lhs(rng, TARGET_COUNT, len(FIELDS)):
            strata = np.floor(u * TARGET_COUNT).astype(int)
            origin = 'initial_lhs'
            for attempt in range(257):
                p = joint.map_row(u, target, SCALES)
                if key(p) not in used and key(p) not in old_keys and key(p) not in grid_keys:
                    break
                u = (strata + rng.random_sample(len(FIELDS))) / TARGET_COUNT
                origin = 'same_stratum_repair'
            else:
                raise ValueError('Cannot repair LHS collision in the same stratum')
            add(p, 'targeted', normalized=u.tolist(), origin=origin,
                reference_id=None, boundary_class='original_range')
    for ref in refs:
        for rs, cs in itertools.product(RS_GRID, CS_GRID):
            p = dict(ref['parameters'], rs_ohm=rs, cs_f=cs)
            outside = []
            for k in ('rs_ohm','cs_f'):
                if not in_bounds(p[k], original[k]['min'], original[k]['max']):
                    outside.append(k)
            add(p, 'boundary_grid', reference_id=ref['reference_id'], origin='full_factorial',
                boundary_class='+'.join(outside) if outside else 'original_range_control')
    return {'mode': MODE, 'step': step, 'count': len(rows), 'seed': seed,
            'reference_count': len(refs), 'reference_candidates': len(candidates),
            'reference_selection': 'Numerical OP checks, no known region fail; median then maximin on normalized W/L/RL/Ibias and original peaking.',
            'reference_op_checks': list(OP_CHECKS), 'references': refs,
            'original_dataset': str(Path(dataset).resolve()),
            'original_template_sha256': old_topo['template_sha256'],
            'original_ranges': bounds_of(original), 'target_ranges': bounds_of(target),
            'experimental_ranges': bounds_of(expanded), 'sampling_scales': SCALES,
            'rs_grid_ohm': list(RS_GRID), 'cs_grid_f': list(CS_GRID),
            'region_policy': 'Region unknown is not certified. No OP/AC-based rejection of new attempted samples.',
            'coupling_policy': 'Original RL and Ibias log marginals unchanged; ideal Vout=VDD-RL*Ibias recorded as a diagnostic, no prefilter.',
            'samples': rows}


def get_plan(batch):
    work = Path(batch) / 'CTLE_Work'
    plan = core.load_json(work/'sweep_plan.json')
    if plan.get('mode') != MODE or plan['count'] != len(plan['samples']):
        raise ValueError('Not a Stage 3B plan')
    if plan['step'] not in ('1','2','both'):
        raise ValueError('Invalid step')
    topology = core.load_json(work/'topology.json')
    specs = specs_of(topology)
    if bounds_of(specs) != plan['experimental_ranges']:
        raise ValueError('Saved experimental bounds mismatch')
    seen = set()
    refs = {r['reference_id']: r['parameters'] for r in plan['references']}
    group_counts = {'targeted': 0, 'boundary_grid': 0}
    grids = set()
    for i, r in enumerate(plan['samples'], 1):
        p = r['parameters']; group = r['groups'][0]
        if p['sample_id'] != 'SD_%06d' % i or key(p) in seen:
            raise ValueError('Invalid sample ID or duplicate')
        seen.add(key(p)); validate_point(p, specs)
        group_counts[group] += 1
        if group == 'targeted':
            for k, (lo, hi) in plan['target_ranges'].items():
                if not in_bounds(p[k], lo, hi):
                    raise ValueError('Targeted point outside target region')
        else:
            ref = refs[r['reference_id']]
            if any(p[k] != ref[k] for k in FIXED):
                raise ValueError('Fixed reference parameter changed')
            if p['rs_ohm'] not in RS_GRID or p['cs_f'] not in CS_GRID:
                raise ValueError('Not a grid coordinate')
            grids.add((r['reference_id'], p['rs_ohm'], p['cs_f']))
    if group_counts != {'targeted': TARGET_COUNT if plan['step'] != '2' else 0,
                        'boundary_grid': len(refs)*49}:
        raise ValueError('Group count mismatch')
    if grids != set(itertools.product(refs, RS_GRID, CS_GRID)):
        raise ValueError('Incomplete reference grids')
    return plan


def prepare(dataset, step, reference_count, seed):
    for tool in ('spectre', 'ocean'):
        if not shutil.which(tool):
            raise ValueError('Cadence executable unavailable: ' + tool)
    spec = core.load_json(ROOT/'sd_ctle_v03.json')
    topology, config = spec['topology'], spec['config']
    plan = make_plan(dataset, step, reference_count, seed)
    # Default to the exact original Stage 3 template. Optional ADE override
    # is accepted only if byte-identical (no untracked testbench changes).
    source = Path(os.getenv('CTLE_NETLIST', str(Path(dataset)/SECTION/'template.scs'))).resolve()
    if core.digest(source) != plan['original_template_sha256']:
        raise ValueError('CTLE_NETLIST differs from the original Stage 3 template')
    for s in topology['parameters']:
        s['min'], s['max'] = plan['experimental_ranges'][s['field']]
    config['seed'], config['pilot_n'] = seed, plan['count']
    lines, parameter_names, includes = core.prepare_netlist(source, topology)
    old_cfg = core.load_json(Path(dataset)/'config.json')
    old_includes = old_cfg.get('provenance', {}).get('resolved_model_files', [])
    if includes != old_includes:
        raise ValueError('Model include path/section/hash differs from original Stage 3')
    old_topo = core.load_json(Path(dataset)/SECTION/'topology.json')
    for k in ('ports', 'nodes', 'sources', 'response_definition'):
        if topology[k] != old_topo[k]:
            raise ValueError('External mapping changed: ' + k)
    for old, new in zip(old_topo['devices'], topology['devices']):
        if any(old.get(k) != new.get(k) for k in ('name','role','d','g','s','b')):
            raise ValueError('MOS mapping changed')
    rendered = [core.render(lines, parameter_names, row['parameters'], topology)
                for row in plan['samples']]
    version = subprocess.run(['spectre', '-W'], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, universal_newlines=True,
                             env=core.cadence_env())
    if version.returncode:
        raise ValueError('Spectre version check failed: ' + version.stdout)
    config['provenance'] = {'spectre_version': version.stdout.strip(),
                            'extraction_backend': 'OCEAN',
                            'resolved_model_files': includes, 'effective_options': None}
    OUT.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix='stage3b_%s_v03_' % step, dir=str(OUT)))
    work = batch/'CTLE_Work'; work.mkdir()
    shutil.copyfile(str(source), str(work/'template.scs'))
    topology['template_sha256'] = core.digest(work/'template.scs')
    topology['native_voltage_sources'] = old_topo['native_voltage_sources']
    topology['current_sign_conventions'] = old_topo['current_sign_conventions']
    topology['geometry_status'] = 'unverified'
    core.save_json(work/'config.json', config)
    topology['config_sha256'] = core.digest(work/'config.json')
    core.save_json(work/'topology.json', topology)
    core.save_json(work/'sweep_plan.json', plan)
    (work/'mapping.il').write_text(core.ocean_mapping_text(topology) +
        'ctleSweepMode="%s"\nctleSweepCount=%d\n' % (MODE, plan['count']), encoding='utf-8')
    for row, netlist in zip(plan['samples'], rendered):
        p = row['parameters']; d = work/SECTION/p['sample_id']
        d.mkdir(parents=True)
        core.save_json(d/'parameters.json', p)
        (d/'input.scs').write_text(netlist, encoding='utf-8')
    get_plan(batch)
    return batch


def simulate(batch, index):
    # Original verified Spectre invocation and timeout; only plan reader changes.
    joint.get_plan = get_plan
    plan = get_plan(batch)
    if not 1 <= index <= plan['count']:
        raise ValueError('Invalid sample index')
    d = Path(batch)/'CTLE_Work'/SECTION/plan['samples'][index-1]['parameters']['sample_id']
    # Resume without rerunning completed attempts. Incomplete attempts fail
    # explicitly instead of overwriting logs or pretending to be completed.
    if (d/'execution.json').is_file():
        return 0 if (d/'psf').is_dir() else 1
    if (d/'console.log').exists():
        raise ValueError('Interrupted attempt without execution.json: ' + str(d))
    return joint.simulate(Path(batch), index)


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def extra_outputs(batch):
    plan = get_plan(batch)
    dest = Path(batch)/'CTLE_Dataset'
    section = dest/SECTION
    val = read_csv(section/'validation.csv')
    with np.load(str(section/'ac_response.npz'), allow_pickle=False) as a:
        ids = [str(s) for s in a['sample_ids'].tolist()]
        h = a['H_real'] + 1j*a['H_imag']
    f = np.load(str(dest/'frequency.npy'), allow_pickle=False)
    metrics = {sid: metric(f, y) for sid, y in zip(ids,h)}
    meta_fields = ['sample_id','group','reference_id','boundary_class','origin',
                   'overlaps_original_stage3','ideal_vout_cm_v']
    metric_fields = ['lf_gain_db','peak_gain_db','peaking_db','peak_frequency_hz',
                     'peak_relative_3db_upper_hz','upper_bw_censored','peak_at_upper_edge']
    all_rows, meta_rows = [], []
    for r in plan['samples']:
        sid = r['parameters']['sample_id']; v = val[sid]; m = metrics.get(sid, {})
        row = {k: r.get(k) for k in meta_fields if k not in ('sample_id','group')}
        row.update(sample_id=sid, group=r['groups'][0]); meta_rows.append(row)
        all_rows.append(dict(row, **dict({k:r['parameters'][k] for k in FIELDS},
             **dict(m, run_status=v['run_status'], ac_data_pass=v['ac_data_pass'],
                    numeric_op_pass=numeric_op_ok(v), region_pass=v['region_pass'],
                    dc_operating_valid=v['dc_operating_valid'], final_valid=v['final_valid'],
                    peaking_ge_3db=(m['peaking_db'] >= 3.0) if m else None))))
    write_csv(section/'stage3b_sample_groups.csv', meta_rows, meta_fields)
    write_csv(section/'stage3b_metrics.csv', all_rows, meta_fields+list(FIELDS)+metric_fields+
              ['run_status','ac_data_pass','numeric_op_pass','region_pass','dc_operating_valid',
               'final_valid','peaking_ge_3db'])
    core.save_json(dest/'stage3b_plan.json', plan)
    def summarize(rows):
        ac = [r for r in rows if r.get('peaking_db') is not None]
        high = [r for r in ac if r['peaking_db'] >= 3.]
        good = [r for r in rows if r['numeric_op_pass']]
        both = [r for r in high if r['numeric_op_pass']]
        return {'attempted': len(rows), 'ac_valid': len(ac), 'numeric_op_pass': len(good),
                'peaking_ge_3db': len(high), 'peaking_ge_3db_and_numeric_op_pass': len(both),
                'high_peak_fraction_of_attempts': len(high)/float(len(rows)) if rows else None,
                'high_peak_numeric_op_fraction_of_attempts': len(both)/float(len(rows)) if rows else None,
                'median_peaking_db': float(np.median([r['peaking_db'] for r in ac])) if ac else None}
    # Use exactly the same metric and OP rule for the old 500 and new data.
    _, old_val, old_met, _, _, _ = load_stage3(plan['original_dataset'], core.SPEC['topology'])
    old = [dict(old_met.get(sid, {}), numeric_op_pass=numeric_op_ok(v)) for sid,v in old_val.items()]
    groups = {'original_stage3': old,
              'targeted': [r for r in all_rows if r['group']=='targeted'],
              'boundary_grid_all': [r for r in all_rows if r['group']=='boundary_grid'],
              'boundary_grid_control': [r for r in all_rows if r['boundary_class']=='original_range_control'],
              'boundary_grid_extended': [r for r in all_rows if r['group']=='boundary_grid' and r['boundary_class']!='original_range_control']}
    for cls in ('rs_ohm','cs_f','rs_ohm+cs_f'):
        groups['extended_'+cls] = [r for r in all_rows if r['boundary_class']==cls]
    for ref in plan['references']:
        groups['reference_'+ref['reference_id']] = [r for r in all_rows if r['reference_id']==ref['reference_id']]
    summary = {k:summarize(v) for k,v in groups.items() if v}
    core.save_json(dest/'stage3b_summary.json', summary)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


def finish(batch):
    # Original CSV/NPZ writer, AC retention, OP checks and exit policy.
    joint.get_plan = get_plan
    code = joint.finish(Path(batch))
    extra_outputs(batch)
    return code


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('plan','prepare','simulate','finish'))
    p.add_argument('index', nargs='?', type=int, help=argparse.SUPPRESS)
    p.add_argument('--stage3', type=Path, default=Path(os.getenv('CTLE_STAGE3_DATASET',str(DEFAULT_STAGE3))),
                   help='Original Stage 3 CTLE_Dataset directory (contains frequency.npy)')
    p.add_argument('--step', choices=('both','1','2'), default='both')
    p.add_argument('--references', type=int, choices=(3,4,5), default=REFERENCE_COUNT)
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--batch', type=Path, help='Existing Stage 3B batch for simulate/finish')
    args = p.parse_args()
    if not 0 <= args.seed <= 4294967295:
        p.error('seed must be a 32-bit unsigned integer')
    if args.command in ('simulate','finish'):
        path = args.batch or os.getenv('CTLE_BATCH')
        if not path:
            p.error('--batch or CTLE_BATCH required')
        batch = Path(path).resolve()
        if args.command == 'simulate':
            if args.index is None:
                p.error('simulate requires sample index')
            return simulate(batch,args.index)
        return finish(batch)
    if args.command == 'plan':
        plan = make_plan(args.stage3,args.step,args.references,args.seed)
        print(json.dumps(plan, indent=2, allow_nan=False))
        return 0
    batch = prepare(args.stage3,args.step,args.references,args.seed)
    print(batch, flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError,OSError,KeyError) as error:
        sys.exit('SD-CTLE Stage 3B: ' + str(error))
