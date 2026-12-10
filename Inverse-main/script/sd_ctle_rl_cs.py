#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SD-CTLE pre-Stage4 RL x Cs control experiment; Python 3.6+.
Install in Inverse-main/script beside the CURRENT working sd_ctle_five.py,
sd_ctle_joint.py and sd_ctle_v03.json. Launch from Inverse-main using OCEAN.
Two exact source reproductions, then two 5 x 6 grids; no random samples.
"""
from __future__ import print_function
import argparse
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
DEFAULT_STAGE3A = OUT / 'joint500_v03_g6th_4zh' / 'CTLE_Dataset'
DEFAULT_STAGE3B = OUT / 'stage3b_both_v03_tohupl03' / 'CTLE_Dataset'
SECTION = core.SECTION
FIELDS = joint.FIELDS
MODE = 'sd_rl_cs_pre_stage4_v1'
RL_GRID = (100., 125., 160., 220., 300.)
CS_GRID = tuple(x * 1e-15 for x in (20, 35, 50, 75, 100, 150))
FIXED = ('w_finger_m', 'l_m', 'rs_ohm', 'ibias_a')
REFS = (('A', 'Stage3A', 'SD_000450'), ('B', 'Stage3B', 'SD_000114'))
EXPECTED_METRICS = {'A': (19.275, 9.770, -3.742), 'B': (12.303, 7.484, 1.308)}
# Existing Stage3B numerical OP policy; region unknown is not certification.
OP_CHECKS = ('parameter_valid', 'dc_success', 'op_data_pass', 'saturation_pass',
             'voltage_pass', 'bias_pass', 'node_pass', 'symmetry_pass',
             'power_pass', 'body_junction_pass')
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


def validate_point(p, specs):
    for k in FIELDS:
        x = float(p[k]); s = specs[k]
        if not math.isfinite(x) or not in_bounds(x, s['min'], s['max']):
            raise ValueError('Out of bounds: %s=%g' % (k, x))
        if 'step' in s:
            n = (x - s['min']) / s['step']
            if abs(n - round(n)) > 1e-7:
                raise ValueError('Off geometry grid: ' + k)



def source_ref(dataset, label, stage, sid):
    dataset = Path(dataset).resolve()
    section = dataset / SECTION
    topo = core.load_json(section / 'topology.json')
    cfg = core.load_json(dataset / 'config.json')
    if (topo['topology_id'], topo['variant_id']) != (core.SPEC['topology']['topology_id'], core.SPEC['topology']['variant_id']):
        raise ValueError('Wrong topology/variant: ' + str(dataset))
    for k, val in core.CFG.items():
        if k not in ('seed', 'pilot_n', 'provenance') and cfg.get(k) != val:
            raise ValueError('Source/current config differs: %s: %s' % (stage, k))
    for path, field in ((dataset/'config.json','config_sha256'), (section/'template.scs','template_sha256')):
        if core.digest(path) != topo[field]:
            raise ValueError('Source hash mismatch: ' + str(path))
    p_rows = read_csv(section/'parameters.csv')
    v_rows = read_csv(section/'validation.csv')
    expected_n = 500 if label == 'A' else 445
    if len(p_rows) != expected_n or set(p_rows) != set(v_rows):
        raise ValueError('Wrong source batch count or mismatched IDs: ' + str(dataset))
    # Read original decimal strings, round-trip to binary64; no report rounding or geometry snapping.
    p = {k: float(p_rows[sid][k]) for k in FIELDS}
    validate_point(p, specs_of(topo))
    f = np.load(str(dataset/'frequency.npy'), allow_pickle=False)
    if f.shape != core.GRID.shape or not np.allclose(f, core.GRID, rtol=1e-8, atol=0):
        raise ValueError('Source AC frequency grid mismatch: ' + stage)
    with np.load(str(section/'ac_response.npz'), allow_pickle=False) as a:
        ids = [str(x) for x in a['sample_ids'].tolist()]
        h = a['H_real'] + 1j*a['H_imag']
    expected = {s for s,v in v_rows.items() if v['ac_data_pass'] == 'pass'}
    if len(ids) != len(set(ids)) or set(ids) != expected or h.shape != (len(ids),len(f)):
        raise ValueError('Source AC array/ID mismatch: ' + stage)
    v = v_rows[sid]
    ac_ok = (sid in ids and v['ac_data_pass']=='pass' and v['ac_success']=='pass' and
             v['frequency_grid_pass']=='pass' and np.isfinite(h[ids.index(sid)]).all())
    m = metric(f,h[ids.index(sid)]) if ac_ok else None
    # Report-only check against supplied rounded metrics, not a parameter selection rule.
    expected_metrics = EXPECTED_METRICS[label]
    deltas = None if m is None else {'peak_frequency_ghz': m['peak_frequency_hz']/1e9-expected_metrics[0],
                'peaking_db': m['peaking_db']-expected_metrics[1], 'peak_gain_db': m['peak_gain_db']-expected_metrics[2]}
    ref = {'reference_label': label, 'source_stage': stage, 'source_batch': dataset.parent.name,
           'source_dataset': str(dataset), 'source_sample_id': sid,
           'source_parameter_strings': {k:p_rows[sid][k] for k in FIELDS}, 'parameters': p,
           'source_validation': v, 'source_ac_pass': bool(ac_ok), 'source_numeric_op_pass': numeric_op_ok(v),
           'source_metrics': m, 'source_report_delta': deltas,
           'source_report_matches_rounded': bool(deltas is not None and all(abs(d)<=0.000500001 for d in deltas.values())),
           'source_parameters_sha256': core.digest(section/'parameters.csv'),
           'source_validation_sha256': core.digest(section/'validation.csv'),
           'source_ac_sha256': core.digest(section/'ac_response.npz')}
    return ref, topo, cfg


def make_plan(a, b):
    original = assert_original(core.SPEC['topology'])
    ar, at, ac = source_ref(a, *REFS[0]); br, bt, bc = source_ref(b, *REFS[1])
    assert_original(at)
    # Retain the established Stage3B bounds (not expanding either variable).
    specs = specs_of(bt)
    for k, (lo,hi) in EXPECTED_ORIGINAL.items():
        expected_hi = {'rs_ohm':2000., 'cs_f':600e-15}.get(k,hi)
        if not close(specs[k]['min'],lo) or not close(specs[k]['max'],expected_hi):
            raise ValueError('Unexpected Stage3B bounds: ' + k)
        if specs[k].get('step') != original[k].get('step'):
            raise ValueError('Geometry step changed: ' + k)
    for k in ('template_sha256','ports','nodes','sources','response_definition','devices','native_voltage_sources','current_sign_conventions'):
        if at[k] != bt[k]:
            raise ValueError('Reference topology/template differs: ' + k)
    for k in set(ac) | set(bc):
        if k not in ('seed','pilot_n') and ac.get(k) != bc.get(k):
            raise ValueError('Source batch configuration differs: ' + k)
    refs = [ar, br]; rows = []
    def add(ref, group, p):
        validate_point(p,specs)
        # Also ensure all scanned points are inside original Stage3A bounds.
        if group == 'rl_cs_grid':
            for k in ('rl_ohm','cs_f'):
                if not in_bounds(p[k],original[k]['min'],original[k]['max']):
                    raise ValueError('Grid outside original bounds: ' + k)
        rows.append({'groups':[group], 'reference_label':ref['reference_label'],
                     'source_stage':ref['source_stage'], 'source_batch':ref['source_batch'],
                     'source_sample_id':ref['source_sample_id'],
                     'parameters':dict(p,sample_id='SD_%06d'%(len(rows)+1)),
                     'ideal_vout_cm_v':float(core.CFG['vdd_v']-p['rl_ohm']*p['ibias_a'])})
    for ref in refs:
        add(ref,'reference_reproduction',dict(ref['parameters']))
    for ref in refs:
        for rl,cs in itertools.product(RL_GRID,CS_GRID):
            add(ref,'rl_cs_grid',dict(ref['parameters'],rl_ohm=rl,cs_f=cs))
    return {'mode':MODE, 'count':62, 'reference_count':2, 'references':refs,
            'original_template_sha256':at['template_sha256'], 'original_dataset':str(Path(a).resolve()),
            'experimental_ranges':bounds_of(specs), 'original_ranges':bounds_of(original),
            'rl_grid_ohm':list(RL_GRID), 'cs_grid_f':list(CS_GRID), 'reference_op_checks':list(OP_CHECKS),
            'reference_gate_policy':'Both historical and reproduced AC and provisional numeric OP must pass. Region unknown allowed but not certified. Metric deltas diagnostic only.',
            'samples':rows}


def get_plan(batch):
    work = Path(batch)/'CTLE_Work'
    plan = core.load_json(work/'sweep_plan.json')
    if plan.get('mode') != MODE or plan['count'] != 62 or len(plan['samples']) != 62:
        raise ValueError('Not a 62-sample RL x Cs plan')
    specs = specs_of(core.load_json(work/'topology.json'))
    if bounds_of(specs) != plan['experimental_ranges']:
        raise ValueError('Saved experimental bounds mismatch')
    refs = plan['references']
    if [(r['reference_label'],r['source_stage'],r['source_sample_id']) for r in refs] != list(REFS):
        raise ValueError('Reference identity mismatch')
    expected = [(r,'reference_reproduction',r['parameters']) for r in refs]
    expected += [(r,'rl_cs_grid',dict(r['parameters'],rl_ohm=rl,cs_f=cs))
                 for r in refs for rl,cs in itertools.product(RL_GRID,CS_GRID)]
    for i,(row,(ref,group,p)) in enumerate(zip(plan['samples'],expected),1):
        if row['groups'] != [group] or any(row[k]!=ref[k] for k in ('reference_label','source_stage','source_batch','source_sample_id')):
            raise ValueError('Reference/group metadata changed')
        if row['parameters'] != dict(p,sample_id='SD_%06d'%i):
            raise ValueError('Parameter or grid order changed: %d'%i)
        validate_point(row['parameters'],specs)
    return plan

def prepare(a, b):
    for tool in ('spectre', 'ocean'):
        if not shutil.which(tool):
            raise ValueError('Cadence executable unavailable: ' + tool)
    if not hasattr(core, 'ocean_mapping_text'):
        raise ValueError('Use the current working Stage3B sd_ctle_five.py, not an older core')
    spec = core.load_json(ROOT/'sd_ctle_v03.json')
    topology, config = spec['topology'], spec['config']
    plan = make_plan(a, b)
    dataset = Path(a).resolve()
    # Default to the exact original Stage 3 template. Optional ADE override
    # is accepted only if byte-identical (no untracked testbench changes).
    source = Path(os.getenv('CTLE_NETLIST', str(Path(dataset)/SECTION/'template.scs'))).resolve()
    if core.digest(source) != plan['original_template_sha256']:
        raise ValueError('CTLE_NETLIST differs from the original Stage 3 template')
    for s in topology['parameters']:
        s['min'], s['max'] = plan['experimental_ranges'][s['field']]
    config['pilot_n'] = plan['count']
    lines, parameter_names, includes = core.prepare_netlist(source, topology)
    old_cfg = core.load_json(Path(dataset)/'config.json')
    old_includes = old_cfg.get('provenance', {}).get('resolved_model_files', [])
    if includes != old_includes:
        raise ValueError('Model include path/section/hash differs from original Stage 3')
    old_topo = core.load_json(Path(dataset)/SECTION/'topology.json')
    for k in ('ports', 'nodes', 'sources', 'response_definition'):
        if topology[k] != old_topo[k]:
            raise ValueError('External mapping changed: ' + k)
    if len(old_topo['devices']) != len(topology['devices']):
        raise ValueError('MOS count changed')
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
    batch = Path(tempfile.mkdtemp(prefix='rl_cs_pre_stage4_v03_', dir=str(OUT)))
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
    if index > 2:
        gate = core.load_json(Path(batch)/'CTLE_Work'/'reference_precheck'/'report.json')
        if not gate.get('gate_pass'):
            raise ValueError('Reference precheck failed; grid blocked')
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



def ac_ok(v, h):
    return bool(h is not None and np.isfinite(h).all() and v['ac_data_pass']=='pass' and
                v['ac_success']=='pass' and v['frequency_grid_pass']=='pass')


def metric_delta(now, old):
    if now is None or old is None:
        return None
    return {k:now[k]-old[k] for k in ('lf_gain_db','peak_gain_db','peaking_db','peak_frequency_hz')}


def reference_check(batch):
    plan = get_plan(batch)
    work = Path(batch)/'CTLE_Work'
    topo = core.load_json(work/'topology.json')
    dest = work/'reference_precheck'; dest.mkdir(exist_ok=True)
    rows, ac_ids, responses = [], [], []
    tables = {k:[] for k in core.SPEC['headers']}
    for ref, row in zip(plan['references'],plan['samples'][:2]):
        sid = row['parameters']['sample_id']; d = work/SECTION/sid
        if not (d/'execution.json').exists():
            raise ValueError('Reference not attempted: '+sid)
        p,mos,circuit,v,h = core.collect(d,topo)
        if p != row['parameters']:
            raise ValueError('Reference parameter mismatch: '+sid)
        for k, rr in (('parameters',[p]),('mos_op',mos),('circuit_op',[circuit]),('validation',[v])):
            tables[k].extend(rr)
        valid = ac_ok(v,h); m = metric(core.GRID,h) if valid else None
        if valid:
            ac_ids.append(sid); responses.append(h)
        op = numeric_op_ok(v)
        rows.append({'reference_label':ref['reference_label'],'source_stage':ref['source_stage'],
                     'source_batch':ref['source_batch'],'source_sample_id':ref['source_sample_id'],
                     'new_sample_id':sid,'historical_ac_pass':ref['source_ac_pass'],
                     'historical_numeric_op_pass':ref['source_numeric_op_pass'],
                     'historical_validation':ref['source_validation'], 'historical_metrics':ref['source_metrics'],
                     'historical_report_delta':ref['source_report_delta'],
                     'historical_report_matches_rounded':ref['source_report_matches_rounded'],
                     'reproduced_ac_pass':valid,'reproduced_numeric_op_pass':op,
                     'reproduced_validation':v,'reproduced_metrics':m,
                     'reproduction_minus_historical':metric_delta(m,ref['source_metrics']),
                     'reproduction_matches_historical_rounded':bool(m is not None and ref['source_metrics'] is not None and
                         round(m['peak_frequency_hz']/1e9,3)==round(ref['source_metrics']['peak_frequency_hz']/1e9,3) and
                         all(round(m[k],3)==round(ref['source_metrics'][k],3) for k in ('peaking_db','peak_gain_db'))),
                     'gate_pass':bool(ref['source_ac_pass'] and ref['source_numeric_op_pass'] and valid and op)})
    for k, rr in tables.items():
        write_csv(dest/(k+'.csv'),rr,core.SPEC['headers'][k].split(','))
    np.save(str(dest/'frequency.npy'),core.GRID,allow_pickle=False)
    arr=np.asarray(responses,dtype=np.complex128).reshape(len(responses),len(core.GRID))
    np.savez_compressed(str(dest/'ac_response.npz'),sample_ids=np.asarray(ac_ids,dtype='U9'),H_real=arr.real,H_imag=arr.imag)
    report={'gate_pass':all(r['gate_pass'] for r in rows),'references':rows,
            'note':'Region unknown is provisional. Reported/reproduced metric differences are diagnostic, not an extra acceptance threshold.'}
    core.save_json(dest/'report.json',report)
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)
    for row in rows:
        if not row['historical_report_matches_rounded'] or not row['reproduction_matches_historical_rounded']:
            print('REFERENCE METRIC REVIEW: '+row['reference_label']+'; inspect recorded deltas.',flush=True)
    if not report['gate_pass']:
        print('REFERENCE PRECHECK FAILED; both reference attempts preserved; no grid started.',flush=True)
    return 0 if report['gate_pass'] else 1


def extra_outputs(batch):
    plan = get_plan(batch); dest = Path(batch)/'CTLE_Dataset'; section=dest/SECTION
    val=read_csv(section/'validation.csv')
    with np.load(str(section/'ac_response.npz'),allow_pickle=False) as a:
        ids=[str(x) for x in a['sample_ids'].tolist()]; h=a['H_real']+1j*a['H_imag']
    f=np.load(str(dest/'frequency.npy'),allow_pickle=False)
    metrics={sid:metric(f,y) for sid,y in zip(ids,h)}
    meta=['sample_id','group','reference_label','source_stage','source_batch','source_sample_id','ideal_vout_cm_v']
    mf=['lf_gain_db','peak_gain_db','peaking_db','peak_frequency_hz','peak_relative_3db_upper_hz','upper_bw_censored','peak_at_upper_edge']
    vf=['run_status','ac_data_pass','numeric_op_pass','region_pass','dc_operating_valid','final_valid','failure_reason']
    df=['delta_peak_frequency_hz','delta_peaking_db','delta_peak_gain_db','in_10_40ghz_3_10db']
    rows=[]; meta_rows=[]
    control={r['reference_label']:metrics.get(r['parameters']['sample_id']) for r in plan['samples'][:2]}
    for r in plan['samples']:
        p=r['parameters']; sid=p['sample_id']; v=val[sid]; m=metrics.get(sid); c=control[r['reference_label']]
        row={k:r[k] for k in meta if k not in ('sample_id','group')}
        row.update(sample_id=sid,group=r['groups'][0]); meta_rows.append(dict(row))
        row.update({k:p[k] for k in FIELDS}); row.update(m or {})
        row.update({k:v[k] for k in vf if k!='numeric_op_pass'}); row['numeric_op_pass']=numeric_op_ok(v)
        for k in ('peak_frequency_hz','peaking_db','peak_gain_db'):
            row['delta_'+k]=m[k]-c[k] if m is not None and c is not None else None
        row['in_10_40ghz_3_10db']=(10e9<=m['peak_frequency_hz']<=40e9 and 3<=m['peaking_db']<=10) if m else None
        rows.append(row)
    write_csv(section/'rl_cs_sample_groups.csv',meta_rows,meta)
    write_csv(section/'rl_cs_metrics.csv',rows,meta+list(FIELDS)+mf+vf+df)
    core.save_json(dest/'rl_cs_plan.json',plan)
    shutil.copyfile(str(Path(batch)/'CTLE_Work'/'reference_precheck'/'report.json'),str(dest/'reference_precheck.json'))
    summary={}
    for label in ('A','B'):
        g=[r for r in rows if r['reference_label']==label and r['group']=='rl_cs_grid']
        summary[label]={'attempted':len(g),'ac_valid':sum(r['ac_data_pass']=='pass' for r in g),
                        'numeric_op_pass':sum(r['numeric_op_pass'] for r in g),
                        'target_region_and_numeric_op_pass':sum(bool(r['in_10_40ghz_3_10db'] and r['numeric_op_pass']) for r in g)}
    core.save_json(dest/'rl_cs_summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


def finish(batch):
    joint.get_plan=get_plan
    code=joint.finish(Path(batch))
    extra_outputs(batch)
    return code


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('plan','prepare','simulate','check_references','finish'))
    p.add_argument('index',nargs='?',type=int)
    p.add_argument('--stage3a',type=Path,default=Path(os.getenv('CTLE_STAGE3A_DATASET',str(DEFAULT_STAGE3A))))
    p.add_argument('--stage3b',type=Path,default=Path(os.getenv('CTLE_STAGE3B_DATASET',str(DEFAULT_STAGE3B))))
    p.add_argument('--batch',type=Path)
    args=p.parse_args()
    if args.command=='plan':
        print(json.dumps(make_plan(args.stage3a,args.stage3b),indent=2,allow_nan=False)); return 0
    if args.command=='prepare':
        print(prepare(args.stage3a,args.stage3b),flush=True); return 0
    path=args.batch or os.getenv('CTLE_BATCH')
    if not path: p.error('--batch or CTLE_BATCH required')
    batch=Path(path).resolve()
    if args.command=='simulate':
        if args.index is None: p.error('simulate requires sample index')
        return simulate(batch,args.index)
    if args.command=='check_references': return reference_check(batch)
    return finish(batch)


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError,OSError,KeyError) as error:
        sys.exit('SD-CTLE RL x Cs: '+str(error))
