#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SD-CTLE Stage 4B: exactly 4000 locked LHS designs, eight OCEAN sessions.
Reuses verified Stage 4 Test netlist, simulator, extractor and core validation.
Python 3.6+ / NumPy. Use run (or the supplied shell launcher), not OCEAN directly.
"""
import copy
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
OUT = PROJECT / 'dataset/setup/stage4/SD-CTLE/stage4b'
HISTORY = PROJECT / 'dataset/setup/SD-CTLE/joint500_v03_g6th_4zh/CTLE_Dataset'
TEST = PROJECT / 'dataset/setup/stage4/test/SD-CTLE'
SPEC_FILE = ROOT / 'sd_ctle_stage4b_v01.json'
MODE = 'sd_stage4b_v01'
STAGE = 'stage4b'
COUNT = 4000
SEED = 4201
BATCH_SIZE = 500
BATCH_IDS = tuple('%03d'%i for i in range(1,9))
QUOTAS = ((300,)*8,(119,)*6+(118,)*2,(6,)*6+(7,)*2,(25,)*8,(50,)*8)
STAGE4A = OUT.parent / 'stage4a'
FIELDS = joint.FIELDS
SCALES = dict(joint.SAMPLING_SCALES)
GROUPS = ('global_lhs','high_frequency_tradeoff','high_frequency_extension','high_frequency_long_channel','high_peaking')
GROUP_COUNTS = (2400,950,50,200,400)
OP_CHECKS = ('parameter_valid','dc_success','op_data_pass','saturation_pass','voltage_pass','bias_pass','node_pass','symmetry_pass','power_pass','body_junction_pass')
METRIC_FIELDS = ('sample_id','ac_data_pass','lf_gain_db','peak_gain_db','peaking_db','peak_frequency_hz','peak_location','post_peak_3db_frequency_hz','post_peak_3db_status','gain_10ghz_db','gain_25ghz_db','gain_40ghz_db','gain_50ghz_db')
MANIFEST_FIELDS = ('sample_id','topology','stage','batch_id','sampling_group','random_seed','group_seed','sampling_method','sampling_config_version','include_in_formal_stage4','run_status','spectre_status','ac_data_pass','op_data_pass','numeric_op_pass','diagnostics_retained','diagnostics_path') + tuple(FIELDS) + ('sampling_origin','group_row','batch_shuffle_seed','batch_assignment_seed','exploratory_group')
DATA_FILES = ('frequency.npy','ac_response.npz','parameters.csv','circuit_op.csv','mos_op.csv','validation.csv','response_metrics.csv','sampling_manifest.csv')
META_FILES = ('config.json','topology.json','sampling_plan.json','template.scs','mapping.il')
def atomic_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(path))
    fsync_dir(path.parent)


def fsync_dir(directory):
    # Linux native filesystems support this. HGFS may not expose directory fsync.
    # File fsync + same-filesystem rename are still mandatory; do not imply
    # power-loss durability for a host shared filesystem that cannot fsync dirs.
    fd=os.open(str(directory),os.O_RDONLY | getattr(os,'O_DIRECTORY',0))
    try:
        try: os.fsync(fd)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL,errno.ENOTSUP,errno.EBADF): raise
    finally: os.close(fd)


def commit_directory(source,target):
    if target.exists(): raise ValueError('Refusing to overwrite '+str(target))
    fsync_dir(source)
    source.rename(target)
    fsync_dir(target.parent)


def fsync_files(directory):
    for p in directory.iterdir():
        if p.is_file():
            with p.open('rb') as stream:
                os.fsync(stream.fileno())


def sid(index):
    return 'SD_4B_%06d' % index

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
        raise ValueError('Core CSV header mismatch')
    for k,v in core.CFG.items():
        if k not in ('seed','pilot_n','provenance') and s['config'].get(k) != v:
            raise ValueError('Fixed core config changed: '+k)
    if s['config']['seed'] != SEED or s['config']['pilot_n'] != COUNT:
        raise ValueError('Wrong stage count/seed')
    g = s['sampling']
    if (g['version'],g['stage_seed'],g['batch_size']) != ('v01',SEED,BATCH_SIZE):
        raise ValueError('Invalid sampling configuration')
    if tuple(x['name'] for x in g['groups']) != GROUPS or tuple(x['count'] for x in g['groups']) != GROUP_COUNTS:
        raise ValueError('Wrong sampling groups')
    specs = joint.parameter_specs(s['topology'])
    for k,step in [('w_finger_m',1e-8),('l_m',1e-9)]:
        if specs[k]['step'] != step: raise ValueError('Geometry step changed')
    if not np.array_equal(core.GRID,np.logspace(5,11,1201)): raise ValueError('Frequency grid changed')
    expected=((.3,2.7,30,216,100,600,50,2000,10,600,100,1500),
              (.8,2.2,30,90,100,200,500,1000,35,100,600,1500),
              (.3,2.7,30,60,100,160,300,1000,10,35,500,1500),
              (1.5,2.7,120,216,100,180,500,2000,10,600,100,700),
              (1.2,2.7,30,90,100,600,1000,2000,100,600,100,1500))
    for group, row in zip(g['groups'],expected):
        for j,(k,scale) in enumerate(zip(FIELDS,(1e-6,1e-9,1.,1.,1e-15,1e-6))):
            if any(not math.isclose(x,y*scale,rel_tol=1e-13) for x,y in zip(group['bounds'][k],row[2*j:2*j+2])):
                raise ValueError('Stage 4B configured range changed: '+group['name']+'/'+k)
    if tuple(tuple(x['batch_counts']) for x in g['groups'])!=QUOTAS: raise ValueError('Wrong batch quotas')
    for group in g['groups']:
        if set(group['bounds']) != set(FIELDS): raise ValueError('Wrong group variables')
        for k,(lo,hi) in group['bounds'].items():
            if not specs[k]['min'] <= lo < hi <= specs[k]['max']*(1+1e-14):
                raise ValueError('Group bounds outside global bounds: '+k)
    return s


def design_key(p):
    # Canonical geometry ticks; 15 significant digits for the continuous SI
    # fields (normalizes CSV float round-trip noise without coarse binning).
    vals=[float(p[k]) for k in FIELDS]
    if any(not math.isfinite(v) or v<=0 for v in vals): raise ValueError('Nonfinite/nonpositive historical parameter')
    return (str(round(vals[0]/1e-8)),str(round(vals[1]/1e-9)))+tuple(format(v,'.15g') for v in vals[2:])


def historical_designs():
    sources=[]; seen=set()
    def ingest(path, expected=None, hash_value=None):
        if hash_value is not None and core.digest(path)!=hash_value: raise ValueError('Historical parameter hash mismatch '+str(path))
        header, records=read_csv(path)
        if not set(tuple(FIELDS)+('sample_id',)).issubset(header): raise ValueError('Historical parameter schema mismatch '+str(path))
        if expected is not None and len(records)!=expected: raise ValueError('Historical sample count mismatch '+str(path))
        if len({r['sample_id'] for r in records})!=len(records): raise ValueError('Duplicate IDs within historical batch '+str(path))
        keys=[design_key(r) for r in records]; seen.update(keys)
        sources.append({'path':str(path.relative_to(PROJECT)), 'sha256':core.digest(path),'rows':len(records)})
    stage3=PROJECT/'dataset/setup/SD-CTLE'
    # Actual Stage 3A, 3B and pre-Stage4 supplement directories, never Test.
    for pattern,expected in [('joint500_v03_*',500),('stage3b_both_v03_*',445),('rl_cs_pre_stage4_v03_*',62)]:
        paths=sorted(stage3.glob(pattern+'/CTLE_Dataset/01_SD_CTLE/parameters.csv'))
        if not paths: raise ValueError('Missing historical '+pattern+' parameters.csv')
        for path in paths: ingest(path,expected)
    if (STAGE4A/'data').is_dir() and (STAGE4A/'summary.json').is_file():
        locations=[(STAGE4A,1000)]
    else:
        locations=[(STAGE4A/'_checkpoints'/('batch_'+b),500) for b in ('001','002')]
    ids=[]
    for loc,n in locations:
        s=core.load_json(loc/'summary.json')
        if s.get('integrity_verified') is not True or s.get('planned_count')!=n or s.get('stage')!='stage4a': raise ValueError('Stage4A publication/checkpoint not verified '+str(loc))
        for name,h in s['metadata_sha256'].items():
            if core.digest(STAGE4A/name)!=h: raise ValueError('Stage4A metadata hash mismatch '+name)
        path=loc/'data'/'parameters.csv'; ingest(path,n,s['data_sha256']['parameters.csv'])
        ids.extend(r['sample_id'] for r in read_csv(path)[1])
    if ids!=['SD_4A_%06d'%i for i in range(1,1001)]: raise ValueError('Stage4A coverage/order mismatch')
    return {'sources':sources,'canonicalization':'geometry ticks; continuous SI 15 significant digits', 'keys':[list(k) for k in sorted(seen)]}


def make_plan(topology, history=None):
    groups = spec()['sampling']['groups']
    history=historical_designs() if history is None else history
    old_keys={tuple(k) for k in history['keys']}
    seen, batches, info = set(old_keys), [[] for _ in BATCH_IDS], []
    for ordinal, group in enumerate(groups,1):
        n=group['count']; specs=copy.deepcopy(joint.parameter_specs(topology))
        for k,(lo,hi) in group['bounds'].items(): specs[k].update(min=lo,max=hi)
        # Rebuild a whole group's LHS only before simulation, never supplement rows.
        attempted=[]
        for retry in range(100):
            seed=100*SEED+ordinal+retry*1000000
            joint.check_settings(specs,n,seed,SCALES)
            u=joint.lhs(np.random.RandomState(seed),n,len(FIELDS))
            points=[joint.map_row(x,specs,SCALES) for x in u]
            # Geometry canonical ticks protect against float roundoff between groups.
            keys=[design_key(p) for p in points]
            duplicates=n-len(set(keys))+len(set(keys)&seen)
            attempted.append({'seed':seed,'duplicate_count':duplicates})
            if not duplicates: break
        else: raise ValueError('Unable to generate unique strict LHS')
        seen.update(keys)
        strata=np.floor(u*n).astype(int)
        if any(len(set(strata[:,j]))!=n for j in range(len(FIELDS))): raise ValueError('LHS strata failure')
        info.append(dict(group,group_seed=seed,attempts=attempted,strict_lhs=True))
        boundaries=np.cumsum(QUOTAS[ordinal-1])
        for i,(p,x) in enumerate(zip(points,u),1):
            batches[int(np.searchsorted(boundaries,i,side='left'))].append({'parameters':p,'normalized':x.tolist(),'sampling_group':group['name'],'group_seed':seed,'group_row':i,'origin':'initial_lhs' if retry==0 else 'regenerated_group_lhs'})
    rows=[]; shuffle_seeds=[]
    for b,items in enumerate(batches,1):
        if len(items)!=BATCH_SIZE: raise ValueError('Wrong batch size')
        bs=100*SEED+90+b; shuffle_seeds.append(bs)
        for j in np.random.RandomState(bs).permutation(len(items)):
            row=items[int(j)]; row.update(batch_id='%03d'%b,batch_shuffle_seed=bs)
            row['parameters']['sample_id']=sid(len(rows)+1); rows.append(row)
    if len(seen)-len(old_keys)!=COUNT: raise ValueError('Duplicate final designs')
    return {'mode':MODE,'stage':STAGE,'topology':'SD-CTLE','count':COUNT,'seed':SEED,'include_in_formal_stage4':True,'sampling_method':'lhs','sampling_config_version':'v01','sampling_scales':SCALES,'parameter_order':list(FIELDS),'groups':info,'batch_shuffle_seeds':shuffle_seeds,'rng':'numpy.RandomState(MT19937)','duplicate_count_after_quantization':0,'historical_duplicate_audit':history,'duplicate_count_against_history':0,'samples':rows}


def code_hashes():
    paths=[Path(__file__).resolve(),Path(core.__file__).resolve(),Path(joint.__file__).resolve(),SPEC_FILE,ROOT/'sd_ctle_stage4b.ocn',Path(core.__file__).resolve().with_name('sd_ctle_v03.json'),ROOT/'run_sd_ctle_stage4b.sh']
    return {p.name:core.digest(p) for p in paths}


def workdir(batch): return batch/'_work_tmp'

def metadata_hashes(batch): return {k:core.digest(batch/k) for k in META_FILES}

def verify_plan(batch):
    topology=core.load_json(batch/'topology.json'); plan=core.load_json(batch/'sampling_plan.json')
    if core.digest(batch/'config.json')!=topology['config_sha256'] or core.digest(batch/'template.scs')!=topology['template_sha256'] or core.digest(batch/'mapping.il')!=plan['mapping_sha256']:
        raise ValueError('Config/template/mapping hash mismatch')
    if plan['code_sha256']!=code_hashes(): raise ValueError('Script/config changed after plan was locked')
    if core.digest(batch/'topology.json')!=plan['topology_sha256']: raise ValueError('Topology hash mismatch')
    if any(plan.get(k)!=v for k,v in make_plan(topology,plan['historical_duplicate_audit']).items()): raise ValueError('Locked plan changed')
    if set(plan['input_sha256'])!={sid(i) for i in range(1,COUNT+1)}: raise ValueError('Input hash coverage mismatch')
    return plan,topology

def prepare():
    if OUT.exists():
        verify_plan(OUT)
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
    # Compare against the successfully published Stage 4 Test scientific settings.
    test_cfg=core.load_json(TEST/'config.json')
    test_topo=core.load_json(TEST/'topology.json')
    test_summary=core.load_json(TEST/'summary.json')
    if not test_summary.get('publication_verified') or test_summary.get('ac_valid_count')!=10:
        raise ValueError('Stage 4 Test must have a verified publication')
    if set(test_summary.get('data_sha256',{}))!=set(DATA_FILES) or any(core.digest(TEST/'data'/k)!=h for k,h in test_summary['data_sha256'].items()):
        raise ValueError('Stage 4 Test data hash mismatch')
    if core.digest(TEST/'template.scs')!=test_topo['template_sha256'] or test_topo['template_sha256']!=old_topo['template_sha256'] or core.digest(TEST/'config.json')!=test_topo['config_sha256']:
        raise ValueError('Test template/config differs from verified history')
    for k,v in cfg.items():
        if k not in ('seed','pilot_n','provenance') and test_cfg.get(k)!=v: raise ValueError('Test config mismatch: '+k)
    if len(test_topo['devices'])!=len(topology['devices']): raise ValueError('Test MOS count mismatch')
    if test_cfg['provenance']['resolved_model_files']!=includes: raise ValueError('Test model includes changed')
    for k in ('ports','nodes','sources','response_definition','region_mapping','variant_id'):
        if test_topo[k]!=topology[k]: raise ValueError('Test mapping mismatch: '+k)
    for old,new in zip(test_topo['devices'],topology['devices']):
        if any(old.get(k)!=new.get(k) for k in ('name','role','expected_region','d','g','s','b')): raise ValueError('Test MOS mapping mismatch')
        new['op_path']=old.get('op_path')
    a_cfg=core.load_json(STAGE4A/'config.json'); a_top=core.load_json(STAGE4A/'topology.json')
    a_plan=core.load_json(STAGE4A/'sampling_plan.json')
    for name in ('sd_ctle_five.py','sd_ctle_joint.py','sd_ctle_v03.json'):
        if core.digest(ROOT/name)!=a_plan['code_sha256'][name]:
            raise ValueError('Existing dependency differs from actual Stage4A: '+name+'; restore the verified version before running')
    if core.digest(STAGE4A/'config.json')!=a_top['config_sha256'] or core.digest(STAGE4A/'template.scs')!=a_top['template_sha256'] or a_top['template_sha256']!=old_topo['template_sha256']:
        raise ValueError('Stage4A template/config hash mismatch')
    for k,v in cfg.items():
        if k not in ('seed','pilot_n','provenance') and a_cfg.get(k)!=v: raise ValueError('Stage4A fixed setting mismatch '+k)
    for k in ('ports','nodes','sources','response_definition','region_mapping','variant_id','devices'):
        if a_top[k]!=topology[k]: raise ValueError('Stage4A mapping mismatch '+k)
    if a_cfg['provenance']['resolved_model_files']!=includes: raise ValueError('Stage4A model includes changed')
    plan = make_plan(topology)
    rendered = [core.render(lines, names, row['parameters'], topology) for row in plan['samples']]
    version = subprocess.run(['spectre', '-W'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             universal_newlines=True, env=core.cadence_env())
    if version.returncode:
        raise ValueError('Spectre version check failed: ' + version.stdout)
    cfg['provenance'] = {'spectre_version': version.stdout.strip(), 'extraction_backend': 'OCEAN',
                         'resolved_model_files': includes, 'effective_options': None}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.stage4b_prepare_', dir=str(OUT.parent)))
    try:
        work = workdir(staging)
        work.mkdir()
        shutil.copyfile(str(source), str(staging / 'template.scs'))
        topology['template_sha256'] = core.digest(staging / 'template.scs')
        cfg['sampling'] = s['sampling']
        atomic_json(staging / 'config.json', cfg)
        topology['config_sha256'] = core.digest(staging / 'config.json')
        atomic_json(staging / 'topology.json', topology)
        (staging / 'mapping.il').write_text(core.ocean_mapping_text(topology) +
            'ctleSweepMode="%s"\nctleSweepCount=%d\n' % (MODE, COUNT), encoding='utf-8')
        plan['topology_sha256'] = core.digest(staging / 'topology.json')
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
        fsync_files(staging)
        for d in work.iterdir(): fsync_files(d); fsync_dir(d)
        fsync_dir(work)
        commit_directory(staging,OUT)
    except BaseException:
        # Only unpublished preparation files, never historical or simulated data.
        shutil.rmtree(str(staging), ignore_errors=True)
        raise
    return OUT


def checked_directory(batch, index):
    if not 1 <= index <= COUNT:
        raise ValueError('Sample index outside 1..4000')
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
        return {'pid': pid, 'start_ticks': tail[19], 'state': tail[0], 'pgrp': int(tail[2]), 'session': int(tail[3]), 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    except (OSError, IndexError):
        return None


def simulate(batch, index):
    if (batch / 'summary.json').exists():
        raise ValueError('Already published')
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
        if now and now['boot_id']==previous.get('boot_id') and now['start_ticks'] == previous['start_ticks'] and now['state'] != 'Z':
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
        m['post_peak_3db_status'] = 'invalid_ac'
        return m
    f = core.GRID
    # Do not change H. dB of exact zero is undefined for CSV purposes;
    # retain the complex response, but leave the affected derived field blank.
    mag = np.abs(response)
    if not np.any(mag > 0):
        m['peak_location'] = 'undefined_zero_response'
        m['post_peak_3db_status'] = 'undefined_zero_response'
        return m
    db = np.full(len(f), -np.inf, dtype=np.float64)
    positive = mag > 0
    db[positive] = 20. * np.log10(mag[positive])
    i = int(np.argmax(db))
    peak = float(db[i])
    lf = float(db[0]) if positive[0] else None
    m.update(lf_gain_db=lf, peak_gain_db=peak, peaking_db=peak-lf if lf is not None else None,
             peak_frequency_hz=float(f[i]), peak_location='lower_boundary' if i == 0 else
             'upper_boundary' if i == len(f)-1 else 'interior')
    if i == len(f)-1:
        m['post_peak_3db_status'] = 'peak_at_upper_boundary'
    else:
        m['post_peak_3db_status'] = 'not_reached_by_100ghz'
        for j in range(i+1, len(f)):
            if db[j] <= peak - 3.:
                if not np.isfinite(db[j]):
                    m['post_peak_3db_status'] = 'crossing_bracket_zero_magnitude'
                else:
                    t = (peak-3.-db[j-1])/(db[j]-db[j-1])
                    m['post_peak_3db_frequency_hz'] = float(np.exp(np.log(f[j-1])+t*(np.log(f[j])-np.log(f[j-1]))))
                    m['post_peak_3db_status'] = 'crossed'
                break
    for ghz in (10, 25, 40, 50):
        target=ghz*1e9
        j=int(np.searchsorted(f,target))
        if j<len(f) and math.isclose(float(f[j]),target,rel_tol=1e-13): v=float(db[j])
        elif j>0 and math.isclose(float(f[j-1]),target,rel_tol=1e-13): v=float(db[j-1])
        elif j==0 or j==len(f) or not (positive[j-1] and positive[j]): v=float('nan')
        else: v=float(np.interp(np.log(target),np.log(f[j-1:j+1]),db[j-1:j+1]))
        m['gain_%dghz_db' % ghz] = v if math.isfinite(v) else None
    return m


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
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


def lock_path():
    # Retain the existing batch lock; PSF remains on HGFS as in CTLE-RC/Path.
    directory = Path(tempfile.gettempdir()) / ('ctle_stage4_locks_%d' % os.getuid())
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
        raise ValueError('Unsafe local lock directory')
    key = hashlib.sha256(str(OUT.resolve()).encode('utf-8')).hexdigest()
    return directory / (key + '.lock')



def rows_for(plan, batch_id=None):
    if batch_id is None: return plan['samples']
    if batch_id not in BATCH_IDS: raise ValueError('Invalid batch ID')
    return [r for r in plan['samples'] if r['batch_id']==batch_id]


def schemas():
    s={k:v.split(',') for k,v in core.SPEC['headers'].items()}
    s['validation'].append('numeric_op_pass')
    s.update(response_metrics=list(METRIC_FIELDS),sampling_manifest=list(MANIFEST_FIELDS))
    return s


def boolean(x): return str(bool(x)).lower()


def dc_status(v):
    states=[v.get(k,'unknown') for k in OP_CHECKS+('region_pass',)]
    if 'MODEL_RANGE' in (v.get('failure_reason') or '') or 'fail' in states: return 'fail'
    return 'pass' if all(x=='pass' for x in states) else 'unknown'


def verify_data(data, rows, topology, expected=None, expected_ac=None):
    if set(p.name for p in data.iterdir())!=set(DATA_FILES): raise ValueError('Unexpected data directory contents')
    ids=[r['parameters']['sample_id'] for r in rows]
    if len(set(ids))!=len(ids): raise ValueError('Duplicate sample IDs')
    loaded={}
    for name,fields in schemas().items():
        actual,records=read_csv(data/(name+'.csv'))
        if actual!=fields or any(None in r or any(v is None for v in r.values()) for r in records): raise ValueError('CSV schema/width: '+name)
        loaded[name]=records
        if expected is not None:
            want=[{k:'' if v is None else str(v) for k,v in r.items()} for r in expected[name]]
            if records!=want: raise ValueError('CSV roundtrip: '+name)
        if name=='mos_op':
            if [(r['sample_id'],r['device_name']) for r in records]!=[(i,d['name']) for i in ids for d in topology['devices']]: raise ValueError('MOS identities/order')
        elif [r['sample_id'] for r in records]!=ids: raise ValueError('CSV IDs/order: '+name)
    for r,p,m,v,metric in zip(rows,loaded['parameters'],loaded['sampling_manifest'],loaded['validation'],loaded['response_metrics']):
        if any(float(p[k])!=r['parameters'][k] or float(m[k])!=r['parameters'][k] for k in FIELDS): raise ValueError('Parameter mismatch')
        if (m['topology'],m['stage'],m['batch_id'],m['sampling_group'],m['random_seed'],m['group_seed'],m['sampling_method'],m['sampling_config_version'],m['include_in_formal_stage4'],m['group_row'],m['batch_shuffle_seed'],m['sampling_origin']) != ('SD-CTLE',STAGE,r['batch_id'],r['sampling_group'],str(SEED),str(r['group_seed']),'lhs','v01','true',str(r['group_row']),str(r['batch_shuffle_seed']),r['origin']): raise ValueError('Manifest metadata mismatch')
        if m['batch_assignment_seed']!=str(r['batch_shuffle_seed']) or m['exploratory_group']!=boolean(r['sampling_group']=='high_frequency_long_channel'): raise ValueError('Manifest extra fields mismatch')
        if any(m[k]!=v[k] for k in ('run_status','ac_data_pass','op_data_pass','numeric_op_pass')) or metric['ac_data_pass']!=v['ac_data_pass'] or v['numeric_op_pass']!=boolean(numeric_op_ok(v)) or v['dc_operating_valid']!=dc_status(v): raise ValueError('Validation/manifest mismatch')
        for k in OP_CHECKS+('region_pass','ac_data_pass','ac_success','frequency_grid_pass','dc_operating_valid'):
            if v[k] not in ('pass','fail','unknown'): raise ValueError('Invalid state: '+k)
        if m['diagnostics_retained'] not in ('true','false') or m['diagnostics_path']!=('diagnostics/'+p['sample_id'] if m['diagnostics_retained']=='true' else ''): raise ValueError('Invalid diagnostic manifest')
        if run_failed(v) and m['diagnostics_retained']!='true': raise ValueError('Failure missing diagnostic record')
    f=np.load(str(data/'frequency.npy'),allow_pickle=False)
    if f.dtype!=np.float64 or not np.array_equal(f,core.GRID): raise ValueError('Frequency mismatch')
    ac_ids=[v['sample_id'] for v in loaded['validation'] if v['ac_data_pass']=='pass']
    with np.load(str(data/'ac_response.npz'),allow_pickle=False) as z:
        if set(z.files)!={'sample_ids','H_real','H_imag'} or z['sample_ids'].dtype.kind!='U' or z['sample_ids'].shape!=(len(ac_ids),) or z['sample_ids'].tolist()!=ac_ids: raise ValueError('NPZ membership/IDs')
        for k in ('H_real','H_imag'):
            if z[k].dtype!=np.float64 or z[k].shape!=(len(ac_ids),1201) or not np.isfinite(z[k]).all(): raise ValueError('Invalid NPZ '+k)
        a=z['H_real']+1j*z['H_imag']
        if expected_ac is not None and (not np.array_equal(z['H_real'],expected_ac.real) or not np.array_equal(z['H_imag'],expected_ac.imag)): raise ValueError('NPZ roundtrip mismatch')
    by_id=dict(zip(ac_ids,a))
    for record in loaded['response_metrics']:
        want=response_metrics(record['sample_id'],by_id.get(record['sample_id']))
        for k,v in want.items():
            got=record[k]
            if isinstance(v,float):
                if not got or not math.isclose(float(got),v,rel_tol=1e-12,abs_tol=1e-12): raise ValueError('Metric mismatch '+k)
            elif got!=('' if v is None else str(v)): raise ValueError('Metric mismatch '+k)
    return loaded,a


def summary_counts(rows, tables):
    v=tables['validation']; m=tables['sampling_manifest']
    return {'planned_count':len(rows),'attempted_count':len(v),'spectre_completed_count':sum(r['spectre_status']=='completed' for r in m),'completed_count':sum(r['run_status']=='completed' for r in v),'ac_valid_count':sum(r['ac_data_pass']=='pass' for r in v),'ac_invalid_count':sum(r['ac_data_pass']!='pass' for r in v),'op_data_complete_count':sum(r['op_data_pass']=='pass' for r in v),'numeric_op_pass_count':sum(numeric_op_ok(r) for r in v),'numeric_op_not_pass_count':sum(not numeric_op_ok(r) for r in v),'ac_and_numeric_op_pass_count':sum(r['ac_data_pass']=='pass' and numeric_op_ok(r) for r in v),'failed_count':sum(run_failed(r) for r in v)}


def group_counts(rows,tables):
    v={r['sample_id']:r for r in tables['validation']}
    out={}
    for g in GROUPS:
        planned=[r['parameters']['sample_id'] for r in rows if r['sampling_group']==g]; actual=[v[i] for i in planned if i in v]
        out[g]={'planned_count':len(planned),'attempted_count':len(actual),'ac_valid_count':sum(r['ac_data_pass']=='pass' for r in actual),'numeric_op_pass_count':sum(numeric_op_ok(r) for r in actual)}
    return out


def make_summary(batch, data, rows, tables):
    return dict(summary_counts(rows,tables),topology='SD-CTLE',stage=STAGE,schema_version='0.3',sampling_config_version='v01',random_seed=SEED,include_in_formal_stage4=True,duplicate_count_after_quantization=0,frequency_points=1201,integrity_verified=True,cleanup_status='pending',sampling_group_counts=group_counts(rows,tables),data_sha256={k:core.digest(data/k) for k in DATA_FILES},metadata_sha256=metadata_hashes(batch),diagnostic_sample_ids=[r['sample_id'] for r in tables['sampling_manifest'] if r['diagnostics_retained']=='true'],failed_definition='Non-completed run, invalid AC, incomplete OP extraction, or MODEL_RANGE; numeric OP noncompliance alone is not execution failure.')


def checkpoint(batch,b): return batch/'_checkpoints'/('batch_'+b)


def verify_publication(batch, location, rows, topology):
    summary=core.load_json(location/'summary.json')
    if summary.get('integrity_verified') is not True or summary['metadata_sha256']!=metadata_hashes(batch): raise ValueError('Metadata/integrity mismatch')
    data=location/'data'
    if summary['data_sha256']!={k:core.digest(data/k) for k in DATA_FILES}: raise ValueError('Data SHA-256 mismatch')
    tables,a=verify_data(data,rows,topology)
    want=make_summary(batch,data,rows,tables)
    if any(summary.get(k)!=v for k,v in want.items() if k!='cleanup_status'): raise ValueError('Summary count/metadata mismatch')
    return summary,tables,a


def write_data(data,tables,ac_ids,a):
    data.mkdir()
    for k,fields in schemas().items(): write_csv(data/(k+'.csv'),tables[k],fields)
    np.save(str(data/'frequency.npy'),core.GRID,allow_pickle=False)
    a=np.asarray(a,dtype=np.complex128).reshape(len(ac_ids),len(core.GRID))
    np.savez_compressed(str(data/'ac_response.npz'),sample_ids=np.asarray(ac_ids,dtype=str),H_real=a.real,H_imag=a.imag)
    fsync_files(data)
    return a


def collect_batch(batch,b):
    plan,topology=verify_plan(batch); rows=rows_for(plan,b)
    target=checkpoint(batch,b)
    if target.exists(): verify_publication(batch,target,rows,topology); return 0
    tables={k:[] for k in schemas()}; ac_ids=[]; responses=[]
    for r in rows:
        p=r['parameters']; sample_id=p['sample_id']; index=int(sample_id.rsplit('_',1)[1]); d=checked_directory(batch,index)
        execution=core.load_json(d/'execution.json')
        if execution.get('status') not in ('completed','sim_error','timeout') or not isinstance(execution.get('seconds'),(float,int)) or not math.isfinite(execution['seconds']): raise ValueError('Invalid execution record '+sample_id)
        if (d/'psf').is_dir() and not (d/'extraction_done.json').exists(): raise ValueError('Missing extraction record '+sample_id)
        try:
            point,mos,circuit,v,h=core.collect(d,topology)
        except (ValueError,UnicodeError,OverflowError) as exc:
            # Malformed DC text: retain original PSF/TSV. Reuse the same core
            # collector on a temporary view with only parseable DC records.
            # Unexpected repeated/core errors stop the batch without deletion.
            view=d/('collection_recovery_'+uuid.uuid4().hex); view.mkdir()
            for name in ('parameters.json','execution.json','console.log','spectre.log','ac.tsv','extraction.log'):
                if (d/name).is_file(): shutil.copyfile(str(d/name),str(view/name))
            clean=[]
            if (d/'dc.tsv').exists():
                for line in (d/'dc.tsv').read_text(encoding='utf-8',errors='replace').splitlines():
                    parts=line.split('\t')
                    if len(parts)!=2: continue
                    k,x=parts
                    try:
                        if k.endswith('.path') or math.isfinite(float(x)): clean.append(line)
                    except ValueError: continue
            (view/'dc.tsv').write_text('\n'.join(clean)+'\n',encoding='utf-8')
            with (view/'extraction.log').open('a',encoding='utf-8') as f: f.write('DC_EXTRACT_ERROR\tMalformed extraction: '+repr(exc).replace('\n',' ')+'\n')
            point,mos,circuit,v,h=core.collect(view,topology)
        if point!=p or circuit['sample_id']!=sample_id or v['sample_id']!=sample_id: raise ValueError('Core sample mismatch')
        if [(x['sample_id'],x['device_name']) for x in mos]!=[(sample_id,x['name']) for x in topology['devices']]: raise ValueError('MOS identity mismatch')
        for dev,record in zip(topology['devices'],mos):
            if record['op_path'] and dev.get('op_path') not in (None,record['op_path']): raise ValueError('OP hierarchy mismatch: '+sample_id)
        if (h is not None)!=(v['ac_data_pass']=='pass'): raise ValueError('AC validation mismatch')
        if h is not None:
            if h.shape!=core.GRID.shape or not np.isfinite(h).all(): raise ValueError('Invalid AC values')
            ac_ids.append(sample_id); responses.append(h)
        v['dc_operating_valid']=dc_status(v)
        if v['dc_operating_valid']!='pass': v['final_valid']='false'
        v['numeric_op_pass']=boolean(numeric_op_ok(v))
        log=d/'extraction.log'
        preserve=run_failed(v) or (log.exists() and log.stat().st_size>0) or any(d.glob('collection_recovery_*')) or any(d.glob('previous_extraction_*')) or any((batch/'diagnostics/interrupted_attempts').glob(sample_id+'_*'))
        for k,records in [('parameters',[point]),('mos_op',mos),('circuit_op',[circuit]),('validation',[v])]: tables[k].extend(records)
        tables['response_metrics'].append(response_metrics(sample_id,h))
        tables['sampling_manifest'].append(dict(p,topology='SD-CTLE',stage=STAGE,batch_id=b,sampling_group=r['sampling_group'],random_seed=SEED,group_seed=r['group_seed'],sampling_method='lhs',sampling_config_version='v01',include_in_formal_stage4='true',run_status=v['run_status'],spectre_status=execution['status'],ac_data_pass=v['ac_data_pass'],op_data_pass=v['op_data_pass'],numeric_op_pass=v['numeric_op_pass'],diagnostics_retained=boolean(preserve),diagnostics_path='diagnostics/'+sample_id if preserve else '',sampling_origin=r['origin'],group_row=r['group_row'],batch_shuffle_seed=r['batch_shuffle_seed'],batch_assignment_seed=r['batch_shuffle_seed'],exploratory_group=boolean(r['sampling_group']=='high_frequency_long_channel')))
        print('%s %s AC=%s numericOP=%s'%(sample_id,v['run_status'],v['ac_data_pass'],v['numeric_op_pass']),flush=True)
    target.parent.mkdir(exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='.batch_'+b+'_publish_',dir=str(target.parent)))
    a=write_data(staging/'data',tables,ac_ids,responses)
    verify_data(staging/'data',rows,topology,tables,a)
    summary=make_summary(batch,staging/'data',rows,tables); summary['batch_id']=b
    atomic_json(staging/'summary.json',summary); verify_publication(batch,staging,rows,topology)
    if target.exists(): raise ValueError('Checkpoint already exists; no overwrite')
    fsync_dir(staging/'data')
    commit_directory(staging,target)
    verify_publication(batch,target,rows,topology)
    print('Checkpoint '+b+' verified; cleanup only after OCEAN exits.',flush=True)
    return 0  # individual failed designs are valid records, not orchestration errors


def assert_no_active_ocean(batch, wait_seconds=120):
    marker=batch/'_ocean_active.json'
    if not marker.exists(): return
    old=core.load_json(marker)
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if old.get('boot_id')!=boot:
        # Stage4B creates boot-aware markers. No legacy marker is expected.
        if not old.get('boot_id'): raise ValueError('Unknown OCEAN marker boot identity; inspect manually')
        marker.unlink(); return
    deadline=time.monotonic()+wait_seconds
    announced=False
    while True:
        active=[]
        now=linux_process_identity(old['pid'])
        if now and now['start_ticks']==old['start_ticks'] and now['state']!='Z': active.append(now['pid'])
        # Dedicated session: include children even if launcher has returned.
        if old.get('session')==old['pid'] and not (now and now['start_ticks']!=old['start_ticks']):
            for proc in Path('/proc').iterdir():
                if not proc.name.isdigit(): continue
                child=linux_process_identity(int(proc.name))
                if child and child['session']==old['pid'] and child['state']!='Z': active.append(child['pid'])
        if not active:
            marker.unlink(); return
        if time.monotonic()>=deadline: raise ValueError('Cadence session still active (PIDs %s); raw data retained; rerun cleanup/run after exit'%sorted(set(active)))
        if not announced:
            print('Waiting for Cadence session to exit before cleanup: %s'%sorted(set(active)),flush=True); announced=True
        time.sleep(1)


def cleanup_batch(batch,b):
    assert_no_active_ocean(batch)
    plan,topology=verify_plan(batch); rows=rows_for(plan,b); target=checkpoint(batch,b)
    summary,_,_=verify_publication(batch,target,rows,topology)
    if summary.get('batch_id')!=b: raise ValueError('Checkpoint batch mismatch')
    keep=set(summary['diagnostic_sample_ids']); work=workdir(batch); diag=batch/'diagnostics'
    if summary['cleanup_status']=='complete' and all(not (work/r['parameters']['sample_id']).exists() for r in rows) and all((diag/i).is_dir() for i in keep): return
    if work.is_symlink() or diag.is_symlink(): raise ValueError('Unsafe work/diagnostic directory')
    try:
        # No raw directory may be moved or deleted while its simulator lives.
        for r in rows:
            marker=work/r['parameters']['sample_id']/'running.json'
            if marker.exists():
                old=core.load_json(marker); now=linux_process_identity(old['pid'])
                if now and now['boot_id']==old.get('boot_id') and now['start_ticks']==old['start_ticks'] and now['state']!='Z': raise ValueError('Spectre still running: '+str(marker))
        # Move all diagnostic samples before deleting any ordinary raw files.
        for i in sorted(keep):
            src=work/i; dst=diag/i
            if src.is_symlink() or dst.is_symlink(): raise ValueError('Unsafe diagnostic path')
            if src.exists():
                if dst.exists(): raise ValueError('Diagnostic collision '+i)
                diag.mkdir(exist_ok=True); src.rename(dst)
            elif not dst.is_dir(): raise ValueError('Missing diagnostic '+i)
        for r in rows:
            i=r['parameters']['sample_id']; d=work/i
            if i not in keep and d.exists():
                if d.is_symlink(): raise ValueError('Unsafe sample path')
                marker=d/'running.json'
                if marker.exists():
                    old=core.load_json(marker); now=linux_process_identity(old['pid'])
                    if now and now['boot_id']==old.get('boot_id') and now['start_ticks']==old['start_ticks'] and now['state']!='Z': raise ValueError('Spectre still running: '+i)
                remove_tree_retry(d)
        verify_publication(batch,target,rows,topology)
        summary.update(cleanup_status='complete'); summary.pop('cleanup_error',None)
        atomic_json(target/'summary.json',summary)
    except (OSError,ValueError) as exc:
        summary.update(cleanup_status='pending',cleanup_error=str(exc)); atomic_json(target/'summary.json',summary); raise
    print('Batch '+b+' cleanup complete.',flush=True)


def verify_final(batch):
    plan,topology=verify_plan(batch)
    summary,tables,a=verify_publication(batch,batch,plan['samples'],topology)
    if len(summary.get('batch_summaries',[]))!=len(BATCH_IDS): raise ValueError('Missing batch summaries')
    for b,s in zip(BATCH_IDS,summary['batch_summaries']):
        rows=rows_for(plan,b); ids={r['parameters']['sample_id'] for r in rows}
        sub={k:[r for r in records if r['sample_id'] in ids] for k,records in tables.items()}
        if s.get('batch_id')!=b or any(s.get(k)!=v for k,v in summary_counts(rows,sub).items()) or s.get('sampling_group_counts')!=group_counts(rows,sub): raise ValueError('Batch summary mismatch')
    if summary['cleanup_status']=='complete':
        if workdir(batch).exists() or (batch/'_checkpoints').exists(): raise ValueError('Unexpected remaining temporary directories')
        for i in summary['diagnostic_sample_ids']:
            if not (batch/'diagnostics'/i).is_dir(): raise ValueError('Missing diagnostic '+i)
    return summary


def merge(batch):
    # Read-only with respect to raw PSF: all eight verified checkpoints suffice.
    # Publication must not be blocked by pending raw-file cleanup.
    if (batch/'summary.json').exists(): return verify_final(batch)
    plan,topology=verify_plan(batch); tables={k:[] for k in schemas()}; arrays=[]; bs=[]
    for b in BATCH_IDS:
        s,t,a=verify_publication(batch,checkpoint(batch,b),rows_for(plan,b),topology)
        bs.append(s)
        for k in tables: tables[k].extend(t[k])
        arrays.append(a)
    a=np.concatenate(arrays,axis=0); ids=[r['sample_id'] for r in tables['validation'] if r['ac_data_pass']=='pass']
    data=batch/'data'
    if data.exists():
        verify_data(data,plan['samples'],topology,tables,a)
    else:
        staging=Path(tempfile.mkdtemp(prefix='.final_publish_',dir=str(batch/'_checkpoints')))
        a=write_data(staging/'data',tables,ids,a)
        verify_data(staging/'data',plan['samples'],topology,tables,a)
        commit_directory(staging/'data',data)
    verify_data(data,plan['samples'],topology,tables,a)
    summary=make_summary(batch,data,plan['samples'],tables)
    # Only embed statistics/hashes, never duplicate batch data directories.
    summary['batch_summaries']=bs
    atomic_json(batch/'summary.json',summary)
    verify_final(batch)
    print('FINAL data/ verified for all %d samples; raw cleanup is independent.'%COUNT,flush=True)
    return summary


def cleanup_final(batch):
    summary=verify_final(batch)
    if summary['cleanup_status']=='complete': return summary
    try:
        assert_no_active_ocean(batch)
        # Once all raw files are verified cleaned, checkpoint deletion can be
        # resumed even if rmtree was interrupted halfway through a checkpoint.
        if not summary.get('checkpoint_cleanup_started'):
            if not all_committed(batch): raise ValueError('Missing reliable checkpoint before raw cleanup')
            for b in BATCH_IDS:
                cleanup_batch(batch,b)
            summary['batch_summaries']=[core.load_json(checkpoint(batch,b)/'summary.json') for b in BATCH_IDS]
            for i in summary['diagnostic_sample_ids']:
                if not (batch/'diagnostics'/i).is_dir(): raise ValueError('Missing diagnostic '+i)
            if workdir(batch).exists() and any(workdir(batch).iterdir()): raise ValueError('Unexpected raw files left')
            verify_final(batch)
            summary['checkpoint_cleanup_started']=True
            atomic_json(batch/'summary.json',summary)
        for i in summary['diagnostic_sample_ids']:
            if not (batch/'diagnostics'/i).is_dir(): raise ValueError('Missing diagnostic '+i)
        work=workdir(batch)
        if work.exists():
            if work.is_symlink() or any(work.iterdir()): raise ValueError('Unexpected raw files left; refusing final cleanup')
            work.rmdir()
        cp=batch/'_checkpoints'
        if cp.exists():
            if cp.is_symlink(): raise ValueError('Unsafe checkpoint path')
            remove_tree_retry(cp)
        summary.update(cleanup_status='complete'); summary.pop('cleanup_error',None)
        atomic_json(batch/'summary.json',summary)
    except (OSError,ValueError) as exc:
        summary.update(cleanup_status='pending',cleanup_error=str(exc)); atomic_json(batch/'summary.json',summary); raise
    return verify_final(batch)


def verify_models(batch):
    cfg=core.load_json(batch/'config.json')
    for item in cfg['provenance']['resolved_model_files']:
        if core.digest(Path(item['path']))!=item['sha256']: raise ValueError('Model file changed: '+item['path'])


def run_ocean(batch,b,lock):
    assert_no_active_ocean(batch); verify_models(batch)
    # Keep the parent lock across all eight OCEAN processes and cleanup phases.
    env=core.cadence_env(); env['CTLE_SD4B_BATCH']=b; env['CTLE_SD4B_ROOT']=str(batch)
    process=subprocess.Popen(['ocean','-nograph','-restore','script/sd_ctle_stage4b.ocn'],cwd=str(PROJECT),env=env,start_new_session=True,pass_fds=(lock.fileno(),))
    try:
        identity=linux_process_identity(process.pid)
        if identity is None: raise ValueError('Cannot identify OCEAN process')
        identity['batch_id']=b
        atomic_json(batch/'_ocean_active.json',identity)
        rc=process.wait()
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)
            try: process.wait(timeout=15)
            except subprocess.TimeoutExpired: os.killpg(process.pid,signal.SIGKILL); process.wait()
        raise
    if not checkpoint(batch,b).exists(): raise ValueError('OCEAN exited %d without checkpoint %s; rerun same launcher to resume'%(rc,b))
    if rc!=0:
        # The checkpoint may have committed before a wrapper failed to exit.
        # Do not drop verified data, but still require process exit before cleanup.
        plan,topology=verify_plan(batch)
        verify_publication(batch,checkpoint(batch,b),rows_for(plan,b),topology)
        print('WARNING: OCEAN exited %d after checkpoint %s committed; verified data retained'%(rc,b),flush=True)


def all_committed(batch):
    return all(checkpoint(batch,b).is_dir() for b in BATCH_IDS)


def finalize_only():
    if not OUT.exists(): raise ValueError('No Stage 4B batch')
    if not (OUT/'summary.json').exists():
        if not all_committed(OUT): raise ValueError('Not all eight checkpoints committed; run to resume')
        merge(OUT)
    print(json.dumps(verify_final(OUT),indent=2)); return 0


def run(lock):
    batch=prepare()
    if (batch/'summary.json').exists() or all_committed(batch):
        merge(batch); print(json.dumps(cleanup_final(batch),indent=2),flush=True); return 0
    assert_no_active_ocean(batch)
    for b in BATCH_IDS:
        if not checkpoint(batch,b).exists(): run_ocean(batch,b,lock)
        if all_committed(batch):
            merge(batch)  # publish before last cleanup, even if it later fails
            print(json.dumps(cleanup_final(batch),indent=2),flush=True); return 0
        cleanup_batch(batch,b)
    raise ValueError('Unexpected incomplete batch sequence')


def cleanup_only():
    if not OUT.exists(): raise ValueError('No Stage 4B batch')
    if (OUT/'summary.json').exists() or all_committed(OUT):
        merge(OUT); print(json.dumps(cleanup_final(OUT),indent=2)); return 0
    assert_no_active_ocean(OUT)
    for b in BATCH_IDS:
        if checkpoint(OUT,b).exists(): cleanup_batch(OUT,b)
    return 0


def status():
    if not OUT.exists(): print('Not started'); return 0
    plan,topology=verify_plan(OUT)
    if (OUT/'summary.json').exists(): print(json.dumps(verify_final(OUT),indent=2)); return 0
    report={'stage':STAGE,'planned_count':COUNT,'batches':{}}
    for b in BATCH_IDS:
        rows=rows_for(plan,b); target=checkpoint(OUT,b)
        if target.exists(): report['batches'][b]=verify_publication(OUT,target,rows,topology)[0]
        else:
            dirs=[workdir(OUT)/r['parameters']['sample_id'] for r in rows]
            report['batches'][b]={'planned_count':len(rows),'execution_records':sum((d/'execution.json').exists() for d in dirs),'extraction_records':sum((d/'extraction_done.json').exists() for d in dirs),'checkpoint_committed':False}
    print(json.dumps(report,indent=2)); return 0


def internal_batch():
    b=os.environ.get('CTLE_SD4B_BATCH')
    if b not in BATCH_IDS or os.environ.get('CTLE_SD4B_ROOT')!=str(OUT): raise ValueError('Use run_sd_ctle_stage4b.sh; OCEAN worker is internal')
    marker_path=OUT/'_ocean_active.json'
    for _ in range(50):
        if marker_path.is_file(): break
        time.sleep(.1)
    marker=core.load_json(marker_path)
    if marker.get('batch_id')!=b: raise ValueError('Managed OCEAN batch mismatch')
    now=linux_process_identity(marker['pid'])
    if not now or now['start_ticks']!=marker['start_ticks'] or now['state']=='Z': raise ValueError('No live managed OCEAN worker')
    return b


def main():
    args=sys.argv[1:]
    if args==['plan']:
        print(json.dumps(make_plan(spec()['topology']),indent=2,allow_nan=False)); return 0
    if args==['status']: return status()
    if args==['verify']:
        print(json.dumps(verify_final(OUT),indent=2)); return 0
    if args in (['run'],['cleanup'],['finalize']):
        with lock_path().open('a+') as lock:
            try: fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in (errno.EACCES,errno.EAGAIN): raise ValueError('Stage 4B already running; no concurrent writes')
                raise
            return run(lock) if args==['run'] else finalize_only() if args==['finalize'] else cleanup_only()
    b=internal_batch()
    if any(not checkpoint(OUT,prior).exists() for prior in BATCH_IDS[:int(b)-1]): raise ValueError('Earlier batch not committed')
    if args==['finish']: return collect_batch(OUT,b)
    if len(args)>=2 and args[0] in ('simulate','needs_extract','mark_extract'):
        index=int(args[1]); first=(int(b)-1)*BATCH_SIZE+1
        if not first<=index<first+BATCH_SIZE or checkpoint(OUT,b).exists(): raise ValueError('Worker sample outside current uncommitted batch')
        if args[0]=='simulate' and len(args)==2: return simulate(OUT,index)
        if args[0]=='needs_extract' and len(args)==2: return needs_extract(OUT,index)
        if args[0]=='mark_extract' and len(args)==3 and args[2] in ('0','1'): return mark_extract(OUT,index,args[2]=='1')
    raise ValueError('Usage: run | plan | status | verify | cleanup | finalize')


if __name__=='__main__':
    # Convert termination into a Python exception so the OCEAN child is reaped.
    def interrupted(signum,frame): raise KeyboardInterrupt('Signal %d'%signum)
    signal.signal(signal.SIGTERM,interrupted)
    try: sys.exit(main())
    except KeyboardInterrupt:
        print('Interrupted; existing plans/checkpoints/raw records retained.',file=sys.stderr); sys.exit(130)
    except (ValueError,OSError,KeyError,RuntimeError) as e:
        print('SD-CTLE Stage 4B: '+str(e),file=sys.stderr); sys.exit(2)
