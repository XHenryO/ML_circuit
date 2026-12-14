"""CTLE-Path formal Stage 4B. Python >=3.6, NumPy, original v0.3 helper.
Run through ctle_path_stage4b.sh; do not run internal OCEAN commands directly.
No response-based rejection or replacement. Per-sample atomic checkpoints.
"""
import copy
import csv
import errno
import fcntl
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import ctle_multi_path_lhs as old

ROOT=Path(__file__).resolve().parent.parent
DEST=ROOT/'dataset/setup/stage4/CTLE-Path/stage4b'
CONFIG_FILE=Path(__file__).resolve().with_name('ctle_path_stage4b_v01.json')
SAMPLING=json.loads(CONFIG_FILE.read_text(encoding='utf8'))
SEED=SAMPLING['seed']; BATCH_SEED=SAMPLING['batch_assignment_seed']
BATCH_SIZE=SAMPLING['batch_size']; BATCHES=tuple('batch_%03d'%i for i in range(1,SAMPLING['batch_count']+1))
FIELDS=old.FIELDS
GROUPS=[(g['name'],g['count']) for g in SAMPLING['groups']]
QUOTAS={g['name']:g['batch_counts'] for g in SAMPLING['groups']}
N=sum(n for _,n in GROUPS)
UNITS=SAMPLING['si_factors']
BOUNDS=[[g['bounds'][f] for f in FIELDS] for g in SAMPLING['groups']]
if (N,len(BATCHES),BATCH_SIZE)!=(4000,8,500) or tuple(SAMPLING['fields'])!=FIELDS or any(sum(QUOTAS[g])!=n or len(QUOTAS[g])!=len(BATCHES) for g,n in GROUPS) or any(sum(QUOTAS[g][i] for g,n in GROUPS)!=BATCH_SIZE for i in range(len(BATCHES))):
    raise ValueError('Invalid Stage 4B configuration counts/order')
NUMERIC=('parameter_valid dc_success op_data_pass saturation_pass voltage_pass bias_pass node_pass symmetry_pass power_pass body_junction_pass').split()
MOS_REQUIRED=('op_path region_raw vg_v vd_v vs_v vb_v vgs_ext_v vds_ext_v vgd_ext_v vgb_ext_v vbs_ext_v vbd_ext_v vgs_v vds_v vgd_v vgb_v vbs_v vbd_v vth_v vdsat_v saturation_margin_v id_a gm_s gds_s gmb_s cgs_f cgd_f cdb_f').split()
METRICS='sample_id ac_data_pass lf_gain_db peak_gain_db peaking_db peak_frequency_hz peak_location post_peak_3db_frequency_hz post_peak_3db_status gain_10ghz_db gain_25ghz_db gain_40ghz_db gain_50ghz_db diagnostic_flags'.split()
MANIFEST='sample_id topology stage batch_id sampling_group random_seed group_seed sampling_method sampling_config_version include_in_formal_stage4 run_status spectre_status ac_data_pass op_data_pass numeric_op_pass diagnostics_retained diagnostics_path'.split()+list(FIELDS)+['attempted','op_extraction_complete','dc_operating_valid','batch_assignment_seed']
HEADERS={k:v.split(',') for k,v in old.SPEC['headers'].items()}
HEADERS['validation']+=['numeric_op_pass']; HEADERS.update(response_metrics=METRICS,sampling_manifest=MANIFEST)
META=('config.json','topology.json','sampling_plan.json','template.scs','mapping.il')
DATA=('frequency.npy','ac_response.npz')+tuple(k+'.csv' for k in HEADERS)

def read(p): return old.load_json(p)
def atomic(p,obj):
    p=Path(p); tmp=p.with_name('.'+p.name+'.tmp')
    with tmp.open('w',encoding='utf8') as f:
        json.dump(obj,f,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(str(tmp),str(p))

def syncdir(p):
    # VMware may not implement directory fsync; file fsync and rename still required.
    try:
        fd=os.open(str(p),os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
    except OSError as e:
        if e.errno not in (errno.EINVAL,errno.ENOTSUP,errno.EBADF): raise

def syncfiles(root):
    for p in root.rglob('*'):
        if p.is_file():
            with p.open('rb') as f: os.fsync(f.fileno())
    syncdir(root)

def hashes(root,names): return {n:old.digest(root/n) for n in names}
def retry_remove(p):
    for i in range(6):
        if not p.exists(): return
        try: shutil.rmtree(str(p)); return
        except OSError as e:
            if i==5 or e.errno not in (errno.ENOTEMPTY,errno.EBUSY,errno.ENOENT,errno.EAGAIN,getattr(errno,'ESTALE',116)): raise
            time.sleep(min(.5*2**i,4))

def config_check():
    expected=dict(vdd_v=.9,vin_cm_v=.5,vac_per_side_v=.5,phase_plus_deg=0,phase_minus_deg=180,cl_per_output_f=40e-15,number_of_fingers=8,multiplicity=1,corner='TT',model_section='top_tt',pdk_library='tsmcN28',mos_cell='nmos_rf_ulvt_nw',temperature_c=27,tnom_c=27,source_resistance_per_side_ohm=0,f_start_hz=1e5,f_stop_hz=1e11,ac_sweep='log',points_per_decade=200,expected_points=1201,reltol=1e-3,vabstol_v=1e-6,iabstol_a=1e-12,timeout_s=120)
    for k,v in expected.items():
        if old.CFG.get(k)!=v: raise ValueError('Config mismatch: '+k)
    if old.GRID.shape!=(1201,) or len(FIELDS)!=11 or tuple(old.SPEC['topology']['ports'])!=('in_p','in_n','out_p','out_n'): raise ValueError('Original configuration changed')

def parameter_key(p):
    values=[float(p[f]) for f in FIELDS]
    if any(not math.isfinite(x) or x<=0 for x in values): raise ValueError('Invalid historical/design parameter')
    steps=(1e-8,1e-9,1e-8,1e-9)
    # Geometry is stored at legal grid points. Do not round off-grid historical
    # geometries onto a different design: retain canonical SI in that case.
    return tuple(('tick',int(round(x/steps[i]))) if i<4 and math.isclose(x,round(x/steps[i])*steps[i],rel_tol=1e-12) else ('si',format(x,'.15g')) for i,x in enumerate(values))

def historical_keys():
    keys=set(); sources=[]; used=set()
    for spec in SAMPLING['historical_sources']:
        paths=sorted(ROOT.glob(spec['glob'])); count=0; records=[]
        if not paths: raise ValueError('Missing historical source: '+spec['glob'])
        for path in paths:
            if not path.is_file() or path in used: raise ValueError('Invalid/repeated history path '+str(path))
            used.add(path); before=old.digest(path)
            with path.open(encoding='utf-8-sig',newline='') as f:
                reader=csv.DictReader(f)
                if not set(FIELDS).issubset(reader.fieldnames or []): raise ValueError('Historical SI schema mismatch '+str(path))
                n=0
                for row in reader:
                    keys.add(parameter_key(row)); n+=1
            if before!=old.digest(path): raise ValueError('History changed while reading '+str(path))
            count+=n; records.append(dict(path=str(path.relative_to(ROOT)),rows=n,sha256=before))
        if count<spec['minimum_rows']: raise ValueError('Incomplete historical source %s: %d < %d'%(spec['name'],count,spec['minimum_rows']))
        sources.append(dict(name=spec['name'],rows=count,files=records))
    return keys,dict(sources=sources,unique_parameter_count=len(keys),key_definition=SAMPLING['duplicate_key'])

def plan():
    config_check(); specs=old.SPEC['topology']['parameters']; seen=set(); rows=[]; group_defs=[]; repairs=[]; history,history_record=historical_keys()
    if tuple(x['field'] for x in specs)!=FIELDS: raise ValueError('Parameter order mismatch')
    scales={f:'linear' if i<4 else 'log' for i,f in enumerate(FIELDS)}
    if scales!=old.LHS_SCALES or scales!=SAMPLING['scales']: raise ValueError('Sampling scales changed')
    alloc=np.random.RandomState(BATCH_SEED)
    for j,((name,count),bounds) in enumerate(zip(GROUPS,BOUNDS),1):
        gs=SAMPLING['groups'][j-1]['group_seed'];
        if gs!=100*SEED+j: raise ValueError('Group seed mismatch')
        rng=np.random.RandomState(gs); ss=copy.deepcopy(specs)
        for i,(s,b,u) in enumerate(zip(ss,bounds,UNITS)):
            lo,hi=(x*u for x in b)
            # use exact original endpoints where numerically equivalent
            for k,v in [('min',lo),('max',hi)]:
                if math.isclose(v,s[k],rel_tol=1e-12): v=s[k]
                if not s['min']<=v<=s['max']: raise ValueError('Bounds outside original: '+s['field'])
                s[k]=v
            if i<4 and not math.isclose(s['step'],(1e-8,1e-9,1e-8,1e-9)[i],rel_tol=1e-12): raise ValueError('Geometry step changed')
        strata=np.column_stack([rng.permutation(count) for f in FIELDS]); norm=(strata+rng.random_sample((count,11)))/count
        for i in range(count):
            p=old.map_lhs_row(norm[i],ss,scales); key=parameter_key(p); attempts=0
            while (key in seen or key in history) and attempts<256:
                attempts+=1; norm[i]=(strata[i]+rng.random_sample(11))/count; p=old.map_lhs_row(norm[i],ss,scales); key=parameter_key(p)
            if key in seen or key in history: raise ValueError('Duplicate repair failed')
            old.validate_point(p,old.SPEC['topology']); seen.add(key)
            rows.append(dict(parameters=p,sampling_group=name,group_seed=gs,group_row=i+1,normalized=norm[i].tolist()))
            if attempts: repairs.append(dict(group=name,group_row=i+1,discarded=attempts))
        if not np.all(np.sort(np.floor(norm*count).astype(int),axis=0)==np.arange(count)[:,None]): raise ValueError('LHS strata invalid')
        group_defs.append(dict(name=name,count=count,group_seed=gs,bounds_and_steps=ss,normalized_samples=norm.tolist()))
    # All full-group LHS points exist before any batch assignment.
    for name,count in GROUPS:
        group=[r for r in rows if r['sampling_group']==name]
        assignments=np.empty(count,dtype=int); permutation=alloc.permutation(count); offset=0
        for b,q in enumerate(QUOTAS[name],1):
            assignments[permutation[offset:offset+q]]=b; offset+=q
        for r,b in zip(group,assignments): r['batch_id']='batch_%03d'%b
    rows.sort(key=lambda r:r['batch_id']) # stable: fixed group order inside batch
    for i,r in enumerate(rows,1): r['sample_id']='MP_4B_%06d'%i
    return dict(topology='CTLE-Path',stage='stage4b',sampling_config_version='v01',include_in_formal_stage4=True,random_seed=SEED,batch_assignment_seed=BATCH_SEED,rng='numpy.random.RandomState(MT19937)',numpy_version=np.__version__,methods=scales,groups=group_defs,samples=rows,duplicate_count_after_quantization=N-len(seen),duplicate_repairs=repairs,history_audit=history_record,history_overlap_after_quantization=0,sampling_config_sha256=old.digest(CONFIG_FILE),sampling_config=SAMPLING,diagnostic_thresholds={'very_low_lf_gain_db':-60,'large_peaking_db':30},metrics_definition='first global peak; LF at 100 kHz; log-frequency dB interpolation; undefined blank; no magnitude clipping')

def validate_plan(p,check_history=False):
    rows=p['samples']; assert p['topology']=='CTLE-Path' and p['stage']=='stage4b' and p['include_in_formal_stage4'] is True and p['random_seed']==SEED and p['batch_assignment_seed']==BATCH_SEED
    if [r['sample_id'] for r in rows]!=['MP_4B_%06d'%i for i in range(1,N+1)]: raise ValueError('Plan IDs')
    if p['sampling_config_sha256']!=old.digest(CONFIG_FILE) or p['sampling_config']!=SAMPLING: raise ValueError('Sampling config changed')
    keys={parameter_key(r['parameters']) for r in rows}
    if len(keys)!=N or p['duplicate_count_after_quantization']!=0 or p['history_overlap_after_quantization']!=0: raise ValueError('Duplicate plan')
    if check_history:
        historical,audit=historical_keys()
        if audit!=p['history_audit'] or keys & historical: raise ValueError('Historical sources changed or overlap; refusing simulation')
    for j,(g,n) in enumerate(GROUPS,1):
        group=[r for r in rows if r['sampling_group']==g]
        for b,q in zip(BATCHES,QUOTAS[g]):
            if sum(r['batch_id']==b for r in group)!=q: raise ValueError('Group count')
        norm=np.asarray([r['normalized'] for r in group]); ss=p['groups'][j-1]['bounds_and_steps']
        if [x['field'] for x in ss]!=list(FIELDS) or any(not math.isclose(ss[i][edge],BOUNDS[j-1][i][k]*UNITS[i],rel_tol=1e-12) for i in range(11) for k,edge in enumerate(('min','max'))): raise ValueError('Saved group bounds changed')
        if sorted(r['group_row'] for r in group)!=list(range(1,n+1)): raise ValueError('Group row IDs')
        if norm.shape!=(n,11) or not np.all(np.sort(np.floor(norm*n).astype(int),axis=0)==np.arange(n)[:,None]): raise ValueError('Bad saved strata')
        for r in group:
            old.validate_point(r['parameters'],old.SPEC['topology'])
            if r['group_seed']!=SEED*100+j or old.map_lhs_row(r['normalized'],ss,old.LHS_SCALES)!=r['parameters']: raise ValueError('Saved parameter mismatch')
    if [sum(r['batch_id']==b for r in rows) for b in BATCHES]!=[BATCH_SIZE]*len(BATCHES): raise ValueError('Batch totals')
    return p

_POINT_CACHE={}
def points(b):
    p=DEST/'sampling_plan.json'
    ready=cp_root(b)/'prepared.json'
    stamp=p.stat(); cache_key=(str(p),stamp.st_mtime_ns,stamp.st_size)
    if cache_key not in _POINT_CACHE:
        if ready.exists() and read(ready)['metadata_sha256']['sampling_plan.json']!=old.digest(p): raise ValueError('Sampling plan changed')
        _POINT_CACHE.clear(); _POINT_CACHE[cache_key]=read(p)['samples']
    return [r for r in _POINT_CACHE[cache_key] if r['batch_id']==b]
def workroot(b): return DEST/'_work_tmp'/b
def cp_root(b): return DEST/'_checkpoints'/b
def batch_path(b):
    paths=list(workroot(b).glob('lhs_v03_*'))
    if len(paths)!=1: raise ValueError('Missing/ambiguous batch '+b)
    return paths[0]
def directory(b,i): return batch_path(b)/'CTLE_Work'/old.SECTION/points(b)[i-1]['sample_id']
def cp(b,sid): return cp_root(b)/'samples'/sid

def verify_rendered(d,row,top):
    decl={}; depth=0
    for line in (d/'input.scs').read_text().splitlines():
        line=line.strip()
        if line.startswith('subckt '): depth+=1
        if line.startswith('ends '): depth-=1
        if depth==0 and line.startswith('parameters '):
            for k,v in re.findall(r'(\w+)\s*=\s*(\S+)',line):
                if k in decl: raise ValueError('Duplicate declaration '+k)
                decl[k]=v
    for s in top['parameters']:
        if not math.isclose(float(decl[s['netlist']]),row['parameters'][s['field']],rel_tol=1e-14): raise ValueError('Rendered mismatch '+s['field'])

def initialize():
    DEST.mkdir(parents=True,exist_ok=True)
    pp=DEST/'sampling_plan.json'
    if not pp.exists():
        leftovers=list(DEST.iterdir())
        if leftovers and leftovers!=[DEST/'.sampling_plan.json.tmp']: raise ValueError('Unrecognized existing output; refusing overwrite')
        pending=DEST/'.sampling_plan.json.tmp'
        if pending.exists():
            # Only an interrupted initial plan write is recoverable here. No simulations exist.
            try: validate_plan(read(pending))
            except (ValueError,KeyError,AssertionError,TypeError):
                pending.unlink(); atomic(pp,plan())
            else: os.replace(str(pending),str(pp))
        else: atomic(pp,plan())
        syncdir(DEST)
    if (DEST/'summary.json').exists() and read(DEST/'summary.json').get('integrity_verified') is True: verify_final(); return
    validate_plan(read(pp),check_history=True)
    (DEST/'_checkpoints').mkdir(exist_ok=True); (DEST/'_work_tmp').mkdir(exist_ok=True)

def check_stage4a_reference(work,top,cfg):
    reference=DEST.parent/'stage4a'
    prior=read(reference/'topology.json'); prior_cfg=read(reference/'config.json')
    for name in ('config.json','template.scs','mapping.il'):
        if prior[name.split('.')[0]+'_sha256']!=old.digest(reference/name): raise ValueError('Stage 4A reference hash mismatch: '+name)
    for key in ('ports','port_aliases','response_definition','nodes','sources','devices','parameters','mirror_pairs','passive_elements','bias_sources','fixed_design_variables','region_policy','region_mapping'):
        if top.get(key)!=prior.get(key): raise ValueError('Stage 4A topology/mapping changed: '+key)
    def netlist_text(path):
        return [line.strip() for line in path.read_text(encoding='utf8').splitlines() if line.strip() and not line.lstrip().startswith('//')]
    if netlist_text(work/'template.scs')!=netlist_text(reference/'template.scs'): raise ValueError('Stage 4A template netlist differs (non-comment lines)')
    if (work/'mapping.il').read_text()!= (reference/'mapping.il').read_text(): raise ValueError('Stage 4A extraction mapping differs')
    for key,val in old.CFG.items():
        if key not in ('seed','provenance','pilot_n','lhs_sample_count','lhs_scales','sampling_method','stage','include_in_formal_stage4') and key in prior_cfg and cfg.get(key)!=prior_cfg[key]: raise ValueError('Stage 4A simulation config changed: '+key)
    if cfg.get('provenance',{}).get('resolved_model_files')!=prior_cfg.get('provenance',{}).get('resolved_model_files'): raise ValueError('Stage 4A model files changed')

def prepare(b):
    initialize()
    if (DEST/'data').exists(): raise ValueError('Final output already published; use finalize/verify')
    for prior in BATCHES[:BATCHES.index(b)]:
        if not (cp_root(prior)/'cleaned.json').is_file() or workroot(prior).exists(): raise ValueError('Prior batch cleanup required: '+prior)
    c=cp_root(b); c.mkdir(exist_ok=True); (c/'samples').mkdir(exist_ok=True)
    if (c/'committed.json').exists(): raise ValueError('Batch already committed; use cleanup or next batch')
    rows=points(b); w=workroot(b); w.mkdir(exist_ok=True)
    ready=c/'prepared.json'
    if not ready.exists():
        if any((c/'samples').iterdir()): raise ValueError('Checkpoint exists but preflight marker missing')
        if any(w.iterdir()):
            # Preparation never starts Spectre; preserve abandoned preflight before rebuilding.
            abandoned=DEST/'diagnostics'/'preflight'; abandoned.mkdir(parents=True,exist_ok=True)
            w.rename(abandoned/(b+'_'+str(time.time_ns() if hasattr(time,'time_ns') else int(time.time()*1e9))))
            w.mkdir()
        def local_plan(topology):
            return dict(mode='lhs_joint_v1',sample_count=len(rows),samples=[dict(r['parameters'],sample_id=r['sample_id']) for r in rows],seed=SEED,methods=old.LHS_SCALES)
        old.build_plan=local_plan; os.environ['CTLE_MULTI_PATH_OUTPUT']=str(w)
        batch=old.prepare(); work=batch/'CTLE_Work'; top=read(work/'topology.json')
        if set(d['name'] for d in top['devices'])!={'M2','M3','M6','M7'} or top['response_definition']!='(out_p-out_n)/(in_p-in_n)': raise ValueError('Unexpected MOS names or response definition')
        aux=[e for e in top['bias_sources'] if e['parameter']=='ibiass_a']
        if len(aux)!=1 or aux[0]['csv_field']!='i_ibiass1_a': raise ValueError('Aux shared bias mapping changed')
        for r in rows: verify_rendered(work/old.SECTION/r['sample_id'],r,top)
        cfg=read(work/'config.json'); cfg.update(stage='stage4b',seed=SEED,lhs_sample_count=N,sampling_method='lhs',include_in_formal_stage4=True); cfg.pop('pilot_n',None)
        check_stage4a_reference(work,top,cfg)
        # Root metadata is committed as a single reference set before any simulation.
        top.pop('sweep'); top.update(directory_name='CTLE-Path',stage='stage4b',sampling_plan_file='sampling_plan.json',mapping_file='mapping.il',not_applicable_fields={'i_ibiass2_a':'N/A: one shared auxiliary bias source'},op_path_note='Actual per-sample OP paths are retained in data/mos_op.csv; template mapping leaves op_path null.')
        for k in ('config_sha256','template_sha256'): top.pop(k,None)
        # Mapping contains per-batch count, identical for all batches.
        reference={'config.json':cfg,'topology.json':top}
        if b=='batch_001':
            for name in ('template.scs','mapping.il'):
                src=work/name; dest=DEST/name
                if dest.exists() and old.digest(dest)!=old.digest(src): raise ValueError('Preflight metadata changed '+name)
                if not dest.exists():
                    tmp=dest.with_name('.'+name+'.tmp'); shutil.copyfile(str(src),str(tmp))
                    with tmp.open('rb') as f: os.fsync(f.fileno())
                    os.replace(str(tmp),str(dest))
            if (DEST/'config.json').exists() and read(DEST/'config.json')!=cfg: raise ValueError('Config changed on resume')
            atomic(DEST/'config.json',cfg)
            top.update(config_sha256=old.digest(DEST/'config.json'),template_sha256=old.digest(DEST/'template.scs'),mapping_sha256=old.digest(DEST/'mapping.il'),sampling_plan_sha256=old.digest(DEST/'sampling_plan.json'))
            if (DEST/'topology.json').exists() and read(DEST/'topology.json')!=top: raise ValueError('Topology changed on resume')
            atomic(DEST/'topology.json',top)
        else:
            existing=read(DEST/'topology.json'); compare={k:v for k,v in existing.items() if k not in ('config_sha256','template_sha256','mapping_sha256','sampling_plan_sha256')}
            if compare!=top or read(DEST/'config.json')!=cfg or any(old.digest(work/n)!=old.digest(DEST/n) for n in ('template.scs','mapping.il')): raise ValueError('Batch differs from original topology/configuration')
        for name in META:
            with (DEST/name).open('rb') as f: os.fsync(f.fileno())
        atomic(ready,dict(batch_path=str(batch),metadata_sha256=hashes(DEST,META),sample_ids=[r['sample_id'] for r in rows])); syncdir(c)
    record=read(ready)
    if record['metadata_sha256']!=hashes(DEST,META) or record['batch_path']!=str(batch_path(b)): raise ValueError('Preflight hash/path mismatch')
    print(str(batch_path(b)),flush=True)

# OCEAN calls next for each local index. Output is only action + path.
# Existing checkpoint always wins; extraction marker survives a crash before commit.
def active_in(d):
    target=str(d.resolve())
    for p in Path('/proc').glob('[0-9]*/cwd'):
        try:
            cwd=os.readlink(str(p))
            if (cwd==target or cwd.startswith(target+'/') or cwd==target+' (deleted)') and int(p.parent.name)!=os.getpid(): return True
        except OSError: pass
    return False

def next_action(b,i):
    r=points(b)[i-1]; d=directory(b,i); dest=cp(b,r['sample_id'])
    if dest.exists(): verify_cp(dest,r); print('skip'); return
    if active_in(d): raise ValueError('Sample process still active: '+str(d))
    verify_rendered(d,r,read(DEST/'topology.json'))
    if (d/'extracted.json').exists(): print('commit'); return
    execution=d/'execution.json'
    if execution.exists():
        try: e=read(execution); assert 'status' in e and 'seconds' in e and 'returncode' in e
        except (ValueError,AssertionError):
            execution.rename(d/'execution.interrupted.json'); e=None
        if e is not None: print('extract' if (d/'psf').is_dir() else 'commit'); return
    if (d/'console.log').exists() or (d/'psf').exists() or (d/'spectre.log').exists():
        log=(d/'spectre.log').read_text(errors='replace') if (d/'spectre.log').exists() else ''
        # Recover PSF without rerunning if the simulator reached its normal completion banner.
        done=re.search(r'Spectre\s+(?:completes|completed)\s+with\s+(\d+)\s+errors?',log,re.I)
        if done or (d/'psf').is_dir():
            status='completed' if done and int(done.group(1))==0 else 'sim_error' if done else 'interrupted_unknown'
            atomic(execution,dict(status=status,seconds=None,returncode=0 if status=='completed' else None,recovered=True))
            print('extract' if (d/'psf').is_dir() else 'commit'); return
        # No PSF and no completion evidence: preserve interrupted attempt before retry.
        target=d/'interrupted_attempt'; target.mkdir(exist_ok=True)
        for name in ('console.log','spectre.log','execution.interrupted.json'):
            if (d/name).exists():
                dst=target/name
                if dst.exists(): dst=target/(name+'.'+str(int(time.time()*1e6)))
                (d/name).rename(dst)
    print('simulate')

def simulate(b,i):
    d=directory(b,i)
    if (d/'execution.json').exists() or (d/'console.log').exists(): raise ValueError('Refusing rerun')
    try: old.simulate(batch_path(b),i)
    except Exception as e:
        atomic(d/'execution.json',dict(status='sim_error',seconds=None,returncode=None,error=str(e)))
    # Old helper may return 1 when no PSF; record remains available for commit.
    print('extract' if (d/'psf').is_dir() else 'commit')

def extracted(b,i,extraction_status='pass'):
    d=directory(b,i)
    atomic(d/'extracted.json',dict(attempted=True,extraction_status=extraction_status,files=hashes(d,[n for n in ('ac.tsv','dc.tsv','extraction.log') if (d/n).is_file()])))
    print('extracted',flush=True)


def metrics(sid,h,status):
    r=dict.fromkeys(METRICS); r.update(sample_id=sid,ac_data_pass=status,peak_location='invalid_ac',post_peak_3db_status='invalid_ac',diagnostic_flags='')
    if h is None: return r
    amp=np.abs(h); f=old.GRID; x=np.log10(f); k=int(np.argmax(amp)); flags=[]
    if amp[k]==0: r.update(peak_location='undefined_zero_response',post_peak_3db_status='undefined_zero_response',diagnostic_flags='ZERO_RESPONSE'); return r
    with np.errstate(divide='ignore'): db=20*np.log10(amp)
    def fin(v): return float(v) if np.isfinite(v) else None
    r.update(lf_gain_db=fin(db[0]),peak_gain_db=fin(db[k]),peak_frequency_hz=float(f[k]),peak_location='lower_boundary' if k==0 else 'upper_boundary' if k==1200 else 'interior')
    if amp[0]>0: r['peaking_db']=float(db[k]-db[0])
    if amp[0]==0 or db[0]<-60: flags.append('VERY_LOW_LF_GAIN')
    if r['peaking_db'] is not None and r['peaking_db']>30: flags.append('LARGE_PEAKING')
    if np.any(amp==0): flags.append('ZERO_MAGNITUDE')
    if k==1200: r['post_peak_3db_status']='peak_at_upper_boundary'
    else:
        threshold=db[k]-3; hits=np.flatnonzero(db[k+1:]<=threshold)
        if len(hits)==0: r['post_peak_3db_status']='not_reached_by_100ghz'
        else:
            j=k+1+int(hits[0]); a=j-1
            if not np.isfinite(db[a:j+1]).all(): r['post_peak_3db_status']='crossing_bracket_zero_magnitude'
            else:
                t=(threshold-db[a])/(db[j]-db[a]); r.update(post_peak_3db_status='crossed',post_peak_3db_frequency_hz=float(10**(x[a]+t*(x[j]-x[a]))))
    for ghz in (10,25,40,50):
        target=ghz*1e9; j=int(np.searchsorted(f,target)); a=max(0,j-1)
        if math.isclose(f[j],target,rel_tol=1e-12): val=fin(db[j])
        elif math.isclose(f[a],target,rel_tol=1e-12): val=fin(db[a])
        elif np.isfinite(db[a:j+1]).all(): val=float(db[a]+(math.log10(target)-x[a])/(x[j]-x[a])*(db[j]-db[a]))
        else: val=None
        r['gain_%dghz_db'%ghz]=val
    r['diagnostic_flags']=';'.join(flags); return r

def boolstr(v): return 'true' if v else 'false'
def validate_op(v):
    states=[v[k] for k in NUMERIC]; region=v['region_pass']; model='MODEL_RANGE' in (v.get('failure_reason') or '')
    numeric=v['run_status']=='completed' and all(s=='pass' for s in states) and region in ('pass','unknown') and not model
    v['numeric_op_pass']='pass' if numeric else 'fail' if model or 'fail' in states or region=='fail' or v['run_status']!='completed' else 'unknown'
    v['dc_operating_valid']='fail' if model or 'fail' in states or region=='fail' else 'unknown' if any(s!='pass' for s in states+[region]) else 'pass'
    # final_valid retains original reliability gate; never promote a pilot to release validity.
    return v

def collect_sample(b,i):
    r=points(b)[i-1]; sid=r['sample_id']; d=directory(b,i); dest=cp(b,sid)
    if dest.exists(): verify_cp(dest,r); return
    if not (d/'execution.json').exists(): raise ValueError('No execution record '+sid)
    if (d/'psf').is_dir() and not (d/'extracted.json').exists(): raise ValueError('PSF must be extracted first')
    top=read(DEST/'topology.json'); verify_rendered(d,r,top)
    if (d/'extracted.json').exists():
        m=read(d/'extracted.json'); expected=m['files']
        if hashes(d,expected)!=expected: raise ValueError('Extraction files changed '+sid)
    execution=read(d/'execution.json')
    # Original collector expects numeric TSV values. A torn/malformed line must
    # not permanently block the batch or lose an otherwise valid AC response.
    malformed=False
    if (d/'dc.tsv').exists():
        for line in (d/'dc.tsv').read_text(encoding='utf8',errors='replace').splitlines():
            if '\t' not in line:
                malformed=True; continue
            key,value=line.split('\t',1)
            if not key.endswith('.path'):
                try: float(value)
                except ValueError: malformed=True
    if malformed:
        # Collect via temporary view with malformed fields omitted; raw file unchanged.
        view=d/'collection_view'; retry_remove(view); view.mkdir()
        for name in ('parameters.json','execution.json','ac.tsv','spectre.log','console.log'):
            if (d/name).is_file(): shutil.copyfile(str(d/name),str(view/name))
        clean=[]
        for line in (d/'dc.tsv').read_text(encoding='utf8',errors='replace').splitlines():
            if '\t' not in line: continue
            key,value=line.split('\t',1)
            if not key.endswith('.path'):
                try: float(value)
                except ValueError: continue
            clean.append(line)
        (view/'dc.tsv').write_text('\n'.join(clean)+'\n',encoding='utf8')
        point,mos,circuit,v,h=old.collect(view,top); retry_remove(view)
        v['op_data_pass']='fail'; v['failure_reason']=(v.get('failure_reason') or '')+';MALFORMED_DC_TSV'
        reasons=json.loads(v['reasons_json']); reasons.append(dict(code='MALFORMED_DC_TSV',scope='dc.tsv',severity='error',message='Malformed fields omitted from collector view; raw preserved')); v['reasons_json']=json.dumps(reasons,allow_nan=False)
    else:
        point,mos,circuit,v,h=old.collect(d,top)
    if point!=dict(r['parameters'],sample_id=sid) or [m['device_name'] for m in mos]!=[m['name'] for m in top['devices']]: raise ValueError('Collection identity mismatch')
    if circuit.get('i_ibiass2_a') is not None: raise ValueError('N/A auxiliary current populated')
    validate_op(v)
    missing=[m['device_name']+'.'+k for m in mos for k in MOS_REQUIRED if m.get(k) is None]
    missing += [k for k in HEADERS['circuit_op'] if k not in ('i_ibias1_a','i_ibias2_a','i_ibiass1_a','i_ibiass2_a') and circuit.get(k) is None]
    missing += [e['csv_field'] for e in top['bias_sources'] if circuit.get(e['csv_field']) is None]
    complete=not missing and v['dc_success']=='pass' and v['op_data_pass']=='pass'
    log=(d/'extraction.log').read_text(errors='replace') if (d/'extraction.log').exists() else ''
    diagnostic=v['run_status']!='completed' or h is None or not complete or bool(log.strip()) or (d/'interrupted_attempt').exists() or execution.get('recovered',False) or ((d/'extracted.json').exists() and read(d/'extracted.json').get('extraction_status')=='fail')
    diag_path='diagnostics/'+b+'/'+sid if diagnostic else ''
    manifest=dict(point,topology='CTLE-Path',stage='stage4b',batch_id=b,sampling_group=r['sampling_group'],random_seed=SEED,group_seed=r['group_seed'],sampling_method='lhs',sampling_config_version='v01',include_in_formal_stage4='true',run_status=v['run_status'],spectre_status=execution['status'],ac_data_pass=v['ac_data_pass'],op_data_pass=v['op_data_pass'],numeric_op_pass=v['numeric_op_pass'],diagnostics_retained=boolstr(diagnostic),diagnostics_path=diag_path,attempted='true',op_extraction_complete=boolstr(complete),dc_operating_valid=v['dc_operating_valid'],batch_assignment_seed=BATCH_SEED)
    tables=dict(parameters=[point],mos_op=mos,circuit_op=[circuit],validation=[v],response_metrics=[metrics(sid,h,v['ac_data_pass'])],sampling_manifest=[manifest])
    temp=dest.with_name('.'+sid+'.staging'); retry_remove(temp); temp.mkdir()
    atomic(temp/'record.json',dict(tables=tables,missing_op_fields=missing))
    if h is not None: np.savez_compressed(str(temp/'ac.npz'),H_real=np.asarray(h.real,dtype=np.float64),H_imag=np.asarray(h.imag,dtype=np.float64))
    if diagnostic:
        diag=DEST/diag_path; diag.parent.mkdir(parents=True,exist_ok=True)
        staging=diag.with_name('.'+sid+'.staging'); retry_remove(staging)
        if not diag.exists():
            # Retain raw TSV, logs, rendered netlist, PSF only for abnormal extraction/simulation.
            shutil.copytree(str(d),str(staging)); syncfiles(staging); staging.rename(diag); syncdir(diag.parent)
    payload=['record.json']+(['ac.npz'] if h is not None else [])
    atomic(temp/'hashes.json',hashes(temp,payload)); syncfiles(temp); verify_cp(temp,r); temp.rename(dest); syncdir(dest.parent)
    print(sid+' '+v['run_status']+' AC='+v['ac_data_pass']+' numeric_OP='+v['numeric_op_pass'],flush=True)

def verify_cp(d,r):
    expected=read(d/'hashes.json')
    if expected!=hashes(d,expected) or set(expected) not in ({'record.json'},{'record.json','ac.npz'}): raise ValueError('Checkpoint hash mismatch '+str(d))
    t=read(d/'record.json')['tables']; sid=r['sample_id']; m=t['sampling_manifest'][0]; v=t['validation'][0]
    if set(t)!=set(HEADERS): raise ValueError('Checkpoint schema mismatch')
    if any(validate_op(dict(v))[k]!=v[k] for k in ('numeric_op_pass','dc_operating_valid')): raise ValueError('Numeric OP mismatch')
    for k,rows in t.items():
        if len(rows)!=(4 if k=='mos_op' else 1) or any(x['sample_id']!=sid for x in rows): raise ValueError('Checkpoint ID mismatch '+sid)
    if t['parameters'][0]!=dict(r['parameters'],sample_id=sid) or any(m[f]!=r['parameters'][f] for f in FIELDS) or m['sampling_group']!=r['sampling_group'] or m['batch_id']!=r['batch_id']: raise ValueError('Checkpoint plan mismatch '+sid)
    if set(x['device_name'] for x in t['mos_op'])!={'M2','M3','M6','M7'} or t['circuit_op'][0].get('i_ibiass2_a') is not None: raise ValueError('MOS/N/A mismatch')
    if any(m[k]!=v[k] for k in ('run_status','ac_data_pass','op_data_pass','numeric_op_pass','dc_operating_valid')): raise ValueError('Status mismatch')
    if m['diagnostics_retained']=='true' and not (DEST/m['diagnostics_path']).is_dir(): raise ValueError('Missing diagnostics')
    h=None
    if 'ac.npz' in expected:
        with np.load(str(d/'ac.npz'),allow_pickle=False) as z:
            if set(z.files)!={'H_real','H_imag'} or any(z[k].shape!=(1201,) or z[k].dtype!=np.float64 or not np.isfinite(z[k]).all() for k in z.files): raise ValueError('Bad AC checkpoint')
            h=z['H_real']+1j*z['H_imag']
    if (h is not None)!=(v['ac_data_pass']=='pass') or t['response_metrics'][0]!=metrics(sid,h,v['ac_data_pass']): raise ValueError('AC/metric membership mismatch')
    return t,h

def aggregate(rows):
    tables={k:[] for k in HEADERS}; ids=[]; hs=[]
    for r in rows:
        t,h=verify_cp(cp(r['batch_id'],r['sample_id']),r)
        for k in tables: tables[k].extend(t[k])
        if h is not None: ids.append(r['sample_id']); hs.append(h)
    return tables,ids,np.asarray(hs,dtype=np.complex128).reshape(len(hs),1201)

def counts(m):
    n=len(m); ac=sum(r['ac_data_pass']=='pass' for r in m); op=sum(r['numeric_op_pass']=='pass' for r in m)
    return dict(planned_count=n,attempted_count=sum(r['attempted']=='true' for r in m),spectre_completed_count=sum(r['spectre_status']=='completed' for r in m),completed_count=sum(r['run_status']=='completed' for r in m),ac_valid_count=ac,ac_invalid_count=n-ac,op_data_complete_count=sum(r['op_extraction_complete']=='true' for r in m),numeric_op_pass_count=op,numeric_op_not_pass_count=n-op,ac_and_numeric_op_pass_count=sum(r['ac_data_pass']=='pass' and r['numeric_op_pass']=='pass' for r in m),failed_count=sum(r['run_status']!='completed' for r in m))

def batch_finish(b):
    rows=points(b); t,ids,h=aggregate(rows); c=cp_root(b)
    payload=c/'batch_data'; staging=c/'.batch_data.tmp'
    if not payload.exists():
        retry_remove(staging); staging.mkdir()
        for k,v in t.items(): write_csv(staging/(k+'.csv'),HEADERS[k],v)
        np.save(str(staging/'frequency.npy'),old.GRID,allow_pickle=False)
        np.savez_compressed(str(staging/'ac_response.npz'),sample_ids=np.asarray(ids,dtype=str),H_real=h.real,H_imag=h.imag)
        syncfiles(staging); verify_data(staging,rows,t,ids,h); staging.rename(payload); syncdir(c)
    verify_data(payload,rows,t,ids,h)
    record=dict(batch_id=b,data_sha256=hashes(payload,DATA),metadata_sha256=hashes(DEST,META),sample_hashes={r['sample_id']:old.digest(cp(b,r['sample_id'])/'hashes.json') for r in rows},**counts(t['sampling_manifest']))
    if (c/'committed.json').exists() and read(c/'committed.json')!=record: raise ValueError('Committed batch mismatch')
    atomic(c/'committed.json',record); syncdir(c); print('Committed '+b,flush=True)

def verify_batch(b):
    c=cp_root(b); marker=read(c/'committed.json'); rows=points(b)
    if marker['metadata_sha256']!=hashes(DEST,META) or marker['sample_hashes']!={r['sample_id']:old.digest(cp(b,r['sample_id'])/'hashes.json') for r in rows}: raise ValueError('Batch hash mismatch')
    t,ids,h=aggregate(rows)
    payload=c/'batch_data'
    if marker['data_sha256']!=hashes(payload,DATA): raise ValueError('Batch data hash mismatch')
    verify_data(payload,rows,t,ids,h)
    if any(marker[k]!=v for k,v in counts(t['sampling_manifest']).items()): raise ValueError('Batch count mismatch')
    return marker

def ocean_guard():
    marker=DEST.parent/'.stage4b.ocean.pid'
    if marker.is_file():
        pid,start=marker.read_text().split()
        try:
            stat=Path('/proc')/pid/'stat'
            actual=stat.read_text().rsplit(')',1)[1].split()[19]
        except (FileNotFoundError,ProcessLookupError): return
        if actual==start: raise ValueError('OCEAN process still active (PID '+pid+'); cleanup/resume refused')

def cleanup(b):
    ocean_guard()
    if (DEST/'summary.json').exists() and read(DEST/'summary.json').get('integrity_verified') is True:
        verify_final(); print('Final data already published; use finalize for remaining cleanup.',flush=True); return
    c=cp_root(b); verify_batch(b)
    if any(active_in(d) for d in workroot(b).glob('lhs_v03_*/CTLE_Work/'+old.SECTION+'/*') if d.is_dir()): raise ValueError('Spectre or another sample process still active')
    atomic(c/'cleanup.json',dict(status='pending'))
    try:
        retry_remove(workroot(b)); verify_batch(b)
    except Exception as e:
        atomic(c/'cleanup.json',dict(status='failed',error=str(e))); raise
    atomic(c/'cleaned.json',dict(status='complete')); atomic(c/'cleanup.json',dict(status='complete')); print('Cleaned '+b,flush=True)


def write_csv(p,fields,rows):
    with p.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n"); writer.writeheader(); writer.writerows(rows); f.flush(); os.fsync(f.fileno())
def read_csv(p):
    with p.open(newline='',encoding='utf8') as f: return list(csv.DictReader(f))
def verify_data(d,rows,tables=None,ids=None,h=None):
    t={k:read_csv(d/(k+'.csv')) for k in HEADERS}; order=[r['sample_id'] for r in rows]
    for k,v in t.items():
        if k=='mos_op':
            if len(v)!=4*len(rows) or [r['sample_id'] for r in v]!=[s for s in order for _ in range(4)]: raise ValueError('MOS rows')
            for i in range(len(rows)):
                if set(x['device_name'] for x in v[4*i:4*i+4])!={'M2','M3','M6','M7'}: raise ValueError('MOS identity')
        elif [r['sample_id'] for r in v]!=order: raise ValueError('CSV order '+k)
        if tables is not None:
            expected=[{f:'' if row.get(f) is None else str(row[f]) for f in HEADERS[k]} for row in tables[k]]
            if v!=expected: raise ValueError('CSV roundtrip '+k)
    for r,p,m,v,c,met in zip(rows,t['parameters'],t['sampling_manifest'],t['validation'],t['circuit_op'],t['response_metrics']):
        if any(float(p[f])!=r['parameters'][f] or float(m[f])!=r['parameters'][f] for f in FIELDS) or m['batch_id']!=r['batch_id'] or m['sampling_group']!=r['sampling_group'] or m['group_seed']!=str(r['group_seed']) or m['include_in_formal_stage4']!='true' or m['stage']!='stage4b' or m['topology']!='CTLE-Path' or m['random_seed']!=str(SEED) or m['batch_assignment_seed']!=str(BATCH_SEED) or m['sampling_method']!='lhs' or m['sampling_config_version']!='v01': raise ValueError('CSV plan mismatch')
        if any(validate_op(dict(v))[k]!=v[k] for k in ('numeric_op_pass','dc_operating_valid')): raise ValueError('CSV numeric OP mismatch')
        if c['i_ibiass2_a']!='' or any(m[k]!=v[k] for k in ('run_status','ac_data_pass','op_data_pass','numeric_op_pass','dc_operating_valid')) or met['ac_data_pass']!=v['ac_data_pass']: raise ValueError('CSV status/N/A mismatch')
    ac=[r['sample_id'] for r in t['validation'] if r['ac_data_pass']=='pass']
    if not np.array_equal(np.load(str(d/'frequency.npy'),allow_pickle=False),old.GRID): raise ValueError('Grid mismatch')
    with np.load(str(d/'ac_response.npz'),allow_pickle=False) as z:
        if set(z.files)!={'sample_ids','H_real','H_imag'} or z['sample_ids'].dtype.kind!='U' or z['sample_ids'].tolist()!=ac: raise ValueError('NPZ IDs/schema')
        for k in ('H_real','H_imag'):
            if z[k].dtype!=np.float64 or z[k].shape!=(len(ac),1201) or not np.isfinite(z[k]).all(): raise ValueError('NPZ shape/dtype')
        if ids is not None and (ids!=ac or not np.array_equal(z['H_real'],h.real) or not np.array_equal(z['H_imag'],h.imag)): raise ValueError('NPZ roundtrip')
    return t

def verify_final():
    s=read(DEST/'summary.json'); rows=validate_plan(read(DEST/'sampling_plan.json'))['samples']
    if s.get('integrity_verified') is not True or s['data_sha256']!=hashes(DEST/'data',DATA) or s['metadata_sha256']!=hashes(DEST,META): raise ValueError('Final hash mismatch')
    t=verify_data(DEST/'data',rows)
    m=t['sampling_manifest']
    if any(s[k]!=v for k,v in counts(m).items()) or s['sampling_group_counts']!={g:counts([r for r in m if r['sampling_group']==g]) for g,n in GROUPS} or s['batch_summaries']!=[dict(batch_id=b,**counts([r for r in m if r['batch_id']==b])) for b in BATCHES]: raise ValueError('Final summary count mismatch')
    return s

def finalize():
    ocean_guard()
    if (DEST/'summary.json').exists() and read(DEST/'summary.json').get('integrity_verified') is True:
        s=verify_final()
    else:
        batches=BATCHES; marks=[verify_batch(b) for b in batches]
        if any(not (cp_root(b)/'cleaned.json').exists() for b in batches): raise ValueError('All batches require cleanup before finalize')
        p=validate_plan(read(DEST/'sampling_plan.json')); rows=p['samples']; t,ids,h=aggregate(rows)
        d=DEST/'data'; stage=DEST/'_checkpoints'/'publish_data'
        if not d.exists():
            retry_remove(stage); stage.mkdir()
            for k,v in t.items(): write_csv(stage/(k+'.csv'),HEADERS[k],v)
            np.save(str(stage/'frequency.npy'),old.GRID,allow_pickle=False)
            np.savez_compressed(str(stage/'ac_response.npz'),sample_ids=np.asarray(ids,dtype=str),H_real=h.real,H_imag=h.imag)
            syncfiles(stage); verify_data(stage,rows,t,ids,h); stage.rename(d); syncdir(DEST)
        verify_data(d,rows,t,ids,h)
        m=t['sampling_manifest']; s=dict(topology='CTLE-Path',stage='stage4b',schema_version='v01',include_in_formal_stage4=True,duplicate_count_after_quantization=p['duplicate_count_after_quantization'],history_overlap_after_quantization=p['history_overlap_after_quantization'],duplicate_repair_count=sum(x['discarded'] for x in p['duplicate_repairs']),sampling_group_counts={g:counts([r for r in m if r['sampling_group']==g]) for g,n in GROUPS},batch_summaries=[dict(batch_id=b,**counts([r for r in m if r['batch_id']==b])) for b in batches],frequency_points=1201,integrity_verified=True,cleanup_status='pending',data_sha256=hashes(d,DATA),metadata_sha256=hashes(DEST,META),**counts(m)); atomic(DEST/'summary.json',s); syncdir(DEST); verify_final()
    try:
        retry_remove(DEST/'_work_tmp'); retry_remove(DEST/'_checkpoints'); verify_final()
    except Exception as e:
        s.update(cleanup_status='failed',cleanup_error=str(e)); atomic(DEST/'summary.json',s); raise
    s.pop('cleanup_error',None); s['cleanup_status']='complete'; atomic(DEST/'summary.json',s); print('Final dataset verified; checkpoints removed.',flush=True)

def status():
    if not DEST.exists(): print('not_started'); return
    if (DEST/'summary.json').exists() and read(DEST/'summary.json').get('integrity_verified') is True:
        print(json.dumps(verify_final(),indent=2)); return
    for b in BATCHES:
        c=cp_root(b); samples=c/'samples'; print(b,'committed_samples='+str(sum(x.is_dir() and not x.name.startswith('.') for x in samples.iterdir()) if samples.exists() else 0),'batch_committed='+str((c/'committed.json').exists()),'cleaned='+str((c/'cleaned.json').exists()))

def action(b):
    if (DEST/'summary.json').exists() and read(DEST/'summary.json').get('integrity_verified') is True: print('finalized'); return
    c=cp_root(b); print('cleaned' if (c/'cleaned.json').exists() else 'cleanup' if (c/'committed.json').exists() else 'run')

# Public calls take same flock as shell; internal calls require shell owner PID/token.
def lock_path(): return DEST.parent/'.stage4b.lock'
def main():
    a=sys.argv[1:]; cmd=a[0] if a else ''
    if cmd=='plan': print(json.dumps(validate_plan(plan(),check_history=True),indent=2)); return
    if cmd=='run':
        env=old.cadence_env(); env['CTLE_PYTHON']=sys.executable
        os.execvpe('bash',['bash',str(Path(__file__).resolve().with_suffix('.sh'))],env)
    if cmd=='status': status(); return  # read-only; can inspect an active run
    internal=os.getenv('CTLE_PATH_STAGE4B_DRIVER_PID')
    lock=None
    if internal:
        # Driver holds flock over OCEAN and its cleanup; reject orphaned subprocesses.
        os.kill(int(internal),0)
        if not lock_path().exists(): raise ValueError('Driver lock missing')
        # Check that another process actually holds the lock.
        probe=lock_path().open('a+')
        try:
            try: fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: pass
            else: raise ValueError('Driver does not hold lock')
        finally: probe.close()
    else:
        if cmd in ('prepare','next','simulate','extracted','commit','batch_finish','action'): raise ValueError('Use shell driver for OCEAN operations')
        lock_path().parent.mkdir(parents=True,exist_ok=True); lock=lock_path().open('a+'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        if cmd in ('prepare','action','cleanup','batch_finish','next','simulate','extracted','commit'):
            b=a[1]; assert b in BATCHES
            if cmd in ('next','simulate','extracted','commit'):
                i=int(a[2]); assert 1<=i<=BATCH_SIZE
                if cmd=='extracted':
                    flag=a[3] if len(a)>3 else 'pass'; assert flag in ('pass','fail'); extracted(b,i,flag)
                else: {'next':next_action,'simulate':simulate,'commit':collect_sample}[cmd](b,i)
            else: {'prepare':prepare,'action':action,'cleanup':cleanup,'batch_finish':batch_finish}[cmd](b)
        elif cmd=='guard': ocean_guard()
        elif cmd=='initialize': ocean_guard(); initialize()
        elif cmd=='verify': print(json.dumps(verify_final(),indent=2))
        elif cmd=='finalize': finalize()
        else: raise ValueError('Usage: run|plan|status|verify|cleanup batch_001..batch_008|finalize')
    finally:
        if lock: lock.close()

if __name__=='__main__':
    try: main()
    except Exception as exc:
        print('CTLE-Path stage4b: '+str(exc),file=sys.stderr); sys.exit(1)
