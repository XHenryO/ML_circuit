"""Stage 4 test adapter: reuse original Multi-path v0.3 preflight/render/simulate/collect.
Python 3.6+; NumPy; run from Inverse-main. Never edits historical output.
"""
import csv
import errno
import time
import json
import math
import os
import shutil
import sys
from pathlib import Path
import numpy as np
import ctle_multi_path_lhs as old

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / 'dataset' / 'setup' / 'stage4' / 'test' / 'CTLE-Path'
N, SEED = 10, 42
FIELDS = old.FIELDS
BOUNDS = ((3e-7,2.7e-6),(30e-9,216e-9),(3e-7,2.7e-6),(30e-9,216e-9),
          (100.,600.),(50.,1000.),(10e-15,300e-15),(100e-6,1500e-6),
          (3000.,7000.),(300e-15,900e-15),(30e-6,100e-6))
BUILD_ORIGINAL = old.build_plan
METRIC_FIELDS = ['sample_id','ac_data_pass','peaking_db','peak_frequency_hz','peak_location',
                 'lf_gain_db','peak_gain_db','post_peak_3db_frequency_hz','post_peak_3db_status',
                 'gain_10ghz_db','gain_25ghz_db','gain_40ghz_db','gain_50ghz_db','diagnostic_flags']
# These are extraction completeness fields, NOT new electrical validity gates.
MOS_REQUIRED = ('op_path region_raw vg_v vd_v vs_v vb_v vgs_ext_v vds_ext_v vgd_ext_v '
                'vgb_ext_v vbs_ext_v vbd_ext_v vgs_v vds_v vgd_v vgb_v vbs_v vbd_v '
                'vth_v vdsat_v saturation_margin_v id_a gm_s gds_s gmb_s cgs_f cgd_f cdb_f').split()


def plan(topology):
    specs = topology['parameters']
    if tuple(x['field'] for x in specs) != FIELDS or len(FIELDS) != 11:
        raise ValueError('Original parameter mapping changed')
    for i, (s, bounds) in enumerate(zip(specs, BOUNDS)):
        if not all(math.isclose(s[k], v, rel_tol=1e-12) for k,v in zip(('min','max'),bounds)):
            raise ValueError('Original formal bounds changed: '+s['field'])
        if i < 4 and not math.isclose(s.get('step',0), (1e-8,1e-9,1e-8,1e-9)[i],rel_tol=1e-12):
            raise ValueError('Geometry grid changed')
    scales = {f: 'linear' if i < 4 else 'log' for i,f in enumerate(FIELDS)}
    if scales != old.LHS_SCALES:
        raise ValueError('Original scales changed')
    p = BUILD_ORIGINAL(topology, count=N, seed=SEED, scales=scales)
    def rename(s):
        return s.replace('MP_', 'MP_TEST_', 1)
    for row in p['samples']:
        row['sample_id'] = rename(row['sample_id'])
    for row in p['duplicate_repairs']:
        row['sample_id'] = rename(row['sample_id'])
    p.update(stage=4, phase='stage4_test', topology='CTLE-Path', sampling_source='global_lhs',
             formal_dataset=False)
    p.pop('baseline',None)
    p.pop('baseline_source',None)
    assert len({tuple(row[f] for f in FIELDS) for row in p['samples']}) == N
    return p


def write_summary(value):
    tmp = DEST / '.summary.tmp'
    old.save_json(tmp,value)
    os.replace(str(tmp),str(DEST/'summary.json'))


def batch_path():
    children = list((DEST/'_work_tmp').glob('lhs_v03_*'))
    if len(children)!=1 or not (children[0]/'CTLE_Work'/'mapping.il').is_file():
        raise ValueError('Missing or ambiguous prepared batch')
    return children[0]


def check_config():
    cfg=old.CFG
    expected={'vdd_v':.9,'vin_cm_v':.5,'vac_per_side_v':.5,'phase_plus_deg':0,
              'phase_minus_deg':180,'source_resistance_per_side_ohm':0,'cl_per_output_f':40e-15,
              'number_of_fingers':8,'multiplicity':1,'corner':'TT','temperature_c':27,'tnom_c':27,
              'f_start_hz':1e5,'f_stop_hz':1e11,'ac_sweep':'log','points_per_decade':200,
              'expected_points':1201,'pdk_library':'tsmcN28','mos_cell':'nmos_rf_ulvt_nw'}
    for k,v in expected.items():
        if cfg[k]!=v:
            raise ValueError('Original config mismatch: '+k)
    if old.GRID.shape!=(1201,):
        raise ValueError('Original frequency grid mismatch')


def verify_rendered(directory, point, topology):
    # All 11 actual declarations must match SI-valued sampling parameters.
    # Original prepare_netlist already validates shared device/passive/source bindings.
    decl={}
    depth=0
    for line in (directory/'input.scs').read_text().splitlines():
        line=line.strip()
        if line.startswith('subckt '): depth+=1
        if line.startswith('ends '): depth-=1
        if depth==0 and line.startswith('parameters '):
            import re
            for k,v in re.findall(r'(\w+)\s*=\s*(\S+)',line):
                if k in decl: raise ValueError('Duplicate top-level declaration: '+k)
                decl[k]=v
    for spec in topology['parameters']:
        if not math.isclose(float(decl[spec['netlist']]),point[spec['field']],rel_tol=1e-14):
            raise ValueError('Rendered parameter mismatch: '+spec['field'])


def prepare():
    check_config()
    plan(old.SPEC['topology'])
    # Exclusive mkdir prevents overwriting previous success OR failed runs.
    DEST.parent.mkdir(parents=True,exist_ok=True)
    DEST.mkdir()
    try:
        work_root=DEST/'_work_tmp'
        work_root.mkdir()
        write_summary(dict(stage='stage4_test',topology='CTLE-Path',formal_dataset=False,
                           planned=N,status='preparing',seed=SEED))
        old.build_plan=plan
        os.environ['CTLE_MULTI_PATH_OUTPUT']=str(work_root)
        batch=old.prepare()
        work=batch/'CTLE_Work'
        top=old.load_json(work/'topology.json')
        p=top['sweep']
        if len(top['devices'])!=4 or len(p['samples'])!=N:
            raise ValueError('Expected four MOS and exactly ten samples')
        for row in p['samples']:
            verify_rendered(work/old.SECTION/row['sample_id'],row,top)
        cfg=old.load_json(work/'config.json')
        cfg.update(stage=4,phase='stage4_test',topology='CTLE-Path',formal_dataset=False,
                   sampling_method='global_lhs',lhs_sample_count=N,seed=SEED)
        old.save_json(work/'config.json',cfg)
        top['config_sha256']=old.digest(work/'config.json')
        top['directory_name']='CTLE-Path'
        old.save_json(work/'topology.json',top)
        write_summary(dict(stage='stage4_test',topology='CTLE-Path',formal_dataset=False,
                           planned=N,status='prepared',seed=SEED))
        print(str(batch),flush=True)
    except Exception as exc:
        write_summary(dict(stage='stage4_test',topology='CTLE-Path',formal_dataset=False,
                           planned=N,status='prepare_failed',seed=SEED,error=str(exc),temporary_files_retained=True))
        raise
    return 0


def simulate(index):
    batch=batch_path()
    p=old.batch_plan(batch)
    if not 1<=index<=N or p['sample_count']!=N:
        raise ValueError('Only ten test samples permitted')
    directory=batch/'CTLE_Work'/old.SECTION/p['samples'][index-1]['sample_id']
    if (directory/'console.log').exists() or (directory/'execution.json').exists():
        raise ValueError('Refusing to rerun existing sample: '+directory.name)
    try:
        return old.simulate(batch,index)
    except Exception as exc:
        # Preserve explicit execution status even if Popen itself failed.
        old.save_json(directory/'execution.json',dict(status='sim_error',seconds=None,returncode=None,error=str(exc)))
        print(str(exc),file=sys.stderr)
        return 1


def metrics(sid, response, ac_status):
    r=dict.fromkeys(METRIC_FIELDS)
    r.update(sample_id=sid,ac_data_pass=ac_status,post_peak_3db_status='ac_invalid',diagnostic_flags='')
    if response is None:
        return r
    f=old.GRID
    amp=np.abs(response)
    with np.errstate(divide='ignore',invalid='ignore'):
        db=20*np.log10(amp)
    def finite(x): return float(x) if np.isfinite(x) else None
    k=int(np.argmax(amp))
    flags=[]
    if np.any(amp==0): flags.append('ZERO_MAGNITUDE')
    if not np.isfinite(db[0]) or db[0]<-60: flags.append('VERY_LOW_LF_GAIN')
    if np.count_nonzero(amp==amp[k])>1: flags.append('TIED_PEAK_FIRST_USED')
    if not np.isfinite(db[k]): flags.append('ZERO_RESPONSE')
    pk='low_boundary' if k==0 else 'high_boundary' if k==len(f)-1 else 'internal'
    r.update(lf_gain_db=finite(db[0]),peak_gain_db=finite(db[k]),peak_frequency_hz=float(f[k]),peak_location=pk)
    if np.isfinite(db[0]) and np.isfinite(db[k]):
        r['peaking_db']=float(db[k]-db[0])
        if r['peaking_db']>30: flags.append('LARGE_PEAKING')
    if not np.isfinite(db[k]):
        r['post_peak_3db_status']='undefined_zero_peak'
    elif k==len(f)-1:
        r['post_peak_3db_status']='peak_at_upper_boundary'
    else:
        threshold=db[k]-3.
        # Interpolate on log frequency, in dB; if endpoint is zero use
        # linear magnitude vs log frequency to avoid infinite dB arithmetic.
        hits=np.flatnonzero(db[k+1:]<=threshold)
        if len(hits):
            j=k+1+int(hits[0]); a=j-1
            if np.isfinite(db[j]):
                t=(threshold-db[a])/(db[j]-db[a])
            else:
                t=(amp[k]*10**(-3./20)-amp[a])/(amp[j]-amp[a])
                flags.append('ZERO_ENDPOINT_MAG_INTERPOLATION')
            r['post_peak_3db_frequency_hz']=float(10**(np.log10(f[a])+t*(np.log10(f[j])-np.log10(f[a]))))
            r['post_peak_3db_status']='crossed_at_upper_boundary' if j==len(f)-1 and db[j]==threshold else 'crossed'
        else: r['post_peak_3db_status']='not_reached_by_100ghz'
    for ghz in (10,25,40,50):
        target=ghz*1e9
        j=int(np.searchsorted(f,target)); a=max(0,j-1)
        if math.isclose(f[j],target,rel_tol=1e-12): val=db[j]
        else:
            t=(np.log10(target)-np.log10(f[a]))/(np.log10(f[j])-np.log10(f[a]))
            if np.isfinite(db[a]) and np.isfinite(db[j]): val=db[a]+t*(db[j]-db[a])
            else:
                m=amp[a]+t*(amp[j]-amp[a]); val=20*np.log10(m) if m>0 else -np.inf
                flags.append('ZERO_ENDPOINT_MAG_INTERPOLATION')
        r['gain_%dghz_db'%ghz]=finite(val)
    r['diagnostic_flags']=';'.join(sorted(set(flags)))
    return r


def csv_write(path,fields,rows):
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for row in rows:
            if any(isinstance(v,float) and not math.isfinite(v) for v in row.values()):
                raise ValueError('Nonfinite numeric CSV value: '+str(path))
            writer.writerow(row)


def csv_read(path):
    with path.open(newline='',encoding='utf-8') as stream: return list(csv.DictReader(stream))


def verify_saved(root, tables, ac_ids, array, top):
    data=root/'data'
    p=old.load_json(root/'sampling_plan.json')
    ids=[row['sample_id'] for row in p['samples']]
    if ids!=['MP_TEST_%06d'%i for i in range(1,N+1)]: raise ValueError('Plan IDs mismatch')
    for key,rows in tables.items():
        observed=csv_read(data/(key+'.csv'))
        if len(observed)!=len(rows): raise ValueError('CSV row count mismatch: '+key)
        # Full round-trip of every field, including OP and diagnostics.
        for actual,expected in zip(observed,rows):
            if actual!={k:'' if v is None else str(v) for k,v in expected.items()}:
                # DictWriter fills unspecified optional OP columns with blanks.
                if any(actual.get(k)!=('' if v is None else str(v)) for k,v in expected.items()) or any(v!='' for k,v in actual.items() if k not in expected):
                    raise ValueError('CSV contents mismatch: '+key)
        if key=='mos_op':
            if [(r['sample_id'],r['device_name']) for r in observed]!=[(sid,d['name']) for sid in ids for d in top['devices']]:
                raise ValueError('MOS identity mismatch')
        elif [r['sample_id'] for r in observed]!=ids:
            raise ValueError('CSV sample order mismatch: '+key)
    if not np.array_equal(np.load(data/'frequency.npy',allow_pickle=False),old.GRID): raise ValueError('Frequency grid mismatch')
    with np.load(data/'ac_response.npz',allow_pickle=False) as z:
        if set(z.files)!={'sample_ids','H_real','H_imag'} or z['sample_ids'].tolist()!=ac_ids or z['sample_ids'].dtype.kind!='U' or z['sample_ids'].dtype.itemsize//4<14:
            raise ValueError('NPZ identity/schema mismatch')
        if not np.array_equal(z['H_real'],array.real) or not np.array_equal(z['H_imag'],array.imag): raise ValueError('NPZ AC mismatch')
    saved=old.load_json(root/'topology.json')
    for name,key in [('config.json','config_sha256'),('template.scs','template_sha256'),('sampling_plan.json','sampling_plan_sha256'),('mapping.il','mapping_sha256')]:
        if old.digest(root/name)!=saved[key]: raise ValueError('Hash mismatch: '+name)


def finish():
    batch=batch_path(); work=batch/'CTLE_Work'; tmp=DEST/'_work_tmp'; stage=tmp/'publish'
    summary=dict(stage='stage4_test',topology='CTLE-Path',formal_dataset=False,planned=N,seed=SEED,status='collecting')
    try:
        stage.mkdir(); (stage/'data').mkdir()
        top=old.load_json(work/'topology.json'); p=old.batch_plan(batch)
        if old.digest(work/'config.json')!=top['config_sha256'] or old.digest(work/'template.scs')!=top['template_sha256']:
            raise ValueError('Source hash mismatch')
        tables={k:[] for k in old.SPEC['headers']}; tables.update(response_metrics=[],sampling_manifest=[])
        ac_ids=[]; responses=[]; issues={}; attempts=0; completed=0; execution_completed=0; op_complete=0; op_valid=0
        for expected in p['samples']:
            sid=expected['sample_id']; directory=work/old.SECTION/sid
            verify_rendered(directory,expected,top)
            execution=old.load_json(directory/'execution.json') if (directory/'execution.json').exists() else {}
            attempted=bool(execution); attempts+=int(attempted)
            execution_completed+=int(execution.get('status')=='completed')
            point,mos,circuit,v,response=old.collect(directory,top)
            if point!=expected or circuit['sample_id']!=sid or v['sample_id']!=sid or [(r['sample_id'],r['device_name']) for r in mos]!=[(sid,d['name']) for d in top['devices']]: raise ValueError('Identity mismatch: '+sid)
            for device,row in zip(top['devices'],mos):
                if row['op_path']:
                    if device['op_path'] not in (None,row['op_path']): raise ValueError('Inconsistent OP hierarchy')
                    device['op_path']=row['op_path']
            missing=[row['device_name']+'.'+k for row in mos for k in MOS_REQUIRED if row.get(k) is None]
            missing += [k for k in old.SPEC['headers']['circuit_op'].split(',') if k not in ('i_ibias1_a','i_ibias2_a','i_ibiass1_a','i_ibiass2_a') and circuit.get(k) is None]
            missing += [e['csv_field'] for e in top['bias_sources'] if circuit.get(e['csv_field']) is None]
            complete_op=not missing and v['dc_success']=='pass' and v['op_data_pass']=='pass'
            op_complete+=int(complete_op); op_valid+=int(v['dc_operating_valid']=='pass'); completed+=int(v['run_status']=='completed')
            if response is not None: ac_ids.append(sid); responses.append(response)
            m=metrics(sid,response,v['ac_data_pass'])
            log=(directory/'extraction.log').read_text(errors='replace') if (directory/'extraction.log').is_file() else ''
            reasons=[]
            if not attempted or v['run_status']!='completed' or response is None: reasons.append('simulation_or_ac_incomplete')
            if not complete_op: reasons.append('op_extraction_incomplete')
            if log.strip(): reasons.append('extraction_log_nonempty')
            if reasons:
                issues[sid]=dict(reasons=reasons,missing_op_fields=missing)
                # Copy raw data only for problematic samples, before deleting scratch.
                diag=stage/'diagnostics'/sid
                diag.parent.mkdir(exist_ok=True)
                shutil.copytree(str(directory),str(diag))
                old.save_json(diag/'diagnostic.json',issues[sid])
            manifest=dict(point,topology='CTLE-Path',stage='stage4_test',sampling_source='global_lhs',seed=SEED,
                          attempted=str(attempted).lower(),spectre_status=execution.get('status','not_attempted'),
                          run_status=v['run_status'],ac_data_pass=v['ac_data_pass'],op_data_pass=v['op_data_pass'],
                          op_extraction_complete=str(complete_op).lower(),dc_operating_valid=v['dc_operating_valid'],
                          diagnostic_retained=str(bool(reasons)).lower())
            for key,rows in [('parameters',[point]),('mos_op',mos),('circuit_op',[circuit]),('validation',[v]),('response_metrics',[m]),('sampling_manifest',[manifest])]: tables[key].extend(rows)
            print(sid,v['run_status'],'AC='+v['ac_data_pass'],'OP_complete='+str(complete_op),flush=True)
        top.pop('sweep'); top['sampling_plan_file']='sampling_plan.json'; top['mapping_file']='mapping.il'
        p['metrics_definition']={'lf_gain':'20log10|H(100 kHz)|','peak':'global maximum; first grid point on ties; no smoothing',
            'peaking':'peak gain minus LF gain; blank if undefined','post_peak_3db':'first descending crossing of global peak minus 3 dB, interpolated in dB vs log10(f); zero endpoint uses linear magnitude vs log10(f)',
            'fixed_frequency_gain':'interpolate dB vs log10(f); zero endpoint uses magnitude interpolation','diagnostic_thresholds_only':{'very_low_lf_gain_db':-60,'large_peaking_db':30},'zero_magnitude':'undefined dB stored blank; complex response retained'}
        old.save_json(stage/'sampling_plan.json',p)
        for name in ('config.json','template.scs','mapping.il'): shutil.copyfile(str(work/name),str(stage/name))
        top['sampling_plan_sha256']=old.digest(stage/'sampling_plan.json'); top['mapping_sha256']=old.digest(stage/'mapping.il')
        old.save_json(stage/'topology.json',top)
        for key,rows in tables.items():
            fields=old.SPEC['headers'][key].split(',') if key in old.SPEC['headers'] else METRIC_FIELDS if key=='response_metrics' else ['sample_id']+list(FIELDS)+['topology','stage','sampling_source','seed','attempted','spectre_status','run_status','ac_data_pass','op_data_pass','op_extraction_complete','dc_operating_valid','diagnostic_retained']
            csv_write(stage/'data'/(key+'.csv'),fields,rows)
        array=np.asarray(responses,dtype=np.complex128).reshape(len(responses),1201)
        np.save(stage/'data'/'frequency.npy',old.GRID,allow_pickle=False)
        np.savez_compressed(stage/'data'/'ac_response.npz',sample_ids=np.asarray(ac_ids,dtype='U32'),H_real=array.real,H_imag=array.imag)
        expected_ac=[v['sample_id'] for v in tables['validation'] if v['ac_data_pass']=='pass']
        if expected_ac!=ac_ids: raise ValueError('AC membership mismatch')
        verify_saved(stage,tables,ac_ids,array,top)
        for item in stage.iterdir():
            if (DEST/item.name).exists(): raise ValueError('Refusing to overwrite '+item.name)
        for item in list(stage.iterdir()): item.rename(DEST/item.name)
        verify_saved(DEST,tables,ac_ids,array,top)
        success=attempts==N and completed==N and len(ac_ids)==N and op_complete==N and not issues
        summary.update(status='completed' if success else 'completed_with_issues',attempted=attempts,spectre_completed=execution_completed,
                       completed=completed,ac_valid=len(ac_ids),op_extraction_complete=op_complete,
                       provisional_dc_operating_valid=op_valid,mos_rows=len(tables['mos_op']),
                       diagnostic_samples=list(issues),diagnostics=issues,integrity_verified=True,
                       cleanup_status='pending',temporary_files_retained=True)
        summary['published_sha256']=published_hashes()
        write_summary(summary)
        # OCEAN is still alive when it calls finish. Never delete its PSF here.
        print('Final data verified. After OCEAN exits, run: python3 script/ctle_path_stage4_test.py cleanup',flush=True)
        return 0 if success else 1
    except Exception as exc:
        summary.update(status='finish_failed',error=str(exc),temporary_files_retained=tmp.exists())
        write_summary(summary)
        raise



DATA_FILES = ('frequency.npy','ac_response.npz','parameters.csv','circuit_op.csv',
              'mos_op.csv','validation.csv','response_metrics.csv','sampling_manifest.csv')
ROOT_FILES = ('config.json','topology.json','sampling_plan.json','template.scs','mapping.il')


def published_hashes():
    names=list(ROOT_FILES)+['data/'+x for x in DATA_FILES]
    # Include retained diagnostics if any, to guard deletion of the original scratch copy.
    diagnostic=DEST/'diagnostics'
    if diagnostic.exists():
        names.extend(str(p.relative_to(DEST)) for p in sorted(diagnostic.rglob('*')) if p.is_file())
    return {name:old.digest(DEST/name) for name in names}


def validate_published(summary):
    # Supports the original script's verified-but-cleanup-failed output. Does not
    # require any of the scratch files, which may already have been partly deleted.
    if (summary.get('stage')!='stage4_test' or summary.get('topology')!='CTLE-Path'
        or summary.get('formal_dataset') is not False or summary.get('planned')!=N
        or summary.get('seed')!=SEED or summary.get('integrity_verified') is not True):
        raise ValueError('Refusing cleanup: no verified published test dataset')
    if summary.get('status') not in ('completed','completed_with_issues','finish_failed'):
        raise ValueError('Refusing cleanup: unexpected summary status')
    if summary.get('cleanup_status') not in ('pending','failed','complete'):
        raise ValueError('Refusing cleanup: no recognized cleanup checkpoint')
    if summary['status']=='finish_failed' and summary['cleanup_status']=='pending':
        # Original version only reaches this state after publication/verification,
        # but require a cleanup-related error instead of accepting arbitrary failures.
        if not any(x in str(summary.get('error','')).lower() for x in
                   ('directory not empty','device or resource busy','stale file handle','permission denied','no such file or directory')):
            raise ValueError('Refusing cleanup: original failure not identified as filesystem cleanup')
    top=old.load_json(DEST/'topology.json')
    p=old.load_json(DEST/'sampling_plan.json')
    if (top.get('directory_name')!='CTLE-Path' or len(top['devices'])!=4
        or p.get('phase')!='stage4_test' or p.get('formal_dataset') is not False):
        raise ValueError('Published topology or plan mismatch')
    ids=['MP_TEST_%06d'%i for i in range(1,N+1)]
    if [r['sample_id'] for r in p['samples']]!=ids:
        raise ValueError('Published plan IDs mismatch')
    data=DEST/'data'
    tables={name:csv_read(data/(name+'.csv')) for name in
            ('parameters','circuit_op','mos_op','validation','response_metrics','sampling_manifest')}
    v=tables['validation']; m=tables['sampling_manifest']
    ac_ids=[r['sample_id'] for r in v if r['ac_data_pass']=='pass']
    for expected,actual,manifest in zip(p['samples'],tables['parameters'],m):
        for field in FIELDS:
            if float(actual[field])!=float(expected[field]) or float(manifest[field])!=float(expected[field]):
                raise ValueError('Published parameter mismatch: '+expected['sample_id']+' '+field)
        if (manifest['topology']!='CTLE-Path' or manifest['stage']!='stage4_test'
            or manifest['sampling_source']!='global_lhs' or int(manifest['seed'])!=SEED):
            raise ValueError('Published manifest provenance mismatch')
    for a,b,c in zip(v,m,tables['response_metrics']):
        if any(a[k]!=b[k] for k in ('ac_data_pass','op_data_pass','run_status','dc_operating_valid')) or a['ac_data_pass']!=c['ac_data_pass']:
            raise ValueError('Published validation/manifest/metrics status mismatch')
    with np.load(data/'ac_response.npz',allow_pickle=False) as z:
        real=z['H_real']; imag=z['H_imag']
        if real.shape!=(len(ac_ids),1201) or imag.shape!=real.shape or not np.isfinite(real).all() or not np.isfinite(imag).all():
            raise ValueError('Published AC shape or finite-value check failed')
        array=real+1j*imag
    verify_saved(DEST,tables,ac_ids,array,top)
    counts={'attempted':sum(r['attempted']=='true' for r in m),
            'spectre_completed':sum(r['spectre_status']=='completed' for r in m),
            'completed':sum(r['run_status']=='completed' for r in v),
            'ac_valid':len(ac_ids),
            'op_extraction_complete':sum(r['op_extraction_complete']=='true' for r in m),
            'provisional_dc_operating_valid':sum(r['dc_operating_valid']=='pass' for r in v),
            'mos_rows':len(tables['mos_op'])}
    if any(summary.get(k)!=n for k,n in counts.items()):
        raise ValueError('Published counts do not match summary')
    diag_ids=[r['sample_id'] for r in m if r['diagnostic_retained']=='true']
    if diag_ids!=summary.get('diagnostic_samples'):
        raise ValueError('Diagnostic manifest mismatch')
    for sid in diag_ids:
        if not (DEST/'diagnostics'/sid/'diagnostic.json').is_file():
            raise ValueError('Missing retained diagnostic: '+sid)
    hashes=published_hashes()
    if 'published_sha256' in summary and hashes!=summary['published_sha256']:
        raise ValueError('Published files changed after verification; refusing cleanup')
    return hashes


def cleanup():
    # Invoke only from the terminal AFTER ocean has returned. Never from OCEAN.
    summary=old.load_json(DEST/'summary.json')
    hashes=validate_published(summary)
    tmp=DEST/'_work_tmp'
    if tmp.is_symlink() or (tmp.exists() and not tmp.is_dir()):
        raise ValueError('Refusing unexpected scratch path')
    if summary.get('cleanup_status')=='complete' and tmp.exists():
        raise ValueError('Unexpected scratch directory after completed cleanup')
    if summary.get('cleanup_status')=='complete':
        print('Cleanup already complete; published files verified.',flush=True)
        return 0
    success=(summary['attempted']==N and summary['completed']==N and summary['ac_valid']==N
             and summary['op_extraction_complete']==N and not summary['diagnostic_samples'])
    if 'error' in summary:
        summary.setdefault('previous_cleanup_error',summary.pop('error'))
    summary.update(status='completed' if success else 'completed_with_issues',
                   published_sha256=hashes,cleanup_status='pending',temporary_files_retained=tmp.exists())
    write_summary(summary)
    # Only transient filesystem failures are retried. Do not ignore deletion errors.
    transient={errno.ENOTEMPTY,errno.EBUSY,errno.ENOENT,errno.EAGAIN,getattr(errno,'ESTALE',116)}
    try:
        for attempt in range(6):
            if not tmp.exists(): break
            try:
                shutil.rmtree(str(tmp))
                break
            except OSError as exc:
                if attempt==5 or exc.errno not in transient: raise
                time.sleep(min(0.5*(2**attempt),4.0))
        if tmp.exists(): raise OSError('Scratch directory still exists after cleanup')
        if published_hashes()!=hashes: raise ValueError('Published files changed during cleanup')
    except Exception as exc:
        summary.update(cleanup_status='failed',cleanup_error=str(exc),temporary_files_retained=tmp.exists())
        write_summary(summary)
        raise
    summary.pop('cleanup_error',None)
    summary.update(cleanup_status='complete',temporary_files_retained=False)
    write_summary(summary)
    print('CTLE-Path: published data verified; temporary directory removed.',flush=True)
    return 0


def main():
    args=sys.argv[1:]
    if args==['plan']:
        check_config(); print(json.dumps(plan(old.SPEC['topology']),indent=2,allow_nan=False)); return 0
    if args==['prepare']: return prepare()
    if len(args)==2 and args[0]=='simulate': return simulate(int(args[1]))
    if args==['finish']: return finish()
    if args==['cleanup']: return cleanup()
    raise ValueError('Usage: ctle_path_stage4_test.py plan|prepare|simulate N|finish|cleanup')

if __name__=='__main__':
    try: sys.exit(main())
    except Exception as exc:
        print('CTLE-Path stage4 test: '+str(exc),file=sys.stderr)
        sys.exit(1)
