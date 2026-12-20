#!/usr/bin/env python3
"""CTLE-IND Stage 4C frozen-candidate runner. Requires the unchanged Stage 4B helper.
Commands: run, status, verify, finalize, cleanup, guard, prepare, next, simulate,
needs_extract, mark_extract, complete, finish. No sampler import/call occurs here.
"""
import collections
import contextlib
import copy
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import uuid

import numpy as np
import ctle_ind_stage4b as core

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
BASE = PROJECT / 'dataset/setup/stage4'
PRE = BASE / 'stage4c_preflight'
PRIVATE = PRE / 'private_blind'
SOURCE = BASE / 'CTLE-IND/stage4b'
DEV = BASE / 'CTLE-IND/stage4c'
BLIND = PRIVATE / 'stage4c_runs/CTLE-IND'
SETTINGS = ROOT / 'ctle_ind_stage4c_v01.json'
TOPOLOGY = 'CTLE-IND'
FIELDS = core.FIELDS
BATCHES = {'development':['development_%03d'%i for i in range(1,10)], 'blind':['blind_001']}
DATA = core.DATA
META = ('config.json','topology.json','sampling_plan.json','template.scs','mapping.il')
EXTRA = ['frozen_uid','actual_uid','replacement_for_uid','attempt_number','split','original_frozen_uid']
MANIFEST = core.MANIFEST + EXTRA

def fail(message): raise ValueError(message)
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path): return json.loads(path.read_text(encoding='utf-8'))
def save(path, obj): core.atomic_json(path,obj)
def safe_uid(uid):
    if not isinstance(uid,str) or not re.fullmatch(r'CTLE-IND\|stage4c\|IND_4C_[DBR]_[A-Za-z0-9_]+',uid): fail('Invalid frozen UID')
    return uid.rsplit('|',1)[-1]
def target(split):
    if split not in BATCHES: fail('Invalid split')
    return DEV if split=='development' else BLIND

def assert_private():
    if PRIVATE.is_symlink() or BLIND.is_symlink(): fail('Private path cannot be a symlink')
    PRIVATE.mkdir(mode=0o700,parents=True,exist_ok=True)
    os.chmod(str(PRIVATE),0o700)
    git=PROJECT.parent/'.git'
    if git.exists():
        for name in ('blind_manifest.jsonl','private_seeds.json','reserve_manifest.jsonl',
                     'stage4c_runs/CTLE-IND/private_probe'):
            r=subprocess.run(['git','check-ignore','-q',str(PRIVATE/name)],cwd=str(PROJECT.parent))
            if r.returncode: fail('private_blind is not Git ignored: '+name)
        tracked=subprocess.run(['git','ls-files','--',str(PRIVATE)],cwd=str(PROJECT.parent),
                               stdout=subprocess.PIPE,stderr=subprocess.PIPE,universal_newlines=True)
        if tracked.returncode or tracked.stdout.strip(): fail('Private directory contains Git tracked files')

def read_rows(path):
    if not path.is_file(): fail('Frozen manifest missing: '+str(path))
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

def canonical_rows(rows):
    # Exact serialization used by stage4c_preflight_generate.render().
    return ''.join(json.dumps(row,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n'
                   for row in rows).encode('utf-8')

def verified_manifests(conf,report,kinds=('development','blind','reserve')):
    record=next((x for x in report['groups'] if x['topology']==TOPOLOGY),None)
    if record is None: fail('CTLE-IND preflight result missing')
    paths={'development':PRE/'development_manifest.jsonl',
           'blind':PRIVATE/'blind_manifest.jsonl',
           'reserve':PRIVATE/'reserve_manifest.jsonl'}
    global_keys={'development':'development_sha256','blind':'blind_sha256',
                 'reserve':'reserve_sha256'}
    local_keys={'development':'development_manifest_sha256',
                'blind':'blind_manifest_sha256','reserve':'reserve_sha256'}
    config_keys={'development':'development_manifest_sha256',
                 'blind':'blind_manifest_sha256','reserve':'reserve_manifest_sha256'}
    expected_global={'development':report.get('development_count'),
                     'blind':report.get('blind_count'),
                     'reserve':report.get('reserve_unscheduled_count')}
    expected_local={'development':record.get('development'),
                    'blind':record.get('blind'),'reserve':record.get('reserve_n')}
    filtered={}
    for kind in kinds:
        path=paths[kind]
        if not path.is_file(): fail('Global '+kind+' manifest missing')
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=report[global_keys[kind]]:
            fail('Global '+kind+' manifest SHA-256 mismatch')
        lines=raw.splitlines()
        if len(lines)!=expected_global[kind]: fail('Global '+kind+' row count mismatch')
        # The global file is already authenticated. Its generator writes compact
        # JSONL, so parsing unrelated topologies for every worker is unnecessary.
        subset=[json.loads(line) for line in lines if b'"topology":"CTLE-IND"' in line]
        if any(row.get('topology')!=TOPOLOGY for row in subset): fail('Topology filter mismatch')
        local_hash=hashlib.sha256(canonical_rows(subset)).hexdigest()
        if len(subset)!=expected_local[kind] or local_hash!=record[local_keys[kind]] or local_hash!=conf[config_keys[kind]]:
            fail('CTLE-IND '+kind+' canonical manifest SHA-256 mismatch')
        filtered[kind]=subset
    return filtered

def frozen():
    assert_private()
    conf=load(SETTINGS); report=load(PRE/'preflight_results.json'); pc=PRE/'stage4c_preflight_config.json'
    if sha(pc)!=conf['preflight_config_sha256'] or report['status']=='FAIL': fail('Preflight configuration/report mismatch')
    record=next(x for x in report['groups'] if x['topology']==TOPOLOGY)
    if (record['development_manifest_sha256'],record['blind_manifest_sha256'],record['reserve_sha256'],record['template_sha256'],record['topology_sha256']) != tuple(conf[k] for k in ('development_manifest_sha256','blind_manifest_sha256','reserve_manifest_sha256','template_sha256','topology_sha256')): fail('Preflight record differs from Stage 4C config')
    if sha(SOURCE/'template.scs')!=conf['template_sha256'] or sha(SOURCE/'topology.json')!=conf['topology_sha256']: fail('Stage 4B source changed')
    allrows=verified_manifests(conf,report)
    validation=load(PRE/'validation_report.json')
    if validation.get('offline_checks_status')!='PASS' or any(v['failed'] for v in validation['checks'].values()): fail('Independent preflight validation failed')
    mapping=load(PRE/'netlist_mapping_review.json')
    ind=[x for x in mapping if '/CTLE-IND/' in x['template']]
    if not ind or any(not x.get('used') or not x.get('declared') for x in ind): fail('Frozen netlist mapping review failed')
    if [len(allrows[x]) for x in ('development','blind','reserve')]!=[4500,500,384]: fail('Frozen candidate counts wrong')
    preconf=next(x for x in load(pc)['topologies'] if x['topology']==TOPOLOGY)
    specs={g['name']:g for g in preconf['groups']}
    if {g['name']: [g['development_count'],g['blind_count']] for g in specs.values()}!=conf['groups']: fail('Frozen quotas differ from configuration')
    counts=collections.Counter(); batches=collections.Counter(); uids=set(); params=set(); reserves=collections.defaultdict(list)
    for kind,rows in allrows.items():
        for x in rows:
            uid=x['uid']; safe_uid(uid)
            if uid in uids or x['candidate_id']!=uid.rsplit('|',1)[-1]: fail('UID collision or mismatch')
            uids.add(uid)
            group=x['group']; split=x['split']; batch=x['batch_id']; p=x['parameters_si']
            if group not in specs or x['config_sha256']!=conf['preflight_config_sha256'] or set(p)!=set(FIELDS): fail('Frozen identity/fields/config mismatch')
            if kind=='reserve':
                if split!='reserve_unscheduled' or batch!='unscheduled_reserve' or x.get('reserve_for') not in BATCHES: fail('Reserve identity mismatch')
                reserves[(x['reserve_for'],group)].append(x)
            else:
                if split!=kind or batch not in BATCHES[kind] or not x['candidate_id'].startswith('IND_4C_'+('D' if kind=='development' else 'B')+'_'): fail('Candidate split/batch mismatch')
                counts[kind,group]+=1; batches[batch]+=1
            for field,sp in specs[group]['parameter_bounds'].items():
                value=p[field]
                if not isinstance(value,(int,float)) or not math.isfinite(value) or not (sp['lower']-1e-20<=value<=sp['upper']+1e-20): fail('Frozen SI bound mismatch')
                if sp['unit'] not in {'m','ohm','F','A','H'}: fail('Unknown SI unit')
                if sp['quantization_step']:
                    n=(value-sp['lower'])/sp['quantization_step']
                    if abs(n-round(n))>1e-6: fail('Geometry quantization mismatch')
            key=tuple(format(float(p[k]),'.15g') for k in FIELDS)
            if key in params: fail('Duplicate 7D candidate')
            params.add(key)
    if any(counts[split,g]!=n[i] for g,n in conf['groups'].items() for i,split in enumerate(('development','blind'))): fail('Group quota mismatch')
    if any(batches[b]!=500 for s in BATCHES for b in BATCHES[s]): fail('Batch size mismatch')
    for (split,g),rs in reserves.items():
        if len(rs)!=32 or sorted(r['reserve_order_within_split'] for r in rs)!=list(range(1,33)) or any((r['group_index']%2==1)!=(split=='development') for r in rs): fail('Reserve order mismatch')
        rs.sort(key=lambda r:r['reserve_order_within_split'])
    if set(reserves)!={(split,g) for split in BATCHES for g in conf['groups']}: fail('Missing reserve group')
    return conf,allrows,reserves

def init_core():
    c=load(SOURCE/'config.json')
    core.set_config(c,core.HEADER)
    core.SPEC['headers']['validation']+=',numeric_op_pass'
    t=load(SOURCE/'topology.json')
    return c,t

def deck(p,t):
    c,_=init_core()
    # The Stage 4B template is a circuit fragment: declaration injection is required.
    source=(target('development')/'template.scs')
    if not source.is_file(): source=SOURCE/'template.scs'
    lines=core.logical_lines(source)
    lines=[core.set_attribute(line,'phase',0) if line.startswith('Vin\\+') else line for line in lines]
    symbols={s['netlist']:s['field'] for s in t['parameters']}
    symbols.update({'Vdd':'vdd_v','Vin':'vin_cm_v','Vdc':'vac_per_side_v','CL':'cl_per_output_f'})
    if set(symbols.values())!=set(FIELDS)|{'vdd_v','vin_cm_v','vac_per_side_v','cl_per_output_f'}: fail('Netlist binding incomplete')
    raw='\n'.join(lines)
    if not all(re.search(r'\b'+re.escape(s)+r'\b',raw) for s in symbols): fail('Unused netlist symbol')
    if len(re.findall(r'^L[01]\s+.*?\binductor\s+l=IND\b',raw,re.M))!=2: fail('IND not shared by L0 and L1')
    if not re.search(r'Vin\\-\s+.*phase=180',raw): fail('Negative input phase mismatch')
    # Stage 4B render appends exactly the original 27C DC/AC and precision settings.
    result=core.render(lines,symbols,p,t)
    core.deck_values(result,symbols,p)
    include='include "%s" section=%s\n'%(c['model_include'],c['model_section'])
    return result.replace('simulator lang=spectre\n','simulator lang=spectre\n'+include,1)

def verify_models(c):
    for item in c['provenance']['resolved_model_files']:
        if not Path(item['path']).is_file() or sha(Path(item['path']))!=item['sha256']: fail('Stage 4B model include missing/changed')

def prepare(split):
    conf,allrows,_=frozen(); c,t=init_core(); verify_models(c)
    out=target(split)
    if out.exists():
        p=load(out/'sampling_plan.json')
        if p['frozen_sha256']!=conf[split+'_manifest_sha256'] or p['code_sha256']!=sha(ROOT/'ctle_ind_stage4c.py'): fail('Prepared inputs/code changed')
        if core.hashes(out,('config.json','topology.json','template.scs','mapping.il'))!=p['metadata_sha256']: fail('Prepared metadata changed')
        return p,t
    out.parent.mkdir(parents=True,exist_ok=True)
    st=Path(tempfile.mkdtemp(prefix='.ind_4c_prepare_',dir=str(out.parent)))
    try:
        shutil.copyfile(str(SOURCE/'template.scs'),str(st/'template.scs'))
        cfg=copy.deepcopy(c); cfg.update(stage='stage4c',pilot_n=len(allrows[split]),topology=TOPOLOGY)
        core.save_json(st/'config.json',cfg)
        topo=copy.deepcopy(t); topo.update(sample_prefix='IND_4C_'+('D' if split=='development' else 'B'),sweep={'mode':'ind_stage4c_v01','count':len(allrows[split])})
        topo['config_sha256']=sha(st/'config.json'); core.save_json(st/'topology.json',topo)
        (st/'mapping.il').write_text(core.make_mapping(topo,len(allrows[split])),encoding='utf-8')
        p={'stage':'stage4c','split':split,'count':len(allrows[split]),'frozen_sha256':conf[split+'_manifest_sha256'],'code_sha256':sha(ROOT/'ctle_ind_stage4c.py'),'metadata_sha256':core.hashes(st,('config.json','topology.json','template.scs','mapping.il')),'slots':allrows[split]}
        core.save_json(st/'sampling_plan.json',p)
        core.sync_tree(st)
        st.rename(out); core.fsync_dir(out.parent)
    except BaseException:
        shutil.rmtree(str(st),ignore_errors=True); raise
    return p,topo

def plan(split):
    conf=load(SETTINGS); out=target(split); p=load(out/'sampling_plan.json'); t=load(out/'topology.json')
    if sha(PRE/'stage4c_preflight_config.json')!=conf['preflight_config_sha256']:
        fail('Public frozen inputs changed')
    report=load(PRE/'preflight_results.json')
    checked=verified_manifests(conf,report)
    if p['code_sha256']!=sha(ROOT/'ctle_ind_stage4c.py') or p['frozen_sha256']!=conf[split+'_manifest_sha256'] or p['metadata_sha256']!=core.hashes(out,('config.json','topology.json','template.scs','mapping.il')): fail('Prepared Stage 4C plan changed')
    if p['slots']!=checked[split]: fail('Prepared slot candidates changed')
    init_core()
    reserve=collections.defaultdict(list)
    for row in checked['reserve']:
        if row['reserve_for']==split:
            reserve[(split,row['group'])].append(row)
    for rows in reserve.values(): rows.sort(key=lambda r:r['reserve_order_within_split'])
    return p,t,reserve

def state_path(split,b,slot): return target(split)/'_state'/b/('%03d.json'%slot)
def slot_row(split,b,slot):
    p,_,_=plan(split)
    rr=[r for r in p['slots'] if r['batch_id']==b]
    if len(rr)!=500 or not 1<=slot<=500: fail('Slot/batch mismatch')
    return rr[slot-1]
def state(split,b,slot):
    row=slot_row(split,b,slot); path=state_path(split,b,slot)
    if path.exists():
        s=load(path)
        if s['original_uid']!=row['uid']: fail('Slot state changed')
        return s
    s={'original_uid':row['uid'],'active_uid':row['uid'],'attempts':[],'accepted_uid':None}
    path.parent.mkdir(parents=True,exist_ok=True); save(path,s); return s

def by_uid(split,uid):
    p,_,res=plan(split)
    found=[r for r in p['slots'] if r['uid']==uid]
    if not found: found=[r for rs in res.values() for r in rs if r['uid']==uid and r['reserve_for']==split]
    if len(found)!=1: fail('Unknown frozen UID')
    return found[0]
def raw_dir(split,b,uid): return target(split)/'_raw'/b/safe_uid(uid)

def budget_info(split):
    # Development reports contain no private blind counts; the private blind
    # report can include both splits to monitor the 50-attempt topology budget.
    splits=('development',) if split=='development' else ('development','blind')
    failures=0
    for identity in splits:
        root=target(identity)/'_state'
        if root.is_dir():
            for path in root.glob('*/*.json'):
                failures+=sum(not row['accepted'] for row in load(path)['attempts'])
    limit=load(SETTINGS)['extra_simulation_budget_topology']
    return {'technical_failures_observed':failures,'extra_simulation_budget_topology':limit,
            'budget_exceeded':failures>limit}

def ensure_deck(split,b,slot):
    row=slot_row(split,b,slot); s=state(split,b,slot)
    if s['accepted_uid']: return None
    uid=s['active_uid']; actual=by_uid(split,uid)
    if actual['group']!=row['group']: fail('Cross-group replacement')
    d=raw_dir(split,b,uid); d.mkdir(parents=True,exist_ok=True)
    q=dict(sample_id=safe_uid(uid),**actual['parameters_si'])
    text=deck(q,load(target(split)/'topology.json'))
    if (d/'input.scs').exists():
        if sha(d/'input.scs')!=hashlib.sha256(text.encode('utf-8')).hexdigest() or load(d/'parameters.json')!=q: fail('Frozen deck changed')
    else:
        if list(d.iterdir()): fail('Uncertain deck directory')
        (d/'input.scs').write_text(text,encoding='utf-8'); core.save_json(d/'parameters.json',q)
    return d

def next_slot(split,b,slot):
    d=ensure_deck(split,b,slot)
    if d is None: print('DONE'); return
    print(str(d)); print(state(split,b,slot)['active_uid'])

def simulate(split,b,slot):
    d=ensure_deck(split,b,slot)
    if d is None: return
    if (d/'execution.json').exists():
        if (d/'psf').exists() and not (d/'extraction_done.json').exists():
            for n in ('ac.tsv','dc.tsv','extraction.log'):
                if (d/n).exists():
                    backup=d/('previous_extraction_'+uuid.uuid4().hex); backup.mkdir(exist_ok=True)
                    for f in ('ac.tsv','dc.tsv','extraction.log'):
                        if (d/f).exists(): (d/f).rename(backup/f)
                    break
        return
    if (d/'running.json').exists():
        previous=load(d/'running.json'); current=core.linux_process_identity(previous['pid'])
        if current and current['start_ticks']==previous['start_ticks'] and current['state']!='Z': fail('Spectre still running; retained raw files')
        fail('Uncertain interrupted Spectre state; retained raw files for inspection')
    if set(x.name for x in d.iterdir())!={'input.scs','parameters.json'}: fail('Uncertain raw files; retained for inspection')
    import time
    started=time.monotonic()
    with (d/'console.log').open('x',encoding='utf-8') as log:
        process=subprocess.Popen(['spectre','input.scs','-format','psfbin','-raw','psf','+log','spectre.log'],cwd=str(d),env=core.cadence_env(),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        identity=core.linux_process_identity(process.pid)
        if identity: save(d/'running.json',identity)
        try: code=process.wait(timeout=core.CFG['timeout_s'])
        except subprocess.TimeoutExpired:
            # Only the directly spawned Spectre process group is stopped.
            import signal
            os.killpg(process.pid,signal.SIGKILL); code=process.wait()
            status='timeout'
        else: status='completed' if code==0 else 'sim_error'
    save(d/'execution.json',{'status':status,'seconds':time.monotonic()-started,'returncode':code})

def needs_extract(split,b,slot):
    d=ensure_deck(split,b,slot)
    if d is None: return 1
    if not (d/'execution.json').exists(): fail('Missing execution marker')
    return 0 if (d/'psf').is_dir() and not (d/'extraction_done.json').exists() else 1

def mark_extract(split,b,slot,ok):
    d=ensure_deck(split,b,slot)
    if (d/'extraction_done.json').exists(): fail('Already extracted')
    if not ok:
        with (d/'extraction.log').open('a') as f: f.write('RESULT_ENUM_ERROR\tOCEAN extraction exception\n')
    save(d/'extraction_done.json',{'ocean_returned':bool(ok)})

def classify(split,b,slot):
    d=ensure_deck(split,b,slot)
    if not (d/'execution.json').exists(): fail('Unfinished attempt')
    ex=load(d/'execution.json')
    if (d/'psf').is_dir() and not (d/'extraction_done.json').exists(): fail('Uncertain extraction state; retained raw files')
    t=load(target(split)/'topology.json')
    try:
        q,mos,circuit,v,h=core.collect(d,t); core.validation_update(v)
    except Exception as error:
        return False, {'technical_reason':'COLLECT_ERROR:'+type(error).__name__}
    issues=[]
    if (d/'extraction.log').exists():
        for line in (d/'extraction.log').read_text(errors='replace').splitlines():
            if line.startswith(('PSF_OPEN_ERROR','RESULT_ENUM_ERROR','DC_RESULT_MISSING','OP_RESULT_MISSING','AC_RESULT_MISSING','DC_EXTRACT_ERROR','OP_EXTRACT_ERROR','AC_EXTRACT_ERROR','OP_PATH_MISSING','BIAS_READ_ERROR','BIAS_NONNUMERIC','BIAS_SOURCE_MISSING','DC_PARSE_ERROR')): issues.append(line)
            if line.startswith(('OP_READ_ERROR','OP_NONNUMERIC')):
                parts=line.split('\t')
                recovered=False
                if len(parts)>=3 and parts[-1] in ('vgd','vgb'):
                    device=next((m for m in mos if m['op_path']==parts[1]),None)
                    recovered=device is not None and device.get(parts[-1]+'_v') is not None
                if not recovered: issues.append(line)
    ok=(ex['status']=='completed' and v['run_status']=='completed' and h is not None and v['op_data_pass']=='pass' and (d/'extraction.log').is_file() and (d/'extraction_done.json').is_file() and load(d/'extraction_done.json')['ocean_returned'] is True and not issues and 'MODEL_RANGE' not in v.get('failure_reason',''))
    if not ok: return False, {'technical_reason':'INVALID_AC_OR_EXTRACTION_OR_OP_MISSING','run_status':v['run_status'],'ac_data_pass':v['ac_data_pass'],'op_data_pass':v['op_data_pass'],'issues':issues}
    if q!=load(d/'parameters.json'): fail('Collected parameters differ')
    return True, {'numeric_op_pass':v['numeric_op_pass']}

def complete(split,b,slot):
    out=target(split); row=slot_row(split,b,slot); s=state(split,b,slot)
    if s['accepted_uid']: return
    uid=s['active_uid']; d=ensure_deck(split,b,slot)
    ok,detail=classify(split,b,slot)
    history=s['attempts']+[{'uid':uid,'accepted':ok,'detail':detail,'deck_sha256':sha(d/'input.scs')}]
    if ok: s.update(attempts=history,accepted_uid=uid)
    else:
        _,_,res=plan(split); used={a['uid'] for a in history}
        for bp in BATCHES[split]:
            folder=out/'_state'/bp
            if folder.exists():
                for path in folder.glob('*.json'):
                    st=load(path); used.update(a['uid'] for a in st['attempts']); used.add(st['active_uid'])
        replacement=next((x for x in res[(split,row['group'])] if x['uid'] not in used),None)
        if replacement is None:
            s.update(attempts=history,active_uid=None); save(state_path(split,b,slot),s)
            fail('Frozen reserve exhausted for '+split+'/'+row['group'])
        s.update(attempts=history,active_uid=replacement['uid'])
    save(state_path(split,b,slot),s)
    if not ok and budget_info(split)['budget_exceeded']:
        print('Stage 4C extra simulation budget exceeded; frozen reserves remain the only permitted replacements',file=sys.stderr)

def rows_for_batch(split,b):
    p,_,_=plan(split)
    return [r for r in p['slots'] if r['batch_id']==b]

def build_batch(split,b):
    out=target(split); p,t,_=plan(split); accepted=[]; tables={k:[] for k in ('parameters','mos_op','circuit_op','validation','response_metrics','sampling_manifest')}; ids=[]; resp=[]; attempts=[]
    for slot,row in enumerate(rows_for_batch(split,b),1):
        s=state(split,b,slot)
        if not s['accepted_uid']: fail('Unfinished slot '+str(slot))
        uid=s['accepted_uid']; d=raw_dir(split,b,uid)
        ok,_=classify(split,b,slot) if s['active_uid']==uid else (False,{})
        if not ok: fail('Accepted result no longer valid')
        point,mos,circuit,v,h=core.collect(d,t); core.validation_update(v)
        if point['sample_id']!=safe_uid(uid): fail('Result UID mismatch')
        ex=load(d/'execution.json'); n=len(s['attempts']); actual=by_uid(split,uid)
        for k,x in (('parameters',[point]),('mos_op',mos),('circuit_op',[circuit]),('validation',[v])): tables[k].extend(x)
        ids.append(point['sample_id']); resp.append(h)
        tables['response_metrics'].append(core.response_metrics(point['sample_id'],h))
        mm=dict(point,topology=TOPOLOGY,stage='stage4c',batch_id=b,sampling_group=row['group'],random_seed='',group_seed='',sampling_method='frozen_preflight_lhs',sampling_config_version='v01',include_in_formal_stage4=True,run_status=v['run_status'],spectre_status=ex['status'],ac_data_pass=v['ac_data_pass'],op_data_pass=v['op_data_pass'],numeric_op_pass=v['numeric_op_pass'],diagnostics_retained=True,diagnostics_path='_raw/'+b+'/'+safe_uid(uid),spectre_returncode=ex['returncode'],extraction_status='pass',frequency_grid_pass=v['frequency_grid_pass'],dc_operating_valid=v['dc_operating_valid'],deck_sha256=sha(d/'input.scs'),batch_assignment_seed='',actual_group_seed='',sampling_evidence_status='frozen_preflight',frozen_uid=row['uid'],actual_uid=uid,replacement_for_uid=row['uid'] if uid!=row['uid'] else '',attempt_number=n,split=split,original_frozen_uid=row['uid'])
        tables['sampling_manifest'].append(mm)
        for item in s['attempts']: attempts.append(dict(slot=slot,original_frozen_uid=row['uid'],sampling_group=row['group'],split=split,**item))
    if len(ids)!=500: fail('Batch accepted count mismatch')
    return tables,ids,resp,attempts

def write_dataset(path,tables,ids,resp):
    path.mkdir()
    for k in ('parameters','mos_op','circuit_op','validation'):
        core.write_rows(path/(k+'.csv'),tables[k],core.SPEC['headers'][k].split(','))
    core.write_rows(path/'response_metrics.csv',tables['response_metrics'],core.METRICS)
    core.write_rows(path/'sampling_manifest.csv',tables['sampling_manifest'],MANIFEST)
    np.save(str(path/'frequency.npy'),core.GRID,allow_pickle=False)
    arr=np.asarray(resp,dtype=np.complex128).reshape(len(ids),1201)
    np.savez_compressed(str(path/'ac_response.npz'),sample_ids=np.asarray(ids,dtype=str),H_real=arr.real,H_imag=arr.imag)

def verify_data(path,expected):
    if {f.name for f in path.iterdir()}!=set(DATA): fail('Stage 4B file set differs')
    rows={k:core.csv_rows(path/(k+'.csv')) for k in ('parameters','mos_op','circuit_op','validation','response_metrics','sampling_manifest')}
    ids=[r['sample_id'] for r in rows['parameters']]
    if len(ids)!=expected or len(set(ids))!=expected: fail('Accepted sample IDs invalid')
    if any([r['sample_id'] for r in rows[k]]!=ids for k in ('circuit_op','validation','response_metrics','sampling_manifest')): fail('CSV order mismatch')
    if len(rows['mos_op'])!=2*expected: fail('MOS row count mismatch')
    if any(r['numeric_op_pass']!=core.text_bool(core.numeric_op_ok(v)) for r,v in zip(rows['sampling_manifest'],rows['validation'])): fail('Numeric OP linkage mismatch')
    if any(r['ac_data_pass']!='pass' or r['sample_id']!=r['actual_uid'].rsplit('|',1)[-1] for r in rows['sampling_manifest']): fail('AC/UID linkage invalid')
    if not np.array_equal(np.load(str(path/'frequency.npy'),allow_pickle=False),core.GRID): fail('Frequency grid mismatch')
    with np.load(str(path/'ac_response.npz'),allow_pickle=False) as z:
        if set(z.files)!={'sample_ids','H_real','H_imag'} or z['sample_ids'].tolist()!=ids or any(z[k].shape!=(expected,1201) or not np.isfinite(z[k]).all() for k in ('H_real','H_imag')): fail('Complex response invalid')
    return rows

def finish(split,b):
    out=target(split); p,t,_=plan(split); cp=out/'_checkpoints'/b
    if cp.exists(): verify_checkpoint(split,b); return
    tables,ids,resp,attempts=build_batch(split,b)
    cp.parent.mkdir(parents=True,exist_ok=True)
    st=Path(tempfile.mkdtemp(prefix='.publish_',dir=str(cp.parent)))
    try:
        write_dataset(st/'data',tables,ids,resp); verify_data(st/'data',500)
        core.save_json(st/'attempts.json',attempts)
        summary={'batch_id':b,'planned_count':500,'accepted_count':500,'actual_attempt_count':len(attempts),'technical_failure_count':len(attempts)-500,'numeric_op_pass_count':sum(x['numeric_op_pass']=='true' for x in tables['sampling_manifest']),'sampling_group_counts':dict(collections.Counter(x['sampling_group'] for x in tables['sampling_manifest'])),'extra_simulation_budget_topology':load(SETTINGS)['extra_simulation_budget_topology'],'data_sha256':core.hashes(st/'data',DATA),'attempts_sha256':sha(st/'attempts.json'),'integrity_verified':True}
        core.save_json(st/'summary.json',summary); core.sync_tree(st)
        if cp.exists(): fail('Checkpoint appeared during publish')
        st.rename(cp); core.fsync_dir(cp.parent)
    except BaseException:
        # Preserve even incomplete publication for manual inspection.
        raise
    verify_checkpoint(split,b)

def verify_checkpoint(split,b):
    cp=target(split)/'_checkpoints'/b; s=load(cp/'summary.json'); rows=verify_data(cp/'data',500)
    if s['batch_id']!=b or s['data_sha256']!=core.hashes(cp/'data',DATA) or s['attempts_sha256']!=sha(cp/'attempts.json') or not s['integrity_verified']: fail('Checkpoint hash mismatch')
    attempts=load(cp/'attempts.json')
    if len(attempts)!=s['actual_attempt_count'] or len(attempts)-500!=s['technical_failure_count'] or sum(r['numeric_op_pass']=='true' for r in rows['sampling_manifest'])!=s['numeric_op_pass_count'] or dict(collections.Counter(r['sampling_group'] for r in rows['sampling_manifest']))!=s['sampling_group_counts']: fail('Checkpoint count mismatch')
    for i,r in enumerate(rows['sampling_manifest'],1):
        st=state(split,b,i)
        if st['accepted_uid']!=r['actual_uid'] or st['original_uid']!=r['frozen_uid'] or len(st['attempts'])!=int(r['attempt_number']): fail('Checkpoint slot mismatch')
        d=raw_dir(split,b,r['actual_uid'])
        if sha(d/'input.scs')!=r['deck_sha256'] or not (d/'psf').is_dir(): fail('Accepted raw result missing')
    return s,rows,attempts

def finalize(split):
    out=target(split); p,t,_=plan(split)
    if not all((out/'_checkpoints'/b/'summary.json').is_file() for b in BATCHES[split]): fail('Incomplete batches; finalize cannot simulate')
    tables={k:[] for k in ('parameters','mos_op','circuit_op','validation','response_metrics','sampling_manifest')}; ids=[]; resp=[]; at=[]; summaries=[]
    for b in BATCHES[split]:
        s,rows,attempts=verify_checkpoint(split,b); summaries.append(s); at+=attempts
        for k,v in rows.items(): tables[k]+=v
        with np.load(str(out/'_checkpoints'/b/'data'/'ac_response.npz'),allow_pickle=False) as z:
            ids+=z['sample_ids'].tolist(); resp.extend(z['H_real']+1j*z['H_imag'])
    data=out/'data'
    if not data.exists():
        st=Path(tempfile.mkdtemp(prefix='.final_',dir=str(out/'_checkpoints')))
        write_dataset(st/'data',tables,ids,resp); verify_data(st/'data',len(ids)); core.sync_tree(st/'data'); (st/'data').rename(data); core.fsync_dir(out)
    rows=verify_data(data,len(ids))
    if rows!=tables: fail('Final CSV differs from checkpoints')
    with np.load(str(data/'ac_response.npz'),allow_pickle=False) as z:
        merged=np.asarray(resp,dtype=np.complex128).reshape(len(ids),1201)
        if z['sample_ids'].tolist()!=ids or not np.array_equal(z['H_real'],merged.real) or not np.array_equal(z['H_imag'],merged.imag):
            fail('Final complex responses differ from checkpoints')
    if not (out/'attempts.json').exists(): save(out/'attempts.json',at)
    if load(out/'attempts.json')!=at: fail('Final attempt history mismatch')
    summary={'topology':TOPOLOGY,'stage':'stage4c','split':split,'planned_count':len(ids),'ac_valid_count':len(ids),'actual_attempt_count':len(at),'technical_failure_count':len(at)-len(ids),'numeric_op_pass_count':sum(x['numeric_op_pass']=='true' for x in tables['sampling_manifest']),'sampling_group_counts':dict(collections.Counter(x['sampling_group'] for x in tables['sampling_manifest'])),'budget':budget_info(split),'batch_summaries':summaries,'data_sha256':core.hashes(data,DATA),'attempts_sha256':sha(out/'attempts.json'),'integrity_verified':True}
    if (out/'summary.json').exists():
        if load(out/'summary.json')!=summary: fail('Final summary differs')
    else: save(out/'summary.json',summary)
    return summary

def verify(split):
    out=target(split); s=load(out/'summary.json'); p,t,_=plan(split)
    if s['data_sha256']!=core.hashes(out/'data',DATA) or s['attempts_sha256']!=sha(out/'attempts.json') or not s['integrity_verified']: fail('Final hash mismatch')
    rows=verify_data(out/'data',len(p['slots']))
    if len(rows['sampling_manifest'])!=s['planned_count'] or sum(r['numeric_op_pass']=='true' for r in rows['sampling_manifest'])!=s['numeric_op_pass_count']: fail('Final counts mismatch')
    for b in BATCHES[split]: verify_checkpoint(split,b)
    return s

def status(split):
    out=target(split)
    if not out.exists(): return {'prepared':False}
    p,t,_=plan(split)
    if (out/'summary.json').is_file(): return verify(split)
    return {'prepared':True,'split':split,'budget':budget_info(split),'batches':{b:('committed' if (out/'_checkpoints'/b/'summary.json').is_file() else 'pending') for b in BATCHES[split]}}

def cleanup(split):
    # Raw decks, PSF, checkpoints and logs are part of the independent audit record.
    verify(split)
    return {'cleanup':'verified; no raw or checkpoint deletion'}

def lock_path(split):
    return Path(tempfile.gettempdir())/('ctle_ind_stage4c_%s_%d.lock'%(split,os.getuid()))
@contextlib.contextmanager
def locked(split):
    with lock_path(split).open('a+') as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: fail('Stage 4C Ocean/driver already running')
        yield

def guard(split):
    with locked(split):
        print('READY',flush=True)
        sys.stdin.readline()

def run(split):
    conf,_,_=frozen()
    for b in BATCHES[split]:
        with locked(split):
            if (target(split)/'summary.json').exists(): return verify(split)
            prepare(split)
            if (target(split)/'_checkpoints'/b).exists(): verify_checkpoint(split,b); continue
        env=core.cadence_env(); env.update(CTLE_PYTHON=sys.executable,CTLE_IND_STAGE4C_SPLIT=split,CTLE_IND_STAGE4C_BATCH=b)
        logpath=target(split)/'_ocean_logs'; logpath.mkdir(exist_ok=True)
        with (logpath/(b+'.log')).open('a',encoding='utf-8') as log:
            process=subprocess.run(['ocean','-nograph','-restore','script/ctle_ind_stage4c.ocn'],cwd=str(PROJECT),env=env,stdout=log,stderr=subprocess.STDOUT)
        if process.returncode: fail('Ocean batch stopped; inspect '+str(logpath/(b+'.log')))
        with locked(split): verify_checkpoint(split,b)
    with locked(split): return finalize(split)

def main(args):
    cmd=args[0] if args else ''
    if cmd not in ('run','preflight','status','verify','finalize','cleanup','guard','prepare','next','simulate','needs_extract','mark_extract','complete','finish'): fail('Unknown command')
    split=(args[1] if len(args)>1 and args[1] in BATCHES else os.environ.get('CTLE_IND_STAGE4C_SPLIT','development'))
    if cmd=='guard': guard(split); return 0
    if cmd=='preflight':
        with locked(split):
            frozen()
            print(json.dumps({'status':'PASS','topology':TOPOLOGY,'development':4500,'blind':500,'reserve':384}))
        return 0
    if cmd=='run': run(split); return 0
    if cmd=='status': print(json.dumps(status(split),indent=2)); return 0
    if cmd in ('verify','finalize','cleanup'):
        with locked(split):
            print(json.dumps({'verify':verify,'finalize':finalize,'cleanup':cleanup}[cmd](split),indent=2)); return 0
    # Worker commands execute only while the Ocean guard holds the split lock.
    b=os.environ.get('CTLE_IND_STAGE4C_BATCH')
    if b not in BATCHES[split]: fail('Invalid worker batch')
    if cmd=='prepare': prepare(split); print('READY'); return 0
    if cmd=='finish': finish(split,b); return 0
    if len(args)<3: fail('Missing slot')
    slot=int(args[2])
    if cmd=='next': next_slot(split,b,slot)
    elif cmd=='simulate': simulate(split,b,slot)
    elif cmd=='needs_extract': return needs_extract(split,b,slot)
    elif cmd=='mark_extract': mark_extract(split,b,slot,args[3]=='1')
    elif cmd=='complete': complete(split,b,slot)
    return 0

if __name__=='__main__':
    try: sys.exit(main(sys.argv[1:]))
    except Exception as error:
        # In blind mode the public terminal receives only a generic message.
        if os.environ.get('CTLE_IND_STAGE4C_SPLIT')=='blind' or (len(sys.argv)>2 and sys.argv[2]=='blind'):
            print('CTLE-IND private blind run stopped; inspect private logs',file=sys.stderr)
        else: print('%s: %s'%(type(error).__name__,error),file=sys.stderr)
        sys.exit(2)
