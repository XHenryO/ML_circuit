"""Offline Stage 4C candidate generator; never invokes Spectre/Ocean.

From repo root: python Inverse-main/script/stage4c_preflight_generate.py
"""
import csv
import hashlib
import json
import math
import re
import secrets
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
INV = REPO / 'Inverse-main'
BASE = INV / 'dataset/setup/stage4'
OUT = BASE / 'stage4c_preflight'
PRIVATE = OUT / 'private_blind'
PUBLIC_PLAN = REPO / 'demo/reports/stage4c_sampling_proposal/stage4c_sampling_plan.json'
CONFIG = OUT / 'stage4c_preflight_config.json'
VERSION = 'stage4c_preflight_v1'
GEOM = {'w_finger_m':1e-8,'l_m':1e-9,'ws_finger_m':1e-8,'ls_m':1e-9}
REVISED = {
 'SD-CTLE':{'global_lhs':2500,'high_peaking':600},
 'CTLE-IND':{},
 'CTLE-RC':{'global_lhs':2000,'high_clf':200},
 'CTLE-Path':{'global_lhs':2400,'transition_B':250,'mid_high_frequency':250},
}
# Path is intentionally 260 enriched / 240 wide: no group has high core hit.
BLIND = {
 'SD-CTLE':{'global_lhs':200,'high_frequency_tradeoff':200,'high_frequency_extension':20,'high_frequency_long_channel':80,'high_peaking':0},
 'CTLE-IND':{'global_lhs':160,'high_frequency_extension':30,'high_frequency_tradeoff':50,'high_frequency_transition':120,'high_peaking':10,'midband_gain_tradeoff':130},
 'CTLE-RC':{'global_lhs':150,'moderate_peaking':120,'high_frequency':80,'dual_objective':100,'high_peaking':20,'low_rlf':10,'low_clf':10,'high_clf':10},
 'CTLE-Path':{'global_lhs':240,'high_frequency_A':105,'moderate_peaking':105,'transition_B':25,'mid_high_frequency':25},
}
PREFIX = {'SD-CTLE':'SD','CTLE-IND':'IND','CTLE-RC':'RC','CTLE-Path':'PATH'}

def dump(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')

def digest(data):
    return hashlib.sha256(data).hexdigest()

def filehash(path):
    return digest(path.read_bytes())

def loadcsv(path):
    with path.open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def init_config():
    if CONFIG.exists(): return
    prior=json.loads(PUBLIC_PLAN.read_text(encoding='utf-8'))
    result={'version':VERSION,'approval_status':'pending_review',
            'public_source_sha256':filehash(PUBLIC_PLAN),'numpy_version':np.__version__,
            'rng':'numpy.random.RandomState(MT19937)',
            'blind_composition_status':'pending_review','topologies':[]}
    for plan in prior['topologies']:
        top=plan['topology']; groups=[]
        for ordinal,g in enumerate(plan['sampling_groups'],1):
            g=dict(g); g['total_count']=REVISED[top].get(g['name'],g['total_count'])
            g['blind_count']=BLIND[top][g['name']]
            g['development_count']=g['total_count']-g['blind_count']
            g.pop('blind_seed',None)
            g['development_seed']=450000+100*list(REVISED).index(top)+ordinal
            groups.append(g)
        assert sum(g['total_count'] for g in groups)==5000
        assert sum(g['blind_count'] for g in groups)==500
        result['topologies'].append({'topology':top,'groups':groups,
            'stage4b_template':f'Inverse-main/dataset/setup/stage4/{top}/stage4b/template.scs',
            'stage4b_topology':f'Inverse-main/dataset/setup/stage4/{top}/stage4b/topology.json'})
    dump(CONFIG,result)

def key(values, fields):
    return tuple(str(round(values[f]/GEOM[f])) if f in GEOM else format(values[f],'.15g') for f in fields)

def historical(top,fields):
    paths=[BASE/top/'stage4b/data/parameters.csv']
    if top=='SD-CTLE': paths+=sorted((BASE/top/'stage4a/_checkpoints').glob('batch_*/data/parameters.csv'))
    else: paths.append(BASE/top/'stage4a/data/parameters.csv')
    assert len(paths)==(3 if top=='SD-CTLE' else 2)
    seen=set(); counts=[]
    for p in paths:
        rows=loadcsv(p); counts.append(len(rows))
        for row in rows: seen.add(key({f:float(row[f]) for f in fields},fields))
    assert sum(counts)==5000, (top,counts)
    return seen,paths

def sample_group(top,group,split,seed,seen,hist,config_hash):
    n=group['development_count'] if split=='development' else group['blind_count']
    if n==0:return [],Counter()
    fields=list(group['parameter_bounds'])
    rng=np.random.RandomState(seed)
    strata=np.column_stack([rng.permutation(n) for _ in fields])
    rows=[]; collisions=Counter()
    for i in range(n):
        reasons=[]
        for retry in range(257):
            u=(strata[i]+rng.random_sample(len(fields)))/n
            pre={}; post={}
            for j,f in enumerate(fields):
                sp=group['parameter_bounds'][f]; lo=sp['lower']; hi=sp['upper']
                v=lo+float(u[j])*(hi-lo) if sp['distribution']=='linear' else math.exp(math.log(lo)+float(u[j])*(math.log(hi)-math.log(lo)))
                pre[f]=v
                if f in GEOM:
                    v=lo+round((v-lo)/GEOM[f])*GEOM[f]
                    v=min(hi,max(lo,v))
                post[f]=float(v)
            k=key(post,fields)
            reason='historical' if k in hist else 'candidate' if k in seen else None
            if reason is None: break
            collisions[reason]+=1
            reasons.append(reason)
        else: raise RuntimeError(f'collision exhaustion: {top}/{group["name"]}/{split}/{i+1}')
        seen.add(k)
        assert np.array_equal(np.floor(u*n).astype(int),strata[i])
        assert all(group['parameter_bounds'][f]['lower']-1e-20<=post[f]<=group['parameter_bounds'][f]['upper']+1e-20 for f in fields)
        rows.append({'topology':top,'group':group['name'],'split':split,
          'group_index':i+1,'sampler_version':VERSION,'config_sha256':config_hash,
          'random_stream_id':digest(f'{top}/{group["name"]}/{split}/{seed}'.encode())[:16] if split=='blind' else str(seed),
          'prequant_si':pre,'parameters_si':post,'lhs_strata':dict(zip(fields,map(int,strata[i]))),
          'lhs_u':dict(zip(fields,map(float,u))),
          'resample_count':retry,'resample_reason':'none' if not retry else ';'.join(reasons)})
    return rows,collisions

def render(rows):
    return ''.join(json.dumps(r,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n' for r in rows).encode('utf-8')

def mapping_review(top,fields):
    template=BASE/top/'stage4b/template.scs'; topo_path=BASE/top/'stage4b/topology.json'
    s=template.read_text(encoding='utf-8'); obj=json.loads(topo_path.read_text(encoding='utf-8'))
    declare=s.split('include ',1)[0]
    injected=set(obj.get('parameter_declaration_policy',{}).get('injected_in_generated_deck',[]))
    mappings=[]; errors=[]
    for p in obj['parameters']:
        f=p['field']; sym=p['netlist']; in_template=bool(re.search(r'\b'+re.escape(sym)+r'\s*=',declare))
        declared=in_template or sym in injected
        used=bool(re.search(r'\b'+re.escape(sym)+r'\b',s[len(declare):] if in_template else s))
        mappings.append({'field':f,'symbol':sym,'declared':declared,'declaration_mode':'template' if in_template else 'stage4b_script_injection' if sym in injected else 'missing','used':used,'unit':'SI','template':str(template.relative_to(REPO)).replace('\\','/')})
        if f not in fields or not declared or not used:errors.append(f)
    assert {p['field'] for p in obj['parameters']}==set(fields)
    if top=='CTLE-IND':
        for x in ('L0','L1'):
            ok=bool(re.search(r'^'+x+r'\s+.*\bl=IND\b',s,re.M))
            mappings.append({'field':'shared_inductor','symbol':x,'declared':True,'used':ok,'unit':'H','template':str(template.relative_to(REPO)).replace('\\','/')})
            if not ok:errors.append(x)
    if top=='CTLE-RC':
        for x,bind,unit in [('RLF','r=RLF','ohm'),('CLF','c=CLF','F')]:
            ok=bool(re.search(r'^'+x+r'\s+.*\b'+bind+r'\b',s,re.M))
            mappings.append({'field':'additional_rc_branch','symbol':x,'declared':True,'used':ok,'unit':unit,'template':str(template.relative_to(REPO)).replace('\\','/')})
            if not ok:errors.append(x)
    if top=='CTLE-Path':
        for x,expr in [('I8','ibias'),('I9','ibias'),('I14','ibiass')]:
            ok=bool(re.search(r'^'+x+r'\s+.*\bdc='+expr+r'\b',s,re.M))
            mappings.append({'field':'shared_bias','symbol':x,'declared':True,'used':ok,'unit':'A','template':str(template.relative_to(REPO)).replace('\\','/')})
            if not ok:errors.append(x)
    if not re.search(r'Vin\\-\s+.*phase=180',s):errors.append('input_negative_phase')
    if not re.search(r'Vin\\\+\s+',s):errors.append('input_positive_source')
    mappings.append({'field':'differential_input','symbol':'Vin+ / Vin-','declared':True,'used':'input_negative_phase' not in errors and 'input_positive_source' not in errors,'unit':'deg','template':str(template.relative_to(REPO)).replace('\\','/')})
    mos=re.findall(r'^M\w+\s+.*?multi=(\d+).*?nr=(\d+)',s,re.M|re.S)
    if not mos or any(a!='1' or b!='8' for a,b in mos):errors.append('mos_fingers_multi')
    mappings.append({'field':'mos_geometry','symbol':'all_MOS','declared':True,'used':'mos_fingers_multi' not in errors,'unit':'nr=8,multi=1','template':str(template.relative_to(REPO)).replace('\\','/')})
    return mappings,errors,filehash(template),filehash(topo_path)

def run(config,private_seeds):
    ch=filehash(CONFIG); public=[]; blind=[]; reserve=[]; stats=[]; maps=[]; history_sources={}
    for tp in config['topologies']:
        top=tp['topology']; groups=tp['groups']; fields=list(groups[0]['parameter_bounds'])
        hist,paths=historical(top,fields); history_sources[top]=[str(p.relative_to(REPO)).replace('\\','/') for p in paths]
        seen=set(); per_split={'development':[],'blind':[]}; top_collisions=Counter()
        for split in ('development','blind'):
            for g in groups:
                seed=g['development_seed'] if split=='development' else private_seeds[top][g['name']]
                rows,c=sample_group(top,g,split,seed,seen,hist,ch)
                per_split[split]+=rows; top_collisions.update(c)
        top_reserve=[]
        for g in groups:
            reserve_group=dict(g,blind_count=64)
            rows,c=sample_group(top,reserve_group,'blind',private_seeds[top]['reserve_'+g['name']],seen,hist,ch)
            for i,row in enumerate(rows,1):
                row['split']='reserve_unscheduled'
                row['reserve_for']='development' if i%2 else 'blind'
                row['reserve_order_within_split']=(i+1)//2
                row['candidate_id']=f'{PREFIX[top]}_4C_R_{g["name"]}_{i:03d}'
                row['uid']=f'{top}|stage4c|{row["candidate_id"]}'
                row['batch_id']='unscheduled_reserve'
            top_reserve+=rows; top_collisions.update(c)
        assert len(per_split['development'])==4500 and len(per_split['blind'])==500
        for split in ('development','blind'):
            rows=per_split[split]
            # Independent fixed permutation of each split, then 500-row batches.
            batch_seed=(450900+list(REVISED).index(top)) if split=='development' else private_seeds[top]['batch']
            order=np.random.RandomState(batch_seed).permutation(len(rows))
            for j,idx in enumerate(order,1):
                row=rows[int(idx)]; batch=(j-1)//500+1
                row['batch_id']=f'{split}_{batch:03d}'
                row['candidate_id']=f'{PREFIX[top]}_4C_{split[0].upper()}_{j:06d}'
                row['uid']=f'{top}|stage4c|{row["candidate_id"]}'
            rows.sort(key=lambda x:x['candidate_id'])
        mapping,errors,th,mh=mapping_review(top,fields); maps+=mapping
        stats.append({'topology':top,'development':4500,'blind':500,'groups':{g['name']:{'development':g['development_count'],'blind':g['blind_count']} for g in groups},
                      'collisions':dict(top_collisions),'mapping_errors':errors,'template_sha256':th,'topology_sha256':mh,
                      'historical_parameter_paths':history_sources[top],
                      'development_manifest_sha256':digest(render(per_split['development'])),
                      'blind_manifest_sha256':digest(render(per_split['blind'])),
                      'reserve_n':len(top_reserve),'reserve_sha256':digest(render(top_reserve))})
        public+=per_split['development']; blind+=per_split['blind']; reserve+=top_reserve
    return public,blind,reserve,stats,maps

def main():
    OUT.mkdir(parents=True,exist_ok=True); PRIVATE.mkdir(exist_ok=True)
    init_config()
    config=json.loads(CONFIG.read_text(encoding='utf-8'))
    private_path=PRIVATE/'private_seeds.json'
    if private_path.exists(): private=json.loads(private_path.read_text(encoding='utf-8'))
    else:
        private={tp['topology']:{**{g['name']:secrets.randbelow(2**32-1) for g in tp['groups']},'batch':secrets.randbelow(2**32-1)} for tp in config['topologies']}
        dump(private_path,private)
    if any('reserve_'+g['name'] not in private[tp['topology']] for tp in config['topologies'] for g in tp['groups']):
        for tp in config['topologies']:
            for g in tp['groups']:
                private[tp['topology']].setdefault('reserve_'+g['name'],secrets.randbelow(2**32-1))
        dump(private_path,private)
    dev,blind,reserve,stats,maps=run(config,private)
    # Independent regeneration into an empty temporary output directory.
    with tempfile.TemporaryDirectory(prefix='stage4c_preflight_') as temp:
        dev2,blind2,reserve2,_,_=run(config,json.loads(private_path.read_text(encoding='utf-8')))
        dp=Path(temp)/'development_manifest.jsonl'; bp=Path(temp)/'blind_manifest.jsonl'; rp=Path(temp)/'reserve_manifest.jsonl'
        dp.write_bytes(render(dev2)); bp.write_bytes(render(blind2)); rp.write_bytes(render(reserve2))
        assert digest(render(dev))==filehash(dp) and digest(render(blind))==filehash(bp) and digest(render(reserve))==filehash(rp)
    (OUT/'development_manifest.jsonl').write_bytes(render(dev))
    (PRIVATE/'blind_manifest.jsonl').write_bytes(render(blind))
    (PRIVATE/'reserve_manifest.jsonl').write_bytes(render(reserve))
    (OUT/'netlist_mapping_review.json').write_text(json.dumps(maps,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    with (OUT/'netlist_mapping_review.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['topology','field','symbol','declared','declaration_mode','used','unit','template']
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for m in maps:
            writer.writerow({'topology':m['template'].split('/')[4],**m})
    result={'status':'STATIC_PASS_PENDING_RESEARCH_REVIEW' if all(not x['mapping_errors'] for x in stats) else 'FAIL',
            'spectre_executed':False,'candidate_count':len(dev)+len(blind),
            'development_count':len(dev),'blind_count':len(blind),
            'development_sha256':digest(render(dev)),'blind_sha256':digest(render(blind)),
            'reserve_unscheduled_count':len(reserve),'reserve_sha256':digest(render(reserve)),
            'reproducibility':'PASS','numpy_version':np.__version__,'groups':stats}
    dump(OUT/'preflight_results.json',result)
    print(json.dumps({'status':result['status'],'candidates':result['candidate_count'],
                      'development':len(dev),'blind':len(blind),'reproducibility':result['reproducibility'],
                      'mapping_errors':{x['topology']:x['mapping_errors'] for x in stats}},ensure_ascii=False))

if __name__=='__main__': main()
