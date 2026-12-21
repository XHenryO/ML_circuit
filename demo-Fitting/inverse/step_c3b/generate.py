"""Rebuild the immutable C3B queue from signed final C3A candidates (offline)."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HOME = Path(__file__).resolve().parents[2]
INV = HOME.parent/'Inverse-main'
S = INV/'script'
SRC = HOME/'results/inverse/STEP_C3A/FITTING-C3A-01'
RUN = 'FITTING-C3B-01'
OUT = HOME/'results/inverse/STEP_C3B'/RUN
REPORT = HOME/'reports/inverse/step_c3b'
MANIFEST = S/'inverse_step_c3b_candidates.json'
GNN = HOME.parent/'demo/results/inverse/STEP4A_2/run_20261220T160139Z'
OLD = INV/'dataset/setup/inverse/step4a3'/GNN.name
LIVE = INV/'dataset/setup/inverse/step_c3b'/RUN
GROUPS = dict(A=('NN_C','B1',200), B=('NN_C','B1',500), C=('Random_C','B2',2000),
              D=('NN_C','B2',2000), E=('NN_C','B2',500))
STEMS = dict(zip(('SD-CTLE','CTLE-IND','CTLE-RC','CTLE-Path'),
                 ('sd_ctle','ctle_ind','ctle_rc','ctle_path')))
COUNTS = dict(zip(STEMS, (40,44,48,45)))
DIMS = dict(zip(STEMS, (6,7,8,11)))


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def sha(path):
    blob = path.read_bytes()
    check(blob and not blob.startswith(b'version https://git-lfs'), path)
    return hashlib.sha256(blob).hexdigest()


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def table(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def dump(p, obj, freeze=False):
    data = (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode()
    if freeze and p.exists():
        check(p.read_bytes() == data, 'Refuse changed freeze '+str(p))
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def write(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for x in rows for k in x)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def index(rows, *keys):
    d = {tuple(str(a[k]) for k in keys):a for a in rows}
    check(len(d)==len(rows), keys)
    return d


def grids():
    with np.load(SRC/'targets.npz',allow_pickle=False) as z:
        t = dict(z)
    hz, ix = t['frequency_hz'], t['indices']
    freq = table(SRC/'frequency.csv')
    check(hz.shape==(1201,) and t['response'].shape==(40,1201) and ix.shape==(200,)
          and np.allclose(hz,np.logspace(5,11,1201),rtol=1e-12,atol=0)
          and np.array_equal(ix,[int(a['index1201']) for a in freq])
          and np.all(np.diff(ix)>0) and ix[0]==0 and ix[-1]==1200
          and np.array_equal(hz[ix],t['hz200']) and np.array_equal(hz[ix],[float(a['hz']) for a in freq])
          and np.allclose(20*np.log10(abs(t['response'][:,ix])),t['target_db'],rtol=0,atol=1e-11),
          'Target frequency grid')
    mask=(hz>=1e10)&(hz<=4e10)
    check(mask.sum()==121 and mask[ix].sum()==20 and np.array_equal(mask[ix],
          [a['core']=='True' for a in freq]), '10-40 GHz mask')
    return t


def sources():
    pins={a['path']:a['sha256'] for a in table(HOME/'version_manifest.csv')}
    meta=load(SRC/'run_metadata.json')
    files={}
    for key,h in meta['inputs'].items():
        check(sha(HOME/key)==h,key)
        files[key]=h
    for name in ('candidate_manifest.json candidate_parameters.csv candidate_results.csv '
                 'all_starts.csv predictions.npz run_metadata.json verification.json complete.json').split():
        key=(SRC/name).relative_to(HOME).as_posix()
        check(sha(HOME/key)==pins[key],key)
        files[key]=pins[key]
    d=load(SRC/'candidate_manifest.json')
    check(d['run']==SRC.name==meta['run_id'] and load(SRC/'verification.json')['status']=='PASS'
          and load(SRC/'complete.json')['frozen'], 'Source status')
    for key,name in [('registry','model_registry.json'),('config','experiment_config.yaml'),
                     ('targets','targets.npz'),('predictions','predictions.npz')]:
        check(sha(SRC/name)==d[key+'_sha256'],name)
    for f in ['targets.npz','targets.csv','B1_bounds.csv','B2_bounds.csv','initializations.csv']:
        check(sha(SRC/f)==sha(GNN/f),f)
    check(sha(HOME/'models/model_registry.json')==d['registry_sha256'],'Registry')
    reg=load(SRC/'model_registry.json')
    old=load(S/'inverse_step4a3_candidates.json')
    production={}
    for top in STEMS:
        co=reg[top]
        check(sha(HOME/'models'/top/'coefficients.json')==co['sha256'],top)
        prod=old['production'][top]
        ref=INV/'dataset/setup/stage4'/top/'stage4b'
        identity=load(OLD/top/'identity.json')
        check(identity['driver']==sha(S/'inverse_step4a3.py') and
              identity['manifest_sha256']==sha(S/'inverse_step4a3_candidates.json'),top)
        for k,folder in [('scripts',S),('reference',ref)]:
            check(identity[k]==prod[k] and all(sha(folder/n)==h for n,h in prod[k].items()),(top,k))
        for name in identity['schema']:
            sha(ref/'data'/(name+'.csv'))
        specs=load(ref/'topology.json')['parameters']
        check(len(specs)==DIMS[top] and [a['field'] for a in specs]==co['order'],top)
        decks=list((OLD/top/'_work_tmp/fixed').rglob('input.scs'))
        check(len(decks)==40,(top,'archived decks'))
        for deck in decks:
            body='\n'.join(x for x in deck.read_text().splitlines() if not x.startswith('parameters '))
            check(hashlib.sha256(body.encode()).hexdigest()==prod['circuit_sha256'],deck)
        production[top]=dict(prod,order=co['order'],coefficient_sha256=co['sha256'],
                             symbols=[a['netlist'] for a in specs])
    return d,files,production,old


def build():
    src,files,prod,old=sources()
    targets=table(SRC/'targets.csv')
    tar=grids()
    check([x['target_uid'] for x in targets]==tar['target_uid'].tolist(),'Target order')
    check([x['target_uid'] for x in old['candidates'][::4]]==tar['target_uid'].tolist(),'4A.3 order')
    for top in STEMS:
        check(Counter(t['category'] for t in targets if t['topology']==top)==
              Counter(core=6,ordinary=2,difficult=2),top)
    ref=index(old['candidates'],'experiment_id','target_uid')
    entries=src['candidates']
    winners=index(entries,'target_uid','method','boundary','budget')
    result=index(table(SRC/'candidate_results.csv'),'candidate_uid')
    params=index(table(SRC/'candidate_parameters.csv'),'candidate_uid')
    starts=table(SRC/'all_starts.csv')
    by_uid=index(starts,'candidate_uid')
    init=index(table(SRC/'initializations.csv'),'target_uid','method','start')
    bounds=index(table(SRC/'B1_bounds.csv')+table(SRC/'B2_bounds.csv'),
                 'target_uid','method','start','boundary','field')
    check(len(starts)==1920 and len(winners)==len(params)==len(result)==640 and
          {a['candidate_uid'] for a in starts if a['selected']=='True'}=={x[0] for x in result},
          'Winner coverage')
    with np.load(SRC/'predictions.npz') as z:
        uid=z['candidate_uid']; pred=z['quantized_db']
        check(np.array_equal(z['hz200'],tar['hz200']) and list(uid)==[x['candidate_uid'] for x in starts],
              'Prediction archive')
    for c in entries:
        key=c['candidate_uid'],
        a=result[key]; b=by_uid[key]; w=params[key]
        check(b['selected']==a['selected']=='True' and c['selected'] is True and
              uid[c['prediction_row']]==key[0] and c['status']=='PENDING_SPECTRE',key)
        for item in (a,b,w):
            check(all(str(c[k])==item[k] for k in ('target_uid','method','boundary','budget','topology')),key)
        check(c['parameters_si']==json.loads(a['quantized_si'])==json.loads(b['quantized_si']) and
              all(float(w[k])==v for k,v in c['parameters_si'].items()),key)
    logical=[]; unique={}; mapping={}; core=(tar['hz200']>=1e10)&(tar['hz200']<=4e10)
    for j,t in enumerate(targets):
        top=t['topology']; target=t['target_uid']; product=prod[top]
        for group,(method,boundary,budget) in GROUPS.items():
            c=winners[target,method,boundary,str(budget)]; cid=c['candidate_uid']; a=result[cid,]
            check(c['category']==t['category'] and c['topology']==top and
                  c['design_sha256']==product['design_sha256'],cid)
            for k in ('batch','start','init_uid','prediction_row','best_iteration','risk','category'):
                check(str(c[k])==a[k]==by_uid[cid,][k],(cid,k))
            gmethod=method.replace('_C','_GNN')
            hist=ref.get((group,target))
            check((group=='E' and hist is None) or (group!='E' and hist and
                (hist['method'],hist['boundary'],hist['budget'],hist['category'],hist['topology'])==
                (gmethod,boundary,budget,t['category'],top)),cid)
            ini=init[target,gmethod,str(c['start'])]
            check(ini['init_uid']==c['init_uid'] and ini['init_group']==c['source_group']==a['init_group']
                  and ini['init_stage']==c['stage']==a['init_stage'] and
                  json.loads(ini['init_si'])==json.loads(a['init_si']),cid)
            lo,hi=json.loads(a['min_si']),json.loads(a['max_si'])
            point=c['parameters_si']; order=product['order']
            check(list(point)==c['parameter_order']==order and set(lo)==set(hi)==set(point),cid)
            for k,x in point.items():
                bound=bounds[target,gmethod,str(c['start']),boundary,k]
                check(bound['init_uid']==ini['init_uid'] and bound['stage']==ini['init_stage'] and
                      bound['group']==ini['init_group'] and
                      math.isclose(float(bound['initial']),json.loads(ini['init_si'])[k],rel_tol=1e-12) and
                      math.isclose(lo[k],float(bound['xmin']),rel_tol=1e-12) and
                      math.isclose(hi[k],float(bound['xmax']),rel_tol=1e-12) and
                      math.isfinite(x) and x>0 and lo[k]*(1-1e-12)<=x<=hi[k]*(1+1e-12),(cid,k))
                if k.endswith('_m'):
                    step=1e-8 if k.startswith('w') else 1e-9
                    check(float(bound['step'])==step and abs(x/step-round(x/step))<1e-7,(cid,k))
                if k in ('rlf_ohm','clf_f'):
                    mn,mx=(125.,1000.) if k=='rlf_ohm' else (1e-14,1.2e-13)
                    check(mn*(1-1e-12)<=x<=mx*(1+1e-12),(cid,k))
            err=(pred[c['prediction_row']]-tar['target_db'][j])**2
            check(np.allclose([err.mean(),err[core].mean(),(err.mean()+err[core].mean())/2],
              [c['full_rmse_db']**2,c['core_rmse_db']**2,float(a['weighted'])**2],rtol=1e-10,atol=1e-15),cid)
            # One signed circuit/PDK configuration per topology. No tolerance in the physical key.
            context=hashlib.sha256(json.dumps(product,sort_keys=True).encode()).hexdigest()
            key=(top,context,tuple(float(point[k]).hex() for k in order))
            if key not in unique:
                sim='C3B_%03d'%(len(unique)+1)
                unique[key]=dict(simulation_uid=sim,topology=top,context_sha256=context,parameters_si=point,
                    parameter_order=order,units=c['units'],candidate_uids=[],status='PENDING_SPECTRE')
            phys=unique[key]; phys['candidate_uids'].append(cid)
            mapping[cid]=phys['simulation_uid']
            item=dict(c,experiment_id=group,run_id=RUN,simulation_uid=mapping[cid],target_row=j,
                      stage=t['stage'],sampling_group=t['sampling_group'],init_stage=ini['init_stage'],
                      init_group=ini['init_group'],weighted_rmse_db=float(a['weighted']),min_si=lo,max_si=hi,
                      coefficient_sha256=product['coefficient_sha256'],gnn_candidate_uid=hist['candidate_uid'] if hist else None)
            del item['source_group']
            item.update({k:a[k] for k in 'initial_hit best_hit instant_hit quant_hit ever persistent best_out projection_rate beyond_group beyond_train beyond_default'.split()})
            logical.append(item)
    physical=list(unique.values())
    counts=Counter(x['topology'] for x in physical)
    sizes=Counter(len(x['candidate_uids']) for x in physical)
    print('Physical:',counts, 'Multiplicity:',sizes)
    check(len(mapping)==200 and counts==COUNTS and sizes=={1:154,2:23},'Investigate unexpected duplicates')
    return dict(run_id=RUN,source_run_id=SRC.name,status='PENDING_SPECTRE',files=files,
        production=prod,logical_candidates=logical,unique_simulations=physical,candidate_to_simulation=mapping)


def main():
    doc=build()
    dump(MANIFEST,doc,True)
    logical=doc['logical_candidates']
    fields='experiment_id candidate_uid simulation_uid topology target_uid category stage sampling_group init_stage init_group method boundary budget batch start init_uid best_iteration prediction_row full_rmse_db core_rmse_db weighted_rmse_db risk quant_hit gnn_candidate_uid status'.split()
    write(OUT/'logical_candidates.csv',[{k:c[k] for k in fields} for c in logical])
    write(OUT/'candidate_to_simulation.csv',[dict(candidate_uid=k,simulation_uid=v) for k,v in doc['candidate_to_simulation'].items()])
    sims=doc['unique_simulations']
    write(OUT/'unique_simulations.csv',[dict(simulation_uid=x['simulation_uid'],topology=x['topology'],
          candidate_uids='|'.join(x['candidate_uids']),status=x['status'],**x['parameters_si']) for x in sims])
    lookup={x['candidate_uid']:x for x in logical}
    duplicates=[]
    for x in sims:
        if len(x['candidate_uids'])==2:
            a,b=[lookup[k] for k in x['candidate_uids']]
            duplicates.append(dict(simulation_uid=x['simulation_uid'],topology=x['topology'],
                pair=a['experiment_id']+'-'+b['experiment_id'],target_1=a['short'],target_2=b['short'],
                candidate_1=a['candidate_uid'],candidate_2=b['candidate_uid']))
    write(OUT/'duplicates.csv',duplicates)
    print(Counter(x['pair'] for x in duplicates),sha(MANIFEST))


if __name__=='__main__':
    main()
