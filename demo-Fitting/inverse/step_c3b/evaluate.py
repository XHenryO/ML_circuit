"""Read-only results ingestion. Evaluation requires --evaluate and all four publications."""
import argparse
from collections import defaultdict, Counter
import sys
import math
import numpy as np
from generate import (HOME, S, RUN, OUT, LIVE, GNN, OLD, SRC, REPORT, MANIFEST, STEMS,
                      load, table, write, dump, sha, grids, check)
sys.path[:0]=[str(S),str(HOME)]
import inverse_step_c3b as sim

FOCUS={'MP_4A_000767','PATH_4C_D_001218','RC_4C_D_001651'}
LEVELS=(.05,.1,.25,.5,1.,2.)
METRICS=('full','core','weighted','max_abs','endpoint_db')
PAIRS=[('D','E'),('D','C'),('B','E'),('A','B')]+[(k,'GNN_'+k) for k in 'ABCD']


def inspect(root=LIVE):
    """A checkpoint is progress, a verified publication is eligible for analysis."""
    pending=[]; progress={}; physical={}
    for stem,top in zip(STEMS.values(),STEMS):
        d,rows=sim.prepare(stem,MANIFEST,True,status_only=True)
        d.out=root/top
        published=(d.out/'summary.json').exists()
        if d.out.exists() and any(d.out.iterdir()):
            check(load(d.out/'identity.json')==sim.identity_for(d),top+' identity')
        if published:
            check(sim.verify_data(d,rows,d.out/'data')==load(d.out/'summary.json'),top+' summary')
        done=0
        for row in rows:
            sid=row['simulation_uid']
            if not published:
                for batch in ('fixed','retry'):
                    path=d.raw(batch,sid)
                    if not (path/'record.json').exists():
                        pending.append(sid)
                        break
                    rec=sim.checked_record(path,sid)
                    if not rec['technical_reason'] or batch=='retry':
                        done+=1
                        break
                continue
            done+=1
        progress[top]=dict(committed=done,planned=len(rows),published=published)
        if published:
            block=read_physical(d.out,rows,sim.DIGEST,top)
            check(not set(block).intersection(physical),'Duplicate physical ID')
            physical.update(block)
    state='READY' if len(physical)==177 else ('PARTIAL' if any(v['committed'] for v in progress.values())
                                               else 'PENDING_SPECTRE')
    return dict(status=state,progress=progress,missing_simulation_uids=pending,
                published_designs=len(physical)),physical


def read_physical(folder,plan,digest,top,historical=False):
    data=folder/'data';summary=load(folder/'summary.json')
    key='candidate_uid' if historical else 'simulation_uid'
    expected={c[key]:c for c in plan}
    check(len(expected)==len(plan)==summary['requested'] and summary['manifest_sha256']==digest
          and summary['topology']==top and summary==load(data/'summary.json'),folder)
    check(set(summary['data_sha256'])==set(sim.base.BatchDriver.data_names()),'File coverage')
    for f,h in summary['data_sha256'].items():
        check(sha(data/f)==h,data/f)
    f=np.load(data/'frequency.npy')
    check(f.shape==(1201,) and np.allclose(f,sim.base.GRID,rtol=1e-12,atol=0),'Frequency')
    def indexed(name):
        rows=table(data/(name+'.csv'));idx={r['sample_id']:r for r in rows}
        check(len(rows)==len(idx),'Duplicate '+name)
        return idx
    man=indexed('sampling_manifest')
    check(set(man)==set(expected),'Manifest coverage')
    success={sid for sid,x in man.items() if x['technical_success']=='True'}
    p,v,op=[indexed(k) for k in ('parameters','validation','circuit_op')]
    with np.load(data/'ac_response.npz',allow_pickle=False) as z:
        ids=list(z['sample_ids']);h=z['H_real']+1j*z['H_imag']
    check(len(ids)==len(success)==summary['technical_success'] and set(ids)==set(p)==set(v)==set(op)==success
          and h.shape==(len(ids),1201) and np.isfinite(h).all(),'Technical-success ID coverage')
    wave=dict(zip(ids,h));result={}
    for sid,row in man.items():
        c=expected[sid]
        check(row['topology']==top==c['topology'] and row[key]==sid and
              all(float(row[k])==x and (sid not in success or float(p[sid][k])==x)
                  for k,x in c['parameters_si'].items()),sid)
        if historical:
            check(all(row[k]==str(c[k]) for k in ['experiment_id','target_uid','method','boundary','budget']),sid)
        valid=v.get(sid,{})
        numeric=valid.get('numeric_op_pass','unknown').lower()
        usable=sid in wave and bool((abs(wave[sid])>0).all())
        result[sid]=dict(technical_success=sid in success,ac_available=usable,
            numeric_op=('PASS' if numeric in sim.base.TRUE else 'FAIL' if numeric in ('0','false','fail') else 'UNKNOWN'),
            power_w=op.get(sid,{}).get('p_vdd_w'),reliability_status=valid.get('reliability_status','unknown'),
            reliability_verified=valid.get('reliability_verified','unknown'),op_data_pass=row['op_data_pass'],
            ac_data_pass=row['ac_data_pass'],result_status=row['result_status'],
            technical_reason=row['technical_reason'],launch_count=int(row['launch_count']),
            first_technical_reason=row['first_technical_reason'],batch_id=row['batch_id'],
            retries=int(row['launch_count'])-1,ocean_attempts=row.get('ocean_attempts'),
            manual_extractions=row.get('manual_extractions'),interrupted_attempts=row.get('interrupted_attempts'),
            response=wave.get(sid))
    return result


def errors(x,y,hz):
    diff=x-y
    core=(hz>=1e10)&(hz<=4e10)
    check(np.isfinite(diff).all() and core.sum()=={200:20,1201:121}[len(hz)],'Metric grid')
    a=np.mean(diff**2);b=np.mean(diff[core]**2)
    i=int(np.argmax(abs(diff)))
    return dict(full=math.sqrt(a),core=math.sqrt(b),weighted=math.sqrt(.5*(a+b)),
                max_abs=abs(diff[i]),max_hz=hz[i],endpoint_db=diff[-1])


def evaluate_one(c,record,tar,pred,historical=False):
    target=tar['response'][c['target_row']]
    check(tar['target_uid'][c['target_row']]==c['target_uid'],'Target mismatch')
    base=dict(c)
    base.update({k:v for k,v in record.items() if k!='response'})
    base.update(experiment_id=('GNN_' if historical else '')+c['experiment_id'],
                focus=c['short'] in FOCUS,simulation_uid=c['candidate_uid'] if historical else c['simulation_uid'],
                status='HISTORICAL_CONTROL' if historical else record['result_status'])
    labels=[]
    for size,ix in [(200,tar['indices']),(1201,np.arange(1201))]:
        hz=tar['frequency_hz'][ix]
        y=20*np.log10(abs(target[ix]))
        ac=20*np.log10(abs(record['response'][ix])) if record['ac_available'] else None
        prediction=pred.get(size)
        for kind,x,z in [('predicted',prediction,y),('true',ac,y),('proxy',prediction,ac)]:
            if historical and prediction is None and kind!='true':
                continue
            metric=errors(x,z,hz) if x is not None and z is not None else {}
            labels.append(dict(base,grid=size,kind=kind,**metric))
    return labels


def forward(doc,tar):
    import torch
    from models import predict_response
    hz=tar['frequency_hz']
    output={}
    with torch.no_grad(), np.load(SRC/'predictions.npz') as archive:
        names=archive['candidate_uid'];saved=archive['quantized_db']
        for top in STEMS:
            rows=[r for r in doc['unique_simulations'] if r['topology']==top]
            x=[[r['parameters_si'][k] for k in r['parameter_order']] for r in rows]
            db=predict_response(top,x,hz).cpu().numpy()
            check(db.shape==(len(x),1201) and np.isfinite(db).all(),top)
            for row,curve in zip(rows,db):
                output[row['simulation_uid']]=curve
        predictions={}
        for c in doc['logical_candidates']:
            i=c['prediction_row'];full=output[c['simulation_uid']]
            check(names[i]==c['candidate_uid'] and np.allclose(saved[i],full[tar['indices']],rtol=0,atol=1e-8),
                  'Frozen coefficients disagree '+c['candidate_uid'])
            predictions[c['candidate_uid']]={200:saved[i],1201:full}
    return predictions


def gnn_controls(doc,tar):
    source=S/'inverse_step4a3_candidates.json'
    old=load(source);entries=old['candidates']
    check(sha(GNN/'targets.npz')==sha(SRC/'targets.npz') and
          sha(GNN/'predictions.npz')==old['files']['predictions.npz'],'GNN archive changed')
    actual={}
    for top in STEMS:
        actual.update(read_physical(OLD/top,[c for c in entries if c['topology']==top],sha(source),top,True))
    out=[]
    with np.load(GNN/'predictions.npz') as z:
        ids=z['candidate_uid'];pred=z['quantized_db']
        expected={(c['experiment_id'],c['target_uid']):c['gnn_candidate_uid'] for c in doc['logical_candidates']}
        for c in entries:
            uid=c['candidate_uid'];i=c['prediction_row']
            check(ids[i]==uid==expected[c['experiment_id'],c['target_uid']],'GNN pairing')
            out+=evaluate_one(c,actual[uid],tar,{200:pred[i]},True)
    return out


def partition(records,pair=False):
    bins=defaultdict(list)
    for x in records:
        key=x['pair'] if pair else x['experiment_id']
        for top in ('All',x['topology']):
            for part in ('Full','Difficult' if x['category']=='difficult' else 'Regular'):
                bins[key,x['grid'],x['kind'],top,part].append(x)
    for (key,n,kind,top,part),items in bins.items():
        yield dict(**{('pair' if pair else 'group'):key},grid=n,kind=kind,topology=top,
                   subset=part,planned=len(items)),items


def describe(vals):
    if not len(vals):
        return {}
    return dict(mean=np.mean(vals),median=np.median(vals),p90=np.percentile(vals,90),
                p95=np.percentile(vals,95),maximum=np.max(vals))


def summarize(records,dest):
    stats=[];rates=[];influence=[]
    for info,items in partition(records):
        valid=[x for x in items if 'full' in x]
        ac=[x for x in valid if x['ac_available']]
        info.update(technical_success=sum(x['technical_success'] for x in items),
                    valid_ac=len(ac),op_pass=sum(x['numeric_op']=='PASS' for x in items),
                    available=len(valid))
        for k in METRICS:
            vals=np.array([x[k] for x in valid])
            stats.append(dict(info,metric=k,**describe(vals)))
            if not len(vals):continue
            q1,med,q3=np.percentile(vals,[25,50,75]);mad=np.median(abs(vals-med))
            scale=1.4826*mad
            total=(vals**2).sum()
            for x,y in zip(valid,vals):
                influence.append(dict(info,metric=k,target_uid=x['target_uid'],value=y,
                    iqr_flag=y>q3+1.5*(q3-q1) or y<q1-1.5*(q3-q1),
                    mad_flag=abs(y-med)>3.5*scale,contribution=y*y/total if total else 0,
                    leave_one_out_mean=(vals.sum()-y)/(len(vals)-1) if len(vals)>1 else None))
        for threshold in LEVELS:
            for label in ['full','core','both']:
                def hits(group):
                    return sum((max(x['full'],x['core']) if label=='both' else x[label])<=threshold for x in group)
                count=hits(ac)
                rates.append(dict(info,criterion=label,threshold_db=threshold,hits_with_ac=count,
                    end_to_end=count/len(items),conditional_ac=count/len(ac) if ac else None,
                    hits_available=hits(valid),available_rate=hits(valid)/len(valid) if valid else None))
    write(dest/'statistics.csv',stats);write(dest/'thresholds.csv',rates)
    write(dest/'influence.csv',influence)


def compare(records,dest):
    look={(x['experiment_id'],x['target_uid'],x['grid'],x['kind']):x for x in records}
    check(len(look)==len(records),'Duplicate evaluation key')
    rows=[]
    for left,right in PAIRS:
        for (group,target,n,kind),x in look.items():
            if group!=left:continue
            if right.startswith('GNN') and n==1201 and kind!='true':continue
            y=look[right,target,n,kind]
            check(x['topology']==y['topology'] and x['category']==y['category'],'Paired identity')
            item=dict(pair=left+'-'+right,topology=x['topology'],category=x['category'],grid=n,kind=kind,
                      target_uid=target,left_id=x['simulation_uid'],right_id=y['simulation_uid'],
                      shared=x['simulation_uid']==y['simulation_uid'],paired='full'in x and 'full'in y)
            if item['paired']:
                for k in METRICS:
                    item[k]=x[k]-y[k]
            rows.append(item)
    stats=[];loo=[]
    for info,items in partition(rows,True):
        matched=[x for x in items if x['paired']]
        for k in METRICS:
            vals=np.array([x[k] for x in matched])
            stats.append(dict(info,metric=k,n=len(vals),shared=sum(x['shared'] for x in matched),
                              **describe(vals)))
            for x,v in zip(matched,vals):
                loo.append(dict(info,metric=k,omitted_both=x['target_uid'],
                                mean_delta=(vals.sum()-v)/(len(vals)-1) if len(vals)>1 else None))
    write(dest/'paired.csv',rows);write(dest/'paired_statistics.csv',stats);write(dest/'paired_loo.csv',loo)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--evaluate',action='store_true')
    args=parser.parse_args()
    state,physical=inspect()
    print(state['status'],state['progress'])
    dump(REPORT/'availability.json',state)
    if state['status']!='READY':
        print('Missing physical UIDs:',','.join(state['missing_simulation_uids']))
        if args.evaluate:raise SystemExit('Incomplete experiment')
        return
    if not args.evaluate:return
    doc=load(MANIFEST)
    for name,digest in doc['files'].items():
        check(sha(HOME/name)==digest,name)
    tar=grids();pred=forward(doc,tar)
    records=[]
    for c in doc['logical_candidates']:
        records+=evaluate_one(c,physical[c['simulation_uid']],tar,pred[c['candidate_uid']])
    dest=OUT/'evaluation'
    write(dest/'physical.csv',[dict(simulation_uid=k,**{a:b for a,b in x.items() if a!='response'})
                               for k,x in physical.items()])
    write(dest/'logical_metrics.csv',records)
    write(dest/'focus.csv',[x for x in records if x['focus']])
    summarize(records,dest)
    controls=gnn_controls(doc,tar)
    write(dest/'gnn_control.csv',controls)
    compare(records+controls,dest)
    dump(dest/'complete.json',dict(status='COMPLETE',physical=len(physical),logical=len(records)//6,
        launches=sum(x['launch_count'] for x in physical.values()),manifest_sha256=sha(MANIFEST)))


if __name__=='__main__':
    main()
