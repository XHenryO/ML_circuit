"""Prefix exports and post-selection support measures. All thresholds are predicted."""
import sys
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from base import *
from itertools import groupby
TH=[.05,.1,.25,.5,1,2]
def inside(x,b):return (x>=b[0]*(1-1e-11))&(x<=b[1]*(1+1e-11))
def rms(x,axis=-1):
    return np.sqrt(np.mean(x*x,axis=axis))
def longest(v):
    return max((sum(1 for _ in x) for k,x in groupby(v) if k),default=0)
def close(x,y):
    return np.isclose(x,y,rtol=1e-9,atol=0)
def first(v):
    return int(np.argmax(v)) if np.any(v) else np.nan
def scale(x,b):
    return np.where(b.log.values,np.log(x),x)
def norm(x,b,lo='min',hi='max'):
    a=scale(b[lo].values,b)
    return (scale(x,b)-a)/(scale(b[hi].values,b)-a)

BANDS = {"lf":(1e5,1e8),"100M_5G":(1e8,5e9),"5_10G":(5e9,1e10),
         "core":(1e10,4e10),"40_60G":(4e10,6e10),"60_100G":(6e10,1e11)}


def support(run):
    defs=csv(PREV/"tables/boundary_definition.csv")
    root=DEMO/"dataset_4abc"
    pool=csv(root/"splits.csv").query('split=="train" and numeric_op_pass and ac_valid')
    out={}
    prior=csv(PREV/"tables/support_reference.csv").set_index("topology")
    for t,d in defs.groupby("topology"):
        d=d.copy().reset_index(drop=True)
        d["log"]=d.sampling_scale.eq("log")
        idx=pool[pool.topology==t]
        keep=set(idx.merged_row)
        train=pd.read_csv(root/t/"dataset.csv",usecols=["uid",*d.field],float_precision="round_trip",
                 skiprows=lambda i:i>0 and i-1 not in keep).set_index("uid").loc[idx.uid,d.field]
        tree=cKDTree(norm(train.values,d))
        p95=np.quantile(tree.query(tree.data,21)[0][:,[1,5,20]]/np.sqrt(len(d)),.95,axis=0)
        ensure(np.array_equal(p95,prior.loc[t].values[1:]) and len(train)==prior.loc[t,"n"],"support")
        out[t]=d,tree,train.index.to_numpy(),p95[2]
    assert sha(run/"support_reference.csv")==sha(G/"support_reference.csv")
    return out


def per_start(a,j,d,rule,pool,y,hz):
    _,tree,uids,p95=pool
    x=a["si"][:,j]
    z=a["z"][:,j]
    g=a["grad"][:,j]
    raw=a["raw"][:,j]
    lo=z<=rule.zmin.values+1e-9
    hi=z>=rule.zmax.values-1e-9
    free=~rule.zero_span.values
    lo&=free
    hi&=free
    hit=lo|hi
    outward=((lo&(g>0))|(hi&(g<0)))&(abs(g)>1e-6)
    block=abs(raw-z[1:])
    proposal=abs(raw-z[:-1])
    e=a["db"][:,j]-y
    full=rms(e)
    mid=rms(e[:,(hz>=1e10)&(hz<=4e10)])
    loss=a["loss"][:,j]
    best=np.minimum.accumulate(loss)
    fields=rule.field.tolist()
    init=rule.initial.values
    def fmt(v):
        return json.dumps(dict(zip(fields,v.tolist())),separators=(",",":"))
    for k,t in enumerate(T):
        bt=int(a["best"][k,j])
        q=a["quantized"][k,j]
        err=a["pred"][k,j]-y
        active=outward[t-19:t+1].all(0)
        before=proposal[:t].sum(0)
        blocked=block[:t].sum(0)
        trunc=block[:t]>1e-12
        qlow=close(q,rule.xmin.values)
        qhigh=close(q,rule.xmax.values)
        qlow&=free
        qhigh&=free
        final=norm(q,d)
        dist,ids=tree.query(final,20)
        dist/=np.sqrt(len(q))
        movement=final-norm(init,d)
        def outside(lo,hi):
            return int((~inside(q,[lo.values,hi.values])).sum())
        tail=loss[t-199:t+1]
        info=dict(budget=t,start=j+1,selected=bool(j==a["win"][k]),init_uid=rule.init_uid[0],
            init_stage=rule.stage[0],init_group=rule.group[0],init_si=fmt(init),min_si=fmt(rule.xmin),max_si=fmt(rule.xmax),
            instant_si=fmt(x[t]),continuous_si=fmt(x[bt]),quantized_si=fmt(q),initial_rmse=full[0],initial_loss=loss[0],
            instant_loss=loss[t],instant_rmse=full[t],instant_core=mid[t],best_iteration=bt,best_loss=loss[bt],
            best_at_end=bt==t,best_fraction=bt/t,continuous_rmse=full[bt],continuous_core=mid[bt],
            end_gap=loss[t]-loss[bt],last200_std=tail.std(),last200_up=(np.diff(tail)>0).mean(),
            loss_db2=a["qloss"][k,j],weighted=np.sqrt(a["qloss"][k,j]),rmse=rms(err),mae=abs(err).mean(),
            max_abs=abs(err).max(),quantization_db=rms(err)-full[bt],quantization_db2=a["qloss"][k,j]-loss[bt],
            displacement=rms(movement),nearest=dist[0],nearest_uid=uids[ids[0]],k5=dist[4],k20=dist[19],
            sparse=dist[19]>p95,beyond_group=outside(rule.config_min,rule.config_max),
            beyond_group_train=outside(rule.train_min,rule.train_max),beyond_train=outside(d.train_min,d.train_max),
            beyond_default=outside(d["min"],d["max"]),initial_hit=hit[0].any(),best_hit=hit[bt].any(),
            instant_hit=hit[t].any(),quant_hit=(qlow|qhigh).any(),ever=hit[:t+1].any(),persistent=active.any(),
            best_out=outward[bt].any(),projection_rate=trunc.mean(),projected_steps=trunc.any(1).mean(),
            blocked_ratio=blocked.sum()/before.sum() if before.sum() else 0.,blocked=blocked.sum(),proposal=before.sum(),
            actual_rmse=PENDING,surrogate_rmse=PENDING,numeric_op=PENDING,power=PENDING)
        info.update(high=rms(err[hz>4e10]),initial_core=mid[0],initial_weighted=np.sqrt(loss[0]),
            improvement=full[0]-rms(err),improvement_pct=100*(1-rms(err)/full[0]),
            first_hit=first(hit[:t+1].any(1)),max_simultaneous=hit[:t+1].sum(1).max(),
            endpoint_count=hit[t].sum(),continuous_count=hit[bt].sum(),quant_count=(qlow|qhigh).sum(),
            proposal_count=int(trunc.sum()),grad_peak=abs(g[:t+1]).max())
        info["risk"]=bool(info["sparse"] or info["beyond_train"])
        for name,(low,high) in BANDS.items():
            info[name]=rms(err[(hz>=low)&(hz<=high)])
        for w in [20,50,100,200]:
            info["last"+str(w)]=best[t-w]-best[t]
            info["instant_drop"+str(w)]=loss[t-w]-loss[t]
        for th in TH:
            passed=np.maximum(full[:t+1],mid[:t+1])<=th
            info[f"first_{th}"]=first(passed)
            info[f"retained_{th}"]=bool(passed.any() and passed[int(first(passed)):].all())
            info[f"stable_from_{th}"]=int(np.flatnonzero(~passed)[-1]+1 if not passed.all() else 0) if passed[-1] else np.nan
            info[f"pass_{th}"]=bool(max(info["rmse"],info["core"])<=th)
        params=[]
        for col,f in enumerate(fields):
            params.append(dict(field=f,unit=d.unit[col],lower=rule.xmin[col],upper=rule.xmax[col],
                zero_span=not free[col],first_hit=first(hit[:t+1,col]),longest_hit=longest(hit[:t+1,col]),
                ever_low=lo[:t+1,col].any(),ever_high=hi[:t+1,col].any(),endpoint_low=lo[t,col],endpoint_high=hi[t,col],
                best_low=lo[bt,col],best_high=hi[bt,col],endpoint_hit=hit[t,col],quant_hit=qlow[col] or qhigh[col],
                low_proposals=(raw[:t,col]<rule.zmin[col]-1e-12).sum(),high_proposals=(raw[:t,col]>rule.zmax[col]+1e-12).sum(),
                low_block=np.maximum(rule.zmin[col]-raw[:t,col],0).sum(),high_block=np.maximum(raw[:t,col]-rule.zmax[col],0).sum(),
                initial=init[col],instant=x[t,col],continuous=x[bt,col],quantized=q[col],global_move=movement[col],
                low_rate=lo[:t+1,col].mean(),high_rate=hi[:t+1,col].mean(),quant_low=qlow[col],quant_high=qhigh[col],
                ever_hit=hit[:t+1,col].any(),best_hit=hit[bt,col],persistent=active[col],outward_count=outward[:t+1,col].sum(),
                gradient_best=g[bt,col],grad_max=abs(g[:t+1,col]).max(),projection_rate=trunc[:,col].mean(),
                blocked=blocked[col],proposal=before[col],blocked_ratio=blocked[col]/before[col] if before[col]>0 else 0.))
        yield info,params


def export(run):
    ensure(jread(run/"complete.json")["updates"]==960000,"verify first")
    pools=support(run)
    target=csv(run/"targets.csv")
    pack=read_npz(run/"targets.npz")
    hz=pack["hz200"]
    core=(hz>=1e10)&(hz<=4e10)
    rows,params,snapshots,curves,manifest=[],[],[],[],[]
    for b in B:
        bounds=csv(run/(b+"_bounds.csv")).groupby(["target_uid","method","start"])
        for i,r in target.iterrows():
            y=pack["target_db"][i]
            pool=pools[r.topology]
            d=pool[0]
            for m,method in enumerate(METHODS):
                p=path_for(run,i,m,b)
                ensure(sha(p)==jread(p.with_suffix(".json"))["sha256"],"batch hash")
                a=read_npz(p)
                interrupted=bool(np.diff(a["seconds"]).max()>60)
                base=dict(batch=p.stem,target_uid=r.target_uid,short=r.target_uid.split("|")[-1],
                    topology=r.topology,category=r.category,method=method.replace("_GNN","_C"),boundary=b)
                for j in range(3):
                    rule=bounds.get_group((r.target_uid,method,j+1)).reset_index(drop=True)
                    ensure(d.field.tolist()==rule.field.tolist(),"field order")
                    for k,(info,dev) in enumerate(per_start(a,j,d,rule,pool,y,hz)):
                        t=T[k]
                        bt=info["best_iteration"]
                        meta=dict(**base,budget=t,start=j+1,init_uid=info["init_uid"],selected=info["selected"])
                        params.extend(dict(**meta,**v) for v in dev)
                        rid=f"{run.name}_{b}_{2*i+m+1:03}_{t:04}_{j+1}"
                        curves.append([a["db"][0,j],a["db"][t,j],a["db"][bt,j],a["pred"][k,j]])
                        info.update(candidate_uid=rid,prediction_row=len(curves)-1,elapsed_raw=a["seconds"][CHECK.index(t)],
                          interrupted=interrupted,seconds=np.nan if interrupted else a["seconds"][CHECK.index(t)],
                          rmse_std=rms(a["pred"][k]-y).std(),rmse_range=np.ptp(rms(a["pred"][k]-y)),
                          pair_param=pdist(norm(a["quantized"][k],d)).mean()/np.sqrt(len(d)),
                          pair_response=pdist(a["pred"][k]).mean()/np.sqrt(200))
                        rows.append(dict(**base,**info))
                        if info["selected"]:
                            manifest.append(dict(**meta,candidate_uid=rid,parameters_si=json.loads(info["quantized_si"]),
                              parameter_order=d.field.tolist(),units=d.unit.tolist(),design_sha256=d.design_sha256[0],
                              prediction_row=info["prediction_row"],best_iteration=bt,loss_db2=float(info["loss_db2"]),
                              full_rmse_db=float(info["rmse"]),core_rmse_db=float(info["core"]),risk=info["risk"],
                              stage=info["init_stage"],source_group=info["init_group"],status=PENDING))
                for loc,u in enumerate(CHECK):
                    bt=a["loss"][:u+1].argmin(0)
                    values=a["loss"][bt,np.arange(3)]
                    for j in range(3):
                        err=a["db"][bt[j],j]-y
                        snapshots.append(dict(**base,start=j+1,step=u,elapsed_raw=a["seconds"][loc],
                            seconds=np.nan if interrupted else a["seconds"][loc],best_step=bt[j],
                            best_start=j==values.argmin(),instant_rmse=rms(a["db"][u,j]-y),instant_loss=a["loss"][u,j],
                            best_loss=values[j],best_weighted=np.sqrt(values[j]),best_rmse=rms(err),best_core=rms(err[core])))
    frame=pd.DataFrame(rows)
    chosen=frame[frame.selected]
    ensure(len(frame)==1920 and frame.candidate_uid.is_unique and len(chosen)==len(manifest)==640 and
           chosen.groupby(["target_uid","method","boundary","budget"]).size().eq(1).all(),"coverage")
    ensure(chosen.groupby("budget").size().eq(160).all() and len(snapshots)==7680,"budget coverage")
    for file,obj in dict(all_starts=frame,candidate_results=chosen,parameter_diagnostics=params,
            snapshots=snapshots,candidate_parameters=[dict(candidate_uid=v["candidate_uid"],target_uid=v["target_uid"],
            topology=v["topology"],method=v["method"],boundary=v["boundary"],budget=v["budget"],
            status=PENDING,**v["parameters_si"]) for v in manifest]).items():
        pd.DataFrame(obj).to_csv(run/(file+".csv"),index=False)
    initial,instant,continuous,quantized=np.stack(curves).transpose(1,0,2)
    archive(run/"predictions.npz",dict(candidate_uid=frame.candidate_uid.to_numpy(str),hz200=hz,initial_db=initial,
            instant_db=instant,continuous_db=continuous,quantized_db=quantized))
    write(run/"candidate_manifest.json",dict(run=run.name,registry_sha256=sha(R/"model_registry.json"),config_sha256=sha(run/"experiment_config.yaml"),
           targets_sha256=sha(run/"targets.npz"),predictions_sha256=sha(run/"predictions.npz"),candidates=manifest))
    print("exported",len(chosen),"candidates",flush=True)


if __name__=="__main__":
    export(R)
