"""Post-hoc checks. These probes never call an optimizer or change selection."""
import sys
import numpy as np
import pandas as pd
import torch
from budget42.run import (setup,Replay,ROOT,REF,DIR,read_npz,path_for,write,sha,csv,ensure,jread,
                         vec,T,array,REPORT)
from budget42.analysis import TAB
from boundary41.metrics import rms


def fixed(run):
    inp,jobs=setup(run)
    exempt=csv(run/"reproduction_starts.csv")
    focus=set(exempt.loc[exempt.exceeded.notna()|(exempt.step_delta>0),"batch"])
    probes=[]
    for i,m,b,q,initial in jobs:
        path=path_for(run,i,m,b)
        if path.stem not in focus:
            continue
        replay=Replay(q)
        replay.reset(q)
        hist=read_npz(REF/DIR[b]/"batches"/f"{i:02}_{m}.npz")
        new=read_npz(path)
        for source,z,db,grad in [("archived",hist["log"][:,:,1:],hist["responses"],hist["grad"]),
                                  ("current",new["z"][:201],new["db"][:201],new["grad"][:201])]:
            z_gpu=q.z0.new_tensor(z)
            predictions=[]
            gradients=[]
            for u in range(201):
                with torch.no_grad():
                    replay.z.copy_(z_gpu[u])
                replay.cg.replay()
                predictions.append(replay.db.clone())
                gradients.append(replay.z.grad.clone())
            dd=abs(array(torch.stack(predictions))-db).max(2)
            dg=abs(array(torch.stack(gradients))-grad).max(2)
            ensure(dd.max()<1e-4 and dg.max()<1e-4,"fixed-input deviations")
            for j in range(3):
                probes.append(dict(batch=path.stem,source=source,start=j+1,max_abs_db=dd[:,j].max(),
                    max_abs_grad=dg[:,j].max(),n=201,over_db=int((dd[:,j]>1e-4).sum()),
                    over_grad=int((dg[:,j]>1e-4).sum())))
    inp.unchanged()
    if probes:
        pd.DataFrame(probes).to_csv(run/"prefix_replay.csv",index=False)


def audit(run):
    results=csv(run/"candidate_results.csv")
    meta=jread(run/"candidate_manifest.json")
    candidates=meta["candidates"]
    ensure(sha(run/"predictions.npz")==meta["predictions_sha256"] and len(candidates)==640,"manifest")
    pack=read_npz(run/"predictions.npz")
    targets=read_npz(run/"targets.npz")
    track=csv(run/"all_starts.csv")
    ensure(len(track)==1920 and np.array_equal(track.candidate_uid,pack["candidate_uid"]),"start IDs")
    x=results.set_index("candidate_uid")
    records=[]
    for v in candidates:
        row=x.loc[v["candidate_uid"]]
        ensure(row.target_uid==v["target_uid"] and row.start==v["start"] and
             row.init_uid==v["init_uid"] and v["status"]=="PENDING_SPECTRE" and
             v["parameter_order"]==list(v["parameters_si"]) and
             np.array_equal(vec(row.quantized_si),list(v["parameters_si"].values())),"candidate")
    for name,batch in track.groupby("batch"):
        p=run/"batches"/(name+".npz")
        info=jread(p.with_suffix(".json"))
        ensure(info["sha256"]==sha(p),"batch hash")
        a=read_npz(p)
        times=np.diff(np.r_[0,a["seconds"]])
        records.append(dict(batch=name,wall_seconds=info["seconds"],measured_optimizer_seconds=a["seconds"][-1],
                            max_interval_s=times.max(),interrupted=times.max()>60))
        for row in batch.itertuples():
            i=int(row.prediction_row)
            t=row.budget
            j=row.start-1
            target=targets["target_db"][targets["target_uid"]==row.target_uid][0]
            k=T.index(t)
            b=int(a["loss"][:t+1,j].argmin())
            ensure(row.best_iteration==b and bool(row.selected)==(a["qloss"][k].argmin()==j),"selection")
            for field,y in zip(["initial_db","instant_db","continuous_db","quantized_db"],
                               [a["db"][0,j],a["db"][t,j],a["db"][b,j],a["pred"][k,j]]):
                ensure(np.array_equal(pack[field][i],y),"response rows")
            for s,y in zip([row.instant_si,row.continuous_si,row.quantized_si],[a["si"][t,j],a["si"][b,j],a["quantized"][k,j]]):
                ensure(np.array_equal(vec(s),y),"SI rows")
            ensure(abs(rms(a["pred"][k,j]-target)-row.rmse)<1e-12,"RMSE")
    times=pd.DataFrame(records)
    times.to_csv(TAB/"timing_audit.csv",index=False)
    s=csv(TAB/"summary.csv")
    rates=csv(TAB/"predicted_pass_rates.csv")
    for (m,b,t),d in results[results.category!="difficult"].groupby(["method","boundary","budget"]):
        def sub(frame):
            return frame[(frame.scope=="Regular")&(frame.level=="winner")&(frame.topology=="All")&
                         (frame.method==m)&(frame.boundary==b)&(frame.budget==t)]
        ensure(len(d)==32 and abs(sub(s).iloc[0].rmse-d.rmse.mean())<1e-12,"mean")
        for row in sub(rates).itertuples():
            val=np.maximum(d.rmse,d.core) if row.band=="both" else d[row.band]
            ensure((val<=row.threshold_db).sum()==row.passed and row.n==32,"rate")
    clean=times[~times.interrupted]
    result=dict(**jread(run/"reproduction.json"),raw_wall_seconds=float(times.wall_seconds.sum()),
          interruption_batches=times.loc[times.interrupted,"batch"].tolist(),
          uninterrupted_batches=len(clean),measured_clean_seconds=float(clean.wall_seconds.sum()),
          optimizer_clean_seconds=float(clean.measured_optimizer_seconds.sum()),batches=len(times),trajectories=480,
          conditions=16,candidates=640,per_budget=160,stage_records=1920,model_frozen=True,
          status="COMPLETE_WITH_REPRODUCTION_EXCEPTION" if jread(run/"reproduction.json")["audited_starts"] else "COMPLETE",
          spectre_runs=0,bootstrap_draws=10000,signatures={p.name:sha(p) for p in sorted(run.iterdir())
              if p.is_file() and p.name not in ("verification.json","lock")})
    write(run/"verification.json",result)
    write(REPORT/"verification.json",result)
    print(result["status"],result["measured_clean_seconds"],result["optimizer_clean_seconds"])


if __name__=="__main__":
    run=ROOT/sys.argv[1]
    fixed(run)
    audit(run)
