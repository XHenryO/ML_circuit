"""Independent integrity and 200-step reproduction audit, before ranking."""
import argparse
import numpy as np
import pandas as pd
from budget42.run import (T, B, METHODS, TOL, DIR, ROOT, REF, TOPS, CHECK, csv, sha, jread,
                          ensure, read_npz, write, path_for, vec, setup, Trial, array, predict)
from boundary41.metrics import rms


def adam_error(a,stop):
    z,g = a["z"][:stop],a["grad"][:stop]
    first = np.zeros_like(z[0])
    second = first.copy()
    worst = 0.
    for i,grad in enumerate(g,1):
        first += .1*(grad-first)
        second = .999*second+.001*grad**2
        expected=z[i-1]-.01/(1-.9**i)*first/(np.sqrt(second)/np.sqrt(1-.999**i)+1e-8)
        worst=max(worst,float(np.max(abs(expected-a["raw"][i-1]))))
    return worst


def historical(run,partial=False):
    ref = jread(run/"run_metadata.json")
    stamp = sha(run/"run_metadata.json")
    ensure(sha(run/"experiment_config.yaml")==ref["config_sha"],"config hash")
    for f,h in ref["stamp"]["inputs"].items():
        ensure(sha(run/f)==h,f)
    targets=csv(run/"targets.csv")
    pack=read_npz(run/"targets.npz")
    hz=pack["hz200"]
    core=(hz>=1e10)&(hz<=4e10)
    records,chosen,checks=[],[],[]
    for b in B:
        folder=REF/DIR[b]
        prior=csv(folder/"all_starts.csv").set_index(["target_uid","method","start"])
        winners=csv(folder/"candidate_results.csv").set_index(["target_uid","method"])
        preds=read_npz(folder/"predictions.npz")
        bounds=csv(run/(b+"_bounds.csv")).groupby(["target_uid","method","start"],sort=False)
        ensure(sha(run/(b+"_bounds.csv"))==sha(folder/"parameter_bounds.csv"),"bounds")
        for i,r in targets.iterrows():
            uid=r.target_uid
            for m,method in enumerate(METHODS):
                p=path_for(run,i,m,b)
                if partial and not p.with_suffix(".json").exists():
                    continue
                info=jread(p.with_suffix(".json"))
                ensure(info["stamp"]==stamp and info["sha256"]==sha(p) and info["target_uid"]==uid and
                       info["topology"]==r.topology and info["method"]==method and info["boundary"]==b,"batch identity")
                oldpath=folder/"batches"/f"{i:02}_{m}.npz"
                ensure(jread(oldpath.with_suffix(".json"))["hash"]==sha(oldpath),"historical NPZ")
                a,h=read_npz(p),read_npz(oldpath)
                n=TOPS[r.topology]
                ensure(a["grad"].shape==a["z"].shape==a["si"].shape==(2001,3,n)
                       and a["db"].shape==(2001,3,200) and a["raw"].shape==(2000,3,n)
                       and a["seconds"].shape==(len(CHECK),) and (np.diff(a["seconds"])>0).all()
                       and all(np.isfinite(x).all() for x in a.values()),"shape/finite")
                y=pack["target_db"][i]
                err=a["db"]-y
                full=rms(err)
                mid=rms(err[:,:,core])
                delta=np.max(abs(.5*(full**2+mid**2)-a["loss"]))
                qerr=a["pred"]-y
                qr=rms(qerr)
                qc=rms(qerr[:,:,core])
                ensure(delta<1e-10 and np.max(abs((qr**2+qc**2)*.5-a["qloss"]))<1e-10,"loss reconstruction")
                ensure(np.array_equal(a["win"],a["qloss"].argmin(1)),"quantized winner")
                best=[]
                for k,t in enumerate(T):
                    idx=a["loss"][:t+1].argmin(0)
                    ensure(np.array_equal(idx,a["best"][k]),"prefix best")
                    best.append(a["loss"][idx,np.arange(3)])
                ensure((np.diff(best,axis=0)<=0).all(),"monotonicity")
                adam=adam_error(a,2000) if not partial else 0.
                ensure(adam<1e-10,"Adam reset or drift")
                key=dict(batch=p.stem,target_uid=uid,short=uid.split("|")[-1],topology=r.topology,method=method,boundary=b)
                checks.append(dict(**key,adam=adam,loss_error=delta,states=6003,updates=6000,seconds=info["seconds"],
                    sha256=info["sha256"],ibiass_grad_max=abs(a["grad"][:,:,-1]).max() if r.topology=="CTLE-Path" else None))
                for j in range(3):
                    idx=(uid,method,j+1)
                    row=prior.loc[idx]
                    d=bounds.get_group(idx)
                    ensure(info["init_uid"][j]==row.init_uid and row.topology==r.topology and row.boundary==b
                           and d.init_uid.eq(row.init_uid).all() and np.array_equal(d.initial,vec(row.init_si))
                           and np.array_equal(d.xmin,vec(row.min_si)) and np.array_equal(d.xmax,vec(row.max_si))
                           and np.array_equal(d.z0,a["z"][0,j]),"key/initial/bounds")
                    z=a["z"][:,j]
                    ensure(np.array_equal(np.clip(a["raw"][:,j],d.zmin.values,d.zmax.values),z[1:]),"clamp")
                    x=d.offset.values+z*d.span.values
                    x[:,d.log.values]=np.exp(x[:,d.log.values])
                    np.testing.assert_allclose(x,a["si"][:,j],rtol=1e-12,atol=0)
                    q=x[a["best"][:,j]].copy()
                    for col,s in enumerate(d.step):
                        if s:
                            q[:,col]=np.clip(np.rint(q[:,col]/s),np.ceil(d.xmin.iloc[col]/s-1e-8),
                                            np.floor(d.xmax.iloc[col]/s+1e-8))*s
                    np.testing.assert_allclose(q,a["quantized"][:,j],rtol=1e-11,atol=0)
                    bt=a["best"][0,j]
                    ensure(row.best_iteration==h["best"][j] and np.array_equal(vec(row.quantized_si),h["quantized"][j]),"old rows")
                    rec=dict(**key,start=j+1,init_uid=row.init_uid,initial_bounds_exact=True,
                         initial_loss=abs(a["loss"][0,j]-row.initial_loss),
                         initial_db=abs(a["db"][0,j]-h["responses"][0,j]).max(),
                         grad0=abs(a["grad"][0,j]-h["grad"][0,j]).max(),
                         step1=abs(z[1]-h["log"][1,j,1:]).max(),prefix_z=abs(z[:201]-h["log"][:,j,1:]).max(),
                         prefix_loss=abs(a["loss"][:201,j]-h["log"][:,j,0]).max(),
                         best_loss=abs(a["loss"][bt,j]-row.best_loss),best_step=bt,prior_step=row.best_iteration,
                         step_delta=abs(bt-row.best_iteration),continuous_relative=abs(x[bt]/h["continuous"][j]-1).max(),
                         quantized_relative=abs(a["quantized"][0,j]/h["quantized"][j]-1).max(),
                         pred_db=abs(a["pred"][0,j]-h["pred"][j]).max(),full=abs(qr[0,j]-row.rmse),
                         core=abs(qc[0,j]-row.core),prior_selected=row.selected,selected=(j==a["win"][0]))
                    rec["exceeded"]=",".join(k for k,v in TOL.items() if rec[k]>v)
                    records.append(rec)
                w=winners.loc[uid,method]
                j=a["win"][0]
                chosen.append(dict(**key,start=j+1,prior_start=w.start,init_uid=info["init_uid"][j],prior_init_uid=w.init_uid,
                         changed=(j+1!=w.start),pred_db=abs(a["pred"][0,j]-preds["quantized_db"][int(w.prediction_row)]).max(),
                         full=abs(qr[0,j]-w.rmse),core=abs(qc[0,j]-w.core),prior_rmse=w.rmse,new_rmse=qr[0,j],
                         loss=abs(a["qloss"][0,j]-w.loss_db2),quantized_relative=abs(a["quantized"][0,j]/vec(w.quantized_si)-1).max()))
    frames=list(map(pd.DataFrame,[records,chosen,checks]))
    if not partial:
        ensure(list(map(len,frames))==[480,160,160],"batch coverage")
        for name,frame in zip(["reproduction_starts","reproduction_winners","batch_integrity"],frames):
            frame.to_csv(run/(name+".csv"),index=False)
    for df in frames[:2]:
        print(len(df),{k:(round(float(df[k].max()),9),int((df[k]>v).sum())) for k,v in TOL.items() if k in df})
    print("winner changes",int(frames[1].changed.sum()),"steps",int((frames[0].step_delta>0).sum()))
    return frames


def diagnostics(run,starts,win):
    """Controlled numerical audit on archived inputs. Never substitute a replay candidate."""
    inp,jobs=setup(run)
    rejected=set(starts.loc[starts.exceeded.ne(""),"batch"])|set(win.loc[win.changed,"batch"])
    rows=[]
    for i,m,b,q,initial in jobs:
        p=path_for(run,i,m,b)
        if p.stem not in rejected:
            continue
        base=read_npz(REF/DIR[b]/"batches"/f"{i:02}_{m}.npz")
        a=read_npz(p)
        old=array(predict(q.top,q.target.new_tensor(base["quantized"])))
        new=array(predict(q.top,q.target.new_tensor(a["quantized"][0])))
        orig=Trial(q.top,initial,array(q.target),b).collect()
        for j in range(3):
            idx=np.argmax(abs(a["z"][:201,j]-base["log"][:,j,1:]).max(1))
            z=q.z0.new_tensor(base["log"][idx,:,1:]).requires_grad_()
            loss,db=q.forward(z)
            import torch
            grad=torch.autograd.grad(loss.sum(),z)[0]
            rows.append(dict(batch=p.stem,start=j+1,old_replay_db=abs(old[j]-base["pred"][j]).max(),
                 new_replay_db=abs(new[j]-a["pred"][0,j]).max(),max_drift_step=idx,
                 fixed_z_db=abs(array(db)[j]-base["responses"][idx,j]).max(),
                 fixed_z_grad=abs(array(grad)[j]-base["grad"][idx,j]).max(),
                 eager_vs_old_pred=abs(orig["pred"][j]-base["pred"][j]).max(),
                 eager_vs_new_pred=abs(orig["pred"][j]-a["pred"][0,j]).max(),
                 eager_vs_old_quant=abs(orig["quantized"][j]/base["quantized"][j]-1).max(),
                 eager_vs_old_best_loss=abs(orig["log"][:,j,0].min()-base["log"][:,j,0].min()),
                 eager_step=orig["best"][j],eager_win=orig["loss"].argmin()+1))
        print("audit",p.stem,flush=True)
    inp.unchanged()
    if rows:
        df=pd.DataFrame(rows)
        df.to_csv(run/"fixed_input_replay.csv",index=False)
        ensure(df[["old_replay_db","new_replay_db","fixed_z_db"]].max().max()<1e-4,"fixed input drift")


def verify(run):
    starts,win,checks=historical(run)
    diagnostics(run,starts,win)
    summary={}
    for name,df in [("starts",starts),("winners",win)]:
        summary[name]={k:dict(tol=v,max=float(df[k].max()),count=int((df[k]>v).sum()))
                       for k,v in TOL.items() if k in df}
    summary.update(step_changes=int((starts.step_delta!=0).sum()),max_step_change=int(starts.step_delta.max()),
        winner_changes=int(win.changed.sum()),max_adam_error=float(checks.adam.max()),
        max_loss_error=float(checks.loss_error.max()),checked_states=int(checks.states.sum()),
        checked_updates=int(checks.updates.sum()),max_ibiass_gradient=float(checks.ibiass_grad_max.max()),
        path_gradient_states=int(checks[checks.topology=="CTLE-Path"].states.sum()),
        audited_starts=int(starts.exceeded.ne("").sum()),meta=sha(run/"run_metadata.json"),
        all_prefix_minima_monotone=True,initial_bounds_exact=True)
    write(run/"reproduction.json",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--partial",action="store_true")
    arg=parser.parse_args()
    if arg.partial:
        historical(ROOT/arg.run,True)
    else:
        verify(ROOT/arg.run)
