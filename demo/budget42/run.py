"""Step 4A.2. Run from demo with .venv/Scripts/python -B -m budget42.run."""
import argparse
import json
import msvcrt
import re
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from torch.fx.experimental.proxy_tensor import make_fx
from boundary41.run import (DEMO, OLD, REPORT as PREV, ROOT as BASE, HASH, DIR, METHODS, TOPS,
                             Trial, Inputs, Topology, audit_pool, array, predict, sha, jread, csv, vec, CONFIG)
from inverse.inputs import ensure

REF = BASE/"run_20261220T112704Z"
ROOT = DEMO/"results/inverse/STEP4A_2"
REPORT = DEMO/"reports/inverse_step4a_2_budget_analysis"
B = ("B1","B2")
T = (200,500,1000,2000)
CHECK = (0,10,25,50,100,150,200,300,400,500,750,1000,1250,1500,1750,2000)
PENDING = "PENDING_SPECTRE"
TOL = dict(initial_loss=1e-4,initial_db=1e-4,grad0=1e-4,step1=1e-7,best_loss=1e-4,
           quantized_relative=.002,pred_db=.005,full=.005,core=.005)


def write(p,obj):
    tmp = p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
    tmp.replace(p)


def archive(p,a):
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**a)
    tmp.replace(p)


def read_npz(p):
    with np.load(p,allow_pickle=False) as z:
        return dict(z)


def path_for(run,i,m,b):
    return run/"batches"/f"{i:02}_{m}_{b}.npz"


def setup(run):
    ref = jread(REF/"run_metadata.json")
    sig = ref["signature"]
    verify = jread(PREV/"verification.json")
    ensure(verify["status"]=="PASS" and verify==jread(REF/"verification.json"),"historical check")
    for f,h in verify["analysis_sources"].items():
        ensure(sha(DEMO/"boundary41"/f)==h,f)
    for f,h in jread(OLD/"run_metadata.json")["inverse_sources"].items():
        ensure(sha(DEMO/"inverse"/f)==h,f)
    ensure(sha(OLD/"spectre_candidate_manifest.json")==sig["baseline"] and
           sha(OLD/"all_starts.csv")==sig["starts"] and sha(CONFIG)==sig["config"]
           and sha(OLD/"targets.npz")==sha(REF/"targets.npz")==sig["targets"]
           and sha(REF/"targets.csv")==sha(OLD/"targets.csv")
           and sha(PREV/"tables/boundary_audit.csv")==sig["bounds"],"original signature")
    cfg = yaml.safe_load((REF/"experiment_config.yaml").read_bytes())
    ensure(sha(REF/"experiment_config.yaml")==jread(REF/"formal_execution.json")["stamp"]["config"]
           and cfg["experiment"]=="STEP4A_1"
           and all(cfg[k]==v for k,v in yaml.safe_load(CONFIG.read_bytes()).items() if k!="experiment"),"config")
    ensure(cfg["learning_rate"]==.01 and cfg["optimizer"]=="Adam" and cfg["seed"]==42 and
           cfg["n_starts"]==3 and cfg["max_iterations"]==200 and cfg["core_band_weight"]==
           cfg["full_band_weight"]==.5 and cfg["core_hz"]==[1e10,4e10],"controls")
    torch.manual_seed(42)
    inp = Inputs(cfg)
    ensure(inp.device.type=="cuda" and inp.provenance["checkpoint_sha256"]==HASH and
           inp.provenance["best_epoch"]==51 and all(inp.provenance[k]==ref[k] for k in
           ["identity","validation_predictions_sha256","checkpoint_sha256","best_epoch"]),"proxy")
    tops = {t:Topology(inp,t) for t in TOPS}
    for t in tops.values():
        audit_pool(t,[],[])
        ensure(len(t.train)==ref["train_pool"][t.name],"train pool")
    starts = csv(REF/"initializations.csv")
    ensure(starts.equals(csv(OLD/"all_starts.csv")[starts.columns]) and len(starts)==240,"initializations")
    targets = csv(REF/"targets.csv")
    pack = read_npz(REF/"targets.npz")
    ensure(targets.target_uid.nunique()==len(targets)==40 and np.array_equal(pack["hz200"],inp.hz)
           and np.array_equal(pack["indices"],inp.indices) and np.array_equal(pack["target_uid"],targets.target_uid),"targets")
    tables = {}
    for b in B:
        folder = REF/DIR[b]
        man = folder/"candidate_manifest.json"
        ensure(sha(man)==verify[b]["manifest_sha256"],"manifest")
        for f,h in jread(man)["files"].items():
            ensure(sha(folder/f)==h,f)
        tables[b] = csv(folder/"parameter_bounds.csv").groupby(["target_uid","method","start"],sort=False)
    jobs = []
    for i,r in targets.iterrows():
        t = tops[r.topology]
        target = pack["target_db"][i]
        ensure(np.array_equal(target,t.val_db[t.val.uid==r.target_uid][0]),"target dB")
        for m,method in enumerate(METHODS):
            rows = starts[(starts.target_uid==r.target_uid)&(starts.method==method)]
            ensure(rows.start.tolist()==[1,2,3] and rows.topology.eq(t.name).all(),"start order")
            for b in B:
                q = Trial(t,rows,target,b)
                q.bounds = np.stack([array(q.decode(v)) for v in (q.lo,q.hi)],axis=1)
                for j,s in enumerate(rows.itertuples()):
                    h = tables[b].get_group((r.target_uid,method,j+1))
                    ensure(h.field.tolist()==t.names and h.init_uid.eq(s.init_uid).all() and
                           h.boundary.eq(b).all() and h.topology.eq(t.name).all() and
                           h.stage.eq(s.init_stage).all() and h.group.eq(s.init_group).all(),"UID")
                    for name,v in dict(zmin=q.lo,zmax=q.hi,z0=q.z0,offset=q.offset,span=q.span).items():
                        ensure(np.array_equal(array(v)[j],h[name]),name)
                    ensure(np.array_equal(h.initial,q.initial[j]),"initial SI")
                    np.testing.assert_allclose(q.bounds[j],h[["xmin","xmax"]].values.T,rtol=1e-11,atol=0)
                jobs.append((i,m,b,q,rows))
    cfg.update(experiment="STEP4A_2",max_iterations=2000,budgets=list(T),checkpoints=list(CHECK),
               variants={b:DIR[b] for b in B},local_radius_applies_only="disabled, B0 historical reference only",
               seed_bootstrap=42,bootstrap_draws=10000,tolerances=TOL,flat_db=1e-3,
               severe_screen="union of >=25% squared full RMSE share in Full over 16 conditions",
               adam="torch.optim.Adam defaults lr=0.01, no reset",status=PENDING)
    stamp = dict(executor=sha(Path(__file__)),config=cfg,reference=sha(REF/"verification.json"),
                 checkpoint=HASH,inputs={f:sha(REF/f) for f in ("initializations.csv","targets.csv","targets.npz")})
    if (run/"run_metadata.json").exists():
        ensure(stamp==jread(run/"run_metadata.json")["stamp"],"resume identity")
        ensure(yaml.safe_load((run/"experiment_config.yaml").read_bytes())==cfg,"resume config")
    else:
        for f in stamp["inputs"]:
            shutil.copyfile(REF/f,run/f)
        for b in B:
            shutil.copyfile(REF/DIR[b]/"parameter_bounds.csv",run/(b+"_bounds.csv"))
        (run/"experiment_config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf8")
        write(run/"run_metadata.json",dict(**inp.provenance,stamp=stamp,run_id=run.name,train_pool=ref["train_pool"],
              original=str(OLD),reference=str(REF),start_utc=datetime.now(timezone.utc).isoformat(),
              free_GB=shutil.disk_usage(run).free/2**30,config_sha=sha(run/"experiment_config.yaml")))
    for f,h in stamp["inputs"].items():
        ensure(sha(run/f)==h,f)
    for b in B:
        ensure(sha(run/(b+"_bounds.csv"))==sha(REF/DIR[b]/"parameter_bounds.csv"),b)
    inp.unchanged()
    return inp,jobs


class Replay:
    """Capture just the original three-start forward/backward. Adam is eager."""
    def __init__(self,q):
        top = q.top
        self.offset,self.span,self.target = [v.clone() for v in (q.offset,q.span,q.target)]
        # Static graph count inside the single-graph vmap. No change in reduction order requested.
        fn = make_fx(lambda x:predict(top,x),_error_on_data_dependent_ops=False)(q.decode(q.z0))
        fn.graph.eliminate_dead_code()
        fn.recompile()
        # The captured kernels retain device addresses, not Python references.
        # Pin all FX constants (edge and embedding indices) for the full run.
        self.fn = fn
        self.logs = q.logs
        self.z = torch.nn.Parameter(q.z0.clone())
        def one():
            self.z.grad=None
            x = self.offset+self.z*self.span
            db = self.fn(torch.where(self.logs,x.exp(),x))
            loss = (db-self.target).square() @ top.inputs.weight_tensor
            loss.sum().backward()
            return loss.detach(),db.detach()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                one()
        torch.cuda.current_stream().wait_stream(stream)
        self.cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.cg,stream=stream):
            self.loss,self.db = one()

    def reset(self,q):
        with torch.no_grad():
            for a,b in zip((self.offset,self.span,self.target,self.z),(q.offset,q.span,q.target,q.z0)):
                a.copy_(b)

    def check(self,q):
        self.reset(q)
        self.cg.replay()
        z = q.z0.clone().requires_grad_()
        loss,db = q.forward(z)
        grad = torch.autograd.grad(loss.sum(),z)[0]
        q.responses.clear()
        errs = [float(abs(array(a-b)).max()) for a,b in zip((loss,db,grad),(self.loss,self.db,self.z.grad))]
        ensure(max(errs[:2])<1e-4 and errs[2]<1e-4,"static path "+str(errs))
        return errs


def optimize(q,g,n=2000):
    g.reset(q)
    z = g.z
    opt = torch.optim.Adam([z],lr=.01)
    states = z.new_empty((n+1,*z.shape))
    grads,raw = torch.empty_like(states),torch.empty_like(states[:-1])
    losses = z.new_empty((n+1,3))
    db = z.new_empty((n+1,3,200))
    times = []
    torch.cuda.synchronize()
    tic = time.perf_counter()
    with torch.no_grad():
        for step in range(n+1):
            g.cg.replay()
            states[step].copy_(z)
            grads[step].copy_(z.grad)
            losses[step].copy_(g.loss)
            db[step].copy_(g.db)
            if step in CHECK:
                torch.cuda.synchronize()
                times.append(time.perf_counter()-tic)
            if step<n:
                opt.step()
                raw[step].copy_(z)
                z.clamp_(q.lo,q.hi)
        ensure(int(opt.state[z]["step"])==n,"update count")
        a = dict(z=array(states),grad=array(grads),raw=array(raw),loss=array(losses),
                 db=array(db),si=array(q.decode(states)),seconds=np.array(times))
    ensure(all(np.isfinite(v).all() for v in a.values()) and
           np.array_equal(a["z"][0],array(q.z0)) and
           np.array_equal(np.clip(a["raw"],array(q.lo),array(q.hi)),a["z"][1:]),"states")
    calc = ((a["db"]-array(q.target))**2)@q.top.inputs.weights
    np.testing.assert_allclose(calc,a["loss"],rtol=1e-12,atol=1e-12)
    return a


@torch.no_grad()
def select(q,a,steps):
    data = []
    for t in steps:
        best = a["loss"][:t+1].argmin(0)
        q.continuous = a["si"][best,np.arange(3)]
        quant = q.round_to_grid()
        pred = array(predict(q.top,q.target.new_tensor(quant)))
        loss = (pred-array(q.target))**2 @ q.top.inputs.weights
        data.append((best,quant,pred,loss,int(loss.argmin())))
    a.update({k:np.array(v) for k,v in zip(["best","quantized","pred","qloss","win"],zip(*data))})
    ensure(all(np.isfinite(v).all() for v in a.values()),"finite")


def smoke(jobs,graphs):
    results = {}
    for i,m,b,q,rows in jobs:
        name = q.top.name
        if name not in graphs:
            graphs[name]=Replay(q)
        if i%10!=0:
            continue
        g = graphs[name]
        errs=g.check(q)
        test = optimize(q,g,10)
        select(q,test,[0,10])
        ref = Trial(q.top,rows,array(q.target),b).run(10)
        delta = float(abs(test["z"]-ref.log[:,:,1:]).max())
        loss = float(abs(test["loss"]-ref.log[:,:,0]).max())
        pred = float(abs(test["pred"][-1]-ref.pred).max())
        ensure(delta<1e-4 and loss<1e-3 and pred<.005 and test["win"][-1]==ref.loss.argmin(),
               str((name,m,b,delta,loss,pred)))
        results[f"{i}_{m}_{b}"]=dict(initial=errs,z=delta,loss=loss,pred=pred)
    import gc
    gc.collect()
    for i,m,b,q,rows in jobs:
        if i%10==9 and m==1 and b=="B2":
            graphs[q.top.name].check(q)
    return results


def execute(run,check):
    (run/"batches").mkdir(exist_ok=True)
    inp,jobs = setup(run)
    graphs = {}
    result = smoke(jobs,graphs)
    print("smoke passed",len(result),flush=True)
    if not (run/"smoke.json").exists():
        write(run/"smoke.json",result)
    if check:
        return
    stamp=sha(run/"run_metadata.json")
    total=0.
    errors=[]
    for count,(i,m,b,q,rows) in enumerate(jobs,1):
        p=path_for(run,i,m,b)
        mark=p.with_suffix(".json")
        try:
            if mark.exists():
                info=jread(mark)
                ensure(info["stamp"]==stamp and info["sha256"]==sha(p),"resume hash")
            else:
                tic=time.perf_counter()
                g=graphs[q.top.name]
                errs=g.check(q)
                a=optimize(q,g)
                select(q,a,T)
                archive(p,a)
                info=dict(stamp=stamp,sha256=sha(p),seconds=time.perf_counter()-tic,
                    checks=errs,target_uid=rows.iloc[0].target_uid,init_uid=rows.init_uid.tolist(),
                    topology=q.top.name,method=METHODS[m],boundary=b,updates=6000)
                write(mark,info)
            total+=info["seconds"]
            if count%8==0:
                inp.unchanged()
                print(count,"/160",q.top.name,round(total,1),"s",flush=True)
        except Exception:
            errors.append(p.name)
            with (run/"errors.log").open("a",encoding="utf8") as f:
                f.write(str(p)+"\n"+traceback.format_exc())
            raise
    inp.unchanged()
    if not (run/"complete.json").exists():
        write(run/"complete.json",dict(batches=160,states=960480,updates=960000,seconds=total,
              finished=datetime.now(timezone.utc).isoformat(),gpu_peak_mb=torch.cuda.max_memory_allocated()/2**20,
              frozen=True,errors=errors))


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--run",default=datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ"))
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--status",action="store_true")
    args=cli.parse_args()
    ensure(re.fullmatch(r"run_\d{8}T\d{6}Z",args.run),"run name")
    run=ROOT/args.run
    print(run,flush=True)
    if args.status:
        print(len(list((run/"batches").glob("*.json"))),"/160", (run/"complete.json").exists())
        return
    run.mkdir(parents=True,exist_ok=True)
    with (run/"lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        execute(run,args.check)


if __name__=="__main__":
    main()
