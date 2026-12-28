"""Phase 3 entry. No work on import. Requires explicit installation confirmation.
Any failure stops without a retry. No simulator calls from audits or status checks.
"""
from pathlib import Path
import argparse,sys,time,shutil
import numpy as np
EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
PREV=EXP.parent/"E1-INFRA-02"
sys.path[:0]=[str(EXP/"client"),str(PREV/"scripts")]
import core02 as c
from stats02 import anomalies,describe
from spectre_client import SpectreClient,export_results
from ctle_protocol import uid,sha,load,write,param_hash,FILES

OUT=EXP/"runs/real"
SCHEDULE=[("A",2,["E1B04A_001_BASE","E1B04A_005_POS"]),("B",1,["E1B04A_003_NEG"])]
def references():
    pre=c.load(PREV/"configs/frozen.json")
    selected=c.index(pre["entries"],"candidate_uid")
    for name,expected in c.load(c.A3/"return_signatures.json").items():
        c.need(sha(c.DATA/name)==expected,name)
    hist=c.signals(c.DATA/"ac_response.npz")
    for k,n,cids in SCHEDULE:
        for cid in cids:
            e=selected[cid]
            p=ROOT/e["reference_dir"]
            c.need(e["sample_id"] in hist and e["historical_sha256"]==sha(p/"input.scs"),cid)
            c.need(c.load(p/"parameters.json")==dict(e["params"],sample_id=e["sample_id"]),cid)
    return selected,hist

def audit():
    selected,hist=references()
    ids=[x for k,n,values in SCHEDULE for x in values]
    records=[load(OUT/(i+".json")) for i in ids]
    with np.load(OUT/"dataset/ac_response.npz",allow_pickle=False) as z:
        new=np.array([(z["H_real"]+1j*z["H_imag"])[z["sample_ids"].tolist().index(r["job_id"])] for r in records])
    old=np.asarray([hist[selected[i]["sample_id"]] for i in ids])
    f=np.load(OUT/"dataset/frequency_raw.npy",allow_pickle=False)
    g,p,d=c.errors(new,old)
    anomalies(OUT,ids,f,(g,p,d),old)
    result=[]
    for label,ix in [(i,[j]) for j,i in enumerate(ids)]+[(k,[j for j,i in enumerate(ids)
                        if k=="Full" or selected[i]["difficulty"]==k]) for k in ["Regular","Difficult","Full"]]:
        result.append(dict(group=label,**describe(g[ix],p[ix],d[ix],old[ix])))
    c.table(OUT/"frequency_error_summary.csv",result)
    c.need(all(all(x[k]<=v for k,v in c.LIMITS.items()) for x in result[:3]),"frequency thresholds")
    c.need(len(set(r["job_id"] for r in records))==len(set(r["work_id"] for r in records))==3,"identity")

def run():
    selected,hist=references()
    api=SpectreClient(ROOT)
    h=api.health()
    c.need(h.get("online") and h["state"]=="IDLE" and h["environment"]["backend"]=="spectre"
           and h["code_sha256"]==sha(EXP/"configs/release.json") and h["started"]==h["allocated"]==0
           and h["limits"]==dict(max_per_experiment=2,lifetime_simulations=3,lifetime_experiments=2),"stop and inspect")
    c.need(api.probe()["ready"],"not ready")
    OUT.mkdir(exist_ok=False)
    write(OUT/"before.json",h)
    jobs=[];ops=[];budgets=[];times=[];params=[];decks=[]
    boot=h["worker_instance_id"]
    for label,n,cids in SCHEDULE:
        eid="E1_INFRA_03_"+label
        exp=api.create_experiment(eid,n)
        c.need(exp["started_count"]==0 and exp["remaining_budget"]==n and not api.list_jobs(eid),"existing experiment")
        for i,cid in enumerate(cids):
            entry=selected[cid]
            j=uid()
            write(OUT/(cid+".intent.json"),dict(experiment_id=eid,candidate_id=cid,job_id=j,params=entry["params"]),True)
            t=time.perf_counter()
            api.submit(eid,entry["params"],cid,j,audit=True)
            submit=time.perf_counter()-t
            receipt=api.wait(j)
            write(OUT/(cid+".json"),receipt,True)
            rx=time.perf_counter()
            r=api.get_result(j)
            end=time.perf_counter()
            c.need(r.worker_instance_id==boot and r.job_id==j and r.experiment_id==eid and r.run_id==exp["run_id"]
                    and r.parameter_hash==param_hash(entry["params"]) and r.deck_sha256==entry["historical_sha256"]
                    and r.parameters==entry["params"] and r.backend=="spectre" and r.candidate_id==cid,"identity")
            for name in FILES:
                dst=OUT/(cid+"."+name)
                shutil.copyfile(api.queue/"results"/(j+"."+name),dst)
                c.need(sha(dst)==r.sha256[name],name)
            old=ROOT/entry["reference_dir"]
            c.need(np.array_equal(np.loadtxt(old/"ac.tsv",usecols=0),r.frequency_hz),"grid")
            ref=hist[entry["sample_id"]]
            scores=c.limits(r.H_complex,ref)
            c.need(all(scores[k]<=v for k,v in c.LIMITS.items()),"spectral deviations")
            c.need(min(hist,key=lambda s:c.rms(r.H_complex-hist[s])/c.rms(hist[s]))==entry["sample_id"],"foreign result")
            op=list(c.compare_op(cid,c.dc(OUT/(cid+".dc.tsv"))[2],c.dc(old/"dc.tsv")[2]))
            c.need(all(x["passed"] for x in op),"OP deviations")
            ops.extend(op); jobs.append(r)
            params.extend(dict(candidate_id=cid,field=k,requested=v,actual=r.parameters[k]) for k,v in entry["params"].items())
            decks.append(dict(candidate_id=cid,history=entry["historical_sha256"],actual=r.deck_sha256))
            times.append(dict(candidate_id=cid,submit_s=submit,spectre_s=r.spectre_time,ocean_s=r.ocean_time,
                         get_result_s=end-rx,wall_s=end-t,worker_time_s=r.total_time,work_bytes=r.work_bytes))
            b=api.get_experiment(eid)
            c.need(b["started_count"]==b["completed_count"]==i+1 and b["remaining_budget"]==n-i-1,"budget")
            budgets.append(b)
            for key,rows in [("timing_summary",times),("parameter_comparison",params),("deck_hash_comparison",decks),
                             ("experiment_budget",budgets),("op_comparison",ops)]:
                c.table(OUT/(key+".csv"),rows)
        # Non-executing exhaustion check. Never create a fourth submit intent.
        c.need(api.get_experiment(eid)["available_to_submit"]==0,"exhaustion")
        after=api.health()
        write(OUT/("after_"+label+".json"),after)
        c.need(after["online"] and after["state"]=="IDLE" and after["worker_instance_id"]==boot,"worker restart")
    export_results(jobs,OUT/"dataset")
    audit()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["check-inputs","run-after-user-confirmation","audit-only"])
    mode=p.parse_args().mode
    if mode=="check-inputs":
        refs,_=references()
        print("read-only preflight",[(cid,refs[cid]["difficulty"]) for k,n,group in SCHEDULE for cid in group])
    elif mode=="audit-only": audit()
    else: run()
