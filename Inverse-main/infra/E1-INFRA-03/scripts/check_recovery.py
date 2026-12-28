"""Post-run observation only. No create/submit/cancel or service-control operation."""
import argparse,sys,time,json,datetime
from pathlib import Path
EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
REAL=EXP/"runs/real"
sys.path.insert(0,str(EXP/"client"))
from spectre_client import SpectreClient,parse_result
from ctle_protocol import sha,load,require,FILES

def snapshot(label):
    target=REAL/("check_"+label+".json")
    require(not target.exists(),"keep earlier checkpoint")
    previous=load(REAL/"after_B.json")
    start=time.perf_counter()
    client=SpectreClient(ROOT)
    h=client.health()
    require(h["online"] and h["state"]=="IDLE" and h["started"]==h["allocated"]==3 and
            h["experiments"]==2 and h["queue_length"]==h["unresolved"]==0 and
            h["service_id"]==previous["service_id"] and h["code_sha256"]==sha(EXP/"configs/release.json") and
            h["environment"]["backend"]=="spectre" and h["current_job"] is None,"check service identity or activity")
    changed=previous["worker_instance_id"]!=h["worker_instance_id"]
    if label=="terminal": require(not changed and h["sequence"]>previous["sequence"],"not same worker")
    if label in ("restart","boot"):
        old=load(REAL/"check_restart.json")["health"] if label=="boot" and (REAL/"check_restart.json").exists() else previous
        require(h["worker_instance_id"]!=old["worker_instance_id"],"instance has not changed")
    result=dict(label=label,observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        health=h,instance_changed_from_jobs=changed,experiments={},jobs={},rpc_s=[],operator="Windows read only")
    def call(fn,*args):
        t=time.perf_counter()
        value=fn(*args)
        result["rpc_s"].append(dict(op=fn.__name__,seconds=time.perf_counter()-t))
        return value
    result["probe"]=call(client.probe)
    require(result["probe"]["ready"],"probe")
    for name,limit in [("A",2),("B",1)]:
        eid="E1_INFRA_03_"+name
        b=call(client.get_experiment,eid)
        require(b["status"]=="EXHAUSTED" and b["max_simulations"]==b["started_count"]==b["completed_count"]==b["submitted_count"]==limit and
                not any(b[k] for k in ("failed_count","remaining_budget","available_to_submit","unresolved_count","accepted_count","running_count","cancelled_count")),eid)
        result["experiments"][eid]=b
        jobs=call(client.list_jobs,eid)
        require(len(set(jobs))==len(jobs)==limit,eid)
        for j in jobs:
            row=call(client.get_job,j)
            cid=row["candidate_id"]
            require(cid in ("E1B04A_001_BASE","E1B04A_005_POS","E1B04A_003_NEG"),"unknown candidate")
            initial=load(REAL/(cid+".json"))
            require(row==dict(initial,acknowledged=True) and row["run_id"]==b["run_id"] and
                row["experiment_id"]==eid and row["job_id"]==j and row["status"]=="SUCCEEDED","receipt differs")
            require([v["state"] for v in row["events"]]==["PENDING","ACCEPTED","RUNNING","SUCCEEDED"],"job event anomaly")
            # Read already acknowledged results after a new Windows process starts, no new simulation.
            blobs={n:(client.queue/"results"/(j+"."+n)).read_bytes() for n in FILES}
            r=parse_result(row,blobs)
            require(all(blobs[n]==(REAL/(cid+"."+n)).read_bytes() for n in FILES),"byte mismatch")
            result["jobs"][j]=dict(candidate_id=cid,experiment_id=eid,run_id=r.run_id,original_worker=r.worker_instance_id,
                status=r.status,events=r.events,points=len(r.H_complex),acknowledged=r.acknowledged,sha256=r.sha256,original_receipt_match=True)
    result["cleanup"]=call(client.cleanup_status)
    end=client.health()
    require(end["online"] and end["sequence"]>h["sequence"] and end["state"]=="IDLE" and
            end["worker_instance_id"]==h["worker_instance_id"] and end["started"]==3 and not end["queue_length"],"after check")
    result.update(after=end,status="PASS",wall_s=time.perf_counter()-start)
    with target.open("x",encoding="utf8") as f: json.dump(result,f,indent=2,allow_nan=False)
    print(label,result["status"],h["worker_instance_id"],h["sequence"],end["sequence"],end["state"],"started:",end["started"],
        "distinct recovered jobs:",len(result["jobs"]),"remaining:",[b["remaining_budget"] for b in result["experiments"].values()])
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("label",choices=["terminal","restart","boot","share","final"])
    snapshot(parser.parse_args().label)
