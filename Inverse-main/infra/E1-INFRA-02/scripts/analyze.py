"""Independent offline audit using only the review tree. No worker or queue access."""
from core02 import *
from stats02 import frequency,cross,timings
import argparse

E=REVIEW/"evidence"
REF=E/"reference"
need(sha(REVIEW/"code/ctle_vm.py")==IFACE,"client")
sys.path.insert(0,str(REVIEW/"code"))
from ctle_vm import read_response

def main(out,plots=False):
    out.mkdir(exist_ok=True,parents=True)
    meta=load(E/"session.json")
    sid=meta["session"]
    pre=load(E/"frozen.json")
    need(sha(E/"frozen.json")==meta["freeze_hash"] and pre["limits"]==LIMITS and pre["atol"]==ATOL
         and pre["rtol"]==RTOL and pre["interface_sha256"]==IFACE,"frozen protocol")
    probe=load(E/"probe/result.json")
    need(probe==meta["probe"] and probe["remaining_runs"]==24 and probe["candidates_allowed"] and
         probe["ok"] and probe["ready_for_trial"] and not probe["issues"] and probe["session"]==sid and
         load(E/"probe/request.json")==dict(job=meta["probe_job"],session=sid,mode="probe",params=None),"probe")
    finish=load(E/"finish.json")
    need(finish["queue"]==dict(jobs=25,budget_consumed=24,last_remaining=0,closed=True,pending=[])
         and load(E/"closed.json")==dict(closed=True) and load(E/"pilot.json")["passed"],"session")
    inv=rows(REVIEW/"input_inventory.csv")
    need(len(inv)==280 and all(r["post_sha256"]==r["sha256"] and r["mtime_ns"]==r["post_mtime_ns"] for r in inv),"inputs")
    for n,digest in load(REF/"return_signatures.json").items():
        if (REF/n).exists():
            need(sha(REF/n)==digest,n)
    source=index(rows(REF/"candidate_parameters.csv"),"candidate_uid")
    audit=index(rows(REF/"deck_audit.csv"),"simulation_uid")
    status=index(rows(REF/"spectre_status.csv"))
    sm=index(rows(REF/"sampling_manifest.csv"))
    original=signals(REF/"ac_response.npz")
    grid=np.load(REF/"frequency.npy",allow_pickle=False)
    fraw=np.load(REF/"frequency_raw.npy",allow_pickle=False)
    entries=pre["entries"]
    ids=[x["candidate_uid"] for x in entries]
    sims=[x["sample_id"] for x in entries]
    need(len(set(ids))==len(set(sims))==len(entries)==24 and set(sims)==set(original),"UID set")
    data=[];states=[];op=[];parameters=[];circuits=[];devices=[];validation=[];decks=[];checks=[];manifest=[];mapping=[];records=[]
    for c in entries:
        uid=c["candidate_uid"]; s=c["sample_id"]; seq=pre["order"].index(uid)+1
        folder=E/uid
        st=load(folder/"state.json")
        job=st["job_id"]
        need(st["seq"]==seq and st["status"]=="COMPLETED" and st["session_id"]==sid and
             all(st[k]==v for k,v in c.items()) and all(st["files"][n]==sha(folder/n) for n in FILES),"state "+uid)
        need([x["state"] for x in st["transitions"]]==["PENDING","SUBMITTED","RUNNING","COMPLETED"],"events")
        need(all(source[uid][k]==c[k] for k in LABELS) and status[s]["candidate_uid"]==sm[s]["candidate_ids"]==uid
             and s==c["simulation_uid"]==sm[s]["simulation_uid"]==status[s]["simulation_uid"],"mapping")
        reply=verify_identity(c,folder,seq,sid,job)
        need(st["linux_work_dir"]==reply["linux_work_dir"] and st["spectre_s"]==reply["spectre_s"]
             and st["ocean_s"]==reply["ocean_s"] and st["files"]["response.csv"]==reply["sha256"]["response.csv"],"reply")
        f,h,derived=check_csv(folder,reply,grid,fraw,read_response)
        data.append(h)
        states.append(st)
        req=load(folder/"request.json")
        key=dict(sample_id=s,candidate_uid=uid)
        idrow=dict(**key,seq=seq,run_id=meta["run_id"],source_run=HID,session_id=sid,job_id=job)
        mapping.append(dict(idrow,**{k:c[k] for k in LABELS if k!="candidate_uid"}))
        deck=dict(**key,historical=c["historical_sha256"],audit=audit[s]["deck_sha256"],
                  historical_status=status[s]["deck_sha256"],sampling=sm[s]["deck_sha256"],
                  offline=c["offline_sha256"],actual=reply["deck_sha256"])
        need(len(set(list(deck.values())[2:]))==1,"deck")
        decks.append(dict(deck,exact=True))
        parameters.append(dict(sample_id=s,**reply["parameters_si"]))
        for k in FIELDS:
            v=float(source[uid][k])
            need(v==float(sm[s][k])==c["params"][k]==req["params"][k]==reply["parameters_si"][k],"parameter "+k)
            checks.append(dict(**key,parameter=k,reference_token=source[uid][k],historical=v,request=req["params"][k],
                               returned=reply["parameters_si"][k],binary64=v.hex(),abs_delta=abs(reply["parameters_si"][k]-v),exact=True))
        cc,mm,values,raw=dc(folder/"dc.tsv")
        oldfile=REF/"dc"/(uid+".tsv")
        _,_,prior,oldraw=dc(oldfile)
        need(set(oldraw)==set(raw),"dc keys")
        circuits.append(dict(sample_id=s,**cc))
        devices.extend([dict(sample_id=s,**r) for r in mm])
        op_rows=list(compare_op(uid,values,prior))
        op.extend(op_rows)
        validation.append(dict(**key,ac_points=len(f),finite=True,increasing=True,raw_grid_exact=True,
              sha256_pass=True,read_response_pass=True,dc_fields=len(raw),op_passed=sum(x["passed"] for x in op_rows),
              dc_bytes_exact=sha(folder/"dc.tsv")==sha(oldfile),electrical_qualification="NOT_ASSESSED",**derived))
        manifest.append(dict(mapping[-1],deck_sha256=reply["deck_sha256"],mode="simulate",status=st["status"],
                             linux_work_dir=reply["linux_work_dir"],**reply["parameters_si"]))
        records.append(dict(idrow,status=st["status"],mode="simulate",historical_sha256=c["historical_sha256"],
              actual_sha256=reply["deck_sha256"],linux_work_dir=reply["linux_work_dir"],budget_after=24-seq,
              submitted=st["submit_time"],returned=st["return_time"],spectre_s=st["spectre_s"],ocean_s=st["ocean_s"],
              end_to_end_s=st["end_to_end_s"],failure_reason=st["failure_reason"],**reply["parameters_si"],
              **{n+"_sha256":v for n,v in st["files"].items()}))
    need(len({s["job_id"] for s in states})==len({s["linux_work_dir"] for s in states})==
         len({s["files"]["response.csv"] for s in states})==len({s["actual_sha256"] for s in states})==24,"reused jobs")
    need(set(finish["job_ids"])=={s["job_id"] for s in states}|{meta["probe_job"]},"jobs")
    new=np.asarray(data)
    old=np.asarray([original[s] for s in sims])
    need(new.shape==old.shape==(24,1201),"dimension")
    per,groups,diagnostics=frequency(out,entries,f,old,new)
    mag,cx,matches=cross(out,ids,old,new)
    T,timing=timings(out,states,REF/"previous_timing.csv")
    normal=np.asarray([x["end_to_end_s"] for x in T if not x["long_duration_flag"]])
    timing["duration_excluding_flagged"]=dict(n=len(normal),mean=normal.mean(),p95=np.percentile(normal,95),
                                              sum_s=normal.sum(),max_s=normal.max())
    for v,m in zip(validation,per):
        v["ac_reproduction_pass"]=bool(m["pass_all"])
    for name,items in [("candidate_mapping",mapping),("parameter_comparison",checks),("deck_hash_comparison",decks),
                       ("parameters",parameters),("circuit_op",circuits),("mos_op",devices),("validation",validation),
                       ("sampling_manifest",manifest),("simulation_status",sorted(records,key=lambda r:r["seq"])),
                       ("op_comparison",op)]:
        table(out/(name+".csv"),items)
    np.save(out/"frequency.npy",grid,allow_pickle=False)
    np.save(out/"frequency_raw.npy",f,allow_pickle=False)
    np.savez(out/"ac_response.npz",sample_ids=np.array(sims),H_real=new.real,H_imag=new.imag)
    need(all(np.array_equal(a,b) for a,b in zip(signals(out/"ac_response.npz").values(),new)),"export")
    all_identity=all(x["unique"]==24 for x in matches.values())
    all_numeric=all(v["pass_all"] for v in per) and all(v["passed"] for v in op)
    acceptance=dict(A_communication="PASS",B_execution="PASS",C_data="PASS",D_identity="PASS" if all_identity else "FAIL",
                    E_numerical="PASS" if all_numeric else "FAIL",F_stability="PASS")
    summary=dict(experiment="E1-INFRA-02",source=HID,run_id=meta["run_id"],session=sid,probe_job=probe["job"],
        tools=probe["tools"],acceptance=acceptance,complete=24,failed=0,pending=0,remaining=0,mode="simulate",
        historical_files_unchanged=len(inv),exact_parameters=len(checks),decks_exact=len(decks),unique_jobs=24,distinct_work_dirs=24,
        distinct_response_hashes=24,grid_max_abs_hz=np.max(abs(f-grid)),grid_max_relative=np.max(abs((f-grid)/grid)),
        gain_recalc_max_db=max(r["gain_recalculation_max_db"] for r in validation),
        phase_recalc_max_deg=max(r["phase_recalculation_max_deg"] for r in validation),
        op=dict(total=len(op),passed=sum(r["passed"] for r in op),exact=sum(r["exact"] for r in op),
                identical_dc_files=sum(r["dc_bytes_exact"] for r in validation),atol=ATOL,rtol=RTOL),
        limits=LIMITS,group_results=groups,anomaly=diagnostics,cross=matches,timing=timing,
        interface_sha256=IFACE,starter=load(E/"starter_test.json"),electrical_qualification="NOT_ASSESSED",
        evidence_limits="No running-worker self-hash, raw four-node AC, process logs or PSF exported by the current interface.",
        python=sys.version,numpy=np.__version__)
    save(out/"experiment_summary.json",summary)
    print(acceptance,groups[0],matches,summary["op"],timing["duration_excluding_flagged"])
    if plots:
        from charts02 import draw
        draw(out/"figures",ids,f,old,new,per,mag,cx,T,op)
    need(all_identity and all_numeric,"review failures")
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=HERE.name=="code",default=REVIEW)
    parser.add_argument("--plots",action="store_true")
    a=parser.parse_args()
    if HERE.name=="code":
        need(not a.out.exists(),"use a fresh output path")
    main(a.out,a.plots)
