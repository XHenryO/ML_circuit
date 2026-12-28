"""Serial Windows scheduler. Only 'run' can dispatch. 'inspect' and 'recover' cannot submit."""
from core02 import *
from preflight import vm,verify
from ctle_vm import submit,read_response
import argparse,time,shutil,concurrent.futures as futures

def classify(error):
    s=error.lower()
    if "ocean" in s or "extraction" in s or "missing ac" in s or "op missing" in s or "invalid ac" in s:
        return "EXTRACTION"
    if "console.log" in s or "incomplete psf" in s or "spectre" in s:
        return "SPECTRE"
    if "mismatch" in s or "identity" in s or "hash" in s:
        return "IDENTITY_OR_INTEGRITY"
    if "timed out" in s and "inspect /tmp" in s:
        return "WORKER_TIMEOUT"
    return "COMMUNICATION_OR_WORKER"

def match_job(session,entry,sid):
    expected=entry["params"]
    hits=[]
    for d in session.iterdir():
        if vm.valid_id(d.name) and (d/"request.json").is_file():
            q=load(d/"request.json")
            if q.get("params")==expected:
                need(q==dict(job=d.name,mode="simulate",session=sid,params=expected),"request identity")
                hits.append(d)
    need(len(hits)<=1,"duplicate requests")
    return hits[0] if hits else None

def transition(path,st,status,**changes):
    st.update(changes,status=status)
    st.setdefault("transitions",[]).append(dict(state=status,time=now()))
    save(path,st)

def bounds(x):
    return all(x[k]<=v for k,v in LIMITS.items())

def inspect_state(session):
    jobs=[p for p in session.iterdir() if vm.valid_id(p.name)]
    marks=[load(p/"running.json")["remaining_runs"] for p in jobs if (p/"running.json").exists()]
    pending=[p.name for p in jobs if not (p/"result.json").exists()]
    return dict(jobs=len(jobs),budget_consumed=len(marks),last_remaining=min(marks,default=24),
                closed=(session/"closed.json").exists(),pending=pending)

def run(mode,stop_at):
    meta=load(RUN/"session.json")
    sid=meta["session"]
    session=vm.QUEUE/sid
    print("SESSION",sid,inspect_state(session),flush=True)
    if mode=="inspect":
        for p in sorted((RUN/"tasks").glob("*/state.json")):
            s=load(p)
            print(s["candidate_uid"],s["status"],s.get("job_id"),s.get("failure_reason"))
        return
    plan,inventory=verify()
    need(plan==load(EXP/"configs/frozen.json") and inventory==load(RUN/"before.json") and
         sha(EXP/"configs/frozen.json")==meta["freeze_hash"],"source or configuration changed")
    indexed=index(plan["entries"],"candidate_uid")
    hist=signals(DATA/"ac_response.npz")
    grid=np.load(DATA/"frequency.npy",allow_pickle=False)
    raw_grid=np.loadtxt(ROOT/indexed[PILOT[0]]["reference_dir"]/"ac.tsv",usecols=0)
    known={meta["probe_job"]}
    work=set()
    hashes=set()
    tasks=RUN/"tasks"
    for seq,cid in enumerate(plan["order"],1):
        e=indexed[cid]
        path=tasks/cid/"state.json"
        if not path.exists() and mode=="run":
            transition(path,dict(run_id=meta["run_id"],seq=seq,session_id=sid,job_id=None,
                       failure_reason=None,**e),"PENDING")
    for seq,cid in enumerate(plan["order"],1):
        if seq>stop_at:
            break
        entry=indexed[cid]
        dest=tasks/cid
        state=dest/"state.json"
        if not state.is_file():
            break
        st=load(state)
        need(st["session_id"]==sid and st["seq"]==seq and all(st[k]==v for k,v in entry.items()),cid)
        job=match_job(session,entry,sid)
        def check(job):
            reply=verify_identity(entry,job,seq,sid,job.name)
            f,h,calc=check_csv(job,reply,grid,raw_grid,read_response)
            old=ROOT/entry["reference_dir"]
            c,mos,op,raw=dc(job/"dc.tsv")
            _,_,prior,priorraw=dc(old/"dc.tsv")
            need(raw.keys()==priorraw.keys(),"OP fields")
            checks=list(compare_op(cid,op,prior))
            ref=hist[entry["simulation_uid"]]
            nums=limits(h,ref)
            nearest=sorted((rms(h-y)/rms(y),uid) for uid,y in hist.items())
            need(nearest[0][1]==entry["simulation_uid"] and nearest[0][0]<nearest[1][0],"identity mismatch")
            need(job.name not in known and reply["linux_work_dir"] not in work and
                 reply["sha256"]["response.csv"] not in hashes,"duplicate job, work or response")
            need(bounds(nums) and all(r["passed"] for r in checks),"reproduction thresholds")
            return reply,dict(metrics=nums,op_passed=len(checks),op_exact=sum(r["exact"] for r in checks),
                              exact_points=int(np.sum(h==ref)),nearest=nearest[0][1],**calc)
        def remember(job,reply):
            known.add(job.name)
            work.add(reply["linux_work_dir"])
            hashes.add(reply["sha256"]["response.csv"])
        if st["status"]=="COMPLETED":
            need(job and st["job_id"]==job.name and all(sha(dest/n)==sha(job/n)==st["files"][n] for n in FILES),
                 "completed evidence mismatch")
            reply,_=check(job)
            remember(job,reply)
            continue
        if st["status"]=="FAILED":
            raise RuntimeError("prior failure; automatic resubmission refused "+cid)
        fresh=st["status"]=="PENDING"
        if fresh and mode=="recover":
            break
        if fresh:
            before=inspect_state(session)
            need(job is None and load(vm.QUEUE/"active.json")["session"]==sid and not before["closed"] and
                 not before["pending"] and before["last_remaining"]==25-seq and before["budget_consumed"]==seq-1
                 and {j.name for j in session.iterdir()}==known and len(known)==seq,"unexpected queue or budget")
            if seq==3:
                need(load(RUN/"pilot.json")["passed"],"pilot gate")
            # Never clear this exclusive marker, including after loss of the Windows client.
            (dest/"intent").touch(exist_ok=False)
            transition(state,st,"SUBMITTED",submit_time=now(),events={},budget_before=25-seq)
        else:
            need(job and st.get("job_id") in (None,job.name),"unresolved submission, never reissue")
        try:
            if fresh:
                def call():
                    result=submit("simulate",entry["params"])
                    return result,time.perf_counter(),now()
                with futures.ThreadPoolExecutor(max_workers=1) as pool:
                    t0=time.perf_counter()
                    fut=pool.submit(call)
                    while True:
                        done=fut.done()
                        if job is None:
                            new=[p for p in session.iterdir() if p.name not in known and vm.valid_id(p.name)]
                            need(len(new)<=1,"concurrent submission")
                            if new and (new[0]/"request.json").is_file():
                                job=new[0]
                                st["job_id"]=job.name
                        if job:
                            for n in ("request.json","running.json","response.csv","dc.tsv","result.json"):
                                if n not in st["events"] and (job/n).is_file():
                                    st["events"][n]=dict(elapsed_s=time.perf_counter()-t0,seen=now())
                                    if n=="request.json":
                                        save(state,st)
                                    if n=="running.json":
                                        transition(state,st,"RUNNING")
                        if done:
                            break
                        time.sleep(.005)
                    received,completed,st["return_time"]=fut.result()
                need(job and received["result_dir"]==job and received==dict(load(job/"result.json"),result_dir=job),"client mismatch")
                st["submit_call_s"]=completed-t0
            else:
                need((job/"result.json").is_file(),"pending original job")
                st.update(recovered_at=now(),job_id=job.name)
            tic=time.perf_counter()
            for n in FILES:
                shutil.copyfile(job/n,dest/n)
            reply,detail=check(job)
            st.update(actual_sha256=reply["deck_sha256"],returned_params=reply["parameters_si"],
                spectre_s=reply["spectre_s"],ocean_s=reply["ocean_s"],linux_work_dir=reply["linux_work_dir"],
                remaining_runs=load(job/"running.json")["remaining_runs"],files={n:sha(dest/n) for n in FILES},
                file_mtime_ns={n:(job/n).stat().st_mtime_ns for n in FILES},checks=detail,
                electrical_acceptance="NOT_ASSESSED",validation_s=time.perf_counter()-tic)
            if fresh:
                st.update(end_to_end_s=time.perf_counter()-t0,finish_time=now())
            transition(state,st,"COMPLETED",failure_reason=None)
            remember(job,reply)
            print(seq,cid,"OK",job.name,reply["linux_work_dir"],"exact",detail["exact_points"],
                  "OP",detail["op_exact"],"remaining",24-seq,"seconds",st.get("end_to_end_s"),flush=True)
        except BaseException as ex:
            msg=str(ex) or type(ex).__name__
            ended=job and (job/"result.json").exists()
            if job:
                for n in FILES:
                    if (job/n).is_file():
                        shutil.copyfile(job/n,dest/n)
                if ended:
                    msg=load(job/"result.json").get("error",msg)
            transition(state,st,"FAILED" if ended and not load(job/"result.json").get("ok") else "UNRESOLVED",
                 failure_reason=msg,failure_type="NUMERICAL" if "threshold" in msg else classify(msg),
                 queue_at_failure=inspect_state(session))
            raise
        if seq==2:
            pilot=[load(tasks/c/"state.json") for c in PILOT]
            need(all(x["status"]=="COMPLETED" and x["checks"]["nearest"]==x["simulation_uid"] for x in pilot)
                 and [x["remaining_runs"] for x in pilot]==[23,22] and len(hashes)==len(work)==2,"pilot")
            save(RUN/"pilot.json",dict(passed=True,completed=now(),jobs=[x["job_id"] for x in pilot],
                 distinct_decks=True,distinct_responses=True,distinct_work=True,budget_after=22))
    print("FINISH",inspect_state(session),flush=True)
    if len(work)==24:
        need(len(known)==25 and len(hashes)==24,"batch identities")
        for _ in range(50):
            if (session/"closed.json").is_file():
                break
            time.sleep(.1)
        need(load(session/"closed.json")=={"closed":True},"not closed")
        shutil.copyfile(session/"closed.json",RUN/"closed.json")
        save(RUN/"finish.json",dict(finished=now(),session_id=sid,queue=inspect_state(session),
             job_ids=sorted(known),work_dirs=sorted(work)))

if __name__=="__main__":
    import msvcrt
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["run","inspect","recover"])
    ap.add_argument("--pilot-only",action="store_true")
    args=ap.parse_args()
    with (RUN/"scheduler.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run(args.mode,2 if args.pilot_only else 24)
