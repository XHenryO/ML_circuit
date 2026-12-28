from core02 import *
from preflight import vm,verify
import subprocess,time,shutil

def main():
    need(Path.cwd()==ROOT and sys.platform=="win32","Windows project root")
    plan,inventory=verify()
    need(plan==load(EXP/"configs/frozen.json") and inventory==load(RUN/"before.json"),"freeze")
    active=vm.QUEUE/"active.json"
    sid=load(active)["session"]
    session=vm.QUEUE/sid
    need(vm.valid_id(sid) and not list(session.iterdir()) and not (RUN/"session.json").exists(),"session not fresh")
    dest=RUN/"probe"
    dest.mkdir()
    start=now()
    t=time.perf_counter()
    proc=subprocess.run([sys.executable,"ctle_vm.py","probe"],cwd=ROOT,capture_output=True)
    wall=time.perf_counter()-t
    (dest/"stdout.txt").write_bytes(proc.stdout)
    (dest/"stderr.txt").write_bytes(proc.stderr)
    print(proc.stdout.decode(),proc.stderr.decode())
    job,=session.iterdir()
    for n in ["request.json","result.json"]:
        if (job/n).is_file():
            shutil.copyfile(job/n,dest/n)
    p=load(dest/"result.json")
    out=json.loads(proc.stdout)
    need(proc.returncode==0 and out.pop("result_dir")==str(job) and out==p,"probe client")
    need(load(dest/"request.json")==dict(session=sid,job=job.name,mode="probe",params=None)
         and p["mode"]=="probe" and p["session"]==sid and p["job"]==job.name and p["ok"] is True
         and p["ready_for_trial"] is True and p["issues"]==[] and p["candidates_allowed"] is True
         and p["remaining_runs"]==len(plan["entries"])==24 and not (job/"running.json").exists()
         and p["tools"]==load(EXP.parent/"E1-INFRA-01/review/experiment_summary.json")["tools"],p)
    state=dict(run_id="E1-INFRA-02-"+sid[:12],session=sid,probe_job=job.name,probe=p,probe_start=start,probe_s=wall,
               freeze_hash=sha(EXP/"configs/frozen.json"),pdk_readable_via_inspect_vm=True,queue_empty_before=True)
    save(RUN/"session.json",state)
    save(REVIEW/"communication_check.json",state)
    print("READY",sid,wall)
if __name__=="__main__":
    main()
