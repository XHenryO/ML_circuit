"""Freeze evidence. Read-only on the queue, source data and previous experiments."""
from core02 import *
from preflight import verify,vm
import shutil

def copy(src,dest):
    dest.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(src,dest)
    need(sha(src)==sha(dest),src)

def main():
    plan,after=verify()
    before=load(RUN/"before.json")
    need(after==before and plan==load(EXP/"configs/frozen.json"),"historical files changed")
    table(REVIEW/"input_inventory.csv",[dict(a,post_sha256=b["sha256"],post_mtime_ns=b["mtime_ns"],unchanged=a==b)
                                         for a,b in zip(before,after)])
    meta=load(RUN/"session.json")
    session=vm.QUEUE/meta["session"]
    ev=REVIEW/"evidence"
    ref=ev/"reference"
    for p in [ROOT/"ctle_vm.py",ROOT/"start_ctle_vm.sh",*sorted(HERE.glob("*.py"))]:
        copy(p,REVIEW/"code"/p.name)
    for p in [RUN/n for n in ("session.json","pilot.json","closed.json","finish.json","starter_test.json","offline_recovery.json")]+[EXP/"configs/frozen.json"]:
        copy(p,ev/p.name)
    for n in ["request.json","result.json"]:
        need(sha(RUN/"probe"/n)==sha(session/meta["probe_job"]/n),n)
        copy(RUN/"probe"/n,ev/"probe"/n)
    for n in ("ac_response.npz","frequency.npy","circuit_op.csv","mos_op.csv","sampling_manifest.csv","validation.csv"):
        copy(DATA/n,ref/n)
    for p in [E2/"candidate_parameters.csv",E2/"deck_audit.csv",A3/"spectre_status.csv",A3/"return_signatures.json"]:
        copy(p,ref/p.name)
    copy(EXP.parent/"E1-INFRA-01/review/timing_summary.csv",ref/"previous_timing.csv")
    jobset={meta["probe_job"]}
    for e in plan["entries"]:
        cid=e["candidate_uid"]
        task=RUN/"tasks"/cid
        state=load(task/"state.json")
        jid=state["job_id"]
        need(jid not in jobset and state["status"]=="COMPLETED","job state")
        jobset.add(jid)
        copy(task/"state.json",ev/cid/"state.json")
        for n in FILES:
            need(sha(session/jid/n)==sha(task/n)==state["files"][n],cid+n)
            copy(task/n,ev/cid/n)
        old=ROOT/e["reference_dir"]
        copy(old/"dc.tsv",ref/"dc"/(cid+".tsv"))
    need({d.name for d in session.iterdir()}==jobset|{"closed.json"} and len(jobset)==25,"unexpected tasks")
    np.save(ref/"frequency_raw.npy",np.loadtxt(ROOT/plan["entries"][0]["reference_dir"]/"ac.tsv",usecols=0),allow_pickle=False)
    print("Inputs unchanged",len(after),"jobs incl. probe",len(jobset))
if __name__=="__main__":
    main()

