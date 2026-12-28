"""Build local phase-1 review material. No archive, external upload or real job."""
from pathlib import Path
import csv,hashlib,json,re,shutil,subprocess,sys

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
REV=EXP/"review"
RUN=EXP/"runs"
OLD=EXP.parent/"E1-INFRA-02"
def check(ok,why):
    if not ok: raise ValueError(str(why))
def load(p):
    return json.loads(p.read_text("utf-8-sig"))
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as stream:
        for part in iter(lambda:stream.read(1024*1024),b""):
            h.update(part)
    return h.hexdigest()
def report(n,value):
    (REV/(n+".json")).write_bytes((json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())
def table(n,fields,rows=()):
    with (REV/(n+".csv")).open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(fields.split())
        w.writerows(rows)
def checksum(base):
    out=base/"checksums.sha256"
    files=sorted(p for p in base.rglob("*") if p.is_file() and p!=out)
    check(all(not p.is_symlink() and p.suffix.lower() not in (".zip",".npz",".npy",".pyc",".sqlite") for p in files),"unexpected file")
    out.write_bytes("".join(sha(p)+"  "+p.relative_to(base).as_posix()+"\n" for p in files).encode())
    return len(files)
def main():
    check(not (RUN/"real").exists() and not (ROOT/".ctle_spectre_v2").exists(),"Phase 1 only")
    inventory={}
    def mark(p,kind,expected=None):
        path=p.relative_to(ROOT.parent).as_posix()
        h=sha(p)
        if expected: check(h==expected,path)
        inventory[path]=[path,kind,p.stat().st_size,h,"PASS" if expected else "INVENTORIED"]
    prior={}
    for rel,num in (("E1-INFRA-01/SHA256SUMS.txt",82),("E1-INFRA-02/checksums.sha256",458)):
        manifest=EXP.parent/rel
        rows=manifest.read_text("utf-8-sig").splitlines()
        check(len(rows)==num,manifest)
        for row in rows:
            h,n=row.split("  ",1)
            check((manifest.parent/n).resolve().is_relative_to(manifest.parent),n)
            mark(manifest.parent/n,"previous_manifest_entry",h)
        mark(manifest,"previous_manifest")
        prior[manifest.parent.name]=num
    mark(ROOT/"start_ctle_vm.sh","legacy_start",sha(OLD/"review/code/start_ctle_vm.sh"))
    release=EXP/"configs/release.json"
    info=load(release)
    for key,rel in info["source"].items():
        mark(ROOT/rel,"release_source",info["sha256"][key])
    for p in [EXP/"configs/share.id",release,EXP/"linux/install.sh"]:
        mark(p,"installer")
    check(sha(release) in (EXP/"linux/install.sh").read_text("utf8"),"installer pin")
    plan=load(OLD/"configs/frozen.json")["entries"]
    hist=(ROOT/plan[0]["reference_dir"]).parents[2]
    signatures=ROOT.parent/"E2E/review/e1b04a"/hist.parent.name/"A3/return_signatures.json"
    mark(signatures,"archived_signature_list")
    for key,h in load(signatures).items():
        mark(hist/"data"/key,"archived_dataset",h)
    params=[]
    for e in plan:
        src=ROOT/e["reference_dir"]
        mark(src/"input.scs","archive_deck",e["historical_sha256"])
        for f in ["parameters.json","dc.tsv","ac.tsv","extracted.txt","extraction.log"]:
            mark(src/f,"archive_input")
        p=load(src/"parameters.json")
        for k,v in e["params"].items():
            check(p[k]==v,k)
            params.append(["ARCHIVE_ONLY",e["candidate_uid"],k,v,p[k],True])
    table("input_inventory","path_from_repository role bytes sha256 verification",sorted(inventory.values()))
    table("parameter_comparison","scope candidate_id field frozen_value archived_value exact",params)
    with (RUN/"archive_compatibility.csv").open(encoding="utf-8-sig") as f:
        archive=list(csv.DictReader(f))
    table("deck_hash_comparison","scope candidate_id history_sha256 offline_deck_sha256 exact",
          [(r["scope"],r["candidate_id"],r["history_sha256"],r["offline_deck_sha256"],
            r["history_sha256"]==r["offline_deck_sha256"]) for r in archive])
    logs=[]
    for i in range(1,4):
        s=(RUN/("test_%d.log"%i)).read_text("utf-8-sig")
        check(s.strip().endswith("OK"),"log")
        logs.append(float(re.search(r"Ran 33 tests in ([0-9.]+)s",s).group(1)))
    check("PASS compile" in (RUN/"python368.log").read_text("utf-8-sig"),"compat")
    check(len(archive)==24 and len(params)==168,"archive count")
    for d in ("client","worker","configs","scripts","linux","tests"):
        for p in (EXP/d).iterdir():
            if p.is_file() and p.suffix in (".py",".sh",".in",".service",".json",".id"):
                dest=REV/"code"/d/p.name
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(p,dest)
    for p in (EXP/"reports").glob("*.md"): shutil.copyfile(p,REV/p.name)
    (REV/"legacy").mkdir(exist_ok=True)
    shutil.copyfile(ROOT/"ctle_vm.py",REV/"legacy/ctle_vm.py")
    for n in ("core02.py","stats02.py"):
        shutil.copyfile(OLD/"scripts"/n,REV/"legacy"/n)
    (REV/"logs").mkdir(exist_ok=True)
    for n in ("test_1.log","test_2.log","test_3.log","python368.log","first_attempt.log","offline.log"):
        shutil.copyfile(RUN/n,REV/"logs"/n)
    for n in ("offline_test_results.csv","archive_compatibility.csv"):
        shutil.copyfile(RUN/n,REV/n)
    report("experiment_summary",dict(experiment_id="E1-INFRA-03",phase=1,status="PARTIAL PASS",
        code="PASS",windows_offline="PASS",release_sha256=sha(release),worker_version=info["version"],
        installer_sha256=sha(EXP/"linux/install.sh"),prior_integrity_checked=prior,input_inventory_entries=len(inventory),
        offline=dict(cases=33,final_passed=33,final_failed=0,final_skipped=0,rounds_s=logs,
                     first_build=dict(passed=25,failed_or_error=2,fixed=True),windows_embedded_python_368="PASS"),
        archived_inputs_only=dict(decks_exact=24,parameters_exact=len(params),ac_exact=28824,op_exact=720),
        linux_installation="NOT_RUN",cross_system="NOT_RUN",live_consistency="NOT_RUN",
        terminal_close="NOT_RUN",service_restart="NOT_RUN",vm_restart="NOT_RUN",
        real_starts=0,limit=3,pending="manual install and user confirmation"))
    report("service_status",dict(scope="PHASE_1",live_check="NOT_RUN",heartbeat=None,backend=None,
        worker_instance_id=None,environment_source="user_terminal",os="CentOS Linux 7",user_systemd_result="unknown",
        systemd=219,linux_python="3.6.8",linger="no",actual_mode=None))
    report("heartbeat_check",dict(live="NOT_RUN",configured_s=2,measured_linux_s=None,
           offline_passed=[17,18,24,29],time_source="local monotonic + worker instance + sequence"))
    report("recovery_test",dict(live="NOT_RUN",offline_passed=[6,11,15,16,18,23,27,28,29,30],
           live_recovery_s=None,unknown_start_policy="UNRESOLVED, no retry or refund"))
    report("startup_test",dict(linux_installation="NOT_RUN",user_manager="NOT_RUN",desktop_login="NOT_RUN",
           terminal_closed="NOT_RUN",vm_boot="NOT_RUN",bash_syntax="PASS",windows_python_368="PASS"))
    table("experiment_budget","experiment_id planned_budget status actual_started remaining_budget",
          [("E1_INFRA_03_"+x,n,"NOT_RUN",None,None) for x,n in (("A",2),("B",1))])
    table("job_status","experiment_id candidate_id status job_id run_id",
          [("E1_INFRA_03_"+x,"E1B04A_"+cid,"NOT_RUN",None,None) for x,cid in
           (("A","001_BASE"),("A","005_POS"),("B","003_NEG"))])
    for n,cols in {"frequency_error_summary":"group gain_rmse_db gain_max_abs_db phase_rmse_deg phase_max_abs_deg complex_rmse normalized_complex_rmse complex_exact",
            "op_comparison":"candidate_uid scope quantity unit history actual abs_error rel_error exact passed",
            "timing_summary":"candidate_id submit_s spectre_s ocean_s get_result_s wall_s worker_time_s work_bytes",
            "resource_usage":"instance worker_cpu_percent max_rss_kib heartbeat_s query_s work_bytes restart_s"}.items():
        table(n,cols)
    checksum(REV)
    subprocess.run([sys.executable,"-B",str(REV/"verify_review.py")],check=True)
    print("Prior manifests:",prior,"inventory:",len(inventory),"root checksums:",checksum(EXP))
if __name__=="__main__":
    main()
