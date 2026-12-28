"""Standalone, offline, read-only audit. Python 3 + NumPy, no service or Cadence needed."""
import csv, hashlib, json, re
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
def check(ok,msg):
    if not ok: raise ValueError(msg)
def data(n):return (ROOT/n).read_bytes()
def read(n):return json.loads(data(n))
def rows(n):return list(csv.DictReader(data(n).decode("utf-8-sig").splitlines()))
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    expected={}
    for line in data("checksums.sha256").decode().splitlines():
        h,n=line.split("  ",1)
        check(n not in expected and re.fullmatch("[0-9a-f]{64}",h),n)
        expected[n]=h
    files={p.relative_to(ROOT).as_posix():p for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    del files["checksums.sha256"]
    check(set(files)==set(expected),"missing or unexpected files")
    for n,p in files.items():
        check(not p.is_symlink() and sha(p.read_bytes())==expected[n],n)
    info=read("experiment_summary.json")
    rel=read("code/configs/release.json")
    check(expected["code/configs/release.json"]==info["release_sha256"] and info["release_sha256"] in
          data("code/linux/install.sh").decode() and expected["code/linux/install.sh"]==info["installer_sha256"],"release")
    for name,src in rel["source"].items():
        if not name.startswith("templates/"):
            copy="code/"+src.split("E1-INFRA-03/")[-1] if src.startswith("infra/") else "legacy/"+src
            check(expected[copy]==rel["sha256"][name],name)
    tests=rows("offline_test_results.csv")
    check(len(tests)==len(set(r["case"] for r in tests))==33 and all(t["result"]=="PASS" for t in tests),"offline")
    for i in range(1,4):
        log=data("logs/test_%d.log"%i).decode("utf-8-sig")
        check("Ran 33 tests" in log and log.strip().endswith("OK") and all(t["case"]+" (" in log for t in tests),"logs")
    check(info["real_starts"]==info["real_succeeded"]==info["limit"]==3,"quota")
    snapshots=[read("evidence/"+x+".json") for x in ("before","after_A","after_B")]
    for h,n in zip(snapshots,[0,2,3]):
        check(h["started"]==h["allocated"]==n and h["state"]=="IDLE" and h["online"] and
              h["worker_instance_id"]==snapshots[0]["worker_instance_id"] and h["code_sha256"]==info["release_sha256"],"identity")
    targets=["E1B04A_001_BASE","E1B04A_005_POS","E1B04A_003_NEG"]
    signatures={r["candidate_id"]:r for r in read("historical_signatures.json")}
    check(set(signatures)==set(targets),"references")
    op=rows("op_comparison.csv")
    checks=rows("cross_match.csv")
    jobs=rows("job_status.csv")
    check([j["candidate_id"] for j in jobs]==targets and len(set(j["job_id"] for j in jobs))==3,"candidate order")
    budget=rows("experiment_budget.csv")
    check([(r["experiment_id"][-1],r["started_count"],r["remaining_budget"]) for r in budget]==
          [("A","1","1"),("A","2","0"),("B","1","0")],"budget history")
    with np.load(ROOT/"ac_response.npz",allow_pickle=False) as z:
        sids=z["sample_ids"].tolist()
        check(sids==[j["job_id"] for j in jobs],"npz order")
        H=z["H_real"]+1j*z["H_imag"]
    f=np.load(ROOT/"frequency_raw.npy",allow_pickle=False)
    grid=np.load(ROOT/"frequency.npy",allow_pickle=False)
    check(H.shape==(3,1201) and np.isfinite(H).all() and np.all(np.diff(f)>0) and
          np.allclose(f,grid,rtol=1e-8,atol=0) and np.allclose(grid,np.logspace(5,11,1201),rtol=1e-13,atol=0),"grid")
    for i,cid in enumerate(targets):
        base="evidence/"+cid+"."
        job=read(base+"json")
        intent=read(base+"intent.json")
        ref=signatures[cid]
        check(job["job_id"]==intent["job_id"]==sids[i]==job["work_id"] and job["candidate_id"]==cid and
              job["run_id"]==budget[i]["run_id"] and job["experiment_id"]==budget[i]["experiment_id"] and
              job["worker_instance_id"]==snapshots[0]["worker_instance_id"] and job["backend"]=="spectre","binding")
        check(job["parameters"]==job["requested_parameters"]==job["effective_parameters"]==ref["params"]==intent["params"] and
              job["deck_sha256"]==ref["input_scs"] and len(job["parameters"])==7,"input")
        check([e["state"] for e in job["events"]]==["PENDING","ACCEPTED","RUNNING","SUCCEEDED"] and
              job["spectre_exit"]==job["ocean_exit"]==0 and job["extraction_pass"] and job["numeric_op_pass"] and
              len(job["psf"])==4 and all(x["bytes"]>0 for x in job["psf"].values()),"tool receipt")
        check(job["warning_codes"]==ref["old_warning_codes"] and sum(job["warning_codes"].values())==job["warning_count"],"warnings")
        check(set(job["sha256"])=={"response.csv","ac.tsv","dc.tsv"} and all(expected[base+n]==h for n,h in job["sha256"].items()),"result hash")
        check(job["sha256"]["ac.tsv"]==ref["raw_ac"] and job["sha256"]["dc.tsv"]==ref["raw_dc"],"historical raw")
        a=np.loadtxt(ROOT/(base+"ac.tsv"))
        check(a.shape==(1201,12) and np.all(a[:,::3]==f[:,None]),"ports")
        ip,im,oplus,ominus=(a[:,1::3]+1j*a[:,2::3]).T
        raw=(oplus-ominus)/(ip-im)
        resp=np.loadtxt(ROOT/(base+"response.csv"),delimiter=",",skiprows=1)
        check(np.allclose(raw,H[i],rtol=1e-13,atol=0) and np.array_equal(H[i],resp[:,1]+1j*resp[:,2]) and
              sha(np.asarray(H[i],dtype="<c16").tobytes())==ref["complex_f64le"],"frequency")
        d={k:float(v) for k,v in (x.split("\t") for x in data(base+"dc.tsv").decode().splitlines()) if not k.endswith(".path")}
        d.update(i_vdd_a=-d["i_vdd_a"],p_vdd_w=-d["i_vdd_a"]*d["vdd_v"],vin_cm_v=(d["vin_p_v"]+d["vin_n_v"])/2,
            vout_cm_v=(d["vout_p_v"]+d["vout_n_v"])/2,vout_diff_dc_v=d["vout_p_v"]-d["vout_n_v"])
        fields=[t for t in op if t["candidate_uid"]==cid]
        check(len(fields)==len(set((t["scope"],t["quantity"]) for t in fields))==30,"OP count")
        for t in fields:
            name=t["quantity"] if t["scope"]=="CTLE" else t["scope"]+"."+t["quantity"].split("_")[0]
            check(d[name]==float(t["actual"])==float(t["history"]) and t["exact"]=="True",name)
        comp=[v for v in checks if v["candidate_id"]==cid]
        check(len(comp)==24 and comp[0]["reference_id"]==ref["source_sample_id"] and
              float(comp[0]["normalized_complex_rmse"])==0<float(comp[1]["normalized_complex_rmse"]),"nearest")
    rec=read("recovery_test.json")
    for key in rec["checks"]:
        s=read("evidence/check_"+key+".json")
        check(s["after"]["started"]==3 and s["after"]["state"]=="IDLE" and s["after"]["sequence"]>s["health"]["sequence"] and
              s["after"]["service_id"]==snapshots[0]["service_id"] and set(s["jobs"])==set(sids) and
              all(e["status"]=="EXHAUSTED" and e["remaining_budget"]==e["available_to_submit"]==0 for e in s["experiments"].values()),key)
        for i,j in enumerate(sids):
            orig=read("evidence/"+targets[i]+".json")
            check(s["jobs"][j]["events"]==orig["events"] and s["jobs"][j]["sha256"]==orig["sha256"] and s["jobs"][j]["acknowledged"],key)
    check(rec["original_instance"]!=rec["restart_instance"] and rec["job_replays"]==0,"restart")
    marker=read("evidence/share_test.json")
    obs=marker["observations"]
    missing=[s for s in obs if not s["marker_present"]]
    check(len(missing)>=10 and len({s["seq"] for s in missing})==1 and obs[-1]["seq"]>obs[0]["seq"] and
          marker["matched_sha256"].lower()==expected["code/configs/share.id"] and
          len({s["instance"] for s in obs})==1,"share unavailable / restored")
    live=[json.loads(line)["heartbeat"] for line in data("evidence/live_monitor.jsonl").splitlines()]
    check(all(a["sequence"]+1==b["sequence"] for a,b in zip(live,live[1:])) and
          all(sum(v["state"]=="BUSY" and v["current_job"]==j for v in live)>=2 for j in sids),"busy heartbeat")
    check(read("service_status.json")["started"]==3 and read("service_status.json")["state"]=="IDLE","final service")
    if info["vm_restart"]=="PASS":
        chk=read("evidence/check_boot.json")
        check(chk["health"]["worker_instance_id"] not in (rec["original_instance"],rec["restart_instance"]) and
              "boot" in rec["checks"],"login autostart")
    print("PASS",len(expected),"files | 3 starts | 21 parameters | 3 decks | 3603 complex points | 90 OP |",rec["checks"])
if __name__=="__main__": main()
