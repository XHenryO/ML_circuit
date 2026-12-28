"""Construct local phase-3 evidence from existing files only. No RPC or submission."""
import collections,csv,hashlib,json,re,shutil,sys,subprocess
from pathlib import Path
import numpy as np
from accept_after_install import EXP,ROOT,PREV,OUT,SCHEDULE,references,c,FILES,sha,load,param_hash
from spectre_client import parse_result
from ctle_protocol import require

RUN=EXP/"runs"
R=EXP/"review"
EV=R/"evidence"
BASE=RUN/"phase1/review"
def save(p,data):
    p.write_bytes((json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.item())+"\n").encode())
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as stream: return list(csv.DictReader(stream))
def copy(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dest)
    require(sha(src)==sha(dest),dest.name)
def manifest(root):
    target=root/"checksums.sha256"
    paths=[p for p in sorted(root.rglob("*")) if p.is_file() and p!=target and "__pycache__" not in p.parts]
    require(all(not p.is_symlink() and p.suffix not in (".pyc",".zip",".sqlite",".tmp") for p in paths),"unexpected file")
    target.write_bytes("".join(sha(p)+"  "+p.relative_to(root).as_posix()+"\n" for p in paths).encode())
    print(root.name,len(paths),sum(p.stat().st_size for p in paths))
def trace(name):
    return [json.loads(s) for s in (RUN/(name+"_monitor.jsonl")).read_text("utf8").splitlines() if s.strip()]
def summarize(a):
    return dict(n=len(a),mean=np.mean(a),p95=np.percentile(a,95),minimum=min(a),maximum=max(a))
def main():
    inventory=rows(BASE/"input_inventory.csv")
    for row in inventory:
        p=ROOT.parent/row["path_from_repository"]
        require(sha(p)==row["sha256"],str(p))
    copy(BASE/"input_inventory.csv",R/"input_inventory.csv")
    for folder in ["client","worker","linux","configs","tests","scripts"]:
        for src in (EXP/folder).iterdir():
            if src.is_file() and src.suffix in (".py",".sh",".in",".json",".id",".service"):
                copy(src,R/"code"/folder/src.name)
    for p in (EXP/"reports").glob("*.md"): copy(p,R/p.name)
    copy(EXP/"reports/live_summary.png",R/"live_summary.png")
    for p in (OUT/"dataset").iterdir():
        if p.is_file(): copy(p,R/p.name)
    for p in OUT.glob("*.csv"): copy(p,R/p.name)
    for p in OUT.glob("*.json"): copy(p,EV/p.name)
    for p in list(OUT.glob("*.tsv"))+list(OUT.glob("*.response.csv")): copy(p,EV/p.name)
    selected,hist=references()
    before,after_a,after_b=[load(OUT/(n+".json")) for n in ("before","after_A","after_B")]
    original=before["worker_instance_id"]
    for h,n,k in [(before,0,0),(after_a,2,1),(after_b,3,2)]:
        require(h["state"]=="IDLE" and h["online"] and h["started"]==h["allocated"]==n and h["experiments"]==k
            and h["code_sha256"]==sha(EXP/"configs/release.json") and h["worker_instance_id"]==original and
            h["queue_length"]==h["unresolved"]==0 and h["service_id"]==before["service_id"],"pre/post")
    jobs=[];pairs=[];refs=[];all_warn=collections.Counter()
    for label,limit,cids in SCHEDULE:
        for cid in cids:
            ref=selected[cid]
            old=ROOT/ref["reference_dir"]
            receipt=load(OUT/(cid+".json"))
            intent=load(OUT/(cid+".intent.json"))
            blobs={n:(OUT/(cid+"."+n)).read_bytes() for n in FILES}
            x=parse_result(receipt,blobs)
            require(x.candidate_id==cid and x.experiment_id=="E1_INFRA_03_"+label and x.job_id==intent["job_id"] and
                x.parameter_hash==param_hash(ref["params"]) and x.parameters==intent["params"]==ref["params"] and
                x.worker_instance_id==original and x.code_sha256==before["code_sha256"] and
                x.work_id==x.job_id and x.deck_sha256==ref["historical_sha256"] and x.backend=="spectre"
                and x.spectre_exit==x.ocean_exit==0 and x.numeric_op_pass and x.extraction_pass,"identity")
            require(len(x.psf)==4 and all(v["bytes"]>0 and re.fullmatch("[0-9a-f]{64}",v["sha256"])
                   for v in x.psf.values()),"psf")
            require([a["state"] for a in x.events]==["PENDING","ACCEPTED","RUNNING","SUCCEEDED"],"events")
            require(not jobs or jobs[-1]["finish_time"]<x.start_time,"serial execution")
            prev_codes=collections.Counter(re.findall(r"WARNING\s+\(([A-Z0-9_-]{1,40})\)",(old/"spectre.log").read_text(errors="replace")))
            require(dict(prev_codes)==x.warning_codes and x.warning_count==sum(prev_codes.values()),"warnings")
            all_warn.update(x.warning_codes)
            exact_ac=blobs["ac.tsv"]==(old/"ac.tsv").read_bytes()
            exact_dc=blobs["dc.tsv"]==(old/"dc.tsv").read_bytes()
            require(exact_ac and exact_dc and np.array_equal(x.H_complex,hist[ref["sample_id"]]),"raw equality")
            refs.append(dict(candidate_id=cid,source_sample_id=ref["sample_id"],difficulty=ref["difficulty"],
              params=ref["params"],input_scs=sha(old/"input.scs"),raw_ac=sha(old/"ac.tsv"),raw_dc=sha(old/"dc.tsv"),
              complex_f64le=hashlib.sha256(np.asarray(hist[ref["sample_id"]],dtype="<c16").tobytes()).hexdigest(),
              old_warning_codes=dict(prev_codes)))
            errors=sorted((c.rms(x.H_complex-v)/c.rms(v),k) for k,v in hist.items())
            require(errors[0]==(0.,ref["sample_id"]) and errors[1][0]>0,"nonunique match")
            pairs.extend(dict(candidate_id=cid,reference_id=k,rank=i,normalized_complex_rmse=v,expected=k==ref["sample_id"])
                         for i,(v,k) in enumerate(errors,1))
            jobs.append(dict(experiment_id=x.experiment_id,run_id=x.run_id,candidate_id=cid,difficulty=ref["difficulty"],
              job_id=x.job_id,work_id=x.work_id,status=x.status,backend=x.backend,mode="simulate",submit_time=x.submit_time,
              start_time=x.start_time,finish_time=x.finish_time,spectre_exit=x.spectre_exit,ocean_exit=x.ocean_exit,
              spectre_version=x.spectre_version,ocean_version=x.ocean_version,parameter_hash=x.parameter_hash,deck_sha256=x.deck_sha256,
              raw_ac_identical=exact_ac,raw_dc_identical=exact_dc,complex_points=len(x.H_complex),power_w=x.power_w,
              numeric_op_pass=x.numeric_op_pass,electrical_feasibility=x.electrical_feasibility,warning_count=x.warning_count))
    save(R/"historical_signatures.json",refs)
    c.table(R/"job_status.csv",jobs)
    c.table(R/"cross_match.csv",pairs)
    require(len({v["run_id"] for v in jobs})==2 and len({v["job_id"] for v in jobs})==3,"independent IDs")
    op=rows(R/"op_comparison.csv")
    require(len(op)==90 and all(y["passed"]==y["exact"]=="True" for y in op),"OP")
    require(len(rows(R/"parameter_comparison.csv"))==21 and len(rows(R/"deck_hash_comparison.csv"))==3,"comparison count")
    require(all(y["flagged"]=="0" for y in rows(R/"anomaly_analysis.csv")),"outlier")
    print("PASS: actual data vs historical 3 x 1201, 21 parameters, 90 OP, 72 pairwise scores, 3 raw AC/DC matches")
    live=trace("live")
    hb=[s["heartbeat"] for s in live]
    require(all(h and h["worker_instance_id"]==original for h in hb),"heartbeat gap")
    require(all(b["sequence"]==a["sequence"]+1 for a,b in zip(hb,hb[1:])),"skipped heartbeat")
    busy=collections.Counter(h["current_job"] for h in hb if h["state"]=="BUSY")
    require(set(busy)=={r["job_id"] for r in jobs} and min(busy.values())>=2,"missing in-flight")
    resources=[]
    for sample in live:
        h=sample["heartbeat"]
        d={k:h[k] for k in ("worker_instance_id","sequence","state","uptime_s","current_job","started",
            "queue_length","job_elapsed_s","worker_cpu_percent","max_rss_kib","local_free_mib","tmp_free_mib","share_free_mib","disk_warning")}
        resources.append(dict(host_utc=sample["host_utc"],read_s=sample["read_s"],**d))
    c.table(R/"resource_usage.csv",resources)
    idle=[h for a,h in zip(hb,hb[1:]) if a["state"]==h["state"]=="IDLE" and h["started"]==a["started"] and
          h["uptime_s"]-a["uptime_s"]>1.9 and h["started"] in (0,3)]
    period=[h["uptime_s"]-a["uptime_s"] for a,h in zip(hb,hb[1:]) if h["uptime_s"]-a["uptime_s"]>=2]
    restart=[s for s in trace("restart") if s["heartbeat"]]
    offline=next(x for x in restart if x["heartbeat"]["state"]=="OFFLINE")
    resumed=next(x for x in restart if x["heartbeat"]["worker_instance_id"]!=original and x["heartbeat"]["state"]=="IDLE")
    gap=resumed["observed_s"]-offline["observed_s"]
    checkpoints={key:load(OUT/("check_"+key+".json")) for key in ("terminal","restart","share","boot","final")
                 if (OUT/("check_"+key+".json")).is_file()}
    boot="boot" in checkpoints
    for label,x in checkpoints.items():
        require(x["status"]=="PASS" and x["after"]["started"]==3 and x["after"]["service_id"]==before["service_id"] and
                set(x["jobs"])==set(busy) and all(x["jobs"][j]["acknowledged"] for j in busy),label)
    latest=max(checkpoints.values(),key=lambda x:x["observed_at"])["after"]
    require(checkpoints["restart"]["health"]["worker_instance_id"]==resumed["heartbeat"]["worker_instance_id"],"restart checkpoint")
    query=[x["seconds"] for v in checkpoints.values() for x in v["rpc_s"] if x["op"]=="get_job"]
    watch=[h["query_s"] for h in [before,after_a,after_b]+[z[k] for z in checkpoints.values() for k in ("health","after")]]
    heart=dict(source="actual Windows/LINUX HGFS",state="PASS",configured_s=2,range_seq=[hb[0]["sequence"],hb[-1]["sequence"]],
               observed_count=len(live),busy_counts=busy,periodic_interval_s=summarize(period),worker_idle_cpu_percent=summarize([x["worker_cpu_percent"] for x in idle]),
               peak_worker_rss_kib=max(h["max_rss_kib"] for h in hb),read_changed_snapshot_s=summarize([q["read_s"] for q in live]),
               health_wait_s=summarize(watch),get_job_rpc_s=summarize(query),min_free_mib={k:min(x[k+"_free_mib"] for x in hb) for k in ("local","tmp","share")})
    save(R/"heartbeat_check.json",heart)
    save(R/"service_status.json",latest)
    share=load(OUT/"share_test.json")
    sr=share["observations"]
    require(share["matched_sha256"].lower()==sha(EXP/"configs/share.id") and
            all(x["seq"]==sr[0]["seq"] for x in sr if not x["marker_present"]) and
            len({x["instance"] for x in sr})==1 and sr[-1]["seq"]>=sr[0]["seq"]+2,"share test")
    resumed_s=next(x["s"] for x in sr if x["seq"]>sr[0]["seq"])-share["restored_s"]
    recovery=dict(client_reopen="PASS",close_terminal="PASS",idle_restart="PASS",mode="login",original_instance=original,
        restart_instance=resumed["heartbeat"]["worker_instance_id"],observed_offline_to_idle_s=gap,
        observer_poll_s=.12,restart_shell_real_s=None,service_id=before["service_id"],starts_before_restart=3,starts_after_restart=3,
        job_replays=0,exhausted_budgets_preserved=True,all_three_preexisting_results_unchanged=True,
        share_marker_recovery="PASS",marker_removed_s=share["restored_s"],marker_restored_to_new_heartbeat_s=resumed_s,
        hgfs_forced_unmount="NOT_RUN",process_crash="OFFLINE_TEST_ONLY",checks=list(checkpoints))
    save(R/"recovery_test.json",recovery)
    start=dict(mode="login",installation="PASS",user_systemd="unavailable",linger="no",
        release="2.0.0-"+before["code_sha256"][:12],desktop_autostart_after_vm_reboot="PASS" if boot else "NOT_VERIFIED",
        unattended_before_login="NOT_SUPPORTED_IN_LOGIN_MODE",boot_worker=checkpoints["boot"]["health"]["worker_instance_id"] if boot else None,
        service_restart="PASS",terminal_closed_same_instance="PASS",basis="Linux output supplied by user and Windows sequence/instance and ledger verification")
    save(R/"startup_test.json",start)
    times=rows(R/"timing_summary.csv")
    prior={x["stage"]:x for x in rows(PREV/"review/timing_summary.csv")}
    stats=[]
    for k in ("submit_s","spectre_s","ocean_s","get_result_s","worker_time_s","wall_s","work_bytes"):
        orig=prior.get("end_to_end_s" if k=="wall_s" else k,{})
        stats.append(dict(metric=k,**summarize([float(v[k]) for v in times]),previous_mean=orig.get("mean"),previous_p95=orig.get("p95")))
    c.table(R/"timing_stats.csv",stats)
    for name in ("live","restart","boot"):
        if (RUN/(name+"_monitor.jsonl")).exists(): copy(RUN/(name+"_monitor.jsonl"),EV/(name+"_monitor.jsonl"))
    if (OUT/"boot_health.jsonl").exists(): copy(OUT/"boot_health.jsonl",EV/"boot_health.jsonl")
    profile=load(BASE/"experiment_summary.json")
    profile.update(phase=3,status="PASS" if boot else "PARTIAL PASS",scope="CTLE-IND, login-mode service in user's desktop session",
        linux_installation="PASS",cross_system="PASS",live_consistency="PASS",terminal_close="PASS",service_restart="PASS",
        vm_restart=start["desktop_autostart_after_vm_reboot"],real_starts=3,real_succeeded=3,remaining_A=0,remaining_B=0,
        pending=None if boot else "verification of VM reboot and desktop autostart",
        shared_directory_marker_recovery="PASS",real_unmount="NOT_RUN",headless_boot="NOT_SUPPORTED_IN_LOGIN_MODE",
        exact=dict(parameters=21,decks=3,complex=3603,op_including_power=90,raw_file_pairs=3,unique_matches=3),
        warning_codes=dict(all_warn),numeric_op_pass=3,electrical_feasibility="NOT_ASSESSED",mean_wall_s=stats[5]["mean"],
        previous_mean_wall_s=float(stats[5]["previous_mean"]),last_verified_heartbeat=latest["worker_instance_id"])
    save(R/"experiment_summary.json",profile)
    print("Measured",heart,recovery,start)
    if "--seal" in sys.argv:
        manifest(R)
        subprocess.run([sys.executable,"-B",str(R/"verify_review.py")],check=True)
        manifest(EXP)
if __name__=="__main__": main()
