"""Standalone, read-only verification of the phase-1 evidence directory."""
from pathlib import Path
import csv, hashlib, json, re

ROOT=Path(__file__).resolve().parent
def check(test,message):
    if not test:
        raise ValueError(message)
def rows(filename):
    with (ROOT/filename).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def main():
    entries={}
    for line in (ROOT/"checksums.sha256").read_text("utf8").splitlines():
        h,n=line.split("  ",1)
        check(re.fullmatch("[a-f0-9]{64}",h) and n not in entries,n)
        entries[n]=h
    actual={p.relative_to(ROOT).as_posix():p for p in ROOT.rglob("*") if p.is_file()}
    del actual["checksums.sha256"]
    check(set(actual)==set(entries),str(set(actual)^set(entries)))
    for n,p in actual.items():
        check(not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==entries[n],n)
    summary=json.loads((ROOT/"experiment_summary.json").read_text("utf8"))
    check(summary["real_starts"]==0 and summary["status"]=="PARTIAL PASS","phase boundary")
    check(not any(n.lower().endswith((".npz",".npy",".zip",".sqlite",".psf",".pyc")) for n in entries),"unexpected binary")
    tests=rows("offline_test_results.csv")
    check(len(tests)==33 and len(set(r["case"] for r in tests))==33 and
          all(x["result"]=="PASS" and x["real_starts"]=="0" for x in tests),"suite")
    for i in range(1,4):
        log=(ROOT/("logs/test_%d.log"%i)).read_text("utf-8-sig")
        check("Ran 33 tests" in log and log.strip().endswith("OK") and
              all(t["case"]+" (" in log for t in tests),"test logs")
    archive=rows("archive_compatibility.csv")
    check(len(archive)==len({r["candidate_id"] for r in archive})==24 and
          all(r["scope"]=="ARCHIVE_ONLY" and r["history_sha256"]==r["offline_deck_sha256"]
              and (r["parameters_exact"],r["complex_exact"],r["op_exact"],r["real_starts"])==("7","1201","30","0")
              for r in archive),"archives")
    check(sum(int(r["planned_budget"]) for r in rows("experiment_budget.csv"))==3,"plan")
    check(len(rows("job_status.csv"))==3 and all(not r["job_id"] and r["status"]=="NOT_RUN"
                                                   for r in rows("job_status.csv")),"jobs")
    for n in ("resource_usage","frequency_error_summary","op_comparison","timing_summary"):
        check(not rows(n+".csv"),n)
    pin="code/configs/release.json"
    manifest=json.loads(actual[pin].read_text("utf-8"))
    check(entries[pin]==summary["release_sha256"] and
          entries[pin] in actual["code/linux/install.sh"].read_text("utf-8"),"release")
    for key,ref in manifest["source"].items():
        path="code/"+ref.split("E1-INFRA-03/")[-1] if ref.startswith("infra/") else "legacy/"+ref
        if not key.startswith("templates/"):
            check(entries[path]==manifest["sha256"][key],key)
    print("PASS:",len(entries),"files, 3 x 33 tests, 24 old archives, no live runs")
if __name__=="__main__":
    main()
