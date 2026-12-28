"""Offline integrity and independent matrix verification, no live queue imports."""
import csv,hashlib,json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
r=here.parent if here.name=="code" else here.parent/"review"

def check(condition,what):
    if not condition:
        raise RuntimeError(what)
def dig(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def records(p):
    with p.open(encoding="utf-8",newline="") as s:
        return list(csv.DictReader(s))
def main():
    manifest=r/"checksums.sha256"
    expected={n:h for h,n in (line.split("  ",1) for line in manifest.read_text(encoding="utf-8").splitlines())}
    actual={p.relative_to(r).as_posix():dig(p) for p in r.rglob("*") if p.is_file() and p!=manifest
            and "__pycache__" not in p.parts}
    check(expected==actual,"Review integrity failed: "+str(set(actual.items())^set(expected.items())))
    print("File integrity",len(actual))
    jobs=records(r/"simulation_status.csv")
    m={a["candidate_uid"]:a["sample_id"] for a in records(r/"candidate_mapping.csv")}
    check(len(m)==len(jobs)==len({a["job_id"] for a in jobs})==len({a["linux_work_dir"] for a in jobs})==24,"job uniqueness")
    check([int(x["budget_after"]) for x in jobs]==list(range(23,-1,-1)),"budget")
    arrays=[]
    for file in [r/"ac_response.npz",r/"evidence/reference/ac_response.npz"]:
        with np.load(file,allow_pickle=False) as z:
            ids=list(z["sample_ids"])
            check(set(ids)==set(m.values()) and z["H_real"].shape==z["H_imag"].shape==(24,1201),"arrays")
            arrays.append({uid:z["H_real"][i]+1j*z["H_imag"][i] for i,uid in enumerate(ids)})
    new,old=arrays
    for name in ("rmse","complex"):
        rows=records(r/f"cross_{name}_matrix.csv")
        check(len(rows)==24 and {x["new_candidate"] for x in rows}==set(m),"matrix rows")
        for row in rows:
            uid=row.pop("new_candidate")
            x=new[m[uid]]
            check(set(row)==set(m),"matrix columns")
            for other,value in row.items():
                y=old[m[other]]
                if name=="rmse":
                    v=np.linalg.norm(20*np.log10(abs(x))-20*np.log10(abs(y)))/np.sqrt(x.size)
                else:
                    v=np.linalg.norm(x-y)/np.linalg.norm(y)
                check(np.isclose(float(value),v,rtol=1e-12,atol=1e-14),"matrix value")
            check(float(row[uid])<min(float(v) for k,v in row.items() if k!=uid),"diagonal")
    print("Matrix entries checked independently: 1152")
    with tempfile.TemporaryDirectory(prefix="check_infra02_") as t:
        dest=Path(t)/"out"
        proc=subprocess.run([sys.executable,"-B",str(r/"code/analyze.py"),"--out",str(dest)],cwd=t,capture_output=True,text=True)
        check(proc.returncode==0,proc.stderr)
        files=list(dest.iterdir())
        changed=[p.name for p in files if dig(p)!=dig(r/p.name)]
        data=json.loads((dest/"experiment_summary.json").read_text(encoding="utf-8"))
        check(list(data["acceptance"].values())==["PASS"]*6 and data["op"]["exact"]==720 and
              data["group_results"][0]["complex_exact"]==28824,"recomputation")
        print("Regenerated",len(files),"outputs; different bytes (check Python/NumPy and roundoff):",changed)
if __name__=="__main__":
    main()
