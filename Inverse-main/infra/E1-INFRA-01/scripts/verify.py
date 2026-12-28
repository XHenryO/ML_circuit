"""Check the file manifest, then reproduce the analysis offline in a new temp folder."""
from pathlib import Path
import csv, hashlib, json, re, subprocess, sys, tempfile

here=Path(__file__).resolve().parent
review=here.parent if here.name=="code" else here.parent/"review"

def need(ok,message):
    if not ok:
        raise ValueError(str(message))

def main():
    manifest=review/"SHA256SUMS.txt"
    lines=manifest.read_text(encoding="utf-8").splitlines()
    expected={}
    for line in lines:
        digest,name=line.split("  ",1)
        need(name not in expected and re.fullmatch("[a-f0-9]{64}",digest),line)
        expected[name]=digest
    found={p.relative_to(review).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
           for p in review.rglob("*") if p.is_file() and p!=manifest and "__pycache__" not in p.parts}
    need(expected.keys()==found.keys(),set(expected)^set(found))
    for name,digest in expected.items():
        need(digest==found[name],name)
    print("SHA256 manifest verified:",len(found),"files")
    for doc in review.glob("*.md"):
        for target in re.findall(r"\]\(([^)]+)\)",doc.read_text(encoding="utf-8")):
            need((doc.parent/target).exists(),target)
    for filename,count in [("op_comparison.csv",30),("frequency_point_comparison.csv",1201),
                           ("top10_errors.csv",30),("anomaly_analysis.csv",3),("timing_summary.csv",2)]:
        with (review/filename).open(encoding="utf-8",newline="") as stream:
            need(len(list(csv.DictReader(stream)))==count,filename)
    with tempfile.TemporaryDirectory(prefix="infra01_offline_") as td:
        dst=Path(td)/"comparison"
        cp=subprocess.run([sys.executable,"-B",str(review/"code/analyze.py"),"--out",str(dst)],
                          capture_output=True,text=True,cwd=td)
        need(cp.returncode==0,cp.stderr)
        output=[p for p in dst.iterdir() if p.is_file()]
        need(len(output)==12,len(output))
        differences=[p.name for p in output if p.read_bytes()!=(review/p.name).read_bytes()]
        ref=json.loads((review/"experiment_summary.json").read_text(encoding="utf-8"))
        chk=json.loads((dst/"experiment_summary.json").read_text(encoding="utf-8"))
        need(chk["acceptance"]==ref["acceptance"] and all(chk["acceptance"].values()),"acceptance")
        need(chk["working_points"]==ref["working_points"] and
             chk["frequency"]["exact_complex_points"]==ref["frequency"]["exact_complex_points"]==1201,"values")
        print("Offline acceptance:",chk["acceptance"])
        if differences:
            print("Non-identical regenerated files (check Python, NumPy, CPU and roundoff):",differences)
        else:
            print("Regenerated 12 files, all byte-identical.")
if __name__=="__main__":
    main()
