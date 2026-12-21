"""Replay both untouched historical review programs in isolated temporary layouts."""
import csv,hashlib,sys,tempfile,subprocess,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check():
    rows=list(csv.DictReader((root/'migration_manifest.csv').open(encoding='utf8')))
    for r in rows:
        if r['destination']:assert sha(root/r['destination'])==r['sha256'],r
    print('hashes PASS',len(rows),flush=True)
    for stage in sorted({r['source'].split('/')[0] for r in rows}):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            for r in rows:
                folder,key=r['source'].split('/',1)
                if folder!=stage or not r['destination']:continue
                p=base/key
                if not (p.name in ['verify.py','forward.py','coefficients.json','metrics.csv','rates.csv','per_uid.csv'] or 'review' in p.parts or p.name.startswith('review_')):continue
                p.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(root/r['destination'],p)
            subprocess.run([sys.executable,'-B','verify.py'],cwd=base,check=True)
if __name__=='__main__':check()
