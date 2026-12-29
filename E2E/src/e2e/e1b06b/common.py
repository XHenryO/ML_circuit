from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,sys,subprocess,os,uuid,shutil,platform,time
import pandas as pd
import numpy as np
SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[2]
DOC=ROOT/'docs/e1b06b'
CFG=ROOT/'configs/e1b06b/formal.json'
AID='E1B06A_20261229T104740Z_1c6a9'
A=ROOT/'review/e1b06a'/AID
AR=ROOT/'runs/e1b06a'/AID
def now():return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def check(p,h):
    if sha(p)!=h:raise ValueError(str(p))
def txt(p,s):p.write_text(s,'utf8',newline='\n')
def read(p):return json.loads(p.read_text('utf8'))
def write(p,x):txt(p,json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False,default=lambda z:z.item())+'\n')
def df(p,**kw):return pd.read_csv(p,dtype={'design':str,'snr':str,'arm':str},float_precision='round_trip',low_memory=False,**kw)
def get(v,name,**kw):return df(v/(name+'.csv'),**kw)
def dump(v,k,t):pd.DataFrame(t).to_csv(v/(k+'.csv'),index=False,float_format='%.17g',lineterminator='\n')
def files(v):return sorted(p for p in v.rglob('*') if p.is_file())
def seal(d):
    txt(d/'checksums.sha256',''.join(sha(p)+'  '+p.relative_to(d).as_posix()+'\n' for p in files(d) if p!=d/'checksums.sha256'))
def verify(d):
    for s in (d/'checksums.sha256').read_text('utf8').splitlines():
        h,k=s.split('  ',1);check(d/k,h)
def codefiles():return [ROOT/'e1b06b.py',*sorted(SRC.glob('*.py')),*sorted(ROOT.glob('tests/*06b*.*')),*sorted(DOC.glob('*.md')),*([CFG] if CFG.exists() else [])]
def sources():return {p.relative_to(ROOT).as_posix():sha(p) for p in codefiles()}
def selections():
    t=get(A,'circuit_index')
    t=t[(t.slot>=3)|(t.iteration==50)].copy()
    t['case']=t.design+'_'+t.slot.astype(str).str.zfill(3)+'_'+t.iteration.astype(str).str.zfill(2)
    return t.reset_index(drop=True)
def grid():
    return {k:(z.frequency_hz.values,z.H_real.values+1j*z.H_imag.values) for k,z in get(A,'ac_compact').groupby('job_id')}
def historical():
    return get(A,'communication_metrics').query("rx=='RX0' and cohort=='test' and path=='P3' and snr in ['clean','25','20','15']").set_index(['design','slot','iteration','snr'])
def config():return read(CFG)
def index(r):return get(r/'audit','circuit_index')
def case_map(r):return {q.case:q for q in index(r).itertuples()}
def signature(row):return row.design,row.slot,row.iteration
def noise_scale(s):return 0. if s=='clean' else (read(A/'experiment_manifest.json')['Ps']*10**(-float(s)/10))**.5
def diffphase(x):return (x+.5)%1-.5
UI=1e12/56e9
DB=['clean','25','20','15']
REP=['05_003_00','05_003_50','04C_004_50','05_004_50','05_005_15','05_005_50','05_006_10','05_006_50']

