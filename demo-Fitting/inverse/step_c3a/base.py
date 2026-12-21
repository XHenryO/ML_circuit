from pathlib import Path
import numpy as np,pandas as pd,json,sys,hashlib,shutil,yaml,time
from datetime import datetime,timezone
HOME=Path(__file__).resolve().parents[2]
DEMO=HOME.parent/'demo'
ROOT=HOME/'results/inverse/STEP_C3A'
R=ROOT/'FITTING-C3A-01'
G=DEMO/'results/inverse/STEP4A_2/run_20261220T160139Z'
PREV=DEMO/'reports/inverse_step4a_1_boundary_analysis'
REPORT=HOME/'reports/inverse/step_c3a'
B=('B1','B2')
METHODS=('Random_GNN','NN_GNN')
T=(200,500,1000,2000)
CHECK=(0,10,25,50,100,150,200,300,400,500,750,1000,1250,1500,1750,2000)
PENDING='PENDING_SPECTRE'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ensure(x,msg):
    if not x:raise ValueError(msg)
def jread(p):return json.loads(p.read_text('utf-8-sig'))
def write(p,data):
    q=p.with_suffix('.tmp')
    q.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),'utf8')
    q.replace(p)
def archive(p,data):
    q=p.with_suffix('.tmp.npz')
    np.savez(q,**data)
    q.replace(p)
def read_npz(p):
    with np.load(p,allow_pickle=False) as a:return dict(a)
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def path_for(run,i,m,b):return run/'batches'/f'{i:02}_{m}_{b}.npz'
def now():return datetime.now(timezone.utc).isoformat()
def vec(s):return np.array(list(json.loads(s).values()))
def save(file,rows):pd.DataFrame(rows).to_csv(R/(file+'.csv'),index=False)
def load(file,base=R):return csv(base/(file+'.csv'))
REG=jread(HOME/'models/model_registry.json')

