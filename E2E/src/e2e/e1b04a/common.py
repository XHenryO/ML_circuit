from ..e1b03.common import ROOT, SRC as SRC3, MC, V2, REG, D2, DEP, DOC3, DATA, read, sha, check, csv, verify, seal, now, key
from pathlib import Path
import json,hashlib,os,sys,shutil,time,uuid,platform,subprocess,traceback
import numpy as np
import pandas as pd
SRC=Path(__file__).resolve().parent
CFG=ROOT/'configs/e1b04a/formal.json'
C=read(CFG)
T=C['topology']
DOC=ROOT/'docs/e1b04a'
DB=DATA/T
OLD=ROOT/'review/e1b03'/C['prior']
INV=ROOT.parent/'Inverse-main'
I=INV/'script'
REF=INV/'dataset/setup/stage4'/T/'stage4b'
HIST=INV/'dataset/setup/inverse/step_c3b/FITTING-C3B-01'/T
GNN=INV/'dataset/setup/inverse/step4a3/run_20261220T160139Z'/T
DES=read(DB/'design.json')
SPEC=DES['parameters']
ORDER=DES['order']
LO,HI,STEP=np.array([[p['min'],p['max'],p.get('step',0)] for p in SPEC]).T
SPAN=np.log(HI/LO)
VERS=['BASE','NEG','POS','RAND']
S=C['sps']
FC=C['fc']
def must(x,why):
    if not x:raise ValueError(why)
def default(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))
def write(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(x,default=default,allow_nan=False,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
def save(x,p):
    p.parent.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(x).to_csv(p,index=False,float_format='%.17g',lineterminator='\n')
def vec(x):return dict(zip(ORDER,map(float,x)))
def norm(x):return np.log(x/LO)/SPAN
def inverse(z):return LO*np.exp(z*SPAN)
def quant(x):
    y=x.copy()
    m=STEP>0
    y[m]=LO[m]+np.rint((x[m]-LO[m])/STEP[m])*STEP[m]
    return y
def legal(x,grid=True):
    return bool(np.all((LO<=x)&(x<=HI)) and (not grid or np.allclose(x,quant(x),atol=0,rtol=1e-13)))
def production():
    q=read(I/'inverse_step_c3b_candidates.json')['production'][T]
    return {k:q[k] for k in ('scripts','reference','order','symbols','circuit_sha256')}
def info(meta):return {k:meta[k] for k in ['anchor_uid','candidate_uid','simulation_uid','version','initial_category','difficulty']}
def status_rows(rows):return [dict(**info(a),status='WAITING_FOR_USER_CADENCE') for a in rows]
