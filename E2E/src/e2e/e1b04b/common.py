"""Pinned inputs and ID convention. Shared queue access is reserved for the installed client."""
from ..e1b04a import model as a
from ..e1b04a.common import (ROOT, INV, DB, D2, T, ORDER, SPEC, LO, HI, SPAN, STEP, DES,
    write, read, csv, save, check, verify, seal, sha, now, must, norm, quant, legal, vec, inverse)
import hashlib, json, os, platform, re, shutil, subprocess, sys, time, uuid
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd

SRC=Path(__file__).parent
DOC=ROOT/'docs/e1b04b'
CFG=ROOT/'configs/e1b04b/formal.json'
B=read(CFG)
OLD=ROOT/'review/e1b04a'/B['prior']
PRE=OLD/'A3'
SKILL=Path.home()/'.codex/skills/ctle-spectre'
CLI=SKILL/'scripts/spectre.py'
INFRA=INV/'infra/E1-INFRA-03'
RELEASE=INFRA/'configs/release.json'
FREQ=np.load(PRE/'frequency.npy',allow_pickle=False)
CAL,GRAD,PAST,TEST=[B['seeds'][x] for x in ['cal','grad','replay','test']]
CP=B['checkpoints']
ID=['run_id','experiment_id','candidate_id','candidate_uid','anchor_uid','sample_id','slot','iteration','initial_category','difficulty']
JID=ID+['job_id','parameter_hash']
def identity(rec):
    return {k:rec[k] for k in JID if k in rec}

def cid(slot,it):
    return f'A{slot:03d}_S{it:03d}'

def hist(slot,it):
    return 'E1B04A_%03d_%s'%(slot,['BASE','NEG'][it])

def sample(rec):
    return np.array([rec[k] for k in ORDER],dtype=float)

def param_hash(x):
    data=json.dumps(dict(zip(ORDER,[float(v).hex() for v in x])),sort_keys=True,separators=(',',':'))
    return hashlib.sha256(data.encode()).hexdigest()

def deck(params):
    text=(INV/read(RELEASE)['source']['templates/input.scs']).read_text('utf8').rstrip('\n')+'\n'
    for p in SPEC:
        pat=r'(?m)(^parameters [^\n]*?\b'+p['netlist']+r'=)[^\s]+'
        text,n=re.subn(pat,lambda m:m[1]+format(params[p['field']],'.17g'),text)
        must(n==1,p['field'])
    return hashlib.sha256(text.encode()).hexdigest()

@lru_cache(None)
def stream(seed):
    must(seed in [CAL,GRAD,*TEST,*PAST],'unregistered seed')
    return a.sequence(seed,int(seed!=CAL))

def cli(args):
    return [sys.executable,'-B',str(CLI),'--project',str(INV),*map(str,args)]

def worker_check():
    ret=subprocess.run(cli(['check']),capture_output=True,text=True)
    return json.loads(ret.stdout.strip().splitlines()[-1])

def snapshots(r):
    return read(r/'checkpoints/checkpoint_manifest.json')['jobs']

def compare(delta,base):
    t=max(B['delta_abs'],B['delta_rel']*abs(base))
    return 'improved' if delta < -t else 'worse' if delta>t else 'tie'

def seal_stage(r,name):
    d=r/name
    seal(d)
    verify(d)
    with (r/(name+'.sha256')).open('x') as log:
        log.write(sha(d/'checksums.sha256'))

def verify_stage(r,name):
    check(r/name/'checksums.sha256',(r/(name+'.sha256')).read_text().strip())
    verify(r/name)

