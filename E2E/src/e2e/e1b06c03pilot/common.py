from ..e1b06c01.common import *
from ..e1b06c01.feedback import N,CAP,STEADY
from ..e1b06c01.hard import source
from concurrent.futures import ThreadPoolExecutor
import shutil,platform,importlib.util
CODE='e1b06c03pilot'
SRC=ROOT/'src/e2e'/CODE
DOC=ROOT/'docs'/CODE
CFG=ROOT/'configs'/CODE/'formal.json'
TESTS=ROOT/'tests'/CODE
P=read(CFG)
SLOTS=[3,4,5,6]
CP=P['checkpoints']
CV=ROOT/'review/e1b06c01'/P['parent']
HV=ROOT/'review/e1b05'/P['historical']
SHARED=ROOT/'data/shared'/P['dataset']
RUNS=ROOT/'runs'/CODE
REPORTS=ROOT/'review'/CODE
DISCLAIMER='本次为 Model C V2 有限频带复频响接入行为级动态 R2 接收机的仿真结果，尚未进行新参数的 Spectre 验证。'
def case(slot):return f'05_{slot:03}_00'
def need(ok,msg):
    if not ok:raise ValueError(str(msg))
def source_map():
    return hashes([ROOT/(CODE+'.py'),CFG,*SRC.glob('*.py'),*TESTS.glob('*.py'),*DOC.glob('*.md')])
def locked(r,key):
    receipt=read(r/(key+'.seal.json'))
    need(receipt['run_id']==r.name and receipt['stage']==key,key)
    check(r/key/'checksums.sha256',receipt['sha256'])
    verify(r/key)
def shared():
    spec=importlib.util.spec_from_file_location('shared_ind4',SHARED/'load_shared.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
def table(d,name,rows,cols):
    dump(d,name,rows if rows else pd.DataFrame(columns=cols))
def check_core(r):
    for k,h in read(r/'run.json')['pinned'].items():check(ROOT/k,h)
    locked(r,'prepare')
    check(SHARED/'checksums.sha256',read(r/'prepare/inputs.json')['shared_sha256'])
    shared().verify()

