"""Frozen parent, authenticated release and typed run stages."""
from ..e1b04b.common import *
from ..e1b04b import common as parent
from contextlib import contextmanager
SRC=Path(__file__).parent
CFG=ROOT/'configs/e1b04c/formal.json'
DOC=ROOT/'docs/e1b04c'
C=read(CFG)
PARENT=C['parent_run_id']
V=ROOT/'review/e1b04b'/PARENT
R=ROOT/'runs/e1b04b'/PARENT
NEW=C['new']
CONFIRM=C['confirm']
SHARED=C['shared']
GROUPS=dict(Full=[1,2,3,4,5,6],Regular=[1,2,3,4],Difficult=[5,6],Ordinary=[1,2],Excellent=[3,4])
MODES=['F','R','F_AC0']
STAGES=['manifest','replay','trajectories','checkpoints','preflight','returns','evaluation','analysis','validation']
def source(c):
    return 'new_04C' if c in NEW else 'historical_04B'

@contextmanager
def stage(r,name):
    dest=r/name
    must(not dest.exists() and not (r/(name+'.sha256')).exists(),'protected '+name)
    tmp=r/(name+'_work_'+uuid.uuid4().hex[:7])
    tmp.mkdir()
    yield tmp
    tmp.rename(dest)
    seal_stage(r,name)

def hash_stream(x):
    return hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()

def parent_inputs():
    check(V/'checksums.sha256',C['parent_sha256'])
    check(R/'review_receipt.json',C['parent_receipt_sha256'])
    verify(V)
    for q in read(R/'review_receipt.json')['files']:
        check(V/q['path'],q['sha256'])
    for name in ('manifest','trajectories','checkpoints','preflight','returns','evaluation'):verify_stage(R,name)
    for k,h in read(V/'evidence.json').items():check(R/k,h)
    release=read(RELEASE)
    for k,h in read(V/'inputs.json').items():check((INV if k in release['source'].values() else ROOT.parent)/k,h)
    for q in csv(V/'source_manifest.csv').query("kind=='current'").itertuples():check(ROOT/q.path,q.sha256)
    for k,h in read(V/'environment.json')['skill_sha256'].items():check(SKILL/k,h)
    check(D2/T/'coefficients.json',B['coef'])
    check(RELEASE,B['release'])
    assert read(CFG)['inherited']==B and C['limit']==len(NEW)==len(set(NEW))==16
    assert read(V/'model_registry.json')[T]['sha256']==B['coef']

def ready(h):
    e=h.get('environment',{})
    return (h.get('version')=='2.1.0' and h.get('online') and h.get('can_submit') and h.get('state')=='IDLE'
        and h.get('unresolved')==h.get('queue_length')==0 and e.get('backend')=='spectre'
        and all(e.get(k) for k in ['ready','templates_verified','spectre','ocean','pdk_readable']))

def load_jobs(r):
    return read(r/'checkpoints/checkpoint_manifest.json')['jobs']

def pending(r):
    return [j for j in load_jobs(r) if j['source']=='new_04C']

