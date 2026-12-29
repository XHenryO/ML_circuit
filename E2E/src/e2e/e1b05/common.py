from ..e1b04c.common import *
from ..e1b04c import common as historical
SRC=Path(__file__).parent
DOC=ROOT/'docs/e1b05'
CFG=ROOT/'configs/e1b05/formal.json'
H=read(CFG)
CR=ROOT/'runs/e1b04c'/H['parent']
CV=ROOT/'review/e1b04c'/CR.name
ARCHIVE=INV/'infra/handoff/ctle-spectre'
LIVE=INV/'infra/E1-INFRA-06'
CURRENT=LIVE/'configs/release.json'
MULTI=LIVE/'scripts/spectre_multi.py'
MATRIX=[cid(i,t) for t in sorted(H['common']+[15,40]) for i in H['extra'].get(str(t),range(1,7))]
MODES=['F','C_TG','R','F_AC0']
COHORTS={'test':TEST,'confirm':CONFIRM,'fresh':H['fresh']}
def parent_inputs():
    check(CV/'checksums.sha256',H['review_sha'])
    check(CR/'review_receipt.json',H['receipt_sha'])
    check(CURRENT,H['release'])
    check(D2/T/'coefficients.json',H['model']['sha256'])
    assert H['bounds']==SPEC and H['inherited_04b']==B and H['model']==read(V/'model_registry.json')[T]
    for k,h in read(CV/'environment.json')['skill_sha256'].items():check(ARCHIVE/k,h)
    prev=historical.SKILL
    try:
        historical.SKILL=ARCHIVE
        historical.parent_inputs()
    finally:historical.SKILL=prev

def pending(r):return [j for j in load_jobs(r) if j['source']=='new_05']
def live_cli(args):return [sys.executable,'-B',str(MULTI),'--project',str(INV),*map(str,args)]
def worker_check():
    p=subprocess.run(live_cli(['check']),capture_output=True,text=True)
    if p.returncode not in (0,2):raise RuntimeError(p.stdout+p.stderr)
    return json.loads(p.stdout)
def ready(h):
    e=h['environment']
    return (h['version']==H['worker'] and h['code_sha256']==H['release'] and h['protocol_version']==2
        and h['can_submit'] and h['online'] and h['state']=='IDLE' and not h['current_job']
        and h['queue_length']==h['unresolved']==0 and T in e['supported_topologies'] and e['backend']=='spectre'
        and all(e[k] for k in ['ready','templates_verified','spectre','ocean','pdk_readable'])
        and min(h[k+'_free_mib'] for k in ['share','local','tmp'])>=2048)
def origin(j,r):
    return dict(new_05=r,new_04C=CR,historical_04B=R)[j['source']]
def receipt_path(folder):
    return folder/('job_receipt.json' if (folder/'job_receipt.json').is_file() else 'receipt.json')

