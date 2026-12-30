from ..e1b06c01.common import *
from ..e1b05.common import INV,receipt_path,deck
from ..e1b05.ingest import complete_op
from ..e1b04b.paths import spectrum_stats
from ..e1b06c01.feedback import N,CAP,STEADY,trials,track,synchronize,W
from ..e1b06b.receiver import search
from ..e1b06b.interpolation import shift,sample as interpolate
import re,traceback
from scipy.stats import t as student
CODE='e1b06c02a'
SRC=ROOT/'src/e2e'/CODE
DOC=ROOT/'docs'/CODE
TESTS=ROOT/'tests'/CODE
CFG=ROOT/'configs'/CODE/'formal.json'
F=read(CFG)
CASES=list(F['prefixes'])
METHODS=['base','B','C']
COHORTS=['test','confirm']
OLD=ROOT/'review/e1b06c01'/F['sources'][-1]
ORUN=ROOT/'runs/e1b06c01'/OLD.name
HV=noise06.HV
LIVE=INV/'infra/E1-INFRA-08'
RELEASE=LIVE/'configs/release.json'
CLI=LIVE/'scripts/spectre_multi.py'
JOURNAL=Path.home()/'.ctle-spectre-client'
def sources():
    return hashes([ROOT/(CODE+'.py'),CFG,*SRC.glob('*.py'),*DOC.glob('*.md'),*TESTS.glob('*.py')])
def need(ok,msg):
    if not ok:raise ValueError(str(msg))
def code_id(j):return j['case']+'_'+j['method']
def records(r):return read(r/'init/selected.json')
def jobs(r):return read(r/'plan/jobs.json')
def table(v,name,rows,keys=()):
    z=pd.DataFrame(rows)
    if not len(z.columns):z=pd.DataFrame(columns=keys)
    dump(v,name,z)
def root_review(r,offline=False):
    return ROOT/'review'/CODE/(r.name+('_offline' if offline else ''))
def ident(j):
    return {k:j[k] for k in ['case','slot','iteration','method','parameter_hash','candidate']}
def cmd(args):return [sys.executable,'-B',str(CLI),'--project',str(INV),*map(str,args)]
def tag(delta,tol,ci):
    if not np.isfinite(delta+tol+ci):return 'invalid'
    if abs(delta)<=tol:return 'tie'
    if abs(delta)<=ci:return 'uncertain'
    return 'improved' if delta>0 else 'worse'
def ci(x):
    assert len(x)==8
    return np.std(x,ddof=1)*student.ppf(.975,7)/np.sqrt(8)
def official(j):
    if j['method']=='base':return j['history']
    return j
def params_file(r,j):return r/'plan/parameters'/(j['candidate_uid']+'.json')

