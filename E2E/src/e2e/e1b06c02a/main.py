from .common import *
from . import audit,bridge,receiver
import argparse,platform,importlib.metadata as pkg

RUNS=ROOT/'runs'/CODE
STAGES=['init','regress','plan','preflight','finish']
def selftest(d):
    a0=read(A/'resolved_config.json');b0=read(ROOT/'configs/e1b04c/formal.json')
    env=dict(os.environ,E1B04A_RUN=a0['conditions']['prior'],E1B04B_RUN=b0['parent_run_id'],E1B04C_RUN=F['sources'][0],
        E1B05_RUN=F['sources'][1],CHECK_C_OUTPUT='yes',CHECK_05_OUTPUT='yes',E1B06A_RUN=AID,E1B06B_RUN=BID,E1B06C01_REVIEW=str(OLD))
    with (d/'pytest.log').open('w',encoding='utf8') as f:
        p=subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','e2e.e1b05.historical_tests'],cwd=ROOT,
                         env=env,stdout=f,stderr=subprocess.STDOUT)
    print((d/'pytest.log').read_text('utf8')[-400:],flush=True)
    need(p.returncode==0,d/'pytest.log')

def locked(r,name):
    s=read(r/(name+'.seal.json'))
    need(s['run_id']==r.name and s['stage']==name,'seal')
    check(r/name/'checksums.sha256',s['sha256']);verify(r/name)
    if name in ['preflight','finish']:
        v=root_review(r,name=='preflight')
        check(v/'checksums.sha256',s['review']);verify(v)
    return s

def inputs(r):
    for q in get(r/'init','input_audit').itertuples():check(ROOT.parent/q.path,q.sha256)
    for k,h in read(r/'run.json')['core'].items():check(ROOT/k,h)

def safe(name):
    need(name and re.fullmatch(r'E1B06C02A_\d{8}T\d{6}Z_[0-9a-f]{6}',name),'explicit --run required')
    need((RUNS/name/'run.json').is_file(),name)
    return RUNS/name

def stage(r,name):
    for prev in STAGES[:STAGES.index(name)]:locked(r,prev)
    if name!='init':inputs(r)
    if (r/name).exists():
        locked(r,name);print('Verified sealed',name);return
    d=r/('tmp_'+name+'_'+uuid.uuid4().hex[:6]);d.mkdir()
    start=tick()
    review=None
    if name=='init':audit.audit(r,d)
    elif name=='regress':receiver.regression(r,d)
    elif name=='plan':bridge.plan(r,d)
    else:
        from .report import publish
        offline=name=='preflight'
        if offline:selftest(d)
        else:
            need(sources()==read(r/'preflight/sources.json'),'source drift')
            need('PENDING' not in bridge.status(r),'missing exports')
        write(d/'sources.json',sources())
        review=publish(r,d,offline)
    write(d/'timing.json',dict(stage=name,elapsed_s=tick()-start,utc=now(),peak_MiB=peak()))
    seal(d);verify(d);d.rename(r/name)
    write(r/(name+'.seal.json'),dict(stage=name,run_id=r.name,sha256=sha(r/name/'checksums.sha256'),review=review))
    locked(r,name)
    print(name,'PASS',r.name,flush=True)

def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('action',choices=STAGES+['simulate','verify','status'])
    p.add_argument('--run');p.add_argument('--parent');p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    need(not args.execute or args.action=='simulate','--execute only with simulate')
    need(not args.parent or args.action=='init','parent only on init')
    if args.action=='init':
        need(not args.run,'unique ID allocated automatically')
        if args.parent:safe(args.parent)
        r=RUNS/('E1B06C02A_'+now()+'_'+uuid.uuid4().hex[:6])
        r.mkdir(parents=True)
        core={k:v for k,v in sources().items() if Path(k).name in
              ['formal.json','__init__.py','common.py','audit.py','ingest.py','receiver.py','bridge.py','protocol.md']}
        write(r/'run.json',dict(run_id=r.name,parent=args.parent,utc=now(),python=sys.version,os=platform.platform(),
              dependencies={k:pkg.version(k) for k in ['numpy','pandas','numba','torch','scipy','pytest','matplotlib']},core=core))
        print(r.name,flush=True)
    else:r=safe(args.run)
    with (r/'commands.log').open('a',encoding='utf8') as f:
        print(now(),sys.argv,file=f,flush=True)
        try:
            if args.action in STAGES:stage(r,args.action)
            elif args.action=='verify':
                inputs(r)
                for name in STAGES:
                    if (r/name).exists():locked(r,name);print(name,'verified')
                if (r/'preflight').exists():need(sources()==read(r/'preflight/sources.json'),'source drift')
            elif args.action=='status':
                locked(r,'plan');bridge.status(r)
            else:
                need(args.execute,'submission requires simulate --execute')
                for name in STAGES[:-1]:locked(r,name)
                need(sources()==read(r/'preflight/sources.json'),'source drift')
                inputs(r);bridge.simulate(r,args.execute)
        except BaseException:
            traceback.print_exc(file=f);raise

