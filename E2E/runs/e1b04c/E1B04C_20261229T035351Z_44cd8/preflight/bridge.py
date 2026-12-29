"""Guard exactly sixteen original identities. No simulation during tests or planning."""
from .common import *
from .paths import validate_plan
from ..e1b04b.spectre_import import checked,complete_op
from ..e1b04b.bridge import getraw,call,decide,fresh,valid_cli,check_ids
import msvcrt

def validate(r):
    jobs=pending(r)
    assert [j['candidate_uid'] for j in jobs]==NEW and C['limit']==len(jobs)==16
    assert len(set(j['job_id'] for j in load_jobs(r)))==46
    prior=[j for j in load_jobs(r) if j['source']=='historical_04B']
    assert prior==[dict(j,source='historical_04B',parent_run_id=PARENT) for j in snapshots(R)]
    states=csv(r/'trajectories/optimization_trajectory.csv').set_index('candidate_uid',drop=False)
    for j in jobs:
        c=j['candidate_uid']
        assert c==j['candidate_id']==cid(j['slot'],j['iteration']) and j['experiment_id']==j['run_id']==r.name
        assert j['anchor_uid']==states.loc[c,'anchor_uid']
        p=read(r/'checkpoints/parameters'/(c+'.json'))
        assert p==j['parameters']==vec(sample(states.loc[c])) and legal(sample(p))
        assert deck(p)==j['deck_sha256'] and param_hash(sample(p))==j['parameter_hash']
        obj=read(r/'checkpoints/plans'/(c+'.json'))
        plan=json.loads(obj['stdout'])
        validate_plan(plan,r,states.loc[c])
        assert plan['job_id']==j['job_id'] and obj['status']==0
    return jobs

def code():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in [ROOT/'e1b04c.py',CFG,ROOT/'tests/test_e1b04c.py',
        *[SRC/(n+'.py') for n in ['common','audit','optimizer','paths','bridge','convergence']]]}

def tests(r,d,label):
    cmd=[sys.executable,'-B','-m','pytest','-q']
    p=subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
         E1B04C_RUN=r.name,E1B04B_RUN=PARENT,PYTHONDONTWRITEBYTECODE='1'),capture_output=True,text=True)
    summary=' '.join(cmd)+'\n'+p.stdout+p.stderr
    (d/('pytest_'+label+'.log')).write_text(summary,'utf8')
    print(summary[-1600:],flush=True)
    assert p.returncode==0 and ' passed' in summary
    return summary

def preflight(r):
    jobs=validate(r)
    with stage(r,'preflight') as d:
        assert not (r/'spectre').exists()
        for j in jobs: fresh(Path.home()/'.ctle-spectre-client'/(j['job_id']+'.json'))
        tests(r,d,'preflight')
        health=worker_check()
        write(d/'health.json',health)
        print(health,flush=True)
        assert ready(health)
        write(d/'approved.json',dict(run=r.name,time=now(),code=code(),checkpoints=sha(r/'checkpoints/checksums.sha256'),limit=16))
        for p in code():shutil.copyfile(ROOT/p,d/Path(p).name)

def verify_one(r,j,folder):
    raw=r/'spectre/raw'/j['candidate_id']
    getraw(r,j,folder,raw)
    res=checked(r,j,folder,raw)
    dev,valid=complete_op(j,res,raw)
    assert np.all(np.diff(res.frequency_hz)>0) and np.isfinite(res.H_complex).all()
    assert len(dev)==2 and res.power_w>0 and len([x for x in res.events if x['state']=='ACCEPTED'])==1
    z=np.loadtxt(raw/'ac.tsv').reshape(1201,4,3)
    ip,im,op,om=(z[:,:,1]+1j*z[:,:,2]).T
    np.testing.assert_allclose((op-om)/(ip-im),res.H_complex,rtol=1e-13,atol=0)
    return res

def single(r,j):
    d=r/'spectre'
    c=j['candidate_id']
    uid=j['job_id']
    done=d/'receipts'/(c+'.json')
    marker=d/'intents'/(c+'.json')
    target=d/'results'/c
    journal=Path.home()/'.ctle-spectre-client'/(uid+'.json')
    action=decide(done.exists(),journal.exists(),marker.exists(),target.exists())
    if action=='verify':
        rec=read(done)
        folder=r/rec['folder']
        assert rec['job_id']==uid
        if rec.get('failed'):return rec
        for k,h in rec['hashes'].items():check(folder/k,h)
        verify_one(r,j,folder)
        return rec
    if action=='run':
        fresh(target)
        with marker.open('x',encoding='utf8') as f:
            json.dump(j,f)
            f.flush()
            os.fsync(f.fileno())
    for retry in range(4):
        tag=c+'_'+uuid.uuid4().hex[:8]
        if action=='run':
            args=['run','--experiment',r.name,'--candidate',c,'--params',r/'checkpoints/parameters'/(c+'.json'),
                  '--limit',C['limit'],'--out',target,'--execute']
            folder=target
        else:
            folder=d/'recovery'/tag
            args=['collect','--job',uid,'--out',folder]
        fresh(folder)
        log=d/'logs'/(tag+'.jsonl')
        rc,rows=call(cli(args),log)
        if rc==0:
            result=valid_cli(j,rc,rows,action)
            assert Path(result['output']).resolve()==folder.resolve()
            sim=verify_one(r,j,folder)
            assert result['power_w']==sim.power_w and result['worker_version']==sim.worker_version
            rec=dict(job_id=uid,failed=False,action=action,result=result,log=log.relative_to(r).as_posix(),
                folder=folder.relative_to(r).as_posix(),hashes={p.name:sha(p) for p in folder.iterdir()})
            write(done,rec)
            return rec
        err=rows[-1] if rows else {}
        if err.get('status') in ['FAILED','CANCELLED'] and err['job_id']==uid:
            rec=dict(job_id=uid,failed=True,error=err,log=log.relative_to(r).as_posix())
            write(done,rec)
            return rec
        if err.get('error') in ('UNKNOWN_JOB','UNRESOLVED') or err.get('status')=='UNRESOLVED':
            raise RuntimeError((uid,err))
        action='collect'
        time.sleep(5)
    raise RuntimeError('Check original job '+uid)


def batch(r):
    approval=read(r/'preflight/approved.json')
    assert approval['code']==code() and approval['run']==r.name and approval['limit']==16
    assert approval['checkpoints']==sha(r/'checkpoints/checksums.sha256')
    must(not (r/'returns').exists(),'completed experiment')
    jobs=validate(r)
    sys.path.insert(0,str(CLI.parent))
    from spectre import connect
    s=r/'spectre'
    for name in ['raw','receipts','intents','logs','results','recovery','gates']:(s/name).mkdir(parents=True,exist_ok=True)
    with (s/'batch.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        records=[]
        for index,j in enumerate(jobs,1):
            if index in (1,2,8,11) and not (s/'intents'/(j['candidate_id']+'.json')).exists():
                for attempt in range(30):
                    h=worker_check()
                    write(s/'logs'/('health_'+now().replace('.','_')+'.json'),h)
                    if ready(h):break
                    time.sleep(10)
                else:raise RuntimeError('Worker unavailable')
            print(now(),index,j['candidate_id'],j['job_id'],flush=True)
            rec=single(r,j)
            records.append(rec)
            print('FAILED' if rec['failed'] else 'verified',j['candidate_id'],flush=True)
            if index in (1,7,10,16):
                client,_=connect(INV)
                ledger=client.get_experiment(r.name)
                ids=client.list_jobs(r.name)
                assert ledger['max_simulations']==16 and ledger['submitted_count']<=16 and ledger['unresolved_count']==0
                assert set(q['job_id'] for q in records)<=set(ids)<={q['job_id'] for q in jobs}
                write(s/'gates'/(str(index)+'_'+uuid.uuid4().hex[:6]+'.json'),dict(ledger=ledger,ids=ids))
        check_ids(ids,jobs)
        assert ledger['submitted_count']==16 and ledger['started_count']<=16
        with stage(r,'returns') as d:
            write(d/'ledger.json',ledger)
            write(d/'jobs.json',ids)
            write(d/'final_health.json',worker_check())
            write(d/'verified.json',records)
            write(d/'evidence.json',{p.relative_to(r).as_posix():sha(p) for p in s.rglob('*') if p.is_file() and p.suffix!='.lock'})
        print(ledger,flush=True)
