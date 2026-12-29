"""Guard exactly forty original identities. No simulation during tests or planning."""
from .common import *
from .paths import validate_plan
from .ingest import checked,complete_op
from ..e1b04b.bridge import call,decide,fresh,check_ids
import msvcrt

def validate(r):
    jobs=pending(r)
    assert [j['candidate_uid'] for j in jobs]==MATRIX[6:] and H['limit']==len(jobs)==40
    assert len(set(j['job_id'] for j in load_jobs(r)))==46
    assert load_jobs(r)[:6]==[j for j in load_jobs(CR) if j['iteration']==0]
    assert read(r/'checkpoints/checkpoint_manifest.json')['trajectory_sha256']==sha(r/'trajectories/checksums.sha256')
    assert csv(r/'trajectories/gradient_validation.csv').passed.all()
    for k,h in read(r/'manifest/skill_hashes.json').items():check(SKILL/k,h)
    states=csv(r/'trajectories/optimization_trajectory.csv').set_index('candidate_uid',drop=False)
    for j in jobs:
        c=j['candidate_uid']
        assert c==j['candidate_id']==cid(j['slot'],j['iteration']) and j['experiment_id']==j['run_id']==r.name
        assert j['anchor_uid']==states.loc[c,'anchor_uid']
        p=read(r/'checkpoints/parameters'/(c+'.json'))
        assert p==j['parameters']==vec(sample(states.loc[c])) and legal(sample(p))
        assert deck(p)==j['deck_sha256'] and param_hash(sample(p))==j['parameter_hash']
        obj,other=read(r/'checkpoints/plans'/(c+'.json'))
        assert other['stdout']==obj['stdout'] and other['status']==0
        plan=json.loads(obj['stdout'])
        validate_plan(plan,r,states.loc[c])
        assert plan['job_id']==j['job_id'] and obj['status']==0
    return jobs

def code():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in [ROOT/'e1b05.py',CFG,ROOT/'tests/test_e1b05.py',
        *[SRC/(n+'.py') for n in ['common','audit','optimizer','paths','bridge','receiver','ingest','historical_tests']]]}

def tests(r,d,label):
    cmd=[sys.executable,'-B','-m','pytest','-q','-p','e2e.e1b05.historical_tests']
    p=subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
         E1B04A_RUN=B['prior'],E1B04C_RUN=CR.name,CHECK_C_OUTPUT='yes',E1B05_RUN=r.name,E1B04B_RUN=PARENT,PYTHONDONTWRITEBYTECODE='1'),capture_output=True,text=True)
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
        for _ in range(180):
            health=worker_check()
            if ready(health):
                time.sleep(6)
                health=worker_check()
                if ready(health):break
            write(d/('waiting_'+uuid.uuid4().hex[:8]+'.json'),health)
            assert health['unresolved']==0
            time.sleep(8)
        write(d/'health.json',health)
        print(health['version'],health['state'],health['can_submit'],flush=True)
        assert ready(health)
        write(d/'approved.json',dict(run=r.name,time=now(),code=code(),checkpoints=sha(r/'checkpoints/checksums.sha256'),limit=40))
        for p in code():shutil.copyfile(ROOT/p,d/Path(p).name)

def verify_one(r,j,folder):
    raw=r/'spectre/raw'/j['candidate_id']
    raw.mkdir(exist_ok=True)
    for n,h in read(receipt_path(folder))['sha256'].items():
        assert n in ['ac.tsv','dc.tsv','response.csv']
        check(folder/n,h)
        if not (raw/n).exists():shutil.copyfile(folder/n,raw/n)
        check(raw/n,h)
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
    for retry in range(40):
        tag=c+'_'+uuid.uuid4().hex[:8]
        if action=='run':
            args=['run','--topology',T,'--experiment',r.name,'--candidate',c,'--params',r/'checkpoints/parameters'/(c+'.json'),
                  '--limit',H['limit'],'--out',target,'--execute']
            folder=target
        else:
            folder=d/'recovery'/tag
            args=['collect','--job',uid,'--out',folder]
        fresh(folder)
        log=d/'logs'/(tag+'.jsonl')
        rc,rows=call(live_cli(args),log)
        if rc==0:
            result=rows[-1]
            assert result['action']=='result' and result['status']=='SUCCEEDED' and result['points']==1201
            assert all(j[k]==result[k] for k in ['job_id','experiment_id','candidate_id','parameter_hash','deck_sha256'])
            if action=='run':
                assert sum(x.get('action')=='accepted' and x['job_id']==uid for x in rows)==1
                assert rows[0]['action']=='plan' and rows[0]['parameters']==j['parameters']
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
        if (action=='run' and 'MULTI_CLIENT_ERROR WORKER_NOT_IDLE' in str(rows)
            and not journal.exists() and not any(x.get('action')=='accepted' for x in rows)):
            # verified_health rejected the call before the intent or submit RPC.
            from spectre_multi import connect,ServiceError
            client,h=connect(INV)
            try: client.get_job(uid)
            except ServiceError as e:
                if e.reason!='UNKNOWN_JOB':raise
                for _ in range(100):
                    time.sleep(8)
                    if ready(worker_check()):break
                else:raise RuntimeError('Busy before submission')
                continue
            action='collect'
            continue
        if any(w in str(rows) for w in ['UNKNOWN_JOB','UNRESOLVED','WORKER_NOT_IDLE','MISMATCH','NOT_READY']):
            raise RuntimeError((uid,rows))
        action='collect'
        time.sleep(5)
    raise RuntimeError('Check original job '+uid)


def batch(r):
    approval=read(r/'preflight/approved.json')
    assert approval['code']==code() and approval['run']==r.name and approval['limit']==40
    assert approval['checkpoints']==sha(r/'checkpoints/checksums.sha256')
    must(not (r/'returns').exists(),'completed experiment')
    jobs=validate(r)
    sys.path.insert(0,str(MULTI.parent))
    from spectre_multi import connect
    s=r/'spectre'
    for name in ['raw','receipts','intents','logs','results','recovery','gates']:(s/name).mkdir(parents=True,exist_ok=True)
    with (s/'batch.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        records=[]
        for index,j in enumerate(jobs,1):
            if index in (1,2,11,21,31) and not (s/'intents'/(j['candidate_id']+'.json')).exists():
                for attempt in range(30):
                    h=worker_check()
                    write(s/'logs'/('health_'+now().replace('.','_')+'.json'),h)
                    if ready(h):break
                    time.sleep(10)
                else:raise RuntimeError('Worker unavailable')
            print(now(),index,j['candidate_id'],j['job_id'],flush=True)
            rec=single(r,j)
            if rec['failed']:raise RuntimeError('Technical failure '+j['job_id'])
            records.append(rec)
            print('FAILED' if rec['failed'] else 'verified',j['candidate_id'],flush=True)
            if index in (1,10,20,30,40):
                client,_=connect(INV)
                ledger=client.get_experiment(r.name)
                ids=client.list_jobs(r.name)
                assert ledger['max_simulations']==40 and ledger['submitted_count']<=40 and ledger['unresolved_count']==0
                assert set(q['job_id'] for q in records)<=set(ids)<={q['job_id'] for q in jobs}
                write(s/'gates'/(str(index)+'_'+uuid.uuid4().hex[:6]+'.json'),dict(ledger=ledger,ids=ids))
        check_ids(ids,jobs)
        assert ledger['submitted_count']==40 and ledger['started_count']<=40
        with stage(r,'returns') as d:
            write(d/'ledger.json',ledger)
            write(d/'jobs.json',ids)
            write(d/'final_health.json',worker_check())
            write(d/'verified.json',records)
            write(d/'evidence.json',{p.relative_to(r).as_posix():sha(p) for p in s.rglob('*') if p.is_file() and p.suffix!='.lock'})
        print(ledger,flush=True)
