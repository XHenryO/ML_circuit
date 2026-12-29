"""Serial arbiter. Only a sealed, pretested plan can call run. Reconnect by original ID."""
from .spectre_import import *
import msvcrt

def validate_jobs(r):
    jobs=snapshots(r)
    assert len(jobs)==B['limit']==30 and len(set(j['job_id'] for j in jobs))==30
    assert [j['candidate_id'] for j in jobs]==[cid(i,t) for t in (0,1,5,10,20) for i in range(1,7)]
    states=csv(r/'trajectories/optimization_trajectory.csv').set_index('candidate_uid')
    for j in jobs:
        c=j['candidate_id']
        p=read(r/'checkpoints/parameters'/(c+'.json'))
        assert p==j['parameters']==vec(sample(states.loc[c]))
        assert legal(sample(p)) and deck(p)==j['deck_sha256']
        log=read(r/'checkpoints/plans'/(c+'.json'))
        plan=json.loads(log['stdout'])
        validate_plan(plan,r,dict(**identity(j),**p))
        assert plan['job_id']==j['job_id'] and log['status']==0
        assert j['run_id']==j['experiment_id']==r.name and j['candidate_uid']==c
    return jobs

def code():
    paths=[ROOT/'e1b04b.py',ROOT/'tests/test_e1b04b.py',*[SRC/(n+'.py') for n in
          ['audit','common','optimizer','paths','spectre_import','bridge']]]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}

def preflight(r):
    validate_jobs(r)
    d=r/'preflight'
    d.mkdir()
    cmd=[sys.executable,'-B','-m','pytest','-q','tests/test_e1b04b.py','tests/test_physical.py',
         'tests/test_link.py::test_gray_boundaries','tests/test_e1b03.py::test_fractional_ties']
    result=subprocess.run(cmd,env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),E1B04B_RUN=r.name,
        PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',PYTHONDONTWRITEBYTECODE='1'),cwd=ROOT,capture_output=True,text=True)
    log=' '.join(cmd)+'\n'+result.stdout+result.stderr
    print(log[-2000:])
    (d/'pytest.log').write_text(log,'utf8')
    if result.returncode or ' skipped' in log:
        d.rename(r/('failed_preflight_'+uuid.uuid4().hex[:6]))
        raise RuntimeError('pytest failed')
    write(d/'approved.json',dict(run=r.name,code=code(),checkpoints=sha(r/'checkpoints/checksums.sha256'),
                                 time=now(),limit=30))
    seal_stage(r,'preflight')

def decide(done,intent,attempted,exists):
    if done:return 'verify'
    if intent or attempted or exists:return 'collect'
    return 'run'

def fresh(path):
    must(not path.exists() and not path.is_symlink(),'output exists '+str(path))

def call(args,log):
    rows=[]
    with log.open('x',encoding='utf8') as f:
        def emit(data):
            print(json.dumps(dict(utc=now(),data=data),ensure_ascii=False),file=f,flush=True)
            os.fsync(f.fileno())
        emit(args)
        proc=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8')
        for line in proc.stdout:
            try:item=json.loads(line)
            except ValueError:item=dict(message=line)
            emit(item)
            rows.append(item)
            if item.get('action')=='accepted' or 'error' in item:print(item,flush=True)
        rc=proc.wait()
        emit(dict(returncode=rc))
    return rc,rows

def valid_cli(j,rc,rows,action):
    assert rc==0 and rows and rows[-1].get('action')=='result'
    result=rows[-1]
    assert result['status']=='SUCCEEDED' and result['points']==1201
    for k in ('experiment_id','candidate_id','job_id','parameter_hash','deck_sha256'):assert result[k]==j[k]
    if action=='run':
        assert len([x for x in rows if x.get('action')=='accepted' and x['job_id']==j['job_id']])==1
        assert any(x.get('action')=='check' and x['can_submit'] and x['environment']['backend']=='spectre' for x in rows)
    return result

def getraw(r,j,folder,raw):
    # Read the exact authenticated blobs used by the official client. Never change queue data.
    from ctle_protocol import CHANNEL,FILES,read as blob
    row=read(folder/'receipt.json')
    assert row['job_id']==j['job_id']
    raw.mkdir(exist_ok=True)
    for name in FILES:
        p=raw/name
        if not p.exists():
            data=blob(INV/CHANNEL/'results'/(j['job_id']+'.'+name),1048576)
            must(hashlib.sha256(data).hexdigest()==row['sha256'][name],'blob mismatch')
            with p.open('xb') as fp:fp.write(data)
        check(p,row['sha256'][name])

def verify_one(r,j,folder):
    raw=r/'spectre/raw'/j['candidate_id']
    getraw(r,j,folder,raw)
    result=checked(r,j,folder,raw)
    _,validation=complete_op(j,result,raw)
    if j['iteration']<=1:
        replay=old_gate(j,result,validation)
        path=r/'spectre/gates'/(j['candidate_id']+'.csv')
        if not path.exists():save(replay,path)
    return result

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
                  '--limit',30,'--out',target,'--execute']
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

def check_ids(rows,jobs):
    # Protocol 2 returns list[str], unlike get_job which returns a record.
    assert len(rows)==len(jobs) and set(rows)=={j['job_id'] for j in jobs}

def batch(r):
    approval=read(r/'preflight/approved.json')
    assert approval['code']==code() and approval['run']==r.name and approval['checkpoints']==sha(r/'checkpoints/checksums.sha256')
    must(not (r/'returns').exists(),'already finished')
    jobs=validate_jobs(r)
    sys.path.insert(0,str(CLI.parent))
    from spectre import connect
    s=r/'spectre'
    for name in ['raw','receipts','intents','logs','results','recovery','gates']:(s/name).mkdir(parents=True,exist_ok=True)
    with (s/'batch.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        records=[]
        for index,j in enumerate(jobs,1):
            if index==1 or j['slot']==1:
                for attempt in range(30):
                    h=worker_check()
                    write(s/'logs'/('health_'+now().replace('.','_')+'.json'),h)
                    if h.get('can_submit') and h['state']=='IDLE':break
                    print('Waiting for worker',h,flush=True)
                    time.sleep(10)
                else:raise RuntimeError('Worker not ready')
            print(now(),index,j['candidate_id'],j['job_id'],flush=True)
            rec=single(r,j)
            records.append(rec)
            print('FAILED' if rec['failed'] else 'verified',j['candidate_id'],flush=True)
        client,h=connect(INV)
        ledger=client.get_experiment(r.name)
        rows=client.list_jobs(r.name)
        assert ledger['submitted_count']==30 and ledger['max_simulations']==30 and ledger['started_count']<=30
        check_ids(rows,jobs)
        (r/'returns').mkdir()
        write(r/'returns/ledger.json',ledger)
        write(r/'returns/jobs.json',rows)
        write(r/'returns/final_health.json',worker_check())
        write(r/'returns/verified.json',records)
        write(r/'returns/evidence.json',{p.relative_to(r).as_posix():sha(p) for p in s.rglob('*') if p.is_file() and p.suffix!='.lock'})
        seal_stage(r,'returns')
        print(ledger,flush=True)

