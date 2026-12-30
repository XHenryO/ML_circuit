"""Sealed offline plan. The sole submit path is simulate with explicit opt-in."""
from .common import *
from .ingest import client,load,match,paths
from .audit import render,selection
from contextlib import contextmanager

def offline(args):
    need(args[0] in ('plan','check'),'read-only CLI')
    p=subprocess.run(cmd(args),capture_output=True,text=True,timeout=60)
    need(p.returncode==0,p.stdout+p.stderr)
    return json.loads(p.stdout)

def ready(h):
    env=h['environment']
    need(h['version']==F['worker'] and h['code_sha256']==F['release'] and h['protocol_version']==2,'worker version')
    need(h['online'] and h['can_submit'] and h['state']=='IDLE' and not h['current_job'] and
         h['queue_length']==h['unresolved']==0 and min(h[k+'_free_mib'] for k in ['share','local','tmp'])>=2048,'busy or disk')
    need(T in env['supported_topologies'] and env['backend']=='spectre' and all(env[k] for k in
         ['ready','templates_verified','spectre','ocean','pdk_readable']),'environment')

def request(j):
    return {k:j[k] for k in ('experiment_id','candidate_id','topology','job_id','parameter_hash','parameters')}

def validate(r,items,folder):
    original=[x for x in records(r) if not x['base']]
    need(len(items)==len(original)==16 and len({x['job_id'] for x in items})==16,'plan count')
    for j,x in zip(items,original,strict=True):
        uid=x['candidate_uid']
        key=dict(experiment_id=r.name,candidate_id=uid,topology=T)
        jid=hashlib.sha256(json.dumps(key,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:32]
        p=read(folder/'parameters'/(uid+'.json'))
        need(p==vec(params(x)) and request(j)==dict(**key,job_id=jid,parameters=p,parameter_hash=x['candidate']),'identity')
        need(param_hash(params(j))==j['parameter_hash']!=x['parent_parameter_hash'] and
             j['deck_sha256']==render(p)[1] and not j['base'] and code_id(j)==uid,'deck or origin')
        need(jid not in {v['parent_job_id'] for v in original},'historical job')
    return items

def plan(r,d):
    need(len(get(r/'regress','baseline_regression'))==64 and get(r/'regress','baseline_regression').status.eq('PASS').all(),'regression gate')
    need(selection()==records(r),'selector changed')
    out=d/'parameters';out.mkdir()
    items=[];dry=[]
    for x in records(r):
        if x['base']:continue
        p=out/(x['candidate_uid']+'.json')
        write(p,vec(params(x)))
        y=offline(['plan','--topology',T,'--experiment',r.name,'--candidate',x['candidate_uid'],'--params',p])
        need(y.pop('action')=='plan','plan')
        j=dict(x,**y,run_id=r.name,code_sha256=F['release'],worker_version=F['worker'],source='new_02A')
        items.append(j)
        dry.append(dict(candidate_uid=x['candidate_uid'],job_id=j['job_id'],parameter_hash=y['parameter_hash'],
            deck_sha256=j['deck_sha256'],cli='E1-INFRA-08 plan',limit=16,submitted=False,readback=True))
    validate(r,items,d)
    write(d/'jobs.json',items);dump(d,'dry_run',dry)
    h=offline(['check']);write(d/'health.json',h);ready(h)
    print('Dry run 16/16. Submitted 0. Worker',h['version'],h['state'])

def event(r,**kw):
    with (r/'spectre/events.jsonl').open('a',encoding='utf8') as f:
        print(json.dumps(dict(at=now(),**kw),ensure_ascii=False,default=str),file=f,flush=True)

def outcome(r,j):
    folder,_=paths(r,j)
    if not folder.exists():
        return 'INTENT' if (JOURNAL/(j['job_id']+'.json')).exists() else 'PENDING'
    verify(folder)
    rc=read(receipt_path(folder))
    if rc['status'] in ['FAILED','CANCELLED']:
        for k in ('job_id','candidate_id','experiment_id','parameter_hash','parameters','topology'):need(rc[k]==j[k],k)
        return rc['status']
    return 'VALID' if load(r,j)[-1]['physical_valid'] else 'OP_INVALID'

def status(r):
    total=[]
    for j in jobs(r):
        state=outcome(r,j)
        print(j['candidate_uid'],j['job_id'],state)
        total.append(state)
    ok=sum(t in ('VALID','OP_INVALID') for t in total)
    print(f'ACCEPTED EXPORTS {ok}/16 | PHYSICAL VALID {total.count("VALID")}/16 | FAILED {total.count("FAILED")+total.count("CANCELLED")}')
    return total

@contextmanager
def exclusive(r):
    import msvcrt
    with (r/'execution.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        yield

def ledger(c,sm,r,ids):
    try:e=c.get_experiment(r.name)
    except sm.ServiceError as exc:
        if exc.reason!='UNKNOWN_EXPERIMENT':raise
        return set(),None
    entries=set(c.list_jobs(r.name))
    need(e['topology']==T and e['experiment_id']==r.name and e['max_simulations']==16 and
         e['submitted_count']==len(entries) and entries<=ids and e['started_count']<=16 and
         not e['unresolved_count'],'foreign ledger or unresolved job')
    return entries,e['run_id']

def dispatch(c,sm,r,j,ids):
    jid=j['job_id']
    seen,run=ledger(c,sm,r,ids)
    folder,_=paths(r,j)
    if folder.exists():
        need(jid in seen and read(receipt_path(folder))['run_id']==run,'local / worker conflict')
        return outcome(r,j)
    if jid not in seen:
        need(not (c.journal/(jid+'.json')).exists(),'intent exists but absent in ledger. Stop and reconcile '+jid)
        if not seen:ready(offline(['check']))
        event(r,job_id=jid,action='prepare')
        sm.submit_once(c,request(j),16)
    rc=c.wait(jid,timeout=1650)
    seen,run=ledger(c,sm,r,ids)
    need(jid in seen and rc['run_id']==run and all(rc[k]==v for k,v in request(j).items()),'worker identity')
    event(r,job_id=jid,worker_run_id=run,status=rc['status'])
    tmp=folder.parent/('part_'+uuid.uuid4().hex[:10])
    if rc['status']=='SUCCEEDED':
        match(j,rc)
        try:res=c.get_result(jid)
        except sm.ServiceError as exc:
            if exc.reason!='RETURN_INTEGRITY':raise
            res=c.recover(jid)
        sm.save_result(c,res,tmp)
        load(r,j,tmp)
    elif rc['status'] in ['FAILED','CANCELLED']:
        tmp.mkdir();write(tmp/'job_receipt.json',rc)
    else:raise RuntimeError('unresolved '+jid)
    seal(tmp);verify(tmp);tmp.rename(folder)
    return outcome(r,j)

def simulate(r,execute):
    need(execute is True,'requires explicit --execute')
    items=validate(r,jobs(r),r/'plan')
    need(selection()==records(r),'pinned candidates changed')
    need((r/'preflight/checksums.sha256').is_file(),'preflight required')
    with exclusive(r):
        (r/'spectre/results').mkdir(parents=True,exist_ok=True)
        limit=r.parent/'batch_owner.txt'
        if not limit.exists():
            with limit.open('x') as f:f.write(r.name)
        need(limit.read_text()==r.name,'another run owns this 16-job allocation')
        client()
        sys.path.insert(0,str(LIVE/'scripts'))
        import spectre_multi as sm
        need(Path(sm.__file__).resolve()==CLI,'wrong bridge')
        c,h=sm.connect(INV)
        ids={j['job_id'] for j in items}
        seen,_=ledger(c,sm,r,ids)
        for j in items:
            if paths(r,j)[0].exists() or (c.journal/(j['job_id']+'.json')).exists():
                need(j['job_id'] in seen,'unresolved local evidence '+j['job_id'])
        for i,j in enumerate(items,1):
            state=dispatch(c,sm,r,j,ids)
            print(f"{i}/16",j['candidate_uid'],j['job_id'],state,flush=True)
            event(r,job_id=j['job_id'],local=state)
        need(ledger(c,sm,r,ids)[0]==ids,'incomplete')
        status(r)

