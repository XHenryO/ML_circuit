"""Read-only reconciliation for an already submitted batch. No CLI run or resubmit."""
from .common import *

def reconcile(r):
    from .bridge import validate_jobs
    from .spectre_import import checked
    for name in ('manifest','trajectories','checkpoints','preflight'):
        verify_stage(r,name)
    jobs=validate_jobs(r)
    sys.path.insert(0,str(CLI.parent))
    from spectre import connect
    client,h=connect(INV)
    ledger=client.get_experiment(r.name)
    ids=client.list_jobs(r.name)
    must(ledger['submitted_count']==ledger['started_count']==ledger['completed_count']==ledger['max_simulations']==30,'worker counts')
    must(len(ids)==30 and set(ids)=={j['job_id'] for j in jobs},'worker ID list')
    records=[]
    s=r/'spectre'
    for j in jobs:
        c=j['candidate_id']
        rec=read(s/'receipts'/(c+'.json'))
        assert rec['job_id']==j['job_id'] and rec['result']['status']=='SUCCEEDED'
        folder=r/rec['folder']
        for k,digest in rec['hashes'].items():check(folder/k,digest)
        result=checked(r,j,folder,s/'raw'/c)
        assert result.run_id==ledger['run_id'] and result.job_id==j['job_id']
        data=[json.loads(line)['data'] for line in (r/rec['log']).read_text('utf8').splitlines()]
        assert data[-1]==dict(returncode=0) and data[-2]==rec['result']
        assert any(e['state']=='ACCEPTED' for e in result.events)
        records.append(rec)
    final=worker_check()
    d=r/'returns'
    d.mkdir()
    for name,obj in [('ledger',ledger),('jobs',ids),('verified',records),('final_health',final),
            ('evidence',{p.relative_to(r).as_posix():sha(p) for p in s.rglob('*') if p.is_file() and p.suffix!='.lock'})]:
        write(d/(name+'.json'),obj)
    seal_stage(r,'returns')
    print(ledger,final)

