from .common import *
from ..e1b04b.paths import spectrum_table,spectrum_stats

def validate_plan(obj,r,row):
    key=dict(experiment_id=r.name,candidate_id=row['candidate_uid'],topology=T)
    uid=hashlib.sha256(json.dumps(key,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:32]
    assert obj==dict(**key,job_id=uid,action='plan',parameters=vec(sample(row)),parameter_hash=param_hash(sample(row)))

def plan(r):
    states=csv(r/'trajectories/optimization_trajectory.csv').set_index('candidate_uid',drop=False)
    hist={j['candidate_uid']:j for j in load_jobs(CR)}
    with stage(r,'checkpoints') as d:
        jobs=[]
        for c in MATRIX:
            row=states.loc[c].to_dict()
            params=vec(sample(row))
            assert legal(sample(row))
            sig=deck(params)
            if row['iteration']==0:
                prior=hist[c]
                assert params==prior['parameters'] and sig==prior['deck_sha256'] and row['parameter_hash']==prior['parameter_hash']
                jobs.append(prior)
                continue
            p=d/'parameters'/(c+'.json')
            write(p,params)
            args=['plan','--topology',T,'--experiment',r.name,'--candidate',c,'--params',p]
            results=[]
            for cmd in (cli(args),live_cli(args)):
                proc=subprocess.run(cmd,capture_output=True,text=True)
                proc.check_returncode()
                obj=json.loads(proc.stdout)
                validate_plan(obj,r,row)
                results.append(dict(utc=now(),args=cmd,status=proc.returncode,stdout=proc.stdout,stderr=proc.stderr))
            write(d/'plans'/(c+'.json'),results)
            matches=[q['job_id'] for q in [*hist.values(),*jobs] if q['parameters']==params and q['deck_sha256']==sig]
            jobs.append(dict(**identity(row),source='new_05',parent_run_id=CR.name,job_id=obj['job_id'],
                 parameters=params,deck_sha256=sig,fixed=hist[c]['fixed'],duplicate=bool(matches),identical_jobs=matches))
        assert len({j['candidate_uid'] for j in jobs})==len({j['job_id'] for j in jobs})==46
        save([dict(**identity(j),source=j['source'],design_run=r.name,reference_job=hist[j['candidate_uid']]['job_id'],
                   reference_hash=hist[j['candidate_uid']]['parameter_hash']) for j in jobs],d/'candidate_mapping.csv')
        save([dict(**identity(j),source=j['source'],**j['parameters'],duplicate=j['duplicate'],deck_sha256=j['deck_sha256']) for j in jobs],d/'checkpoint_parameters.csv')
        write(d/'checkpoint_manifest.json',dict(experiment_id=r.name,run_id=r.name,parent_run_id=CR.name,created=now(),
              trajectory_sha256=sha(r/'trajectories/checksums.sha256'),conditions=read(CV/'resolved_config.json')['conditions'],
              release=H['release'],limit=40,jobs=jobs))
    print('Frozen 6 old + 40 planned. Exact matches',sum(j['duplicate'] for j in jobs))

