from .common import *
from ..e1b04b.paths import validate_plan,spectrum_table,spectrum_stats

def calibration(y,seed=CAL):
    must(seed==CAL,'calibration stream only')
    return a.calibrate(y,stream(CAL)[80:4176],8)

def plan(r):
    states=csv(r/'trajectories/optimization_trajectory.csv').set_index('candidate_uid',drop=False)
    with stage(r,'checkpoints') as d:
        jobs=[dict(j,source='historical_04B',parent_run_id=PARENT) for j in snapshots(R)]
        for c in NEW:
            row=states.loc[c].to_dict()
            params=vec(sample(row))
            if c=='A005_S015':assert params==read(r/'replay/A005_S015.json')
            p=d/'parameters'/(c+'.json')
            write(p,params)
            args=cli(['plan','--experiment',r.name,'--candidate',c,'--params',p])
            proc=subprocess.run(args,capture_output=True,text=True)
            write(d/'plans'/(c+'.json'),dict(utc=now(),args=args,status=proc.returncode,stdout=proc.stdout,stderr=proc.stderr))
            proc.check_returncode()
            obj=json.loads(proc.stdout)
            validate_plan(obj,r,row)
            jobs.append(dict(**identity(row),source='new_04C',parent_run_id=PARENT,job_id=obj['job_id'],
                parameters=params,deck_sha256=deck(params),fixed=[int(row['time']*8),row['gain'],row['bias']],
                duplicate=any(j['parameter_hash']==row['parameter_hash'] for j in jobs)))
        assert len({j['candidate_uid'] for j in jobs})==len({j['job_id'] for j in jobs})==46
        save([dict(**identity(j),source=j['source']) for j in jobs],d/'candidate_mapping.csv')
        save([dict(**identity(j),source=j['source'],**j['parameters'],duplicate=j['duplicate'],deck_sha256=j['deck_sha256']) for j in jobs],d/'checkpoint_parameters.csv')
        write(d/'checkpoint_manifest.json',dict(experiment_id=r.name,run_id=r.name,parent_run_id=PARENT,created=now(),
              trajectory_sha256=sha(r/'trajectories/checksums.sha256'),limit=16,jobs=jobs))
    print('Sealed 30 old and 16 new. Duplicate SI points',sum(j['duplicate'] for j in jobs))

