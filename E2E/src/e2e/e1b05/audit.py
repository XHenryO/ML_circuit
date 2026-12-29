from .common import *
from .ingest import checked,complete_op
from .receiver import evaluate,choose,verify_ls,derivative,differences
from ..e1b04c.evaluation import waveform
from ..e1b04c.recompute import run
import importlib.metadata as packages

def audit(r):
    verify(CV)
    for rec in read(CR/'review_receipt.json')['files']:check(CV/rec['path'],rec['sha256'])
    for row in csv(CV/'FILES.csv').itertuples():
        check(CV/row.path,row.sha256)
        assert (CV/row.path).stat().st_size==row.size
    for name in STAGES:verify_stage(CR,name)
    for home in [CR,R]:
        for k,h in read(home/'returns/evidence.json').items():check(home/k,h)
    for k,h in read(CV/'inputs.json').items():check(ROOT.parent/k,h)
    for row in csv(CV/'source_manifest.csv').itertuples():check(ROOT/row.path,row.sha256)
    assert all(read(CV/'resolved_config.json')[k]==v for k,v in C.items())
    live=read(CURRENT)
    for k,p in live['source'].items():
        check(INV/p,live['sha256'][k])
        if k.startswith('templates/'):assert live['sha256'][k]==read(RELEASE)['sha256'][k]
    assert len(load_jobs(CR))==46 and set(MATRIX)=={j['candidate_id'] for j in load_jobs(CR)}
    state=csv(CV/'optimization_trajectory.csv').set_index('candidate_uid')
    original=csv(CV/'initial_candidates.csv')
    assert original.sample_id.tolist()==B['anchors'] and len(state)==306
    assert len(csv(CV/'gradient_history.csv'))==2142 and len(csv(CV/'optimization_attempts.csv'))==state.attempts.sum()
    index={j['candidate_uid']:j for j in snapshots(R)}
    for j in load_jobs(CR):
        c=j['candidate_uid']
        assert vec(sample(state.loc[c]))==j['parameters'] and j['fixed'][1]<0
        assert deck(j['parameters'])==j['deck_sha256'] and param_hash(sample(j['parameters']))==j['parameter_hash']
        if c in index:assert all(index[c][k]==j[k] for k in ['job_id','parameter_hash','slot','iteration','deck_sha256'])
    for row in original.to_dict('records'):
        x=sample(row)
        assert legal(x) and vec(x)==index[cid(row['slot'],0)]['parameters']
        np.testing.assert_allclose(a.fit_base(x),index[cid(row['slot'],0)]['fixed'],atol=1e-13,rtol=1e-13)
    old=read(CV/'experiment_manifest.json')
    for seed,h in old['streams'].items():assert hash_stream(a.sequence(int(seed),int(int(seed)!=CAL)))==h
    with stage(r,'manifest') as d:
        paths=[CFG,DOC/'protocol.md',CV/'checksums.sha256',CR/'review_receipt.json',D2/T/'coefficients.json',
               RELEASE,CURRENT,MULTI,LIVE/'client/spectre_client.py',*map(lambda k:INV/k,live['source'].values()),
               *[SKILL/k for k in ['SKILL.md','scripts/spectre.py','scripts/ctle_protocol.py','scripts/spectre_client.py','configs/release.json']],
               *(CV/k for k in ('FILES.csv','initial_candidates.csv','optimization_trajectory.csv','resolved_config.json','experiment_manifest.json','receiver_settings.csv','spectre_frequency.csv','communication_metrics.csv')),
               *(ROOT.parent/k for k in read(CV/'inputs.json'))]
        hashes={p.relative_to(ROOT.parent).as_posix():sha(p) for p in paths if p.is_relative_to(ROOT.parent)}
        write(d/'skill_hashes.json',{p.relative_to(SKILL).as_posix():sha(p) for p in paths if p.is_relative_to(SKILL)})
        write(d/'inputs.json',hashes)
        write(d/'parent_run_manifest.json',dict(run_id=CR.name,review=H['review_sha'],receipt=H['receipt_sha'],parent=PARENT,
            historical_skill=read(CV/'environment.json')['skill_sha256'],historical_path=str(ARCHIVE.relative_to(INV)),
            stages={k:sha(CR/k/'checksums.sha256') for k in STAGES}))
        write(d/'resolved_config.json',dict(H,conditions=read(CV/'resolved_config.json')['conditions']))
        shutil.copyfile(CV/'initial_candidates.csv',d/'initial_candidates.csv')
        write(d/'experiment_manifest.json',dict(run_id=r.name,experiment_id=r.name,parent_run_id=CR.name,start=now(),
            head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            generator=old['generator'],streams=old['streams'],registered=COHORTS,config_sha256=sha(CFG),inputs=sha(d/'inputs.json')))
        write(d/'environment.json',dict(platform=platform.platform(),python=sys.version,packages={k:packages.version(k)
             for k in ['torch','numpy','scipy','numba','pandas','matplotlib','pytest','markdown']},installed='2.3.0',
             installed_check='DEPLOYED_RELEASE_MISMATCH',worker=live['version'],protocol=2,release=sha(CURRENT)))
        (d/'input_audit.md').write_text(f"""# 前置核验

04C {CR.name} 的 checksums.sha256 和 review_receipt.json 分别为 {H['review_sha']}、{H['receipt_sha']}，与指定值逐字节相符。已核 FILES、原收据、所有阶段、历史来源、04B 对应参数和作业索引、六个起点、模型注册表、原始回传及随机流。反相端口由原始低频 H 和负增益共同确认。模型、SI 范围和步长列于 resolved_config.json。

历史客户端已升级。04C 输入按 infra/handoff/ctle-spectre 同摘要副本核验。本次安装版 2.3.0 执行离线规划，配套 2.4.0 执行发布校验与仿真。两代 Worker 的 CTLE-IND 三份模板摘要一致。协议均为 2。未替换任何安装。""",'utf8')
    print('P0 parent + release verified',flush=True)

def replay(r):
    with stage(r,'replay') as d:
        q=run(CV,R/'spectre/raw',CR/'spectre/raw')
        save(q,d/'historical_recheck.csv')
        data={k:a.sequence(k,int(k!=CAL)) for k in [CAL,*TEST,*CONFIRM]}
        logs=[];checks=[]
        history=csv(CV/'communication_metrics.csv')
        for j in load_jobs(CR):
            home=origin(j,r)
            rec=next(x for x in read(home/'returns/verified.json') if x['job_id']==j['job_id'])
            raw=home/'spectre/raw'/j['candidate_id']
            res=checked(home,j,home/rec['folder'],raw)
            assert complete_op(j,res,raw)[1]['numeric_op_pass']
            for path,w in [('P1',waveform(data,x=sample(j['parameters']))),('P3',waveform(data,h=res.H_complex))]:
                y=w(CAL)
                fit=choose(y)
                diff=verify_ls(y,fit)
                d0=fit['d']
                for cohort,seeds in list(COHORTS.items())[:2]:
                    target=history[(history.candidate_uid==j['candidate_id'])&(history.path==path)&(history.cohort==cohort)]
                    old=[j['fixed'],a.calibrate(y,a.target(CAL),8),read(CR/'replay/ac0.json')[str(j['slot'])]]
                    def losses(y,k):
                        return [np.mean((a.sampled(y,(i,))*g+b-data[k][80:16464])**2) for i,g,b in old+[(d0,fit['gain'],0)]]
                    m=np.mean([losses(w(k),k) for k in seeds],axis=0)
                    err=max(abs(m[:3]-target.set_index('mode').loc[['F','R','F_AC0'],'mse'].values))
                    assert err<1e-10
                    logs.append(dict(**identity(j),cohort=cohort,path=path,**fit,mse=m[3],historical_diff=err,ls_diff=diff))
        save(logs,d/'historical_tg.csv')
        f=pd.DataFrame(logs).query("path=='P3' and cohort=='test' and (iteration==50 or iteration==15)").sort_values(['iteration','slot'])
        print(f[['candidate_uid','mse']].to_string(index=False),flush=True)
        # Approximate historical audit references only. Never read by optimizer.
        np.testing.assert_allclose(f.mse,[.282682,.023407,.100674,.012254,.008125,.297078,.008460],atol=2e-6,rtol=0)
        for row in csv(CV/'initial_candidates.csv').to_dict('records'):
            x=sample(row);rec=evaluate(x)
            g,e=derivative(x,rec)
            checks.extend(dict(slot=row['slot'],**e,**v) for v in differences(x,g,rec['d']))
        save(checks,d/'initial_gradient.csv')
        assert all(x['passed'] for x in checks)

