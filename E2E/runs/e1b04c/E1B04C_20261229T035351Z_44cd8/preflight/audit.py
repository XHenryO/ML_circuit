from .common import *
from ..e1b04b.optimizer import optimize as historical
from ..e1b04b.paths import waveforms,signals
from ..e1b04b.spectre_import import checked,complete_op,meta_for
import importlib.metadata

def audit(r):
    with stage(r,'manifest') as d:
        health=worker_check()
        write(d/'initial_health.json',health)
        for p,h in zip((OLD,PRE,OLD/'A3_checks'),B['prior_sha']):
            check(p/'checksums.sha256',h)
            verify(p)
        release=read(RELEASE)
        for k,p in release['source'].items():check(INV/p,release['sha256'][k])
        sys.path.insert(0,str(CLI.parent))
        import ctle_protocol as proto
        from spectre import RELEASE as release_id
        assert proto.VERSION=='2.1.0' and proto.PROTOCOL==2 and release_id==sha(RELEASE)
        assert (INFRA/'configs/share.id').read_text().strip()==proto.SENTINEL
        assert list(proto.LIMITS)==ORDER and all(proto.LIMITS[x['field']]==(x['min'],x['max'],x.get('step')) for x in SPEC)
        assert read(V/'resolved_config.json')==dict(**B,parameters=SPEC,fixed=DES['fixed'],ports=DES['ports'],baseline=a.C['baseline'])
        anchors=csv(V/'initial_candidates.csv')
        assert anchors.sample_id.tolist()==B['anchors'] and anchors.slot.tolist()==list(range(1,7))
        assert anchors.difficulty.tolist()==['Regular']*4+['Difficult']*2
        anchors['parent_run_id']=PARENT
        anchors['parent_candidate_uid']=[cid(i,0) for i in anchors.slot]
        anchors['anchor_uid']=anchors.uid
        anchors['source_stage']=anchors.stage
        anchors['parameter_hash']=[param_hash(sample(q)) for q in anchors.to_dict('records')]
        save(anchors,d/'initial_candidates.csv')
        shutil.copyfile(V/'model_registry.json',d/'model_registry.json')
        shutil.copyfile(V/'experiment_manifest.json',d/'parent_run_manifest.json')
        shutil.copyfile(DOC/'protocol.md',d/'protocol.md')
        inputs={}
        for p in [CFG,DOC/'protocol.md',V/'checksums.sha256',R/'review_receipt.json',D2/T/'coefficients.json',
                RELEASE,*parent.SRC.glob('*.py'),*(ROOT/'src/e2e/e1b04a').glob('*.py'),*(ROOT/'src/e2e/physical').glob('*.py')]:
            inputs[p.relative_to(ROOT.parent).as_posix()]=sha(p)
        write(d/'inputs.json',inputs)
        write(d/'resolved_config.json',dict(**C,conditions=read(V/'resolved_config.json')))
        write(d/'environment.json',dict(platform=platform.platform(),python=sys.version,
              packages={k:importlib.metadata.version(k) for k in read(V/'environment.json')['packages']},
              skill_sha256=read(V/'environment.json')['skill_sha256'],protocol=proto.PROTOCOL,release=release_id,share_verified=True))
        streams={str(k):hash_stream(stream(k)) for k in [CAL,GRAD,*PAST,*TEST]}
        assert streams==read(V/'experiment_manifest.json')['streams']
        write(d/'experiment_manifest.json',dict(run_id=r.name,experiment_id=r.name,parent_run_id=PARENT,start=now(),
            head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            worktree=subprocess.check_output(['git','status','--short','--untracked-files=normal'],cwd=ROOT,text=True).splitlines(),
            generator=read(V/'experiment_manifest.json')['generator'],streams=streams,confirm=CONFIRM,
            coef=B['coef'],config_sha256=sha(CFG),inputs_sha256=sha(d/'inputs.json')))
        print('worker ready',ready(health),'model',sha(D2/T/'coefficients.json'))

def replay(r):
    with stage(r,'replay') as d:
        # Recompute in a private scratch tree, then compare exact float64 and discrete decisions.
        scratch=d/'reconstruction'
        (scratch/'manifest').mkdir(parents=True)
        shutil.copyfile(V/'initial_candidates.csv',scratch/'manifest/initial_candidates.csv')
        historical(scratch)
        def pair(name):
            left=csv(V/(name+'.csv'))
            right=csv(scratch/'trajectories'/(name+'.csv'))
            cols=[k for k in left.columns if k not in ('run_id','experiment_id')]
            pd.testing.assert_frame_equal(left[cols],right[cols],check_exact=True)
            return left,right
        prev,now_=pair('optimization_trajectory')
        g,h=pair('gradient_history')
        pair('parameter_history')
        pair('optimization_attempts')
        pair('gradient_validation')
        log=[]
        for k,x in prev.iterrows():
            y=now_.loc[k]
            assert param_hash(sample(x))==x.parameter_hash
            idx=g.candidate_uid==x.candidate_uid
            log.append(dict(candidate_uid=x.candidate_uid,slot=x.slot,iteration=x.iteration,parameter_hash=x.parameter_hash,
                parameter_max=max(abs(sample(x)-sample(y))),loss_abs=abs(x.train_mse-y.train_mse),
                gradient_max=max(abs(g.loc[idx,'grad_z']-h.loc[idx,'grad_z'])),alpha_diff=abs(x.accepted_alpha-y.accepted_alpha),
                backtrack_diff=x.backtracks-y.backtracks,attempts_diff=x.attempts-y.attempts,decisions_equal=True))
        save(log,d/'continuation_check.csv')
        special=prev.set_index('candidate_uid').loc['A005_S015']
        assert special.parameter_hash=='a7e247add5d9c49b2ecf6bc4474e25f44c44251f4f39b31682dd2d1d0c5eb703'
        write(d/'A005_S015.json',vec(sample(special)))
        records=[];settings={};obs=[]
        table=prev.set_index('candidate_uid')
        manifest=csv(V/'spectre_job_manifest.csv').set_index('candidate_uid',verify_integrity=True)
        with np.load(V/'spectre_ac_response.npz') as z:
            for j in snapshots(R):
                c=j['candidate_uid']
                q=table.loc[c]
                s=manifest.loc[c]
                assert s.anchor_uid==j['anchor_uid']==q.anchor_uid and s.job_id==j['job_id']
                assert j['parameters']==vec(sample(q)) and j['parameter_hash']==q.parameter_hash==s.parameter_hash
                assert deck(j['parameters'])==s.deck_sha256==j['deck_sha256']
                assert j['fixed']==[int(q.time*8),q.gain,q.bias]
                raw=R/'spectre/raw'/c
                res=checked(R,j,R/s.folder,raw)
                complete_op(j,res,raw)
                k=z['candidate_uid'].tolist().index(c)
                assert z['job_id'][k]==s.job_id
                np.testing.assert_array_equal(z['H_real'][k]+1j*z['H_imag'][k],res.H_complex)
                x=sample(j['parameters'])
                for path,w in [('P1',waveforms(x=x)),('P2',waveforms(h=a.frequency(x,FREQ)[0])),('P3',waveforms(h=res.H_complex))]:
                    records.extend(signals(meta_for(j),path,w,TEST))
                    if path=='P3':
                        if not q.iteration:settings[q.slot]=a.calibrate(w(CAL),stream(CAL)[80:4176],8)
                        fit=settings[q.slot]
                        meta=dict(meta_for(j),time=fit[0]/8,gain=fit[1],bias=fit[2])
                        obs.extend(dict(x,mode='F_AC0') for x in signals(meta,path,w,TEST) if x['mode']=='F')
        cols=['candidate_uid','path','mode','seed']
        ref=pd.concat([csv(V/'per_seed_metrics.csv'),csv(V/'checkpoint_prediction_metrics.csv')])
        ref=ref.set_index(cols,verify_integrity=True).sort_index()
        current=pd.DataFrame(records).set_index(cols,verify_integrity=True).sort_index()
        assert len(current)==540 and current.index.equals(ref.index)
        delta=(current[a.NAMES]-ref[a.NAMES]).abs()
        assert delta.to_numpy().max()<1e-11
        save(delta.reset_index(),d/'history_differences.csv')
        save(pd.concat([pd.DataFrame(records).query("path=='P3'"),pd.DataFrame(obs)]).groupby(
            ['slot','iteration','mode'],as_index=False)[['time','gain','bias','mse','ber','isi','eh','ew']].mean(),d/'receiver_history.csv')
        write(d/'ac0.json',{str(k):v for k,v in settings.items()})
        print('Exact states',len(log),'old metrics',len(delta),'max',delta.max().max())
        print(csv(d/'receiver_history.csv').query('iteration==20 and slot>=4')[['slot','mode','time','mse']])

