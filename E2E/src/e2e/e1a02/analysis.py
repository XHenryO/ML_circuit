"""Paired comparisons only after the two candidate sets are immutable."""
from .common import *
from .dynamic import calibrate,track,synchronize,score,W,interpolate,metrics

DYN=['00_baseline','04_endpoints','04_006','04_others']
KEY=['cohort','slot','iteration']
def paired(ref,fit,ok=True):
    delta=np.asarray(ref)-np.asarray(fit)
    assert delta.shape==(8,) and np.isfinite(delta).all()
    mean=delta.mean();tol=margin(np.mean(ref))
    half=stats.t.ppf(.975,7)*delta.std(ddof=1)/np.sqrt(8)
    return dict(delta_mse=mean,ci_low=mean-half,ci_high=mean+half,epsilon=tol,verdict=tag(mean,tol,half) if ok else 'failed')

def audit(g,keys,dset):
    pieces=[]
    for name in keys:
        x=g[name].values
        assert len(x)==4 and np.isfinite(x).all()
        q,m,p=np.percentile(x,[25,50,75]);iq=p-q;mad=np.median(abs(x-m))
        z=.67448975*(x-m)/mad if mad else np.where(x==m,0,np.nan)
        flag=(x<q-1.5*iq)|(x>p+1.5*iq)
        mask=flag|(abs(z)>3.5)
        pieces.append(pd.DataFrame(dict(cohort=dset,metric=name,slot=g.slot.values,value=x,minimum=min(x),
            maximum=max(x),median=m,mean=x.mean(),q1=q,q3=p,iqr=iq,mad=mad,robust_z=z,iqr_flag=flag,
            mad_flag=abs(z)>3.5,flag=mask,square_fraction=x**2/(x@x) if x@x else np.zeros_like(x),
            loo_mean=(x.sum()-x)/3,loo_change=(x.sum()-x)/3-x.mean(),unflagged_mean=x[~mask].mean())))
    return pd.concat(pieces)

def group(g,name):
    return dict(cohort=g.cohort.iloc[0],group=name,n=len(g),members='|'.join('%03d'%i for i in g.slot),
        initial=g.initial.mean(),final=g.final.mean(),free=g.free.mean(),delta=g.delta_mse.mean(),
        mean_pct=g.improvement_pct.mean(),pooled_pct=100*(1-g.final.mean()/g.initial.mean()),
        median_pct=g.improvement_pct.median(),route2=g.route2.mean(),advantage_mean_pct=g.advantage_pct.mean(),
        advantage_pooled_pct=100*(1-g.final.mean()/g.route2.mean()))
def receiver(r,d):
    t,y,f=[pd.concat([get(r/k,n) for k in DYN],ignore_index=True) for n in ['receiver_metrics','paired_draws','r2_failures']]
    assert len(t)==50 and not t.duplicated(KEY).any() and len(y)==400 and not y.duplicated(KEY+['rep']).any()
    assert t.path.eq('P2').all() and t.total_bits.eq(6291456).all() and t.runs.eq(192).all()
    m=get(r/'03_freeze','matrix').query("stage!='budget_only'")
    chk=t.merge(m[['slot','iteration','parameter_hash','stage']],validate='many_to_one')
    assert len(chk)==50 and t.mse.notna().all()
    # Rebuild group-level counts and paired observations directly from raw trials.
    for u in m.itertuples():
        raw=get(r/u.stage/'trials',f'{u.slot:03}_{u.iteration:02}')
        for name,sub in raw.groupby('cohort'):
            assert set(sub.seed)==set(P[name]) and set(sub.initial)==set(conf['phases'])
            for rep,part in [(-1,sub),*sub.groupby('rep')]:
                q=t if rep==-1 else y[y.rep==rep]
                row=q[(q.cohort==name)&(q.slot==u.slot)&(q.iteration==u.iteration)].iloc[0]
                s=metrics(part)
                np.testing.assert_allclose(row[list(s)].astype(float),list(s.values()),atol=1e-12,rtol=1e-13)
    base=t.query('iteration==0').set_index(['cohort','slot']).mse
    t['improvement_pct']=[100*(1-z.mse/base.loc[z.cohort,z.slot]) if z.slot else np.nan for z in t.itertuples()]
    t['cal_noise']=t.gain**2*PN*t.noise_gain
    for n,g in zip(['receiver_metrics','paired_draws','r2_failures'],[t,y,f]):dump(d,n,g)
    return t,y

def comparison_inputs(r,d,t):
    verify(OTHER);r2.check_core(ROUTE)
    rec=read(OTHER/'experiment_manifest.json')
    assert rec['run_id']==Q['route2'] and rec['config']==P
    tests=[]
    def mark(name,evidence):tests.append(dict(run_id=ROUTE.name,test=name,passed=True,evidence=evidence))
    mark('config',sha(OTHER/'experiment_manifest.json'))
    for stage in ['prepare','train','ends','middle','analysis','report']:
        r2.locked(ROUTE,stage);mark(stage,sha(ROUTE/stage/'checksums.sha256'))
    for row in get(OTHER,'source_manifest').itertuples():check(ROOT/row.path,row.sha256)
    mark('pinned_sources',sha(OTHER/'source_manifest.csv'))
    for n in ['model.json','bounds.json','controller.json','streams.csv','initial_candidates.csv','manifest.json','checksums.sha256']:
        h=sha(SHARED/n);check(OTHER/(('shared_' if n in ['manifest.json','checksums.sha256'] else '')+n),h);mark(n,h)
    validate_input()
    np.testing.assert_array_equal(FREQ,np.load(SHARED/'frequency.npy'))
    mark('axis_1201',digest(FREQ));mark('Model_C_V2',read(r/'00_preflight/model_identity.json')['sha256'])
    mark('actual_symbols_white_all_streams',Q['dataset_sha'])
    for n in ('SNR20_P2_noise_window','P2_spline_once','strict_dynamic_R2','capture8192_steady16384','legal_grid_W_L'):
        mark(n,'shared pinned implementation + per-trial regression')
    other=get(OTHER,'receiver_metrics').query("route=='C' and iteration in [0,50]").copy()
    draws=get(OTHER,'paired_draws').query("route=='C' and iteration in [0,50]").copy()
    traj=get(OTHER,'optimization_trajectory')
    assert len(other)==16 and len(draws)==128 and len(traj)==204
    for i,g in traj.groupby('slot'):
        assert list(g.iteration)==list(range(51)) and g.method.eq('C').all()
        assert list(g.incoming_hash[1:])==list(g.parameter_hash[:-1])
        np.testing.assert_array_equal(params(g.iloc[0]),params(startpoints().loc[i]))
        for it in (0,50):
            s=g.iloc[it];x=params(s)
            assert legal(x) and param_hash(x)==s.parameter_hash and other.query('slot==@i and iteration==@it').parameter_hash.eq(s.parameter_hash).all()
            raw=get(ROUTE/'ends/trials',f'C_{i:03}_{it:02}')
            kk=['cohort','seed','rep','initial']
            curr=get(r/('00_baseline' if not it else '04_endpoints')/'trials',f'{i:03}_{it:02}')
            assert len(raw)==384 and raw[kk].equals(curr[kk])
            if not it:
                pd.testing.assert_frame_equal(raw,curr[raw.columns],check_exact=True)
            for (name,rep),part in raw.groupby(['cohort','rep']):
                z=draws.query('slot==@i and iteration==@it and cohort==@name and rep==@rep').iloc[0]
                assert len(part)==24 and part.bit_errors.sum()==z.bit_errors and abs(z.mse-part.mse.mean())<1e-13
            for name,part in raw.groupby('cohort'):
                z=other.query('slot==@i and iteration==@it and cohort==@name').iloc[0]
                assert part.total_bits.sum()==z.total_bits==6291456 and part.lock.sum()==z.success
                assert abs(part.mse.mean()-z.mse)<1e-13 and part.bit_errors.sum()==z.bit_errors
                if not it:assert z.mse==t.query('slot==@i and iteration==0 and cohort==@name').iloc[0].mse
            mark(f'slot{i}_step{it}_384',s.parameter_hash)
    dump(d,'route_comparison_validation',tests)
    dump(d,'route2_endpoints',other);dump(d,'route2_paired',draws)
    return other,draws,traj

def eye5(other,d):
    # The other pilot stored only 004/006 eyes. One prescribed replay, no model update.
    z=other.query("cohort=='test' and slot==5 and iteration==50").iloc[0]
    h,fit=calibrate(a.pair(params(z)));c,b,_=sig.spectra(N,(FREQ,h))
    _,s,w=shared().stream(68011)
    wave=fit['gain']*(sig.signal(s,c)+sig.noise(w[0],b)*sigmas('20'))
    trace=track(wave,CAP+STEADY+48,0.,0,conf['kp'],conf['ki'])
    _,delta,data=synchronize(trace,s,CAP,STEADY,1.,fit['ag_delay'])
    met=score(wave,s,delta,data,CAP,STEADY,W,True)
    from .dynamic import add_stats
    old=get(ROUTE/'ends/trials','C_005_50').iloc[0]
    assert (old.seed,old.rep,old.initial)==(68011,0,0) and abs(old.mse-add_stats(met)['mse'])<1e-13
    idx=CAP+np.arange(1024)
    samp=interpolate(wave,(80+idx[:,None]+delta[idx,None]+np.arange(-32,33)/32).ravel()).reshape(-1,65)
    np.testing.assert_allclose(samp[:,32],data[idx],rtol=0,atol=1e-7)
    dump(d,'test_C_005_50',pd.DataFrame(dict(seed=68011,rep=0,initial=0.,ui=idx,**{f'v{i}':samp[:,i] for i in range(65)})))


def cost(r,d,traj,g):
    logs=[read(location(r,k)/'runtime.json') for k in ['01_free_equalizer','003','004','005','006']]
    a=pd.DataFrame(logs);a['rejected']=a.steps-a.accepted;a['backtracks']=a.trials-a.steps
    a['amortized_s']=a.optimization_s+a.optimization_s.iloc[0]/4
    a.loc[0,'amortized_s']=a.optimization_s.iloc[0]/4
    n=int(traj.attempts.sum())
    other=dict(stage='direct_total',slot=0,steps=200,accepted=traj.accepted.sum(),trials=n,
        forward=n+404,backward=200,root_searches=n+204,alignments=0,optimization_s=read(ROUTE/'train/time.json')['seconds'],
        rejected=200-traj.accepted.sum(),backtracks=traj.backtracks.sum())
    dump(d,'optimization_summary',pd.concat([a,pd.DataFrame([other])]))
    f=get(r/'01_free_equalizer','free_equalizer_trajectory')
    rows=[dict(slot=0,reason=k,count=n) for k,n in f.iloc[1:].reason.value_counts().items()]
    edges=[]
    for i,h in g.query('iteration>0').groupby('slot'):
        rows.extend(dict(slot=i,reason=k,count=n) for k,n in h.reason.value_counts().items())
        edges.append(dict(slot=i,boundary_steps=h.boundary.sum(),final=h.edges.iloc[-1],projection=h.projected.sum(),
          delay_limit=h.delay_boundary.sum(),both_wl_static=h.wl_static.sum(),zero_grad=(h.grad_norm==0).sum(),
          tiny_grad=(h.grad_norm<C['small']).sum(),zero_step=(h.step_norm==0).sum(),
          boundary_stall=((h.step_norm==0)&h.boundary).sum(),max_consecutive_rejections=h.consecutive_rejections.max(),
          w_static=h.move_w_finger_m.eq(0).sum(),l_static=h.move_l_m.eq(0).sum()))
    dump(d,'boundary_summary',edges);dump(d,'rejection_summary',rows)
    stages=[dict(route='R1',stage=k,seconds=read(r/(k+'.json'))['seconds']) for k in STAGES[:13]]
    stages.extend(dict(route='R2',stage=z.stage,seconds=z.seconds) for z in get(OTHER,'runtime_summary').itertuples())
    dump(d,'runtime_summary',stages)

def run(r,d,k):
    t,y=receiver(r,d)
    g=get(r/'03_freeze','inverse_fit_metrics')
    assert g.max_pole_rad_s.lt(0).all() and g.target_hash.nunique()==1
    initial=get(r/'00_preflight','initial_candidates').set_index('slot')
    points=[]
    for i,h in g.groupby('slot'):
        old=initial.loc[i];final=h.iloc[-1];x=params(old);z=params(final)
        np.testing.assert_array_equal(x,params(h.iloc[0]))
        points.append(dict(slot=i,sample_id=old.sample_id,initial_hash=old.parameter_hash,final_hash=final.parameter_hash,
            **vrow('initial_',x),**vec(z),**vrow('change_',z-x),**vrow('absolute_',abs(z-x)),**vrow('relative_pct_',100*(z/x-1)),
            edges=final.edges,history_power_mW=old.power_mW,history_op_ok=old.op_ok,history_upper_mV=old.upper_mV,
            new_power='unverified',new_op='unverified',nonlinearity='unverified',device_noise='unverified'))
    dump(d,'inverse_initial_final_parameters',points)
    other,b,traj=comparison_inputs(r,d,t)
    def draw(data,name,i,it):
        u=data.query("slot==@i and cohort==@name and iteration==@it").sort_values('rep')
        assert list(u.rep)==list(range(8)) and u.runs.eq(24).all()
        return u.mse.values
    imp=[];versus=[];sens=[];groups=[];omit=[];trends=[];changes=[]
    for name in ['test','confirm']:
        z=t[t.cohort==name].set_index(['slot','iteration']);ff=z.loc[0,20]
        for i in SLOTS:
            p=z.loc[i,0];q=z.loc[i,50];ref=other.query("cohort==@name and slot==@i and iteration==50").iloc[0]
            h=g[g.slot==i].set_index('iteration')
            u=draw(y,name,i,50);v=draw(y,name,i,0);w=draw(b,name,i,50)
            diff=p.mse-q.mse;de=p.mse-ff.mse
            assert abs(w.mean()-ref.mse)<1e-12
            pair=paired(v,u,p.success==q.success==192)
            adv=100*(1-q.mse/ref.mse)
            imp.append(dict(cohort=name,slot=i,initial=p.mse,free=ff.mse,final=q.mse,improvement_pct=100*diff/p.mse,
                gap=q.mse-ff.mse,relative_gap_pct=100*(q.mse/ff.mse-1),retention_pct=100*diff/de if de>margin(p.mse) else np.nan,
                route2=ref.mse,advantage_pct=adv,start_nrmse=h.loc[0].weighted_nrmse,nrmse=h.loc[50].weighted_nrmse,
                ber=q.ber,bit_errors=q.bit_errors,eye_height=q.eye_height,eye_width=q.eye_width,success=q.success,**pair))
            versus.append(dict(cohort=name,slot=i,route1=q.mse,route2=ref.mse,advantage_pct=adv,
                **{a+'_'+k:m[k] for a,m in [('r1',q),('r2',ref)] for k in ['parameter_hash','gain','jitter','eye_height','eye_width','ber','bit_errors','success']},
                **paired(w,u,q.success==ref.success==192)))
            a1=h.loc[CP].fit_loss.values;l=z.loc[i].loc[CP].mse.values
            trends.append(dict(cohort=name,slot=i,n=6,rho=stats.spearmanr(a1,l).statistic,
                direction_agreement=np.mean(np.sign(np.diff(a1))==np.sign(np.diff(l)))))
            for j,it in enumerate(CP[1:]):
                changes.append(dict(cohort=name,slot=i,prev=CP[j],iteration=it,loss_drop=a1[j]-a1[j+1],
                  **paired(draw(y,name,i,CP[j]),draw(y,name,i,it),z.loc[i,CP[j]].success==z.loc[i,it].success==192)))
        a1=pd.DataFrame(imp[-4:])
        a1['route_delta']=a1.route2-a1.final
        flags=audit(a1,['initial','final','route2','delta_mse','gap','route_delta','nrmse','improvement_pct','advantage_pct','ber','eye_height','eye_width'],name)
        sens.append(flags)
        trends.append(dict(cohort=name,slot=0,n=4,rho=stats.spearmanr(a1.nrmse,a1.final).statistic))
        for n,ids in dict(Full=SLOTS,Regular=[3,4],Difficult=[5,6],Without005=[3,4,6],Without006=[3,4,5]).items():
            groups.append(group(a1[a1.slot.isin(ids)],n))
        for key in ['initial','final','delta_mse']:
            bad=flags[(flags.metric==key)&flags.flag].slot
            groups.append(group(a1[~a1.slot.isin(bad)],'Unflagged_'+key))
        for i in SLOTS:omit.append(dict(excluded=i,**group(a1[a1.slot!=i],'LOO')))
    dump(d,'outlier_analysis',pd.concat(sens));dump(d,'leave_one_out',omit);dump(d,'summary_regular_difficult_full',groups)
    dump(d,'communication_improvement',imp)
    dump(d,'performance_gap',pd.DataFrame(imp)[['cohort','slot','initial','free','final','gap','relative_gap_pct','retention_pct']])
    dump(d,'route_comparison',versus);dump(d,'correlation',trends);dump(d,'checkpoint_pairs',changes)
    cost(r,d,traj,g);eye5(other,d)
    print('Validated all 25 x 384 and 8 x 384 starts. Extra route2 005 eye replay verified.')

