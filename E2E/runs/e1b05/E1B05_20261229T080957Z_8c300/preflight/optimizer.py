from .common import *
from .receiver import choose,verify_ls,evaluate,derivative,differences
from ..e1b04b.optimizer import search,boundary,move

def optimize(r):
    with stage(r,'trajectories') as d:train(r,d)

def train(r,d):
    states=[]; attempts=[]; params=[]; grads=[]; fd=[]; replay=[]; freq=[]
    for row in csv(r/'manifest/initial_candidates.csv').to_dict('records'):
        slot=row['slot']
        x0=x=sample(row)
        seen=set()
        total=np.zeros(7)
        path=0.
        for it in range(51):
            c=cid(slot,it)
            meta=dict(run_id=r.name,experiment_id=r.name,candidate_id=c,candidate_uid=c,slot=slot,iteration=it,
                anchor_uid=row['uid'],sample_id=row['sample_id'],initial_category=row['initial_category'],difficulty=row['difficulty'])
            trials=[]
            if it:
                old=x
                before=loss
                gin=g

                candidates=[]
                def test(q):
                    pole=max(np.roots(a.pair(q)[1]).real)*a.RS
                    if pole>=0:
                        candidates.append({})
                        return np.nan,pole
                    rec=evaluate(q)
                    candidates.append(rec)
                    return rec['train_mse'],pole
                x,trials=search(old,gin,before,it,test)
                for trial,co in zip(trials,candidates,strict=True):
                    attempts.append(dict(**meta,**trial,**co,parameter_hash=param_hash(sample(trial)),
                        prior_d=prev['d'],branch_change=co.get('d')!=prev['d']))
            else:
                old=x
                gin=np.zeros(7)
            accepted=bool(trials and trials[-1]['accepted'])
            t=trials[-1] if accepted else None
            continuous=np.array([t['continuous_'+k] for k in ORDER]) if t else x

            rec=evaluate(x)
            g,diag=derivative(x,rec)
            assert legal(x)
            loss=rec['train_mse']
            if it: assert loss==(t['loss'] if accepted else before)
            if not it:prev=rec
            switch=rec['d']!=prev['d']
            if it in H['common'] or switch:
                fd.extend(dict(**meta,switch=switch,**v) for v in differences(x,g,rec['d']))
            if switch and it-1 not in H['common'] and not states[-1]['switched']:
                fd.extend(dict(**identity(states[-1]),switch=False,**v) for v in differences(old,gin,prev['d']))
            gn=np.linalg.norm(g)
            h,poles=a.frequency(x,FREQ)
            freq.append(h)
            db=20*np.log10(abs(h))
            ny=a.ac(a.pair(x),np.array([28e9]))[0]
            z=norm(x)
            dz=z-norm(old)
            length=np.linalg.norm(dz)
            total+=abs(x-old)
            path+=length
            edges=boundary(x)
            key=param_hash(x)
            states.append(dict(**meta,parameter_hash=key,**vec(x),**rec,**diag,g_norm=gn,
                previous_time=prev['time'],switched=switch,integer_delta=rec['integer']-prev['integer'],
                phase_delta=rec['phase']-prev['phase'],previous_mse=prev['train_mse'],
                gradient_cosine=g@gin/(gn*np.linalg.norm(gin)) if gn*np.linalg.norm(gin) else np.nan,
                gradient_jump=np.linalg.norm(g-gin) if it else 0.,wl_static=bool(it and np.array_equal(x[:2],old[:2])),
                accepted=accepted,reason='base' if not it else trials[-1]['reason'] if trials else 'small_gradient',
                attempts=len(trials),backtracks=max(0,len(trials)-1),requested=.01 if it else 0,
                accepted_alpha=t['alpha'] if t else 0,realized_step=length,cosine=t['cosine'] if t else np.nan,
                delta_linear=gin@dz,delta_full=loss-before if it else 0.,drift=np.linalg.norm(z-norm(x0)),
                path_length=path,boundary=bool((edges!='inside').any()),projected=bool(t and t['projection']),
                repeated=key in seen,quantized=bool(np.any(x!=continuous)),low_db=db[0],peak_db=db.max(),peak_hz=FREQ[db.argmax()],
                peaking_db=db.max()-db[0],gain28_db=20*np.log10(abs(ny)),phase28_deg=np.angle(ny,deg=True),
                max_real_pole=max(poles.real),poles_rad_s=json.dumps([[p.real,p.imag] for p in poles]),stable=True,
                **{'z_'+k:v for k,v in vec(z).items()}))
            seen.add(key)
            for j,k in enumerate(ORDER):
                grads.append(dict(**meta,parameter=k,grad_z=g[j],grad_log=g[j]/SPAN[j],grad_si=g[j]/(SPAN[j]*x[j]),
                    norm_g=gn,squared_fraction=(g[j]/gn)**2 if gn else 0.,incoming_gradient=gin[j]))
                params.append(dict(**meta,parameter=k,initial=x0[j],continuous=continuous[j],actual=x[j],z=z[j],dz=dz[j],
                    delta=x[j]-old[j],relative=x[j]/x0[j]-1,cumulative_abs=total[j],edge=edges[j],
                    quant_error=x[j]-continuous[j],grad_fraction=grads[-1]['squared_fraction']))

            prev=rec
        segment=pd.DataFrame(states[-51:])
        print(slot,'accepted',int(segment.accepted.sum()),'backoffs',segment.backtracks.sum(),
              'boundary',segment.boundary.sum(),'loss',segment.train_mse.iloc[0],loss,flush=True)
    for k,table in [('optimization_trajectory',states),('optimization_attempts',attempts),('gradient_history',grads),
                    ('parameter_history',params),('gradient_validation',fd),('receiver_history',states),('receiver_switching',states)]:
        save(table,d/(k+'.csv'))
    info=[]
    for (slot,p),q in pd.DataFrame(params).groupby(['slot','parameter']):
        info.append(dict(slot=slot,anchor_uid=q.anchor_uid.iloc[0],parameter=p,initial=q.initial.iloc[0],final=q.actual.iloc[-1],
            relative=q.relative.iloc[-1],cumulative_abs=q.cumulative_abs.iloc[-1],at_lower=(q.edge=='lower').sum(),
            at_upper=(q.edge=='upper').sum(),hits=((q.edge!='inside')&(q.edge!=q.edge.shift())).sum(),
            mean_gradient_share=q.grad_fraction.mean(),max_quant_error=q.quant_error.abs().max()))
    save(info,d/'boundary_analysis.csv')
    table=pd.DataFrame(states)
    assert len(table)==table.candidate_uid.nunique()==306

    assert pd.DataFrame(fd).passed.all(), 'gradient validation'
    assert not table.large_gain.any()
    # Independently check each evaluated trial against the preceding accepted state.
    index=table.set_index(['slot','iteration'])
    for row in attempts:
        k=row['slot'];it=row['iteration']
        prior=index.loc[k,it-1]
        gin=np.array([v['grad_z'] for v in grads if v['iteration']==it-1 and v['slot']==k])
        u,q,_=move(sample(prior),gin,row['alpha'])
        np.testing.assert_array_equal(q,sample(row))
        if row['reason']=='unstable':
            assert max(np.roots(a.pair(q)[1]).real)>=0
            replay.append(dict(**identity(row),trial=row['trial'],stable=False))
            continue
        y=a.trace(q,CAL)
        ls=verify_ls(y,row)
        val=a.objective(q,(row['d'],row['gain'],0.))
        err=abs(val-row['loss'])
        dot=gin@(norm(q)-norm(sample(prior)))
        assert dot==row['dot'] and err<1e-12 and row['bias']==0 and row['previous_loss']==prior.train_mse
        assert row['accepted']==(dot<0 and prior.train_mse-val>max(1e-12,1e-10*prior.train_mse))
        replay.append(dict(**identity(row),trial=row['trial'],stable=True,ls_error=ls,mse_error=err))
    save(replay,d/'trial_recheck.csv')
    save(table.groupby('slot',as_index=False).agg(updates=('accepted','sum'),trials=('attempts','sum'),
        initial=('train_mse','first'),final=('train_mse','last'),switches=('switched','sum'),
        backtracks=('backtracks','sum'),boundary_states=('boundary','sum'),unchanged=('repeated','sum'),
        wl_static=('wl_static','sum'),max_forward=('forward_diff','max')),d/'optimization_summary.csv')
