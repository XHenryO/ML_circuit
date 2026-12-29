"""Resume from immutable parent state 20, using exactly its objective and search."""
from .common import *
from ..e1b04b.optimizer import gradient,search,score,boundary

def optimize(r):
    with stage(r,'trajectories') as d:
        compute(r,d)

def compute(r,d):
    def oldrows(name):
        t=csv(V/(name+'.csv'))
        t[['run_id','experiment_id']]=r.name
        return t.to_dict('records')
    states=oldrows('optimization_trajectory')
    attempts=oldrows('optimization_attempts')
    params=oldrows('parameter_history')
    grads=oldrows('gradient_history')
    fd=oldrows('gradient_validation')
    prior=csv(V/'optimization_trajectory.csv').set_index('candidate_uid')
    with np.load(R/'trajectories/trajectory_frequency.npz') as z:
        assert [q['candidate_uid'] for q in states]==z['candidate_uid'].tolist()
        freq=list(z['H_real']+1j*z['H_imag'])
    for row in csv(r/'manifest/initial_candidates.csv').to_dict('records'):
        slot=row['slot']
        x0=sample(row)
        base=prior.loc[cid(slot,0)]
        fit=(int(base.time*8),base.gain,base.bias)
        q=prior.loc[cid(slot,20)]
        x=sample(q)
        g,ad=gradient(x,fit)
        loss=a.objective(x,fit)
        assert loss==q.train_mse and param_hash(x)==q.parameter_hash
        np.testing.assert_array_equal(g,[w['grad_z'] for w in grads if w['candidate_uid']==q.name])
        checks=pd.DataFrame(a.derivative(x,fit)[3])
        for _,block in checks.groupby('parameter'):
            u,v,w=block.sort_values('step',ascending=False).to_dict('records')
            rich=(100*v['fd']-u['fd'])/99
            assert v['passed'] and w['passed'] and abs(rich-w['ad'])<1e-8
            for e in (u,v,w):
                fd.append(dict(**identity(q),candidate_uid=q.name,**e,richardson=rich,
                    richardson_abs=abs(rich-w['ad']),refined_pass=True))
        path=q.path_length
        seen=set(prior.loc[prior.slot==slot,'parameter_hash'])
        total=np.array([w['cumulative_abs'] for w in params if w['candidate_uid']==q.name])
        for it in range(21,51):
            c=cid(slot,it)
            meta=dict(run_id=r.name,experiment_id=r.name,candidate_id=c,candidate_uid=c,slot=slot,iteration=it,
                anchor_uid=row['uid'],sample_id=row['sample_id'],initial_category=row['initial_category'],difficulty=row['difficulty'])
            trials=[]
            if it:
                old=x
                before=loss
                gin=g
                x,trials=search(old,gin,before,it,lambda q:score(q,fit))
                attempts.extend({**meta,**rec} for rec in trials)
            else:
                old=x
                gin=np.zeros(7)
            accepted=bool(trials and trials[-1]['accepted'])
            t=trials[-1] if accepted else None
            continuous=np.array([t['continuous_'+k] for k in ORDER]) if t else x
            loss=a.objective(x,fit)
            g,ad=gradient(x,fit)
            must(abs(loss-ad)<1e-8 and legal(x),'forward consistency')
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
            states.append(dict(**meta,parameter_hash=key,**vec(x),train_mse=loss,g_norm=gn,forward_diff=abs(ad-loss),
                accepted=accepted,reason='base' if not it else trials[-1]['reason'] if trials else 'small_gradient',
                attempts=len(trials),backtracks=max(0,len(trials)-1),requested=.01 if it else 0,
                accepted_alpha=t['alpha'] if t else 0,realized_step=length,cosine=t['cosine'] if t else np.nan,
                delta_linear=gin@dz,delta_full=loss-before if it else 0.,drift=np.linalg.norm(z-norm(x0)),
                path_length=path,boundary=bool((edges!='inside').any()),projected=bool(t and t['projection']),
                repeated=key in seen,quantized=bool(np.any(x!=continuous)),low_db=db[0],peak_db=db.max(),peak_hz=FREQ[db.argmax()],
                peaking_db=db.max()-db[0],gain28_db=20*np.log10(abs(ny)),phase28_deg=np.angle(ny,deg=True),
                max_real_pole=max(poles.real),poles_rad_s=json.dumps([[p.real,p.imag] for p in poles]),stable=max(poles.real)<0,
                time=fit[0]/8,gain=fit[1],bias=fit[2],**{'z_'+k:v for k,v in vec(z).items()}))
            seen.add(key)
            for j,k in enumerate(ORDER):
                grads.append(dict(**meta,parameter=k,grad_z=g[j],grad_log=g[j]/SPAN[j],grad_si=g[j]/(SPAN[j]*x[j]),
                    norm_g=gn,squared_fraction=(g[j]/gn)**2 if gn else 0.,incoming_gradient=gin[j]))
                params.append(dict(**meta,parameter=k,initial=x0[j],continuous=continuous[j],actual=x[j],z=z[j],dz=dz[j],
                    delta=x[j]-old[j],relative=x[j]/x0[j]-1,cumulative_abs=total[j],edge=edges[j],
                    quant_error=x[j]-continuous[j],grad_fraction=grads[-1]['squared_fraction']))

    def merged(rows):
        t=pd.DataFrame(rows).sort_values(['slot','iteration'],kind='stable')
        t['run_id']=t['experiment_id']=r.name
        t['parent_run_id']=PARENT
        t['parent_candidate_uid']=[cid(i,min(k,20)) for i,k in zip(t.slot,t.iteration)]
        t['state_origin']=np.where(t.iteration<=20,'sealed_04B','continued_04C')
        return t
    table=merged(states)
    assert table.stable.all() and table.candidate_uid.nunique()==len(table)==306
    vecs=merged(params)
    vecs['quant_error_z']=np.log(vecs.actual/vecs.continuous)/vecs.parameter.map(dict(zip(ORDER,SPAN)))
    hist=merged(grads)
    steps=hist.groupby('candidate_uid').incoming_gradient.transform(lambda q:np.linalg.norm(q))
    hist['negative_unit']= -hist.incoming_gradient/steps.replace(0,np.nan)
    hist['real_dz']=hist.merge(vecs[['candidate_uid','parameter','dz']],on=['candidate_uid','parameter'],validate='1:1').dz.values
    for k,df in [('optimization_trajectory',table),('optimization_attempts',merged(attempts)),('parameter_history',vecs),
                 ('gradient_history',hist),('gradient_validation',merged(fd))]:
        save(df,d/(k+'.csv'))
    info=[]
    for (slot,p),q in vecs.groupby(['slot','parameter']):
        info.append(dict(slot=slot,parameter=p,initial=q.actual.iloc[0],value20=q.actual.iloc[20],final=q.actual.iloc[50],
            relative=q.relative.iloc[-1],cumulative=q.cumulative_abs.iloc[-1],at_lower=sum(q.edge=='lower'),
            at_upper=sum(q.edge=='upper'),min_edge=min(q.z.min(),1-q.z.max()),gradient_share=q.grad_fraction.mean(),
            quant_z_max=q.quant_error_z.abs().max()))
    save(info,d/'boundary_analysis.csv')
    np.savez(d/'trajectory_frequency.npz',candidate_uid=np.array([q['candidate_uid'] for q in states]),frequency_hz=FREQ,
             H_real=np.real(freq),H_imag=np.imag(freq))
    stats=[]
    for i,t in table.groupby('slot'):
        z=t[t.iteration>20]
        stats.append(dict(slot=i,total_updates=t.accepted.sum(),new_rounds=len(z),accepted=z.accepted.sum(),rejected=(~z.accepted).sum(),
            repeats=z.repeated.sum(),edge_states=z.boundary.sum(),backtracks=z.backtracks.sum(),trials=z.attempts.sum(),
            initial=t.train_mse.iloc[0],step20=t.train_mse.iloc[20],final=t.train_mse.iloc[-1],min_cosine=z.cosine.min()))
    save(stats,d/'optimization_summary.csv')
    print(pd.DataFrame(stats).to_string(index=False))
