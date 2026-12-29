"""Training stream only. No phase search after each anchor's BASE."""
from .common import *
import torch

def gradient(x,fit):
    z=torch.tensor(norm(x),requires_grad=True)
    y=a.physical_grad(z,fit[0],8)
    loss=((y*fit[1]+fit[2]-torch.as_tensor(a.target(GRAD)))**2).mean()
    g=torch.autograd.grad(loss,z)[0].numpy()
    must(np.isfinite(g).all() and np.linalg.norm(g)<1e6,'gradient anomaly')
    return g,loss.item()

def move(x,g,alpha):
    raw=norm(x)-alpha*g/np.linalg.norm(g)
    u=np.clip(inverse(np.clip(raw,0.,1.)),LO,HI)
    q=np.clip(quant(u),LO,HI)
    must(legal(q),'SI grid')
    return u,q,(raw<0)|(raw>1)

def score(q,fit):
    poles=np.roots(a.pair(q)[1])*a.RS
    pole=max(poles.real)
    return (a.objective(q,fit) if pole<0 else np.nan),pole

def search(x,g,L,it,evaluate):
    n=np.linalg.norm(g)
    must(np.isfinite(n) and n<1e6,'bad gradient')
    attempts=[]
    if n<1e-10:return x,attempts
    for j,alpha in enumerate(B['alpha'][:1 if it==1 else None]):
        u,q,mask=move(x,g,alpha)
        dz=norm(q)-norm(x)
        length=np.linalg.norm(dz)
        dot=g@dz
        value,pole=evaluate(q)
        reason=('unstable' if not pole<0 else 'nonfinite' if not np.isfinite(value) else
                'unchanged' if not length else 'non_descent' if dot>=0 else
                'no_decrease' if L-value<=max(B['accept_abs'],B['accept_rel']*L) else 'accepted')
        attempts.append(dict(trial=j+1,alpha=alpha,reason=reason,accepted=reason=='accepted',loss=value,previous_loss=L,
            dot=dot,realized_step=length,cosine=-dot/(length*n) if length else np.nan,max_real_pole=pole,
            projection='|'.join(np.array(ORDER)[mask]),**vec(q),**{'continuous_'+k:v for k,v in vec(u).items()}))
        if reason=='accepted':return q,attempts
    return x,attempts

def boundary(q):
    return np.where(np.isclose(q,LO,rtol=1e-13,atol=0),'lower',np.where(np.isclose(q,HI,rtol=1e-13,atol=0),'upper','inside'))

def optimize(r):
    d=r/'trajectories'
    d.mkdir()
    states=[]; attempts=[]; params=[]; grads=[]; replay=[]; freq=[]; fd=[]
    historical=read(OLD/'candidate_manifest.json')['candidates']
    orig=csv(OLD/'prediction_summary.csv').set_index('candidate_uid')
    prev_moves=csv(OLD/'perturbation_details.csv').set_index('candidate_uid')
    for row in csv(r/'manifest/initial_candidates.csv').to_dict('records'):
        slot=row['slot']
        x0=x=sample(row)
        fit=a.fit_base(x)
        np.testing.assert_allclose(fit,historical[(slot-1)*4]['fixed'],rtol=1e-13,atol=1e-14)
        seen=set()
        total=np.zeros(7)
        path=0.
        for it in range(21):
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
                max_real_pole=max(poles.real),poles_rad_s=json.dumps([[p.real,p.imag] for p in poles]),stable=True,
                time=fit[0]/8,gain=fit[1],bias=fit[2],**{'z_'+k:v for k,v in vec(z).items()}))
            seen.add(key)
            for j,k in enumerate(ORDER):
                grads.append(dict(**meta,parameter=k,grad_z=g[j],grad_log=g[j]/SPAN[j],grad_si=g[j]/(SPAN[j]*x[j]),
                    norm_g=gn,squared_fraction=(g[j]/gn)**2 if gn else 0.,incoming_gradient=gin[j]))
                params.append(dict(**meta,parameter=k,initial=x0[j],continuous=continuous[j],actual=x[j],z=z[j],dz=dz[j],
                    delta=x[j]-old[j],relative=x[j]/x0[j]-1,cumulative_abs=total[j],edge=edges[j],
                    quant_error=x[j]-continuous[j],grad_fraction=grads[-1]['squared_fraction']))
            if not it:
                for e in a.derivative(x,fit)[3]:
                    must(e['passed'],'FD')
                    fd.append(dict(**meta,**e))
            if it<=1:
                prior=historical[4*(slot-1)+it]
                p=prior['candidate_uid']
                prev=sample(prior['parameters_si'])
                np.testing.assert_array_equal(x,prev)
                dg=max(abs((gin if it else g)-prior['gradient']))
                diff=abs(loss-orig.loc[p].gradient_stream_loss)
                mv=prev_moves.loc[p].iloc[0] if it else None
                gap=abs(length-mv.realized_step) if it else 0
                angle=abs(t['cosine']-mv.direction_cosine) if it else 0
                must(max(dg,diff,gap,angle)<1e-11,'04A gradient or geometry')
                replay.append(dict(**meta,prior=p,param_max=abs(x-prev).max(),z_max=abs(z-norm(prev)).max(),
                    base_gradient_diff=dg,loss_diff=diff,step_diff=gap,cosine_diff=angle))
        segment=pd.DataFrame(states[-21:])
        print(slot,'accepted',int(segment.accepted.sum()),'backoffs',segment.backtracks.sum(),
              'boundary',segment.boundary.sum(),'loss',segment.train_mse.iloc[0],loss,flush=True)
    for k,table in [('optimization_trajectory',states),('optimization_attempts',attempts),('gradient_history',grads),
                    ('parameter_history',params),('gradient_validation',fd),('optimization_replay',replay)]:
        save(table,d/(k+'.csv'))
    info=[]
    for (slot,p),q in pd.DataFrame(params).groupby(['slot','parameter']):
        info.append(dict(slot=slot,anchor_uid=q.anchor_uid.iloc[0],parameter=p,initial=q.initial.iloc[0],final=q.actual.iloc[-1],
            relative=q.relative.iloc[-1],cumulative_abs=q.cumulative_abs.iloc[-1],at_lower=(q.edge=='lower').sum(),
            at_upper=(q.edge=='upper').sum(),hits=((q.edge!='inside')&(q.edge!=q.edge.shift())).sum(),
            mean_gradient_share=q.grad_fraction.mean(),max_quant_error=q.quant_error.abs().max()))
    save(info,d/'boundary_analysis.csv')
    table=pd.DataFrame(states)
    assert len(table)==table.candidate_uid.nunique()==126
    selected=table[table.iteration.isin(CP)].sort_values(['slot','train_mse','iteration']).drop_duplicates('slot')
    save(selected[ID+['train_mse']],d/'preselected.csv')
    np.savez(d/'trajectory_frequency.npz',candidate_uid=table.candidate_uid.to_numpy(str),frequency_hz=FREQ,
             H_real=np.real(freq),H_imag=np.imag(freq))
    seal_stage(r,'trajectories')

