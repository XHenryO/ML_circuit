from lm import *
def rank(v,limit):
    return (v['val_mag']>limit,v['val_link_pass'],v['val_phase_pass'],v['val_p95'],v['val_p99'],v['val_worst'],v['epoch'],v['group'])
def train(R,t,ds,group,ab,seed,limit):
    T.manual_seed(seed)
    run_id=f'{R.name}_{t}_{group}_s{seed}'
    folder=R/t/group/f'seed{seed}'
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/'state.json'
    p=v1(t).to(DEV);p0=prior(t).to(DEV)
    ident=dict(topology=t,group=group,seed=seed,run_id=run_id)
    W=[weights(d[2],d[1],group=='W1') for d in ds]
    if file.exists():
        state=read(file)
        p=T.tensor(state['last'],dtype=T.float64,device=DEV)
    else:
        atomic(folder/'resolved_config.json',dict(**ident,plan=C,weights=ab,device=DEV,architecture=REG[t],limit=limit,trainable=list(range(len(p))),lock_hash=sha(R/'lock.json')))
        state=dict(rows=[],last=p.tolist(),mu=C['lambda0'],stop=None,checkpoints=[],start=now())
    tic=time.perf_counter()
    elapsed=state['rows'][-1]['elapsed_time'] if state['rows'] else 0
    while not state['stop']:
        epoch=len(state['rows'])
        mu=state['mu'];gradient=0.;trial=0;change=0.
        if epoch:
            old=state['rows'][-1]['train_L_total']
            q,newmu,gradient,trial,change=step(t,ds[0],W[0],p,p0,ab,mu,old,C['chunk'])
            p=q
            state.update(mu=newmu,last=p.tolist())
            if change<C['stop_unscaled']:state['stop']='no_decrease' if not change else 'delta'
            elif epoch==C['max_steps']:state['stop']='limit'
        row=dict(**ident,epoch=epoch,learning_rate=1 if change else 0,damping=mu,attempts=trial,gradient_norm=gradient,change=change,shift_v1=float((p-v1(t).to(DEV)).norm()),shift_prior=float((p-p0).norm()))
        for label,w,d in zip(['train','val'],W,ds):
            dct=inspect(t,d,w,p,p0,ab)
            assert dct is not None and np.isfinite(list(dct.values())).all(),(ident,epoch)
            row.update({label+'_'+k:v for k,v in dct.items()})
        row.update(elapsed_time=elapsed+time.perf_counter()-tic)
        state['rows'].append(row)
        state['checkpoints'].append(p.tolist())
        atomic(file,state)
    rows=state['rows']
    best=min(rows[1:],key=lambda v:rank(v,limit))
    if not (folder/'done.json').exists():
        table(folder/'training_history.csv',rows)
        for label,v in [('best_validation',best),('last',rows[-1])]:
            atomic(folder/(label+'.json'),dict(**ident,epoch=v['epoch'],theta=state['checkpoints'][v['epoch']]))
        atomic(folder/'done.json',dict(stop=state['stop'],end=now()))
    print(t,group,seed,len(rows)-1,state['stop'],'best',best['epoch'],*[round(best['val_'+k],6) for k in ['mag','phase','complex_pct','link_pass']],round(rows[-1]['elapsed_time'],2),'s',flush=True)
    return rows
def fit(R):
    assert not (R/'frozen.json').exists()
    verify(read(R/'audit.json'))
    assert len(csv(R/'smoke.csv'))>=28
    lock=R/'lock.json'
    if not lock.exists():atomic(lock,dict(at=now(),config=C,sources=sources(),device=DEV,smoke=sha(R/'smoke.csv'),audit=sha(R/'audit.json')))
    l=read(lock)
    assert l['config']==C and DEV==l['device'] and sha(R/'smoke.csv')==l['smoke'] and sha(R/'audit.json')==l['audit']
    for k,h in l['sources'].items():assert sha(ROOT/k)==h,k
    allrows=[];comp=[];w1={};picks={};hist=[];run={};rep=[]
    for t in REG:
        ds=data(t)
        d=ds[1]
        base=inspect(t,d,weights(d[2],d[1]),v1(t).to(DEV),prior(t).to(DEV),(0,0))
        lim=base['mag']*C['guard']
        joint=[]
        def record(g,ab,seed=42):
            rows=train(R,t,ds,g,ab,seed,lim)
            best=min(rows[1:],key=lambda v:rank(v,lim))
            hist.extend(rows)
            u=R/t/g/f'seed{seed}'
            k=best['run_id']
            run[k]=dict(file=(u/'best_validation.json').relative_to(R).as_posix(),sha=sha(u/'best_validation.json'),last_hash=sha(u/'last.json'),history=sha(u/'training_history.csv'))
            allrows.append(dict(**best,accepted=best['val_mag']<=lim,epochs=len(rows)-1,stop=read(u/'done.json')['stop'],seconds=rows[-1]['elapsed_time'],last_link=rows[-1]['val_link_pass'],last_train=rows[-1]['train_L_total'],last_val=rows[-1]['val_L_total'],min_val_epoch=int(np.argmin([r['val_L_total'] for r in rows])),init_val_mag=base['mag'],init_link=base['link_pass']))
            return rows,best
        for g,ab in C['groups'].items():
            rows,best=record(g,ab)
            if g=='A0':a0=best
            else:joint.extend(rows[1:])
            if g=='A2':a2=rows
        for budget in C['sensitivity']:
            limit=budget*base['mag']
            candidates=[min([r for r in joint if r['group']==g],key=lambda r:rank(r,limit)) for g in list(C['groups'])[1:]]
            win=min(candidates,key=lambda r:rank(r,limit))
            for row in candidates:
                comp.append(dict(**row,guard=budget,threshold=limit,eligible=row['val_mag']<=limit,selected=row==win))
            if budget==C['guard']:
                chosen=win
                passed=win['val_mag']<=limit
                picks[t]=dict(**win,eligible=passed,recommend=passed and win['val_link_pass']<min(base['link_pass'],a0['val_link_pass']),V1_val=base,A0_link=a0['val_link_pass'])
        w1[t]=chosen['val_link_pass']>1.0 and chosen['val_mag']<=lim
        more,_=record('A2',C['groups']['A2'],43)
        def cp(seed):return np.array(read(R/t/'A2'/f'seed{seed}'/'state.json')['checkpoints'])
        v=abs(cp(42)-cp(43)).max()
        assert v<1e-8
        rep.append(dict(topology=t,group='A2',max_theta_delta=v,max_link_diff=max(abs(a['val_link_pass']-b['val_link_pass']) for a,b in zip(more,a2))))
        del ds,d
    for t,yes in w1.items():
        if yes:
            ds=data(t)
            base=picks[t]['V1_val'];lim=base['mag']*C['guard']
            record('W1',C['groups'][picks[t]['group']])
            del ds
    table(R/'training_summary.csv',allrows)
    table(R/'validation_selection.csv',comp)
    table(R/'replicate.csv',rep)
    atomic(R/'frozen.json',dict(time=now(),lock_hash=sha(lock),runs=run,chosen=picks,w1=w1))
    print('frozen',[(t,s['group'],s['epoch']) for t,s in picks.items()])
