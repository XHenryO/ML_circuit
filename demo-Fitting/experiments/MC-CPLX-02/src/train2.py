from common2 import *
AB=(0,1)
def digest(p):return hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest()
def tensor(q):return T.tensor(q,dtype=T.float64,device=DEV)
def check(t,d,p,p0):
    x,f,r,o=d
    x,r,o=x[:43],r[:43],o[:43]
    W=weights(r,f)
    z=p.clone().requires_grad_()
    h,ok=call(t,x,f,z)
    assert ok
    L=losses(h,r,W,z,p0,AB)
    g=T.autograd.grad(L[-1],z)[0]
    m,v=normal(t,x,f,r,W,p,p0,AB,43)
    mm,vv=normal(t,x,f,r,W,p,p0,AB,17)
    ll=0
    for i in range(0,43,17):
        sl=slice(i,i+17)
        ll=ll+losses(h[sl],r[sl],weights(r[sl],f),p,p0,AB)*len(x[sl])/43
    aa,bb=[step(t,(x,f,r,o),W,p,p0,AB,.001,L[-1].item(),c)[0] for c in (17,43)]
    row=dict(topology=t)
    for name,a,b in [('loss',L,ll),('normal',m,mm),('rhs',v,vv),('autograd',g,2*(vv+C['ridge']*(p-p0))/A**2),('update',aa,bb)]:
        row[name]=((a-b).norm()/max(1e-20,b.norm())).item()
        assert row[name]<1e-7,row
    return row
def fit(R):
    Q,V=paths(R)
    assert not (Q/'frozen.json').exists()
    meta=read(R/'audit.json')
    assert sha(Q/'split_manifest.csv')==meta['split_sha']
    pinned={k:v for k,v in code().items() if k in ('run.py','src/train2.py','src/common2.py','configs/plan.json','src/audit2.py','src/baseline2.py')}
    lock=dict(source=pinned,manifest=sha(R/'audit.json'),regression=sha(Q/'historical_regression.csv'),prior={t:sha(R/t/'common_prior.json') for t in REG})
    if (R/'lock.json').exists():assert read(R/'lock.json')['fixed']==lock
    else:atomic(R/'lock.json',dict(at=now(),fixed=lock))
    data={};refs0={};sm=[]
    for t in REG:
        assert sha(R/t/'designs.csv')==meta['design_files'][t]
        b,x,f,r=dataset(R,t)
        ix=b.split!='test'
        b=b[ix].reset_index(drop=True)
        data[t]=(b,T.tensor(x[ix]),T.tensor(f,device=DEV),T.tensor(r[ix]),T.tensor(b.numeric_op_pass.values))
        del r
        def obtain(mask):
            ix=np.flatnonzero(mask)
            B,X,F,H,O=data[t]
            return X[ix].to(DEV),F,H[ix].to(DEV),O[ix].to(DEV)
        prev=v1(t).to(DEV)
        p5=tensor(read(R/t/'common_prior.json')['theta'])
        val=obtain(b.split=='val')
        row=check(t,val,prev,prior(t).to(DEV))
        for key,mask in [('P1',(b.split=='val')&(b.domain=='AB')),('P2',b.split=='val'),('training',b.G4)]:
            d=obtain(mask)
            w=weights(d[2],d[1])
            refs0[t,key]=inspect(t,d,w,prev,prior(t).to(DEV),AB)
            row[key+'_init5']=inspect(t,d,w,p5,p5,AB)['L_total']
            del d,w
        sm.append(row)
        print('chunks + prior PASS',row,flush=True)
    table(Q/'chunk_equivalence.csv',sm)
    reg=[];sens=[];summary=[];checks={}
    def entry(k,t,g,p,n,epoch,proto,qual,ref):
        reg.append(dict(run_id=R.name,model_id=k,topology=t,group=g,seed=g.split('_s')[-1] if '_s' in g else 'fixed',n=n,epoch=epoch,protocol=proto,qualified=qual,theta_sha=digest(p),reference=ref))
    for t in REG:
        k,p=refs(t)
        entry(t+'_V1',t,'G0',v1(t),4000,-1,'fixed',True,str(priorlog(t).relative_to(REPO)))
        entry(k,t,'G1',p,4000,dict(zip(REG,[7,3,5,5]))[t],'fixed',True,OLD+'/'+k)
    for g in group_list():
        for t in REG:
            b=data[t][0]
            ds=dict(train=obtain(b[g]),P1=obtain((b.split=='val')&(b.domain=='AB')),P2=obtain(b.split=='val'))
            ws={k:weights(d[2],d[1]) for k,d in ds.items()}
            p0=tensor(read(R/t/'common_prior.json')['theta']) if g.startswith('G5') else prior(t).to(DEV)
            start=p0 if g.startswith('G5') else v1(t).to(DEV)
            sub=R/t/g;sub.mkdir(exist_ok=True)
            fp=sub/'state.json'
            state=read(fp) if fp.exists() else dict(start=now(),training_uid=uidsha(b.uid[b[g]]),prior_sha=digest(p0),rows=[],theta=[],mu=C['lambda0'],stop=None)
            rows=state['rows'];ps=state['theta']
            p=tensor(ps[-1]) if ps else start
            if DEV=='cuda':T.cuda.reset_peak_memory_stats()
            while not state['stop']:
                i=len(rows);begin=time.perf_counter();mu=state['mu'];grad=tr=change=0
                q=p
                if i:
                    q,state['mu'],grad,tr,change=step(t,ds['train'],ws['train'],p,p0,AB,mu,rows[-1]['train_L_total'],C['chunk'])
                    if change<C['stop_unscaled']:state['stop']='delta' if change else 'no_decrease'
                    elif i>=C['max_steps']:state['stop']='budget'
                rec=dict(epoch=i,damping=mu,next_mu=state['mu'],grad_before=grad,backtracks=tr-int(change>0),step_norm=(p-q).norm().item(),from_init=(q-start).norm().item(),from_prior=(q-p0).norm().item(),change=change)
                for k,d in ds.items():
                    diag=inspect(t,d,ws[k],q,p0,AB)
                    assert diag is not None,(t,g,k,i)
                    rec.update({k+'_'+a:y for a,y in diag.items()})
                rec.update(seconds=time.perf_counter()-begin,peak_MiB=T.cuda.max_memory_allocated()/2**20 if DEV=='cuda' else 0)
                p=q
                ps.append(p.tolist());rows.append(rec);atomic(fp,state)
            hist=Q/'histories'/t;hist.mkdir(parents=True,exist_ok=True)
            table(hist/(g+'.csv'),rows)
            s=dict(topology=t,group=g,n=len(ds['train'][0]),stop=state['stop'],steps=len(rows)-1,seconds=sum(y['seconds'] for y in rows),peak_MiB=max(y['peak_MiB'] for y in rows),initial=rows[0]['train_L_total'],final=rows[-1]['train_L_total'],uid_sha=state['training_uid'])
            for k in ['P1','P2']:
                for guard in read(PLAN)['guard']:
                    base=refs0[t,k]['mag']
                    elig=[a for a in rows[1:] if a[k+'_mag']<=base*guard]
                    best=min(elig or rows[1:],key=lambda a:tuple(a[k+'_'+j] for j in ['link_pass','phase_pass','p95','p99','worst'])+(a['epoch'],))
                    ep=best['epoch']
                    sens.append(dict(topology=t,group=g,protocol=k,guard=guard,mag0=base,limit=base*guard,eligible=len(elig),epoch=ep,**{m[len(k)+1:]:v for m,v in best.items() if m.startswith(k+'_')}))
                    if guard!=1.10:continue
                    ident=R.name+'_'+t+'_'+g+'_'+k
                    pt=sub/(k+'_best.json')
                    save(pt,dict(id=ident,qualified=bool(elig),epoch=ep,theta=ps[ep]))
                    entry(ident,t,g,tensor(ps[ep]),s['n'],ep,k,bool(elig),pt.relative_to(R).as_posix())
                    s[k]=ep;s[k+'_valid']=bool(elig)
                    if g=='G2' and k=='P1':s['max_V2_delta']=float(abs(tensor(ps[ep]).cpu()-refs(t)[1]).max())
            save(sub/'last.json',dict(epoch=s['steps'],theta=ps[-1]))
            for fn in sub.glob('*.json'):checks[fn.relative_to(R).as_posix()]=sha(fn)
            summary.append(s)
            table(Q/'training_summary.csv',summary)
            print(t,g,round(s['seconds'],2),s['steps'],s['P1'],s['P2'],s['P1_valid'],s['P2_valid'],s.get('max_V2_delta',''),flush=True)
            del ds,ws,d
    table(Q/'experiment_registry.csv',reg)
    table(Q/'validation_selection.csv',sens)
    atomic(Q/'frozen.json',dict(at=now(),run_id=R.name,checkpoints=checks,lock=sha(R/'lock.json'),plan=sha(PLAN),manifest=meta['split_sha'],files={n:sha(Q/n) for n in ['experiment_registry.csv','validation_selection.csv','training_summary.csv']}))

