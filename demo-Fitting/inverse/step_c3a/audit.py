"""Independent Adam recurrence, prefix, gradient, selection and curve checks."""
from run import *
from metrics import rms,norm,per_start,support
def adam(a):
    z,g=a['z'],a['grad']
    m=np.zeros_like(z[0]);v=m.copy();worst=0.
    for i,grad in enumerate(g[:-1],1):
        m+=.1*(grad-m)
        v=.999*v+.001*grad**2
        raw=z[i-1]-.01/(1-.9**i)*m/(np.sqrt(v)/np.sqrt(1-.999**i)+1e-8)
        worst=max(worst,abs(raw-a['raw'][i-1]).max())
    return worst
def audit():
    assert jread(R/'run_metadata.json')['inputs']==signature()
    pools=support(R)
    tests=[];cv=[];extra=[];params=[];alerts=[]
    for root in [R,G]:
        frame=load('all_starts',root)
        win=load('candidate_results',root)
        bundle=read_npz(root/'predictions.npz')
        assert np.array_equal(frame.candidate_uid,bundle['candidate_uid'])
        assert win.candidate_uid.tolist()==frame[frame.selected].candidate_uid.tolist()
        assert len(win)==640 and len(frame)==1920
        assert frame[['actual_rmse','surrogate_rmse','numeric_op','power']].eq(PENDING).all().all()
        for row in jobs():
            t,p,rules,i=row
            p=root/'batches'/p.name
            meta=jread(p.with_suffix('.json'))
            assert sha(p)==meta['sha256'] and meta['stamp']==sha(root/'run_metadata.json')
            a=read_npz(p)
            b=Batch([row])
            assert a['db'].shape==(2001,3,200) and a['z'].shape==(2001,3,len(REG[t]['order']))
            assert a['raw'].shape==a['z'][1:].shape and np.diff(a['seconds']).min()>0
            assert all(np.isfinite(v).all() for v in a.values())
            assert np.array_equal(a['z'][0],b.z0) and np.array_equal(a['z'][1:],np.clip(a['raw'],b.zmin.numpy(),b.zmax.numpy()))
            np.testing.assert_allclose(b.decode(th.tensor(a['z'])),a['si'],rtol=1e-12,atol=0)
            e=a['db']-pack['target_db'][i]
            loss=0.5*(e**2).mean(2)+0.5*(e[:,:,freq.core.values]**2).mean(2)
            dl=abs(loss-a['loss']).max()
            assert dl<1e-10
            for k,u in enumerate(T):
                assert np.array_equal(a['best'][k],a['loss'][:u+1].argmin(0))
                assert np.array_equal(a['quantized'][k],b.quant(a['si'][a['best'][k],np.arange(3)]))
                qloss=(a['pred'][k]-pack['target_db'][i])**2@w.numpy()
                np.testing.assert_allclose(qloss,a['qloss'][k],rtol=1e-12,atol=1e-12)
                assert qloss.argmin()==a['win'][k]
            ad=adam(a)
            assert ad<1e-11
            db_err=grad_err=q_err=None
            if root==R:
                db_err=grad_err=q_err=0.
                for sl in np.array_split(np.arange(2001),16):
                    z=th.tensor(a['z'][sl],requires_grad=True)
                    y=models.predict_response(t,b.decode(z).reshape(-1,z.shape[-1]),f).reshape(len(sl),3,200)
                    val=(y-b.y).square()@w
                    val.sum().backward()
                    db_err=max(db_err,abs(y.detach().numpy()-a['db'][sl]).max())
                    grad_err=max(grad_err,abs(z.grad.numpy()-a['grad'][sl]).max())
                q_err=abs(models.predict_response(t,a['quantized'].reshape(12,-1),f).numpy()-a['pred'].reshape(12,-1)).max()
                assert max(db_err,grad_err,q_err)<1e-8
                if t=='CTLE-Path':
                    x=th.tensor(a['si'].reshape(-1,11))
                    m,s=models.three.parts(x,models._load(t,x.device),6)
                    u=2/x[:,5]
                    main=m[0]*u
                    aux=s[0]*(u+m[0]+m[1])
                    ratio=(abs(main-aux)/(main+aux)).numpy().reshape(-1,3)
                    for j in range(3):
                        for key,index in [('cancel_min',ratio[:,j].argmin()),('gradient_peak',abs(a['grad'][:,j]).max(1).argmax()),('lf_min',a['db'][:,j,0].argmin())]:
                            alerts.append(dict(batch=p.stem,target_uid=targets.target_uid[i],start=j+1,event=key,step=index,ratio=ratio[index,j],grad=abs(a['grad'][index,j]).max(),lf_db=a['db'][index,j,0],si=json.dumps(a['si'][index,j].tolist())))
            tests.append(dict(model='C' if root==R else 'GNN',batch=p.stem,sha256=meta['sha256'],loss=dl,adam=ad,db=db_err,grad=grad_err,quantized=q_err,grad_max=abs(a['grad']).max(),min_db=a['db'].min(),states=a['loss'].size))
            group=frame[frame.batch==p.stem]
            assert len(group)==12
            for j in range(3):
                rule=rules[rules.start==j+1].reset_index(drop=True)
                for k,(info,dev) in enumerate(per_start(a,j,pools[t][0],rule,pools[t],pack['target_db'][i],f.numpy())):
                    r=group[(group.start==j+1)&(group.budget==T[k])].iloc[0]
                    assert r.selected==info['selected'] and r.init_uid==info['init_uid'] and r.best_iteration==info['best_iteration']
                    for key in ['rmse','core','nearest','k20','quant_hit','ever','projection_rate','weighted','blocked_ratio']:
                        assert np.isclose(float(info[key]),float(r[key]),rtol=1e-11,atol=1e-12)
                    for key in ['init_si','continuous_si','instant_si','quantized_si']:
                        assert np.array_equal(vec(info[key]),vec(r[key]))
                    for key,truth in zip(['initial_db','instant_db','continuous_db','quantized_db'],[a['db'][0,j],a['db'][T[k],j],a['db'][r.best_iteration,j],a['pred'][k,j]]):
                        assert np.array_equal(bundle[key][r.prediction_row],truth)
                    if root==G:
                        extra.append(dict(candidate_uid=r.candidate_uid,**{name:v for name,v in info.items() if name not in frame}))
                        cols=['batch','target_uid','short','topology','category','method','boundary','budget','start','init_uid','selected']
                        params.extend(dict(**r[cols].to_dict(),**item) for item in dev)
            best=np.sqrt(np.minimum.accumulate(a['loss'],axis=0))
            cv.append(dict(method=r.method,boundary=r.boundary,topology=t,category=r.category,target_uid=r.target_uid,curve=np.stack([best.min(1),best.mean(1),np.sqrt(loss).mean(1),rms(e).mean(1)],1)))
        print(root.name,'passed',flush=True)
    save('integrity',tests)
    save('path_extrema',alerts)
    save('gnn_extra',extra)
    save('gnn_diagnostics',params)
    curves=[]
    for (method,boundary),s in pd.DataFrame(cv).groupby(['method','boundary']):
        for name,g in [('Full',s),('Regular',s[s.category!='difficult']),('Difficult',s[s.category=='difficult'])]:
            m=np.mean(np.stack(g.curve),0)
            curves.append(pd.DataFrame(m,columns=['min_weighted','mean_best_weighted','instant_weighted','instant_full']).assign(method=method,boundary=boundary,scope=name,step=np.arange(2001)))
    save('convergence_curve',pd.concat(curves))
    assert jread(R/'run_metadata.json')['inputs']==signature()
    vr=pd.DataFrame(tests)[:160]
    write(R/'verification.json',dict(status='PASS',experiment=R.name,states=int(vr.states.sum()),updates=int(vr.states.sum()-480),trajectories=480,candidates=640,batches=len(vr),all_states_autograd=True,max_errors=vr[['loss','adam','db','grad','quantized']].max().to_dict(),historical='original preserved, see history.json',frozen=True,spectre=0,ocean=0))
if __name__=='__main__':audit()
