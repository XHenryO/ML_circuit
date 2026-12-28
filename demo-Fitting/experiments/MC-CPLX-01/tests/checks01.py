from lm import *
def smoke(R):
    assert not (R/'lock.json').exists()
    verify(read(R/'audit.json'))
    records=[]
    for t in REG:
        for dev in dict.fromkeys(['cpu',DEV]):
            T.manual_seed(42)
            d,val=data(t,dev,True)
            x,f,r,_=d
            p=v1(t).to(dev);p0=prior(t).to(dev)
            W=weights(r,f)
            a=p.clone().requires_grad_()
            h,ok=call(t,x,f,a)
            assert ok
            err=(e1.predict_complex(t,x,f)['H_complex']-h).abs().max().item()
            assert err<1e-11
            for band in [False,True]:
                ww=weights(r,f,band)
                for group in (['A0','A1','A2','A3','A4','A5'] if not band else ['A5']):
                    ab=C['groups'][group]
                    z=losses(h,r,ww,a,p0,ab)
                    assert T.isfinite(z).all()
                    g=T.autograd.grad(z[-1],a,retain_graph=True)[0]
                    pg=T.autograd.grad(z[1],a,retain_graph=True)[0].norm().item()
                    mat,b=normal(t,x,f,r,ww,p,p0,ab,16)
                    calc=2*(b+C['ridge']*(p-p0))/A**2
                    diff=float((g-calc).norm()/g.norm().clamp_min(1))
                    assert pg>0 and diff<1e-8 and T.isfinite(mat).all(),(t,group,diff)
                    q,mu,n,it,dl=step(t,d,ww,p,p0,ab,.001,float(z[-1].item()),16)
                    assert dl>0 and T.isfinite(q).all()
                    stats=inspect(t,val,weights(val[2],f,band),q,p0,ab)
                    assert stats and np.isfinite(list(stats.values())).all()
                    records.append(dict(topology=t,device=dev,group=group,band=band,e1_diff=err,phase_grad=pg,grad_diff=diff,update=(q-p).norm().item(),decrease=dl,**stats))
            print('smoke',t,dev,records[-1]['grad_diff'],flush=True)

    angles=T.tensor([math.pi-1e-5,-math.pi+1e-5,0.,math.pi],dtype=T.float64)
    z=T.exp(1j*angles)
    assert abs((z[0]-z[1]).abs().square()-4e-10)<1e-17 and abs((z[2]-z[3]).abs().square()-4)<1e-14
    tiny=z[None,:]*T.tensor([1.,1e-13,1.,.01])
    assert T.isfinite(losses(tiny,tiny,weights(tiny,T.arange(4)),p.cpu(),p.cpu(),(1,1))).all()
    table(R/'smoke.csv',records)
    print('smoke passed',len(records))

