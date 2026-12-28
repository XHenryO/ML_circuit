from .v2 import *
from ..physical.base import state,response,zoh,run,channel,sequence,periodic_state
from ..physical.stage_a import modes,step,tails
from scipy import signal

def execute(out,smoke):
    import torch
    rep=set(csv(A/'representatives.csv').uid)
    co=[];ss=[];long=[];tail=[]
    f=np.geomspace(1e5,1e11,1201)
    tx=sequence(42,1)
    for t in K['expected']:
        a,z=load(t)
        x=torch.tensor(a[model(t)['order']].values)
        n,d,tau=coefficients(t,x)
        cuda=0
        if torch.cuda.is_available():
            g=coefficients(t,x[:64].cuda())
            cuda=max(err(v.cpu().numpy(),r[:64].numpy()) for v,r in zip(g,[n,d,tau]))
        ids=np.flatnonzero(a.uid.isin(rep))[:1] if smoke else np.arange(len(a))
        for lo in range(0,len(ids),100):
            ix=ids[lo:lo+100]
            ref=api(t)(x[ix],f)
            for j,i in enumerate(ix):
                uid=a.uid.iat[i]
                pair=tf(n[i].numpy(),d[i].numpy())
                H=ac(pair,f)
                refh=ref['H_complex'][j].numpy()
                delta=max(err(ten[i].numpy(),ref[k][j].numpy()) for ten,k in [(n,'numerator_coefficients'),(d,'denominator_coefficients')])
                eq=state(pair)
                q=f[::50]
                co.append(dict(uid=uid,polynomial=err(H,refh),max_abs=max(abs(H-refh)),coeff=delta,cuda64=cuda,
                    state=err(response(eq,q),H[::50])))
                poles=np.linalg.eigvals(eq[0]);zeros=np.roots(pair[0])
                rad=0;freq=0
                for fc in C['channels']:
                    system0=system(pair,fc)
                    joint=H[::50]*ac(channel(fc),q)
                    freq=max(freq,err(response(system0,q),joint))
                    sys8=zoh(system0,8)
                    rad=max(rad,abs(np.linalg.eigvals(sys8[0])).max())
                    p,r=modes(pair,fc)
                    L=tails(p,r)
                    tail.append(dict(uid=uid,fc=fc,**dict(zip(['L'+str(k) for k in C['tail']],L))))
                    if uid in rep:
                        u=np.repeat(tx,8)
                        v=periodic_state(system0,tx)[0,:-1]
                        y,e=run(sys8,u,v)
                        h,w=run(sys8,u[:2037],v)
                        other,_=run(sys8,u[2037:],w)
                        zero=run(sys8,u)[0]
                        gv=[]
                        for length in [80,4096,16384]:
                            init=periodic_state(system0,tx)[(80-length)%len(tx),:-1]
                            dif=run(sys8,np.zeros(16384*8),np.linalg.matrix_power(zoh(system0,1)[0],length)@init)[0]
                            gv.append(np.linalg.norm(dif)/np.linalg.norm(y[640:16464*8]))
                        long.append(dict(uid=uid,fc=fc,block=err(y,np.r_[h,other]),closure=max(abs(e-v)),s8_s64=err(y,periodic(system0,tx,64)[::8]),
                            guard80=gv[0],guard4096=gv[1],guard16384=gv[2],zero=err(zero,y)))
                    if fc==C['channels'][i%3]:
                        test=np.repeat(np.array([1.,0.,3.,-3.,-1.,1.,0.,-1.]),8)
                        y0=run(sys8,test)[0]
                        exact=np.convolve(step(p,r,np.arange(len(test))/8),np.diff(test,prepend=0.))[:len(test)]
                        stepdiff=err(y0,exact)
                        sdiff=err(y0,run(zoh(system0,64),np.repeat(test,8))[0][::8])
                ss.append(dict(topology=t,uid=uid,ctle=len(poles),joint=len(poles)+2,tau=tau[i].item(),slow_ui=-1/max(poles.real),
                    rhp_zeros=(zeros.real>0).sum(),damping=min(-poles.real/abs(poles)),rho=rad,dc=pair[0][-1]/pair[1][-1],
                    pz_gap=np.min(abs(poles[:,None]-zeros)/np.maximum(abs(poles[:,None]),abs(zeros))),
                    stable=bool(rad<1 and max(poles.real)<0 and tau[i]>0 and len(zeros)<len(poles)),joint_err=freq,step_err=stepdiff,grid=sdiff))
        print(t,len(ids),flush=True)
    for k,data in [('coefficient_validation',co),('state_space_validation',ss),('sps_convergence',long),('pulse_tail',tail)]:save(data,out/(k+'.csv'))
    u=pd.DataFrame(ss)
    save(u.groupby('topology').agg(dict(stable='sum',uid='size',rho='max',slow_ui='max',pz_gap='min',damping='min',rhp_zeros='sum')).reset_index(),out/'stability_summary.csv')
    z=pd.concat([pd.DataFrame(co).drop(columns='uid'),u[['joint_err','step_err','grid']],pd.DataFrame(long)[['block','closure','s8_s64']]],axis=1)
    print(z.max().to_dict(),flush=True)
    assert u.stable.all() and z.max().max()<=K['tol'] and np.isfinite(u.select_dtypes('number')).all().all()
    if not smoke:assert len(co)==20000 and len(long)==129

