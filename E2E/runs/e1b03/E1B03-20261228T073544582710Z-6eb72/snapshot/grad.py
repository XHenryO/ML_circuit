"""Differentiable periodic solution including the initial state's parameter derivative."""
from .v2 import *
from ..physical.base import torch_state,RS,channel,polynomials,sequence
from ..physical.reference import grid,response_grid,synth,symbols
from scipy import signal
from scipy.spatial.distance import cdist
import torch as T

NAMES=['power','fixed','affine','isi']
def powers(a,n):
    result=[a]
    while 2**len(result)<n:result.append(result[-1]@result[-1])
    return result
def forward(t,fc,logx,d,gain,bias,full=False):
    x=logx.exp()
    n,den,_=coefficients(t,x)
    def scale(v):return v*v.new_tensor([RS**k for k in range(v.shape[1])])
    a,b,c,_=torch_state(scale(n),scale(den))
    m=len(x)
    w=2*np.pi*fc/56
    top=a.new_tensor([[-w*np.sqrt(2),-w*w],[1.,0.]]).expand(m,2,2)
    mat=T.cat((T.cat((top,a.new_zeros(m,2,a.shape[1])),2),T.cat((b@a.new_tensor([[0.,w*w]]),a),2)),1)
    B=a.new_zeros(m,mat.shape[1],1)
    B[:,0,0]=1.
    aug=T.cat((T.cat((mat,B),2),mat.new_zeros(m,1,mat.shape[1]+1)),1)
    # similarity scaling by fixed powers of two, held constant in all directions
    s=a.new_tensor([1.,1.]+[2.**(k-1) for k in reversed(range(a.shape[1]))]+[1.])
    E=T.matrix_exp((aug/s[:,None])*s/64)
    R=T.cat((a.new_zeros(m,1,2),c,a.new_zeros(m,1,1)),2)*s
    for k in range(6):
        R=T.cat([R,R@E],1)
        E=E@E
    A=E[:,:-1,:-1]
    B=E[:,:-1,-1:]
    P=powers(A,18432)
    def states(k,N):
        # (I-A^N)^-1 B is the state just AFTER the 1-UI pulse.
        eye=T.eye(A.shape[1],dtype=A.dtype)
        v=T.linalg.solve(eye-T.linalg.matrix_power(A,N),B)
        for p in P:
            v=T.cat((v,p@v),2)
            if v.shape[2]>=N:break
        h=T.cat([v[:,:,N-1:N],v[:,:,:N-1]],dim=2)
        u=T.as_tensor(sequence(42,k),dtype=T.float64)
        Z=T.fft.irfft(T.fft.rfft(h)*T.fft.rfft(u),n=N)
        return T.cat((Z,u.expand(m,1,N)),1),h,u
    v,h,tx=states(1,18432)
    cal,_,x0=states(0,5120)
    j,phase=divmod(d,64)
    r=R[:,phase:phase+1]
    def sample(H,count):return (r@H[:,:,80+j:80+j+count]).squeeze(1)
    z=sample(v,16384)
    z0=sample(cal,4096)
    ref=tx[80:16464]
    target=x0[80:4176]
    zm=z0.mean(1,keepdim=True)
    du=z0-zm
    a0=(du*(target-target.mean())).sum(1,keepdim=True)/du.square().sum(1,keepdim=True)
    mse=((z*gain+bias-ref)**2).mean(1)
    affine=((a0*(z-zm)+target.mean()-ref)**2).mean(1)
    u=v[:,:,80:16464]
    power=((u@u.transpose(1,2))*(R.transpose(1,2)@R)).sum((1,2))/(16384*64)
    pos=T.arange(j-24,j+25)
    curs=(r[:,:,:-1]@h[:,:,pos]).squeeze(1)+r[:,:, -1]*(pos==0)
    isi=(T.cat([curs[:,:24],curs[:,25:]],1)/curs[:,24:25]).square().sum(1)
    losses=T.stack([power,mse,affine,isi],1)
    if full:return losses,z,z0
    return losses

def design_set(root):
    state=csv(root/'A/state_space_validation.csv')
    tab=csv(root/'stats/per_design_metrics/g64.csv')
    candidates=tab.groupby('uid').V2_cal_mse.mean()
    items=[]
    for t,d in designs().query('numeric_op_pass').groupby('topology'):
        d=d.merge(state[['uid','damping','slow_ui','pz_gap','tau']],on='uid')
        lo,hi=limit(t)
        x=d[model(t)['order']].values
        d['margin']=np.minimum(np.log(x/lo),np.log(hi/x)).min(axis=1)
        d['loss']=d.uid.map(candidates)
        d=d[d.margin>2e-4]
        groups=[]
        for key0 in ['Regular','Difficult']:
            groups.append((key0,d[d.difficulty==key0]))
        for field,asc in [('loss',True),('margin',True),('slow_ui',False),('damping',True),('pz_gap',True),('tau',False)]:
            groups.append((field,d.sort_values(field,ascending=asc)))
        for fc in C['channels']:
            groups.append(('cal'+str(fc),d.assign(fc_loss=d.uid.map(tab[tab.fc==fc].set_index('uid').V2_cal_mse)).sort_values('fc_loss')))
        groups.append(('high_drop',d.sort_values('drop_v',ascending=False)))
        used=set()
        for why,g in groups:
            r=g[~g.uid.isin(used)].iloc[0]
            used.add(r.uid)
            items.append(dict(topology=t,uid=r.uid,difficulty=r.difficulty,reason=why,margin=r.margin,op=True))
    return pd.DataFrame(items)
def raw_sample(h,f,fc,d):
    # Evaluate exact same P3 Fourier coefficients by a polyphase sum at only one phase
    u,U=symbols(42,1)
    n=len(u)
    g,w=grid(n,fc)
    spec=response_grid(f,h,g)*w*np.tile(U,2)[:len(w)]
    j,k=divmod(int(d),64)
    z=spec*np.exp(2j*np.pi*np.arange(len(w))*k/(64*n))
    arr=np.zeros(n,complex)
    arr[:]=z[:n]
    arr[:len(z)-n]+=z[n:]
    return (2*np.fft.ifft(arr).real-z[0].real/n)[80+j:16464+j]
def execute(out,smoke):
    T.set_num_threads(1)
    root=out.parent
    df=design_set(root)
    save(df,out/'gradient_cohort.csv')
    src=csv(root/'stats/per_seed_metrics/g64_42.csv').set_index(['uid','fc'])
    rng=np.random.default_rng(K['random'])
    tests=[];checks=[];neighbors=[]
    for t,cohort in df.groupby('topology'):
        a,z=load(t)
        f,H,ids=ac_data(t)
        order=model(t)['order']
        lo,hi=limit(t)
        xx=a[order].values
        prior=np.log(xx[a.split=='train']).std(0)
        pos=pd.Index(ids)
        for record in cohort.itertuples():
            i=pos.get_loc(record.uid)
            mu=np.log(xx[i])
            domain=(a.numeric_op_pass & a.stage.eq(a.stage.iat[i]) & a.sampling_group.eq(a.sampling_group.iat[i]) & a.split.eq('test'))
            domain&=((xx>=lo)&(xx<=hi)).all(1)
            distance=np.linalg.norm((np.log(xx)-mu)/prior,axis=1)
            idx=np.flatnonzero(domain&(distance>0))
            near=idx[np.argsort(distance[idx])[:5]]
            x=T.tensor(mu[None],requires_grad=True)
            dx=rng.standard_normal((2,len(mu)))
            directions=np.vstack([np.eye(len(mu)),dx/np.linalg.norm(dx,axis=1)[:,None]])
            vec=T.from_numpy(directions)
            for fc in C['channels']:
                st=time.perf_counter()
                base=src.loc[(record.uid,fc),:]
                d=int(round(base.V2_own_time*64))
                g,b=base.V2_own_gain,base.V2_own_bias
                tag=dict(topology=t,uid=record.uid,fc=fc,seed=42,s=64,d=d)
                # Separate NumPy M3 forward before requesting any gradient.
                pair=pairs(t,a,z,[i])[0][1]
                ss=system(pair,fc)
                ref=sequence(42,1)[80:16464]
                v=periodic(ss,sequence(42,1),64)
                vc=periodic(ss,sequence(42,0),64)
                sample=v[80*64+d:16464*64+d:64]
                cal=vc[80*64+d:4176*64+d:64]
                u=raw_sample(H[i],f,fc,d)
                mse=lambda y:np.mean((y*g+b-ref)**2)
                amp=np.mean(v[80*64:16464*64]**2)
                losses,y,yc=forward(t,fc,x,d,g,b,True)
                observed=np.array([amp,mse(sample),mse(sample),base.V2_own_isi])
                with T.no_grad():
                    e=err(y.numpy()[0],sample)
                    ec=err(yc.numpy()[0],cal)
                    eb=max(abs(losses.numpy()[0]-observed))
                assert max(e,ec,eb,abs(mse(sample)-base.V2_own_mse))<=K['tol'],(tag,e,ec,eb)
                jac=T.stack([T.autograd.grad(losses[0,k],x,retain_graph=k!=3)[0][0] for k in range(4)])
                ad=(vec@jac.T).numpy()
                assert np.isfinite(ad).all()
                with T.no_grad():
                    for step in K['step']:
                        both=T.cat([x+step*vec,x-step*vec])
                        assert np.all((both.exp().numpy()>lo)&(both.exp().numpy()<hi))
                        y1,y2=forward(t,fc,both,d,g,b).chunk(2)
                        fd=((y1-y2)/(2*step)).numpy()
                        for m,name in enumerate(NAMES):
                            aa,bb=ad[:,m],fd[:,m]
                            nn=len(order)
                            cosine=(aa[:nn]@bb[:nn])/max(1e-30,np.linalg.norm(aa[:nn])*np.linalg.norm(bb[:nn]))
                            for k,param in enumerate(order+['dir0','dir1']):
                                av,fv=aa[k],bb[k]
                                delta=abs(av-fv)
                                scaled=delta/max(abs(av),abs(fv),1e-11)
                                tests.append(dict(**tag,objective=name,step=step,direction=param,ad=av,fd=fv,absolute=delta,scaled=scaled,
                                    same_sign=av*fv>0,tiny=abs(av)<1e-8,cosine=cosine,ok=delta<=1e-8 or scaled<=1e-4))
                checks.append(dict(**tag,wave=e,cal=ec,objective=eb,gradient_s=time.perf_counter()-st,neighbors=len(near)))
                if len(near):
                    for j,p in zip(near,pairs(t,a,z,near)):
                        w=periodic(system(p[1],fc),sequence(42,1),64)
                        change=mse(w[80*64+d:16464*64+d:64])-mse(sample)
                        true=mse(raw_sample(H[j],f,fc,d))-mse(u)
                        grad=jac[1].numpy()@(np.log(xx[j])-mu)
                        neighbors.append(dict(**tag,neighbor=ids[j],distance=distance[j],grad=grad,model=change,ac=true,
                            grad_model=grad*change>0,grad_ac=grad*true>0,model_ac=change*true>0))
            print(t,record.reason,len(tests),round(checks[-1]['gradient_s'],3),flush=True)
        del H
        save(tests,out/'gradient_validation.csv')
        save(checks,out/'gradient_forward.csv')
        save(neighbors,out/'gradient_direction_validation.csv')
    assert len(df)==48 and len(tests)==(6+7+8+11+8)*12*3*4*3
    test=pd.DataFrame(tests)
    print(test.groupby('step').ok.agg(['sum','size']))

