from .base import *
from .audit import *
from ..cascade.receive import timing,Receiver
import time,sys,psutil
from scipy import fft

OLD=read(ROOT/'configs/e1_cascade/formal.json')
OPT=OLD['rx']
def select(a,z):
    ids={}
    def add(i,why):ids.setdefault(i,[]).append(why)
    for k,g in a.groupby(['difficulty','numeric_op_pass']):
        add(g.index[0],str(k))
    add((a.complex_nrmse-a.complex_nrmse.median()).abs().idxmin(),'median')
    for key in ['highest_pole_hz','pole_real_max','complex_nrmse','delay_rmse']:add(a[key].idxmax(),key)
    add(a.nearest_pz_rel.idxmin(),'near_pz')
    add(a.ref_min_relative_db.idxmin(),'dip')
    for i in a[a.sample_id.isin(['MP_4B_001097','MP_4A_000653','MP_4B_003834'])].index:add(i,'prior')
    return ids

def modes(h,fc):
    n,d=map(np.polymul,h,channel(fc))
    p=np.roots(d)
    r=np.polyval(n,p)/(p*np.polyval(np.polyder(d),p))
    return p,r

def step(p,r,t):
    return (np.expm1(np.maximum(0,t[:,None])*p)@r).real

def tails(p,r,s=8):
    # Samples 0..s-1 are step. From 1 UI onward p[k]=sum b_i exp(p_i(k/s-1)).
    b=np.expm1(p)*r
    q=p[:,None]+p
    mat=-np.outer(b,b)/np.expm1(q/s)
    den=(step(p,r,np.arange(s)/s)**2).sum()+mat.real.sum()
    assert den>0
    return np.sqrt(np.maximum(0,(np.exp((np.array(C['tail'])[:,None,None]-1)*q)*mat).real.sum((1,2)))/den)

def short(t,a,z,f,sel,smoke,tab):
    import torch as T
    m=frozen()
    ix=list(sel) if smoke else np.arange(len(a))
    x=a[m.REGISTRY[t]['order']].to_numpy()[ix]
    for j in range(0,len(x),128):
        ind=ix[j:j+128]
        X=T.tensor(x[j:j+128])
        obj=adapter(t,V,X,f)
        hb=obj['H_complex'].numpy()
        dm=abs((m.evaluate(t,X,T.tensor(f))-obj['magnitude_db']).numpy()).max(1)
        dif=[]
        for key,name in zip(['n','d','tau','full_d'],['numerator_coefficients','base_denominator','tau','denominator_coefficients']):
            diff=abs(obj[name].numpy()-z[key][ind])
            dif.append((diff/np.maximum(1e-280,abs(z[key][ind]))).reshape(len(ind),-1).max(1))
        for l,i in enumerate(ind):
            uid=a.uid.iat[i]
            pair=tf(z['n'][i],z['full_d'][i])
            ref=ac(pair,f)
            batch=err(hb[l],ref)
            eq=state(pair)
            pp=np.linalg.eigvals(eq[0])
            zz=np.roots(pair[0])
            fc=C['channels'][i%3]
            hh=f[::50]
            es=response(eq,hh)
            tab['coefficient_validation'].append(dict(uid=uid,topology=t,mag_db=dm[l],relative=batch,
                absolute=abs(hb[l]-ref).max(),coeff_relative=max(u[l] for u in dif),ss_relative=err(es,ref[::50])))
            top=0
            slow=0
            for fc in C['channels']:
                sys=joint(state(channel(fc)),eq)
                ans=ac(channel(fc),hh)*ref[::50]
                got=response(sys,hh)
                top=max(top,err(got,ans))
                disc=zoh(sys,8)
                rho=max(abs(np.linalg.eigvals(disc[0])))
                slow=max(slow,rho)
                p,r=modes(pair,fc)
                tail=tails(p,r)
                tab['pulse_tail_summary'].append(dict(uid=uid,fc=fc,time_ui=-1/max(p.real),dc=ref[0].real,
                    **dict(zip(['L'+str(L) for L in C['tail']],tail))))
                if fc!=C['channels'][i%3]:continue
                pattern=np.array([1.,0.,-3.,1.,3.,-1.,0.,0.])
                ref8=run(disc,np.repeat(pattern,8))[0]
                # Independent closed-form step superposition at identical physical times
                step8=step(p,r,np.arange(len(ref8))/8)
                truth=np.convolve(step8,np.repeat(np.diff(pattern,prepend=0.)[:,None],8,axis=1).ravel()*np.tile([1,0,0,0,0,0,0,0],len(pattern)))[:len(ref8)]
                fine=run(zoh(sys,64),np.repeat(pattern,64))[0][::8]
                tab['common_time_validation'].append(dict(uid=uid,fc=fc,absolute=abs(ref8-truth).max(),nrmse=err(ref8,truth),s8_s64=err(ref8,fine)))
            tab['continuous_cascade_validation'].append(dict(uid=uid,order=len(pp)+2,worst_fc=top))
            tab['state_space_validation'].append(dict(uid=uid,topology=t,order=len(pp),tau=z['tau'][i],pole_max=max(pp.real)*RS,
                min_damping=min(-pp.real/abs(pp)),rhp_zeros=(zz.real>0).sum(),nearest_pz=a.nearest_pz_rel.iat[i],
                high_hz=max(abs(pp))*RS/(2*np.pi),relative_degree=len(pp)-len(zz),rho8=slow,
                stable=max(pp.real)<0 and slow<1 and z['tau'][i]>0,dc_sign=np.sign(ref[0].real)))
    print(t,'all short checks',len(ix),flush=True)

def gradients(t,a,z,index,tab,device):
    import torch as T
    par=frozen().REGISTRY[t]['order']
    x=T.tensor(a[par].values[index],device=device)
    tx=T.tensor(sequence(42,0)[:256],device=device)
    def obj(logx):
        return differentiable(t,logx.exp(),20,8,tx).square().mean(1)
    q=x.log().requires_grad_()
    start=time.perf_counter()
    value=obj(q)
    grad=T.autograd.grad(value.sum(),q)[0]
    dt=time.perf_counter()-start
    with T.no_grad():
        solo=differentiable(t,x[:1],20,8,tx)
        wave=differentiable(t,x,20,8,tx)
        for l,i in enumerate(index):
            ss=system(tf(z['n'][i],z['full_d'][i]),20)
            ref=run(zoh(ss,8),np.repeat(tx.cpu().numpy(),8))[0]
            tab['batch'].append(dict(uid=a.uid.iat[i],torch_numpy=err(wave[l].cpu().numpy(),ref),batch_single=err(solo[0].cpu().numpy(),wave[0].cpu().numpy())))
        if T.cuda.is_available():
            w=differentiable(t,x.cuda(),20,8,tx.cuda())
            tab['gpu'].append(dict(topology=t,cpu_gpu=err(w.cpu().numpy(),wave.numpy()),mib=T.cuda.max_memory_allocated()/2**20))
        for step_ in (1e-4,1e-5,1e-6):
            for j,name in enumerate(par):
                e=T.zeros_like(x)
                e[:,j]=step_
                fd=(obj(q+e)-obj(q-e))/(2*step_)
                for b,i in enumerate(index):
                    g,u=grad[b,j].item(),fd[b].item()
                    diff=abs(g-u)
                    sc=diff/max(abs(g),abs(u),1e-11)
                    tab['gradient_validation'].append(dict(uid=a.uid.iat[i],topology=t,parameter=name,step=step_,autograd=g,fd=u,absolute=diff,
                        scaled=sc,near_zero=abs(g)<1e-8,same_direction=u*g>=0,ok=diff<=1e-8 or sc<=1e-4,batch_time_s=dt))

def perf(t,a,z,i,tab):
    import torch as T
    x=T.tensor(a[frozen().REGISTRY[t]['order']].values[i:i+1])
    h=tf(z['n'][i],z['full_d'][i])
    ss=system(h,20)
    def cost(name,fn,n=1,s=8,b=1,reps=3):
        ds=[]
        for _ in range(reps):
            start=time.perf_counter()
            fn()
            ds.append(time.perf_counter()-start)
        tab['performance_benchmark'].append(dict(topology=t,item=name,n=n,s=s,batch=b,ms=np.median(ds)*1000,
            candidates_s=b/np.median(ds),rss_mib=psutil.Process().memory_info().rss/2**20))
    for b in [1,64]:cost('circuit_to_model',lambda:adapter(t,V,x.expand(b,-1),[28e9]),b=b)
    cost('state',lambda:state(h))
    eq=state(h)
    ch=state(channel(20))
    cost('joint',lambda:joint(ch,eq))
    cost('zoh',lambda:zoh(ss,8))
    for s in [8,16,32,64]:
        for k,n in enumerate(C['length']):
            tx=sequence(42,k)
            cost('periodic_forward',lambda:periodic(ss,tx,s),n,s)
            y=periodic(ss,tx,s)
            cost('timing',lambda:timing(y,tx[80:80+n],80,s,OPT),n,s)
            pulse=run(zoh(ss,s),np.repeat(np.r_[1.,np.zeros(64)],s))[0]
            cost('eye',lambda:Receiver(y,tx[80:80+n],80,s,pulse,OPT).measure((s,1.,0.)),n,s)
    for n in [256,4096,16384]:
        tx=T.tensor(sequence(42,1)[:n])
        q=x.log().requires_grad_()
        tm=time.perf_counter()
        y=differentiable(t,q.exp(),20,8,tx)
        elapsed=time.perf_counter()-tm
        tm=time.perf_counter()
        T.autograd.grad(y.square().mean(),q)
        back=time.perf_counter()-tm
        tab['performance_benchmark'].append(dict(topology=t,item='dynamic',n=n,s=8,batch=1,ms=(elapsed+back)*1000,forward_ms=elapsed*1000,backward_ms=back*1000,candidates_s=1/(elapsed+back),rss_mib=psutil.Process().memory_info().rss/2**20))


def fine_cal(v,obs,t,s):
    # Exact evaluation at fractional UI phases using sufficient statistics
    best=None
    for k in range(10):
        X=v[80+k:80+k+len(t)]
        mean=X.mean(0)
        X=X-mean
        weights=obs if k<9 else obs[:1]
        cov=weights@(X.T@t)
        var=np.sum(weights*(weights@(X.T@X)),axis=1)
        j=np.argmax(cov**2/var)
        a=cov[j]/var[j]
        val=cov[j]*a
        if best is None or val>best[0]:best=(val,k*s+j,a,t.mean()-a*weights[j]@mean)
    return best[1:]

def longcase(uid,pair,fc,seed,tab,dense):
    ss=system(pair,fc)
    x,u=[sequence(seed,k) for k in (0,1)]
    vc,v=periodic_state(ss,x),periodic_state(ss,u)
    t=x[80:4176]
    label=u[80:16464]
    p,r=modes(pair,fc)
    tag=dict(uid=uid,fc=fc,seed=seed)
    fine=1024
    obs=rows(ss,fine)
    best=fine_cal(vc,obs,t,fine)
    baseline=v[80+best[0]//fine:16464+best[0]//fine]@obs[best[0]%fine]*best[1]+best[2]
    disc=zoh(ss,8)
    tx=np.repeat(u,8)
    direct,end=run(disc,tx,v[0,:-1])
    cut=len(tx)//2+7
    left,b=run(disc,tx[:cut],v[0,:-1])
    right,end2=run(disc,tx[cut:],b)
    reset=run(disc,tx[cut:])[0]
    fast=(v@obs[::128].T).ravel()
    tab['block_consistency'].append(dict(**tag,block_error=err(np.r_[left,right],direct),state_end=err(end2,end),
        reset_error=err(reset,right),periodic_error=err(direct,fast),state_peak=abs(v[:,:-1]).max(),closure=abs(end-v[0,:-1]).max()))
    time_ui=np.arange(8192*8)/8
    imp=step(p,r,time_ui)-step(p,r,time_ui-1)
    full_tails=tails(p,r)
    if seed==42:
        ii=np.unique(np.r_[np.arange(512),np.geomspace(512,len(imp)-1,240).astype(int)])
        for j,st in zip(ii,step(p,r,time_ui[ii])):
            tab['pulse_examples'].append(dict(**tag,ui=time_ui[j],step=st,pulse=imp[j],run_plus3=3*st,run_minus3=-3*st,run_zero_after3=3*(pair[0][-1]/pair[1][-1]-st)))
        t2=step(p,r,np.arange(512*8)/8)
        win=run(disc,np.r_[np.ones(8),np.zeros(4088)])[0]
        tail_denom=np.dot(imp,imp)/(1-full_tails[-3]**2)
        tab['tail_check'].append(dict(**tag,pulse_error=err(win,imp[:4096]),tail64=abs(full_tails[1]-np.sqrt((imp[512:]@imp[512:])/tail_denom+full_tails[-3]**2))))
    for s in [8,16,32,64,128]+([512,1024] if dense else []):
        W=obs[::fine//s]
        cal=fine_cal(vc,W,t,s)
        y=(v@W.T).ravel()
        kernel=run(zoh(ss,s),np.repeat(np.r_[1.,np.zeros(65)],s))[0]
        rx=Receiver(y,label,80,s,kernel,OPT)
        for mode,fit in dict(fixed=(s//2,1.,0.),shared=(int(np.floor(best[0]*s/fine+.5)),*best[1:]),own=cal).items():
            if s>=512 and mode!='own':continue
            val,z,_=rx.measure(fit)
            ref=baseline if mode!='fixed' else fast[80*8+4:16464*8:8]
            tab['sps_convergence'].append(dict(**tag,s=s,rx=mode,nrmse=err(z,ref),time_error=abs(val['time_ui']-best[0]/fine),**val))
        if s==8:
            base=val
            a=zoh(ss,1)[0]
            for L in [0]+C['tail']:
                start=(80-L)%len(u)
                delta=-np.linalg.matrix_power(a,L)@v[start,:-1]
                dy=run(disc,np.zeros((len(label)+12)*8),delta)[0]
                alt=y.copy()
                alt[640:640+len(dy)]+=dy
                q,_,_=Receiver(alt,label,80,8,kernel,OPT).measure(cal)
                tab['guard_convergence'].append(dict(**tag,L=L,initial_error=abs(delta).max(),nrmse=err(alt[640:16464*8],y[640:16464*8]),
                    abs_max=abs(dy).max(),**{key:abs(base[key]-q[key]) for key in ['eh','ew','mse','ber']}))
            curs=imp[cal[0]::8]
            for rad in [24,48,64,128,256,512,1024,2048,4096]:
                tab['isi_window'].append(dict(**tag,L=rad,tail_isi=np.sum((curs[rad+1:]/curs[0])**2)))
        del y,rx
    if seed==42:
        for j in range(128):
            tab['trace'].append(dict(**tag,ui=j/8,m3=direct[j+640],fractional=fast[j+640],analytic_pulse=imp[j],discrete_pulse=win[j]))

def experiment(out,info):
    from collections import defaultdict
    import torch as T
    info['packages'].update(torch=T.__version__,gpu=T.cuda.get_device_name() if T.cuda.is_available() else 'off')
    smoke=info['profile']=='smoke'
    tab=defaultdict(list)
    for t in frozen().REGISTRY:
        a,z=load(t)
        f=np.geomspace(1e5,1e11,1201)
        ids=select(a,z)
        if smoke:ids=dict(list(ids.items())[:1])
        short(t,a,z,f,ids,smoke,tab)
        gradients(t,a,z,list(ids)[:4],tab,'cpu')
        if not smoke:perf(t,a,z,next(iter(ids)),tab)
        for k,(i,why) in enumerate(ids.items()):
            uid=a.uid.iat[i]
            tab['representatives'].append(dict(uid=uid,index=i,reason='|'.join(why),op=a.numeric_op_pass.iat[i],difficulty=a.difficulty.iat[i]))
            pair=tf(z['n'][i],z['full_d'][i])
            for fc in ([20] if smoke else C['channels']):
                hz=f[::4]
                h=ac(pair,hz)*ac(channel(fc),hz)
                g=response(system(pair,fc),hz)
                for j in range(len(h)):
                    tab['freq_examples'].append(dict(uid=uid,fc=fc,hz=hz[j],direct_r=h[j].real,direct_i=h[j].imag,state_r=g[j].real,state_i=g[j].imag))
                for seed in C['seeds'] if not smoke and (k==0 or 'prior' in why) else [42]:
                    longcase(uid,pair,fc,seed,tab,not smoke and seed==42 and (k==0 or 'prior' in why or 'pole_real_max' in why))
        print(t,'long sequence complete',flush=True)
    for key,g in tab.items():
        tab[key]=pd.DataFrame(g)
        tab[key].to_csv(out/(key+'.csv'),index=False)
    limits={'coefficient_validation':['mag_db','relative','ss_relative','coeff_relative'],'continuous_cascade_validation':['worst_fc'],
        'common_time_validation':['nrmse','s8_s64'],'block_consistency':['block_error','state_end','periodic_error','closure'],
        'tail_check':['pulse_error','tail64'],'batch':['batch_single','torch_numpy']}
    if 'gpu' in tab:limits['gpu']=['cpu_gpu']
    maxima={k:tab[name][k].max() for name,keys in limits.items() for k in keys}
    info['maxima']=maxima
    print(maxima,flush=True)
    st=tab['state_space_validation']
    st.groupby('topology').agg({'uid':'size','stable':'sum','rho8':'max','pole_max':'max','high_hz':'max','rhp_zeros':'sum'}).to_csv(out/'stability_summary.csv')
    grad=tab['gradient_validation']
    gate=all(np.isfinite(tab[name][keys]).all().all() for name,keys in limits.items()) and max(maxima.values())<=C['limit']
    info['gate']=bool(gate and st.stable.all() and grad.loc[grad.step==1e-5,'ok'].all() and np.isfinite(tab['sps_convergence'].mse).all()
        and tab['pulse_tail_summary'].L32768.max()<1e-8 and tab['guard_convergence'].query('L==32768').nrmse.max()<1e-8)
    if not info['gate']:raise ArithmeticError('A gate failed, see run tables')

