from .autodiff import *
from .soft import temp
from .feedback import trials
def vector(d):return np.linalg.norm(d)
def pack(g):return {m:v['gradient'] for m,v in g.items()}
def analyze(q,s,T):
    p=Plant(params(q),T,s)
    meta0=dict(**meta(q),snr=s)
    z={};rows=[];perf=[];errors=[]
    for m in METH:
        try:z[m]=evaluate(p,m)
        except (ValueError,FloatingPointError) as err:
            errors.append(dict(**meta0,method=m,reason=str(err),slope=p.sel.get('slope') if hasattr(p,'sel') else np.nan))
    if 'B' in z and 'C' in z:fair(z['B'],z['C'])
    if s=='20' and q.case in keys('focus'):
        dev=trials(None,p.g,p.ag[0],C['dev'],2,p.tf)
        axis=dev.time_unwrapped.mean()
        z['B_R2']=evaluate(p,'B_R2',axis)
        dev_lock=dev.lock.mean()
    else:dev_lock=np.nan
    w=pack(z)
    for m,j in z.items():
        for i,k in enumerate(ORDER):
            rows.append(dict(**meta0,method=m,parameter=k,gradient=j['gradient'][i],direct=j['direct'][i],timing=j['timing'][i],tau_gradient=j['derivative'][i],
                 abs_timing=abs(j['timing'][i]),flip=j['gradient'][i]*j['direct'][i]<-1e-16,si=params(q)[i],z=norm(params(q))[i]))
        perf.append(dict(**meta0,method=m,loss=j['loss'],tau=j['tau'],gain=j['gain'],wave_sha=j['waveform'],noise=j['noise'],
             norm=vector(w[m]),dl_dt=j['dt'],slope=j['slope'],forward_ms=j['forward_ms'],backward_ms=j['backward_ms'],
             search_ms=1000*(p.times['A'] if m=='A' else p.times['AG']+(p.times.get('root',0) if m in ['B','C'] else 0.))))
    if 'C' not in z or 'B' not in z:return rows,perf,dict(**meta0,valid=False),errors
    c=z['C'];dt=c['timing'];e=vector(dt);f=vector(w['B'])
    info=dict(**meta0,valid=True,d=p.d,gain=p.g,gap=p.rec['gap'],slope=c['slope'],residual=p.vote(p.tau)[0],
         activity=p.sel['activity'],dl_dt=c['dt'],delta=p.tau-p.ag[0],tau=p.tau,dt_norm=vector(c['derivative']),
         direct_norm=f,timing_norm=e,ratio=e/f if f>C['small'] else np.nan,cos_direct_timing=cosine(w['B'],dt),
         angle_deg=np.degrees(np.arccos(cosine(w['B'],dt))),flips=sum(w['B']*w['C']<-1e-16),
         dominant=ORDER[np.argmax(abs(dt))],loss_delta=z['B']['loss']-c['loss'],dev_lock=dev_lock,
         dev_tau=z.get('B_R2',{}).get('tau',np.nan),dev_cos=cosine(w['B'],w['B_R2']) if 'B_R2' in z else np.nan)
    for m in METH:
        info['norm_'+m]=vector(w[m]);info['loss_'+m]=z[m]['loss']
    for a1,b1 in [('A','B'),('A','C'),('AG','B'),('AG','C'),('B','C')]:
        info['cos_'+a1+'_'+b1]=cosine(w[a1],w[b1])
    return rows,perf,info,errors
def monte(q,T):
    p=Plant(params(q),T);u=p.data(p.tau,True)*p.g-Y
    h=noise06.transfer('P1',p.tf)
    rows=[]
    for i in range(8):
        base=noise06.shape(noise06.white(GRAD,i),'P1')*h*sigmas('20')*p.g
        y=fft.irfft(base*np.exp(2j*np.pi*noise06.F/56e9*p.tau))[640:131712:8]
        rows.append(dict(**meta(q),draw=i,expected=p.L(p.tau),mc=np.mean((u+y)**2),noise=p.power*p.g**2,sample_power=np.mean(y*y)))
    return rows
def run(r,d):
    T=temp(r);comp=[];times=[];stats=[];fail=[];mc=[]
    for q in core().itertuples():
        for s in DB if q.case in keys('focus') else ['20']:
            a1,b,c,f=analyze(q,s,T)
            comp+=a1;times+=b;stats.append(c);fail+=f
            if s=='20' and not f:mc+=monte(q,T)
        print(q.case,flush=True)
    dump(d,'gradient_components',comp);dump(d,'gradient_comparison',stats);dump(d,'gradient_losses',times)
    dump(d,'loss_monte_carlo',mc)
    dump(d,'gradient_failures',pd.DataFrame(fail,columns=['case','snr','method','reason','slope']))
    print(pd.DataFrame(stats).query("snr=='20'").groupby('slot')[['cos_B_C','ratio','delta','flips']].mean())
    if fail:return 'REVIEW'

