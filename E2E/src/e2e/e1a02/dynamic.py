"""Frozen post-training P2 and dynamic R2. Actual stored inputs, one reset per trial."""
from .common import *
from ..e1b06c01.feedback import track,synchronize,SYNC,score,W,add_stats,diagnose
from ..e1b06b.receiver import search as phase_search
from ..e1b06b.interpolation import sample as interpolate
from ..e1b04b.paths import spectrum_stats

MEAN='mse ber ser eh1 eh2 eh3 eye_height eye_width time_unwrapped jitter lock first_lock residual_ppm acq_mse full_mse acq_ber full_ber'.split()
TOTAL='bit_errors symbol_errors total_bits slip reloss capture_slip false_lock acq_bit_errors acq_total_bits full_bit_errors full_total_bits'.split()
def metrics(g):
    z={n:g[n].mean() for n in MEAN}
    z.update({n:int(g[n].sum()) for n in TOTAL})
    z.update(capture_failures=int(g.capture_failure.sum()),lock_offset_ui=g.lock_offset_ui.mean(),total_symbols=int(g.total_bits.sum()/2))
    return dict(z,runs=len(g),success=int(g.lock.sum()),phase_mod=z['time_unwrapped']%1)

def calibrate(tf):
    need(max(np.roots(tf[1]).real)<0,'unstable')
    h=a.ac(tf,FREQ)
    u=a.reference(FREQ,h,CAL);m=choose(u)
    ag=phase_search(u,a.target(CAL),m['time'],m['gain'])[0]['R1-G']
    return h,dict(gain=m['gain'],r0_d=m['d'],ag_delay=ag[1],ag_mse=ag[0],r0_gap=m['gap'],
        noise_gain=noise06.factor(noise06.transfer('P2',h),'P2'),**spectrum_stats(h))

def run_one(row,d,inputs):
    start=tick()
    slot,it=row['slot'],row['iteration']
    key=f'{slot:03}_{it:02}'
    if slot==0:
        from .free import plant_tf
        tf=plant_tf(np.array(read(d.parent/'02_target/free_equalizer_final.json')['coordinate']))
    else:
        x=params(row)
        need(legal(x) and param_hash(x)==row['parameter_hash'],'checkpoint hash')
        tf=a.pair(x)
    h,fit=calibrate(tf)
    if slot==0:assert digest(h)==row['parameter_hash']
    info=dict(slot=slot,iteration=it,path='P2',route=row['route'],parameter_hash=row['parameter_hash'],response_hash=digest(h),**fit)
    c,b,_=sig.spectra(N,(FREQ,h))
    out=[]
    for group in ['test','confirm']:
        for seed in P[group]:
            _,s,w=inputs[seed]
            y=sig.signal(s,c)
            for rep in range(8):
                z=fit['gain']*(y+sig.noise(w[rep],b)*sigmas('20'))
                for ph in conf['phases']:
                    trace=track(z,CAP+STEADY+48,ph,0,conf['kp'],conf['ki'])
                    u,delta,data=synchronize(trace,s,CAP,STEADY,1.,fit['ag_delay'])
                    met=score(z,s,delta,data,CAP,STEADY,W,True)
                    out.append(dict(cohort=group,seed=seed,rep=rep,initial=ph,**dict(zip(SYNC,u,strict=True)),
                                    **add_stats(met),failure=diagnose(u,CAP+STEADY)))
                    if slot in [0,4,5,6] and (it in [0,50] or slot in [0,6]) and seed==Q['eye']['seed'] and rep==0 and ph==0:
                        idx=CAP+np.arange(1024)
                        dt=np.arange(-32,33)/32
                        samples=interpolate(z,(80+idx[:,None]+delta[idx,None]+dt).ravel()).reshape(len(idx),-1)
                        np.testing.assert_allclose(samples[:,32],data[idx],rtol=0,atol=1e-7)
                        dump(d/'eyes',group+'_'+key,pd.DataFrame(dict(seed=seed,rep=rep,initial=ph,ui=idx,
                            symbol=s[80+idx],clock_ui=delta[idx],sample=data[idx],**{f'v{i}':samples[:,i] for i in range(65)})))
    raw=pd.DataFrame(out)
    need(len(raw)==384 and np.isfinite(raw.mse).all() and raw.total_bits.eq(32768).all() and raw.min_spacing.gt(0).all(),key)
    need(not raw.duplicated(['seed','rep','initial']).any(),'pairing')
    raw['capture_failure']=(raw.first_lock<=0)|(raw.first_lock>CAP)
    raw['lock_offset_ui']=diffphase(raw.time_unwrapped-fit['ag_delay'])
    dump(d/'trials',key,raw)
    info['elapsed_s']=tick()-start
    p=np.unwrap(np.angle(h))
    dump(d/'ac',key,pd.DataFrame(dict(frequency_hz=FREQ,re=h.real,im=h.imag,db=20*np.log10(abs(h)),
        phase_deg=np.degrees(p),gd_ps=-np.gradient(p,FREQ)/(2*np.pi)*1e12)))
    m=[];draw=[]
    for group,g in raw.groupby('cohort'):
        need(len(g)==192,group)
        m.append(dict(info,cohort=group,**metrics(g)))
        for rep,q in g.groupby('rep'):
            need(len(q)==24,rep)
            draw.append(dict(info,cohort=group,rep=rep,**metrics(q)))
    fail=raw[(raw.lock==0)|(raw.reloss!=0)|(raw.slip!=0)|(raw.false_lock!=0)|(raw.capture_slip!=0)]
    return m,draw,fail.assign(**info)


def run(r,d,k):
    for sub in ['trials','eyes','ac']:(d/sub).mkdir()
    inputs={i:shared().stream(i) for i in P['test']+P['confirm']}
    if k=='00_baseline':
        tasks=startpoints().copy().assign(iteration=0,route='base')
    else:tasks=get(r/'03_freeze','matrix').query('stage==@k')
    m=[];draw=[];bad=[]
    with ThreadPoolExecutor(3) as pool:
        for q,y,z in pool.map(lambda row:run_one(row,d,inputs),tasks.to_dict('records')):
            m.extend(q);draw.extend(y);bad.append(z)
            print('R2 completed',q[0]['slot'],q[0]['iteration'],flush=True)
    dump(d,'receiver_metrics',m);dump(d,'paired_draws',draw);dump(d,'r2_failures',pd.concat(bad,ignore_index=True))
    if k=='00_baseline':
        old=get(CV,'one_step_receiver_metrics').query("path=='P2'").set_index(['cohort','candidate'])
        draws=get(CV,'paired_draws').query("path=='P2'").set_index(['cohort','candidate','rep'])
        tests=[]
        for u in m:
            slot=u['slot'];label=u['cohort'];i=slot-3;ph=u['parameter_hash']
            q=old.loc[label,ph]
            v=Q['baseline_'+label][i]
            assert u['runs']==u['success']==q.success==192 and u['total_bits']==6291456
            assert abs(u['mse']-v)<=1e-8 and u['bit_errors']==q.bit_errors
            if label=='test':assert u['bit_errors']==Q['errors'][i]
            per=[abs(draws.loc[(label,ph,y['rep']),'mse']-y['mse']) for y in draw if y['parameter_hash']==ph and y['cohort']==label]
            assert len(per)==8 and max(per)<1e-8
            tests.append(dict(**u,historical=q.mse,max_draw_diff=max(per),absolute=abs(u['mse']-v),passed=True))
        dump(d,'baseline_regression',tests)
    elif k=='04_endpoints':
        p=get(r/'00_baseline','receiver_metrics')
        t=pd.concat([p,pd.DataFrame(m)])
        dump(d,'priority_results',t)
        from .figures import priority
        priority(d,t)

