"""A1. Regenerate 06A waveforms and every RX0 trial of the selected test group."""
from .common import *
def baseline(r,d):
    from ..e1b06a import noise as n
    from ..e1b06a.monte import capture
    from ..e1b04c.evaluation import waveform
    table=historical();idx=index(r)
    data=n.signal_data()
    bank=grid()
    white={(s,i):n.shape(n.white(s,i),'P3') for s in n.TEST for i in range(32)}
    ps=n.reference()[0];assert ps==read(A/'experiment_manifest.json')['Ps']
    def one(q):
        h=bank[q.job_id][1]
        w=waveform(data,h=h);p=w(None)
        cal=n.choose(w(40401));dt,g=cal['d'],cal['gain']
        impulse=sum((p[dt+8*i]/p[dt])**2 for i in range(-24,25) if i)
        u=n.transfer('P3',h);L=n.factor(u,'P3')
        mc={s:[] for s in DB};fixed={s:[] for s in DB}
        for seed in n.TEST:
            y=w(seed);x=data[seed][80:16464]
            z=n.a.sampled(y,(dt,))*g
            for s in DB:
                power=ps*n.ratio(s)*L
                b,_=n.conditional(z,x,-g*power**.5)
                fixed[s].append([np.mean((z-x)**2)+power*g*g,b])
            for i in range(n.repeats(q.slot,q.iteration,'P3')):
                v=n.propagate(white[seed,i],u)
                for s in DB if i==0 else DB[1:]:
                    f=(ps*n.ratio(s))**.5
                    arr=capture(y+v*f,x,p,dt,g,dt,g)[0][0]
                    mc[s].append([arr[5],arr[8],arr[9],arr[11],arr[12],np.mean(v[n.VALID]**2)*f*f])
        out=[]
        for s in DB:
            ref=table.loc[(*signature(q),s)]
            m,b=np.mean(fixed[s],0)
            a,be,se,eh,ew,power=np.mean(mc[s],0)
            count=len(mc[s])
            diff=dict(mse=m-ref.expected,ber=b-ref.ber_theory,gain=g-ref.gain,time=dt/8-ref.time,isi=impulse-ref.isi,
                output_var=ps*n.ratio(s)*L-ref.output_var,mc_power=power-ref.output_ms,mc_mse=a-ref.mc_mse,
                eh=eh-ref.noisy_eh,ew=ew-ref.noisy_ew,bits=round(be*count)-ref.bit_errors,symbols=round(se*count)-ref.symbol_errors)
            out.append(dict(case=q.case,snr=s,d=dt,rx_gain=g,expected=m,ber_theory=b,mc=a,bit_errors=int(round(be*count)),total_bits=32768*count,
                    observed_ber=be/32768,eh_min=eh,ew_min=ew,noise_gain=L,clean_isi=impulse,**{k+'_delta':v for k,v in diff.items()}))
        return out
    with ThreadPoolExecutor(5) as pool:
        t=pd.DataFrame([z for group in pool.map(one,idx.itertuples()) for z in group])
    dump(d,'baseline_regression',t)
    print(t.filter(regex='_delta$').abs().max(),flush=True)
    assert t.filter(regex='_delta$').abs().max().max()<1e-10
    assert not t[['bits_delta','symbols_delta','time_delta']].any().any() and len(t)==256

