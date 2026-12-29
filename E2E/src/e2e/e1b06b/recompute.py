"""Standalone offline check. No project imports. Python, numpy, scipy, pandas, numba."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
import json
from scipy.interpolate import make_interp_spline
from numba import njit
HERE=Path(__file__).resolve().parent
def tab(root,k):
    return pd.read_csv(root/(k+'.csv'),float_precision='round_trip',low_memory=False,dtype={'snr':str,'design':str})
def hash_array(a):return sha256(a.tobytes()).hexdigest()
def arrays(seed,n,k):
    return np.array([-3.,-1.,3.,1.])[np.random.default_rng(k).integers(0,2,(n,2),dtype=np.uint8)@np.array([2,1])]
def transfer(n,f,h):
    r=np.arange(1+int(n*100/56))/n
    b=make_interp_spline(f,h)(np.maximum(f[0],r*56e9))
    b[0]=h[0].real
    low=1/(1-(r*2.8)**2+1j*np.sqrt(2)*r*2.8)
    win=np.cos(.5*np.pi*np.clip((56*r-80)/20,0,1))**2
    return b,low*win,r
def spectrum(x,z):
    h,c,r=z
    return np.take(np.fft.fft(x),np.arange(len(r)),mode='wrap')*h*c*np.sinc(r)*np.exp(-1j*np.pi*r)*8
def steady(spec,n,t):
    # Direct Fourier series at one point per UI. Fold positive harmonics and add conjugates.
    k=np.arange(len(spec))
    a=spec*np.exp(2j*np.pi*t*k/n)/8
    a[0]*=.5
    folded=np.bincount(k%n,weights=a.real,minlength=n)+1j*np.bincount(k%n,weights=a.imag,minlength=n)
    return 2*np.fft.ifft(folded).real
def historical(root,lookup,power):
    settings=tab(root,'phase_calibration').set_index(['case','receiver'])
    obs=tab(root,'historical_phase_metrics')
    seq=[arrays(s,18432,[s,2,501]) for s in [40511,40512,40513]]
    cal=arrays(40401,5120,[40401,1,501])
    results=[]
    for k,rows in obs.groupby('case'):
        v=transfer(18432,*lookup[k]);h,c,_=v
        w=abs(c)**2;w[0]*=.5
        factor=(abs(h)**2@w)/w.sum()
        y=spectrum(cal,transfer(5120,*lookup[k]))
        ref=cal[80:4176];waves=[spectrum(x,v) for x in seq]
        test=np.concatenate([x[80:16464] for x in seq])
        baseline=np.fft.irfft(y,n=5120*8)
        u=np.lib.stride_tricks.sliding_window_view(baseline[640:],73)[::8][:4096]
        g=ref@u/np.sum(u**2,axis=0)
        d=np.argmin(np.where(g<0,np.mean((u*g-ref[:,None])**2,axis=0),np.inf))
        assert d==round(8*settings.loc[(k,'R0'),'time'])
        for mode,grp in rows.groupby('receiver'):
            item=settings.loc[(k,mode)]
            a=steady(y,len(cal),item.time)[80:4176]
            gain=(a@ref)/(a@a) if mode!='R1-G' else g[d]
            assert abs(item.gain-gain)<1e-9 and abs(np.mean((gain*a-ref)**2)-item.cal_mse)<1e-9
            sig=gain*np.concatenate([steady(s,18432,item.time)[80:16464] for s in waves])
            for row in grp.itertuples():
                var=0 if row.snr=='clean' else power*factor*gain**2*10**(-int(row.snr)/10)
                results.append(dict(case=k,method='spectral',receiver=mode,snr=row.snr,
                    mse_abs=abs(np.mean((sig-test)**2)+var-row.expected),gain_abs=abs(gain-item.gain),power_abs=abs(var-row.noise)))
    return results
def kernel():
    d=np.arange(16,-16,-1)[None,:]+np.arange(4097)[:,None]/4096-1
    z=np.sinc(d)*np.i0(13*np.sqrt(1-(d/16)**2))
    z/=z.sum(1)[:,None]
    z[[0,-1]]=0;z[0,15]=1;z[-1,16]=1
    return z
@njit
def readout(x,w,t):
    k=int(8*t)
    phase=(8*t-k)*4096
    j=int(phase);a=phase-j
    z=0.
    for i in range(32):z+=x[k-15+i]*(w[j,i]*(1-a)+w[j+1,i]*a)
    return z
@njit
def oscillator(x,w,kp,ki,init,ppm,n):
    # Independent per-symbol recurrence. Only the clock generator knows the period.
    d=1+1e-6*ppm
    v=np.empty(n);pos=np.empty(n);word=np.empty(n//16,np.int64)
    prev=total=queued=0;phase=frequency=0.
    for i in range(n):
        if i%16==0:
            if i:
                frequency=max(-.00045,min(.00045,frequency+ki*queued/16))
                phase+=16*frequency+kp*queued/16
                queued=total;total=0
            q=int(np.floor(.5+64*phase))
            word[i//16]=q
        pos[i]=64+init+(i+q/64)/d
        a=readout(x,w,pos[i]);v[i]=a
        cur=3 if a>=2 else 1 if a>=0 else -1 if a>=-2 else -3
        if i and cur==-prev:
            edge=readout(x,w,(pos[i]+pos[i-1])*.5)
            if edge:total+=1 if edge*prev>0 else -1
        prev=cur
    return v,pos,word
def replay(root,lookup,power,c):
    w=kernel()
    raw=tab(root,'random_streams').set_index(['length','seed','rep'])
    results=[]
    for row in tab(root,'replay_trials').itertuples():
        n=row.cap+row.steady+2048
        x=arrays(row.seed,n,[60611,row.seed,n])
        white=np.random.default_rng([60612,row.seed,n,row.rep]).normal(size=n*8)
        stream=raw.loc[(n,row.seed,row.rep)]
        assert hash_array(x)==stream.symbol_hash and hash_array(white)==stream.noise_hash
        grid=transfer(n,*lookup[row.case]);h,lp,r=grid
        sig=spectrum(x,grid)
        bw=np.trapezoid(abs(lp)**2,dx=56e9/n)
        pn=0 if row.snr=='clean' else power*10**(-int(row.snr)/10)
        noise=np.fft.rfft(white)[:len(r)]*lp*h*np.sqrt(pn*448e9/(2*bw))
        y=np.fft.irfft(sig+noise,n=n*8)*row.gain
        num=row.cap+row.steady
        rec,ts,word=oscillator(y,w,c['kp'],c['ki'],row.initial,row.ppm,num+48)
        assert hash_array(word.astype('<i8'))==row.word_hash,row.case
        train=x[80+row.cap-2048:80+row.cap]
        def corr(i):
            a=rec[16+i+row.cap-2048:16+i+row.cap]
            return train@a/np.linalg.norm(a)
        lag=max(range(-12,13),key=corr)
        assert lag==row.lag
        a=rec[16+lag+row.cap:16+lag+num];target=x[80+row.cap:80+num]
        ids=np.searchsorted(np.array([-2.,0.,2.]),a,side='right')
        gray=np.array([0,1,3,2])
        err=gray[ids]^gray[((target+3)/2).astype(int)]
        bits=int((err%2+err//2).sum())
        errm=abs(np.mean((a-target)**2)-row.mse)
        assert bits==row.bit_errors and np.sum(err>0)==row.symbol_errors
        results.append(dict(case=row.case,method='receiver_replay',receiver='R2',snr=row.snr,seed=row.seed,rep=row.rep,initial=row.initial,
             ppm=row.ppm,mse_abs=errm,bit_errors=bits,total_bits=2*len(a),observed_ber=bits/(2*len(a)),lag=lag))
    return results
def run(root):
    if not __debug__:raise ValueError('Assertions required')
    if (root/'checksums.sha256').is_file():
        for line in (root/'checksums.sha256').read_text('utf8').splitlines():
            h,k=line.split('  ',1)
            assert sha256((root/k).read_bytes()).hexdigest()==h,k
    cfg=json.loads((root/'cdr_configuration.json').read_text('utf8'))
    ps=json.loads((root/'experiment_manifest.json').read_text('utf8'))['Ps']
    data=tab(root,'verification_ac')
    pairs={k:(a.frequency_hz.values,a.re.values+1j*a.im.values) for k,a in data.groupby('job_id')}
    idx=tab(root,'circuit_index')
    lookup={q.case:pairs[q.job_id] for q in idx.itertuples()}
    assert len(pairs)==60 and len(lookup)==64
    results=historical(root,lookup,ps)+replay(root,lookup,ps,cfg)
    key=['case','snr','cohort','receiver']
    for name,source in [('communication_metrics','per_draw'),('extended_comparison','additional_draws')]:
        a=tab(root,source)
        g=a.groupby(key).agg(mse=('mse','mean'),errors=('bit_errors','sum'),bits=('total_bits','sum'),sym=('symbol_errors','sum'),lock=('rate','mean'))
        b=tab(root,name).set_index(key,verify_integrity=True)
        assert len(g)==len(b)
        b=b.loc[g.index]
        assert np.array_equal(g.errors,b.bit_errors) and np.array_equal(g.bits,b.total_bits) and np.array_equal(g.sym,b.symbol_errors)
        np.testing.assert_allclose(g.lock,b.lock,atol=1e-13)
        for k,u in (g.mse-b.mse).abs().items():
            results.append(dict(zip(key,k),method=name,mse_abs=u,ber_abs=abs(g.loc[k,'errors']/g.loc[k,'bits']-b.loc[k,'ber'])))
    t=tab(root,'communication_metrics')
    for q in tab(root,'summary_regular_difficult_full').itertuples():
        slots={'Full':range(1,7),'Regular':range(1,5),'Difficult':[5,6],'Trajectory_subset':range(3,7)}[q.group]
        e=t[(t.cohort==q.cohort)&(t.snr==q.snr)&(t.receiver==q.receiver)&(t.iteration==50)&t.slot.isin(slots)]
        assert abs(100*(1-e[e.design=='05'].mse.mean()/e[e.design=='04C'].mse.mean())-q.pct)<1e-9
    f=pd.concat([tab(root,'cdr_acquisition'),tab(root,'cdr_frequency_tracking')])
    assert len(f)==19392
    ok=(f.internal==1)&(f.residual_ppm.abs()<=4)&(f.phase_pp<=.32)&(f.jitter<=.07)&(f.slip==0)
    assert (ok==f.lock).all() and (f.timing_ok==1).all()
    out=pd.DataFrame(results)
    assert out.filter(regex='_abs$').max().max()<1e-8
    print(out.groupby('method').mse_abs.agg(['size','max']).to_string(),flush=True)
    return out
if __name__=='__main__':run(HERE)

