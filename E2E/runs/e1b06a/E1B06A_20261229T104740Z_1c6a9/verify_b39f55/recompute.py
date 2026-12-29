"""E1-B-06A independent offline verification. Clean signal synthesis via 05 spectral folding / modal residues."""
from pathlib import Path

from hashlib import sha256
import argparse
import json
import re

import numpy as np
import pandas as pd
from scipy.interpolate import make_interp_spline


HERE = Path(__file__).resolve().parent
CAL, GRAD, TEST = 40401, 40402, (40511, 40512, 40513, 40611, 40612, 40613,40711,40712,40713)
GRAY = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
TOL = 1e-8


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def tab(folder, name):
    return pd.read_csv(folder / (name + '.csv'), float_precision='round_trip',low_memory=False,dtype={'design':str,'snr':str})


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def streams(expected):
    out = {}
    for seed in (CAL, GRAD, *TEST):
        split = int(seed != CAL)
        n = (5120, 18432)[split]
        rng = np.random.default_rng([seed, split + 1, 501])
        bits = rng.integers(0, 2, (n, 2), dtype=np.uint8)
        symbols = np.array([-3., -1., 3., 1.])[2 * bits[:, 0] + bits[:, 1]]
        assert sha256(symbols.astype('<f8').tobytes()).hexdigest() == expected[str(seed)]
        out[seed] = (symbols, bits)
    return out


def projected(hz, h, n, phases):
    """Fold positive Fourier harmonics to UI rate, then add conjugates in the time domain."""
    k = np.arange(int(n * 100 / 56) + 1)
    f = (k / n) * 56e9
    z = 1j * f / 20e9
    ch = 1 / (1 + np.sqrt(2.) * z + z ** 2)
    hold = np.sinc(k / n) * np.exp(-1j * np.pi * k / n)
    taper = np.cos(.5 * np.pi * np.clip((f - 80e9) / 20e9, 0, 1)) ** 2
    response = make_interp_spline(hz, h, k=3)(np.maximum(f, hz[0]))
    response[0] = h[0].real / 2  # DC occurs only once.
    spectrum = response * ch * hold * taper
    out = {}
    for phase in phases:
        terms = spectrum * np.exp(2j * np.pi * k / n * phase / 8)
        folded = terms[:n].copy()
        folded[:len(terms) - n] += terms[n:]
        out[phase] = folded
    return out


def at_delays(filters, x, count, delays):
    X = np.fft.fft(x)
    y = {p: 2 * np.fft.ifft(X * filt).real for p, filt in filters.items()}
    return {d: y[d % 8][80 + d // 8:80 + d // 8 + count] for d in delays}


def modal(pair,n):
    # Independent exact periodic solution by integrating every simple-pole residue over a hold.
    from scipy.signal import residue
    w=2*np.pi*20/56
    r,p,k=residue(pair[0]*w*w,np.convolve(pair[1],[1,np.sqrt(2)*w,w*w]),tol=1e-10)
    assert not len(k) and max(p.real)<0 and len(set(p))==len(p)
    shift=np.exp(2j*np.pi*np.arange(n)/n)
    at_edge=(np.expm1(p)/p)[:,None]/(shift[None,:]-np.exp(p)[:,None])
    return {i:np.sum((r*np.exp(p*i/8))[:,None]*at_edge,axis=0)+np.sum(r*np.expm1(p*i/8)/p) for i in range(8)}

def filters(pair,f,h,n):
    if pair is None:return projected(f,h,n,range(8))
    return modal(pair,n)

def delayed(pair,bank,x,n,ds):
    if pair is None:return at_delays(bank,x,n,ds)
    X=np.fft.fft(x)
    y={i:np.fft.ifft(X*b).real for i,b in bank.items()}
    return {d:y[d%8][80+d//8:80+d//8+n] for d in ds}

from scipy.special import ndtr
from concurrent.futures import ThreadPoolExecutor
from scipy.fft import rfftfreq

def probability(levels,mu,sigma):
    # Integrate the four disjoint decision regions independently. Evaluate right tails by symmetry.
    if not sigma:
        dec=np.searchsorted([-2,0,2],mu,side='right')
        return np.mean(GRAY[dec]!=GRAY[levels]),np.mean(dec!=levels)
    p0,p2,p4=[(v-mu)/sigma for v in [-2,0,2]]
    def interval(a,b):
        s=np.where(a>0,-1.,1.)
        return s*(ndtr(s*b)-ndtr(s*a))
    cols=[ndtr(p0),interval(p0,p2),interval(p2,p4),ndtr(-p4)]
    cnt=np.zeros((4,4))
    for j,col in enumerate(cols):cnt[:,j]=np.bincount(levels,weights=col,minlength=4)
    assert abs(cnt.sum()/len(mu)-1)<1e-10
    err=cnt/len(mu)
    return (err*np.mean(GRAY[:,None]!=GRAY[None],axis=2)).sum(),err[~np.eye(4,dtype=bool)].sum()

def run(v):
    if not __debug__:raise RuntimeError('Enable assertions')
    if (v/'checksums.sha256').is_file():
        for line in (v/'checksums.sha256').read_text('utf8').splitlines():
            h,k=line.split('  ',1)
            if not (v/k).exists() and k in load(v/'local_only.json'):continue
            assert digest(v/k)==h,k
    cfg=load(v/'resolved_config.json')
    manifest=load(v/'experiment_manifest.json')
    seq=streams(manifest['streams'])
    data=np.random.default_rng([cfg['power_ref'],2,501]).integers(0,2,(18432,2),dtype=np.uint8)
    x=np.array([-3.,-1.,3.,1.])[2*data[:,0]+data[:,1]]
    assert sha256(x.astype('<f8').tobytes()).hexdigest()==manifest['ref_symbols_hash']
    bank=modal((np.array([1.]),np.array([1.])),18432)
    ps=np.var(np.array(list(delayed(True,bank,x,16384,range(8)).values())))
    assert abs(ps-manifest['Ps'])<1e-11
    sources=tab(v,'ac_compact')
    grid={k:(z.frequency_hz.to_numpy(),(z.H_real+1j*z.H_imag).to_numpy()) for k,z in sources.groupby('job_id')}
    assert len(grid)==86
    trans=tab(v,'model_transfer_function').set_index(['design','candidate_uid'])
    groups={k:g for k,g in tab(v,'communication_metrics').groupby(['design','candidate_uid','path'])}
    assert len(groups)==276
    fnoise=rfftfreq(18432*8,1/448e9)
    def verify_one(item):
        (arm,c,path),t=item
        f,h=grid[t.job_id.iloc[0]]
        assert len(f)==1201 and np.all(np.diff(f)>0)
        pair=None
        if path!='P3':
            poly=[np.array(json.loads(trans.loc[(arm,c),k])) for k in ['num','den']]
            def hh(z):return np.polyval(poly[0],z)/np.polyval(poly[1],z)
            h=hh(2j*np.pi*f/56e9)
            if path=='P1':pair=tuple(poly)
        if pair:
            hf=hh(2j*np.pi*fnoise/56e9)
            w=np.ones_like(fnoise)
        else:
            hf=make_interp_spline(f,h)(np.clip(fnoise,f[0],f[-1]));hf[0]=h[0].real
            w=(.5+.5*np.cos(np.pi*np.clip((fnoise-80e9)/20e9,0,1)))**2
        den=w/(1+(fnoise/20e9)**4)
        den[-1]=0
        factor=np.trapezoid(den*abs(hf)**2)/np.trapezoid(den)
        x=seq[CAL][0]
        Y=np.stack(list(delayed(pair,filters(pair,f,h,5120),x,4096,range(73)).values()))
        X=x[80:4176]
        xx=np.mean(X*X)
        cross=np.mean(Y*X,axis=1)
        energy=np.mean(Y**2,axis=1)
        def fitted(var):
            g=cross/(energy+var)
            loss=xx-cross*g
            i=int(np.argmin(np.where(g<0,loss,np.inf)))
            return i,g[i]
        test_bank=filters(pair,f,h,18432)
        times=set(t.d)
        waves={k:delayed(pair,test_bank,seq[k][0],16384,times) for k in TEST}
        results=[]
        for co,obs in t.groupby('cohort'):
            ids=cfg['cohorts'][co]
            target=np.concatenate([seq[k][0][80:16464] for k in ids])
            labels=((target+3)/2).astype(int)
            samples={i:np.concatenate([waves[k][i] for k in ids]) for i in times}
            for row in obs.itertuples():
                power=0 if row.snr=='clean' else ps*factor/10**(int(row.snr)/10)
                i,g=fitted(power if row.rx=='RX1' else 0)
                assert row.bias==0 and i==row.d and g<0
                m=g*samples[i]
                mse=np.mean((m-target)**2)+g*g*power
                ber,ser=probability(labels,m,abs(g)*power**.5)
                assert (ber==0)==(row.ber_theory==0)
                results.append(dict(design=arm,candidate_uid=c,path=path,rx=row.rx,snr=row.snr,cohort=co,
                     mse_abs=abs(mse-row.expected),factor_abs=abs(row.noise_factor-factor),gain_abs=abs(g-row.gain),
                     power_abs=abs(power-row.output_var),ber_abs=abs(ber-row.ber_theory),ser_abs=abs(ser-row.ser_theory),
                     log10_ber_abs=abs(np.log10(ber)-np.log10(row.ber_theory)) if ber else 0.,recomputed=mse))
        return results
    with ThreadPoolExecutor(4) as workers:
        result=pd.DataFrame([z for part in workers.map(verify_one,groups.items()) for z in part])
    assert len(result)==11592
    assert result.filter(regex='_abs$').max().max()<1e-8
    final=result.query("path=='P3' and rx=='RX0' and cohort=='test' and candidate_uid.str.endswith('050')",engine='python')
    pivot=final.groupby(['snr','design']).recomputed.mean().unstack()
    p3=tab(v,'snr_sensitivity').query("group=='Full' and cohort=='test' and rx=='RX0'").set_index('snr')
    np.testing.assert_allclose(pivot[['04C','05']],p3.loc[pivot.index,['old','new']],rtol=0,atol=1e-10)
    # Independently regenerate the extra Monte Carlo result summaries from retained per-seed totals.
    a=tab(v,'per_seed_metrics')
    keys=['design','slot','iteration','path','rx','snr','cohort']
    b=a.groupby(keys).agg(mc_mse=('mc_mse','mean'),bit_errors=('bit_errors','sum'),symbol_errors=('symbol_errors','sum'))
    actual=tab(v,'communication_metrics').set_index(keys,verify_integrity=True).loc[b.index]
    np.testing.assert_allclose(b,actual[b.columns],atol=1e-12,rtol=0)
    print('Independent',len(result),result.filter(regex='_abs$').max().to_dict(),flush=True)
    return result
if __name__=='__main__':run(HERE)

