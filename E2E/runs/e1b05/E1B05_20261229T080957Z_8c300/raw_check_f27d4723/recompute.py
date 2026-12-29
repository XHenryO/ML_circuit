"""E1-B-05 independent reconstruction. UI folding and affine check adapted from E1-B-04A A3_checks."""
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
    return pd.read_csv(folder / (name + '.csv'), float_precision='round_trip',low_memory=False,dtype={'design':str})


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


def eye(y,t,d,a,b,cache):
    def bands(k):
        if k not in cache:
            cache[k]=np.array([np.quantile(y[k][t==i],[.01,.99]) for i in (-3,-1,1,3)])
        p=cache[k]*a+b
        return np.sort(p,axis=1)
    def margins(k,i):
        q=bands(k)
        threshold=2*i-2
        return min(threshold-q[i,1],q[i+1,0]-threshold)
    q=bands(d)
    hs=q[1:,0]-q[:-1,1]
    widths=[];fine=[]
    for i in range(3):
        m=margins(d,i)
        if m<=0:
            widths.append(0.);fine.append(0.)
            continue
        n=1;total=0.
        for sign in (-1,1):
            last=m
            for j in range(1,9):
                s=margins(d+j*sign,i)
                if s<=0:
                    total+=(j-1+last/(last-s))/8
                    break
                last=s
                n+=1
            else:total+=1
        widths.append(min(n/8,1.))
        fine.append(min(total,1.))
    return hs,widths,min(fine)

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

def fits_for(seq,pair,f,h):
    x=seq[CAL][0]
    cal=delayed(pair,filters(pair,f,h,len(x)),x,4096,range(73))
    t=x[80:4176]
    affine=[];tg=[]
    for d,u in cal.items():
        g,b=np.linalg.lstsq(np.c_[u,np.ones_like(u)],t,rcond=None)[0]
        affine.append((np.mean((g*u+b-t)**2),d,g,b))
        g=np.linalg.lstsq(u[:,None],t,rcond=None)[0][0]
        if g<0 and u@u>1e-24:tg.append((np.mean((g*u-t)**2),d,g,0.))
    return min(affine)[1:],min(tg)[1:]

def check_rx(pair,f,h,q,path,ac0,ref,settings,seq,transfer):
    c=q['candidate_uid']
    affine,tg=fits_for(seq,pair,f,h)
    if q['iteration']==0 and path=='P1':np.testing.assert_allclose(affine,q['fixed'],atol=TOL,rtol=0)
    if q['iteration']==0 and path=='P3':np.testing.assert_allclose(affine,ac0,atol=TOL,rtol=0)
    fits={'F':q['fixed'],'R':affine,'C_TG':tg,'F_AC0':ac0}
    if path=='P3':fits['C_TRANSFER']=transfer
    for mode,(d,g,b) in fits.items():
        s=settings.loc[c,path,mode]
        assert d==s.time*8 and d//8==s.integer and d%8==8*s.phase
        np.testing.assert_allclose([g,b],[s.gain,s.bias],rtol=0,atol=TOL)
        if mode.startswith('C_'):assert b==s.bias==0 and g<0
    bank=filters(pair,f,h,18432)
    impulse={p:(1 if pair is not None else 2)*np.fft.ifft(w).real for p,w in bank.items()}
    delays={d+u for d,g,b in fits.values() for u in range(-8,9)}
    out=[]
    for seed in TEST:
        x,bits=seq[seed]
        target=x[80:16464]
        raw=delayed(pair,bank,x,16384,delays)
        cache={}
        for mode,(d,g,b) in fits.items():
            u=raw[d]*g+b
            mse=np.mean((u-target)**2)
            result=ref.loc[c,path,mode,seed]
            labels=np.searchsorted([-2.,0.,2.],u,side='right')
            nerr=np.count_nonzero(GRAY[labels]!=bits[80:16464])
            assert nerr==result.bit_errors and nerr/32768==result.ber and result.bits==32768
            hs,ws,fine=eye(raw,target,d,g,b,cache)
            taps=impulse[d%8][d//8+np.arange(-24,25)]
            isi=np.sum((np.delete(taps,24)/taps[24])**2)
            err=dict(mse_abs=abs(mse-result.mse),eh_abs=max(abs(hs-[result.eh1,result.eh2,result.eh3])),
                ew_abs=max(abs(np.array(ws)-[result.ew1,result.ew2,result.ew3])),
                interp_abs=abs(fine-result.ew_interp),isi_abs=abs(isi-result.isi),
                gain_abs=abs(g-result.gain),bias_abs=abs(b-result.bias),main_abs=abs(taps[24]-result.main),
                rms_abs=abs(np.sqrt(np.mean(u*u))-result.corrected_rms))
            assert abs(min(hs)-result.eh)<TOL and min(ws)==result.ew
            assert max(err.values())<TOL,(c,path,seed,mode,err)
            out.append(dict(candidate_uid=c,job_id=q['job_id'],slot=q['slot'],iteration=q['iteration'],path=path,
                cohort=result.cohort,mode=mode,seed=seed,mse=mse,bit_errors=nerr,ber=nerr/32768,**err))
    return out,tg


def run(v,roots=None):
    if not __debug__:raise RuntimeError('Do not use -O')
    if (v/'checksums.sha256').exists():
        for line in (v/'checksums.sha256').read_text('utf8').splitlines():
            h,key=line.split('  ',1)
            if not (v/key).exists() and key in load(v/'optional_local.json'):continue
            assert digest(v/key)==h,key
    seq=streams(load(v/'experiment_manifest.json')['streams'])
    anchors=load(v/'anchors.json')
    counts=load(v/'checkpoint_manifest.json')
    assert len(counts['jobs'])==46
    jobs=tab(v,'spectre_job_manifest')
    assert len(jobs)==92 and jobs.job_id.nunique()==86 and jobs.new_simulation.sum()==40
    names=['design','candidate_uid']
    tf=tab(v,'model_transfer_function').set_index(names,verify_integrity=True)
    tables={}
    for path,name in [('P3','spectre_frequency'),('P2','model_c_frequency')]:
        t=tab(v,name)
        assert len(t)==92*1201
        tables[path]={k:g for k,g in t.groupby(names)}
    ref=pd.concat([tab(v,'per_seed_metrics'),tab(v,'checkpoint_prediction_metrics')])
    settings=tab(v,'receiver_settings' if (v/'receiver_settings.csv').exists() else 'checkpoint_receivers')
    device=tab(v,'spectre_mos_op').set_index(names+['device_name'],verify_integrity=True)
    op=tab(v,'spectre_op_data').set_index(names,verify_integrity=True)
    out=[]
    for design,group in jobs.groupby('design'):
        ref0=ref[ref.design==design].set_index(['candidate_uid','path','mode','seed'],verify_integrity=True)
        settings0=settings[settings.design==design].set_index(['candidate_uid','path','mode'],verify_integrity=True)
        for q in group.to_dict('records'):
            c=q['candidate_uid'];i=str(q['slot']);idx=(design,c)
            receipt=v/'spectre_receipts'/design/(c+'.json')
            assert digest(receipt)==q['receipt_hash']
            rec=load(receipt)
            q['fixed']=anchors['F'][i]
            for k in ('experiment_id','candidate_id','job_id','parameter_hash','deck_sha256','worker_version'):
                assert rec[k]==q[k]
            pars=rec['parameters']
            assert all(q[k]==x for k,x in pars.items())
            ph=json.dumps({k:float(x).hex() for k,x in pars.items()},sort_keys=True,separators=(',',':'))
            assert sha256(ph.encode()).hexdigest()==q['parameter_hash']
            assert rec['effective_parameters']==rec['requested_parameters']==pars
            assert rec['status']=='SUCCEEDED' and rec['spectre_exit']==rec['ocean_exit']==0
            assert sum(x['state']=='ACCEPTED' for x in rec['events'])==1
            row=op.loc[idx]
            pw=abs(row.vdd_v*row.i_vdd_a-row.power_mW*.001)
            assert pw<1e-14 and abs(row.p_vdd_w-q['power_w'])<1e-14
            assert abs(row.vout_cm_v-(row.vout_p_v+row.vout_n_v)/2)<1e-12
            assert abs(row.upper_mV-(row.vdd_v-row.vout_cm_v)*1000)<1e-9
            pair=tuple(np.array(json.loads(tf.loc[idx,k])) for k in ('num','den'))
            transfer=None
            for path in ['P1','P2','P3']:
                a=tables['P2' if path=='P1' else path][idx]
                assert len(a)==1201 and set(a.job_id)=={q['job_id']} and set(a.source)=={q['source']}
                f=a.frequency_hz.to_numpy()
                np.testing.assert_allclose(f,np.logspace(5,11,1201),atol=0,rtol=1e-10)
                h=a.H_real.to_numpy()+1j*a.H_imag.to_numpy()
                np.testing.assert_allclose(20*np.log10(abs(h)),a.magnitude_db,rtol=0,atol=1e-10)
                assert max(abs(np.angle(h*np.exp(-1j*np.deg2rad(a.phase_deg)))))<1e-10
                hf=np.nan
                if path!='P3':
                    z=2j*np.pi*f/56e9
                    hf=max(abs(h-np.polyval(pair[0],z)/np.polyval(pair[1],z)))
                    assert hf<1e-10
                elif roots:
                    p=roots[q['source']]/c
                    for k,hash0 in rec['sha256'].items():assert digest(p/k)==hash0
                    z=np.loadtxt(p/'ac.tsv').reshape(1201,4,3)
                    ip,im,oplus,ominus=(z[:,:,1]+1j*z[:,:,2]).T
                    np.testing.assert_array_equal(z[:,0,0],a.frequency_raw_hz)
                    hf=max(abs((oplus-ominus)/(ip-im)-h))
                    assert hf<1e-12
                    dc=dict(line.split() for line in (p/'dc.tsv').read_text().splitlines() if line.strip())
                    pw=max(pw,abs(-float(dc['vdd_v'])*float(dc['i_vdd_a'])-row.p_vdd_w))
                    assert pw<1e-14
                    for m in ('M2','M3'):
                        for k in ('vds','vgs','vdsat','id','region','gm','gds'):
                            assert float(dc[m+'.'+k])==device.loc[(design,c,m),k]
                checks,tg=check_rx(pair if path=='P1' else None,f,h,q,path,anchors['F_AC0'][i],ref0,settings0,seq,transfer)
                if path=='P1':transfer=tg
                out.extend(dict(x,design=design,power_abs=pw,frequency_abs=hf) for x in checks)
    df=pd.DataFrame(out)
    assert len(df)==len(ref)==92*13*9
    keys=names+['cohort','path','mode']
    g=df.groupby(keys).agg(mse=('mse','mean'),total_errors=('bit_errors','sum'))
    official=tab(v,'communication_metrics').set_index(keys,verify_integrity=True)
    assert len(official)==len(g)
    np.testing.assert_allclose(g,official.loc[g.index,g.columns],rtol=0,atol=TOL)
    cross=tab(v,'cross_evaluation').set_index(keys,verify_integrity=True)
    assert len(cross)==92*3*5
    np.testing.assert_allclose(g.loc[cross.index],cross[g.columns],rtol=0,atol=TOL)
    decomp=tab(v,'calibration_gain_decomposition')
    for row in decomp.itertuples():
        def loss(arm,mode):return g.loc[(arm,row.candidate_uid,row.cohort,'P3',mode),'mse']
        A,B,C=loss('04C','F'),loss('04C','C_TG'),loss('05','C_TG')
        np.testing.assert_allclose([row.receiver,row.strategy,row.total],[A-B,B-C,A-C],atol=TOL,rtol=0)
    print('Independent records',len(df),'raw',bool(roots),df.filter(regex='_abs$').max().to_dict(),flush=True)
    return df

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--folder',type=Path,default=HERE)
    cli.add_argument('--raw',type=Path,nargs=3,metavar=('B','C','NEW'))
    opts=cli.parse_args()
    run(opts.folder,dict(zip(['historical_04B','new_04C','new_05'],opts.raw)) if opts.raw else None)

