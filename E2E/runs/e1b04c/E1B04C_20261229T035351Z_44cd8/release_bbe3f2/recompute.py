"""E1-B-04C independent reconstruction. UI folding and affine check adapted from E1-B-04A A3_checks."""
from pathlib import Path

from hashlib import sha256
import argparse
import json
import re

import numpy as np
import pandas as pd
from scipy.interpolate import make_interp_spline


HERE = Path(__file__).resolve().parent
CAL, GRAD, TEST = 40401, 40402, (40511, 40512, 40513, 40611, 40612, 40613)
GRAY = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
TOL = 2e-11


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def tab(folder, name):
    return pd.read_csv(folder / (name + '.csv'), float_precision='round_trip')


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


def calibration(hz,h,data):
    x=data[CAL][0]
    y=at_delays(projected(hz,h,len(x),range(8)),x,4096,range(73))
    costs=[]
    for d,u in y.items():
        design=np.column_stack([u,np.ones_like(u)])
        ab=np.linalg.lstsq(design,x[80:4176],rcond=None)[0]
        costs.append((np.mean((design@ab-x[80:4176])**2),d,*ab))
    return min(costs)[1:]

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

def check_rx(f,h,q,path,ac0,ref,settings,seq):
    c=q['candidate_uid']
    fits={'F':q['fixed'],'R':calibration(f,h,seq),'F_AC0':ac0}
    for mode,(d,g,b) in fits.items():
        s=settings.loc[c,path,mode]
        assert d==s.time*8
        np.testing.assert_allclose([g,b],[s.gain,s.bias],rtol=0,atol=TOL)
    filters=projected(f,h,18432,range(8))
    impulse={p:2*np.fft.ifft(w).real for p,w in filters.items()}
    delays={d+u for d,g,b in fits.values() for u in range(-8,9)}
    out=[]
    for seed in TEST:
        x,bits=seq[seed]
        target=x[80:16464]
        raw=at_delays(filters,x,16384,delays)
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
                gain_abs=abs(g-result.gain),bias_abs=abs(b-result.bias))
            assert abs(min(hs)-result.eh)<TOL and min(ws)==result.ew
            assert max(err.values())<TOL,(c,path,seed,mode,err)
            out.append(dict(candidate_uid=c,job_id=q['job_id'],slot=q['slot'],iteration=q['iteration'],path=path,
                cohort=result.cohort,mode=mode,seed=seed,mse=mse,bit_errors=nerr,ber=nerr/32768,**err))
    return out

OPTIONAL={'optimization_trajectory.csv','optimization_attempts.csv','gradient_history.csv','parameter_history.csv',
          'trajectory_prediction_metrics.csv','convergence_analysis.csv'}
def run(v,old=None,new=None):
    if not __debug__:raise RuntimeError('Do not use -O')
    if (v/'checksums.sha256').is_file():
        for row in (v/'checksums.sha256').read_text('utf8').splitlines():
            h,k=row.split('  ',1)
            if not (v/k).exists() and k in OPTIONAL:continue
            assert digest(v/k)==h,k
    manifest=load(v/'experiment_manifest.json')
    seq=streams(manifest['streams'])
    cfg=load(v/'resolved_config.json')
    assert cfg['inherited']['sps']==8 and cfg['inherited']['channel_GHz']==20 and cfg['inherited']['baud']==56e9
    jobs=load(v/'checkpoint_manifest.json')['jobs']
    assert len(set(j['job_id'] for j in jobs))==len(jobs)==46
    tables={}
    for path,name in [('P3','spectre_frequency'),('P2','model_c_frequency')]:
        t=tab(v,name)
        assert len(t)==46*1201
        tables[path]={k:g for k,g in t.groupby('candidate_uid')}
    ref=pd.concat([tab(v,'per_seed_metrics'),tab(v,'checkpoint_prediction_metrics')])
    ref=ref.set_index(['candidate_uid','path','mode','seed'],verify_integrity=True)
    assert len(ref)==46*3*3*6
    settings=tab(v,'receiver_settings').set_index(['candidate_uid','path','mode'],verify_integrity=True)
    device=tab(v,'spectre_mos_op').set_index(['candidate_uid','device_name'],verify_integrity=True)
    op=tab(v,'spectre_op_data').set_index('candidate_uid',verify_integrity=True)
    ac0={};out=[]
    for j in sorted(jobs,key=lambda j:j['iteration']):
        c=j['candidate_uid'];i=j['slot']
        rec=load(v/'spectre_receipts'/(c+'.json'))
        for k in ('experiment_id','candidate_id','parameters','job_id','parameter_hash','deck_sha256'):
            assert rec[k]==j[k]
        ph=json.dumps({k:float(x).hex() for k,x in j['parameters'].items()},sort_keys=True,separators=(',',':'))
        assert sha256(ph.encode()).hexdigest()==j['parameter_hash']
        assert rec['effective_parameters']==rec['requested_parameters']==j['parameters']
        assert rec['status']=='SUCCEEDED' and rec['spectre_exit']==rec['ocean_exit']==0
        assert sum(x['state']=='ACCEPTED' for x in rec['events'])==1
        row=op.loc[c]
        power_diff=abs(row.vdd_v*row.i_vdd_a-row.power_mW*.001)
        assert power_diff<1e-14
        for path in ('P3','P2'):
            a=tables[path][c]
            assert len(a)==1201 and set(a.job_id)=={j['job_id']} and set(a.source)=={j['source']}
            f=a.frequency_hz.to_numpy()
            np.testing.assert_allclose(f,np.logspace(5,11,1201),atol=0,rtol=1e-10)
            h=a.H_real.to_numpy()+1j*a.H_imag.to_numpy()
            np.testing.assert_allclose(20*np.log10(abs(h)),a.magnitude_db,rtol=0,atol=1e-10)
            assert max(abs(np.angle(h*np.exp(-1j*np.deg2rad(a.phase_deg)))))<1e-10
            root=old if j['source']=='historical_04B' else new
            if root and path=='P3':
                p=root/c
                for k,digest0 in rec['sha256'].items():assert digest(p/k)==digest0
                z=np.loadtxt(p/'ac.tsv').reshape(1201,4,3)
                ip,im,oplus,ominus=(z[:,:,1]+1j*z[:,:,2]).T
                np.testing.assert_array_equal(z[:,0,0],a.frequency_raw_hz)
                np.testing.assert_allclose((oplus-ominus)/(ip-im),h,rtol=1e-13,atol=0)
                dc=dict(line.split() for line in (p/'dc.tsv').read_text().splitlines() if line.strip())
                power_diff=max(power_diff,abs(-float(dc['vdd_v'])*float(dc['i_vdd_a'])-row.p_vdd_w))
                assert power_diff<1e-14
                for m in ('M2','M3'):
                    for k in ('vds','vgs','vdsat','id','region','gm','gds'):
                        assert float(dc[m+'.'+k])==device.loc[(c,m),k]
            if not j['iteration'] and path=='P3':ac0[i]=calibration(f,h,seq)
            out.extend(dict(q,power_abs_w=power_diff) for q in check_rx(f,h,j,path,ac0[i],ref,settings,seq))
    df=pd.DataFrame(out)
    verify_stats(v,df,ref)
    print('Independent reconstruction',len(df),'records',df.filter(regex='_abs').max().to_dict())
    return df

def verify_stats(v,df,ref):
    summary=tab(v,'summary_regular_difficult_full')
    subsets=dict(Regular=[1,2,3,4],Difficult=[5,6],Full=list(range(1,7)),Excellent=[3,4],
                 Ordinary=[1,2],matched_125=[1,2,5],single_005=[5])
    p1=ref.reset_index().query("path=='P1'")
    for (cohort,mode),g in df[df.path=='P3'].groupby(['cohort','mode']):
        ac=g.pivot_table(index='slot',columns='iteration',values='mse')
        pred=p1[(p1.cohort==cohort)&(p1['mode']==mode)].pivot_table(index='slot',columns='iteration',values='mse')
        for s in summary[(summary.cohort==cohort)&(summary['mode']==mode)].itertuples():
            removed=set() if s.scope=='intact' else set(map(int,str(s.omitted).split('|')))
            slots=sorted(set(subsets[s.group])-removed)
            assert len(slots)==s.anchors
            if not slots:
                assert s.empty and np.isnan(s.mean_mse)
                continue
            a=ac.loc[slots]
            x=a[s.iteration]
            p=pred.loc[slots]
            bias=p[s.iteration]-x
            gain=100*(1-x/a[0])
            np.testing.assert_allclose([s.mean_mse,s.median_mse,s.mae,s.transfer_mae,s.transfer20_mae,
                s.mean_pct,s.median_pct,s.pooled_pct,s.mean_pct20],
                [x.mean(),x.median(),bias.abs().mean(),(bias-p[0]+a[0]).abs().mean(),(bias-p[20]+a[20]).abs().mean(),
                gain.mean(),gain.median(),100*(1-x.mean()/a[0].mean()),100*(1-x/a[20]).mean()],rtol=0,atol=1e-8)
            for refstep in (0,20):
                diff=x-a[refstep]
                bound=np.maximum(1e-6,.001*a[refstep])
                assert getattr(s,'improved'+str(refstep))==(diff< -bound).sum()
                assert getattr(s,'worse'+str(refstep))==(diff>bound).sum()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--old',type=Path)
    p.add_argument('--new',type=Path)
    args=p.parse_args()
    run(HERE,args.old,args.new)

