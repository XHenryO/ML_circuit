"""E1-B-04B independent reconstruction. UI folding and affine check adapted from E1-B-04A A3_checks."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import argparse
import json
import re

import numpy as np
import pandas as pd
from scipy.interpolate import make_interp_spline


HERE = Path(__file__).resolve().parent
CAL, GRAD, TEST = 40401, 40402, (40511, 40512, 40513)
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


def check_receiver(hz, h, data, q, reference, setting):
    # Calibration data only. Solve each gain and offset independently at all 73 allowed times.
    fixed = tuple(q['fixed'])
    df = int(fixed[0])
    xc = data[CAL][0]
    targets = xc[80:4176]
    y = at_delays(projected(hz, h, len(xc), range(8)), xc, len(targets), range(73))
    fits, costs = {}, {}
    for d, u in y.items():
        design = np.column_stack([u, np.ones_like(u)])
        ab = np.linalg.lstsq(design, targets, rcond=None)[0]
        fits[d] = (d, *ab)
        costs[d] = np.mean((design @ ab - targets) ** 2)
    dr = min(costs, key=costs.get)
    cid = q['candidate_uid']
    for mode, fit in [('F', fixed), ('R', fits[dr])]:
        row = setting.loc[(cid, mode)]
        assert row.time*8 == fit[0]
        np.testing.assert_allclose([row.gain, row.bias], fit[1:], rtol=0, atol=TOL)
    filters = projected(hz, h, 18432, {df % 8, dr % 8})
    tests = []
    for seed in (GRAD, *TEST):
        x, bits = data[seed]
        u = at_delays(filters, x, 16384, {df, dr})
        def calculate(fit):
            d, a, b = fit
            v = a * u[d] + b
            mse = np.mean((v - x[80:16464]) ** 2)
            labels = np.searchsorted([-2., 0., 2.], v, side='right')
            errors = np.count_nonzero(GRAY[labels] != bits[80:16464])
            return mse, errors
        if seed == GRAD:
            gradient_loss = calculate(fixed)[0]
            continue
        # Diagnostic only. Use the frozen phase and refit only gain and bias on CAL.
        affine_only = calculate(fits[df])[0]
        for mode, fit in [('F', fixed), ('R', fits[dr])]:
            v, errors = calculate(fit)
            ref = reference.loc[(cid, mode, seed)]
            assert abs(v - ref.mse) < TOL and errors == ref.bit_errors
            tests.append(dict(candidate_uid=cid, iteration=q['iteration'], job_id=q['job_id'], mode=mode, seed=seed,
                              mse=v, abs_diff=abs(v-ref.mse), bit_errors=errors,
                              phase_time_ui=fit[0]/8, affine_only_mse=affine_only))
    return tests, gradient_loss


# These source traces are retained locally and omitted under the default upload policy.
TRACES={'optimization_attempts.csv','optimization_trajectory.csv','gradient_history.csv',
        'parameter_history.csv','trajectory_prediction_metrics.csv'}


def run(v, raw=None):
    if not __debug__:raise RuntimeError('use Python without -O')
    if (v/'checksums.sha256').exists():
        for line in (v/'checksums.sha256').read_text().splitlines():
            h,path=line.split('  ',1)
            item=v/path
            if not item.exists() and (item.suffix in ('.npy','.npz') or item.name in TRACES):
                continue
            assert digest(item)==h,path
    doc=load(v/'checkpoint_manifest.json')
    data=streams(load(v/'experiment_manifest.json')['streams'])
    jobs=doc['jobs']
    assert len(jobs)==len(set(j['job_id'] for j in jobs))==30
    ref=tab(v,'per_seed_metrics').set_index(['candidate_uid','mode','seed'],verify_integrity=True)
    receivers=tab(v,'receiver_settings').query("path=='P3'").set_index(['candidate_uid','mode'])
    assert len(ref)==180 and len(receivers)==60
    predictions=tab(v,'checkpoint_prediction_metrics')
    p2=predictions.query("path=='P2'").set_index(['candidate_uid','mode','seed'],verify_integrity=True)
    p2settings=tab(v,'receiver_settings').query("path=='P2'").set_index(['candidate_uid','mode'])
    assert len(p2)==180 and len(p2settings)==60
    power=tab(v,'spectre_op_data').set_index('candidate_uid')
    devices=tab(v,'spectre_mos_op').set_index(['candidate_uid','device_name'])
    tables={}
    for path,n,archive in [('P3','spectre_frequency','spectre_ac_response'),('P2','model_c_frequency','prediction_frequency')]:
        t=tab(v,n)
        assert len(t)==30*1201
        tables[path]={k:g for k,g in t.groupby('candidate_uid')}
        if (v/(archive+'.npz')).is_file():
            with np.load(v/(archive+'.npz'),allow_pickle=False) as z:
                for i,cid in enumerate(z['candidate_uid']):
                    g=tables[path][cid]
                    assert z['job_id'][i]==g.job_id.iloc[0]
                    np.testing.assert_array_equal(z['frequency'],g.frequency_hz)
                    for key in ('H_real','H_imag'):np.testing.assert_array_equal(z[key][i],g[key].values)
    for file,field in [('frequency.npy','frequency_hz'),('frequency_raw.npy','frequency_raw_hz')]:
        if (v/file).is_file():
            arr=np.load(v/file,allow_pickle=False)
            for i,j in enumerate(jobs):
                np.testing.assert_array_equal(arr[i] if arr.ndim==2 else arr,tables['P3'][j['candidate_uid']][field])
    eyes=tab(v,'eye_samples').query("path=='P3'")
    results=[]
    for j in jobs:
        c=j['candidate_uid']
        sid=j['job_id']
        receipt=load(v/'spectre_receipts'/(c+'.json'))
        for k in ('candidate_id','job_id','experiment_id','parameter_hash','deck_sha256','parameters'):
            assert receipt[k]==j[k]
        assert [e['state'] for e in receipt['events']].count('ACCEPTED')==1
        assert receipt['backend']=='spectre' and receipt['worker_version']=='2.1.0' and receipt['protocol_version']==2
        assert receipt['status']=='SUCCEEDED' and receipt['audit'] and receipt['simulation_success']
        ph=json.dumps({k:float(x).hex() for k,x in j['parameters'].items()},sort_keys=True,separators=(',',':'))
        assert sha256(ph.encode()).hexdigest()==j['parameter_hash']
        for k in ('P2','P3'):
            g=tables[k][c]
            assert len(g)==1201 and set(g.job_id)=={sid}
            f=g.frequency_hz.to_numpy()
            np.testing.assert_allclose(f,np.logspace(5,11,1201),rtol=1e-10,atol=0)
            z=g.H_real.to_numpy()+1j*g.H_imag.to_numpy()
            np.testing.assert_allclose(g.magnitude_db,20*np.log10(abs(z)),rtol=0,atol=1e-10)
            assert max(abs(np.angle(z*np.exp(-1j*np.deg2rad(g.phase_deg.to_numpy())))))<1e-10
            if k=='P2':
                matched,_=check_receiver(f,z,data,j,p2,p2settings)
        op=power.loc[c]
        assert abs(op.vdd_v*op.i_vdd_a-op.p_vdd_w)<1e-14
        for m in ['M2','M3']:
            x=devices.loc[(c,m)]
            assert abs(x.margin_v-x.vds+x.vdsat)<1e-13
        if raw:
            p=raw/c
            for name,h in receipt['sha256'].items():assert digest(p/name)==h
            arr=np.loadtxt(p/'ac.tsv').reshape(1201,4,3)
            ip,im,oplus,ominus=(arr[:,:,1]+1j*arr[:,:,2]).T
            np.testing.assert_array_equal(arr[:,0,0],g.frequency_raw_hz)
            np.testing.assert_allclose((oplus-ominus)/(ip-im),z,rtol=1e-13,atol=0)
            dc=dict(line.split() for line in (p/'dc.tsv').read_text().splitlines() if line.strip())
            assert abs(float(dc['vdd_v'])*-float(dc['i_vdd_a'])-op.p_vdd_w)<1e-14
            for m in ['M2','M3']:
                for field in ('id','gm','gds','region','vds','vth','vgs','vdsat'):
                    assert float(dc[m+'.'+field])==devices.loc[(c,m),field]
        tests,_=check_receiver(f,z,data,j,ref,receivers)
        x=data[TEST[0]][0]
        y=at_delays(projected(f,z,len(x),range(8)),x,256,range(8))
        w=np.column_stack(list(y.values())).ravel()
        error=max(abs(w-eyes.loc[eyes.candidate_uid==c,'raw'].to_numpy()))
        assert error<TOL
        results.extend(dict(**s,waveform_max_diff=error,p2_mse=m['mse'],p2_abs_diff=m['abs_diff'])
                       for s,m in zip(tests,matched,strict=True))
    df=pd.DataFrame(results)
    main=tab(v,'iteration_improvement').set_index(['candidate_uid','mode'])
    for key,g in df.groupby(['candidate_uid','mode']):
        assert abs(g.mse.mean()-main.loc[key,'ac'])<TOL
    pred=predictions.groupby(['candidate_uid','mode','path']).mse.mean().unstack()
    np.testing.assert_allclose(pred.sort_index()[['P1','P2']],main.sort_index()[['P1','P2']],atol=TOL,rtol=0)
    summary=tab(v,'summary_regular_difficult_full').query("scope=='intact' and group=='Full'").set_index(['mode','iteration'])
    for m,g in df.groupby('mode'):
        table=g.assign(slot=g.candidate_uid.str[:4]).pivot_table(index='slot',columns='iteration',values='mse')
        for t in [0,1,5,10,20]:
            q=summary.loc[m,t]
            assert abs(q.mean_pct-100*(1-table[t]/table[0]).mean())<1e-8
            assert abs(q.pooled_pct-100*(1-table[t].mean()/table[0].mean()))<1e-8
            assert q.improved==((table[t]-table[0]) < -np.maximum(1e-6,table[0]*.001)).sum()
    sums=tab(v,'summary_regular_difficult_full')
    rebuilt=df.assign(slot=df.candidate_uid.str[1:4].astype(int))
    groups={'Full':range(1,7),'Regular':[1,2,3,4],'Difficult':[5,6],
            'Ordinary':[1,2],'Excellent':[3,4],'Difficult_or_Boundary':[5,6]}
    for m,g in rebuilt.groupby('mode'):
        y=g.pivot_table(index='slot',columns='iteration',values='mse')
        x=pred.P1.xs(m,level='mode')
        x=x.to_frame('value').assign(slot=x.index.str[1:4].astype(int),step=x.index.str[6:].astype(int))
        x=x.pivot(index='slot',columns='step',values='value')
        for s in sums[sums['mode']==m].itertuples():
            exclude=set(map(int,str(s.omitted).split('|'))) if s.scope!='intact' else set()
            sel=sorted(set(groups[s.group])-exclude)
            assert len(sel)==s.anchors
            ac=y.loc[sel,s.iteration]
            model=x.loc[sel,s.iteration]
            diff=model-ac
            base=y.loc[sel,0]
            rates=(1-ac/base)*100
            np.testing.assert_allclose([s.mean_mse,s.mean_model,s.mean_pct,s.median_pct,s.pooled_pct,s.mae,s.transfer_mae],
                [ac.mean(),model.mean(),rates.mean(),rates.median(),100*(1-ac.mean()/base.mean()),
                diff.abs().mean(),(diff-x.loc[sel,0]+base).abs().mean()],rtol=0,atol=1e-8)
    print('Independent reconstruction OK',len(df),'MSE max',df.abs_diff.max(),'sample max',df.waveform_max_diff.max())
    return df

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path)
    args=parser.parse_args()
    run(HERE,args.raw)

