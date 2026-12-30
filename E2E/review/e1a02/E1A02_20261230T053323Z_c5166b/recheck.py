"""Offline checks from the review folder, without PyTorch or access to training code."""
from pathlib import Path
import argparse,json,hashlib
import pandas as pd
import numpy as np
from scipy import stats,optimize
D=Path(__file__).resolve().parent
def load(n):return json.loads((D/(n+'.json')).read_text(encoding='utf-8'))
def data(n):return pd.read_csv(D/(n+'.csv'),float_precision='round_trip',low_memory=False)
def sha(b):return hashlib.sha256(b).hexdigest()
def near(a,b):np.testing.assert_allclose(a,b,atol=2e-12,rtol=1e-10)
def check(compact):
    for line in (D/('upload.sha256' if compact else 'checksums.sha256')).read_text('utf8').splitlines():
        h,key=line.split('  ',1)
        assert sha((D/key).read_bytes())==h,key
    cfg=load('resolved_config')
    s=data('shared_data_validation').sort_values(['seed','rep'])
    assert len(s)==64 and s.byte_match.all()
    assert sha(''.join(f'{u.seed},{u.rep},{u.symbols_sha256},{u.white_sha256}\n' for u in s.itertuples()).encode())==cfg['joint']
    assert load('model_identity')['sha256']==cfg['model_sha']
    rows=data('endpoint_fits' if compact else 'inverse_fit_checkpoints').set_index(['slot','iteration'])
    bounds=load('parameter_bounds')
    def identity(u):
        vals={}
        for q in bounds:
            k=q['field'];x=float(u[k])
            assert q['min']-1e-20<=x<=q['max']+1e-20
            if q.get('step'):near(x/q['step'],round(x/q['step']))
            vals[k]=x.hex()
        return sha(json.dumps(vals,sort_keys=True,separators=(',',':')).encode())
    for _,u in rows.iterrows():
        assert identity(u)==u.parameter_hash and u.max_pole_rad_s<0
    eq=load('free_equalizer_final');p=eq['phi']
    t=data('target_frequency_response');f=t.frequency_hz.values
    assert len(f)==1201 and sha(f.astype('<f8').tobytes())==cfg['freq_raw']
    z=1j*f/28e9;v=-(1+p['b1']*z+p['b2']*z**2+p['b3']*z**3)
    for i in '12':
        u=1j*f/(p['f'+i+'_GHz']*1e9)
        v/=1+2*p['zeta'+i]*u+u*u
    T=t.H_real.values+1j*t.H_imag.values
    near(v,T);assert sha(T.astype('<c16').tobytes())==eq['H_sha256']
    near(np.polyval(eq['num_q_desc'],z*np.pi)/np.polyval(eq['den_q_desc'],z*np.pi),v)
    assert max(np.roots(eq['den_q_desc']).real)<0
    fw=data('frequency_weights');near(fw.frequency_hz,f)
    w=np.gradient(f);w[[0,-1]]/=2
    w*=np.cos(np.pi/2*np.clip((f-80e9)/20e9,0,1))**4
    w*=(10/56e9*np.sinc(f/56e9)**2+cfg['Pn']/load('integration')['B06_Hz'])/(1+(f/20e9)**4)
    w/=w.sum();near(w,fw.weight)
    samples=data('endpoint_responses' if compact else 'selected_frequency_responses')
    phase=2j*np.pi*f/56e9
    grid=np.linspace(-.5,.5,257);basis=np.exp(grid[:,None]*phase)
    for key,g in samples.groupby(['slot','iteration']):
        row=rows.loc[key];near(f,g.frequency_hz)
        h=g.H_real.values+1j*g.H_imag.values
        power=w@abs(h)**2
        cross=w*h*T.conj()
        peak=np.argmax((basis@cross).real)
        def obj(dt):return -(np.exp(dt*phase)@cross).real
        res=optimize.minimize_scalar(obj,bounds=(grid[max(0,peak-1)],grid[min(256,peak+1)]),method='bounded',options={'xatol':1e-13})
        dt=min([res.x,-.5,.5],key=obj)
        assert abs(dt-row.delta_ui)<1e-6 and row.alpha_fit>0
        near(row.alpha_fit,-obj(row.delta_ui)/power)
        aligned=row.alpha_fit*h*np.exp(phase*row.delta_ui)
        near(aligned,g.aligned_real+1j*g.aligned_imag)
        loss=(w@abs(aligned-T)**2)/(w@abs(T)**2)
        near(loss,row.fit_loss);near(np.sqrt(loss),row.weighted_nrmse)
        near(row.raw_nrmse,np.linalg.norm(h-T)/np.linalg.norm(T))
        near(row.aligned_nrmse,np.linalg.norm(aligned-T)/np.linalg.norm(T))
    for n in ['free_equalizer_gradient_check','inverse_fit_gradient_check']:
        assert data(n).query('h==0').passed.all()
    if not compact:
        hist=data('inverse_fit_metrics')
        assert len(hist)==204 and hist.target_hash.eq(eq['H_sha256']).all()
        assert (hist.groupby('slot').fit_loss.diff().dropna()<=0).all()
        hist=data('free_equalizer_trajectory')
        assert len(hist)==21 and hist.accepted.sum()==9
        near(hist.clean+hist.noise,hist.loss)
        near(hist.loss.iloc[-1],eq['loss'])
    a=data('distortion_decomposition')
    near(a.isi_proxy+a.scale_error+a.noise,a.total)
    for tag,index in [('initial',0),('final',2)]:near(load('free_equalizer_'+tag)['loss'],a.total.iloc[index])
    R=data('receiver_metrics');Y=data('paired_draws')
    V=data('route2_endpoints');B=data('route2_paired')
    keys=['cohort','slot','iteration']
    assert len(R)==50 and len(Y)==400 and R.runs.sum()==9600 and len(V)==16
    for frame,batch in [(R,Y),(V,B)]:
        assert not frame.duplicated(keys).any() and not batch.duplicated(keys+['rep']).any()
        frame=frame.set_index(keys).sort_index();groups=batch.groupby(keys)
        assert groups.size().eq(8).all() and batch.runs.eq(24).all()
        for col in ('mse','ber','eye_height','eye_width','jitter'):near(frame[col],groups[col].mean())
        for col in ('bit_errors','total_bits','symbol_errors','success'):near(frame[col],groups[col].sum())
        near(frame.ber,frame.bit_errors/6291456)
    assert data('baseline_regression').absolute.max()<=1e-8 and data('route_comparison_validation').passed.all()
    R=R.set_index(keys);V=V.set_index(keys)
    for n,direct in [('communication_improvement',False),('route_comparison',True)]:
        for row in data(n).itertuples():
            name,i=row.cohort,row.slot
            ref=V.loc[name,i,50] if direct else R.loc[name,i,0]
            goal=R.loc[name,i,50];free=R.loc[name,0,20].mse
            assert identity(V.loc[name,i,50])==V.loc[name,i,50].parameter_hash
            assert R.loc[name,i,0].parameter_hash==V.loc[name,i,0].parameter_hash==cfg['hashes'][i-3]
            def draws(y,it):
                q=y[(y.cohort==name)&(y.slot==i)&(y.iteration==it)].sort_values('rep')
                assert list(q.rep)==list(range(8))
                return q.mse.values
            x=(draws(B,50) if direct else draws(Y,0))-draws(Y,50)
            near(stats.t.interval(.95,7,loc=x.mean(),scale=stats.sem(x)),[row.ci_low,row.ci_high])
            near(row.delta_mse,x.mean());near(row.epsilon,max(1e-6,.001*ref.mse))
            near(row.advantage_pct if direct else row.improvement_pct,100*(1-goal.mse/ref.mse))
            assert row.verdict==('failed' if min(ref.success,goal.success)<192 else 'tie' if abs(x.mean())<=row.epsilon else 'uncertain' if row.ci_low<=0<=row.ci_high else 'improved' if x.mean()>0 else 'worse')
            if not direct:
                near(row.gap,goal.mse-free);near(row.relative_gap_pct,100*row.gap/free)
                near(row.retention_pct,100*x.mean()/(ref.mse-free))
                near(row.nrmse,rows.loc[(i,50),'weighted_nrmse'])
                near([row.initial,row.free,row.final,row.route2],[ref.mse,free,goal.mse,V.loc[name,i,50].mse])
    print('PASS',load('experiment_manifest')['run_id'],'compact' if compact else 'local',len(rows),'fits | 9600 trial aggregates | 16 paired contrasts')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not use -O')
    ap=argparse.ArgumentParser();ap.add_argument('--compact',action='store_true')
    check(ap.parse_args().compact)

