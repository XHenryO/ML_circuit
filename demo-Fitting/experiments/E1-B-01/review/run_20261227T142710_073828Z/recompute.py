"""Independent review. Uses only this review directory, NumPy and pandas."""
import numpy as np,pandas as pd,hashlib,json,sys
from pathlib import Path
Q=Path(__file__).resolve().parent
def csv(name):return pd.read_csv(Q/(name+'.csv'),float_precision='round_trip',low_memory=False)
def close(a,b):
    np.testing.assert_allclose(a,b,rtol=2e-9,atol=1e-9)
def run():
    if not __debug__:raise RuntimeError('assertions required')
    if (Q/'checksums.sha256').exists():
        for line in (Q/'checksums.sha256').read_text('utf8').splitlines():
            h,k=line.split('  ',1)
            p=Q/k
            if not p.exists() and k=='representative_responses.npz':continue
            with open(p,'rb') as file:assert h==hashlib.file_digest(file,'sha256').hexdigest(),k
    x=csv('per_sample_metrics').set_index('uid',verify_integrity=True)
    assert len(x)==20000 and x.numeric_op_pass.sum()==14713
    assert (x.groupby('topology').size()==5000).all()
    close(x.complex_sse,x.phase_sse+x.amplitude_sse)
    close(x.complex_nrmse,np.sqrt(x.complex_sse/x.reference_energy))
    close(x.complex_nrmse**2,x.real_nrmse**2+x.imag_nrmse**2)
    close(x.complex_pct,100*x.complex_nrmse)
    close(x.mag_rmse,x.old_mag)
    mat=csv('summary_regular_difficult_full')
    out=csv('outlier_analysis')
    assert len(out)==88000
    count=0
    for t,g in x.groupby('topology'):
        for scope,v in [('All',g),('train',g[g.split=='train']),('val',g[g.split=='val']),('test',g[g.split=='test']),('Pass',g[g.numeric_op_pass]),('Fail',g[~g.numeric_op_pass]),('test_Pass',g[(g.split=='test')&g.numeric_op_pass]),('test_Fail',g[(g.split=='test')&~g.numeric_op_pass])]:
            for category,h in [('Full',v),*v.groupby('difficulty')]:
                rows=mat[(mat.topology==t)&(mat.scope==scope)&(mat.category==category)].set_index('metric')
                if not len(h):continue
                for key in ['mag_rmse','phase_rmse','delay_rmse','complex_nrmse']:
                    y=h[key].values
                    row=rows.loc[key]
                    pooled=np.sqrt(h.complex_sse.sum()/h.reference_energy.sum()) if key=='complex_nrmse' else np.sqrt((y*y).mean())
                    close([y.mean(),y.std(),*np.quantile(y,[.5,.9,.95,.99]),y.max(),pooled],row[['mean','std','median','p90','p95','p99','worst','pooled']].to_numpy(float))
                    assert len(y)==row.n
                    count+=1
                    if category=='Full' and scope in ['All','test']:
                        o=out[(out.metric==key)&(out.topology==t)&(out.scope==scope)].set_index('uid').loc[h.index]
                        close(o.share,y*y/(y*y).sum())
                        close(o.loo,(y.sum()-y)/(len(y)-1))
                        num=h.complex_sse.values if key=='complex_nrmse' else y**2*h.points.values
                        den=h.reference_energy.values if key=='complex_nrmse' else h.points.values
                        close(o.pooled_share,num/num.sum())
                        close(o.loo_pooled,np.sqrt((num.sum()-num)/(den.sum()-den)))
                        if key=='complex_nrmse':
                            dec=csv('complex_error_decomposition')
                            s=dec[(dec.topology==t)&(dec.scope==scope)].iloc[0]
                            close(s.phase_share,h.phase_sse.sum()/h.complex_sse.sum())
                            close(s.phase_share_sample_mean,(h.phase_sse/h.complex_sse).mean())
                            assert s.phase_dominant_n==(h.phase_sse>h.amplitude_sse).sum()
                        med=np.median(y);q1,q3=np.quantile(y,[.25,.75]);mad=np.median(abs(y-med))
                        assert np.array_equal(o.iqr,y>q3+1.5*(q3-q1))
                        assert np.array_equal(o.mad,(mad>0)&(.67448975*(y-med)>3.5*mad))
    st=csv('pole_zero_metrics').set_index('uid',verify_integrity=True).loc[x.index]
    for v in st.itertuples():
        poles=np.array(json.loads(v.poles_rad_s));zeros=np.array(json.loads(v.zeros_rad_s))
        assert ((poles[:,0]<0).all()==v.stable) and ((zeros[:,0]>0).sum()==v.rhp_zeros)
        assert v.tau_s>0 and len(poles)>len(zeros)
    cases=set()
    npz=Q/'representative_responses.npz'
    bundle=np.load(npz) if npz.exists() else None
    for file in (Q/'representatives').glob('*.csv'):
        for uid,g in pd.read_csv(file,float_precision='round_trip').groupby('uid'):
            f=g.hz.values;assert len(g)==1201
            h=g.pred_real.values+1j*g.pred_imag.values
            r=g.ref_real.values+1j*g.ref_imag.values
            if bundle is not None:
                i=list(bundle['uid']).index(uid)
                assert np.array_equal(bundle['H_pred'][i],h) and np.array_equal(bundle['H_ref'][i],r)
            def rms(v):return np.sqrt(np.mean(abs(v)**2))
            def delay(v):return -np.gradient(np.unwrap(np.angle(v)),2*np.pi*f,edge_order=2)*1e12
            row=x.loc[uid]
            ph=np.angle(h*r.conj(),deg=True)
            delta=delay(h)-delay(r)
            j=np.argmin(abs(f-28e9))
            close([rms(20*np.log10(abs(h)/abs(r))),rms(h-r)/rms(r),rms(ph),rms(delta),delta[j],ph[j],f[j]],
                [row.mag_rmse,row.complex_nrmse,row.phase_rmse,row.delay_rmse,row.delay_28,row.phase_28,row.actual28_hz])
            cases.add(uid)
    assert cases==set(csv('selected').uid)
    print('PASS',len(x),'designs,',count,'summary rows,',len(out),'outlier rows,',len(cases),'representative designs. NPZ present:',bundle is not None)
if __name__=='__main__':run()

