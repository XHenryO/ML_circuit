"""Standalone audit of the published CSVs. No private model or simulator required."""
import numpy as np,pandas as pd,hashlib,json
from pathlib import Path
def verify_release(v):
    def get(k):return pd.read_csv(v/(k+'.csv'),float_precision='round_trip',low_memory=False,dtype={'design':str,'snr':str})
    def close(x,y,tol=1e-10):np.testing.assert_allclose(x,y,atol=tol,rtol=0,equal_nan=True)
    if (v/'checksums.sha256').exists():
        for line in (v/'checksums.sha256').read_text('utf8').splitlines():
            ref,k=line.split('  ',1)
            assert hashlib.sha256((v/k).read_bytes()).hexdigest()==ref,k
    m=get('one_step_receiver_metrics')
    z=get('paired_draws').groupby(['path','cohort','candidate']).agg({'mse':'mean','locks':'sum','bit_errors':'sum'})
    assert len(z)==len(m)
    for rec in m.itertuples():
        q=z.loc[rec.path,rec.cohort,rec.candidate]
        close([q.mse,q.locks,q.bit_errors],[rec.mse,rec.success,rec.bit_errors])
        close(rec.ber,rec.bit_errors/rec.total_bits)
        close(rec.ser,2*rec.symbol_errors/rec.total_bits)
    assert (m.runs-m.success).sum()==len(get('r2_failures'))
    by=m.query("path=='P2'").set_index(['cohort','candidate'])
    f=get('one_step_comparison')
    for rec in f.itertuples():
        b=by.loc[rec.cohort,rec.parameter_hash];p=by.loc[rec.cohort,rec.candidate]
        close([rec.mse,rec.base_mse,rec.improvement,rec.percent],[p.mse,b.mse,b.mse-p.mse,100*(b.mse-p.mse)/b.mse])
    sums=get('summary_regular_difficult_full').query("kind=='single' and group=='Full'")
    for u in sums.itertuples():
        t=f[(f.method==u.method)&(f.scale==u.scale)&(f.cohort==u.cohort)]
        assert len(t)==23 and (t.result=='improved').sum()==u.improved
        close([u.mean,u.equal_anchor],[t.percent.mean(),t.groupby('slot').percent.mean().mean()])
        for field,pred in [('prediction_hit','predicted'),('proxy_hit','proxy_improvement')]:
            x=t[t.result.isin(['improved','worse'])]
            close(getattr(u,field),(np.sign(x[pred])==np.sign(x.improvement)).sum()/len(x))
    dirs=get('gradient_direction_agreement')
    for u in dirs.itertuples():
        close(u.actual,by.loc[(u.cohort,u.positive),'mse']-by.loc[(u.cohort,u.negative),'mse'])
    for q in get('direction_statistics').query("part=='all'").itertuples():
        t=dirs[(dirs.cohort==q.cohort)&(dirs.h==q.h)&dirs.status.isin(['improved','worse'])]
        assert len(t)==q.clear and ((t['prediction_'+q.method]*t.actual)>0).sum()==q.correct
    loss=get('gradient_losses')
    for _,t in loss.groupby(['case','snr']):
        b=t.set_index('method')
        for key in ['loss','tau','gain','noise','wave_sha']:assert b.loc['B',key]==b.loc['C',key]
    grad=get('gradient_components').query("method=='C'")
    close(grad.gradient,grad.direct+grad.timing)
    for name in ['implicit_gradient_validation','gradient_validation']:
        t=get(name);assert t.extrapolated.any()
        for _,data in t.groupby(['case','quantity','parameter']):
            h=data.sort_values('h');base,x,y=h.iloc[:3].itertuples(index=False)
            close((y.h**2*x.fd-x.h**2*y.fd)/(y.h**2-x.h**2),base.fd)
            assert (abs(base.ad-base.fd)<=1e-6 or abs(base.ad-base.fd)<=.001*max(abs(base.ad),abs(base.fd))) and base.cosine>=.999
    stats=get('forward_statistics');u=get('lock_point_comparison')
    for q in stats.itertuples():
        t=u[(u.method==q.method)&(u.snr==q.snr)]
        assert len(t)==t.job_id.nunique()==60
        close(q.mae,abs((t.tau-t.r2_time+.5)%1-.5).mean())
        close(q.mse_mae,abs(t[q.loss]-t.r2_mse).mean())
        close(q.rho,t[q.loss].rank().corr(t.r2_mse.rank()))
    return dict(conditions=len(m),closed_trials=int(m.runs.sum()),updates=len(f),directions=len(dirs),forward=len(u),loss_groups=len(loss.groupby(['case','snr'])))
if __name__=='__main__':print(verify_release(Path(__file__).parent))
