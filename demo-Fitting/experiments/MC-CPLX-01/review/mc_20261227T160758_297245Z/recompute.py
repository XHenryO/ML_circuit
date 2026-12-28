"""Independent audit with Python >=3.11, NumPy, pandas. No project imports."""
from pathlib import Path
import hashlib,json,sys
import numpy as np,pandas as pd
Q=Path(__file__).resolve().parent
def csv(k):return pd.read_csv(Q/k,low_memory=False,float_precision='round_trip')
def close(x,y):np.testing.assert_allclose(x,y,rtol=1e-8,atol=1e-8)
def audit():
    if not __debug__:raise SystemExit('Use without -O')
    files=csv('FILES.csv')
    optional=set(files.loc[files.local_only,'file'])
    for line in (Q/'checksums.sha256').read_text('utf8').splitlines():
        h,k=line.split('  ',1)
        if not (Q/k).exists() and k in optional:continue
        with open(Q/k,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,k
    summ=csv('summary_regular_difficult_full.csv')
    top=csv('outlier_summary.csv')
    sel=csv('validation_selection.csv')
    history=csv('training_summary.csv')
    pairs=csv('paired_improvement.csv')
    idx=csv('representative_index.csv')
    assert len(history)==30 and len(sel)==60
    tails=csv('outlier_analysis.csv')
    if (Q/'representative_responses.npz').exists():
        data=np.load(Q/'representative_responses.npz')
        assert list(data['uid'])==list(idx.uid)
        assert data['responses'].shape==(len(idx),4,1201)
    for z in sel.itertuples():
        file=Q/'histories'/z.topology/(z.run_id+'.csv')
        if file.exists():
            h=csv(file).query('epoch>0').copy()
            h['beyond']=h.val_mag>z.threshold
            c=h.sort_values(['beyond','val_link_pass','val_phase_pass','val_p95','val_p99','val_worst','epoch']).iloc[0]
            assert c.epoch==z.epoch
    count=n_curves=0
    for t,m in sel.groupby('topology'):
        for budget,d in m.groupby('guard'):
            win=d.sort_values(['eligible','val_link_pass','val_phase_pass','val_p95','val_p99','val_worst','epoch','group'],ascending=[False]+[True]*7).iloc[0]
            assert win.selected and d.selected.sum()==1
        winner=m[(m.guard==1.1)&m.selected].iloc[0]
        repo=Q/'per_sample_metrics'/t
        frames={p.stem:csv(p).set_index('uid',verify_integrity=True) for p in repo.glob('*.csv')}
        base=frames['V1']
        for g,x in frames.items():
            assert x.index.equals(base.index) and len(x)==5000 and x.group.eq(g).all() and x.topology.eq(t).all()
            assert x.split.value_counts().to_dict()==dict(train=4000,val=500,test=500)
            st=csv('pole_zero_metrics/'+t+'/'+g+'.csv.gz').set_index('uid').loc[x.index]
            assert np.array_equal(st.filter(regex='^p[0-9]_real').max(axis=1).values<0,x.stable)
            close(-56e9/st.filter(regex='^p[0-9]_real').max(axis=1).values,x.decay_ui)
            close(100*np.sqrt(x.complex_sse/x.reference_energy),x.complex_pct)
            close(x.complex_sse,x.amplitude_sse+x.phase_sse)
            if g!='V1':
                row=history[(history.topology==t)&(history.group==g)&(history.seed==42)].iloc[0]
                val=x[x.split=='val']
                close([row.val_mag,row.val_link_pass],[val.mag_rmse.mean(),val[val.numeric_op_pass].link_complex_pct.mean()])
            test=x[x.split=='test']
            for scope,y in [('All',x),('train',x[x.split=='train']),('test',test),('val',x[x.split=='val']),('Pass',x[x.numeric_op_pass]),('Fail',x[~x.numeric_op_pass]),('test_Pass',test[test.numeric_op_pass])]:
                stats=summ[(summ.group==g)&(summ.topology==t)&(summ.scope==scope)]
                for cat,v in [('Full',y),*y.groupby('difficulty')]:
                    table=stats[stats.category==cat].set_index('metric')
                    for k in ['mag_rmse','phase_rmse','complex_pct','delay_rmse']:
                        u=v[k].values
                        row=table.loc[k]
                        pooled=100*np.sqrt(v.complex_sse.sum()/v.reference_energy.sum()) if k=='complex_pct' else np.sqrt((u*u).mean())
                        close([u.mean(),u.std(),*np.quantile(u,[.5,.9,.95,.99]),u.max(),pooled],row[['mean','std','median','p90','p95','p99','worst','pooled']].to_numpy(float))
                        if cat=='Full' and scope in ['test','All']:
                            z=top[(top.topology==t)&(top.group==g)&(top.scope==scope)&(top.metric==k)].iloc[0]
                            f=np.sort(u**2);raw=np.sort(v.complex_sse) if k=='complex_pct' else f
                            for n in [1,5,10]:
                                close([f[-n:].sum()/f.sum(),raw[-n:].sum()/raw.sum()],[z['top'+str(n)],z['raw_top'+str(n)]])
                            samples=tails[(tails.topology==t)&(tails.scope==scope)&(tails.group==g)&(tails.metric==k)]
                            sub=v.loc[samples.uid,k].values
                            close(samples.loo,(u.sum()-sub)/(len(u)-1))
                            close(samples.share,sub**2/f.sum())
                            raw_contrib=v.loc[samples.uid,'complex_sse'].values if k=='complex_pct' else sub**2
                            close(samples.raw_share,raw_contrib/raw.sum())
                            for old in ['V1','A0']:
                                if g in ['V1',old]:continue
                                diff=frames[old].loc[v.index,k].values-u
                                rec=pairs[(pairs.topology==t)&(pairs.group==g)&(pairs.scope==scope)&(pairs.metric==k)&(pairs.baseline==old)].iloc[0]
                                close([diff.mean(),np.median(diff),100*(diff>0).mean()],[rec.mean_improvement,rec.median_improvement,rec.better_pct])
                        count+=1
        for uid,a in csv('representatives/'+t+'.csv').groupby('uid'):
            r=a.ref_real.values+1j*a.ref_imag.values; f=a.hz.values
            assert len(a)==1201 and uid in set(idx.uid)
            for k,name in [('V1','V1'),('A0','A0'),(winner.group,'V2')]:
                h=a[name+'_real'].values+1j*a[name+'_imag'].values
                y=frames[k].loc[uid]
                def rms(z):return np.sqrt((abs(z)**2).mean())
                def delay(z):return -np.gradient(np.unwrap(np.angle(z)),2*np.pi*f,edge_order=2)*1e12
                close([rms(20*np.log10(abs(h)/abs(r))),rms(np.angle(h*r.conj(),deg=True)),100*rms(h-r)/rms(r),rms(delay(h)-delay(r))],[y.mag_rmse,y.phase_rmse,y.complex_pct,y.delay_rmse])
                n_curves+=1
    assert n_curves==3*len(idx)
    print('PASS',count,'aggregate rows,',n_curves,'representative predictions,',len(top),'tail checks,',len(sel),'selection rows')
if __name__=='__main__':audit()

