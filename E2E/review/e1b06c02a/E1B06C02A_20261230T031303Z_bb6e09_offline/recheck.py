"""Independent review check. Uses only the sealed directory, NumPy, pandas and SciPy."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csv(n):return pd.read_csv(ROOT/(n+'.csv'),float_precision='round_trip')
def near(x,y):np.testing.assert_allclose(x,y,atol=1e-12,rtol=1e-11,equal_nan=True)
def run():
    if not __debug__:raise RuntimeError('requires Python assertions')
    for line in (ROOT/'checksums.sha256').read_text('utf8').splitlines():
        h,k=line.split('  ',1)
        assert digest(ROOT/k)==h,k
    config=json.loads((ROOT/'resolved_config.json').read_text('utf8'))
    all_ids={}
    jobs=csv('spectre_job_manifest').set_index('candidate',verify_integrity=True)
    fields=config['model']['order']
    for z in pd.concat([csv('candidate_manifest'),csv('baseline_manifest')]).to_dict('records'):
        p={k:float(z[k]).hex() for k in fields}
        key=hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        assert key==z['candidate']==z['candidate_parameter_hash']
        assert key not in all_ids and bool(z['base'])==(z['method']=='base')
        all_ids[key]=(z['case'],z['method'])
        j=jobs.loc[key]
        assert (j['case'],j.method)==all_ids[key] and j.deck_sha256==z['deck_sha256']
        if j.new:
            assert key.startswith(config['prefixes'][j['case']][['B','C'].index(j.method)])
            assert key!=j.parent_parameter_hash and all_ids.get(key)==(j['case'],j.method)
            q=dict(experiment_id=j.experiment_id,topology='CTLE-IND',candidate_id=j.candidate_uid)
            assert hashlib.sha256(json.dumps(q,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:32]==j.job_id
        if j.status!='PLANNED':
            rp=ROOT/'spectre_receipts'/(j.candidate_uid+'.json')
            rc=json.loads(rp.read_text('utf8'))
            assert digest(rp)==j.receipt_sha256 and rc['job_id']==j.job_id and rc['parameter_hash']==key
            if j.status=='SUCCEEDED':
                assert rc['deck_sha256']==j.deck_sha256 and rc['requested_parameters']==rc['effective_parameters']
                assert {k:v.hex() for k,v in rc['parameters'].items()}==p
    assert len(all_ids)==len(jobs)==24 and jobs.new.sum()==16 and jobs.job_id.is_unique
    for row in jobs.itertuples():assert all_ids[row.parent_parameter_hash]==(row.case,'base')
    val=csv('spectre_validation')
    failures=csv('failure_records')
    assert set(val.loc[~val.physical_valid,'candidate'])==set(failures.loc[failures.kind=='circuit','candidate'])
    ac=csv('spectre_ac_complex')
    assert set(ac.candidate)==set(val.loc[val.ac_valid,'candidate'])
    for _,g in ac.groupby('candidate'):
        near(g.frequency_hz,np.logspace(5,11,1201))
        assert np.isfinite(g[['H_real','H_imag']]).all().all() and g.H_real.iloc[0]<0
    m=csv('receiver_metrics')
    draws=csv('paired_draws')
    ix=['case','path','cohort','method']
    assert len(draws)==len(m)*8 and len(m)==2*(24+val.ac_valid.sum())
    keyed=draws.set_index(ix+['rep'],verify_integrity=True).sort_index()
    for row in m.itertuples():
        g=keyed.loc[(row.case,row.path,row.cohort,row.method)]
        assert list(g.index)==list(range(8)) and g.runs.eq(24).all() and row.runs==192
        assert row.locks==row.success==g.locks.sum() and row.bit_errors==g.bit_errors.sum()
        assert row.total_bits==g.total_bits.sum()
        near(row.mse,g.mse.mean());near(row.ber,row.bit_errors/row.total_bits)
        near(row.lock,row.locks/192)
        bad=failures[(failures.candidate==row.candidate)&(failures.path==row.path)&(failures.cohort==row.cohort)]
        assert (bad.lock==0).sum()==192-row.locks
    assert len(csv('baseline_regression'))==64
    computed={}
    for row in csv('paired_comparison').itertuples():
        key=row.case,row.path,row.cohort
        if row.result=='invalid':
            assert row.path=='P3' and not val[(val['case']==row.case)&val.physical_valid].shape[0]==3
            continue
        x,y=('B','C') if row.comparison=='C-B' else ('base',row.comparison)
        base=keyed.loc[(*key,'base')].mse.mean()
        a=keyed.loc[(*key,x)].mse-keyed.loc[(*key,y)].mse
        h=t.ppf(.975,7)*a.std(ddof=1)/np.sqrt(8)
        diff=a.mean();percent=100*diff/base
        near([row.improvement,row.percent,row.half95],[diff,percent,h])
        verdict='tie' if abs(diff)<=max(.000001,.001*base) else 'uncertain' if abs(diff)<=h else 'improved' if diff>0 else 'worse'
        assert verdict==row.result
        computed[key+(row.comparison,)]=(percent,verdict)
    summary=csv('summary_regular_difficult_full').set_index(['cohort','group'])
    transfer=csv('optimization_transfer')
    rank=csv('ranking_consistency').set_index('cohort')
    out=csv('outlier_analysis')
    for label,sub in transfer.groupby('cohort'):
        sub=sub[sub.valid]
        for path in ['P2','P3']:
            if 'Adv_'+path not in sub:continue
            for name,col in [('B','I_B_'),('C','I_C_'),('C-B','Adv_')]:
                values=[computed[(k,path,label,name)][0] for k in sub['case']]
                near(sub[col+path],values)
                for group,mask in [('Regular',sub.slot<5),('Difficult',sub.slot>=5),('Full',sub.slot>0)]:
                    near(summary.loc[(label,group),col+path],sub.loc[mask,col+path].mean())
        if 'Adv_P3' in sub and len(sub):
            near(sub.Adv_Error,sub.Adv_P2-sub.Adv_P3)
            same=[computed[(k,'P2',label,'C-B')][1]==computed[(k,'P3',label,'C-B')][1] for k in sub['case']]
            near(rank.loc[label,'rank_match_rate'],np.mean(same))
        for field,g in out[out.cohort==label].groupby('metric'):
            v=sub.set_index('case').loc[g['case'],field].to_numpy()
            near(g.contribution,v**2/(v@v) if v@v else v*0)
    print('PASS | 24 identities |',len(m)*192,'starts |',int(jobs.status.eq('PLANNED').sum()),'planned | no Spectre')
if __name__=='__main__':run()

