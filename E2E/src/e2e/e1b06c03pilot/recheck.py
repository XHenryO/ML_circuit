"""Offline verification of a standalone PILOT review directory."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
DIR=Path(__file__).resolve().parent
def read(k):return pd.read_csv(DIR/(k+'.csv'),float_precision='round_trip')
def close(x,y):np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-12)
def run():
    if not __debug__:raise RuntimeError('require assertions')
    for line in (DIR/'checksums.sha256').read_text('utf8').splitlines():
        h,p=line.split('  ',1)
        assert hashlib.sha256((DIR/p).read_bytes()).hexdigest()==h,p
    a=read('optimization_trajectory')
    g=read('gradient_history').set_index(['slot','iteration'])
    attempts=read('attempts')
    bounds=json.loads((DIR/'bounds.json').read_text('utf8'))
    def key(row):
        vals={}
        for q in bounds:
            k=q['field'];x=float(row[k]);vals[k]=x.hex()
            assert q['min']<=x<=q['max']
            if 'step' in q:close(x/q['step'],round(x/q['step']))
        return hashlib.sha256(json.dumps(vals,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert len(a)==204 and len(g)==200
    shared=json.loads((DIR/'shared_manifest.json').read_text('utf8'))
    for s,z in a.groupby('slot'):
        assert list(z.iteration)==list(range(51)) and np.all(np.diff(z.loss)<=0)
        before=shared['samples'][s-3]['parameter_hash']
        for _,row in z.iterrows():
            it=row.iteration
            assert row.parameter_hash==key(row) and row.incoming_hash==before
            if it:
                grad=g.loc[s,it]
                assert grad.at_hash==before
                if pd.isna(grad.alarm):
                    for q in bounds:
                        k=q['field']
                        close(grad['gradient_'+k],grad['direct_'+k]+grad.dL_dtau*grad['derivative_'+k])
                used=attempts[(attempts.slot==s)&(attempts.iteration==it)]
                assert len(used)==row.attempts and len(used)<=(1 if it==1 else 6)
                close(used.alpha,[.01/2**i for i in range(len(used))])
                for _,u in used.iterrows():assert u.at_hash==before and u.candidate==key(u)
                assert int(used.accepted.sum())==int(row.accepted)
                if row.accepted:
                    last=used.iloc[-1]
                    assert last.accepted and last.candidate==row.parameter_hash and last['dot']<0
                    assert row.previous_loss-row.loss>max(1e-12,1e-10*row.previous_loss)
                else:assert before==row.parameter_hash
            before=row.parameter_hash
    assert read('first_step_regression').history_match.all()
    assert read('receiver_regression').passed.all() and read('streams').byte_match.sum()==64
    metric=read('receiver_metrics')
    keys=['cohort','route','slot','iteration']
    draws=read('paired_draws').set_index(keys+['rep'],verify_integrity=True).sort_index()
    assert len(metric)==60 and len(draws)==480 and metric.runs.sum()==11520
    for row in metric.itertuples():
        q=draws.loc[row.cohort,row.route,row.slot,row.iteration]
        assert len(q)==8 and q.runs.eq(24).all() and row.success==q.success.sum() and row.total_bits==6291456
        close(row.mse,q.mse.mean());close(row.ber,q.bit_errors.sum()/row.total_bits)
        close(row.ser,q.symbol_errors.sum()*2/row.total_bits)
        if row.route=='C':assert a[(a.slot==row.slot)&(a.iteration==row.iteration)].parameter_hash.item()==row.parameter_hash
    for row in read('paired_changes').itertuples():
        u=draws.loc[row.cohort,row.route0,row.slot,row.step0][row.metric]
        v=draws.loc[row.cohort,row.route1,row.slot,row.step1][row.metric]
        close(row.before_minus_after,(u-v).mean());close(row.half95,(u-v).std()*t.ppf(.975,7)/np.sqrt(8))
    core=read('core_results')
    for row in core.itertuples():
        q=metric[(metric.cohort==row.cohort)&(metric.slot==row.slot)&(metric.route=='C')].set_index('iteration')
        close([row.mse0,row.mse50,row.drop_pct],[q.loc[0,'mse'],q.loc[50,'mse'],100*(1-q.loc[50,'mse']/q.loc[0,'mse'])])
    for row in pd.concat([read('groups'),read('leave_one_out')]).itertuples():
        q=core[(core.cohort==row.cohort)&core.slot.isin(list(map(int,row.slots.split('|'))))]
        close(row.mean_drop_pct,q.drop_pct.mean())
    for (label,k),z in read('outliers').groupby(['cohort','metric']):
        v=core[core.cohort==label].set_index('slot').loc[z.slot,k].values
        close(z.square_share,v*v/(v@v))
    events=read('failure_records')
    assert (events.lock==0).sum()==(metric.runs-metric.success).sum()
    print('PASS | 4 continuous chains | 200 rounds |',int(a.accepted.sum()),'accepted | 11520 starts | 64 input hashes')
if __name__=='__main__':run()

