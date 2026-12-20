"""Additional saved-result consistency checks and research summaries; no inference."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'demo/reports/step3c_learning_curve_analysis'
HIST=ROOT/'Inverse-main/dataset/analysis/stage4ab/joint_analysis'
TOP=['SD-CTLE','CTLE-IND','CTLE-RC','CTLE-Path']
def read(n):return pd.read_csv(OUT/(n+'.csv'))
def save(n,d):pd.DataFrame(d).to_csv(OUT/(n+'.csv'),index=False,encoding='utf-8-sig')

def main():
    inventory=read('experimental_inventory');selected=inventory[inventory.selected]
    coverage=[];configs=[];parents=[];consistency=[];pop=[];plans=[]
    for _,r in selected.iterrows():
        folder=ROOT/r.parent/r.run;c=yaml.safe_load((folder/'config.yaml').read_text());ids=json.loads((folder/'identity.json').read_text());s=json.loads((folder/'summary.json').read_text());rows=pd.read_csv(folder/'samples.csv');p=pd.read_csv(folder/'validation/predictions.csv')
        tr=c['training'].copy();tr.pop('seed');configs.append(dict(model=r.model,size=r['size'],seed=r.seed,training_json=json.dumps(tr,sort_keys=True),model_json=json.dumps(c['model'],sort_keys=True),representation_json=json.dumps(c[r.model],sort_keys=True),manifest_sha=ids['data']['signature']['manifest_sha'],split_sha=ids['data']['signature']['split_sha'],runtime_cohort=r.cohort))
        for (split,t,g,op),b in rows.groupby(['split','topology','sampling_group','numeric_op_pass']):coverage.append(dict(model=r.model,size=r['size'],seed=r.seed,split=split,topology=t,sampling_group=g,op_pass=op,n=len(b)))
        parent=pd.read_csv(folder.parent/'learning_curve.csv');match=parent[parent['run'].astype(str).str.endswith(r.run)] if 'run' in parent else pd.DataFrame()
        diffs=[]
        if len(match)==1:
            for k,v in s['val'].items():
                for col in [k,'val_'+k]:
                    if col in match and isinstance(v,(int,float)):diffs.append(abs(float(match.iloc[0][col])-v))
        consistency.append(dict(model=r.model,size=r['size'],seed=r.seed,parent_row_found=len(match)==1,parent_numeric_fields=len(diffs),max_difference=max(diffs) if diffs else np.nan,summary_matches_validation_metrics=s['val']==json.loads((folder/'validation/metrics.json').read_text())))
        if r.model=='gnn':
            for t in ['ALL']+TOP:
                a=p if t=='ALL' else p[p.topology==t]
                sq=a.rmse_db.to_numpy()**2;ix=np.argsort(sq)[::-1];tot=sq.sum()
                pop.append(dict(size=r['size'],seed=r.seed,topology=t,n=len(a),top1pct_sse_share=sq[ix[:max(1,int(len(a)*.01))]].sum()/tot,top5pct_sse_share=sq[ix[:max(1,int(len(a)*.05))]].sum()/tot))
    save('coverage_by_split_group_op',coverage);save('configuration_validation',configs);save('parent_result_consistency',consistency);save('error_concentration',pop)
    g=read('sampling_group_analysis_runs');pairs=[]
    for (model,t,name,seed),d in g.groupby(['model','topology','sampling_group','seed']):
        a=d[d['size']==3000].iloc[0];b=d[d['size']==4000].iloc[0]
        pairs.append(dict(model=model,topology=t,sampling_group=name,seed=seed,val_n=b.val_n,training_n_before=a.train_n,training_n_after=b.train_n,rmse_gain=a.rmse_db-b.rmse_db,core_gain=a.rmse_core_db-b.rmse_core_db,accuracy_gain_pp=100*(b.accuracy-a.accuracy)))
    save('sampling_group_marginal_gain',pairs)
    # Every threshold refers to saved error, with repeated model predictions not independent samples.
    path=read('path_sample_analysis');pdiff=[];pcache=[]
    for _,i in selected[selected.model=='gnn'].iterrows():
        p=pd.read_csv(ROOT/i.parent/i.run/'validation/predictions.csv');a=p[p.topology=='CTLE-Path'].set_index('uid');pcache.append((a.rmse_db.to_dict(),a.rmse_db.rank(ascending=False,method='min').to_dict()))
    for _,r in path.iterrows():
        vals=[];ranks=[]
        for values,rank in pcache:
            vals.append(float(values[r.uid]));ranks.append(int(rank[r.uid]))
        pdiff.append(dict(uid=r.uid,predictions_n=len(vals),above_1db_all15=all(x>1 for x in vals),above_2db_all15=all(x>2 for x in vals),top25_all15=all(x<=25 for x in ranks)))
    save('path_persistence',pdiff)
    # Read actual historic A/B summaries and extract their source paths and counts.
    for t in TOP:
        for stage in ['stage4a','stage4b']:
            folder=ROOT/'Inverse-main/dataset/setup/stage4'/t/stage
            files=[folder/'summary.json'] if (folder/'summary.json').exists() else list(folder.glob('_checkpoints/*/summary.json'))
            for f in files:
                s=json.loads(f.read_text(encoding='utf-8-sig'));plans.append(dict(topology=t,stage=stage,source=str(f.relative_to(ROOT)),planned=s.get('planned_count'),ac_valid=s.get('ac_valid_count'),numeric_op_pass=s.get('numeric_op_pass_count'),sampling_group_counts=json.dumps(s.get('sampling_group_counts',{}))))
    save('historical_stage_inventory',plans)
    d=pd.read_csv(HIST/'cross_topology_matching.csv');save('historical_cross_topology',d[(d.dataset=='AB')&(d.band.isin(['all','10_40']))&(d.representation=='mag')&(d.source!=d.target)&(d.mag_threshold.isin([.5,1]))])
    pc=pd.read_csv(HIST/'parameter_coverage_summary.csv');save('historical_parameter_coverage',pc)
    cv=pd.read_csv(HIST/'coverage_convergence_summary.csv');save('historical_coverage_selected',cv[(cv.method=='random')&(cv.op_subset==True)][['topology','n_train','n_ref','mag_cover_0.5_mean','core_cover_0.5_mean','param_cover_0_1_mean']])
    phase=pd.read_csv(HIST/'phase_ablation_summary.csv');phase=phase[(phase.dataset=='AB')&(phase.mag_threshold==1)&(phase.phase_threshold==10)&(phase.source!=phase.target)&(phase.representation=='joint')];save('historical_relative_phase',phase)
    # Final response strata: retained full-grid true shape labels already saved by evaluation.
    strata=[]
    for _,r in selected[selected.model=='gnn'].iterrows():
        p=pd.read_csv(ROOT/r.parent/r.run/'validation/predictions.csv')
        for t in TOP:
            a=p[p.topology==t]
            for field in ['peak_region','peak_frequency_ghz_bin','peaking_db_bin','peak_gain_db_bin']:
                for group,b in a.groupby(field):strata.append(dict(size=r['size'],seed=r.seed,topology=t,field=field,group=group,n=len(b),op_pass_rate=b.numeric_op_pass.mean(),rmse_db=np.sqrt(np.mean(b.rmse_db**2)),core_rmse_db=np.sqrt(np.mean(b['rmse_db_10-40']**2)),p95_db=b.rmse_db.quantile(.95)))
    save('response_strata',strata)
    # Note cohorts separately at topology and marginal levels, not only overall.
    for name,keys in [('gnn_topology_curve_runs',['size','cohort','topology']),('marginal_gain_runs',['model','topology','from_size','to_size','metric','cohort'])]:
        d=read(name);cols=['rmse_db','rmse_core_db','p95_db'] if 'topology_curve' in name else ['gain','relative_reduction']
        a=d.groupby(keys)[cols].agg(['mean','std','count']).reset_index();a.columns=['_'.join(x).rstrip('_') for x in a.columns];save(name.replace('_runs','_environment'),a)
    print('Supplement complete')

if __name__=='__main__':main()
