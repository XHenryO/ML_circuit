"""Within-topology Stage 4A/B/C Development analysis. No blind files are opened."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import ctle_dataset_loader as historical
import stage4ab_joint_analysis as step2
from stage4c_analysis_report import figures, report, summary_report

TOPS = historical.TOPOLOGIES
STAGES = {'4A': 1000, '4B': 4000, '4C': 4500}
COHORTS = {'4A': ('4A',), '4B': ('4B',), '4C': ('4C',),
           'AB': ('4A','4B'), 'ABC': ('4A','4B','4C')}
BANDS = {'all': (1e5,1e11), 'low': (1e5,1e8), 'main': (5e9,60e9), 'core': (10e9,40e9)}
FB = np.array([.0001,.1,1,5,10,20,30,35,40,48,60,np.nextafter(100.,np.inf)])
PB = np.array([0,1,3,6,10,15,20,np.inf])
RULES = list(historical.RULES) + ['region_pass']
METRICS = ['lf_gain_db','peak_gain_db','peaking_db','peak_ghz','post_3db_ghz',
           'gain_10ghz_db','gain_25ghz_db','gain_40ghz_db','gain_50ghz_db',
           'power_mw','saturation_margin_v','vout_cm_v','vout_diff_dc_v','i_vdd_a','bias_pair_mismatch_pct']
PAIRS = {
 'SD-CTLE': [('rs_ohm','cs_f'),('w_finger_m','l_m'),('rl_ohm','ibias_a')],
 'CTLE-IND': [('ind_h','rl_ohm'),('ind_h','cs_f'),('rl_ohm','ibias_a')],
 'CTLE-RC': [('rlf_ohm','clf_f'),('clf_f','cs_f'),('rlf_ohm','cs_f')],
 'CTLE-Path': [('cmul_f','rmul_ohm'),('ibias_a','ibiass_a'),('w_finger_m','ws_finger_m')]}
THRESHOLDS = {'parameters': [.05,.1,.2], 'magnitude': step2.MT.tolist(),
              'shape': step2.MT.tolist(), 'relative_phase': [2,5,10,20,30],
              'complex': step2.CT.tolist(), 'magnitude_core': step2.MT.tolist(),
              'magnitude_low': step2.MT.tolist()}


def read(path):
    return json.loads(path.read_bytes())


def csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding='utf-8-sig')


def save(tables, name, rows):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(tables / (name+'.csv'), index=False, encoding='utf-8-sig')
    return df


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_topology(project, top):
    base = project/'dataset/setup/stage4'/top
    fields = []
    frames, responses, inputs = [], [], []
    grid = None
    for stage,n in STAGES.items():
        root = base / ('stage'+stage.lower())
        design, config, plan = [read(root/name) for name in ('topology.json','config.json','sampling_plan.json')]
        stage_fields = [p['field'] for p in design['parameters']]
        require(not fields or set(stage_fields)==set(fields), f'{top} {stage}: parameters differ')
        require(design['response_definition']=='(out_p-out_n)/(in_p-in_n)'
                and config['expected_points']==1201, f'{top}: AC contract')
        fields = stage_fields
        files = [root/'data'] if (root/'data/ac_response.npz').is_file() else sorted((root/'_checkpoints').glob('batch_*/data'))
        stage_rows = 0
        for data in files:
            publication = read(data.parent/'summary.json')
            tables = {name:csv(data/(name+'.csv')) for name in ('parameters','sampling_manifest',
                      'validation','response_metrics','circuit_op','mos_op')}
            manifest = tables['sampling_manifest'].set_index('sample_id',verify_integrity=True)
            if stage=='4C':
                require(manifest['split'].eq('development').all(), 'Non-development data in 4C')
            with np.load(data/'ac_response.npz',allow_pickle=False) as z:
                ids = pd.Index(z['sample_ids'].astype(str),name='sample_id')
                h = z['H_real'] + 1j*z['H_imag']
            f = np.load(data/'frequency.npy',allow_pickle=False)
            require(grid is None or np.allclose(f,grid,rtol=1e-12,atol=0),'Frequency axes differ')
            grid = f
            require(len(f)==1201 and np.isfinite(h).all() and h.shape==(len(ids),1201)
                    and ids.is_unique and len(ids)==len(manifest), f'{top} {stage}: AC dataset')
            align = {}
            for name in ('parameters','validation','response_metrics','circuit_op'):
                t = tables[name].set_index('sample_id',verify_integrity=True)
                require(set(ids)==set(t.index), f'{top} {stage} {name}: ID mismatch')
                align[name] = t.loc[ids]
            v, m, c = (align[k] for k in ('validation','response_metrics','circuit_op'))
            manifest = manifest.loc[ids]
            require(v.ac_data_pass.eq('pass').all(), 'Expected accepted AC rows only')
            op = v.get('numeric_op_pass',manifest['numeric_op_pass']).map(historical.truth)
            require(op.notna().all(), 'Unresolved Numeric OP label')
            q = align['parameters'][fields].astype(float).copy()
            q['op'] = op.astype(bool)
            q['stage'] = stage
            q['group'] = manifest.sampling_group
            for k in RULES:
                q[k] = v[k]
            q['failure_reason'] = v.failure_reason
            for k in ['lf_gain_db','peak_gain_db','peaking_db','gain_10ghz_db','gain_25ghz_db','gain_40ghz_db','gain_50ghz_db']:
                q[k] = pd.to_numeric(m[k],errors='coerce')
            q['peak_ghz'] = pd.to_numeric(m.peak_frequency_hz,errors='coerce')/1e9
            q['post_3db_ghz'] = pd.to_numeric(m.post_peak_3db_frequency_hz,errors='coerce')/1e9
            q['peak_status'] = m.peak_location
            q['post_status'] = m.post_peak_3db_status
            q['power_mw'] = pd.to_numeric(c.p_vdd_w,errors='coerce')*1e3
            for k in ('vout_cm_v','vout_diff_dc_v','i_vdd_a'):
                q[k] = pd.to_numeric(c[k],errors='coerce')
            bp,bn = ('i_ibias1_a','i_ibias2_a') if top=='CTLE-Path' else ('i_bias1_a','i_bias2_a')
            p = pd.to_numeric(c[bp],errors='coerce')
            nn = pd.to_numeric(c[bn],errors='coerce')
            q['bias_pair_mismatch_pct'] = 200*abs(abs(p)-abs(nn))/(abs(p)+abs(nn)).replace(0,np.nan)
            mos = tables['mos_op'].copy()
            require(mos.groupby('sample_id').device_name.nunique().reindex(ids).eq(len(design['devices'])).all(),
                    f'{top}: MOS instance counts')
            q['saturation_margin_v'] = pd.to_numeric(mos.saturation_margin_v,errors='coerce').groupby(mos.sample_id).min().reindex(ids)
            for k,role in [('main','main'),('aux','aux')]:
                sub = mos[mos.role.str.contains(role,case=False,regex=False)]
                q[k+'_min_margin_v'] = pd.to_numeric(sub.saturation_margin_v,errors='coerce').groupby(sub.sample_id).min().reindex(ids)
            q['mos_negative_margin_n'] = pd.to_numeric(mos.saturation_margin_v,errors='coerce').lt(0).groupby(mos.sample_id).sum().reindex(ids)
            q['sample_id'] = ids
            q['block'] = data.relative_to(project).as_posix()
            stage_rows += len(q)
            frames.append(q)
            responses.append(h)
            inputs.append({'stage':stage,'data':q.block.iloc[0],'n':len(q),
                           'summary_keys': sorted(publication), 'plan_keys': sorted(plan)})
        require(n==stage_rows,f'{top} {stage}: count {stage_rows} vs {n}')
    q = pd.concat(frames,ignore_index=True)
    require(not q.duplicated(['stage','sample_id']).any(),'Duplicate source key')
    H = np.concatenate(responses)
    require((abs(H)>0).all(), 'Exact zero H needs explicit distance handling')
    return q,H,grid,fields,inputs


def targets(d):
    f,p = d.peak_ghz,d.peaking_db
    interior = d.peak_status.eq('interior')
    mid = interior & f.ge(5) & f.lt(60)
    core = interior & f.ge(10) & f.lt(40)
    p3,p310 = p.ge(3), p.ge(3)&p.lt(10)
    checks = {'target_main_f':mid,'target_core_f':core,'peaking_ge3':p3,'peaking_3_10':p310,
              'core_ge3':core&p3,'core_3_10':core&p310,'main_ge3':mid&p3,'main_3_10':mid&p310,
              'high_40_60_ge3':interior&f.ge(40)&f.lt(60)&p3,
              'mid_high_20_35_ge3':interior&f.ge(20)&f.lt(35)&p3,
              'peaking_10_15':p.ge(10)&p.lt(15),'peaking_ge15':p.ge(15),
              'main_strong_peaking':mid&p.ge(10),'high_f_ge35':mid&f.ge(35),
              'post_3db_valid':d.post_3db_ghz.notna()}
    for k,v in checks.items():
        d[k] = v
    return list(checks)


def stat(x):
    v = np.asarray(x,dtype=float)
    good = v[np.isfinite(v)]
    qs = np.percentile(good,[0,5,25,50,75,95,100]) if len(good) else np.full(7,np.nan)
    return dict(n=len(v),valid_n=len(good),missing_n=len(v)-len(good),
                **dict(zip(('min','p05','p25','median','p75','p95','max'),qs)))


def median(x):
    valid = x.dropna()
    return valid.median() if len(valid) else np.nan


def pscale(d, fields, plan):
    x = d[fields].to_numpy(float,copy=True)
    bounds = plan['groups']['global_lhs']['bounds']
    for i,key in enumerate(fields):
        lo,hi = bounds[key]
        if plan['scales'][key]=='log':
            require(x[:,i].min()>0, f'{key} must be positive for log')
            x[:,i] = np.log10(x[:,i])
            lo,hi = np.log10([lo,hi])
        x[:,i] = (x[:,i]-lo)/(hi-lo)
    return x


def cohorts(d):
    for ds, stages in COHORTS.items():
        s = d.stage.isin(stages).to_numpy()
        yield ds,'all',s
        yield ds,'OP',s & d.op.to_numpy()


def count_targets(d, names, selection):
    t = d.loc[selection,names]
    out = {}
    for k in names:
        out[k+'_n'] = int(t[k].sum())
        out[k+'_rate'] = t[k].mean()
    return out


def basic_tables(d, fields, x, names, groups, top, p4b, early, tables):
    primary, distributions, peaks, op_reasons, causes, power = [], [], [], [], [], []
    parameter, associations, combos, group_rows, boundaries = [], [], [], [], []
    for ds,subset,sel in cohorts(d):
        q = d.loc[sel]
        primary.append(dict(cohort=ds,subset=subset,n=len(q),op_n=int(q.op.sum()),op_rate=q.op.mean(),
                            **count_targets(d,names,sel)))
        for k in METRICS:
            distributions.append(dict(cohort=ds,subset=subset,metric=k,**stat(q[k])))
        for k in ('peak_status','post_status'):
            for category,count in q[k].value_counts(dropna=False).items():
                peaks.append(dict(cohort=ds,subset=subset,metric=k,status=category,n=count,rate=count/len(q)))
        for i,k in enumerate(fields):
            s = x[sel,i]
            parameter.append(dict(cohort=ds,subset=subset,parameter=k,**stat(q[k]),
                coordinate_lt0_n=int((s<0).sum()),coordinate_gt1_n=int((s>1).sum()),
                near_low_n=int(((s>=0)&(s<=.05)).sum()),near_high_n=int(((s>=.95)&(s<=1)).sum())))
        for goal in ('core_3_10','main_ge3','main_strong_peaking','high_40_60_ge3'):
            for metric in ('peak_gain_db','lf_gain_db','power_mw','ibias_a'):
                power.append(dict(cohort=ds,subset=subset,goal=goal,metric=metric,**stat(q.loc[q[goal],metric])))
    for ds in COHORTS:
        base = d[d.stage.isin(COHORTS[ds])]
        for label,q in [('all',base), *list(base.groupby('group'))]:
            failed = q.loc[~q.op]
            for k in RULES:
                op_reasons.append(dict(cohort=ds,group=label,rule=k,n=len(q),fail_rows=len(failed),
                    fail_n=int(q[k].eq('fail').sum()),unknown_n=int(q[k].eq('unknown').sum())))
            if label=='all' or ds in ('4B','4C'):
                masks = failed[RULES].eq('fail')
                combinations = Counter('+'.join(k for k,v in row.items() if v) or 'no_explicit_fail'
                                       for row in masks.to_dict('records'))
                for combo,count in combinations.items():
                    causes.append(dict(cohort=ds,group=label,rules=combo,n=count,
                                       denominator=len(q),op_fail_denominator=len(failed)))
                for tag,count in Counter(token.strip() for s in failed.failure_reason
                                         for token in set(str(s).split(';')) if token.strip()).items():
                    causes.append(dict(cohort=ds,group=label,rules='reason:'+tag,n=count,
                                       denominator=len(q),op_fail_denominator=len(failed)))
        for state,q in list(base.groupby('op')):
            for k in tools_for_op(fields):
                combos.append(dict(cohort=ds,op=bool(state),field=k,**stat(q[k])))
        for label,q in [('all',base),('OP',base[base.op])]:
            focus = fields+['peak_ghz','peaking_db','peak_gain_db','lf_gain_db','power_mw','op']
            cor = q[focus].assign(peak_ghz=q.peak_ghz.where(q.peak_status.eq('interior')),op=q.op.astype(int)).corr(method='spearman')
            for a in fields:
                for b in focus[len(fields):]:
                    associations.append(dict(cohort=ds,subset=label,parameter=a,outcome=b,
                                             spearman=cor.loc[a,b],n=len(q) if b!='peak_ghz' else q.peak_status.eq('interior').sum()))
    for g in groups:
        name = g['name']
        for stage in ('4B','4C'):
            s = d.stage.eq(stage)&d.group.eq(name)
            q = d[s]
            for subset,selection in [('all',s),('OP',s&d.op)]:
                r = d[selection]
                group_rows.append(dict(stage=stage,group=name,subset=subset,n=len(r),op_n=int(r.op.sum()),
                    op_rate=r.op.mean(),peak_gain_median=median(r.peak_gain_db),
                    lf_gain_median=median(r.lf_gain_db),power_mw_median=median(r.power_mw),
                    rationale=g['rationale'],frozen_development_n=g['development_count'],
                    early_development_n=early.get(name),**count_targets(d,names,selection)))
            for k,b in g['parameter_bounds'].items():
                h = p4b['groups'][name]['bounds'][k]
                boundaries.append(dict(stage=stage,group=name,parameter=k,scale=p4b['scales'][k],
                    unit=b['unit'],b_lower=h[0],b_upper=h[1],c_lower=b['lower'],c_upper=b['upper'],
                    bounds_changed=not np.allclose(h,[b['lower'],b['upper']],rtol=1e-12,atol=0),
                    quantization=b['quantization_step'],**stat(q[k])))
        require(int((d.stage.eq('4C')&d.group.eq(name)).sum())==g['development_count'],
                f'{top}/{name} final count mismatch')
    for name,rows in [('cohort_targets',primary),('metric_quantiles',distributions),('peak_and_crossing_status',peaks),
                      ('op_checks',op_reasons),('op_overlap',causes),('goal_tradeoffs',power),
                      ('parameter_coverage',parameter),('parameter_associations',associations),
                      ('op_pass_fail_distributions',combos),('group_comparison',group_rows),
                      ('group_parameter_bounds',boundaries)]:
        save(tables,name,rows)
    return pd.DataFrame(primary),pd.DataFrame(group_rows)


def tools_for_op(fields):
    return fields + METRICS + ['mos_negative_margin_n']


def grid_tables(d, x, fields, tables, rng, repetitions):
    f,p = d.peak_ghz.to_numpy(),d.peaking_db.to_numpy()
    fi,pi = np.searchsorted(FB,f,side='right')-1,np.searchsorted(PB,p,side='right')-1
    usable = d.peak_status.eq('interior').to_numpy() & (fi>=0)&(fi<11)&(pi>=0)&(pi<7)
    cell = np.where(usable,pi*11+fi,-1)
    d['cell'] = cell
    records, contrib, equal, pair_rows = [],[],[],[]
    for subset, allowed in [('all', np.ones(len(d),bool)),('OP',d.op.to_numpy())]:
        sets = {k:np.flatnonzero(allowed & d.stage.isin(v).to_numpy()) for k,v in COHORTS.items()}
        def hist(indices):
            c = cell[indices]
            return np.bincount(c[c>=0],minlength=77)
        counts = {k:hist(v) for k,v in sets.items()}
        for ds,c in counts.items():
            for i,n in enumerate(c):
                low,hi = i%11,i//11
                records.append(dict(cohort=ds,subset=subset,cell=i,f_low=FB[low],f_high=FB[low+1],
                    p_low=PB[hi],p_high=PB[hi+1],n=n,rate=n/len(sets[ds]),
                    ab_n=counts['AB'][i],abc_n=counts['ABC'][i],
                    new_vs_AB=counts['AB'][i]==0 and counts['ABC'][i]>0,
                    sparse_ab=1<=counts['AB'][i]<5))
        c_groups = d.iloc[sets['4C']].groupby('group')
        for g,q in c_groups:
            c = hist(q.index)
            for i in np.flatnonzero(c):
                contrib.append(dict(subset=subset,group=g,cell=i,new_samples=c[i],ab_n=counts['AB'][i],
                    stage4c_total_in_cell=counts['4C'][i],fraction_of_new_cell=c[i]/counts['4C'][i]))
        for a,b in [('4B','4C'),('AB','ABC')]:
            n = min(len(sets[a]),len(sets[b]))
            for r in range(repetitions):
                for ds in (a,b):
                    ix = rng.choice(sets[ds],n,replace=False)
                    equal.append(dict(subset=subset,compare=f'{a}:{b}',cohort=ds,rep=r,n=n,
                        occupied=int((hist(ix)>0).sum()),sparse_cells=int(((hist(ix)>0)&(hist(ix)<5)).sum()),
                        core_hits=int(d.core_3_10.iloc[ix].sum())))
        for ds, i1 in sets.items():
            for a,b in PAIRS[d.attrs['topology']]:
                ia,ib = fields.index(a),fields.index(b)
                cols = x[i1][:,[ia,ib]]
                edges = [np.linspace(x[:,j].min()-1e-10,x[:,j].max()+1e-10,21) for j in (ia,ib)]
                h = np.histogram2d(*cols.T,bins=edges)[0].astype(int)
                for row,col in np.ndindex(h.shape):
                    pair_rows.append(dict(cohort=ds,subset=subset,parameter_x=a,parameter_y=b,
                        x_low=edges[0][row],x_high=edges[0][row+1],y_low=edges[1][col],y_high=edges[1][col],n=h[row,col]))
    save(tables,'equal_size_cells',equal)
    save(tables,'parameter_pair_grids',pair_rows)
    return save(tables,'coverage_cells',records),save(tables,'group_cells',contrib)


def standard_representations(H, f, x):
    mag = 20*np.log10(abs(H))
    yield 'parameters',x
    yield 'magnitude',mag
    yield 'magnitude_core',mag[:,(f>=1e10)&(f<=4e10)]
    yield 'magnitude_low',mag[:,(f>=1e5)&(f<=1e8)]
    yield 'shape',mag-mag[:,:1]
    phase = np.unwrap(np.angle(H),axis=1)*180/np.pi
    yield 'relative_phase',phase-phase[:,:1]
    yield 'complex',np.column_stack((H.real,H.imag))*np.sqrt(2)


def validation_errors(project, top, d, names, tables, rng, repeats):
    demo = project.parent/'demo'
    manifest = demo/'results/gnn/GNN-01/diagnostics/step3d/run_20261216T_step3d_summary/runs.csv'
    if not manifest.exists():
        return None
    runs = pd.read_csv(manifest)
    hist = d[d.stage.ne('4C')].reset_index().set_index(['stage','sample_id'],verify_integrity=True)
    frames = []
    for row in runs[runs.variant.eq('extended')].itertuples():
        root = demo / row.run.replace('\\','/') / 'validation'
        if not (root/'predictions.csv').is_file():
            continue
        v = pd.read_csv(root/'predictions.csv')
        w = v[v.topology.eq(top)].copy()
        a = hist.reindex(pd.MultiIndex.from_frame(w[['stage','sample_id']]))
        match = a['index'].notna().to_numpy()
        match &= a.group.to_numpy()==w.sampling_group.to_numpy()
        for key in names:
            match &= np.isclose(w[key],a[key],rtol=1e-12,atol=0)
        require(match.all(),f'{top}: Stage 3D validation identity proof failed')
        w['index'] = a['index'].to_numpy()
        w['seed'] = row.seed
        if top=='CTLE-Path' and (root/'responses.npz').is_file():
            with np.load(root/'responses.npz',allow_pickle=False) as z:
                row_ix = w.prediction_row.to_numpy(int)
                require(z['uid'][row_ix].tolist()==w.uid.tolist(),'Step 3D prediction NPZ identity mismatch')
                hz = z['frequency_hz']
                w['error_focus'] = np.sqrt(np.mean((z['predicted_db']-z['true_db'])
                    [row_ix][:,(hz>=1e5)&(hz<=1e8)]**2,axis=1))
        else:
            w['error_focus'] = w['rmse_db_10-40']
        frames.append(w[['index','uid','seed','error_focus','rmse_db_all']])
    if not frames:
        return None
    matched = pd.concat(frames,ignore_index=True)
    require(not matched.duplicated(['index','seed']).any()
        and matched.groupby('index').uid.nunique().eq(1).all(),'Validation pairing changed')
    merged = matched.groupby('index').agg(error=('error_focus','mean'),full_error=('rmse_db_all','mean'),
                                         seeds=('seed','nunique')).reset_index()
    require(merged.seeds.eq(len(frames)).all(),'Incomplete seed pairing')
    high = merged.error.ge(merged.error.quantile(.9))
    merged['high_error'] = high
    merged['group'] = d.group.iloc[merged['index']].to_numpy()
    save(tables,'historical_validation_errors',merged.assign(
        sample_id=d.sample_id.iloc[merged['index']].to_numpy(),
        stage=d.stage.iloc[merged['index']].to_numpy()))
    g = merged.groupby('group').agg(val_n=('error','size'),high_n=('high_error','sum'),
          focus_rmse_mean=('error','mean'),full_rmse_mean=('full_error','mean')).reset_index()
    groupcounts = d.groupby(['stage','group']).size().unstack(fill_value=0)
    g['stage4b_n'] = g.group.map(groupcounts.loc['4B']).fillna(0).astype(int)
    g['stage4c_n'] = g.group.map(groupcounts.loc['4C']).fillna(0).astype(int)
    save(tables,'historical_error_by_group',g)
    return merged


def distance_jobs(d, validation, rng, repeats):
    n = len(d)
    ab = d.stage.ne('4C').to_numpy()
    c = ~ab
    jobs = []
    for subset, allowed in [('all',np.ones(n,bool)),('OP',d.op.to_numpy())]:
        for k,q,r in [('AB_LOO',ab,ab),('C_to_AB',c,ab),('C_LOO',c,c)]:
            jobs.append((k,subset,-1,np.flatnonzero(q&allowed),np.flatnonzero(r&allowed)))
        hist, b, new = (np.flatnonzero(mask&allowed) for mask in (ab,d.stage.eq('4B').to_numpy(),c))
        for r in range(repeats):
            hold = rng.choice(hist, min(500,len(hist)//5),replace=False)
            pool = np.setdiff1d(hist,hold)
            br = np.setdiff1d(b,hold)
            k = min(len(br),len(new))
            suffix = [('holdout_AB',pool),('holdout_ABC',np.r_[pool,new]),
                      ('holdout_B_equal',rng.choice(br,k,replace=False)),
                      ('holdout_C_equal',rng.choice(new,k,replace=False)),
                      ('holdout_ABC_equal_AB',rng.choice(np.r_[pool,new],len(pool),replace=False))]
            jobs.extend((kind,subset,r,hold,ref) for kind,ref in suffix)
        if validation is not None:
            vi = validation['index'].to_numpy(int)
            query = vi[allowed[vi]]
            pool = np.setdiff1d(hist,vi)
            k = min(len(pool),len(new))
            for i in range(repeats):
                jobs.extend([('error_AB_equal',subset,i,query,rng.choice(pool,k,False)),
                             ('error_C_equal',subset,i,query,rng.choice(new,k,False))])
    return jobs


def nearest_many(x, jobs, chunk):
    # Compute one block at a time and reuse it across comparisons and draws.
    n = len(x)
    x = np.ascontiguousarray(x, dtype=np.float64)
    sq = (x*x).sum(1)
    values = [np.full(len(q),np.nan) for _,_,_,q,_ in jobs]
    neighbors = [np.full(len(q),-1,dtype=int) for _,_,_,q,_ in jobs]
    for lo in range(0,n,chunk):
        hi = min(n,lo+chunk)
        block = np.maximum(sq[lo:hi,None]+sq[None,:]-2*(x[lo:hi]@x.T),0)
        block[np.arange(hi-lo),np.arange(lo,hi)] = np.inf
        for (_,_,_,queries,refs), dst, ix in zip(jobs,values,neighbors):
            keep = (queries>=lo)&(queries<hi)
            if not keep.any():
                continue
            rows = queries[keep]
            j = np.argmin(block[np.ix_(rows-lo,refs)],axis=1)
            ix[keep] = refs[j]
            # Recompute selected distances from feature differences to avoid cancellation.
            dst[keep] = np.sqrt(np.mean((x[rows]-x[refs[j]])**2,axis=1))
    return zip(jobs,values,neighbors)


def distance_tables(d,H,f,x,validation,tables,rng,reps,chunk):
    jobs = distance_jobs(d,validation,rng,reps)
    records, sensitivity, samples, control, err = [],[],[],[],[]
    thresholds = {}
    for rep, features in standard_representations(H,f,x):
        print(f"  {rep} nearest-neighbor blocks",flush=True)
        results = list(nearest_many(features,jobs,chunk))
        for (job,subset,r,q,refs),distance,nearest in results:
            if job=='AB_LOO':
                thresholds[(rep,subset)] = float(np.quantile(distance,.95))
        for (job,subset,r,q,refs),distance,nearest in results:
            th95 = thresholds[(rep,subset)]
            base = dict(representation=rep,subset=subset,comparison=job,replicate=r,ref_n=len(refs))
            if r<0:
                label = d.group.iloc[q].to_numpy()
                stages = d.stage.iloc[q].to_numpy()
                samples.extend(dict(**base,index=i,nearest_index=j,distance=v,stage=ss,group=g)
                               for i,j,v,ss,g in zip(q,nearest,distance,stages,label))
                for group in ('all',*sorted(set(label))):
                    z = distance if group=='all' else distance[label==group]
                    records.append(dict(**base,group=group,loo_p95=th95,
                        above_loo_p95_n=int((z>th95).sum()),above_loo_p95_rate=float((z>th95).mean()),**stat(z)))
                    for t in THRESHOLDS[rep]:
                        sensitivity.append(dict(**base,group=group,threshold=t,n=len(z),
                                                within_n=int((z<=t).sum()),within_rate=float((z<=t).mean())))
            elif job.startswith('error_'):
                high = validation.set_index('index').high_error.reindex(q).to_numpy()
                for name,keep in [('top_decile',high),('other',~high)]:
                    err.append(dict(**base,error_stratum=name,**stat(distance[keep]),
                        within_1db=float(np.mean(distance[keep]<=1)) if rep.startswith('magnitude') else None))
            else:
                for t in THRESHOLDS[rep]:
                    control.append(dict(**base,threshold=t,within_n=int((distance<=t).sum()),
                                        within_rate=float((distance<=t).mean()),**stat(distance)))
    save(tables,'neighbor_summary',records)
    save(tables,'neighbor_threshold_sensitivity',sensitivity)
    sample = save(tables,'neighbor_values',samples)
    ctrl = save(tables,'heldout_equal_size_distances',control)
    if err:
        save(tables,'historical_error_neighbors',err)
    return pd.DataFrame(records),pd.DataFrame(sensitivity),sample,ctrl,pd.DataFrame(err)


def special_tables(d, x, H, fields, f, top, tables):
    joint = []
    for a,b in PAIRS[top]:
        coords = x[:,[fields.index(a),fields.index(b)]]
        ab = d.stage.ne('4C').to_numpy()
        edges = [np.unique(np.r_[-np.inf,np.quantile(coords[ab,j],[.2,.4,.6,.8]),np.inf]) for j in (0,1)]
        slots = [np.searchsorted(e,coords[:,j],side='right')-1 for j,e in enumerate(edges)]
        for stage,subset,s in cohorts(d):
            for i,j in np.ndindex(len(edges[0])-1,len(edges[1])-1):
                q = d[s&(slots[0]==i)&(slots[1]==j)]
                joint.append(dict(cohort=stage,subset=subset,x=a,y=b,x_bin=i,y_bin=j,n=len(q),
                    x_norm_lo=edges[0][i],x_norm_hi=edges[0][i+1],
                    y_norm_lo=edges[1][j],y_norm_hi=edges[1][j+1],op_n=int(q.op.sum()),op_rate=q.op.mean(),
                    core_n=int(q.core_3_10.sum()),peak_gain_median=median(q.peak_gain_db),
                    peak_ghz_interior_median=median(q.peak_ghz.where(q.peak_status.eq('interior'))),
                    lf_gain_median=median(q.lf_gain_db),power_mw_median=median(q.power_mw)))
    save(tables,'physical_joint_bins',joint)
    if top!='CTLE-Path':
        return
    mag = 20*np.log10(abs(H))
    records, instances, concentration = [],[],[]
    for prominence in (.5,1.):
        for separation in (10,20,40):
            indices = [find_peaks(row,prominence=prominence,distance=separation)[0] for row in mag]
            count = np.array([len(i) for i in indices])
            target = np.array([((f[ix]>=5e9)&(f[ix]<60e9)).sum() for ix in indices])
            for stage,subset,sel in cohorts(d):
                for label in ['all',*sorted(d.group[sel].unique())]:
                    q = sel if label=='all' else sel&d.group.eq(label).to_numpy()
                    records.append(dict(cohort=stage,subset=subset,group=label,prominence_db=prominence,
                        separation_points=separation,n=int(q.sum()),multi_n=int(((count>=2)&q).sum()),
                        multi_5_60_n=int(((target>=2)&q).sum())))
            if prominence==1 and separation==20:
                for j,ix in enumerate(indices):
                    if len(ix)>=2:
                        instances.extend(dict(sample_id=d.sample_id.iloc[j],stage=d.stage.iloc[j],
                            group=d.group.iloc[j],op=bool(d.op.iloc[j]),peak_rank=i+1,frequency_ghz=f[k]/1e9,
                            gain_db=mag[j,k]) for i,k in enumerate(ix))
    for stage,subset,sel in cohorts(d):
        for nm,mask in [('core',d.core_3_10),('high',d.high_40_60_ge3),('main',d.main_ge3)]:
            q = sel&mask.to_numpy()
            if not q.any():
                continue
            spread = np.quantile(x[q],.95,axis=0)-np.quantile(x[q],.05,axis=0)
            for i,field in enumerate(fields):
                concentration.append(dict(cohort=stage,subset=subset,target=nm,n=int(q.sum()),
                    parameter=field,normalized_p95_p05=spread[i]))
    save(tables,'multipoles',records)
    save(tables,'multipole_peak_details',instances)
    save(tables,'target_design_concentration',concentration)


def objective(group):
    if group=='global_lhs':
        return 'coverage'
    if group=='high_peaking':
        return 'main_strong_peaking'
    if group in ('high_frequency_extension','high_frequency_A','high_frequency'):
        return 'high_40_60_ge3'
    if group in ('high_frequency_long_channel','transition_B'):
        return 'parameter_region'
    if group=='mid_high_frequency':
        return 'mid_high_20_35_ge3'
    if group in ('low_rlf','low_clf','high_clf'):
        return 'shape'
    if group=='moderate_peaking':
        return 'main_3_10'
    return 'core_3_10'


def evaluate_groups(group, cells, ns, sensitivity, neighbors, tables):
    rows = []
    for name in group.group.unique():
        a = group[group.group.eq(name)].set_index(['stage','subset'])
        b,c = a.loc[('4B','all')],a.loc[('4C','all')]
        bo,co = a.loc[('4B','OP')],a.loc[('4C','OP')]
        obj = objective(name)
        for subset in ('all','OP'):
            s = cells[(cells.group==name)&(cells.subset==subset)]
            novel = sensitivity[(sensitivity.group==name)&(sensitivity.subset==subset)
                                &(sensitivity.comparison=='C_to_AB')]
            def newer(k,t):
                return 1-novel.loc[novel.representation.eq(k)&novel.threshold.eq(t),'within_rate'].iloc[0]
            param,mag,shape = newer('parameters',.1),newer('magnitude',1),newer('shape',1)
            p = ns[(ns.group==name)&(ns.subset==subset)&(ns.comparison=='C_to_AB')]
            cell_n = int(s.ab_n.eq(0).sum())
            sparse_n = int(s.loc[s.ab_n.lt(5),'new_samples'].sum())
            credit = s.loc[s.ab_n.eq(0),'fraction_of_new_cell'].sum()
            pnov = neighbors[(neighbors.representation=='parameters')&(neighbors.comparison=='C_to_AB')
                             &(neighbors.group==name)&(neighbors.subset==subset)]
            mnov = neighbors[(neighbors.representation=='magnitude')&(neighbors.comparison=='C_to_AB')
                             &(neighbors.group==name)&(neighbors.subset==subset)]
            redundant = int(((pnov.set_index('index').distance>.1)&
                             (mnov.set_index('index').distance<=1)).sum())
            if obj=='coverage':
                score = '目标已实现' if sparse_n>0 or mag>=.05 else '部分实现'
            elif obj=='shape':
                score = '目标已实现' if shape>=.10 and c.op_rate>=.6 else '部分实现' if (shape>=.02 or sparse_n) else '未实现'
            elif obj=='parameter_region':
                par95 = float(p[p.representation.eq('parameters')].above_loo_p95_rate.iloc[0])
                score = ('目标已实现' if co.n>bo.n and c.op_rate>=.6 and
                         (par95>=.10 or sparse_n>=10) else '部分实现' if co.n>bo.n else '现有证据不足')
            elif name=='high_peaking':
                strong = co[obj+'_n']>bo[obj+'_n'] and co[obj+'_rate']>=.10
                score = ('目标已实现' if strong and (shape>=.10 or mag>=.10) else
                         '部分实现' if strong or shape>=.02 or mag>=.02 else '未实现')
            elif bo.n < 20 or co.n < 20:
                score = '现有证据不足'
            elif co[obj+'_rate']>=max(.10,bo[obj+'_rate']-.05) and co[obj+'_n']>bo[obj+'_n']:
                score = '目标已实现'
            elif co[obj+'_n']>0 or sparse_n:
                score = '部分实现'
            else:
                score = '未实现'
            rows.append(dict(group=name,subset=subset,objective=obj,assessment=score,
                stage4b_n=int(b.n),stage4c_n=int(c.n),stage4c_op_n=int(co.n),
                stage4b_op_rate=b.op_rate,stage4c_op_rate=c.op_rate,
                early_development_n=c.early_development_n,denominator=int(co.n if subset=='OP' else c.n),
                b_objective_n=bo.get(obj+'_n'),c_objective_n=co.get(obj+'_n'),
                b_objective_rate=bo.get(obj+'_rate'),c_objective_rate=co.get(obj+'_rate'),
                b_core_op_n=int(bo.core_3_10_n),c_core_op_n=int(co.core_3_10_n),
                b_core_op_rate=bo.core_3_10_rate,c_core_op_rate=co.core_3_10_rate,
                b_lf_gain_op=bo.lf_gain_median,c_lf_gain_op=co.lf_gain_median,
                b_peak_gain_op=bo.peak_gain_median,c_peak_gain_op=co.peak_gain_median,
                b_power_mw_op=bo.power_mw_median,c_power_mw_op=co.power_mw_median,
                parameter_novel_rate=param,magnitude_novel_rate=mag,shape_novel_rate=shape,
                magnitude_above_loo_p95=float(p[p.representation.eq('magnitude')].above_loo_p95_rate.iloc[0]),
                parameter_above_loo_p95=float(p[p.representation.eq('parameters')].above_loo_p95_rate.iloc[0]),
                new_cells=cell_n,new_cell_fractional_credit=credit,sparse_or_new_samples=sparse_n,
                parameter_novel_magnitude_similar_n=redundant,rationale=c.rationale))
    return save(tables,'group_evaluation',rows)


def run(project,output,selected,seed,repeats,chunk):
    setup = project/'dataset/setup'
    policy = read(setup/'stage4/stage4c_preflight/stage4c_preflight_config.json')
    proposal = read(project.parent/'demo/reports/stage4c_sampling_proposal/stage4c_sampling_plan.json')
    earlier = {r['topology']:r['sampling_groups'] for r in proposal['topologies']}
    _,historical_plans,_,_,_ = step2.read_stage4_configs(setup,historical)
    output.mkdir(parents=True,exist_ok=True)
    summaries = []
    for top in selected:
        print(f'{top}: reading formal data',flush=True)
        rng = np.random.default_rng(seed+TOPS.index(top))
        root = output/top
        tables = root/'tables'
        tables.mkdir(parents=True,exist_ok=True)
        groups = next(g['groups'] for g in policy['topologies'] if g['topology']==top)
        earlier_counts = {g['name']:g.get('development_count') for g in earlier[top]}
        p4b = historical_plans[top]
        d,H,f,fields,inputs = load_topology(project,top)
        d.attrs['topology'] = top
        names = targets(d)
        x = pscale(d,fields,p4b)
        source = dict(topology=top,seed=seed+TOPS.index(top),repetitions=repeats,chunk=chunk,inputs=inputs,
            parameter_scale=p4b['scales'],baseline_bounds=p4b['groups']['global_lhs']['bounds'],
            scale_source=p4b['scale_source'],frequency_bins_ghz=FB.tolist(),
            peaking_bins_db=[int(v) if np.isfinite(v) else 'inf' for v in PB],numpy=np.__version__,
            frequency_points=len(f),target_intervals='[lower, upper), interior peak only for peak-frequency targets')
        (root/'run_metadata.json').write_text(json.dumps(source,ensure_ascii=False,indent=2),encoding='utf8')
        save(tables,'observed_design_metrics',d)
        primary, comparison = basic_tables(d,fields,x,names,groups,top,p4b,earlier_counts,tables)
        geo,cells = grid_tables(d,x,fields,tables,rng,repeats)
        special_tables(d,x,H,fields,f,top,tables)
        validation = validation_errors(project,top,d,fields,tables,rng,repeats)
        nn,sensitivity,sample,ctrl,err = distance_tables(d,H,f,x,validation,tables,rng,repeats,chunk)
        grade = evaluate_groups(comparison,cells,nn,sensitivity,sample,tables)
        figures(root,d,H,f,x,fields,primary,geo,grade,sample,err,PAIRS[top])
        summaries.append(report(root,top,primary,geo,grade,ctrl,err,validation))
        print(f'{top}: reports and figures written',flush=True)
    summary_report(output,summaries)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--topology',choices=('all',*TOPS),default='all')
    p.add_argument('--project',type=Path,default=PROJECT)
    p.add_argument('--output',type=Path)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--repeats',type=int,default=6)
    p.add_argument('--chunk',type=int,default=192)
    p.add_argument('--threads',type=int,default=4)
    args = p.parse_args()
    project = args.project.resolve()
    output = (args.output or project/'reports/stage4c_analysis').resolve()
    if output.is_relative_to(project/'dataset') or output.is_relative_to(project.parent/'demo'):
        p.error('Output cannot be in the original dataset or demo')
    if min(args.repeats,args.chunk,args.threads)<1:
        p.error('repeats, chunk and threads must be positive')
    with threadpool_limits(limits=args.threads):
        run(project,output,TOPS if args.topology=='all' else [args.topology],
            args.seed,args.repeats,args.chunk)
