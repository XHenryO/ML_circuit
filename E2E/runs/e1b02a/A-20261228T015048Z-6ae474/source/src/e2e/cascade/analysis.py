"""Paired reductions with selection restricted to calibration records."""
from itertools import combinations
from collections import defaultdict
import numpy as np

TASKS = ('wave','decision','eye')
MEASURES = ['wave','mid','sample','d_isi','d_eh','d_ew','d_mse','d_ber','d_time_ui','worst_eh','worst_ew',
            'worst_left','worst_right','d_margin','d_ew_interp','residual','noise_nrmse','tail_isi']


def quality(r,lim,task):
    if task=='wave':
        targets = {'wave':'nrmse'}
    elif task=='decision':
        if not r['cursor_valid']:
            return 'FAIL','zero_cursor'
        targets = {'mid':'nrmse','sample':'nrmse','d_isi':'isi'}
    else:
        targets = {'d_eh':'eh','d_ew':'ew'}
    if task!='wave' and not int(r['stable_'+task]):
        return 'INCONCLUSIVE','reference'
    bad = [k for k,t in targets.items() if abs(float(r[k]))>lim[t]]
    return ('FAIL','+'.join(bad)) if bad else ('PASS','')


def scopes(r):
    yield 'f'+str(r['fc'])+'_'+r['eq']
    if r['mode']=='clean':
        yield r['group']
        yield 'Full'


def reduce_rows(c,metrics,split,mode):
    bins = defaultdict(list)
    for r in metrics:
        if r['rx']=='shared' and r['mode']==mode and r['split']==split:
            for scope in scopes(r):
                bins[scope,r['method'],r['sps']].append(r)
    result = []
    for (scope,method,sps),batch in sorted(bins.items()):
        stats = dict(scope=scope,mode=mode,split=split,method=method,sps=sps,count=len(batch),
                     bits=sum(r['bits'] for r in batch),bit_errors=sum(r['bit_errors'] for r in batch))
        stats['ber'] = stats['bit_errors']/stats['bits']
        stats['mse'] = np.mean([r['mse'] for r in batch])
        stats['invalid_cursor'] = sum(not r['cursor_valid'] for r in batch)
        for k in MEASURES:
            available = [r for r in batch if r[k]!=None]
            if not available:
                stats[k] = None
                continue
            worst = max(available,key=lambda r:abs(r[k]))
            stats[k] = abs(worst[k])
            if k in ['wave','mid','sample','d_isi','d_eh','d_ew']:
                stats['worst_'+k+'_id'] = worst['case_id']
        for name in TASKS:
            flags = [quality(r,c['limits'],name) for r in batch]
            stats[name+'_status'] = next((f for f in ['INCONCLUSIVE','FAIL'] if any(x[0]==f for x in flags)),'PASS')
            stats[name+'_reason'] = '|'.join(sorted({x[1] for x in flags if x[1]}))
        result.append(stats)
    by = {(r['scope'],r['method'],r['sps']):r for r in result}
    for r in result:
        nxt = by.get((r['scope'],r['method'],2*r['sps']))
        for field in ['wave','mid','d_isi','d_eh','d_ew']:
            r['next_minus_'+field] = nxt[field]-r[field] if nxt and nxt[field]!=None and r[field]!=None else ''
    return result


def nominate(c,grouped):
    bins = defaultdict(dict)
    for r in grouped:
        if r['split']!='cal':
            raise ValueError('selection must use calibration only')
        bins[r['mode'],r['scope'],r['method']][r['sps']] = r
    nominations = []
    for (mode,scope,method),by in sorted(bins.items()):
        if set(by)!=set(c['sps']+[c['support']]):
            raise ValueError('incomplete support')
        for task in TASKS:
            pick = next((s for s in c['sps'] if all(r[task+'_status']=='PASS'
                                                   for u,r in by.items() if u>=s)),0)
            reasons = [f"{s}:{v[task+'_reason']}" for s,v in sorted(by.items()) if v[task+'_reason']]
            status = 'CANDIDATE' if pick else ('INCONCLUSIVE' if any('reference' in x for x in reasons) else 'UNMET')
            nominations.append(dict(mode=mode,scope=scope,method=method,task=task,selected=pick,
                                    calibration=status,cal_reason=' '.join(reasons)))
    return nominations


def confirm(nominations,groups):
    out = []
    for row in nominations:
        subset = [r for r in groups if r['split']=='test' and all(r[k]==row[k] for k in ('mode','scope','method'))
                  and r['sps']>=row['selected']]
        key = row['task']
        failed = [s for s in subset if s[key+'_status']!='PASS']
        status = 'NOT_RUN' if not row['selected'] else ('PASS' if not failed else (
                 'INCONCLUSIVE' if any(v[key+'_status']=='INCONCLUSIVE' for v in failed) else 'FAIL'))
        out.append(dict(**row,confirmation=status,
                 failures=' '.join(str(s['sps'])+':'+s[key+'_reason'] for s in failed) if row['selected'] else ''))
    return out


def check_extremes(outliers):
    groups = defaultdict(list)
    for r in outliers:
        groups[tuple(r[k] for k in ['mode','split','fc','eq','sps','method','kind'])].append(r)
    for batch in groups.values():
        all_mean = np.mean([v['rms']**2 for v in batch])
        for r in batch:
            others = [v['rms']**2 for v in batch if v['seed']!=r['seed']]
            r['loo_rms'] = np.sqrt(np.mean(others)) if others else ''
            r['loo_delta'] = r['loo_rms']-np.sqrt(all_mean) if others else ''


def ranking(c,metrics,reference):
    ref = {(r['case_id'],r['sps']):r for r in reference if r['rx']=='shared' and r['split']=='test'}
    sets = defaultdict(dict)
    for r in metrics:
        if r['mode']=='clean' and r['split']=='test' and r['rx']=='shared':
            for seed in (r['seed'],'pooled'):
                batch = sets[r['fc'],r['method'],r['sps'],str(seed)]
                batch.setdefault(r['eq'],[]).append(r)
    results = []
    lim = c['limits']
    for (fc,m,s,seed),group in sets.items():
        for a,b in combinations(group,2):
            for metric in ['mse','eh','ew','ber']:
                def delta(resolution):
                    def avg(name):
                        return np.mean([r[metric] if not resolution else ref[r['case_id'],resolution][metric]
                                        for r in group[name]])
                    return avg(a)-avg(b)
                observed = delta(None)
                rr = delta(c['fine_40' if fc==40 else 'fine'][-1])
                grid = delta(s)
                budget = dict(mse=lim['rank_mse'],eh=lim['eh'],ew=lim['ew'],
                              ber=lim['rank_ber_count']/sum(r['bits'] for r in group[a]))[metric]
                uncertainty = budget+sum(np.mean([r['ref_'+metric] for r in group[k]]) for k in (a,b))
                near = min(abs(observed),abs(rr))<=uncertainty
                flip = rr*observed<0
                results.append(dict(fc=fc,seed=seed,method=m,sps=s,metric=metric,eq_a=a,eq_b=b,
                         delta=observed,ref_delta=rr,grid_delta=grid,uncertainty=uncertainty,
                         difference_error=observed-rr,nominal_flip=int(flip),
                         status='tie' if near else ('flip' if flip else 'agree')))
    by = defaultdict(list)
    for v in results:
        by[tuple(v[k] for k in ['fc','seed','method','metric','eq_a','eq_b'])].append(v)
    for group in by.values():
        for v in group:
            v['restored_sps'] = next((s for s in c['sps'] if s>v['sps'] and
                                       all(q['status']=='agree' for q in group if q['sps']>=s)),'') if v['status']=='flip' else ''
    return results
