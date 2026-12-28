"""Recalculate identities, counts and recommendations from serialized tables only."""
from collections import defaultdict
from itertools import product
import re
import numpy as np
from ..store import rows,read,key,sha,inventory,compare,ROOT,safe

STAGE = 'e1_cascade'


def validate_tables(folder,c):
    expected = set()
    dims = {}
    candidate = c['sps']+[c['support']]
    for mode,pairs in [('clean',list(product(c['channels'],c['eq']))),('noise',c['noise']['pairs'])]:
        for (fc,eq),seed,split,s,m in product(pairs,c['seeds'],c['length'],candidate,c['methods']):
            expected.add((mode,str(fc),eq,str(seed),split,str(s),m))
    def identity(r):
        return tuple(r[k] for k in ('mode','fc','eq','seed','split','sps','method'))
    waves = rows(folder/'waves.csv')
    if {identity(r) for r in waves}!=expected or len(waves)!=len(expected):
        raise ValueError('wave matrix mismatch')
    dims['waves'] = len(waves)
    for file,field,ar in [('outliers','kind',['numeric','decision']),('metrics','rx',['fixed','shared','own'])]:
        table = rows(folder/(file+'.csv'))
        if len(table)!=len(expected)*len(ar) or {(identity(r),r[field]) for r in table}!=set(product(expected,ar)):
            raise ValueError(file+' duplicates/missing')
        dims[file] = len(table)
    seen = defaultdict(list)
    matched = defaultdict(set)
    for r in table:
        n = c['length'][r['split']]
        if int(r['bits'])!=2*n or int(r['symbols'])!=n:
            raise ValueError('wrong denominators')
        for rate,count,div in [('ber','bit_errors',n*2),('ser','symbol_errors',n)]:
            if abs(int(r[count])/div-float(r[rate]))>1e-13:
                raise ValueError('rate mismatch')
        if r['rx']!='shared':
            continue
        matched[r['seed'],r['split']].add(r['symbol_sha'])
        names = ['f'+r['fc']+'_'+r['eq']]
        if r['mode']=='clean':
            names += ['Difficult' if int(r['fc'])==10 or r['eq']=='EQ_H' else 'Regular','Full']
        for name in names:
            seen[r['mode'],name,r['method'],r['split'],int(r['sps'])].append(r)
    if any(len(v)!=1 for v in matched.values()) or len(set.union(*matched.values()))!=len(matched):
        raise ValueError('stream mismatch')
    groups = rows(folder/'groups.csv')
    dims['groups'] = len(groups)
    keys = set()
    for g in groups:
        ident = (g['mode'],g['scope'],g['method'],g['split'],int(g['sps']))
        keys.add(ident)
        group = seen[ident]
        if len(group)!=int(g['count']):
            raise ValueError('aggregate size')
        for k in ['bits','bit_errors']:
            if sum(int(r[k]) for r in group)!=int(g[k]):
                raise ValueError('aggregate total')
        if abs(float(g['ber'])-int(g['bit_errors'])/int(g['bits']))>1e-13:
            raise ValueError('aggregate BER')
        for k in ['wave','mid','sample','d_eh','d_ew','d_isi','d_ber','d_mse','d_time_ui',
                  'worst_eh','worst_ew','worst_left','worst_right']:
            eligible = [abs(float(r[k])) for r in group if r[k]!='']
            if not eligible and not g[k]:
                continue
            if max(eligible)!=float(g[k]):
                raise ValueError('worst '+k)
    if keys!=set(seen) or len(keys)!=len(groups):
        raise ValueError('groups incomplete')
    lim = c['limits']
    plan = rows(folder/'convergence.csv')
    dims['convergence'] = len(plan)
    scopes = {k[:3] for k in seen}
    if len(plan)!=3*len(scopes) or {(r['mode'],r['scope'],r['method'],r['task']) for r in plan}!=set(
            k+(t,) for k in scopes for t in ['wave','decision','eye']):
        raise ValueError('incomplete plan')
    for p in plan:
        def passes(r):
            def val(k):
                return abs(float(r[k]))
            if p['task']=='wave':
                return val('wave')<=lim['nrmse']
            if p['task']=='decision':
                return bool(int(r['cursor_valid'])) and bool(int(r['stable_decision'])) and max(val('mid'),val('sample'))<=lim['nrmse'] and val('d_isi')<=lim['isi']
            return bool(int(r['stable_eye'])) and val('d_eh')<=lim['eh'] and val('d_ew')<=lim['ew']
        good = {}
        for split in ('cal','test'):
            good[split] = [s for s in candidate if all(passes(r) for r in seen[
                p['mode'],p['scope'],p['method'],split,s])]
        possible = set()
        for i,s in enumerate(candidate[:-1]):
            if set(candidate[i:]).issubset(good['cal']):
                possible.add(s)
        chosen = min(possible,default=0)
        confirmed = chosen and all(s in good['test'] for s in candidate if s>=chosen)
        if chosen!=int(p['selected']) or bool(confirmed)!=(p['confirmation']=='PASS'):
            raise ValueError('recommendation mismatch')
    for name in ['reference','metrics','waves','costs','outliers','groups','ranking','noise','t5_replay']:
        for row in rows(folder/(name+'.csv')):
            if any(v.lower() in ('nan','inf','-inf','+inf') for v in row.values()):
                raise ValueError('nonfinite '+name)
    ref = rows(folder/'reference.csv')
    cases = {v[:4] for v in expected}
    expected_ref = {(cs,split,str(grid),rx) for cs,split,rx in product(
        cases,c['length'],['own','fixed','shared']) for grid in candidate+c['fine_40' if cs[1]=='40' else 'fine']}
    if len(ref)!=len(expected_ref) or {((r['mode'],r['fc'],r['eq'],r['seed']),r['split'],r['sps'],r['rx']) for r in ref}!=expected_ref:
        raise ValueError('incomplete reference')
    ranks = rows(folder/'ranking.csv')
    neq = len(c['eq'])
    if len(ranks)!=len(c['channels'])*len(c['methods'])*len(candidate)*(len(c['seeds'])+1)*4*neq*(neq-1)//2:
        raise ValueError('ranking size')
    if len({tuple(x[k] for k in ['fc','seed','method','sps','metric','eq_a','eq_b']) for x in ranks})!=len(ranks):
        raise ValueError('duplicate rank key')
    dims.update(reference=len(ref),ranking=len(ranks))
    dims['verified'] = True
    return dims


def verify_review(folder):
    if not (folder/'FILES.csv').is_file():
        return ['missing FILES.csv']
    items = rows(folder/'FILES.csv')
    failures = compare(folder,items,'FILES.csv')
    if failures:
        return failures
    for item in items:
        if (folder/item['path']).stat().st_size!=int(item['bytes']):
            failures.append('size '+item['path'])
    info = read(folder/'manifest.json')
    if folder.name!=info['run_id'] or key(read(folder/'resolved_config.json'))!=info['config_sha']:
        failures.append('wrong review identity')
    for r in rows(folder/'checks.csv'):
        if not (folder/r['evidence']).is_file():
            failures.append('broken evidence '+r['evidence'])
    for link in re.findall(r'\]\(([^)]+)\)',(folder/'SUMMARY.md').read_text(encoding='utf8')):
        if not (folder/link).is_file():
            failures.append('broken link '+link)
    validate_tables(folder,read(folder/'resolved_config.json'))
    return failures


def verify(rid,root=ROOT):
    p = root/'runs'/STAGE/safe(rid)
    m = read(p/'manifest.json')
    if m['run_id']!=rid or m['experiment_id']!='E1-A-01' or m['status']!='completed':
        raise ValueError('wrong ID/status')
    issues = compare(p,m['files'],'manifest.json')
    if issues:
        return issues
    q = root/'review'/STAGE/rid
    issues += verify_review(q)
    if issues:
        return issues
    info = read(q/'manifest.json')
    if info['run_manifest_sha']!=sha(p/'manifest.json') or key(inventory(p/'source',''))!=m['source_sha']:
        issues.append('manifest/snapshot mismatch')
    for k,v in m['data'].items():
        f = root/'data'/STAGE/safe(k)/'manifest.json'
        if not f.is_file() or sha(f)!=v or read(f)['dataset_id']!=k:
            issues.append('broken dataset '+k)
    for item in info['files']:
        if sha(p/'report'/item['path'])!=item['sha256'] or sha(q/item['path'])!=item['sha256']:
            issues.append('review copy '+item['path'])
    return issues
