"""Portable review audit. Run with Python 3.11+ and a single review directory."""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import sys
import re
import itertools


def verify(folder):
    def rows(name):
        with (folder/name).open(encoding='utf-8-sig',newline='') as f:
            yield from csv.DictReader(f)

    def confirm(condition, label):
        if not condition:
            raise ValueError(str(label))

    files = list(rows('FILES.csv'))
    names = {f['path'] for f in files}
    present = {f.relative_to(folder).as_posix() for f in folder.rglob('*') if f.is_file() and f.name!='FILES.csv'}
    confirm(names==present and len(names)==len(files),('file list',names^present))
    for f in files:
        p = folder/f['path']
        with p.open('rb') as stream:
            confirm(p.stat().st_size==int(f['bytes']) and hashlib.file_digest(stream,'sha256').hexdigest()==f['sha256'],p)
    for link in re.findall(r'\]\(([^)]+)\)',(folder/'SUMMARY.md').read_text(encoding='utf8')):
        confirm(link in names,link)
    for r in rows('checks.csv'):
        confirm(r['evidence'] in names,r['evidence'])
        confirm((abs(float(r['measured'])-float(r['theory']))<=float(r['tolerance']))==(r['status']=='PASS'),r)
    c = json.loads((folder/'resolved_config.json').read_text())
    m = json.loads((folder/'manifest.json').read_text())
    confirm(hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()==m['config_sha'],'configuration')
    cand = c['sps']+[c['support']]
    counts = defaultdict(int)
    groups = defaultdict(list)
    seen = set()
    refs = {(r['case_id'],int(r['sps']),r['split']):r for r in rows('reference.csv') if r['rx']=='shared'}
    lim = c['limits']
    for r in rows('metrics.csv'):
        split,mode = r['split'],r['mode']
        k = (mode,int(r['fc']),r['eq'],int(r['seed']),r['method'],int(r['sps']),split,r['rx'])
        confirm(k not in seen,k)
        seen.add(k)
        n = c['length'][split]
        for label,num,den,expected in [('ber','bit_errors','bits',n*2),('ser','symbol_errors','symbols',n)]:
            confirm(int(r[den])==expected and float(r[label])==int(r[num])/expected,k)
        if r['rx']!='shared':
            continue
        if split=='test' and int(r['sps']) in c['sps']:
            counts[mode] += 1
        fine = int(r['ref_sps'])
        hi,lo = [refs[r['case_id'],s,split] for s in [fine,fine//2]]
        def delta(a,b,name):
            return abs(float(a[name])-float(b[name]))
        for measure in ['eh','ew','isi','mse','ber','time_ui']:
            if measure=='isi' and not int(r['cursor_valid']):
                confirm(not r['isi'] and not r['d_isi'],k)
            else:
                confirm(abs(delta(r,hi,measure)-abs(float(r['d_'+measure])))<1e-12,(k,measure))
        timing_ok = delta(hi,lo,'time_ui')<=lim['delay_ui']
        valid_eye = timing_ok and all(delta(hi,lo,h)<=lim[h]*lim['reference_fraction'] for h in ('eh','ew'))
        valid_dec = (timing_ok and delta(hi,lo,'isi')<=lim['isi']*lim['reference_fraction'] and
                     float(r['ref_sample'])<=lim['nrmse']*lim['reference_fraction'])
        r['ok'] = dict(wave=float(r['wave'])<=lim['nrmse'],
          decision=valid_dec and bool(int(r['cursor_valid'])) and max(float(r['mid']),float(r['sample']))<=lim['nrmse']
                   and abs(float(r['d_isi']))<=lim['isi'],
          eye=valid_eye and all(abs(float(r['d_'+h]))<=lim[h] for h in ['eh','ew']))
        targets = ['f'+r['fc']+'_'+r['eq']]
        if mode=='clean':
            targets.extend(['Full','Difficult' if int(r['fc'])==10 or r['eq']=='EQ_H' else 'Regular'])
        for scope in targets:
            groups[mode,scope,r['method'],split,int(r['sps'])].append(r)
    expected = {(mode,fc,eq,seed,method,s,split,rx)
                for mode,pairs in [('clean',list(itertools.product(c['channels'],c['eq']))),('noise',c['noise']['pairs'])]
                for (fc,eq),seed,method,s,split,rx in itertools.product(
                    pairs,c['seeds'],c['methods'],cand,c['length'],['fixed','own','shared'])}
    confirm(seen==expected,'missing or extra combinations')
    gseen = set()
    for g in rows('groups.csv'):
        idx = g['mode'],g['scope'],g['method'],g['split'],int(g['sps'])
        confirm(idx not in gseen,idx)
        gseen.add(idx)
        members = groups[idx]
        confirm(len(members)==int(g['count']),idx)
        confirm(int(g['bits'])==sum(int(r['bits']) for r in members),idx)
        confirm(int(g['bit_errors'])==sum(int(r['bit_errors']) for r in members),idx)
        confirm(int(g['bit_errors'])/int(g['bits'])==float(g['ber']),idx)
        confirm(abs(float(g['mse'])-sum(float(r['mse']) for r in members)/len(members))<1e-11,idx)
        for field in ['wave','mid','sample','d_eh','d_ew','d_isi','d_mse','d_ber','worst_eh','worst_ew']:
            values = [abs(float(r[field])) for r in members if r[field]]
            confirm(max(values)==float(g[field]) if values else not g[field],(idx,field))
    confirm(gseen==set(groups),'groups')
    choices = list(rows('convergence.csv'))
    seen_choices = set()
    for p in choices:
        k = p['mode'],p['scope'],p['method']
        task = p['task']
        confirm((k,task) not in seen_choices,'duplicate choice')
        seen_choices.add((k,task))
        def valid(split,s):
            return all(r['ok'][task] for r in groups[k+(split,s)])
        selected = 0
        for s in reversed(cand):
            if not valid('cal',s):
                break
            if s<c['support']:
                selected = s
        confirm(selected==int(p['selected']),(p,selected))
        passed = selected>0 and all(valid('test',s) for s in cand if s>=selected)
        confirm(passed==(p['confirmation']=='PASS'),p)
    confirm(len(choices)==3*len({g[:3] for g in groups}),'choice count')
    print('PASS',m['run_id'],len(names)+1,'files',len(seen),'metric rows',dict(counts),
          len(groups),'groups',len(choices),'recommendations')


if __name__=='__main__':
    verify(Path(sys.argv[1]))
