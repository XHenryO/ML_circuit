"""E1-A-01 only. All indexes live below index/e1_cascade."""
import argparse
from collections import defaultdict
import csv
from importlib.metadata import version
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import uuid
import numpy as np
import psutil
from ..store import ROOT,read,rows,write,table,sha,key,inventory,utc,safe,atomic
from .inputs import legacy,data
from .diagnostics import replay,frequency,stress,check
from .matrix import execute,design
from .analysis import reduce_rows,nominate,confirm,ranking,check_extremes
from .costs import benchmark
from .audit import STAGE,verify,validate_tables
from .report import make_figures,summary


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True,encoding='utf8',errors='replace').strip()


def snapshot(p):
    for pattern in ['e1a.py','src/e2e/cascade/*.py','src/e2e/__init__.py','src/e2e/channel.py',
                    'src/e2e/receiver.py','src/e2e/signals.py','src/e2e/store.py','tests/test_cascade*.py',
                    'configs/e1_cascade/*.json','docs/e1_cascade/design.md','docs/e1_cascade/requirements.txt']:
        for file in ROOT.glob(pattern):
            dest = p/'source'/file.relative_to(ROOT)
            with atomic(dest) as tmp:
                tmp.write_bytes(file.read_bytes())
    return key(inventory(p/'source',''))


def index():
    directory = ROOT/'index'/STAGE
    for kind,field in [('runs','run_id'),('data','dataset_id')]:
        result = []
        for f in sorted((ROOT/kind/STAGE).glob('*/manifest.json')):
            d = read(f)
            if d[field]!=f.parent.name or d['experiment_id']!='E1-A-01':
                raise ValueError(f)
            result.append({k:v for k,v in d.items() if k in [field,'experiment_id','start','end','seed','split',
                                'status','parent_run_id','profile','config_sha','source_sha','symbol_sha']})
        if result:
            table(directory/('runs.csv' if kind=='runs' else 'datasets.csv'),result)


def finite(batch):
    for name,items in batch.items():
        for r in items:
            for k,v in r.items():
                if isinstance(v,(float,np.floating)) and not np.isfinite(v):
                    raise ArithmeticError(f'nonfinite {name}/{k}')


def run(profile,parent):
    c = read(ROOT/'configs'/STAGE/(profile+'.json'))
    if c['profile']!=profile or c['stage']!=STAGE or c['rs_hz']!=56e9 or c['experiment_id']!='E1-A-01':
        raise ValueError('invalid profile or units')
    base = ROOT/'runs'/STAGE
    if parent:
        original = read(base/safe(parent)/'manifest.json')
        if original['run_id']!=parent or original['experiment_id']!=c['experiment_id']:
            raise ValueError('wrong parent')
    rid = 'E1-A-01-'+utc()+'-'+key(c)[:6]+'-'+uuid.uuid4().hex[:5]
    p = base/rid
    p.mkdir(parents=True,exist_ok=False)
    folder = p/'report'
    folder.mkdir()
    stamp = time.perf_counter()
    loglines = []
    def log(message):
        line = f'{time.perf_counter()-stamp:.1f}s {message}'
        print(line,flush=True)
        loglines.append(line)
        write(p/'logs/progress.txt','\n'.join(loglines))
    log(rid)
    cmd = subprocess.list2cmdline([sys.executable,*sys.argv])
    info = dict(run_id=rid,experiment_id=c['experiment_id'],stage=STAGE,status='running',profile=profile,
                parent_run_id=parent,start=utc(),config_sha=key(c),version=c['version'],generator=c['generator'],
                algorithm=c['algorithm'],data={},command=cmd,planes=['UI left edge','channel out = noise in',
                'CTLE out before timing','receiver after affine'],units='Hz, UI, ps, normalized amplitude')
    write(p/'manifest.json',info)
    try:
        env = dict(python=sys.version,platform=platform.platform(),processor=platform.processor(),
                   packages={k:version(k) for k in ['numpy','scipy','numba','psutil','matplotlib','pytest']},
                   cpu_count=os.cpu_count(),available_bytes=psutil.virtual_memory().available,
                   free_bytes=shutil.disk_usage(p).free,threads=1,device='CPU')
        info.update(environment=env,head=git('rev-parse','HEAD'),branch=git('branch','--show-current'),
                    source_sha=snapshot(p))
        write(p/'git.txt',git('status','--branch','--short','-uall','--','.')+'\n')
        info['workspace_sha'] = sha(p/'git.txt')
        write(p/'environment.json',env)
        write(p/'command.txt',cmd)
        write(p/'resolved_config.json',c)
        write(folder/'resolved_config.json',c)
        shutil.copyfile(ROOT/'docs/e1_cascade/design.md',folder/'design.md')
        baseline = legacy(c)
        info['old'] = baseline[2]
        info['cases'] = [q['case_id'] for flag in [False,True] for q in design(c,flag)]
        batch = defaultdict(list)
        inputs = {}
        for seed in c['seeds']:
            for split in c['length']:
                x,r = data(c,seed,split)
                inputs[seed,split] = (x,r)
                info['data'][r['dataset_id']] = sha(ROOT/'data'/STAGE/r['dataset_id']/'manifest.json')
        write(folder/'inputs.json',[r for x,r in inputs.values()])
        write(p/'manifest.json',info)
        log('input identity confirmed, replaying legacy stream')
        batch['t5_replay'] = replay(c,baseline,batch['checks'])
        table(folder/'t5_replay.csv',batch['t5_replay'])
        batch['stress'],batch['naive_fft'] = stress(c,batch['checks'])
        log('frequency characterization')
        batch['responses'],batch['eq_models'] = frequency(c,p,batch['checks'])
        for name in ['responses','eq_models','stress','naive_fft']:
            table(folder/(name+'.csv'),batch.pop(name))
        if any(r['status']=='FAIL' for r in batch['checks']):
            table(folder/'checks.csv',batch['checks'])
            raise ArithmeticError('preflight checks failed')
        nominations = []
        for noisy in [False,True]:
            mode = 'noise' if noisy else 'clean'
            locks = {}
            for split in ['cal','test']:
                if split=='test':
                    locks = read(p/'locks'/(mode+'.json'))
                for case in design(c,noisy):
                    ident = case['case_id']
                    cur = defaultdict(list)
                    recipe = inputs[case['seed'],split]
                    locks[ident] = execute(c,case,split,*recipe,cur,locks.get(ident,{}))
                    finite(cur)
                    for k,items in cur.items():
                        batch[k].extend(items)
                    # Durable per-case checkpoints for diagnosis; retries always have a fresh ID.
                    table(p/'cases'/ident/(split+'.csv'),cur['metrics'])
                    log(f'{split} {ident} {len(cur["metrics"])} records')
                groups = reduce_rows(c,batch['metrics'],split,mode)
                batch['groups'].extend(groups)
                if split=='cal':
                    write(p/'locks'/(mode+'.json'),locks)
                    picked = nominate(c,groups)
                    write(p/'locks'/(mode+'_selection.json'),picked)
                    nominations.extend(picked)
                    log(mode+' receiver and SPS choices frozen')
            if any(r['status']=='FAIL' for r in batch['checks']):
                table(folder/'checks.csv',batch['checks'])
                raise ArithmeticError(mode+' implementation checks failed')
        check_extremes(batch['outliers'])
        batch['convergence'] = confirm(nominations,batch['groups'])
        finite(batch)
        for k in ['metrics','waves','reference','outliers','groups','convergence','noise','traces','boundaries']:
            table(folder/(k+'.csv'),batch[k])
        for group in ('metrics','waves','reference','outliers'):
            if len(rows(folder/(group+'.csv')))!=len(batch[group]):
                raise ValueError('pre-ranking missing data: '+group)
        log('data and residual checks complete, paired ranking and benchmark')
        batch['ranking'] = ranking(c,batch['metrics'],batch['reference'])
        batch['costs'] = benchmark(c)
        for k in ['ranking','costs','checks']:
            table(folder/(k+'.csv'),batch[k])
        info['audit'] = validate_tables(folder,c)
        info['checks'] = {k:sum(v['status']==k for v in batch['checks']) for k in ['PASS','FAIL']}
        info['peak_working_set_bytes'] = getattr(psutil.Process().memory_info(),'peak_wset',None)
        make_figures(c,folder,batch)
        write(folder/'SUMMARY.md',summary(c,folder,batch,info))
        log('tables audited and report generated')
        info.update(status='completed',end=utc(),seconds=time.perf_counter()-stamp,files=inventory(p,'manifest.json'))
        write(p/'manifest.json',info)
        out = ROOT/'review'/STAGE/rid
        tmp = out.with_name(rid+'.tmp')
        shutil.copytree(folder,tmp)
        portable = {k:v for k,v in info.items() if k not in ('files','command')}
        portable.update(files=inventory(tmp,'manifest.json'),run_manifest_sha=sha(p/'manifest.json'),
                        command='python e1a.py '+profile+(' --parent '+parent if parent else ''))
        write(tmp/'manifest.json',portable)
        table(tmp/'FILES.csv',inventory(tmp,'FILES.csv'))
        tmp.rename(out)
        issues = verify(rid)
        if issues:
            raise ValueError(issues)
        print(info['audit'],info['checks'],'0 missing, 0 damaged, 0 broken',flush=True)
    except BaseException:
        info.update(status='partial' if (p/'cases').exists() else 'failed',end=utc())
        write(p/'logs/error.txt',traceback.format_exc())
        if 'files' in info:
            write(p/'logs/preaudit_manifest.json',read(p/'manifest.json'))
        info['files'] = inventory(p,'manifest.json')
        write(p/'manifest.json',info)
        raise
    finally:
        index()


def main():
    parser = argparse.ArgumentParser(prog='e1a.py')
    sub = parser.add_subparsers(dest='action',required=True)
    for profile in ['smoke','formal']:
        sub.add_parser(profile).add_argument('--parent')
    for cmd in ['show','verify']:
        sub.add_parser(cmd).add_argument('id')
    sub.add_parser('list')
    args = parser.parse_args()
    if args.action in ('smoke','formal'):
        run(args.action,args.parent)
    elif args.action=='verify':
        problems = verify(args.id)
        print(problems or 'PASS: 0 missing, 0 damaged, 0 broken, aggregate and selection recomputed')
        raise SystemExit(bool(problems))
    elif args.action=='list':
        index()
        print((ROOT/'index'/STAGE/'runs.csv').read_text(encoding='utf-8-sig'))
    else:
        p = ROOT/'runs'/STAGE/safe(args.id)
        print(json.dumps({k:v for k,v in read(p/'manifest.json').items() if k!='files'},indent=2))
