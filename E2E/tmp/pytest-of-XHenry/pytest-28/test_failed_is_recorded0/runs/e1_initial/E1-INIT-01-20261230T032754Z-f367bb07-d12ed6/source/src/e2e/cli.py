import argparse
import json
import sys
import traceback
import subprocess
import torch
from .store import (STAGE,ROOT,read,write,rows,reindex,inventory,compare,sha,key,utc,
                    target,dataset,get_run,new_run,safe,table)
from .experiment import execute_case,locate,case_id
from .signals import generate
from .checks import run_checks,record
from .equalizers import METHODS
from .report import make_review,summarize,verify_review


def verify(root,rid,deep=False,review=True):
    p,m = get_run(root,rid)
    issues = compare(p,m['files'],'manifest.json')
    if issues:
        return issues
    c = read(p/'resolved_config.json')
    if key(c)!=m['config_sha']:
        issues.append('config mismatch')
    for did,expected in m['datasets'].items():
        f = target(root,'data',did)/'manifest.json'
        if not f.is_file() or sha(f)!=expected:
            issues.append('missing or damaged dataset '+did)
    for item in m['cases']:
        did = item['dataset_id']
        if did not in m['datasets']:
            issues.append('broken dataset reference '+did)
        if deep and not issues:
            _,recipe = generate(c,item['fc_ghz'],item['snr_ref_db'],item['seed'],item['pattern'])
            dataset(root,recipe,did)
    for model in m['models']:
        f = root/model['weights']
        if not f.is_file() or sha(f)!=model['sha256']:
            issues.append('broken model '+model['model_id'])
    if m.get('base_run_id'):
        if sha(target(root,'runs',m['base_run_id'])/'manifest.json')!=m['base_manifest_sha']:
            issues.append('base manifest mismatch')
        issues.extend(verify(root,m['base_run_id'],deep,review=False))
    if m['mode']=='eval':
        issues.extend(verify(root,m['parent_run_id'],False,review=False))
    if review:
        out = target(root,'review',rid)
        issues.extend(verify_review(out))
        if not issues and read(out/'manifest.json')['run_manifest_sha']!=sha(p/'manifest.json'):
            issues.append('broken run link')
    return issues


def metadata(root,rid):
    issues = verify(root,rid,review=False)
    if issues:
        raise ValueError(issues)
    path,m = get_run(root,rid)
    return path,m,read(path/'resolved_config.json')


def parse_summary(base):
    return ([read(base/'cases'/r['case_id']/('seed_'+r['seed'])/'methods'/r['method']/'metrics.json')
             for r in rows(base/'summary/metrics.csv')],rows(base/'summary/outliers.csv'))


def run(root,c,command,parent=None,base_id=None,evaluation=None):
    mode = 'eval' if evaluation else 'run'
    path,m = new_run(root,c,command,parent,mode)
    print(m['run_id'],flush=True)
    log = path/'logs/run.txt'
    checks,metrics,anomalies = [],[],[]
    def add(*args,**kwargs):
        data,extra = execute_case(root,path,m,c,*args,checks=checks,**kwargs)
        metrics.extend(data)
        anomalies.extend(extra)
        write(log,'\n'.join(f"{q['case_id']} {q['seed']} {q['dataset_id']}" for q in m['cases']))
    try:
        torch.set_num_threads(c['threads'])
        if c['guard']<max(32,c['span_ui']+c['calibration']['max_ui']+2):
            raise ValueError('insufficient guard')
        if c['rs_hz']*c['sps'] < 2e11:
            raise ValueError('100 GHz exceeds grid Nyquist')
        if c['device'].startswith('cuda') and not torch.cuda.is_available():
            raise ValueError('CUDA unavailable')
        if evaluation:
            src,source_case,source_seed,method,ds = evaluation
            add(ds['fc_ghz'],ds['snr_ref_db'],ds['seed'],ds['pattern'],source=(src,source_case,source_seed),
                method_only=method,expected=ds['dataset_id'])
            for i in (0,1,2,3,4,5,7):
                record(checks,'T'+str(i),'frozen evaluation only',0,0,0,0,'checks/checks.csv','NOT_RUN')
        else:
            reused = set()
            if base_id:
                base,model,bc = metadata(root,base_id)
                if c['profile']!='sweep' or model['profile']!='reference' or model['mode']!='run':
                    raise ValueError('expected reference for sweep')
                if m['source_sha']!=model['source_sha']:
                    raise ValueError('source snapshot mismatch')
                for k in c.keys()-{'conditions','profile','patterns'}:
                    if c[k]!=bc[k]:
                        raise ValueError('incompatible reference '+k)
                if any(v['status']!='PASS' for v in rows(base/'checks/checks.csv')):
                    raise ValueError('base checks not passed')
                m.update(base_run_id=base_id,base_manifest_sha=sha(base/'manifest.json'))
                data,extra = parse_summary(base)
                for r,u in zip(data,extra,strict=True):
                    pair = r['fc_ghz'],r['snr_ref_db']
                    if r['pattern']=='iid' and list(pair) in c['conditions']:
                        reused.add(pair)
                        metrics.append(r)
                        anomalies.append(u)
                        m['datasets'][r['dataset_id']] = model['datasets'][r['dataset_id']]
                if tuple(c['main']) not in reused:
                    raise ValueError('missing reference point')
                for item in rows(base/'checks/checks.csv'):
                    if item['test'] in ('T0','T1','T3','T4','T5') or item['condition'] in ('central difference',) or item['condition'].startswith('gain='):
                        item['condition'] = 'reference '+item['condition']
                        checks.append(item)
                for name in ['sps','awgn','transient','channel']:
                    write(path/'checks'/(name+'.csv'),(base/'checks'/(name+'.csv')).read_text(encoding='utf8'))
            else:
                run_checks(c,path/'checks',checks)
            for fc,snr in c['conditions']:
                if (fc,snr) in reused:
                    continue
                for seed in c['seeds']:
                    add(fc,snr,seed,'iid')
                    if [fc,snr]==c['main']:
                        for pattern in c['patterns']:
                            add(fc,snr,seed,pattern,source=(m,case_id(c,fc,snr,'iid'),seed))
            expected = (len(c['conditions'])+len(c['patterns']))*len(c['seeds'])*len(METHODS)
            if len(metrics)!=expected or len({(r['case_id'],r['seed'],r['method']) for r in metrics})!=expected:
                raise ValueError('incomplete or duplicate case matrix')
        summarize(root,path,m,c,metrics,anomalies,checks)
        m['status'] = 'completed'
    except BaseException:
        m['status'] = 'partial' if m['cases'] else 'failed'
        write(path/'logs/error.txt',traceback.format_exc())
        if checks:
            table(path/'checks/checks.csv',checks)
        raise
    finally:
        m.update(end=utc(),files=inventory(path,'manifest.json'))
        write(path/'manifest.json',m)
        reindex(root)
    make_review(root,path,m)
    problems = verify(root,m['run_id'])
    print('integrity:',problems or 'PASS (0 missing, 0 damaged, 0 broken)',flush=True)
    if problems:
        raise ValueError(problems)
    print('checks:',{s:sum(r['status']==s for r in checks) for s in ['PASS','FAIL','INCONCLUSIVE','NOT_RUN']})
    return m


def reevaluate(root,rid,cid,seed,method,target_id,command):
    path,m,c = metadata(root,rid)
    model = locate(m,cid,seed,method)
    did = target_id or model['training_dataset_id']
    d = read(target(root,'data',did)/'manifest.json')
    if d['dataset_id']!=did or any(d[k]!=c[k] for k in ('generator','guard','pulse','p_ref','rs_hz','sps')):
        raise ValueError('target dataset mismatch')
    if target_id and d['pattern']!='iid':
        c['patterns'][d['pattern']] = [d['partitions']['test']['valid_ui'][1]-d['guard'],d['prbs']['offset_ui']]
    return run(root,c,command,parent=rid,evaluation=(m,cid,seed,method,d))


def main():
    parser = argparse.ArgumentParser(prog='e1.py')
    sub = parser.add_subparsers(dest='action',required=True)
    runp = sub.add_parser('run')
    runp.add_argument('profile',choices=['smoke','reference','sweep'])
    runp.add_argument('--base')
    runp.add_argument('--parent')
    runp.add_argument('--device',choices=['cpu','cuda'])
    sub.add_parser('reindex')
    query = sub.add_parser('list')
    for k in ['experiment_id','version','profile','seed','method','fc_ghz','snr_ref_db','pattern','model_version','status']:
        query.add_argument('--'+k.replace('_','-'))
    for action in ['show','verify','review','eval']:
        p = sub.add_parser(action)
        p.add_argument('id')
        if action=='eval':
            p.add_argument('--case',required=True)
            p.add_argument('--seed',type=int,required=True)
            p.add_argument('--method',choices=METHODS,required=True)
            p.add_argument('--target',help='explicit frozen cross-test dataset ID')
        if action=='verify':
            p.add_argument('--deep',action='store_true')
    args = parser.parse_args()
    cmd = subprocess.list2cmdline(['python','e1.py',*sys.argv[1:]])
    if args.action=='run':
        c = read(ROOT/'configs'/STAGE/(args.profile+'.json'))
        if args.device:
            c['device'] = args.device
        run(ROOT,c,cmd,args.parent,args.base)
    elif args.action in ('reindex','list'):
        runs,models,data = reindex(ROOT)
        if args.action=='reindex':
            print('runs, models, datasets:',len(runs),len(models),len(data))
            return
        filters = {k:v for k,v in vars(args).items() if k!='action' and v is not None}
        for r in runs:
            items = [r]
            if set(filters)-r.keys():
                items = [{**r,**q} for q in rows(target(ROOT,'runs',r['run_id'])/'summary/metrics.csv')] if r['status']=='completed' else []
            for item in items:
                if all(str(item.get(k))==v for k,v in filters.items()):
                    print(' '.join(str(item[k]) for k in ['run_id','profile','status','case_id','seed','method','bit_errors','bits','model_id','dataset_id'] if k in item))
    elif args.action=='eval':
        reevaluate(ROOT,args.id,args.case,args.seed,args.method,args.target,cmd)
    elif args.action=='show':
        _,m = get_run(ROOT,args.id,False)
        print(json.dumps({k:v for k,v in m.items() if k!='files'},indent=2))
    else:
        if args.action=='review':
            p,m,_ = metadata(ROOT,args.id)
            print(make_review(ROOT,p,m))
        issues = verify(ROOT,args.id,getattr(args,'deep',False))
        print(issues or 'PASS (0 missing, 0 damaged, 0 broken, totals recomputed)')
        raise SystemExit(bool(issues))
