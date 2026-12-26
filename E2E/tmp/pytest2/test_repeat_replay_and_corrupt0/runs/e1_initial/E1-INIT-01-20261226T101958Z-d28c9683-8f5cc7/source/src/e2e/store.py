"""Paths, atomic writers and immutable dataset identities."""
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from uuid import uuid4
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[2]
STAGE = 'e1_initial'
EXPERIMENT = 'E1-INIT-01'


def utc():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')


def safe(value):
    if not re.fullmatch('[A-Za-z0-9_.-]+',str(value)) or str(value) in ('.','..'):
        raise ValueError('unsafe identifier')
    return str(value)


def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def key(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


@contextmanager
def atomic(file):
    file.parent.mkdir(parents=True,exist_ok=True)
    tmp = file.with_name(file.name+'.'+uuid4().hex[:6]+'.tmp')
    try:
        yield tmp
        os.replace(tmp,file)
    finally:
        tmp.unlink(missing_ok=True)


def write(file, obj):
    with atomic(file) as tmp:
        if not isinstance(obj,str):
            obj = json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)
        tmp.write_text(obj,encoding='utf8')


def table(file, rows, fields=None):
    with atomic(file) as tmp, tmp.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields or list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def rows(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def inventory(path, exclude):
    return [dict(path=p.relative_to(path).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
            for p in sorted(path.rglob('*')) if p.is_file() and p!=path/exclude]


def compare(path, files, exclude):
    expected = {r['path']:r['sha256'] for r in files}
    actual = {r['path']:r['sha256'] for r in inventory(path,exclude)}
    return [('missing ' if k not in actual else 'unexpected ' if k not in expected else 'damaged ')+k
            for k in sorted(set(actual)|set(expected)) if expected.get(k)!=actual.get(k)]


def target(root, kind, ident):
    return root/kind/STAGE/safe(ident)


def dataset_id(recipe):
    identity = {**recipe,'partitions':{k:{a:b for a,b in v.items() if not a.endswith('_sha') and a!='sample'}
                                       for k,v in recipe['partitions'].items()}}
    return 'd'+key(identity)[:20]


def dataset(root, recipe, expected=None):
    did = dataset_id(recipe)
    path = target(root,'data',did)
    if expected is not None and expected!=did:
        raise ValueError('wrong dataset_id')
    obj = dict(dataset_id=did,**recipe)
    if path.exists() or expected:
        if read(path/'manifest.json')!=obj:
            raise ValueError('dataset recipe or content mismatch '+did)
    else:
        path.mkdir(parents=True,exist_ok=False)
        write(path/'manifest.json',obj)
    return did


def new_run(root, c, command, parent=None, mode='run'):
    if c['experiment_id']!=EXPERIMENT:
        raise ValueError('wrong experiment')
    if parent:
        get_run(root,parent,complete=False)
    rid = '-'.join((EXPERIMENT,utc(),key(c)[:8],uuid4().hex[:6]))
    path = target(root,'runs',rid)
    path.mkdir(parents=True,exist_ok=False)
    for d in ('logs','checks','summary','report'):
        (path/d).mkdir()
    manifest = dict(run_id=rid,experiment_id=EXPERIMENT,status='running',start=utc(),parent_run_id=parent,
                    mode=mode,profile=c['profile'],version=c['version'],config_sha=key(c),
                    cases=[],models=[],datasets={},inputs=command,files=[])
    write(path/'manifest.json',manifest)
    write(path/'resolved_config.json',c)
    write(path/'command.txt',command+'\n')
    import torch
    env = dict(python=sys.version,platform=platform.platform(),cpu=platform.processor(),device=c['device'],
               cuda=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
               packages={p:version(p) for p in ['torch','numpy','scipy','matplotlib']})
    write(path/'environment.json',env)
    try:
        head = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        head = 'unversioned'
    for pattern in ['src/e2e/*.py','tests/*.py','configs/e1_initial/*.json','e1.py','requirements.txt','pytest.ini']:
        for file in ROOT.glob(pattern):
            dest = path/'source'/file.relative_to(ROOT)
            with atomic(dest) as tmp:
                tmp.write_bytes(file.read_bytes())
    manifest.update(head=head,source_sha=key(inventory(path/'source','')),environment=env,
                    derived=dict(fs_hz=c['sps']*c['rs_hz'],ui_s=1/c['rs_hz'],bits_s=2*c['rs_hz'],
                                 taps=1+c['span_ui']*c['sps']))
    write(path/'manifest.json',manifest)
    return path, manifest


def get_run(root, rid, complete=True):
    path = target(root,'runs',rid)
    m = read(path/'manifest.json')
    if m['experiment_id']!=EXPERIMENT or m['run_id']!=rid or (complete and m['status']!='completed'):
        raise ValueError('invalid run identity/status '+rid)
    return path,m


def reindex(root):
    runs, models, data = [], [], []
    for file in sorted((root/'runs'/STAGE).glob('*/manifest.json')):
        m = read(file)
        if m['run_id']!=file.parent.name:
            raise ValueError('run identity mismatch')
        runs.append({k:m.get(k) for k in ('experiment_id','run_id','start','end','parent_run_id','status',
                                          'profile','version','mode','base_run_id')})
        models.extend(m['models'])
    for file in sorted((root/'data'/STAGE).glob('*/manifest.json')):
        d = read(file)
        if d['dataset_id']!=file.parent.name:
            raise ValueError('dataset identity mismatch')
        data.append({k:d[k] for k in ('experiment_id','dataset_id','generator','seed','fc_ghz','snr_ref_db','pattern')})
    for name, entries in [('runs',runs),('models',models),('datasets',data)]:
        table(root/'index'/(name+'.csv'),entries, None if entries else ['experiment_id'])
    return runs,models,data
