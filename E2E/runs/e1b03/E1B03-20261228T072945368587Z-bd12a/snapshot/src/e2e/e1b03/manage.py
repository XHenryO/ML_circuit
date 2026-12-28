from .common import *
import argparse,traceback,importlib,importlib.metadata
modules={'A':'mathcheck','B':'matrix','stats':'stats3','rank':'rank','fine':'fine','C':'grad','review':'publish'}
requires={'A':[],'B':['A'],'stats':['B'],'rank':['stats'],'fine':['rank'],'C':['fine'],'review':['C']}
def log(path,entry):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('a',encoding='utf8') as h:h.write(entry+'\n')
def main():
    if not __debug__:raise RuntimeError('assertions required')
    cmd=argparse.ArgumentParser()
    cmd.add_argument('mode',choices=['audit','smoke','formal','resume','postprocess','review','verify'])
    cmd.add_argument('stage',nargs='?',choices=list(modules),default='A')
    cmd.add_argument('--run')
    cmd.add_argument('--parent')
    args=cmd.parse_args()
    if args.mode=='audit':return audit(DOC3)
    rid=args.run or ('E1B03-'+now().replace('.','')+'-'+uuid.uuid4().hex[:5])
    if not rid.startswith('E1B03-') or not rid.replace('-','').isalnum():raise ValueError(rid)
    print(rid,flush=True)
    dest=ROOT/'runs/e1b03'/rid
    stage='review' if args.mode=='review' else args.stage
    idx=ROOT/'index/e1b03/events.jsonl'
    rec=dest/'experiment.json'
    if args.mode=='verify':
        data=read(rec)
        for s in modules:
            if (dest/s/'checksums.sha256').exists():verify(dest/s)
        v=ROOT/'review/e1b03'/rid
        if v.exists():subprocess.run([sys.executable,'-B',str(v/'recompute.py')],check=True)
        print('verified',rid);return
    pinned_files=[cfg,DOC3/'protocol.md',DOC3/'inputs.json',DOC3/'uid_audit.csv',DOC3/'model_registry.json',DOC3/'input_audit.md',ROOT/'e1b03.py',
                  SRC/'manage.py',SRC/'common.py',SRC/'v2.py',*list((SRC.parent/'physical').glob('*.py')),*list((SRC.parent/'cascade').glob('*.py')),SRC.parent/'signals.py',SRC.parent/'receiver.py']
    fingerprints={p.relative_to(ROOT).as_posix():sha(p) for p in pinned_files}
    if not args.run:
        if args.mode not in ('smoke','formal') or stage!='A':cmd.error('explicit --run ID needed')
        dest.mkdir(parents=True)
        data=dict(id=rid,profile=args.mode,parent=args.parent,start=now(),config=K,communication=C,head=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip(),
            pinned=fingerprints,system=platform.platform(),processor=platform.processor(),cores=os.cpu_count(),python=sys.version,
            packages={k:importlib.metadata.version(k) for k in ['numpy','scipy','numba','pandas','matplotlib','torch','psutil']})
        write(rec,data)
        for f in pinned_files:
            q=dest/'snapshot'/f.relative_to(ROOT)
            q.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(f,q)
    data=read(rec)
    assert data['pinned']==fingerprints
    if args.mode in ('smoke','formal'):assert data['profile']==args.mode
    smoke=data['profile']=='smoke'
    for name in requires[stage]:verify(dest/name)
    if stage!='A':assert (dest/'A/checksums.sha256').exists()
    for f,h in read(DOC3/'inputs.json').items():check(ROOT.parent/f,h)
    for src,h in zip([A,B,V2],K['old_sha']+[K['mc_sha']]):
        check(src/'checksums.sha256',h);verify(src)
    code=SRC/(modules[stage]+'.py')
    extras={'review':['graphics.py','writer.py','recompute.py'],'fine':['matrix.py'],'C':['matrix.py']}.get(stage,[])
    scripts=[code,*[SRC/k for k in extras]]
    sig={p.name:sha(p) for p in scripts}
    path=dest/stage
    if (path/'checksums.sha256').exists():
        verify(path)
        print('sealed',stage);return
    if path.exists():
        if args.mode!='resume':raise ValueError('use resume on partial run')
        assert read(path/'signature.json')==sig
    else:
        path.mkdir()
        write(path/'signature.json',sig)
        for f in scripts:shutil.copyfile(f,dest/'snapshot'/f.name)
    info=dict(run=rid,profile=data['profile'],stage=stage,start=now(),signatures=sig,cmd=subprocess.list2cmdline([sys.executable]+sys.argv))
    log(dest/'commands.log',info['start']+' '+info['cmd'])
    log(idx,json.dumps({**info,'status':'running'}))
    start=time.perf_counter()
    try:
        mod=importlib.import_module('.'+modules[stage],__package__)
        mod.execute(path,smoke)
        info['status']='completed'
    except BaseException:
        info['status']='failed'
        log(dest/'errors.log',now()+' '+traceback.format_exc())
        raise
    finally:
        info.update(end=now(),elapsed=time.perf_counter()-start,peak_mib=psutil.Process().memory_info().peak_wset/2**20)
        log(idx,json.dumps(info));print(info,flush=True)
    write(path/'stage.json',info)
    seal(path)

