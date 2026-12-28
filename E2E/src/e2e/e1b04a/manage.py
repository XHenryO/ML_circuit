from .common import *
from .audit import audit,audit_report
import argparse,re,importlib.metadata
STAGES={'prepare':['manifest','selection','gradients','candidates'],'predict':['predictions'],'export-spectre':['spectre_export'],
        'verify-offline':['validation'],'report':['release'],'import-spectre':['spectre_import'],'evaluate':['evaluation']}
CODE={'prepare':['audit.py','model.py','selection.py'],'predict':['predict.py'],'export-spectre':['spectre_export.py','cadence_body.txt'],
      'verify-offline':['spectre_import.py','offline.py','evaluate.py','report.py']}
def log(file,item):
    with file.open('a',encoding='utf8') as fp:fp.write(item+'\n')
def launch(r,action,inputs):
    if action=='prepare':
        from .selection import select,streams
        d=r/'manifest'
        write(d/'inputs.json',inputs)
        write(d/'resolved_config.json',dict(**C,parameters=SPEC,conditions=DES['conditions'],fixed=DES['fixed'],ports=DES['ports']))
        write(d/'model_registry.json',{T:read(DOC3/'model_registry.json')[T]})
        write(d/'experiment_manifest.json',dict(run_id=r.name,experiment=C['experiment'],start=now(),platform=platform.platform(),
            code_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),python=sys.version,packages={k:importlib.metadata.version(k) for k in ['torch','scipy','numpy','pandas','matplotlib','numba','pytest']},streams=streams()))
        (d/'input_audit.md').write_text(audit_report(len(inputs)),'utf8')
        shutil.copyfile(DOC/'protocol.md',d/'protocol.md')
        select(r)
    if action=='predict':
        from .predict import predict
        predict(r)
    if action=='export-spectre':
        from .spectre_export import export
        export(r)
    if action=='verify-offline':
        from .offline import validate
        validate(r)
    if action=='report':
        from .report import release
        release(r)
    if action=='import-spectre':
        from .spectre_import import ingest
        ingest(r)
    if action=='evaluate':
        from .evaluate import evaluate
        evaluate(r)

def signature(action):
    names=CODE.get(action,[])
    files=[ROOT/'e1b04a.py',SRC/'manage.py',SRC/'common.py',*[SRC/name for name in names]]
    if action=='verify-offline':files.append(ROOT/'tests/test_e1b04a.py')
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}
def main():
    if not __debug__:raise RuntimeError('enable assertions')
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['audit','status','verify',*STAGES])
    ap.add_argument('--run')
    args=ap.parse_args()
    act=args.action
    if act=='audit':
        inputs=audit()
        print(audit_report(len(inputs)))
        return
    if act=='prepare':
        must(not args.run,'automatic new ID required')
        rid='E1B04A-'+now()[:15]+'Z-'+uuid.uuid4().hex[:5]
    else:
        rid=args.run
        must(rid and re.fullmatch(r'E1B04A-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{5}',rid),'explicit --run required')
    print(rid,flush=True)
    r=ROOT/'runs/e1b04a'/rid
    if act=='prepare':
        r.mkdir(parents=True)
        (r/'logs').mkdir()
        (r/'incoming').mkdir()
    must(r.is_dir(),'unknown run')
    if act=='status':
        for a in STAGES:print(a,'complete' if (r/'logs'/(a+'.json')).exists() else 'pending')
        print('return folder',r/'incoming/data')
        return
    previous={}
    for stage,dirs in STAGES.items():
        tag=r/'logs'/(stage+'.json')
        if not tag.exists():
            if stage==act or act=='verify':break
            raise ValueError('missing stage '+stage)
        last=read(tag)
        must(last['signatures']==signature(stage),'code changed '+stage)
        for folder in dirs:
            verify(r/folder)
            check(r/folder/'checksums.sha256',last['digests'][folder])
        previous[stage]=last
        if stage==act:
            print('verified frozen stage',stage)
            return
    if act!='prepare':
        inputs=read(r/'manifest/inputs.json')
        for name,digest in inputs.items():check(ROOT.parent/name,digest)
    else:inputs=audit()
    if act=='verify':
        v=ROOT/'review/e1b04a'/rid
        must('report' in previous,'missing A1 report')
        check(v/'checksums.sha256',read(r/'release/result.json')['sha256'])
        verify(v)
        subprocess.run([sys.executable,'-B',str(v/'recompute.py')],check=True)
        if 'evaluate' in previous:verify(v/'A3')
        print('verified',list(previous))
        return
    stamp=dict(stage=act,signatures=signature(act),start=now(),cmd=subprocess.list2cmdline([sys.executable]+sys.argv))
    log(r/'logs/commands.log',stamp['start']+' '+stamp['cmd'])
    try:
        for name in STAGES[act]:
            d=r/name
            if d.exists():
                must(not (d/'checksums.sha256').exists(),'unexpected sealed folder')
                d.rename(r/(name+'_attempt_'+uuid.uuid4().hex[:6]))
            d.mkdir()
        launch(r,act,inputs)
        stamp['digests']={}
        for name in STAGES[act]:
            seal(r/name);verify(r/name)
            stamp['digests'][name]=sha(r/name/'checksums.sha256')
        stamp.update(end=now(),status='complete')
        write(r/'logs'/(act+'.json'),stamp)
        print('OK',act)
    except BaseException:
        log(r/'logs/errors.log',now()+' '+act+' '+traceback.format_exc())
        raise

