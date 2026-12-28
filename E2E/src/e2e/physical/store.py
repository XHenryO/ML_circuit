from .audit import *
from datetime import datetime, timezone
import platform,subprocess,sys,shutil,os,time,traceback,uuid
import psutil,scipy,numba
def now():return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
def stage(rid):
    if not rid.startswith(('A-','B-')) or not rid.replace('-','').isalnum():raise ValueError('invalid ID')
    return 'e1b02'+rid[0].lower()
def where(rid,kind='runs'):return ROOT/kind/stage(rid)/rid
def index(data):
    p=ROOT/'index/e1b02/events.csv'
    p.parent.mkdir(exist_ok=True,parents=True)
    pd.DataFrame([{k:data.get(k) for k in ['id','status','profile','parent','A','benchmark_id','start','end','review']}]).to_csv(p,index=False,mode='a',header=not p.exists())
def seal(folder):
    listing=''.join(sha(p)+'  '+p.relative_to(folder).as_posix()+'\n' for p in sorted(folder.rglob('*')) if p.is_file() and p.name!='checksums.sha256')
    with (folder/'checksums.sha256').open('x',encoding='utf8',newline='') as fp:fp.write(listing)
def verify(folder):
    for line in (folder/'checksums.sha256').read_text('utf8').splitlines():
        h,p=line.split('  ',1)
        check(folder/p,h)
def start(letter,fn,profile,parent=None,A=None):
    rid=f'{letter}-{now()}-{uuid.uuid4().hex[:6]}'
    print(rid,flush=True)
    out=where(rid)
    out.mkdir(parents=True)
    tm=time.perf_counter()
    info=dict(id=rid,profile=profile,parent=parent,A=A,review=where(rid,'review').relative_to(ROOT).as_posix(),
        status='running',start=now(),command=subprocess.list2cmdline([sys.executable]+sys.argv),platform=platform.platform(),
        cpu=platform.processor(),cores=os.cpu_count(),python=sys.version,model=V,config=C,
        packages=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,numba=numba.__version__),
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),sources={})
    for f in [ROOT/'e1b.py',*list((ROOT/'src/e2e').rglob('*.py')),ROOT/'tests/test_physical.py',ROOT/'configs/e1b02/formal.json',DOC/'design.md']:
        name=f.relative_to(ROOT)
        dest=out/'source'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,dest)
        info['sources'][name.as_posix()]=sha(dest)
    for f in [DOC/'input_audit.md',DOC/'sources.json',DEP/'model_registry.json',ROOT/'configs/e1b02/formal.json']:
        shutil.copyfile(f,out/f.name)
    index(info)
    write(out/'run_manifest.json',info)
    try:
        validate_copy()
        fn(out,info)
        info.update(status='completed')
    except BaseException:
        info.update(status='failed')
        (out/'error.log').write_text(traceback.format_exc(),encoding='utf8')
        raise
    finally:
        info.update(end=now(),seconds=time.perf_counter()-tm,peak_mib=psutil.Process().memory_info().peak_wset/2**20)
        write(out/'run_manifest.json',info)
        index(info)
        seal(out)
    print(rid,info['status'],info['seconds'],flush=True)
    return rid

