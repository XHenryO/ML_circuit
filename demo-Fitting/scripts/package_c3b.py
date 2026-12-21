"""Build an incremental deployment, verify each member, test safe CLI in a clean mirror."""
import json
import zipfile
import tempfile
import shutil
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inverse/step_c3b'))
from generate import INV,S,REPORT,STEMS,RUN,MANIFEST,sha,load,dump,check
from validate import launch_checks


def main():
    doc=load(MANIFEST)
    check(load(REPORT/'offline_checks.json')['manifest_sha256']==sha(MANIFEST),'Run validate.py first')
    files=[S/'inverse_step_c3b.py',MANIFEST,S/'recover_step_c3b_psf.sh']
    files += [S/('run_'+s+'_inverse_step_c3b.sh') for s in STEMS.values()]
    deps={}
    headers=[]
    for name,prod in doc['production'].items():
        folder=Path('dataset/setup/stage4')/name/'stage4b'
        for parent,field in [(Path('script'),'scripts'),(folder,'reference')]:
            for f,digest in prod[field].items():
                path=parent/f
                check(sha(INV/path)==digest,path)
                deps[path.as_posix()]=digest
        for tab in ('parameters','sampling_manifest','response_metrics','circuit_op','mos_op','validation'):
            headers.append((folder/'data'/(tab+'.csv')).as_posix())
    dump(REPORT/'dependencies.json',dict(run=RUN,installed_files_sha256=deps,read_header_only=headers,
        environment=['Linux Python 3.6+','NumPy','bash','fcntl','original Cadence and PDK environment']))
    files.extend([REPORT/'dependencies.json',REPORT/'README.md'])
    def dest(file):
        return ('script/' if file.parent==S else 'docs/'+RUN+'/')+file.name
    sums=''.join(sha(f)+'  '+dest(f)+'\n' for f in files)
    (REPORT/'SHA256SUMS.txt').write_bytes(sums.encode())
    files.append(REPORT/'SHA256SUMS.txt')
    pkg=INV/(RUN+'-incremental.zip')
    with tempfile.TemporaryDirectory(prefix='c3b-ship-') as t:
        t=Path(t)
        test=t/'Inverse-main'
        zfile=t/pkg.name
        with zipfile.ZipFile(zfile,'x') as z:
            for file in files:
                info=zipfile.ZipInfo(dest(file),(2026,12,21,0,0,0))
                info.create_system=3
                info.external_attr=(0o100755 if file.suffix=='.sh' else 0o100644)<<16
                z.writestr(info,file.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(zfile) as z:
            check(z.namelist()==[dest(f) for f in files] and not z.testzip(),'ZIP integrity')
            z.extractall(test)
        for f in files:
            check(sha(test/dest(f))==sha(f),f)
        for rel in deps:
            (test/rel).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(INV/rel,test/rel)
        for rel in headers:
            (test/rel).parent.mkdir(parents=True,exist_ok=True)
            with (INV/rel).open('rb') as h:(test/rel).write_bytes(h.readline())
        launch_checks(test)
        shutil.copyfile(zfile,pkg)
        check(sha(pkg)==sha(zfile),'ZIP copy')
    print(pkg,sha(pkg))
    (REPORT/'archive.sha256').write_bytes((sha(pkg)+'  '+pkg.name+'\n').encode())


if __name__=='__main__':
    main()
