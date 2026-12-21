from pathlib import Path
import zipfile,sys,hashlib,tempfile,subprocess,os,json
from datetime import datetime
root=Path(__file__).resolve().parent
os.chdir(root)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def build():
    tops=['CTLE-IND','CTLE-RC','CTLE-Path']
    for t in tops:
        for file in ['freeze.json','test_event.json']:
            for k,h in json.loads((root/t/file).read_text())['hashes'].items():
                assert sha(Path(k))==h,k
        compact={}
        for file in sorted(Path(t,'logs').glob('*.json')):
            a=json.loads(file.read_text())
            hist=a.pop('history')
            a['iterations']=len(hist)
            compact[file.stem]=a
        Path(t,'fit_records.json').write_text(json.dumps(compact,indent=1),encoding='utf8')
    env=json.loads(Path('CTLE-IND/audit_complete.json').read_text())['env']
    Path('requirements.txt').write_text(''.join(n+'=='+v+'\n' for n,v in env['versions'].items()))
    target=Path('MODEL-C-THREE-AB-01_review.zip')
    files=[p for p in Path('.').glob('*') if p.suffix in ['.py','.ps1','.md','.json','.txt'] and p.name not in ['all_sha256.txt','archive_check.txt','SHA256SUMS.txt']]
    for t in tops+['summary']:
        for p in Path(t).rglob('*'):
            if not p.is_file() or 'logs' in p.parts or p.suffix not in ['.md','.png','.json','.csv','.py']:continue
            if p.name in ['op_main.csv','op_aux.csv','per_uid.csv']:continue
            files.append(p)
    for p in files:
        assert not p.read_bytes().startswith(b'version https://git-lfs.github.com/spec/v1')
    sums=''.join(sha(p)+'  '+p.as_posix()+'\n' for p in sorted(files))
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,p.as_posix())
        z.writestr('SHA256SUMS.txt',sums)
        z.writestr('.gitattributes','* -text -filter\n*.csv -text -filter diff\n*.py -text -filter diff\n*.md -text -filter diff\n*.json -text -filter diff\n')
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(target) as z:z.extractall(td)
        result=subprocess.check_output([sys.executable,'verify.py'],cwd=td,text=True)
        assert sha(Path(td)/'recomputed.csv')==sha(Path('recomputed.csv'))
    msg=datetime.now().astimezone().isoformat()+'\n'+result+'\n'+sha(target)+'  '+target.name+'\n'
    print(msg,target.stat().st_size,len(files),max((p.stat().st_size,p.name) for p in files))
    Path('archive_check.txt').write_text(msg)
    items=[p for p in Path('.').rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='all_sha256.txt']
    Path('all_sha256.txt').write_text(''.join(sha(p)+'  '+p.as_posix()+'\n' for p in sorted(items)))
if __name__=='__main__':build()


