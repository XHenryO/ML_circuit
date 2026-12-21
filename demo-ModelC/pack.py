from data import *
import zipfile,tempfile,subprocess,shutil
def arrays():
    for s in ['train','val','test']:
        a=np.load('curves_'+s+'.npz')
        np.savez_compressed('review_'+s+'.npz',**{k:a[k] for k in ['y','x','f','idx','uid','passed','difficult']})
def archive():
    target='MODEL-C-SD-AB-01_review.zip'
    files=sorted([p for p in Path('.').glob('*') if p.is_file() and (p.suffix in ['.py','.ps1','.json','.md','.csv'] or p.name=='requirements.txt' or p.match('review_*.npz')) and p.name!='recomputed.csv']+list(Path('fig').glob('*.png'))+list(Path('logs').glob('*.json')))
    sums=''.join(sha(p)+'  '+p.as_posix()+'\n' for p in files)
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,p.as_posix())
        z.writestr('SHA256SUMS.txt',sums)
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(target) as z:z.extractall(td)
        result=subprocess.check_output([sys.executable,'verify.py'],cwd=td,text=True)
        print(result)
        assert sha(Path(td)/'recomputed.csv')==sha('recomputed.csv')
    print(target,Path(target).stat().st_size,sha(target))
    Path('archive_check.txt').write_text(stamp()+'\n'+result+'\n'+sha(target)+'  '+target+'\n')
    paths=[p for p in Path('.').rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='all_sha256.txt']
    Path('all_sha256.txt').write_text(''.join(sha(p)+'  '+p.as_posix()+'\n' for p in sorted(paths)))
if __name__=='__main__':
    if sys.argv[1]=='arrays':arrays()
    elif sys.argv[1]=='zip':archive()

