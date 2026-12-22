"""Check the raw-array export and run the five-file verifier in an isolated interpreter."""
from official import *
from generate import table,write,sha
import numpy as np,subprocess,tempfile,shutil
files=['report.md','per_candidate.csv','curves_200.csv','integrity.csv','verify.py']
lines=[]
def note(*a):
    lines.append(' '.join(map(str,a)))
    print(lines[-1])
raw=np.load(out/'H.npy');target=np.load(out/'target.npy');hz=np.load(out/'frequency_hz.npy');ix=np.load(out/'indices_200.npy')
assert raw.shape==(337,1201) and target.shape==(40,1201) and raw.dtype==target.dtype==np.complex128
assert np.array_equal(target,gen.grids()['response']) and np.array_equal(hz,gen.grids()['frequency_hz'])
cm=table(out/'candidate_mapping.csv');c=table(out/'curves_200.csv');hzkeys=list(c[0])[8:]
assert np.array_equal(hz[ix],np.array(hzkeys,float))
rows={(r['candidate_uid'],r['curve']):r for r in c}
assert len(rows)==1080 and len(cm)==360
for r in cm:
    for typ,z,i in [('target',target,'target_row'),('Spectre',raw,'H_row')]:
        saved=rows[r['candidate_uid'],typ]
        assert np.array_equal(20*np.log10(abs(z[int(r[i]),ix])),[float(saved[h]) for h in hzkeys])
assert len(set(r['H_row'] for r in cm))==337 and len(set(r['target_row'] for r in cm))==40
for base in [gen.LIVE,gen.OLD]:
 for top in gen.STEMS:
    with np.load(base/top/'data/ac_response.npz') as z:
        a={s:h for s,h in zip(z['sample_ids'],z['H_real']+1j*z['H_imag'])}
    for r in cm:
        if r['sample_id'] in a:assert np.array_equal(a[r['sample_id']],raw[int(r['H_row'])])
note('Dense arrays exact',raw.shape,target.shape,raw.dtype)
for r in table(out/'integrity.csv'):
    f=home.parent/r['path']
    assert f.stat().st_size==int(r['bytes']) and sha(f)==r['sha256'],f
note('All source fingerprints rechecked')
with tempfile.TemporaryDirectory(prefix='C3B_audit_') as name:
    tmp=Path(name)
    assert not list(tmp.iterdir())
    for key in files:
        src=out/key;dest=tmp/key
        shutil.copyfile(src,dest)
        assert sha(src)==sha(dest)
        note(key,src.stat().st_size,sha(src),len(table(dest)) if key.endswith('.csv') else len(dest.read_text(encoding='utf8').splitlines()))
    assert set(f.name for f in tmp.iterdir())==set(files)
    proc=subprocess.run([sys.executable,'-I','-B','verify.py'],cwd=tmp,capture_output=True,text=True)
    note(proc.stdout)
    if proc.returncode:raise RuntimeError(proc.stderr)
    assert set(f.name for f in tmp.iterdir())==set(files)
    note('ISOLATED PASS',name)
(out/'verification.txt').write_text('\n'.join(lines),encoding='utf8')
write(out/'FILES.csv',[dict(path=f.relative_to(out).as_posix(),bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(out.rglob('*')) if f.is_file() and f!=out/'FILES.csv'])
for r in table(out/'FILES.csv'):
    f=out/r['path'];assert sha(f)==r['sha256'] and f.stat().st_size==int(r['bytes'])

