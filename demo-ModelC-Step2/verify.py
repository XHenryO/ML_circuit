"""Verify local or unpacked text bundle. Only Python, numpy and torch, no dataset."""
import numpy as np,json,csv,hashlib,os
from pathlib import Path
from forward import forward,T
root=Path(__file__).resolve().parent
os.chdir(root)
T.set_num_threads(4)
def rows(p):
    with open(p,encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def block(d,prefix):
    a=[]
    for p in sorted(d.glob(prefix+'_*.csv')):
        with p.open(encoding='utf8',newline='') as f:
            r=csv.reader(f)
            next(r)
            a.extend(r)
    return [v[0] for v in a],np.asarray([v[1:] for v in a],float)
def verify():
    if Path('SHA256SUMS.txt').exists():
        for l in Path('SHA256SUMS.txt').read_text().splitlines():
            h,p=l.split('  ',1)
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    sets=set()
    checks=[]
    for t in ['IND','RC','Path','SD']:
        sd=t=='SD'
        base=Path('summary/SD-CTLE' if sd else 'CTLE-'+t)
        d=base/'review'
        uid,y=block(d,'truth1201')
        ids,u=block(d,'truth200')
        ids2,v=block(d,'pred200')
        meta=rows(d/'inputs.csv')
        assert uid==ids==ids2==[r['uid'] for r in meta] and len(set(uid))==500
        f=np.array([float(r['Hz']) for r in rows(d/'grid1201.csv')])
        idx=np.array([int(r['index']) for r in rows(d/'grid200.csv')])
        assert np.array_equal(f[idx],[float(r['Hz']) for r in rows(d/'grid200.csv')])
        assert np.array_equal(idx,np.rint(np.linspace(0,1200,200))) and np.array_equal(y[:,idx],u)
        def field(k):return np.array([float(r[k]) for r in meta])
        assert abs(np.mean((u-v)**2,1)**.5-field('p200')).max()<1e-10
        worst=0.
        if not sd:
            c=json.loads((base/'coefficients.json').read_text())
            x=np.stack([field(k) for k in c['inputs']],1)
            pred=forward(x,f,t).numpy()
            worst=abs(pred[:,idx]-v).max()
            assert worst<1e-9
            df=sum([rows(p) for p in sorted(d.glob('uid_*.csv'))],[])
            table=rows(base/'metrics.csv')
            uu=set(r['uid'] for r in df)
            assert len(uu)==len(df)==5000 and not sets.intersection(uu)
            sets.update(uu)
            assert [q['uid'] for q in df if q['split']=='test']==uid
            for split in ['train','val','test']:
                for k in ['C0','C1','C6']:
                    for band,ix in [('full',slice(None)),('core',(f>=1e10)&(f<=4e10)),('low',f<=1e8),('high',f>4e10),('p200',idx)]:
                        values=np.array([float(r[k+'_'+band]) for r in df if r['split']==split])
                        if split=='test' and k=='C6':
                            calc=np.mean((y[:,ix]-pred[:,ix])**2,1)**.5
                            worst=max(worst,abs(calc-values).max())
                            values=calc
                        row,=[r for r in table if (r['group'],r['split'],r['model'],r['band'])==('Full',split,k,band)]
                        vals=[values.mean(),*np.quantile(values,[.5,.9,.95,.99]),max(values),np.mean(values**2)**.5]
                        err=max(abs(a-float(row[b])) for a,b in zip(vals,'mean median p90 p95 p99 maximum pooled'.split()))
                        assert len(values)==int(row['n']) and err<1e-9 and worst<1e-9
                        checks.append([t,split,k,band,*vals,err])
        full,core=field('full'),field('core')
        joint=[int(((full<=s)&(core<=s)).sum()) for s in [.05,.1,.25,.5,1,2]]
        for r in rows(base/'rates.csv'):
            if r['split']=='test' and r['model']==('C8' if sd else 'C6') and r['group']=='Full':
                s=float(r['threshold'])
                assert int(r['both'])==int(((full<=s)&(core<=s)).sum())
        print(t,'PASS',len(uid),'p200 matched, mean',full.mean(),core.mean(),'joint',joint,'max new-model diff',worst)
    with open('recomputed.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('top split model band mean median p90 p95 p99 maximum pooled max_abs_delta'.split())
        w.writerows(checks)
    print('PASS',len(checks),'main rows, max error',max(r[-1] for r in checks))
if __name__=='__main__':verify()

