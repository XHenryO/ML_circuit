"""NumPy-only review of the primary table. No training data, torch or fit code."""
import numpy as np
from pathlib import Path
import csv,json,hashlib
def predict(x,f,p,k):
    w,l,r,s,c,i=x.T
    j=np.log(i/5e-4/(w*1e6))
    t=np.log(l/8e-8)
    h=i*r/.3
    u=np.ones_like(i)
    M=[u,j,t,j*t,j*j,t*t,h,h*t]
    D=[u,j,t,t*t,h,h*t]
    A=[u,t,j]
    B=[u,t,h]
    E=[u,t,j]
    if k=='C8':
        v=np.logaddexp(0,(i*r-.66-.042*j+.045*t)/.052)
        z=1e-6/w
        b=1/(1+np.exp((l-47e-9)/5e-9))
        M.extend([j**3,t**3,j*j*t,j*t*t,h*j,h*h,v,v*t,v*j,j**4,t**4,j*j*t*t,z,z*j,b,b*j,t**5])
        D.extend([j*t,j*j,t**3,h*j,h*h,v,v*t,v*j,b,b*j,z])
        A.extend([j*t,t*t,j*j,h,z])
        B.extend([v,j,j*t,t*t,z])
        E.append(j*t)
    def law(F):
        return np.exp(sum(a*next(co) for a in F))
    co=iter(p)
    g=i*law(M)
    a=d=b=e=cap=out=tr=tau=i*0.
    if k!='C0':
        d=i*law(D)
        a,b,e=[w*1e-9*law(F) for F in [A,B,E]]
    if k=='C8':
        cap=w*1e-9*np.exp(next(co))
        tr=a/(1+np.exp(-next(co)))
        out=w*1e-9*np.exp(next(co))
        tau=1e-12*law([u,np.log(w*1e6),t])
    assert next(co,None) is None
    g,d,a,b,e,cap,tr,out,tau,r,s,c=[v[:,None] for v in (g,d,a,b,e,cap,tr,out,tau,r,s,c)]
    q=2j*np.pi*f
    Y=d+q*e
    gm=g-q*tr
    A=1/r+q*(40e-15+out+b)+Y
    B=-Y-gm
    D=2/s+q*(2*c+cap+a)+Y+gm
    H=((q*b-gm)*D-B*(gm+q*a))/(A*D+B*Y)/(1+q*tau)
    return 20*np.log10(abs(H))
def verify():
    if Path('SHA256SUMS.txt').exists():
        for line in Path('SHA256SUMS.txt').read_text().splitlines():
            h,p=line.split('  ',1)
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    cfg=json.loads(Path('coefficients.json').read_text())
    rows=list(csv.DictReader(open('metrics.csv',encoding='utf8')))
    per=list(csv.DictReader(open('per_uid.csv',encoding='utf8')))
    output=[]
    for split in ['train','val','test']:
        data=np.load('review_'+split+'.npz')
        x,f,y,uid=[data[n] for n in ('x','f','y','uid')]
        details=[r for r in per if r['split']==split]
        assert [r['uid'] for r in details]==list(uid)
        for k,p in cfg['theta'].items():
            pred=np.vstack([predict(x[i:i+128],f,p,k) for i in range(0,len(x),128)])
            for name,ix in [('full',slice(None)),('core',(f>=1e10)&(f<=4e10)),('low',f<=1e8),('high',f>4e10),('project200',np.linspace(0,1200,200).round().astype(int))]:
                v=np.sqrt(((pred[:,ix]-y[:,ix])**2).mean(1))
                row,=[r for r in rows if (r['group'],r['model'],r['split'],r['band'])==('Full',k,split,name)]
                vals=[v.mean(),*np.percentile(v,[50,90,95]),max(v),np.sqrt(np.mean(v*v))]
                err=max(abs(float(row[n])-a) for n,a in zip(['mean','median','p90','p95','maximum','pooled'],vals))
                per_err=np.max(abs(v-[float(r[k+'_'+name]) for r in details]))
                assert len(v)==int(row['n']) and max(err,per_err)<1e-9
                output.append([split,k,name,len(v),*vals,err,per_err])
    print('PASS',len(output),'rows, max metric and UID deviations',np.max([r[-2:] for r in output],0))
    with open('recomputed.csv','w',newline='') as h:
        writer=csv.writer(h)
        writer.writerow('split model band n mean median p90 p95 max pooled max_stat_diff max_uid_diff'.split())
        writer.writerows(output)
if __name__=='__main__':verify()

