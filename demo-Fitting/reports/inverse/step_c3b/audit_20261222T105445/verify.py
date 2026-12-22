"""Portable independent verification of the published 200 point results. Python 3 + NumPy."""
import csv, json, hashlib, math, re
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
def check(test,why):
    if not test:raise ValueError(why)
def read(name):
    with (root/name).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        rows=list(reader)
        check(len(set(reader.fieldnames))==len(reader.fieldnames) and all(None not in r and None not in r.values() for r in rows),name)
        return rows
def digest(file):return hashlib.sha256((root/file).read_bytes()).hexdigest()
report=(root/'report.md').read_text(encoding='utf8')
for name in ('per_candidate.csv','curves_200.csv','integrity.csv','verify.py'):
    check(name+' '+digest(name) in report,'SHA-256 '+name)
pc=read('per_candidate.csv');cur=read('curves_200.csv');audit=read('integrity.csv')
check((len(pc),len(cur))==(360,1080),'counts')
integrity={r['simulation_uid']:r for r in audit if r['path'].endswith('/record.json')}
check(len(integrity)==337 and all(r['status']=='PASS' and int(r['bytes'])>0 and len(r['sha256'])==64 for r in audit),'integrity')
keys=list(cur[0])[8:];f=np.array(keys,float);core=(f>=1e10)&(f<=4e10)
idx=np.rint(200*(np.log10(f)-5)).astype(int)
check(len(f)==200 and len(set(idx))==200 and np.all(np.diff(idx)>0) and idx[0]==0 and idx[-1]==1200 and core.sum()==20 and np.allclose(f,10.**(5+idx/200),rtol=1e-12,atol=0),'grid')
ids={r['candidate_uid']:r for r in pc}
check(len(ids)==360,'candidate uniqueness')
waves={};targets={};physical={};params={}
for r in cur:
    c=r['candidate_uid'];k=r['curve'];q=np.array([float(r[h]) for h in keys])
    check((c,k) not in waves and k in ('target','prediction','Spectre') and np.isfinite(q).all() and all(ids[c][a]==r[a] for a in list(r)[:6]),c)
    waves[c,k]=q
    if k!='prediction':
        d,u=(targets,r['target_uid']) if k=='target' else (physical,r['simulation_uid'])
        check(np.array_equal(q,d.setdefault(u,q)),u)
check(len(targets)==40 and len(physical)==337,'unique waveforms')
parts='parameter_valid dc_success op_data_pass saturation_pass voltage_pass bias_pass node_pass symmetry_pass power_pass body_junction_pass'.split()
methods={};errs=[];power=[];ops={};results={};tol=1e-10
for c,r in ids.items():
    s=r['simulation_uid'];u=r['target_uid'];m=r['model']+'-'+r['group']
    d=methods.setdefault(m,{})
    check(u not in d and r['ac_available']==r['technical_success']=='True',c);d[u]=r
    x=json.loads(r['parameters_si'])
    sig=hashlib.sha256(json.dumps([r['topology'],[(a,float(v).hex()) for a,v in x.items()]]).encode()).hexdigest()
    check(sig==r['parameter_sha256']==integrity[s]['signature']==params.setdefault(s,sig) and all(float(r[a])==v for a,v in x.items()),c)
    ok=r['run_status']=='completed' and all(r[a]=='pass' for a in parts) and r['region_pass'] in ('unknown','pass') and 'MODEL_RANGE' not in r['failure_reason']
    check(r['numeric_op']==integrity[s]['op']==('PASS' if ok else 'FAIL') and str(ok)==r['numeric_op_pass'] and ok==ops.setdefault(s,ok),c)
    power.append(abs(float(r['vdd_v'])*float(r['i_vdd_a'])*1000-float(r['power_mW'])))
    t,p,h=[waves[c,k] for k in ('target','prediction','Spectre')]
    for kind,e in zip(('predicted','true','proxy'),(p-t,h-t,p-h)):
        a=math.fsum(e*e)/200;b=math.fsum(e[core]**2)/20
        j=int(np.argmax(abs(e)))
        v=[math.sqrt(a),math.sqrt(b),math.sqrt(.5*(a+b)),abs(e[j]),f[j],e[-1]]
        for field,y in zip(('full','core','weighted','max_abs','max_hz','endpoint_db'),v):
            errs.append(abs(float(r[kind+'_200_'+field])-y))
        results[c,kind]=v[:3]
check(max(errs+power)<tol,'per candidate errors')
check(set(methods)==set(['C-'+i for i in 'ABCDE']+['GNN-'+i for i in 'ABCD']),'groups')
check(Counter(Counter(r['simulation_uid'] for r in pc if r['model']=='C').values())=={1:154,2:23},'reuse')
for m,d in sorted(methods.items()):
    check(set(d)==set(targets) and Counter(r['category'] for r in d.values())==dict(core=24,ordinary=8,difficult=8),m)
    check(all(all(r[k]==methods['C-A'][u][k] for k in ('category','topology','stage')) for u,r in d.items()),m)
    print(m,'plan=40 AC=40 OP='+str(sum(ops[r['simulation_uid']] for r in d.values())))
def get(r,k='true'):return results[r['candidate_uid'],k]
def valid(r):return ops[r['simulation_uid']]
def hit(x,ok,t):
    a=x[:,0]<=t;b=x[:,1]<=t
    return [int(mask.sum()) for mask in (a,b,a&b,a&b&ok)]
tops=['All','SD-CTLE','CTLE-IND','CTLE-RC','CTLE-Path']
levels=[.05,.1,.25,.5,1.,2.]
groups={};rates={};pairs={};ci={}
def subsets(d):
    for top in tops:
        sel=[u for u,r in d.items() if top=='All' or r['topology']==top]
        check(len(sel)==(40 if top=='All' else 10),'topology')
        for part in ['Full','Regular','Difficult','4A+4B','4C']:
            us=[u for u in sel if part=='Full' or part==('Difficult' if d[u]['category']=='difficult' else 'Regular') or part==('4C' if d[u]['stage']=='4C' else '4A+4B')]
            if us:yield top,part,us
for m,d in methods.items():
    for top,part,us in subsets(d):
        ok=np.array([valid(d[u]) for u in us])
        for kind in ['predicted','true','proxy']:
            v=np.array([get(d[u],kind) for u in us])
            groups[m,top,part,kind]=[len(us),sum(ok),*v.mean(0)]
            for t in levels:rates[m,top,part,kind,t]=hit(v,ok,t)
spec=[('C-'+k,'GNN-'+k) for k in 'ABCD']+[('C-'+a,'C-'+b) for a,b in ['DE','DC','EB','BA']]
for name,items in [(a+'/'+b,[(a,b)]) for a,b in spec]+[('AD_cluster',spec[:4])]:
    for top,part,us in subsets(methods['C-A']):
        for scope in ['all','both_OP']:
            lr=[(methods[a][u],methods[b][u]) for a,b in items for u in us]
            if scope=='both_OP':lr=[(l,r) for l,r in lr if valid(l) and valid(r)]
            if not lr:continue
            for j,field in enumerate(['full','core','weighted']):
                x,y=np.array([[get(l)[j],get(r)[j]] for l,r in lr]).T
                z=x-y
                if j==2 and top=='All' and part=='Full':
                    clusters=defaultdict(list)
                    for (l,r),value in zip(lr,z):clusters[l['target_uid']].append(value)
                    total=np.array([sum(clusters[k]) for k in sorted(clusters)])
                    count=np.array([len(clusters[k]) for k in sorted(clusters)])
                    n=len(count)
                    freq=np.random.default_rng(20261222).multinomial(n,[1/n]*n,size=10000)
                    quant=np.percentile((freq@total)/(freq@count),[2.5,97.5])
                    same=sum(l['parameter_sha256']==r['parameter_sha256'] for l,r in lr)
                    ci[name,scope]=[*quant,same,len(lr)-same]
                pairs[name,top,part,scope,field]=[len(z),x.mean(),y.mean(),z.mean(),abs(z).mean(),-100*z.mean()/y.mean(),sum(z< -1e-12),sum(abs(z)<=1e-12),sum(z>1e-12),np.median(z)]
def fingerprint(data):
    return hashlib.sha256('\n'.join(','.join(map(str,k))+','+','.join('%.8f'%x for x in data[k]) for k in sorted(data)).encode()).hexdigest()
for tag,data in [('groups',groups),('rates',rates),('pairs',pairs)]:
    check(tag+' '+fingerprint(data) in report,tag+' digest mismatch')
    print(tag,len(data),'matched at 8 decimals')
# Verify the displayed results separately from the full-table digests.
def block(tag):
    lines=report.split('<!-- '+tag+' -->')[1].strip().split('\n\n')[0].splitlines()[2:]
    return [line.strip('|').split('|') for line in lines if line.startswith('|')]
deviations=[]
def compare(actual,expected):
    check(len(actual)==len(expected),'column count')
    deviations.extend(abs(float(a)-float(b)) for a,b in zip(actual,expected))
main=block('means');rt=block('hits');pt=block('pairs')
check((len(main),len(rt),len(pt))==(9,54,18),'report length')
for m,*v in main:
    g=groups[m,'All','Full','true'];compare(v[:7],[*g,groups[m,'All','Full','predicted'][4],groups[m,'All','Full','proxy'][4]])
for m,t,*v in rt:
    n=rates[m,'All','Full','true',float(t)]
    compare([p for a in v for p in a.replace('%','').split('/')],[y for a in n for y in (a,100*a/40)])
for name,scope,*v in pt:
    compare(v,pairs[name,'All','Full',scope,'weighted']+ci[name,scope])
check(max(deviations)<=5.01e-6,'displayed results differ')
for name,scope in [('AD_cluster','all'),('AD_cluster','both_OP'),('C-D/C-E','all')]:
    n,l,r,d,_,red,w,t,b,_=pairs[name,'All','Full',scope,'weighted']
    print(name,scope,'n',n,'means',round(l,6),round(r,6),'delta',round(d,6),'W/T/L',w,t,b,'CI',np.round(ci[name,scope][:2],6))
print('PASS candidates=360 curves=1080 targets=40 tasks=337 physical_OP='+str(sum(ops.values()))+' integrity='+str(len(audit)))
print('metrics',len(errs),'max_abs_diff',max(errs),'power_mW',max(power),'tol',tol,'report_diff',max(deviations),'display_tol=5.01e-6')

